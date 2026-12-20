# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Open Prior Art Archive (ambientchiefbridge-cmd)
"""Reproducible LSM range-filter benchmark across stationary and shifted workloads."""
from __future__ import annotations

from bisect import bisect_left
import random
import time

from learned_range_filter import (
    PointBloomBaseline,
    PrefixBloomBaseline,
    ShadowFilterController,
    build_static_cdf_filter,
)

SEED = 20261220
NUM_KEYS = 4096
NUM_BITS = 49152  # 12 bits/key (6,144-byte bitset)


def _generate_clustered_sstable(seed: int) -> tuple[list[int], list[tuple[int, int]]]:
    rng = random.Random(seed)
    keys: set[int] = set()
    # Heavy-skewed LSM SSTable (4,096 keys across 16 quantile regions, 256 keys each):
    # inside selected regions, a dense sub-cluster sits beside a single far outlier
    # separated by a large empty gap. Uniform-quantile StaticCDF stretches one 64-key
    # segment (~768 bits) across a 2,000,000 span (~2,604 keys/bit), causing frequent
    # false positives right past the dense cluster edge.
    gaps: list[tuple[int, int]] = []
    for r in range(16):
        base = r * 5_000_000 + 100_000
        # 255 tightly packed keys inside [base, base + 2,550] plus 1 far tail key.
        for i in range(255):
            keys.add(base + i * 10 + rng.randrange(0, 5))
        far_key = base + 2_000_000
        keys.add(far_key)
        if r in (2, 7, 13):
            # Target queries strictly in the empty gap edge [base + 2560, base + 5500].
            gaps.append((base + 2_560, base + 5_500))
    return sorted(keys), gaps


def _has_key_in_range(sorted_keys: list[int], lo: int, hi: int) -> bool:
    idx = bisect_left(sorted_keys, lo)
    return idx < len(sorted_keys) and sorted_keys[idx] <= hi


def _build_workload(sorted_keys: list[int], gaps: list[tuple[int, int]]) -> list[tuple[int, int, int, bool]]:
    rng = random.Random(SEED + 99)
    queries: list[tuple[int, int, int, bool]] = []
    # 3 phases x 4,000 queries = 12,000 queries; abrupt shifts between 3 hot skewed gaps.
    widths = (16, 128, 512)
    for phase_idx, (g_lo, g_hi) in enumerate(gaps):
        for q_idx in range(4000):
            if q_idx % 10 == 0:
                k = sorted_keys[rng.randrange(len(sorted_keys))]
                w = widths[rng.randrange(len(widths))]
                lo = max(0, k - w // 3)
                hi = lo + w
            else:
                w = widths[rng.randrange(len(widths))]
                lo = rng.randrange(g_lo, max(g_lo + 1, g_hi - w))
                hi = min(g_hi, lo + w)
            present = _has_key_in_range(sorted_keys, lo, hi)
            queries.append((phase_idx, lo, hi, present))
    return queries


def _percentile(vals: list[float], pct: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, int(round((pct / 100.0) * (len(s) - 1))))
    return s[idx]


def main() -> None:
    keys, gaps = _generate_clustered_sstable(SEED)
    workload = _build_workload(keys, gaps)

    point_b = PointBloomBaseline(keys, NUM_BITS, max_enum_width=64)
    prefix_b = PrefixBloomBaseline(keys, NUM_BITS, prefix_shift=12)
    static_c = build_static_cdf_filter(keys, NUM_BITS, num_segments=64)
    block_c = ShadowFilterController(
        keys, NUM_BITS, num_segments=64, fp_weight=0.80, target_fpr=0.04, fpr_margin=0.05, cooldown_queries=300, blocking_mode=True
    )
    shadow_c = ShadowFilterController(
        keys, NUM_BITS, num_segments=64, fp_weight=0.80, target_fpr=0.04, fpr_margin=0.05, cooldown_queries=300, keys_per_tick=256, blocking_mode=False
    )

    print(f"Benchmark seed: {SEED} | N_keys={len(keys)} | M_bits={NUM_BITS} (12 bpk) | queries={len(workload)}")
    print(
        "architecture         | fn | p1_fpr% | p2_fpr% | p3_fpr% | all_fpr% | pruned% | "
        "p50_us | p99_us | max_us  | reb/acc | mem_B"
    )
    print("-" * 124)

    for name, obj, mode in (
        ("PointBloom", point_b, "plain"),
        ("PrefixBloom", prefix_b, "plain"),
        ("StaticCDF", static_c, "plain"),
        ("BlockingAdaptiveCDF", block_c, "blocking"),
        ("DriftShadowCDF", shadow_c, "shadow"),
    ):
        fn = 0
        phase_empty = [0, 0, 0]
        phase_fp = [0, 0, 0]
        lat_us: list[float] = []

        for phase_idx, lo, hi, present in workload:
            t0 = time.perf_counter()
            pred = obj.may_contain_range(lo, hi)
            if mode == "blocking":
                obj.record_outcome(lo, hi, pred, present)
            t1 = time.perf_counter()
            lat_us.append((t1 - t0) * 1e6)

            if mode == "shadow":
                obj.record_outcome(lo, hi, pred, present)
                obj.advance_background(ticks=1)

            if present and not pred:
                fn += 1
            if not present:
                phase_empty[phase_idx] += 1
                if pred:
                    phase_fp[phase_idx] += 1

        tot_empty = sum(phase_empty)
        tot_fp = sum(phase_fp)
        p_fpr = [100.0 * phase_fp[i] / max(1, phase_empty[i]) for i in range(3)]
        all_fpr = 100.0 * tot_fp / max(1, tot_empty)
        pruned = 100.0 - all_fpr
        if mode in ("blocking", "shadow"):
            reb_acc = f"{obj.stats.rebuilds_triggered}/{obj.stats.swaps_accepted}"
            mem_b = obj.active_filter.memory_bytes()
        else:
            reb_acc = "0/0"
            mem_b = obj.memory_bytes()

        print(
            f"{name:20s} | {fn:2d} | {p_fpr[0]:7.2f} | {p_fpr[1]:7.2f} | {p_fpr[2]:7.2f} | "
            f"{all_fpr:8.2f} | {pruned:7.2f} | {_percentile(lat_us, 50):6.2f} | "
            f"{_percentile(lat_us, 99):6.2f} | {max(lat_us):7.2f} | {reb_acc:7s} | {mem_b:5d}"
        )


if __name__ == "__main__":
    main()
