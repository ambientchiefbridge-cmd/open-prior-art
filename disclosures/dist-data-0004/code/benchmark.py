# Copyright 2026 Ambient Chief Bridge / Open Prior Art Archive
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Reproducible out-of-order and burst-skew temporal window join benchmark."""
from __future__ import annotations

import json
import random
import time

from temporal_window_join import (
    JoinConfig,
    SpillableTemporalWindowJoin,
    StreamEvent,
    batch_reference_join,
)


def generate_three_phase_stream(seed: int = 20261214, pairs_per_phase: int = 2000) -> list[StreamEvent]:
    """Generate 12,000 events across mild jitter, burst OOO + hot-key skew, and recovery."""
    rng = random.Random(seed)
    raw_items: list[tuple[float, StreamEvent]] = []
    seq = 0
    total_pairs = pairs_per_phase * 3

    for idx in range(total_pairs):
        phase = idx // pairs_per_phase
        base_ts = (idx / float(total_pairs)) * 300.0
        # Phase 1 (idx 2000..3999): Zipf-like hot-key skew (70% on keys 0..15) + severe OOO delay
        if phase == 1 and rng.random() < 0.70:
            key = rng.randint(0, 15)
        else:
            key = rng.randint(0, 199)

        ev_ts_l = base_ts + rng.uniform(-1.2, 1.2)
        ev_ts_r = ev_ts_l + rng.uniform(-4.5, 4.5)

        if phase == 1:
            # Heavy-tail network delay up to 13 s during burst
            delay_l = rng.expovariate(0.30) if rng.random() < 0.45 else rng.uniform(0.0, 1.4)
            delay_r = rng.expovariate(0.30) if rng.random() < 0.45 else rng.uniform(0.0, 1.4)
            delay_l = min(delay_l, 13.5)
            delay_r = min(delay_r, 13.5)
        else:
            delay_l = rng.uniform(0.0, 1.4)
            delay_r = rng.uniform(0.0, 1.4)

        seq += 1
        l_ev = StreamEvent("L", key, ev_ts_l, seq)
        seq += 1
        r_ev = StreamEvent("R", key, ev_ts_r, seq)
        raw_items.append((ev_ts_l + delay_l, l_ev))
        raw_items.append((ev_ts_r + delay_r, r_ev))

    raw_items.sort(key=lambda x: (x[0], x[1].seq_id))
    return [ev for _, ev in raw_items]


def _run_config(
    name: str,
    stream: list[StreamEvent],
    cfg: JoinConfig,
    full_truth: set[tuple[int, int]],
) -> dict[str, object]:
    accepted_events: list[StreamEvent] = []
    slacks_by_phase: dict[int, list[float]] = {0: [], 1: [], 2: []}

    with SpillableTemporalWindowJoin(cfg) as engine:
        for idx, ev in enumerate(stream):
            before_accept = engine.accepted_events
            engine.process_event(ev)
            if engine.accepted_events > before_accept:
                accepted_events.append(ev)
            phase = min(2, (idx * 3) // max(1, len(stream)))
            slacks_by_phase[phase].append(engine.wm.current_slack)
        emitted_list = engine.finalize()
        peak_mem = engine.peak_in_mem_records
        late_drops = engine.late_drops
        spills_created = engine.spill_runs_created
        spills_reclaimed = engine.spill_runs_reclaimed

    emitted_set = set(emitted_list)
    dup_pairs = len(emitted_list) - len(emitted_set)
    accepted_truth = batch_reference_join(accepted_events, cfg.w_before_s, cfg.w_after_s)
    accepted_exact_match = (emitted_set == accepted_truth) and (dup_pairs == 0)

    tp = len(emitted_set & full_truth)
    precision = tp / max(1, len(emitted_set))
    recall = tp / max(1, len(full_truth))
    f1 = (2.0 * precision * recall) / max(1e-9, precision + recall)

    return {
        "engine": name,
        "events_total": len(stream),
        "late_drops": late_drops,
        "late_drop_pct": round(100.0 * late_drops / max(1, len(stream)), 2),
        "peak_in_mem_records": peak_mem,
        "spill_runs_created": spills_created,
        "spill_runs_reclaimed": spills_reclaimed,
        "emitted_pairs": len(emitted_set),
        "duplicate_pairs": dup_pairs,
        "accepted_exact_match": accepted_exact_match,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "mean_slack_p1_p2_p3_s": [
            round(sum(slacks_by_phase[p]) / max(1, len(slacks_by_phase[p])), 2) for p in (0, 1, 2)
        ],
    }


def run_benchmark(seed: int = 20261214) -> dict[str, object]:
    t0 = time.perf_counter()
    stream = generate_three_phase_stream(seed=seed, pairs_per_phase=2000)
    full_truth = batch_reference_join(stream, w_before_s=5.0, w_after_s=5.0)

    tight_cfg = JoinConfig(max_in_mem_records=100000, adaptive_slack=False, fixed_slack_s=2.0, allow_spill=False)
    wide_cfg = JoinConfig(max_in_mem_records=100000, adaptive_slack=False, fixed_slack_s=15.0, allow_spill=False)
    prop_cfg = JoinConfig(max_in_mem_records=300, adaptive_slack=True, allow_spill=True)

    r_tight = _run_config("unbounded_fixed_slack_2s", stream, tight_cfg, full_truth)
    r_wide = _run_config("unbounded_fixed_slack_15s", stream, wide_cfg, full_truth)
    r_prop = _run_config("proposed_adaptive_spill_join", stream, prop_cfg, full_truth)

    wide_peak = int(r_wide["peak_in_mem_records"])  # type: ignore[arg-type]
    prop_peak = int(r_prop["peak_in_mem_records"])  # type: ignore[arg-type]
    ram_reduction_pct = round(100.0 * (wide_peak - prop_peak) / max(1, wide_peak), 2)
    wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    return {
        "seed": seed,
        "total_events": len(stream),
        "batch_truth_pairs": len(full_truth),
        "ram_reduction_vs_wide_pct": ram_reduction_pct,
        "wall_clock_ms": wall_ms,
        "results": [r_tight, r_wide, r_prop],
    }


if __name__ == "__main__":
    print(json.dumps(run_benchmark(), indent=2))
