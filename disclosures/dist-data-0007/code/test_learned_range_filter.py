# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Open Prior Art Archive (ambientchiefbridge-cmd)
"""Deterministic unit tests for drift-guarded learned range filters."""
from __future__ import annotations

import random
import unittest

from learned_range_filter import (
    PointBloomBaseline,
    PrefixBloomBaseline,
    ShadowFilterController,
    build_static_cdf_filter,
)


def _has_key(sorted_keys: list[int], lo: int, hi: int) -> bool:
    import bisect

    idx = bisect.bisect_left(sorted_keys, lo)
    return idx < len(sorted_keys) and sorted_keys[idx] <= hi


class TestLearnedRangeFilter(unittest.TestCase):
    def setUp(self) -> None:
        rng = random.Random(20261220)
        keys: set[int] = set()
        self.gaps: list[tuple[int, int]] = []
        # 8 skewed regions x 96 keys = 768 keys: dense run followed by wide empty gap to outlier.
        for r in range(8):
            base = r * 5_000_000 + 100_000
            for i in range(95):
                keys.add(base + i * 10 + rng.randrange(0, 5))
            keys.add(base + 2_000_000)
            self.gaps.append((base + 1_000, base + 4_500))
        self.keys = sorted(keys)

    def test_zero_false_negatives_exhaustive_and_random(self) -> None:
        flt = build_static_cdf_filter(self.keys, num_bits=9216, num_segments=48)
        for k in self.keys:
            self.assertTrue(flt.may_contain_range(k, k))
            self.assertTrue(flt.may_contain_range(k - 10, k + 10))
        rng = random.Random(7)
        for _ in range(3000):
            lo = rng.randrange(0, 620_000_000)
            hi = lo + rng.randrange(0, 2_000_000)
            if _has_key(self.keys, lo, hi):
                self.assertTrue(flt.may_contain_range(lo, hi))

    def test_monotone_key_projection_across_segments(self) -> None:
        flt = build_static_cdf_filter(self.keys, num_bits=9216, num_segments=48)
        probe_points = sorted(set(self.keys + list(flt.knots) + [0, self.keys[0] - 1, self.keys[-1] + 1, self.keys[-1] + 1000]))
        prev = -1
        for p in probe_points:
            cur = flt.map_key(p)
            self.assertGreaterEqual(cur, prev)
            self.assertGreaterEqual(cur, 0)
            self.assertLess(cur, flt.num_bits)
            prev = cur

    def test_drift_guard_triggers_shadow_rebuild_and_cuts_post_shift_fpr(self) -> None:
        num_bits = 4096
        static_f = build_static_cdf_filter(self.keys, num_bits=num_bits, num_segments=32)
        ctrl = ShadowFilterController(
            self.keys,
            num_bits=num_bits,
            num_segments=32,
            fp_weight=0.82,
            target_fpr=0.02,
            fpr_margin=0.04,
            cooldown_queries=120,
            keys_per_tick=128,
            min_improvement_margin=0.01,
        )
        rng = random.Random(101)
        g_lo, g_hi = self.gaps[2]
        for _ in range(1200):
            w = 250
            lo = rng.randrange(g_lo, g_hi - w)
            hi = lo + w
            pred = ctrl.may_contain_range(lo, hi)
            present = _has_key(self.keys, lo, hi)
            self.assertFalse(present and not pred)
            ctrl.record_outcome(lo, hi, pred, present)
            ctrl.advance_background(ticks=1)

        eval_static_fp = 0
        eval_ctrl_fp = 0
        for _ in range(400):
            w = 250
            lo = rng.randrange(g_lo, g_hi - w)
            hi = lo + w
            if static_f.may_contain_range(lo, hi):
                eval_static_fp += 1
            if ctrl.may_contain_range(lo, hi):
                eval_ctrl_fp += 1

        self.assertGreaterEqual(ctrl.stats.rebuilds_triggered, 1)
        self.assertGreaterEqual(ctrl.stats.swaps_accepted, 1)
        self.assertLess(eval_ctrl_fp, eval_static_fp)

    def test_zero_stall_incremental_shadow_build_and_atomic_swap(self) -> None:
        ctrl = ShadowFilterController(
            self.keys,
            num_bits=9216,
            num_segments=48,
            target_fpr=0.01,
            fpr_margin=0.02,
            cooldown_queries=80,
            keys_per_tick=120,
            min_improvement_margin=0.0,
        )
        # Force synthetic FP heat strictly inside gap 0 to trigger incremental shadow build.
        g_lo, g_hi = self.gaps[0]
        for i in range(160):
            q_lo = g_lo + (i % 20) * 100
            ctrl.record_outcome(q_lo, q_lo + 50, True, False)
        self.assertIsNotNone(ctrl.shadow_job)
        gen_before = ctrl.stats.generation
        self.assertTrue(ctrl.may_contain_range(self.keys[0], self.keys[0]))
        # One tick should not finish 768 keys with keys_per_tick=120.
        swapped_early = ctrl.advance_background(ticks=1)
        self.assertFalse(swapped_early)
        self.assertEqual(ctrl.stats.generation, gen_before)
        # Finish remaining ticks until swap completes.
        swapped_final = False
        for _ in range(10):
            if ctrl.advance_background(ticks=1):
                swapped_final = True
                break
        self.assertTrue(swapped_final)
        self.assertIsNone(ctrl.shadow_job)
        self.assertEqual(ctrl.stats.generation, gen_before + 1)

    def test_hysteresis_and_cooldown_prevent_thrashing(self) -> None:
        ctrl = ShadowFilterController(
            self.keys,
            num_bits=9216,
            num_segments=48,
            target_fpr=0.02,
            fpr_margin=0.02,
            cooldown_queries=300,
            min_improvement_margin=0.05,
        )
        # Queries centered directly on actual stored keys cannot be pruned (irreducible overlap).
        # Hysteresis rejects unimproving candidates and backs off cooldown.
        for i in range(1000):
            k = self.keys[i % len(self.keys)]
            ctrl.record_outcome(k, k, True, False)
            ctrl.advance_background(ticks=2)
        self.assertLessEqual(ctrl.stats.rebuilds_triggered, 4)
        self.assertEqual(ctrl.stats.swaps_accepted, 0)
        self.assertGreaterEqual(ctrl.stats.swaps_rejected, 1)

    def test_outperforms_point_and_prefix_bloom_with_zero_fn(self) -> None:
        num_bits = 9216
        pb = PointBloomBaseline(self.keys, num_bits, max_enum_width=64)
        prb = PrefixBloomBaseline(self.keys, num_bits, prefix_shift=12)
        static_cdf = build_static_cdf_filter(self.keys, num_bits, num_segments=48)
        adaptive = ShadowFilterController(
            self.keys,
            num_bits=num_bits,
            num_segments=48,
            fp_weight=0.82,
            target_fpr=0.02,
            fpr_margin=0.04,
            cooldown_queries=120,
            keys_per_tick=128,
            min_improvement_margin=0.01,
        )
        rng = random.Random(2026)
        hot_gaps = [self.gaps[0], self.gaps[3]]
        for _ in range(900):
            g_lo, g_hi = hot_gaps[rng.randrange(len(hot_gaps))]
            lo = rng.randrange(g_lo, g_hi - 300)
            hi = lo + 300
            pred = adaptive.may_contain_range(lo, hi)
            adaptive.record_outcome(lo, hi, pred, _has_key(self.keys, lo, hi))
            adaptive.advance_background(ticks=1)

        fp_pb = fp_prb = fp_static = fp_adapt = 0
        for _ in range(600):
            g_lo, g_hi = hot_gaps[rng.randrange(len(hot_gaps))]
            lo = rng.randrange(g_lo, g_hi - 300)
            hi = lo + 300
            self.assertFalse(_has_key(self.keys, lo, hi))
            fp_pb += int(pb.may_contain_range(lo, hi))
            fp_prb += int(prb.may_contain_range(lo, hi))
            fp_static += int(static_cdf.may_contain_range(lo, hi))
            fp_adapt += int(adaptive.may_contain_range(lo, hi))

        self.assertLess(fp_adapt, fp_pb)
        self.assertLess(fp_adapt, fp_prb)
        self.assertLess(fp_adapt, fp_static)

        for k in self.keys[:200]:
            self.assertTrue(pb.may_contain_range(k, k + 10))
            self.assertTrue(prb.may_contain_range(k, k + 10))
            self.assertTrue(static_cdf.may_contain_range(k, k + 10))
            self.assertTrue(adaptive.may_contain_range(k, k + 10))

    def test_edge_cases_empty_single_duplicate_and_inverted_ranges(self) -> None:
        empty_f = build_static_cdf_filter([], num_bits=256)
        self.assertFalse(empty_f.may_contain_range(0, 1000))

        single_f = build_static_cdf_filter([42, 42, 42], num_bits=256)
        self.assertTrue(single_f.may_contain_range(42, 42))
        self.assertTrue(single_f.may_contain_range(0, 100))
        self.assertFalse(single_f.may_contain_range(0, 41))
        self.assertFalse(single_f.may_contain_range(43, 100))

        tiny_f = build_static_cdf_filter(list(range(0, 1000, 3)), num_bits=64, num_segments=8)
        for k in range(0, 1000, 3):
            self.assertTrue(tiny_f.may_contain_range(k, k))
        self.assertFalse(tiny_f.may_contain_range(500, 100))  # Inverted range


if __name__ == "__main__":
    unittest.main()
