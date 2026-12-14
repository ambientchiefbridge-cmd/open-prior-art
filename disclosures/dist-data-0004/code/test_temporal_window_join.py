# Copyright 2026 Ambient Chief Bridge / Open Prior Art Archive
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Deterministic verification suite for memory-bounded streaming temporal joins."""
from __future__ import annotations

import random
import unittest

from benchmark import generate_three_phase_stream, run_benchmark
from temporal_window_join import (
    JoinConfig,
    SpillableTemporalWindowJoin,
    StreamEvent,
    batch_reference_join,
)


class TestSpillableTemporalWindowJoin(unittest.TestCase):
    def test_exact_batch_equivalence_under_heavy_spilling(self) -> None:
        rng = random.Random(101)
        events = []
        seq = 0
        for idx in range(500):
            ts_l = idx * 0.4 + rng.uniform(-0.8, 0.8)
            ts_r = ts_l + rng.uniform(-4.5, 4.5)
            key = rng.randint(0, 60)
            seq += 1
            events.append(StreamEvent("L", key, ts_l, seq))
            seq += 1
            events.append(StreamEvent("R", key, ts_r, seq))
        # Out-of-order shuffle within 8 seconds while wide slack prevents any late drop
        shuffled = sorted(events, key=lambda e: e.event_ts + rng.uniform(0.0, 6.0))
        cfg = JoinConfig(max_in_mem_records=64, adaptive_slack=False, fixed_slack_s=15.0, allow_spill=True)
        with SpillableTemporalWindowJoin(cfg) as eng:
            for ev in shuffled:
                eng.process_event(ev)
            got_list = eng.finalize()
            self.assertGreater(eng.spill_runs_created, 5)
            self.assertLessEqual(eng.peak_in_mem_records, 65)
            self.assertEqual(eng.late_drops, 0)
        truth = batch_reference_join(shuffled, cfg.w_before_s, cfg.w_after_s)
        self.assertEqual(len(got_list), len(set(got_list)))
        self.assertEqual(set(got_list), truth)

    def test_strict_memory_cap_enforcement_under_skew_burst(self) -> None:
        stream = generate_three_phase_stream(seed=202, pairs_per_phase=600)
        cfg = JoinConfig(max_in_mem_records=140, adaptive_slack=True, allow_spill=True)
        with SpillableTemporalWindowJoin(cfg) as eng:
            for ev in stream:
                eng.process_event(ev)
            eng.finalize()
            self.assertLessEqual(eng.peak_in_mem_records, 141)
            self.assertGreaterEqual(eng.spill_runs_created, 6)
            self.assertGreater(eng.spill_runs_reclaimed, 0)

    def test_adaptive_watermark_slack_expands_and_recovers(self) -> None:
        stream = generate_three_phase_stream(seed=303, pairs_per_phase=1200)
        cfg = JoinConfig(max_in_mem_records=400, adaptive_slack=True, allow_spill=True)
        slacks = [[], [], []]
        with SpillableTemporalWindowJoin(cfg) as eng:
            for idx, ev in enumerate(stream):
                eng.process_event(ev)
                ph = min(2, (idx * 3) // len(stream))
                slacks[ph].append(eng.wm.current_slack)
            eng.finalize()
        m0 = sum(slacks[0]) / len(slacks[0])
        m1 = sum(slacks[1]) / len(slacks[1])
        m2 = sum(slacks[2]) / len(slacks[2])
        self.assertGreater(m1, m0 + 2.5)
        self.assertLess(m2, m1 - 1.0)

    def test_exact_accepted_event_equivalence_with_late_drops(self) -> None:
        stream = generate_three_phase_stream(seed=404, pairs_per_phase=500)
        cfg = JoinConfig(max_in_mem_records=120, adaptive_slack=True, allow_spill=True)
        accepted = []
        with SpillableTemporalWindowJoin(cfg) as eng:
            for ev in stream:
                before = eng.accepted_events
                eng.process_event(ev)
                if eng.accepted_events > before:
                    accepted.append(ev)
            out = eng.finalize()
        self.assertEqual(len(out), len(set(out)))
        self.assertEqual(set(out), batch_reference_join(accepted, cfg.w_before_s, cfg.w_after_s))

    def test_asymmetric_window_and_boundary_inclusivity(self) -> None:
        events = [
            StreamEvent("L", 5, 100.0, 1),
            StreamEvent("R", 5, 98.0, 2),   # exact -2.0 s boundary (included)
            StreamEvent("R", 5, 106.0, 3),  # exact +6.0 s boundary (included)
            StreamEvent("R", 5, 97.99, 4),  # outside before
            StreamEvent("R", 5, 106.01, 5), # outside after
        ]
        cfg = JoinConfig(w_before_s=2.0, w_after_s=6.0, max_in_mem_records=2, allow_spill=True)
        with SpillableTemporalWindowJoin(cfg) as eng:
            for ev in events:
                eng.process_event(ev)
            pairs = eng.finalize()
        self.assertEqual(set(pairs), {(1, 2), (1, 3)})

    def test_benchmark_determinism_and_dominance(self) -> None:
        b1 = run_benchmark(seed=20261214)
        b2 = run_benchmark(seed=20261214)
        self.assertEqual(b1["results"], b2["results"])
        rows = {r["engine"]: r for r in b1["results"]}  # type: ignore[index]
        tight = rows["unbounded_fixed_slack_2s"]
        wide = rows["unbounded_fixed_slack_15s"]
        prop = rows["proposed_adaptive_spill_join"]
        self.assertTrue(prop["accepted_exact_match"])
        self.assertEqual(prop["duplicate_pairs"], 0)
        self.assertLessEqual(int(prop["peak_in_mem_records"]), 601)
        self.assertGreater(float(b1["ram_reduction_vs_wide_pct"]), 55.0)
        self.assertGreater(float(prop["recall"]), float(tight["recall"]) + 0.10)
        self.assertGreater(int(wide["peak_in_mem_records"]), int(prop["peak_in_mem_records"]))


if __name__ == "__main__":
    unittest.main()
