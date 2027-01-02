# Copyright 2027 Open Prior Art Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Deterministic unittest suite for ai-infra-0009."""
from __future__ import annotations

import unittest

from benchmark import run_benchmark
from prefill_decode_scheduler import (
    InferenceRequest,
    KVBlockPool,
    SchedulerConfig,
    count_contiguous_runs,
    run_simulation,
)


class TestPrefillDecodeScheduler(unittest.TestCase):
    def test_kv_compaction_reduces_fragmentation_and_preserves_exact_checksums(self) -> None:
        pool = KVBlockPool(total_blocks=40, max_sg_runs_per_req=4)
        # Create checkerboard fragmentation across all 40 slots: allocate 40, free evens.
        for rid in range(1, 41):
            ok, reason = pool.allocate_blocks(rid, 1)
            self.assertTrue(ok, reason)
        for rid in range(1, 41, 2):
            pool.free_req(rid)
        before_frag = pool.fragmentation_ratio()
        self.assertGreater(before_frag, 0.9)
        self.assertEqual(pool.verify_integrity(), 0)

        moved = pool.compact_bounded(max_migrations=10)
        self.assertGreater(moved, 0)
        self.assertLessEqual(moved, 10)
        self.assertLess(pool.fragmentation_ratio(), before_frag)
        self.assertEqual(pool.verify_integrity(), 0)
        # Complete compaction consolidates free tail into one contiguous 20-block run.
        pool.compact_bounded(max_migrations=20)
        ok_big, reason_big = pool.allocate_blocks(99, 10)
        self.assertTrue(ok_big, reason_big)
        self.assertEqual(count_contiguous_runs(pool.req_blocks[99]), 1)
        self.assertEqual(pool.verify_integrity(), 0)

    def test_zero_kv_pool_deadlock_under_severe_memory_oversubscription(self) -> None:
        cfg = SchedulerConfig(total_kv_blocks=64, block_size=16, decode_reserve_blocks=8, max_sg_runs_per_req=3)
        reqs = [
            InferenceRequest(
                req_id=i + 1,
                arrival_ms=float(i * 2),
                prompt_len=320 if i % 2 == 0 else 128,
                decode_len=32,
                ttft_slo_ms=400.0,
                tpot_slo_ms=40.0,
                is_short=(i % 2 != 0),
            )
            for i in range(24)
        ]
        m = run_simulation("slack_preempt_compact", reqs, cfg)
        self.assertEqual(m.completed_reqs, len(reqs))
        self.assertEqual(m.deadlock_events, 0)
        self.assertEqual(m.kv_integrity_errors, 0)
        self.assertEqual(m.leaked_blocks, 0)

    def test_ttft_slack_preemption_protects_interactive_short_prompts_without_kv_discard(self) -> None:
        cfg = SchedulerConfig(total_kv_blocks=256, block_size=16, token_budget_per_step=256)
        reqs = [
            InferenceRequest(1, 0.0, 1536, 16, 1200.0, 50.0, False),
            InferenceRequest(2, 0.0, 1536, 16, 1200.0, 50.0, False),
            InferenceRequest(3, 5.0, 64, 16, 120.0, 40.0, True),
            InferenceRequest(4, 12.0, 64, 16, 120.0, 40.0, True),
        ]
        m_fcfs = run_simulation("fcfs_no_chunk", reqs, cfg)
        m_slack = run_simulation("slack_preempt_compact", reqs, cfg)
        self.assertLess(m_slack.short_p99_ttft_ms, m_fcfs.short_p99_ttft_ms)
        self.assertGreater(m_slack.prefill_preemptions, 0)
        self.assertEqual(m_slack.kv_evictions, 0)
        self.assertEqual(m_slack.kv_integrity_errors, 0)

    def test_bounded_compaction_enforces_per_step_migration_cap(self) -> None:
        pool = KVBlockPool(total_blocks=64, max_sg_runs_per_req=8)
        for rid in range(1, 41):
            ok, _ = pool.allocate_blocks(rid, 1)
            self.assertTrue(ok)
        for rid in range(1, 41, 2):
            pool.free_req(rid)
        moved_step1 = pool.compact_bounded(max_migrations=4)
        self.assertEqual(moved_step1, 4)
        self.assertEqual(pool.total_migrations, 4)
        self.assertEqual(pool.verify_integrity(), 0)
        moved_zero = pool.compact_bounded(max_migrations=0)
        self.assertEqual(moved_zero, 0)

    def test_benchmark_full_mechanism_beats_fcfs_static_and_no_compact_baselines(self) -> None:
        summary = run_benchmark(num_reqs=240, seed=20270102)
        by_pol = {r["policy"]: r for r in summary["results"]}
        fcfs = by_pol["fcfs_no_chunk"]
        static = by_pol["static_chunked"]
        slack_nc = by_pol["slack_no_compact"]
        full = by_pol["slack_preempt_compact"]

        self.assertEqual(full["completed_reqs"], 240)
        self.assertEqual(full["deadlock_events"], 0)
        self.assertEqual(full["kv_integrity_errors"], 0)
        self.assertEqual(full["leaked_blocks"], 0)
        self.assertLess(full["short_p99_ttft_ms"], fcfs["short_p99_ttft_ms"])
        self.assertLess(full["short_p99_ttft_ms"], static["short_p99_ttft_ms"])
        self.assertLess(full["short_p99_ttft_ms"], slack_nc["short_p99_ttft_ms"])
        self.assertLess(full["p99_ttft_ms"], static["p99_ttft_ms"])
        self.assertLess(full["p99_ttft_ms"], slack_nc["p99_ttft_ms"])
        self.assertLess(full["sg_limit_misses"], static["sg_limit_misses"])
        self.assertLess(full["sg_limit_misses"], slack_nc["sg_limit_misses"])
        self.assertLess(full["p99_tpot_ms"], fcfs["p99_tpot_ms"])
        self.assertGreater(full["goodput_rps"], fcfs["goodput_rps"])
        self.assertGreater(full["goodput_rps"], static["goodput_rps"])
        self.assertLess(full["total_time_ms"], slack_nc["total_time_ms"])

    def test_edge_cases_boundary_block_sizes_oversized_request_and_config_validation(self) -> None:
        cfg = SchedulerConfig(total_kv_blocks=32, block_size=16, decode_reserve_blocks=4)
        reqs = [
            InferenceRequest(1, 0.0, 512, 64, 500.0, 40.0, False),  # 36 blocks > 32 -> rejected
            InferenceRequest(2, 0.0, 16, 16, 120.0, 40.0, True),    # exact 2-block boundary
        ]
        m = run_simulation("slack_preempt_compact", reqs, cfg)
        self.assertEqual(m.rejected_oversized, 1)
        self.assertEqual(m.completed_reqs, 1)
        self.assertEqual(m.leaked_blocks, 0)
        self.assertEqual(m.kv_integrity_errors, 0)

        with self.assertRaises(ValueError):
            SchedulerConfig(total_kv_blocks=16)
        with self.assertRaises(ValueError):
            SchedulerConfig(max_sg_runs_per_req=1)
        with self.assertRaises(ValueError):
            SchedulerConfig(frag_high_watermark=1.2)
        with self.assertRaises(ValueError):
            SchedulerConfig(decode_reserve_blocks=1)
        with self.assertRaises(ValueError):
            run_simulation("unknown_policy", [], cfg)


if __name__ == "__main__":
    unittest.main()
