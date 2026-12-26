# SPDX-License-Identifier: Apache-2.0
"""Unit tests for dist-data-0009 adaptive WAL group committer."""
from __future__ import annotations

import hashlib
import unittest

from wal_group_committer import (
    AdaptiveWindowPolicy,
    CommitEpochBarrier,
    CommitterConfig,
    EpochBarrierLedger,
    FsyncEstimator,
    WriteRecord,
    generate_workload,
    simulate_wal_policy,
    verify_epoch_chain,
)


def _mk_record(lsn: int, arrival_ms: float = 0.0, size: int = 1024) -> WriteRecord:
    digest = hashlib.sha256(f"rec-{lsn}".encode("ascii")).hexdigest()
    return WriteRecord(lsn=lsn, arrival_ms=arrival_ms, payload_bytes=size, tenant_id="t0", payload_digest=digest)


class TestWalGroupCommitter(unittest.TestCase):
    def test_monotonic_epoch_barriers_and_hash_chain(self) -> None:
        ledger = EpochBarrierLedger()
        recs_by_epoch: dict[int, list[WriteRecord]] = {}
        for ep_idx, start_lsn in enumerate((1, 4, 6), start=1):
            count = 3 if ep_idx == 1 else (2 if ep_idx == 2 else 4)
            recs = [_mk_record(start_lsn + k, arrival_ms=float(start_lsn + k)) for k in range(count)]
            barrier = ledger.register_epoch(recs, flush_start_ms=float(ep_idx), predicted_end_ms=float(ep_idx + 1))
            ledger.attach_records(barrier.epoch_id, [(r, r.arrival_ms) for r in recs])
            recs_by_epoch[barrier.epoch_id] = recs
            released = ledger.complete_epoch(barrier.epoch_id, actual_end_ms=float(ep_idx + 1))
            self.assertEqual(len(released), 1)

        self.assertTrue(verify_epoch_chain(ledger.released_barriers, recs_by_epoch))

        # Tampering with one epoch hash invalidates chain verification.
        b0 = ledger.released_barriers[0]
        tampered = CommitEpochBarrier(
            epoch_id=b0.epoch_id,
            start_lsn=b0.start_lsn,
            end_lsn=b0.end_lsn,
            record_count=b0.record_count,
            batch_bytes=b0.batch_bytes,
            flush_start_ms=b0.flush_start_ms,
            flush_end_ms=b0.flush_end_ms,
            prev_epoch_hash=b0.prev_epoch_hash,
            epoch_hash="f" * 64,
        )
        self.assertFalse(verify_epoch_chain([tampered, *ledger.released_barriers[1:]], recs_by_epoch))

    def test_adaptive_reduces_fsyncs_and_bounds_p99_under_bursty_jitter(self) -> None:
        cfg = CommitterConfig()
        workload = generate_workload("bursty_jitter_mixed", seed=20261226, num_writes=6000)
        imm = simulate_wal_policy(workload, "immediate_fsync", cfg=cfg)
        fix = simulate_wal_policy(workload, "fixed_window", cfg=cfg, immediate_fsync_count=imm["fsync_count"])
        adp = simulate_wal_policy(workload, "adaptive_group_commit", cfg=cfg, immediate_fsync_count=imm["fsync_count"])

        self.assertGreaterEqual(adp["fsync_reduction_vs_immediate_pct"], 50.0)
        self.assertLess(adp["p99_latency_ms"], fix["p99_latency_ms"])
        self.assertLess(adp["p99_latency_ms"], imm["p99_latency_ms"])
        self.assertEqual(adp["durability_order_violations"], 0)
        self.assertTrue(adp["epoch_chain_valid"])

    def test_jitter_spike_collapses_batch_window(self) -> None:
        cfg = CommitterConfig()
        est = FsyncEstimator(cfg)
        policy = AdaptiveWindowPolicy(cfg)
        steady_win = policy.compute_window_ms(est, inflight_bytes=16_384, iat_ewma_ms=0.2)
        self.assertGreater(steady_win, 1.0)

        # Inject a single large disk-stall observation and confirm fast upward reaction.
        est.observe(14.0)
        spiked_win = policy.compute_window_ms(est, inflight_bytes=16_384, iat_ewma_ms=0.2)
        self.assertEqual(spiked_win, 0.0)

        # Subsequent healthy flushes gradually recover the window.
        for _ in range(40):
            est.observe(0.9)
        recovered_win = policy.compute_window_ms(est, inflight_bytes=16_384, iat_ewma_ms=0.2)
        self.assertGreater(recovered_win, 1.0)

    def test_inflight_byte_backpressure_bounds_peak_memory(self) -> None:
        cfg = CommitterConfig(soft_inflight_bytes=65_536, max_inflight_bytes=196_608)
        workload = generate_workload("sustained_stall_overload", seed=20261227, num_writes=3000)
        max_rec = max(r.payload_bytes for r in workload)
        adp = simulate_wal_policy(workload, "adaptive_group_commit", cfg=cfg)

        self.assertEqual(adp["total_writes"], 3000)
        self.assertEqual(adp["durability_order_violations"], 0)
        self.assertTrue(adp["epoch_chain_valid"])
        self.assertGreater(adp["backpressure_events"], 0)
        self.assertLessEqual(adp["peak_inflight_bytes"], cfg.max_inflight_bytes + max_rec)

    def test_out_of_order_device_completion_respects_epoch_barrier(self) -> None:
        ledger = EpochBarrierLedger()
        recs_1 = [_mk_record(1, 0.0), _mk_record(2, 0.2)]
        recs_2 = [_mk_record(3, 0.4), _mk_record(4, 0.5)]
        b1 = ledger.register_epoch(recs_1, flush_start_ms=0.5, predicted_end_ms=3.0)
        b2 = ledger.register_epoch(recs_2, flush_start_ms=0.6, predicted_end_ms=1.2)
        ledger.attach_records(b1.epoch_id, [(r, r.arrival_ms) for r in recs_1])
        ledger.attach_records(b2.epoch_id, [(r, r.arrival_ms) for r in recs_2])

        # Epoch 2 finishes on the device before epoch 1: nothing may release yet.
        early = ledger.complete_epoch(b2.epoch_id, actual_end_ms=1.2)
        self.assertEqual(early, [])

        # When epoch 1 completes at 3.5 ms, both epochs release in strict order at >= 3.5 ms.
        both = ledger.complete_epoch(b1.epoch_id, actual_end_ms=3.5)
        self.assertEqual([b.epoch_id for b, _ in both], [1, 2])
        flat = [c for _, cs in both for c in cs]
        self.assertEqual([c.lsn for c in flat], [1, 2, 3, 4])
        self.assertTrue(all(c.durable_at_ms >= 3.5 for c in flat))
        self.assertTrue(verify_epoch_chain(ledger.released_barriers, {1: recs_1, 2: recs_2}))

    def test_empty_single_write_and_config_validation(self) -> None:
        empty = simulate_wal_policy([], "adaptive_group_commit")
        self.assertEqual(empty["total_writes"], 0)
        self.assertTrue(empty["epoch_chain_valid"])

        single = simulate_wal_policy([_mk_record(1, arrival_ms=1.0, size=512)], "adaptive_group_commit")
        self.assertEqual(single["total_writes"], 1)
        self.assertEqual(single["fsync_count"], 1)
        self.assertEqual(single["durability_order_violations"], 0)
        self.assertTrue(single["epoch_chain_valid"])

        with self.assertRaises(ValueError):
            CommitterConfig(sla_p99_ms=0.0)
        with self.assertRaises(ValueError):
            CommitterConfig(soft_inflight_bytes=200_000, max_inflight_bytes=100_000)
        with self.assertRaises(ValueError):
            CommitterConfig(alpha_up=0.1, alpha_down=0.3)
        with self.assertRaises(ValueError):
            simulate_wal_policy([_mk_record(1)], "nonexistent_policy")


if __name__ == "__main__":
    unittest.main()
