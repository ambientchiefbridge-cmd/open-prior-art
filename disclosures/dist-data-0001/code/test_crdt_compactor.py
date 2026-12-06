# Copyright 2026 ambientchiefbridge-cmd
# Licensed under the Apache License, Version 2.0 (see repository LICENSE).
"""Deterministic unit tests for Causal-Barrier Delta-State CRDT Compactor."""
from __future__ import annotations

import random
import unittest

import benchmark
from crdt_compactor import CausalBarrierReplica, CausalContext


class TestCausalBarrierCRDTCompactor(unittest.TestCase):
    def test_causal_context_out_of_order_cloud_compaction(self) -> None:
        ctx = CausalContext()
        for seq in (3, 5, 1, 4):
            ctx.add(("r0", seq))
        self.assertEqual(ctx.vv, {"r0": 1})
        self.assertEqual(ctx.cloud, {("r0", 3), ("r0", 4), ("r0", 5)})
        ctx.add(("r0", 2))
        self.assertEqual(ctx.vv, {"r0": 5})
        self.assertEqual(ctx.cloud, set())
        self.assertTrue(ctx.contains(("r0", 4)))
        self.assertFalse(ctx.contains(("r0", 6)))

    def test_semilattice_commutativity_associativity_idempotence(self) -> None:
        members = ["r0", "r1", "r2", "r3"]
        sources = {m: CausalBarrierReplica(m, members) for m in members}
        deltas = [
            sources["r0"].put("alpha", 1),
            sources["r1"].put("alpha", 2),
            sources["r2"].put("beta", "x"),
            sources["r0"].delete("beta"),
            sources["r3"].put("gamma", True),
            sources["r1"].delete("alpha"),
            sources["r2"].put("gamma", False),
        ]

        results: list[str] = []
        for seed in range(6):
            rng = random.Random(seed)
            replica = CausalBarrierReplica("observer", members)
            stream = deltas + deltas[:4]  # inject duplicates
            rng.shuffle(stream)
            for d in stream:
                replica.apply_delta(d.copy_for_wire())
            results.append(replica.state_sha256())
        self.assertEqual(len(set(results)), 1)

    def test_stability_watermark_reclaims_stable_tombstones_only(self) -> None:
        members = ["r0", "r1", "r2"]
        r0 = CausalBarrierReplica("r0", members, max_tombstones=10, eviction_grace_ticks=100)
        r1 = CausalBarrierReplica("r1", members, max_tombstones=10, eviction_grace_ticks=100)
        r2 = CausalBarrierReplica("r2", members, max_tombstones=10, eviction_grace_ticks=100)

        d_put = r0.put("k1", "v1", current_tick=1)
        r1.apply_delta(d_put.copy_for_wire(), current_tick=1)
        r2.apply_delta(d_put.copy_for_wire(), current_tick=1)

        d_del = r0.delete("k1", current_tick=2)
        r1.apply_delta(d_del.copy_for_wire(), current_tick=2)
        # r2 has NOT received d_del yet -> tombstone must be retained
        rep_lag = r0.run_compaction(current_tick=5)
        self.assertEqual(rep_lag.tombstones_after, 1)

        # Deliver d_del to r2, then propagate r1 and r2 updated vv vectors back to r0
        r2.apply_delta(d_del.copy_for_wire(), current_tick=6)
        d_ack1 = r1.put("heartbeat_r1", 1, current_tick=6)
        d_ack2 = r2.put("heartbeat_r2", 1, current_tick=6)
        r0.apply_delta(d_ack1.copy_for_wire(), current_tick=6)
        r0.apply_delta(d_ack2.copy_for_wire(), current_tick=6)

        rep_ok = r0.run_compaction(current_tick=7)
        self.assertEqual(rep_ok.tombstones_reclaimed, 1)
        self.assertEqual(rep_ok.tombstones_after, 0)

    def test_partition_eviction_and_zombie_delta_rejection(self) -> None:
        members = ["r0", "r1", "r2"]
        r0 = CausalBarrierReplica("r0", members, max_tombstones=2, eviction_grace_ticks=10)
        r1 = CausalBarrierReplica("r1", members, max_tombstones=2, eviction_grace_ticks=10)
        r2 = CausalBarrierReplica("r2", members, max_tombstones=2, eviction_grace_ticks=10)

        stale_put = r2.put("victim", "ghost", current_tick=1)
        r0.apply_delta(stale_put.copy_for_wire(), current_tick=1)
        r1.apply_delta(stale_put.copy_for_wire(), current_tick=1)

        # r2 partitions; r0 & r1 delete 3 keys (> max_tombstones=2)
        for i, key in enumerate(("victim", "tmp1", "tmp2"), start=2):
            dp = r0.put(key, i, current_tick=i)
            r1.apply_delta(dp.copy_for_wire(), current_tick=i)
            dd = r0.delete(key, current_tick=i + 1)
            r1.apply_delta(dd.copy_for_wire(), current_tick=i + 1)
        # Sync r1 heartbeat back to r0
        r0.apply_delta(r1.put("keep", "ok", current_tick=15).copy_for_wire(), current_tick=15)

        rep = r0.run_compaction(current_tick=25)
        self.assertIn("r2", rep.evicted_now)
        self.assertGreater(rep.tombstones_reclaimed, 0)

        # Replay stale delta from evicted r2 -> rejected cleanly with RESYNC_REQUIRED
        outcome = r0.apply_delta(stale_put.copy_for_wire(), current_tick=26)
        self.assertEqual(outcome.status, "RESYNC_REQUIRED")
        self.assertNotIn("victim", r0.materialized_view())

    def test_snapshot_resync_prevents_resurrection_and_keeps_post_barrier_writes(self) -> None:
        members = ["r0", "r1", "r2"]
        r0 = CausalBarrierReplica("r0", members, max_tombstones=1, eviction_grace_ticks=5)
        r1 = CausalBarrierReplica("r1", members, max_tombstones=1, eviction_grace_ticks=5)
        r2 = CausalBarrierReplica("r2", members, max_tombstones=1, eviction_grace_ticks=5)

        d0 = r0.put("legacy", "old", current_tick=1)
        r1.apply_delta(d0.copy_for_wire(), current_tick=1)
        r2.apply_delta(d0.copy_for_wire(), current_tick=1)

        # Partition r2; r0 and r1 delete legacy and compact
        for idx, k in enumerate(("legacy", "k2"), start=2):
            dp = r0.put(k, idx, current_tick=idx)
            r1.apply_delta(dp.copy_for_wire(), current_tick=idx)
            dd = r0.delete(k, current_tick=idx + 1)
            r1.apply_delta(dd.copy_for_wire(), current_tick=idx + 1)
        r0.apply_delta(r1.put("live", "yes", current_tick=10).copy_for_wire(), current_tick=10)
        r1.run_compaction(current_tick=20)
        r0.run_compaction(current_tick=20)
        self.assertIn("r2", r0.evicted_members)

        # Partitioned r2 executes a concurrent post-barrier write while still holding old pre-barrier "legacy"
        r2.put("r2_only", "fresh", current_tick=18)

        snap = r0.export_snapshot()
        resync_delta = r2.install_snapshot(snap, current_tick=21)
        self.assertNotIn("legacy", r2.materialized_view())
        self.assertEqual(r2.materialized_view().get("r2_only"), "fresh")

        assert resync_delta is not None
        out0 = r0.apply_delta(resync_delta.copy_for_wire(), current_tick=22)
        out1 = r1.apply_delta(resync_delta.copy_for_wire(), current_tick=22)
        self.assertEqual(out0.status, "APPLIED")
        self.assertEqual(out1.status, "APPLIED")
        self.assertEqual(r0.state_sha256(), r1.state_sha256())
        self.assertEqual(r1.state_sha256(), r2.state_sha256())
        self.assertNotIn("legacy", r0.materialized_view())
        self.assertEqual(r0.materialized_view().get("r2_only"), "fresh")

    def test_concurrent_add_wins_over_delete_and_deterministic_tie_break(self) -> None:
        members = ["a", "b"]
        ra = CausalBarrierReplica("a", members)
        rb = CausalBarrierReplica("b", members)
        init = ra.put("k", "v0")
        rb.apply_delta(init.copy_for_wire())

        # Concurrent delete on ra vs put on rb
        d_del = ra.delete("k")
        d_put = rb.put("k", "v_rb")
        ra.apply_delta(d_put.copy_for_wire())
        rb.apply_delta(d_del.copy_for_wire())
        self.assertEqual(ra.materialized_view()["k"], "v_rb")
        self.assertEqual(rb.materialized_view()["k"], "v_rb")

    def test_deterministic_benchmark_convergence_and_reduction(self) -> None:
        res1 = benchmark.run_benchmark()
        res2 = benchmark.run_benchmark()
        self.assertEqual(res1["compacted_state_sha256"], res2["compacted_state_sha256"])
        self.assertTrue(res1["all_5_replicas_converged"])
        self.assertTrue(res1["partition_write_preserved"])
        self.assertTrue(res1["exact_equivalence_with_uncompacted_crdt"])
        self.assertEqual(res1["resurrected_deleted_keys"], 0)
        self.assertGreaterEqual(res1["tombstone_reduction_pct"], 80.0)


if __name__ == "__main__":
    unittest.main()
