# Copyright 2026 ambientchiefbridge-cmd
# Licensed under the Apache License, Version 2.0 (see repository LICENSE).
"""Deterministic unittest suite for crypto-verif-0002 Hierarchical RDP Budget
Ledger with Atomic Reservation Leases and Zero-Leakage Rollback.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import unittest

import numpy as np

from benchmark import run_benchmark
from rdp_ledger import (
    BudgetExhaustedError,
    DEFAULT_ORDERS,
    HierarchicalRDPLedger,
    RollbackForbiddenError,
    rdp_gaussian,
    rdp_laplace,
    rdp_subsampled_gaussian,
    rdp_to_eps,
)


class TestRDPLedger(unittest.TestCase):
    def test_exact_rdp_mechanisms_and_conversion_tightness(self) -> None:
        g = rdp_gaussian(sigma_rel=4.0)
        for idx, alpha in enumerate(DEFAULT_ORDERS):
            self.assertAlmostEqual(g[idx], alpha / 32.0, places=12)

        lap = rdp_laplace(scale_rel=3.0)
        self.assertTrue(np.all(lap > 0.0))
        self.assertTrue(np.all(np.diff(lap) >= -1e-12))

        sub = rdp_subsampled_gaussian(q=0.1, sigma_rel=1.5)
        full = rdp_gaussian(sigma_rel=1.5)
        self.assertTrue(np.all(sub < full))

        eps_balle, _ = rdp_to_eps(sub * 10.0, delta=1e-6, method="balle2020")
        eps_mironov, _ = rdp_to_eps(sub * 10.0, delta=1e-6, method="mironov2017")
        self.assertGreater(eps_balle, 0.0)
        self.assertLessEqual(eps_balle, eps_mironov)

    def test_concurrent_threads_zero_overspend(self) -> None:
        ledger = HierarchicalRDPLedger(root_eps_max=1.0, root_delta=1e-6, root_composition="sequential")
        ledger.add_node("worker_pool", "root", eps_max=1.0, composition="sequential")
        vec = rdp_gaussian(sigma_rel=8.0)

        def worker(i: int) -> bool:
            try:
                lid = ledger.reserve_lease("worker_pool", vec, ttl_s=10.0, query_tag=f"c-{i}")
                ledger.mark_data_touched(lid)
                ledger.commit_lease(lid)
                return True
            except BudgetExhaustedError:
                return False

        with ThreadPoolExecutor(max_workers=12) as pool:
            outcomes = list(pool.map(worker, range(120)))

        self.assertGreater(sum(1 for x in outcomes if x), 0)
        self.assertLess(sum(1 for x in outcomes if x), 120)
        self.assertLessEqual(ledger.current_eps("root"), 1.0 + 1e-9)
        self.assertTrue(ledger.verify_audit_chain())

    def test_zero_leakage_rollback_and_post_touch_barrier(self) -> None:
        ledger = HierarchicalRDPLedger(root_eps_max=1.0, root_delta=1e-6, root_composition="sequential")
        ledger.add_node("t1", "root", eps_max=1.0, composition="sequential")
        vec = rdp_gaussian(sigma_rel=7.0)

        # Pre-touch rollback restores 100% of headroom
        lid1 = ledger.reserve_lease("t1", vec, ttl_s=10.0, now_s=100.0)
        self.assertGreater(ledger.current_eps("root"), 0.0)
        ledger.rollback_lease(lid1, now_s=101.0)
        self.assertAlmostEqual(ledger.current_eps("root"), 0.0, places=12)

        # Post-touch rollback is forbidden
        lid2 = ledger.reserve_lease("t1", vec, ttl_s=10.0, now_s=102.0)
        ledger.mark_data_touched(lid2, now_s=103.0)
        with self.assertRaises(RollbackForbiddenError):
            ledger.rollback_lease(lid2, now_s=104.0)

        # Expiry reaper rolls back untouched lease and commits crashed post-touch lease
        lid3 = ledger.reserve_lease("t1", vec, ttl_s=5.0, now_s=105.0)
        stats = ledger.reap_expired_leases(now_s=120.0)
        self.assertEqual(stats, {"rolled_back": 1, "conservative_committed": 1})
        eps_after_lid2, _ = rdp_to_eps(vec, 1e-6, method="balle2020")
        self.assertAlmostEqual(ledger.current_eps("root", committed_only=True), eps_after_lid2, places=9)
        self.assertEqual(ledger._leases[lid3].state, "EXPIRED_ROLLED_BACK")
        self.assertEqual(ledger._leases[lid2].state, "EXPIRED_COMMITTED_CONSERVATIVE")

    def test_hierarchical_parallel_and_sequential_composition(self) -> None:
        ledger = HierarchicalRDPLedger(root_eps_max=2.0, root_delta=1e-6, root_composition="parallel")
        ledger.add_node("shard_a", "root", eps_max=2.0, composition="sequential")
        ledger.add_node("shard_b", "root", eps_max=2.0, composition="sequential")
        ledger.add_node("t1", "shard_a", eps_max=2.0, composition="sequential")
        ledger.add_node("t2", "shard_a", eps_max=2.0, composition="sequential")
        ledger.add_node("t3", "shard_b", eps_max=2.0, composition="sequential")

        # sigma_rel=3.1 -> eps_single ~ 1.54 (< 2.0), while 2x sequential ~ 2.34 (> 2.0)
        vec = rdp_gaussian(sigma_rel=3.1)
        eps_single, _ = rdp_to_eps(vec, 1e-6, method="balle2020")
        self.assertGreater(eps_single, 1.3)
        self.assertLess(eps_single, 1.9)

        # Parallel disjoint shards both succeed independently under root=2.0
        l_a = ledger.reserve_lease("t1", vec)
        ledger.commit_lease(l_a)
        l_b = ledger.reserve_lease("t3", vec)
        ledger.commit_lease(l_b)
        self.assertAlmostEqual(ledger.current_eps("root"), eps_single, places=9)

        # Sequential sibling t2 under shard_a must reject because t1 + t2 > 2.0
        with self.assertRaises(BudgetExhaustedError):
            ledger.reserve_lease("t2", vec)

    def test_hash_chained_audit_log_tamper_detection(self) -> None:
        ledger = HierarchicalRDPLedger(root_eps_max=3.0, root_delta=1e-6, root_composition="sequential")
        ledger.add_node("a1", "root", eps_max=3.0, composition="sequential")
        vec = rdp_gaussian(sigma_rel=6.0)
        l1 = ledger.reserve_lease("a1", vec, now_s=1.0)
        ledger.mark_data_touched(l1, now_s=2.0)
        ledger.commit_lease(l1, now_s=3.0)
        l2 = ledger.reserve_lease("a1", vec, now_s=4.0)
        ledger.rollback_lease(l2, now_s=5.0)
        self.assertTrue(ledger.verify_audit_chain())

        # Tamper with an entry inside the ledger log and verify detection
        ledger._audit_log[1] = replace(ledger._audit_log[1], data_touched=False)
        self.assertFalse(ledger.verify_audit_chain())

    def test_benchmark_dominance_and_determinism(self) -> None:
        # 1. Single-threaded deterministic replay must be bit-identical
        d1 = run_benchmark(seed=20261208, n_threads=1)
        d2 = run_benchmark(seed=20261208, n_threads=1)
        by_d1 = {m["mode"]: m for m in d1["modes"]}
        by_d2 = {m["mode"]: m for m in d2["modes"]}
        for field in (
            "committed_queries",
            "root_eps_spent",
            "overspend_amount",
            "pre_touch_rollbacks",
            "crash_conservative_commits",
            "audit_chain_valid",
        ):
            self.assertEqual(
                by_d1["hierarchical_rdp_two_phase_ledger"][field],
                by_d2["hierarchical_rdp_two_phase_ledger"][field],
            )

        # 2. Multi-threaded benchmark (n_threads=8) enforces zero overspend & beats baselines
        r1 = run_benchmark(seed=20261208, n_threads=8)
        by_mode1 = {m["mode"]: m for m in r1["modes"]}
        prop = by_mode1["hierarchical_rdp_two_phase_ledger"]

        self.assertEqual(prop["overspend_amount"], 0.0)
        self.assertLessEqual(prop["root_eps_spent"], r1["root_eps_max"])
        self.assertTrue(prop["audit_chain_valid"])
        self.assertGreater(prop["pre_touch_rollbacks"], 0)
        self.assertGreater(prop["crash_conservative_commits"], 0)

        self.assertGreater(prop["committed_queries"], by_mode1["basic_eps_delta_lock"]["committed_queries"])
        self.assertGreater(prop["committed_queries"], by_mode1["flat_rdp_no_rollback"]["committed_queries"])
        self.assertGreater(by_mode1["naive_check_then_act"]["overspend_amount"], 0.0)


if __name__ == "__main__":
    unittest.main()
