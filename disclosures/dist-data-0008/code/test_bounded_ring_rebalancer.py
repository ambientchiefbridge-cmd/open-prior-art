# SPDX-License-Identifier: Apache-2.0
"""Deterministic unittest suite for dist-data-0008 consistent-hashing rebalancer."""
from __future__ import annotations

import unittest

from bounded_ring_rebalancer import (
    HysteresisGate,
    RebalancerConfig,
    compute_target_owners,
    generate_synthetic_keyspace,
    route_key_to_vnode,
    run_scenario,
)


class TestBoundedRingRebalancer(unittest.TestCase):
    def test_exact_key_conservation_and_determinism_under_churn(self) -> None:
        cfg = RebalancerConfig()
        r1 = run_scenario("quota_hysteresis_rebalancer", cfg=cfg, seed=20261223)
        r2 = run_scenario("quota_hysteresis_rebalancer", cfg=cfg, seed=20261223)
        self.assertTrue(r1.summary()["key_conservation_ok"])
        self.assertEqual(r1.summary(), r2.summary())
        tokens, vnodes = generate_synthetic_keyspace(num_keys=12000, num_vnodes=cfg.num_vnodes, seed=20261223)
        self.assertEqual(sum(vn.key_count for vn in vnodes), 12000)
        self.assertEqual(route_key_to_vnode("obj-000042", tokens), route_key_to_vnode("obj-000042", tokens))

    def test_hard_per_epoch_cluster_node_and_vnode_quotas_never_exceeded(self) -> None:
        cfg = RebalancerConfig()
        res = run_scenario("quota_hysteresis_rebalancer", cfg=cfg, seed=20261223)
        for ep in res.epochs:
            self.assertFalse(ep.budget_exceeded, msg=f"epoch {ep.epoch} exceeded budget")
            self.assertLessEqual(ep.cluster_mig_mb, cfg.cluster_byte_budget_mb + 1e-6)
            self.assertLessEqual(ep.max_node_mig_mb, cfg.node_bw_cap_mb + 1e-6)
            self.assertLessEqual(ep.vnodes_moved, cfg.vnode_quota_per_epoch)

    def test_skew_hysteresis_ignores_transient_wobble_and_latency_backpressure_throttles(self) -> None:
        cfg = RebalancerConfig()
        gate = HysteresisGate(cfg)
        # Single high-skew epoch stays STEADY
        m1, c1, _, v1 = gate.plan_budgets(skew_ratio=1.30, draining_vnodes=0, has_empty_active_node=False)
        self.assertEqual(m1, "STEADY")
        self.assertEqual(c1, 0.0)
        self.assertEqual(v1, 0)
        # Second consecutive high-skew epoch enters REBALANCING
        m2, c2, _, v2 = gate.plan_budgets(skew_ratio=1.30, draining_vnodes=0, has_empty_active_node=False)
        self.assertEqual(m2, "REBALANCING")
        self.assertGreater(c2, 0.0)
        self.assertEqual(v2, cfg.vnode_quota_per_epoch)
        # Intermediate skew between skew_low (1.14) and skew_high (1.24) remains REBALANCING
        m3, _, _, _ = gate.plan_budgets(skew_ratio=1.18, draining_vnodes=0, has_empty_active_node=False)
        self.assertEqual(m3, "REBALANCING")
        # Dropping below skew_low exits back to STEADY
        m4, _, _, v4 = gate.plan_budgets(skew_ratio=1.10, draining_vnodes=0, has_empty_active_node=False)
        self.assertEqual(m4, "STEADY")
        self.assertEqual(v4, 0)

        # Tail-latency pause latch verification
        gate.smoothed_p99_ms = 50.0  # >= p99_hard_ms (45.0)
        _, c_bal, _, v_bal = gate.plan_budgets(skew_ratio=1.30, draining_vnodes=0, has_empty_active_node=False)
        self.assertTrue(gate.latency_paused)
        self.assertEqual(c_bal, 0.0)
        self.assertEqual(v_bal, 0)
        # Mandatory drain while paused allows exactly 1 emergency vnode
        _, _, _, v_em = gate.plan_budgets(skew_ratio=1.30, draining_vnodes=5, has_empty_active_node=False)
        self.assertEqual(v_em, 1)
        # Stays paused in hysteresis band (38.0 > p99_resume_ms 34.0)
        gate.smoothed_p99_ms = 38.0
        gate.plan_budgets(skew_ratio=1.30, draining_vnodes=0, has_empty_active_node=False)
        self.assertTrue(gate.latency_paused)
        # Resumes once <= p99_resume_ms
        gate.smoothed_p99_ms = 33.0
        _, c_res, _, v_res = gate.plan_budgets(skew_ratio=1.30, draining_vnodes=0, has_empty_active_node=False)
        self.assertFalse(gate.latency_paused)
        self.assertGreater(c_res, 0.0)
        self.assertGreater(v_res, 0)

    def test_draining_node_evacuates_completely_under_burst_without_reassignment(self) -> None:
        cfg = RebalancerConfig()
        res = run_scenario("quota_hysteresis_rebalancer", cfg=cfg, seed=20261223)
        self.assertIsNotNone(res.drain_completion_epoch["node-02"])
        self.assertIsNotNone(res.drain_completion_epoch["node-05"])
        self.assertEqual(res.epochs[-1].draining_remaining_vnodes, 0)
        self.assertTrue(res.summary()["key_conservation_ok"])

    def test_proposed_rebalancer_beats_ketama_and_unconstrained_bounded_load(self) -> None:
        cfg = RebalancerConfig()
        ket = run_scenario("ketama_standard", cfg=cfg, seed=20261223).summary()
        ubl = run_scenario("unconstrained_bounded_load", cfg=cfg, seed=20261223).summary()
        qhr = run_scenario("quota_hysteresis_rebalancer", cfg=cfg, seed=20261223).summary()
        self.assertEqual(qhr["budget_exceedance_epochs"], 0)
        self.assertGreater(ket["budget_exceedance_epochs"], 0)
        self.assertGreater(ubl["budget_exceedance_epochs"], 0)
        self.assertLess(qhr["peak_p99_ms"], ket["peak_p99_ms"])
        self.assertLess(qhr["peak_p99_ms"], ubl["peak_p99_ms"])
        self.assertLess(qhr["steady_final_max_skew"], ket["steady_final_max_skew"])
        self.assertEqual(qhr["wobble_window_keys_moved"], 0)
        self.assertGreater(ubl["wobble_window_keys_moved"], 0)

    def test_edge_cases_single_node_last_node_drain_and_param_validation(self) -> None:
        # Single active node places every vnode cleanly
        _, vnodes = generate_synthetic_keyspace(num_keys=200, num_vnodes=32, seed=99)
        owners = compute_target_owners(vnodes, [vn.base_qps for vn in vnodes], ["solo-0"], load_epsilon=0.12)
        self.assertEqual(set(owners.values()), {"solo-0"})
        # Draining the last node raises ValueError
        with self.assertRaises(ValueError):
            run_scenario(
                "quota_hysteresis_rebalancer",
                cfg=RebalancerConfig(num_vnodes=32),
                schedule=[{"epoch": 0, "phase": "drain_last", "add": [], "drain": ["node-00"], "qps_mult": 1.0, "wobble": False}],
                num_keys=200,
                initial_nodes=1,
            )
        # Invalid config bounds
        with self.assertRaises(ValueError):
            RebalancerConfig(skew_low=1.25, skew_high=1.20)
        with self.assertRaises(ValueError):
            RebalancerConfig(load_epsilon=0.12, skew_low=1.08, skew_high=1.24)
        with self.assertRaises(ValueError):
            RebalancerConfig(p99_soft_ms=40.0, p99_resume_ms=30.0, p99_hard_ms=50.0)
        with self.assertRaises(ValueError):
            RebalancerConfig(cluster_byte_budget_mb=0.0)


if __name__ == "__main__":
    unittest.main()
