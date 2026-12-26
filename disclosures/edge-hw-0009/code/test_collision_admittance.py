# SPDX-License-Identifier: Apache-2.0
"""Unit tests for edge-hw-0009 sensorless collision and admittance controller."""
from __future__ import annotations

import unittest

import numpy as np

from collision_admittance_controller import (
    AdmittanceRetractionController,
    ArmParams,
    ContactWall,
    FrictionAwareThreshold,
    MomentumResidualObserver,
    coriolis_matrix,
    mass_matrix,
    simulate_scenario,
)


class TestCollisionAdmittanceController(unittest.TestCase):
    def test_dynamics_spd_and_skew_symmetry(self) -> None:
        p = ArmParams()
        q = np.array([0.4, 1.1], dtype=float)
        qd = np.array([-0.8, 1.3], dtype=float)
        m_mat = mass_matrix(q, p)
        np.testing.assert_allclose(m_mat, m_mat.T, atol=1e-12)
        eigvals = np.linalg.eigvalsh(m_mat)
        self.assertTrue(np.all(eigvals > 0.0))

        eps = 1e-6
        m_dot = (mass_matrix(q + eps * qd, p) - mass_matrix(q - eps * qd, p)) / (2.0 * eps)
        c_mat = coriolis_matrix(q, qd, p)
        skew = m_dot - 2.0 * c_mat
        val = float(qd.T @ skew @ qd)
        self.assertLess(abs(val), 1e-6)

    def test_zero_false_trips_on_aggressive_free_space(self) -> None:
        res = simulate_scenario(
            "aggressive_free_space",
            "friction_aware_momentum_admittance",
            seed=20261226,
        )
        self.assertEqual(res["false_trips"], 0)
        self.assertLess(res["peak_threshold_ratio"], 1.0)
        self.assertTrue(res["states_finite"])

    def test_slow_collision_faster_detection_and_lower_peak_force(self) -> None:
        raw = simulate_scenario("slow_rigid_collision", "raw_current_threshold", seed=20261227)
        uncomp = simulate_scenario("slow_rigid_collision", "uncompensated_momentum_observer", seed=20261227)
        prop = simulate_scenario("slow_rigid_collision", "friction_aware_momentum_admittance", seed=20261227)

        self.assertTrue(prop["detected"])
        self.assertLess(prop["peak_contact_force_n"], uncomp["peak_contact_force_n"])
        self.assertLess(prop["peak_contact_force_n"], raw["peak_contact_force_n"])
        self.assertLess(prop["contact_impulse_ns"], uncomp["contact_impulse_ns"])
        if uncomp["detection_latency_ms"] is not None:
            self.assertLess(prop["detection_latency_ms"], uncomp["detection_latency_ms"])

    def test_zero_overshoot_admittance_retraction_clears_contact(self) -> None:
        prop = simulate_scenario("slow_rigid_collision", "friction_aware_momentum_admittance", seed=20261227)
        self.assertTrue(prop["detected"])
        self.assertIsNotNone(prop["clearance_time_ms"])
        self.assertEqual(prop["reimpact_count"], 0)

    def test_fast_collision_torque_bounds_and_force_reduction(self) -> None:
        p = ArmParams()
        raw = simulate_scenario("fast_compliant_collision", "raw_current_threshold", seed=20261228, params=p)
        uncomp = simulate_scenario("fast_compliant_collision", "uncompensated_momentum_observer", seed=20261228, params=p)
        prop = simulate_scenario("fast_compliant_collision", "friction_aware_momentum_admittance", seed=20261228, params=p)

        self.assertTrue(prop["detected"])
        self.assertTrue(prop["states_finite"])
        self.assertLessEqual(prop["max_abs_torque_nm"], max(p.tau_max) + 1e-9)
        self.assertLess(prop["peak_contact_force_n"], raw["peak_contact_force_n"])
        self.assertLess(prop["peak_contact_force_n"], uncomp["peak_contact_force_n"])
        self.assertEqual(prop["reimpact_count"], 0)

    def test_stationary_hold_and_parameter_validation(self) -> None:
        p = ArmParams()
        q = np.array([0.4, 0.7], dtype=float)
        qd = np.zeros(2, dtype=float)
        obs = MomentumResidualObserver(p, q, qd, compensate_friction=True)
        th = FrictionAwareThreshold()
        from collision_admittance_controller import gravity_vector

        g_vec = gravity_vector(q, p)
        for _ in range(100):
            r = obs.update(q, qd, g_vec)
            hit, _ = th.check(r, qd, np.zeros(2))
            self.assertFalse(hit)

        with self.assertRaises(ValueError):
            ArmParams(m1=0.0)
        with self.assertRaises(ValueError):
            ArmParams(dt=-0.001)
        with self.assertRaises(ValueError):
            ContactWall(point=(0.0, 0.0), normal=(0.0, 0.0), stiffness_n_per_m=100.0, damping_ns_per_m=1.0)
        with self.assertRaises(ValueError):
            AdmittanceRetractionController(zeta=0.7)
        with self.assertRaises(ValueError):
            simulate_scenario("slow_rigid_collision", "invalid_mode")


if __name__ == "__main__":
    unittest.main()
