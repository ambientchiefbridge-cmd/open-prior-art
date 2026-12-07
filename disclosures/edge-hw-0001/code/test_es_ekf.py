# Copyright 2026 ambientchiefbridge-cmd
# Licensed under the Apache License, Version 2.0 (see repository LICENSE).
"""Deterministic unit tests for the 15-DOF Robust Delayed ES-EKF."""
from __future__ import annotations

import unittest

import numpy as np

from benchmark import run_benchmark
from es_ekf import FilterConfig, GRAVITY_WORLD, NominalState, RobustDelayedESEKF


def _zero_state() -> NominalState:
    return NominalState(
        p=np.zeros(3, dtype=np.float64),
        v=np.zeros(3, dtype=np.float64),
        q=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
        b_a=np.zeros(3, dtype=np.float64),
        b_g=np.zeros(3, dtype=np.float64),
    )


class TestRobustDelayedESEKF(unittest.TestCase):
    def test_ring_buffer_fixed_capacity_and_stale_drop(self) -> None:
        """Buffer occupancy never exceeds capacity and measurements older than oldest slot are dropped."""
        cfg = FilterConfig(ring_capacity=64)
        flt = RobustDelayedESEKF(init_timestamp_s=0.0, init_state=_zero_state(), config=cfg)
        hover_accel = -GRAVITY_WORLD
        zero_gyro = np.zeros(3, dtype=np.float64)

        for k in range(1, 301):
            flt.propagate_imu(k * 0.01, hover_accel, zero_gyro, 0.01)

        self.assertEqual(len(flt.ring.slots), 64)
        self.assertEqual(flt.ring.max_occupancy, 64)
        res = flt.update_position(meas_timestamp_s=1.0, measured_pos=np.zeros(3), sigma_pos=0.1)
        self.assertEqual(res["status"], "dropped_too_old")
        self.assertEqual(flt.stats["dropped_too_old"], 1)

    def test_out_of_order_delayed_fusion_matches_chronological(self) -> None:
        """Out-of-order delayed measurements inside the ring window match chronological fusion."""
        dt = 0.01
        hover_accel = -GRAVITY_WORLD
        zero_gyro = np.zeros(3, dtype=np.float64)
        beacon_a = np.array([10.0, 0.0, 0.0], dtype=np.float64)
        beacon_b = np.array([0.0, 10.0, 0.0], dtype=np.float64)

        # Filter A: chronological updates at t=0.20 (UWB) and t=0.30 (Vision)
        flt_order = RobustDelayedESEKF(init_timestamp_s=0.0, init_state=_zero_state())
        for k in range(1, 51):
            t = k * dt
            flt_order.propagate_imu(t, hover_accel, zero_gyro, dt)
            if k == 20:
                flt_order.update_uwb_range(0.20, beacon_a, 9.85, sigma_range=0.10)
            if k == 30:
                flt_order.update_position(0.30, np.array([0.12, -0.08, 0.02]), sigma_pos=0.10)

        # Filter B: both delayed packets arrive at t=0.50 in reverse timestamp order (0.30 before 0.20)
        flt_ooo = RobustDelayedESEKF(init_timestamp_s=0.0, init_state=_zero_state())
        for k in range(1, 51):
            flt_ooo.propagate_imu(k * dt, hover_accel, zero_gyro, dt)
        flt_ooo.update_position(0.30, np.array([0.12, -0.08, 0.02]), sigma_pos=0.10)
        flt_ooo.update_uwb_range(0.20, beacon_a, 9.85, sigma_range=0.10)

        np.testing.assert_allclose(flt_ooo.state.p, flt_order.state.p, atol=1e-10)
        np.testing.assert_allclose(flt_ooo.state.v, flt_order.state.v, atol=1e-10)
        np.testing.assert_allclose(flt_ooo.state.q, flt_order.state.q, atol=1e-10)
        np.testing.assert_allclose(flt_ooo.P, flt_order.P, atol=1e-10)

        # Also test additional delayed UWB beacon at t=0.15 arriving even later
        flt_order.update_uwb_range(0.15, beacon_b, 9.92, sigma_range=0.10)
        flt_ooo.update_uwb_range(0.15, beacon_b, 9.92, sigma_range=0.10)
        np.testing.assert_allclose(flt_ooo.state.p, flt_order.state.p, atol=1e-10)

    def test_20sigma_outlier_rejected_with_zero_state_corruption(self) -> None:
        """20-sigma+ multipath spike is hard-rejected leaving state and covariance bit-identical."""
        flt = RobustDelayedESEKF(init_timestamp_s=0.0, init_state=_zero_state())
        flt.propagate_imu(0.01, -GRAVITY_WORLD, np.zeros(3), 0.01)
        p_before = flt.state.p.copy()
        v_before = flt.state.v.copy()
        q_before = flt.state.q.copy()
        cov_before = flt.P.copy()

        beacon = np.array([10.0, 0.0, 0.0], dtype=np.float64)
        # True range ~10.0m, sigma_range=0.10m, P_xx=0.25 -> S ~ 0.26, sqrt(S) ~ 0.51; +12.0m spike -> d_M > 23
        res = flt.update_uwb_range(0.01, beacon, 22.0, sigma_range=0.10)
        self.assertFalse(res["accepted"])
        self.assertEqual(res["status"], "rejected_hard")
        self.assertGreater(res["d_mahal"], 20.0)
        np.testing.assert_array_equal(flt.state.p, p_before)
        np.testing.assert_array_equal(flt.state.v, v_before)
        np.testing.assert_array_equal(flt.state.q, q_before)
        np.testing.assert_array_equal(flt.P, cov_before)

    def test_huber_soft_band_bounds_influence_monotonically(self) -> None:
        """Moderate residuals in (delta_huber, gamma_hard] get Huber weight w < 1 and smaller step."""
        cfg_huber = FilterConfig(use_huber_gate=True, use_hard_gate=True, huber_delta=2.0, hard_gate_gamma=6.0)
        cfg_plain = FilterConfig(use_huber_gate=False, use_hard_gate=False)

        flt_huber = RobustDelayedESEKF(init_timestamp_s=0.0, init_state=_zero_state(), config=cfg_huber)
        flt_plain = RobustDelayedESEKF(init_timestamp_s=0.0, init_state=_zero_state(), config=cfg_plain)

        flt_huber.propagate_imu(0.01, -GRAVITY_WORLD, np.zeros(3), 0.01)
        flt_plain.propagate_imu(0.01, -GRAVITY_WORLD, np.zeros(3), 0.01)

        beacon = np.array([10.0, 0.0, 0.0], dtype=np.float64)
        # Residual ~1.8m with S ~ 0.26 => d_M ~ 3.53 in (2.0, 6.0]
        res_h = flt_huber.update_uwb_range(0.01, beacon, 11.8, sigma_range=0.10)
        res_p = flt_plain.update_uwb_range(0.01, beacon, 11.8, sigma_range=0.10)

        self.assertEqual(res_h["status"], "accepted_huber")
        self.assertLess(res_h["weight"], 1.0)
        self.assertGreater(res_h["weight"], 0.0)
        self.assertEqual(res_p["weight"], 1.0)

        step_h = float(np.linalg.norm(flt_huber.state.p))
        step_p = float(np.linalg.norm(flt_plain.state.p))
        self.assertGreater(step_h, 0.0)
        self.assertLess(step_h, step_p)

    def test_covariance_symmetry_and_positive_definiteness(self) -> None:
        """Joseph-form updates preserve P == P.T and strictly positive eigenvalues across noisy updates."""
        rng = np.random.default_rng(1234)
        flt = RobustDelayedESEKF(init_timestamp_s=0.0, init_state=_zero_state())
        beacon = np.array([8.0, -6.0, 2.0], dtype=np.float64)

        for k in range(1, 251):
            t = k * 0.01
            flt.propagate_imu(
                t,
                -GRAVITY_WORLD + rng.normal(0.0, 0.05, size=3),
                rng.normal(0.0, 0.005, size=3),
                0.01,
            )
            if k % 5 == 0:
                flt.update_uwb_range(t - 0.02, beacon, float(np.linalg.norm(beacon)) + rng.normal(0.0, 0.12), 0.12)
            if k % 12 == 0:
                flt.update_position(t - 0.03, rng.normal(0.0, 0.08, size=3), 0.10)

        np.testing.assert_allclose(flt.P, flt.P.T, atol=1e-13)
        min_eig = float(np.min(np.linalg.eigvalsh(flt.P)))
        self.assertGreater(min_eig, 0.0)

    def test_anti_lockout_watchdog_recovers_after_unmodeled_jump(self) -> None:
        """Watchdog inflates covariance after persistent hard rejections and re-locks onto new truth."""
        cfg = FilterConfig(lockout_limit=6, lockout_inflate_factor=2.5)
        flt = RobustDelayedESEKF(init_timestamp_s=0.0, init_state=_zero_state(), config=cfg)

        # Tighten covariance tightly around origin first
        for k in range(1, 20):
            flt.propagate_imu(k * 0.01, -GRAVITY_WORLD, np.zeros(3), 0.01)
            flt.update_position(k * 0.01, np.zeros(3), sigma_pos=0.04)

        # Unmodeled physical displacement to x=[5.0, 0, 0]
        new_pos = np.array([5.0, 0.0, 0.0], dtype=np.float64)
        locked = False
        for k in range(20, 80):
            t = k * 0.01
            flt.propagate_imu(t, -GRAVITY_WORLD, np.zeros(3), 0.01)
            res = flt.update_position(t, new_pos, sigma_pos=0.10)
            if res["accepted"] and float(np.linalg.norm(flt.state.p - new_pos)) < 0.35:
                locked = True
                break

        self.assertGreater(flt.gate.watchdog_triggers, 0)
        self.assertTrue(locked)
        self.assertLess(float(np.linalg.norm(flt.state.p - new_pos)), 0.35)

    def test_40s_benchmark_bounded_rmse_under_outliers_and_delays(self) -> None:
        """Proposed filter bounds 3D RMSE < 0.25m, rejects >=98% 20-sigma outliers, and is repeatable."""
        out_a = run_benchmark(seed=20261207)
        out_b = run_benchmark(seed=20261207)

        prop = out_a["results"]["proposed_huber_ring_es_ekf"]
        naive = out_a["results"]["naive_es_ekf"]
        norew = out_a["results"]["hard_gate_no_rewind"]

        self.assertEqual(prop["pos_rmse_m"], out_b["results"]["proposed_huber_ring_es_ekf"]["pos_rmse_m"])
        self.assertLess(prop["pos_rmse_m"], 0.25)
        self.assertLess(prop["pos_rmse_m"], 0.5 * naive["pos_rmse_m"])
        self.assertLess(prop["pos_rmse_m"], 0.5 * norew["pos_rmse_m"])
        self.assertGreaterEqual(prop["outlier_rejection_pct"], 98.0)
        self.assertLessEqual(prop["max_ring_slots"], 64)
        self.assertGreater(prop["rewinds_executed"], 100)
        self.assertGreater(prop["min_cov_eig"], 0.0)


if __name__ == "__main__":
    unittest.main()
