# Copyright 2026 ambientchiefbridge-cmd
# Licensed under the Apache License, Version 2.0 (see repository LICENSE).
"""Deterministic unit tests for the piecewise-linear rainflow receding-horizon battery controller."""
from __future__ import annotations

import unittest

import numpy as np

from benchmark import run_benchmark
from rainflow_mpc import (
    BatterySpec,
    OnlineRainflowTracker,
    PiecewiseDoDSegments,
    RainflowAgingModel,
    RainflowRecedingHorizonController,
    generate_microgrid_profile,
    run_closed_loop,
)


class TestRainflowMPC(unittest.TestCase):
    def setUp(self) -> None:
        self.spec = BatterySpec()

    def test_rainflow_astm_known_cycles_and_convexity(self) -> None:
        """Verify ASTM E1049-85 closed-cycle extraction and strict DoD convexity."""
        # Sequence: 0.2 -> 0.8 -> 0.4 -> 0.6 -> 0.2 contains:
        # inner full cycle (0.4 <-> 0.6, DoD=0.2) + outer half/full swings (0.2 <-> 0.8, DoD=0.6)
        seq = [0.2, 0.8, 0.4, 0.6, 0.2]
        full_cycles, half_cycles = RainflowAgingModel.extract_cycles(seq)
        full_dods = sorted(round(d, 6) for d, _ in full_cycles)
        half_dods = sorted(round(d, 6) for d, _ in half_cycles)
        self.assertIn(0.2, full_dods)
        # Either closed as outer full cycle or two 0.6 half-cycles depending on terminal anchor
        total_06_weight = sum(1.0 for d in full_dods if abs(d - 0.6) < 1e-6) + 0.5 * sum(
            1.0 for d in half_dods if abs(d - 0.6) < 1e-6
        )
        self.assertAlmostEqual(total_06_weight, 1.0, places=6)
        # Strict convexity: one 80% cycle causes > 2x aging of two 40% cycles
        self.assertGreater(self.spec.phi(0.8), 2.0 * self.spec.phi(0.4))

    def test_piecewise_segment_monotonic_slopes_and_exact_cycle_sum(self) -> None:
        """Confirm strictly increasing segment slopes and exact cumulative DoD energy match."""
        segs = PiecewiseDoDSegments(self.spec)
        slopes = segs.marginal_cost_usd_per_kwh
        self.assertEqual(len(slopes), self.spec.n_segments)
        self.assertTrue(np.all(np.diff(slopes) > 0.0))

        for k in range(1, self.spec.n_segments + 1):
            pwl_cost = float(np.sum(slopes[:k] * segs.seg_cap_kwh))
            dod_k = (k * segs.seg_cap_kwh) / self.spec.e_cap_kwh
            exact_cost = self.spec.replacement_cost_usd * self.spec.phi(dod_k)
            self.assertAlmostEqual(pwl_cost, exact_cost, places=9)

    def test_zero_physical_and_ramp_constraint_violations(self) -> None:
        """Confirm closed-loop MPC obeys SoC, power, ramp, tie-line, and exclusivity limits."""
        profile = generate_microgrid_profile(days=2, dt_hours=self.spec.dt_hours, seed=42)
        ctrl = RainflowRecedingHorizonController(self.spec, horizon_steps=48, aging_mode="pwl_rainflow")
        out = run_closed_loop(ctrl, self.spec, profile)
        self.assertLessEqual(out["max_soc_violation"], 1e-7)
        self.assertLessEqual(out["max_power_violation"], 1e-7)
        self.assertLessEqual(out["max_ramp_violation"], 1e-7)
        self.assertLessEqual(out["max_grid_violation"], 1e-7)
        self.assertLessEqual(out["max_simultaneous_ch_dis"], 1e-7)

    def test_recursive_feasibility_under_extreme_pv_and_load_spikes(self) -> None:
        """Verify extreme solar surges and zero-price spikes remain recursively feasible via curtailment."""
        horizon = 64
        load_kw = np.full(horizon + 48, 25.0, dtype=np.float64)
        pv_kw = np.full(horizon + 48, 30.0, dtype=np.float64)
        pv_kw[10:22] = 310.0  # exceeds max battery charge + grid export limit simultaneously
        load_kw[30:38] = 175.0
        imp = np.full(horizon + 48, 0.20, dtype=np.float64)
        imp[10:22] = 0.01
        imp[30:38] = 0.48
        exp = 0.5 * imp

        profile = {
            "sim_steps": np.array([horizon], dtype=np.int64),
            "load_kw": load_kw,
            "pv_kw": pv_kw,
            "import_price": imp,
            "export_price": exp,
        }
        ctrl = RainflowRecedingHorizonController(self.spec, horizon_steps=48, aging_mode="pwl_rainflow")
        out = run_closed_loop(ctrl, self.spec, profile)
        self.assertGreater(out["total_curtail_kwh"], 100.0)
        self.assertLessEqual(out["max_soc_violation"], 1e-7)
        self.assertLessEqual(out["max_grid_violation"], 1e-7)

    def test_online_rainflow_calibration_and_segment_sync(self) -> None:
        """Verify kappa remains bounded and virtual segment energy stays synchronized to plant SoC."""
        profile = generate_microgrid_profile(days=3, dt_hours=self.spec.dt_hours, seed=777)
        ctrl = RainflowRecedingHorizonController(self.spec, horizon_steps=48, aging_mode="pwl_rainflow")
        out = run_closed_loop(ctrl, self.spec, profile)
        self.assertGreaterEqual(out["min_kappa"], 0.75)
        self.assertLessEqual(out["max_kappa"], 1.50)

        # Verify OnlineRainflowTracker matches batch evaluation
        batch_eval = RainflowAgingModel(self.spec).evaluate(ctrl.tracker.soc_history)
        tracker = OnlineRainflowTracker(self.spec)
        last_eval = {}
        for s in ctrl.tracker.soc_history:
            last_eval = tracker.push(s)
        self.assertAlmostEqual(last_eval["aging_cost_usd"], batch_eval["aging_cost_usd"], places=10)

        expected_usable = out["final_soc"] * self.spec.e_cap_kwh - self.spec.e_min_kwh
        self.assertAlmostEqual(float(np.sum(ctrl.seg_state)), expected_usable, places=6)

    def test_7day_benchmark_dominance_and_reproducibility(self) -> None:
        """Confirm deterministic 7-day benchmark outperforms greedy, blind, and flat-slope baselines."""
        res_a = run_benchmark(seed=20261207)
        res_b = run_benchmark(seed=20261207)
        self.assertEqual(res_a["controllers"]["rainflow_pwl_mpc"]["net_economic_value_usd"],
                         res_b["controllers"]["rainflow_pwl_mpc"]["net_economic_value_usd"])
        self.assertGreater(res_a["comparisons"]["aging_cost_reduction_vs_greedy_pct"], 20.0)
        self.assertGreater(res_a["comparisons"]["aging_cost_reduction_vs_blind_pct"], 20.0)
        self.assertGreater(res_a["comparisons"]["net_value_gain_vs_greedy_usd"], 100.0)
        self.assertGreater(res_a["comparisons"]["net_value_gain_vs_blind_usd"], 10.0)
        self.assertGreater(res_a["comparisons"]["net_value_gain_vs_flat_usd"], 5.0)


if __name__ == "__main__":
    unittest.main()
