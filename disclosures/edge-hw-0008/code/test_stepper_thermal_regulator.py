# Copyright 2026 Open Prior Art Archive Contributors
# SPDX-License-Identifier: Apache-2.0
"""Deterministic unit test suite for edge-hw-0008 stepper thermal regulator."""
from __future__ import annotations

import unittest

from stepper_thermal_regulator import (
    RegulatorConfig,
    StepperPlantConfig,
    WorkloadScenario,
    default_scenarios,
    simulate_policy,
)


class TestStepperThermalRegulator(unittest.TestCase):
    def setUp(self) -> None:
        self.plant = StepperPlantConfig()
        self.reg_cfg = RegulatorConfig(i_max_a=self.plant.i_max_a)
        self.scenario_a, self.scenario_b = default_scenarios(seed=20261224)

    def test_determinism_and_zero_skipped_steps_variable_friction(self) -> None:
        r1 = simulate_policy(self.scenario_a, "thermal_aware_regulator", self.plant, self.reg_cfg)
        r2 = simulate_policy(self.scenario_a, "thermal_aware_regulator", self.plant, self.reg_cfg)
        self.assertEqual(r1, r2)
        self.assertEqual(r1.skipped_full_steps, 0)
        self.assertLess(r1.max_abs_load_angle_deg, 90.0)

    def test_copper_loss_reduction_and_beats_eco_baseline_on_slip(self) -> None:
        peak = simulate_policy(self.scenario_a, "fixed_peak_current", self.plant, self.reg_cfg)
        eco = simulate_policy(self.scenario_a, "fixed_eco_current", self.plant, self.reg_cfg)
        prop = simulate_policy(self.scenario_a, "thermal_aware_regulator", self.plant, self.reg_cfg)

        self.assertGreater(eco.skipped_full_steps, 0)
        self.assertEqual(prop.skipped_full_steps, 0)
        saving = 1.0 - (prop.copper_energy_j / peak.copper_energy_j)
        self.assertGreaterEqual(saving, 0.30)
        self.assertGreater(prop.jam_peak_current_a, prop.mean_current_a)

    def test_rc_winding_thermal_observer_accuracy_under_sensor_noise(self) -> None:
        prop_a = simulate_policy(self.scenario_a, "thermal_aware_regulator", self.plant, self.reg_cfg)
        prop_b = simulate_policy(self.scenario_b, "thermal_aware_regulator", self.plant, self.reg_cfg)
        # Observer initializes blindly from housing thermistor (4 C error in A, 8 C in B) and converges.
        self.assertLess(prop_a.observer_rmse_c, 2.0)
        self.assertLess(prop_a.observer_final_err_c, 0.5)
        self.assertLess(prop_b.observer_rmse_c, 2.0)
        self.assertLess(prop_b.observer_final_err_c, 0.2)

    def test_thermal_ceiling_enforced_with_smooth_derating_in_high_ambient(self) -> None:
        peak_b = simulate_policy(self.scenario_b, "fixed_peak_current", self.plant, self.reg_cfg)
        prop_b = simulate_policy(self.scenario_b, "thermal_aware_regulator", self.plant, self.reg_cfg)

        self.assertGreater(peak_b.max_t_w_true_c, self.reg_cfg.t_ceiling_c)
        self.assertGreater(peak_b.thermal_ceiling_violations, 0)
        self.assertEqual(prop_b.thermal_ceiling_violations, 0)
        self.assertLessEqual(prop_b.max_t_w_true_c, self.reg_cfg.t_ceiling_c)
        self.assertEqual(prop_b.skipped_full_steps, 0)
        self.assertLess(prop_b.min_v_scale, 1.0)
        self.assertGreaterEqual(prop_b.min_v_scale, self.reg_cfg.v_min_scale)

    def test_low_speed_blend_safety_and_jam_attack_response(self) -> None:
        slow_sc = WorkloadScenario(
            name="slow_start_high_friction",
            duration_s=6.0,
            t_amb_c=25.0,
            t_w_init_c=25.0,
            t_h_init_c=25.0,
            profile_kind="variable_friction",
            seed=99,
        )
        res = simulate_policy(slow_sc, "thermal_aware_regulator", self.plant, self.reg_cfg)
        self.assertEqual(res.skipped_full_steps, 0)
        self.assertGreaterEqual(res.max_current_a, self.reg_cfg.i_low_speed_a)

    def test_config_validation_rejects_invalid_bounds(self) -> None:
        with self.assertRaises(ValueError):
            RegulatorConfig(t_soft_c=105.0, t_ceiling_c=100.0, t_fault_c=115.0)
        with self.assertRaises(ValueError):
            RegulatorConfig(i_min_a=1.8, i_max_a=1.6)
        with self.assertRaises(ValueError):
            RegulatorConfig(margin_boost=0.80, margin_trim=0.60)
        with self.assertRaises(ValueError):
            StepperPlantConfig(c_winding_j_per_k=0.0)


if __name__ == "__main__":
    unittest.main()
