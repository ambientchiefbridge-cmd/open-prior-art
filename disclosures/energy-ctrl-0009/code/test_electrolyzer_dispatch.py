# Copyright 2026 ambientchiefbridge-cmd (Open Prior Art Archive)
# SPDX-License-Identifier: Apache-2.0
"""Deterministic unit tests for energy-ctrl-0009 electrolyzer barrier dispatch."""
from __future__ import annotations

import unittest

import numpy as np

from electrolyzer_dispatch import (
    ControllerConfig,
    PlantConfig,
    StackSpec,
    default_stacks,
    simulate_plant,
)


class TestElectrolyzerDispatch(unittest.TestCase):
    def test_determinism_and_zero_safety_violations(self) -> None:
        r1 = simulate_plant("thermal_barrier_dispatch")
        r2 = simulate_plant("thermal_barrier_dispatch")
        self.assertEqual(r1, r2)
        self.assertEqual(r1.turndown_violation_steps, 0)
        self.assertEqual(r1.crossover_trips, 0)
        self.assertEqual(r1.thermal_ramp_violations, 0)
        self.assertEqual(r1.pressure_violations, 0)
        self.assertLessEqual(r1.max_abs_dt_dt_k_per_min, PlantConfig().r_max_k_per_min)
        self.assertLessEqual(r1.max_pressure_bar, PlantConfig().p_buf_max_bar)
        self.assertGreaterEqual(r1.min_pressure_bar, PlantConfig().p_buf_min_bar)

    def test_outperforms_baselines_on_h2_yield_cold_starts_and_safety(self) -> None:
        naive = simulate_plant("naive_threshold_staging")
        greedy = simulate_plant("greedy_battery_staging")
        prop = simulate_plant("thermal_barrier_dispatch")

        self.assertGreater(prop.total_h2_kg, naive.total_h2_kg)
        self.assertGreater(prop.total_h2_kg, greedy.total_h2_kg)
        self.assertLess(prop.cold_start_cycles, naive.cold_start_cycles)
        self.assertLess(prop.cold_start_cycles, greedy.cold_start_cycles)
        self.assertGreater(naive.turndown_violation_steps + naive.crossover_trips, 0)
        self.assertGreater(naive.thermal_ramp_violations, 0)

    def test_cloud_drop_bridging_prevents_crossover_and_cold_start(self) -> None:
        # 60 minutes: 15 min sun, 20 min deep cloud drop (5 kW), 25 min recovery.
        p_ren = np.concatenate([
            np.full(15, 110.0),
            np.full(20, 5.0),
            np.full(25, 110.0),
        ])
        offtake = np.full(60, 1.5)
        plant = PlantConfig(horizon_h=1.0, t_init_c=52.0, soc_init=0.60)
        naive = simulate_plant(
            "naive_threshold_staging", plant=plant, p_ren_override=p_ren, offtake_override=offtake
        )
        prop = simulate_plant(
            "thermal_barrier_dispatch", plant=plant, p_ren_override=p_ren, offtake_override=offtake
        )
        self.assertEqual(prop.turndown_violation_steps, 0)
        self.assertEqual(prop.crossover_trips, 0)
        self.assertEqual(prop.cold_start_cycles, 0)
        self.assertGreater(naive.turndown_violation_steps, 0)

    def test_buffer_pressure_barrier_prevents_overpressure_under_zero_offtake(self) -> None:
        p_ren = np.full(180, 380.0)
        offtake = np.zeros(180)
        plant = PlantConfig(horizon_h=3.0, p_buf_init_bar=188.0, soc_init=0.50)
        naive = simulate_plant(
            "naive_threshold_staging", plant=plant, p_ren_override=p_ren, offtake_override=offtake
        )
        prop = simulate_plant(
            "thermal_barrier_dispatch", plant=plant, p_ren_override=p_ren, offtake_override=offtake
        )
        self.assertEqual(prop.pressure_violations, 0)
        self.assertLessEqual(prop.max_pressure_bar, plant.p_buf_max_bar)
        self.assertGreater(prop.pressure_barrier_clamps, 0)
        self.assertGreater(naive.pressure_violations, 0)

    def test_cold_bank_startup_obeys_thermal_ramp_barrier(self) -> None:
        p_ren = np.full(90, 400.0)
        offtake = np.full(90, 2.5)
        plant = PlantConfig(horizon_h=1.5, t_init_c=22.0, soc_init=0.50)
        naive = simulate_plant(
            "naive_threshold_staging",
            plant=plant,
            p_ren_override=p_ren,
            offtake_override=offtake,
            t_init_override=22.0,
        )
        prop = simulate_plant(
            "thermal_barrier_dispatch",
            plant=plant,
            p_ren_override=p_ren,
            offtake_override=offtake,
            t_init_override=22.0,
        )
        self.assertEqual(prop.thermal_ramp_violations, 0)
        self.assertLessEqual(prop.max_abs_dt_dt_k_per_min, plant.r_max_k_per_min)
        self.assertGreater(naive.thermal_ramp_violations, 0)

    def test_parameter_validation_and_single_stack_plant(self) -> None:
        with self.assertRaises(ValueError):
            StackSpec("bad", p_min_kw=120.0, p_rated_kw=100.0)
        with self.assertRaises(ValueError):
            PlantConfig(p_buf_min_bar=150.0, p_buf_init_bar=100.0, p_buf_max_bar=200.0)
        with self.assertRaises(ValueError):
            ControllerConfig(gamma_p=1.5)
        single = (default_stacks()[0],)
        res = simulate_plant("thermal_barrier_dispatch", stacks=single)
        self.assertEqual(res.turndown_violation_steps, 0)
        self.assertEqual(res.crossover_trips, 0)
        self.assertEqual(res.thermal_ramp_violations, 0)
        self.assertEqual(res.pressure_violations, 0)


if __name__ == "__main__":
    unittest.main()
