# Copyright 2026 Ambient Chief Bridge / Open Prior Art Archive
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Deterministic verification suite for thermal-mass pre-cooling and DT-CBF control."""
from __future__ import annotations

import math
import unittest

from benchmark import run_benchmark
from thermal_cbf_controller import (
    BuildingPlantConfig,
    ControllerConfig,
    ThermalMassCBFController,
    ThermalMassObserver,
    TwoNodeThermalPlant,
    build_weather_and_gain_trace,
    simulate_schedule,
)


class TestThermalMassCBFController(unittest.TestCase):
    def test_two_node_plant_energy_equilibrium_and_cop_curve(self) -> None:
        pcfg = BuildingPlantConfig()
        plant = TwoNodeThermalPlant(pcfg, init_air_c=20.0, init_mass_c=20.0)
        for _ in range(576):
            out = plant.step(u_on=0, mod=0.0, t_out_c=30.0, q_solar_kw=0.0, q_internal_kw=0.0)
        self.assertGreater(out["t_air_c"], 25.0)
        self.assertGreater(out["t_mass_c"], 24.5)
        self.assertLessEqual(out["t_air_c"], 30.0)
        self.assertGreater(pcfg.cop(22.0), pcfg.cop(38.0))

    def test_mass_observer_convergence_under_sensor_noise(self) -> None:
        pcfg = BuildingPlantConfig()
        plant = TwoNodeThermalPlant(pcfg, init_air_c=22.5, init_mass_c=24.8)
        obs = ThermalMassObserver(pcfg, l_air=0.55, l_mass=0.14, init_air_c=22.5, init_mass_c=21.0)
        trace = build_weather_and_gain_trace(days=1, dt_s=pcfg.dt_s, seed=42)
        prev_q = 0.0
        errs = []
        for row in trace:
            meas = plant.state.t_air_c + row["meas_noise_c"]
            _, tm_hat = obs.update(meas, row["t_out_c"], row["q_sol_est"], row["q_int_est"], prev_q)
            out = plant.step(u_on=1, mod=0.45, t_out_c=row["t_out_c"], q_solar_kw=row["q_sol_true"], q_internal_kw=row["q_int_true"])
            prev_q = out["q_cool_kw"]
            errs.append(abs(tm_hat - out["t_mass_c"]))
        # Initial 3.8 C structural mass discrepancy should decay steadily below 0.5 C
        self.assertGreater(errs[0], 3.0)
        self.assertLess(sum(errs[-24:]) / 24.0, 0.45)

    def test_zero_comfort_violations_under_severe_heatwave(self) -> None:
        pcfg = BuildingPlantConfig()
        ccfg = ControllerConfig()
        trace = build_weather_and_gain_trace(days=7, dt_s=pcfg.dt_s, seed=99, heatwave_boost_c=6.0)
        res = simulate_schedule("proposed", trace, pcfg, ccfg)
        self.assertEqual(res["comfort_violations"], 0)
        self.assertEqual(res["short_cycle_violations"], 0)
        self.assertGreaterEqual(float(res["t_air_min_c"]), ccfg.t_min_c)
        self.assertLessEqual(float(res["t_air_max_c"]), ccfg.t_max_c)

    def test_dwell_time_cbf_blocks_premature_off_transition(self) -> None:
        pcfg = BuildingPlantConfig()
        ccfg = ControllerConfig(min_on_steps=3, min_off_steps=3)
        ctrl = ThermalMassCBFController(pcfg, ccfg, init_air_c=24.65, init_mass_c=24.65)
        ctrl.u_on = 1
        ctrl.on_steps = 4
        # Heavy afternoon heat load with air near T_max_eff = 24.75 C: turning OFF for 15 min would overheat
        fc = [(38.0, 2.5, 0.85, 0.48) for _ in range(12)]
        self.assertFalse(ctrl._can_dwell_off(24.65, 24.65, fc))
        u_next, mod_next, _, _ = ctrl.step(24.65, 38.0, 2.5, 0.85, fc)
        self.assertEqual(u_next, 1)
        self.assertGreaterEqual(mod_next, pcfg.m_min)

    def test_precooling_reduces_peak_kw_and_tou_cost_vs_baselines(self) -> None:
        pcfg = BuildingPlantConfig()
        ccfg = ControllerConfig()
        trace = build_weather_and_gain_trace(days=5, dt_s=pcfg.dt_s, seed=777)
        deadband = simulate_schedule("deadband", trace, pcfg, ccfg)
        naive_tou = simulate_schedule("naive_tou", trace, pcfg, ccfg)
        proposed = simulate_schedule("proposed", trace, pcfg, ccfg)
        self.assertEqual(proposed["comfort_violations"], 0)
        self.assertEqual(proposed["short_cycle_violations"], 0)
        self.assertLess(float(proposed["peak_window_kwh"]), 0.70 * float(deadband["peak_window_kwh"]))
        self.assertLess(float(proposed["tou_cost_usd"]), float(deadband["tou_cost_usd"]))
        self.assertGreater(
            int(naive_tou["comfort_violations"]) + int(naive_tou["short_cycle_violations"]),
            0,
        )

    def test_benchmark_determinism_and_dominance(self) -> None:
        b1 = run_benchmark(seed=20261212, days=7)
        b2 = run_benchmark(seed=20261212, days=7)
        self.assertEqual(b1["results"], b2["results"])
        self.assertEqual(b1["peak_kwh_reduction_vs_deadband_pct"], b2["peak_kwh_reduction_vs_deadband_pct"])
        rows = {r["variant"]: r for r in b1["results"]}  # type: ignore[index]
        prop = rows["proposed"]
        self.assertEqual(prop["comfort_violations"], 0)
        self.assertEqual(prop["short_cycle_violations"], 0)
        self.assertGreater(float(b1["peak_kwh_reduction_vs_deadband_pct"]), 30.0)
        self.assertGreater(float(b1["tou_cost_reduction_vs_deadband_pct"]), 8.0)


if __name__ == "__main__":
    unittest.main()
