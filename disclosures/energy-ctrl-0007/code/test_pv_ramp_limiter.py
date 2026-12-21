# Copyright 2026 Open Prior Art Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Deterministic unit test suite for energy-ctrl-0007 PV ramp limiter."""
from __future__ import annotations

import unittest

from pv_ramp_limiter import (
    PVUltracapParams,
    UltracapPlant,
    dynamic_soc_target,
    generate_cloud_transient_profile,
    run_pv_ramp_simulation,
)


class TestPVRampLimiter(unittest.TestCase):
    def setUp(self) -> None:
        self.params = PVUltracapParams()
        self.profile = generate_cloud_transient_profile(
            n_steps=9000, dt_s=self.params.dt_s, p_rated_kw=self.params.p_rated_kw, seed=20261221
        )

    def test_ultracap_energy_conservation_and_soc_bounds(self) -> None:
        plant = UltracapPlant(self.params, initial_soc=0.50)
        e0 = plant.energy_kj
        res = plant.apply(p_pv_kw=100.0, p_grid_cmd_kw=150.0, allow_curtailment=True)
        expected_e = e0 - self.params.leak_kw * self.params.dt_s - (50.0 * self.params.dt_s) / self.params.eta_dis
        self.assertAlmostEqual(plant.energy_kj, expected_e, places=6)
        self.assertAlmostEqual(float(res["p_grid_kw"]), 150.0, places=6)

        # Extreme drain clamps cleanly at soc_min
        low_plant = UltracapPlant(self.params, initial_soc=0.07)
        for _ in range(100):
            r = low_plant.apply(p_pv_kw=0.0, p_grid_cmd_kw=250.0)
            self.assertGreaterEqual(float(r["soc"]), self.params.soc_min - 1e-12)
        self.assertTrue(bool(r["sat_low"]))

    def test_strict_ramp_compliance_and_lower_saturation_vs_fixed_hpf(self) -> None:
        hpf = run_pv_ramp_simulation("fixed_highpass_filter", pv_kw=self.profile, params=self.params)
        la = run_pv_ramp_simulation("adaptive_centered_lookahead", pv_kw=self.profile, params=self.params)

        self.assertEqual(la["violation_steps"], 0)
        self.assertAlmostEqual(float(la["ramp_compliance_pct"]), 100.0, places=2)
        self.assertLessEqual(float(la["max_ramp_kw_per_s"]), self.params.r_max_kw_per_s + 0.01)
        self.assertEqual(la["sat_downtime_s"], 0.0)

        self.assertGreater(hpf["sat_downtime_s"], 0.0)
        self.assertGreater(hpf["violation_steps"], 0)
        self.assertLess(float(la["sat_downtime_s"]), float(hpf["sat_downtime_s"]))

    def test_dynamic_soc_centering_respects_ramp_ceiling(self) -> None:
        steady_high = [240.0] * 4000
        res_low = run_pv_ramp_simulation(
            "adaptive_centered_no_lookahead",
            pv_kw=steady_high,
            params=self.params,
            initial_soc=0.15,
        )
        self.assertEqual(res_low["violation_steps"], 0)
        target_hi = dynamic_soc_target(240.0, self.params)
        self.assertGreater(float(res_low["final_soc"]), 0.70)
        self.assertLess(abs(float(res_low["final_soc"]) - target_hi), 0.10)

        steady_low = [25.0] * 4000
        res_hi = run_pv_ramp_simulation(
            "adaptive_centered_no_lookahead",
            pv_kw=steady_low,
            params=self.params,
            initial_soc=0.90,
        )
        self.assertEqual(res_hi["violation_steps"], 0)
        target_lo = dynamic_soc_target(25.0, self.params)
        self.assertLess(float(res_hi["final_soc"]), 0.40)
        self.assertLess(abs(float(res_hi["final_soc"]) - target_lo), 0.10)

    def test_lookahead_damping_reduces_soc_excursion_and_tolerates_noise(self) -> None:
        no_la = run_pv_ramp_simulation(
            "adaptive_centered_no_lookahead", pv_kw=self.profile, params=self.params
        )
        with_la = run_pv_ramp_simulation(
            "adaptive_centered_lookahead", pv_kw=self.profile, params=self.params
        )
        noisy_la = run_pv_ramp_simulation(
            "adaptive_centered_lookahead",
            pv_kw=self.profile,
            params=self.params,
            forecast_noise_frac=0.15,
            seed=20261221,
        )

        self.assertGreater(float(with_la["min_soc"]), float(no_la["min_soc"]))
        self.assertLess(float(with_la["uc_throughput_kwh"]), float(no_la["uc_throughput_kwh"]))
        self.assertEqual(noisy_la["violation_steps"], 0)
        self.assertAlmostEqual(float(noisy_la["ramp_compliance_pct"]), 100.0, places=2)

    def test_upward_surge_curtailment_prevents_overcharge_violation(self) -> None:
        surge = [20.0] * 50 + [250.0] * 600
        res = run_pv_ramp_simulation(
            "adaptive_centered_lookahead",
            pv_kw=surge,
            params=self.params,
            initial_soc=0.96,
        )
        self.assertEqual(res["violation_steps"], 0)
        self.assertLessEqual(float(res["max_soc"]), self.params.soc_max + 1e-9)
        self.assertGreater(float(res["curtailment_pct"]), 0.0)

    def test_deadband_calm_suppression_night_mode_and_param_validation(self) -> None:
        calm = [180.0 + (0.15 if k % 2 == 0 else -0.15) for k in range(200)]
        res_calm = run_pv_ramp_simulation(
            "adaptive_centered_no_lookahead",
            pv_kw=calm,
            params=self.params,
            initial_soc=dynamic_soc_target(180.0, self.params),
        )
        self.assertEqual(res_calm["violation_steps"], 0)
        self.assertLess(float(res_calm["peak_uc_kw"]), 1.0)

        night = [0.0] * 200
        res_night = run_pv_ramp_simulation(
            "adaptive_centered_lookahead",
            pv_kw=night,
            params=self.params,
            initial_soc=self.params.soc_lo_target,
        )
        self.assertEqual(res_night["violation_steps"], 0)
        self.assertGreaterEqual(float(res_night["min_soc"]), self.params.soc_min - 1e-9)

        with self.assertRaises(ValueError):
            PVUltracapParams(soc_min=0.8, soc_max=0.5)
        with self.assertRaises(ValueError):
            run_pv_ramp_simulation("bad_policy")


if __name__ == "__main__":
    unittest.main()
