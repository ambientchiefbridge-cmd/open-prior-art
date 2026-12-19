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
"""Deterministic unit tests for edge-hw-0005 sensorless PMSM SMO observers."""
from __future__ import annotations

import math
import unittest

from pmsm_smo import (
    AdaptiveSigmoidSMO,
    PMSMParams,
    PMSMPlant,
    PMSMState,
    run_closed_loop_scenario,
    wrap_angle_rad,
)


class TestPMSMSMO(unittest.TestCase):
    def setUp(self) -> None:
        self.params = PMSMParams()

    def test_pmsm_plant_back_emf_and_torque_physics(self) -> None:
        st = PMSMState(i_alpha=0.0, i_beta=2.0, theta_e=0.0, omega_m=20.0)
        ea, eb = st.back_emf(self.params)
        self.assertAlmostEqual(ea, 0.0, places=9)
        self.assertAlmostEqual(eb, 20.0 * self.params.pole_pairs * self.params.psi_f_wb, places=9)
        self.assertGreater(st.torque_nm(self.params), 0.0)

        plant = PMSMPlant(self.params)
        nxt = plant.step(st, 0.0, 10.0, t_load_nm=0.0)
        self.assertGreater(nxt.theta_e, 0.0)
        self.assertGreater(nxt.omega_m, st.omega_m)

    def test_sigmoid_attenuates_chattering_and_improves_rmse_vs_signum(self) -> None:
        base = run_closed_loop_scenario("signum_smo", include_stall=False, total_steps=13000)
        prop = run_closed_loop_scenario("adaptive_sigmoid_smo", include_stall=False, total_steps=13000)
        self.assertLess(prop.chattering_rms_v, base.chattering_rms_v * 0.25)
        self.assertLess(prop.mid_speed_rmse_deg, 10.0)
        self.assertLess(prop.low_speed_rmse_deg, base.low_speed_rmse_deg)

    def test_low_speed_load_step_maintains_bounded_angle_error(self) -> None:
        prop = run_closed_loop_scenario("adaptive_sigmoid_smo", include_stall=False, total_steps=13000)
        self.assertLess(prop.low_speed_rmse_deg, 12.0)

    def test_stall_detector_triggers_and_recovers_closed_loop_lock(self) -> None:
        prop = run_closed_loop_scenario("adaptive_sigmoid_smo", include_stall=True)
        self.assertGreaterEqual(prop.stall_events, 1)
        self.assertTrue(prop.locked_post_stall)
        self.assertGreater(prop.recovery_time_ms, 0.0)
        self.assertLess(prop.post_stall_rmse_deg, 12.0)

    def test_adaptive_lpf_phase_compensation_eliminates_lag_bias(self) -> None:
        obs = AdaptiveSigmoidSMO(self.params, phi_base=0.10)
        plant = PMSMPlant(self.params)
        wm = 40.0
        we = self.params.pole_pairs * wm
        th = 0.0
        obs.seed_state(th, we)
        ia, ib = 0.0, 0.0
        for _ in range(4000):
            ea = -we * self.params.psi_f_wb * math.sin(th)
            eb = we * self.params.psi_f_wb * math.cos(th)
            va = ea + 1.0 * math.cos(th)
            vb = eb + 1.0 * math.sin(th)
            st = plant.step(PMSMState(ia, ib, th, wm), va, vb, 0.0, jammed=False)
            ia, ib = st.i_alpha, st.i_beta
            th = wrap_angle_rad(th + we * self.params.dt_s)
            obs.update(va, vb, ia, ib, iq_ref=0.5)
        err_deg = abs(math.degrees(wrap_angle_rad(th - obs.theta_hat)))
        self.assertLess(err_deg, 5.0)

    def test_angle_wrapping_error_metric_continuity(self) -> None:
        self.assertAlmostEqual(abs(wrap_angle_rad(math.pi - 0.01 - (-math.pi + 0.01))), 0.02, places=9)
        self.assertAlmostEqual(wrap_angle_rad(0.0), 0.0, places=9)

    def test_deterministic_closed_loop_reproducibility(self) -> None:
        r1 = run_closed_loop_scenario("adaptive_sigmoid_smo", include_stall=True)
        r2 = run_closed_loop_scenario("adaptive_sigmoid_smo", include_stall=True)
        self.assertEqual(r1, r2)


if __name__ == "__main__":
    unittest.main()
