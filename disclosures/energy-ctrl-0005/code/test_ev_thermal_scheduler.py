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
"""Deterministic unit tests for energy-ctrl-0005 transformer-ceiling EV scheduler."""
from __future__ import annotations

import unittest

from ev_thermal_scheduler import (
    EVSession,
    ThermalState,
    TransformerParams,
    TransformerThermalModel,
    allocate_laxity_proportional,
    compute_safe_ev_power_cap,
    simulate_fleet,
    waterfill_weighted,
)


class TestEVThermalScheduler(unittest.TestCase):
    def setUp(self) -> None:
        self.params = TransformerParams()

    def test_thermal_model_steady_state_and_monotonicity(self) -> None:
        model = TransformerThermalModel(self.params)
        s_cold = ThermalState(10.0, 4.0, 30.0)
        s_low = model.step(s_cold, 50.0, 20.0, 30.0, 5.0)
        s_high = model.step(s_cold, 50.0, 90.0, 30.0, 5.0)
        self.assertGreater(s_high.hot_spot_c(), s_low.hot_spot_c())
        self.assertGreater(s_high.aging_factor_faa(), s_low.aging_factor_faa())

    def test_proposed_respects_thermal_ceiling_under_heavy_load(self) -> None:
        sessions = [
            EVSession(f"v-{i}", 0, 60, 40.0, 11.5)
            for i in range(18)
        ]
        base = [75.0] * 60
        amb = [36.0] * 60
        res_un = simulate_fleet(sessions, base, amb, self.params, "uncontrolled_asap")
        res_prop = simulate_fleet(sessions, base, amb, self.params, "thermal_laxity_proportional")
        self.assertGreater(res_un.ceiling_violations, 0)
        self.assertEqual(res_prop.ceiling_violations, 0)
        self.assertLessEqual(res_prop.max_hot_spot_c, self.params.theta_hs_ceiling_c)

    def test_power_conservation_and_no_overcharging(self) -> None:
        sessions = [
            EVSession("a", 0, 12, 5.0, 11.0),
            EVSession("b", 0, 36, 30.0, 11.0),
            EVSession("c", 0, 60, 40.0, 7.5),
        ]
        rem = [s.energy_needed_kwh for s in sessions]
        alloc = allocate_laxity_proportional([0, 1, 2], rem, sessions, step_idx=0, dt_min=5.0, p_cap_kw=22.0)
        self.assertLessEqual(sum(alloc.values()), 22.0 + 1e-9)
        for idx, p_kw in alloc.items():
            self.assertGreaterEqual(p_kw, 0.0)
            self.assertLessEqual(p_kw, sessions[idx].p_max_kw + 1e-9)
            self.assertLessEqual(p_kw * sessions[idx].eta_chg * (5.0 / 60.0), rem[idx] + 1e-9)

        # Direct waterfill exactness check
        wf = waterfill_weighted([10.0, 10.0, 5.0], [3.0, 1.0, 1.0], 12.0)
        self.assertAlmostEqual(sum(wf), 12.0, places=9)

    def test_urgent_deadline_prioritized_over_high_laxity_vehicle(self) -> None:
        urgent = EVSession("urgent", 0, 12, 9.0, 11.5)   # 1.0 h left, ~0.85 h needed -> low laxity
        slack = EVSession("slack", 0, 96, 18.0, 11.5)    # 8.0 h left, ~1.70 h needed -> high laxity
        rem = [urgent.energy_needed_kwh, slack.energy_needed_kwh]
        alloc = allocate_laxity_proportional([0, 1], rem, [urgent, slack], step_idx=0, dt_min=5.0, p_cap_kw=12.0)
        self.assertGreater(alloc[0], alloc[1])
        self.assertAlmostEqual(alloc[0], 11.5, places=6)

    def test_laxity_beats_round_robin_on_staggered_fleet_deadlines(self) -> None:
        sessions = []
        for i in range(10):
            sessions.append(EVSession(f"fast-{i}", 0, 24, 15.0, 11.5))
        for i in range(14):
            sessions.append(EVSession(f"slow-{i}", 0, 96, 32.0, 7.5))
        base = [70.0] * 96
        amb = [34.0] * 96
        rr = simulate_fleet(sessions, base, amb, self.params, "thermal_round_robin")
        lp = simulate_fleet(sessions, base, amb, self.params, "thermal_laxity_proportional")
        self.assertEqual(lp.ceiling_violations, 0)
        self.assertGreater(lp.completion_rate, rr.completion_rate)
        self.assertLess(lp.total_shortfall_kwh, rr.total_shortfall_kwh)

    def test_heatwave_ambient_spike_maintains_thermal_ceiling(self) -> None:
        model = TransformerThermalModel(self.params)
        hot_state = ThermalState(46.0, 18.0, 42.0)  # 106 C -> already above 104.5 target
        cap_hot = compute_safe_ev_power_cap(model, hot_state, 60.0, 42.0, 5.0)
        self.assertEqual(cap_hot, 0.0)

        sessions = [EVSession(f"hw-{i}", 0, 72, 22.0, 11.0) for i in range(12)]
        base = [65.0] * 72
        amb = [32.0] * 24 + [41.5] * 24 + [34.0] * 24
        res = simulate_fleet(sessions, base, amb, self.params, "thermal_laxity_proportional")
        self.assertEqual(res.ceiling_violations, 0)
        self.assertLessEqual(res.max_hot_spot_c, self.params.theta_hs_ceiling_c)

    def test_deterministic_simulation_reproducibility(self) -> None:
        sessions = [EVSession(f"det-{i}", i % 6, 48 + i * 2, 18.0 + i, 11.0) for i in range(12)]
        base = [60.0 + (t % 12) for t in range(80)]
        amb = [30.0 + 0.05 * t for t in range(80)]
        r1 = simulate_fleet(sessions, base, amb, self.params, "thermal_laxity_proportional")
        r2 = simulate_fleet(sessions, base, amb, self.params, "thermal_laxity_proportional")
        self.assertEqual(r1.hot_spot_trace_c, r2.hot_spot_trace_c)
        self.assertEqual(r1.ev_kw_trace, r2.ev_kw_trace)
        self.assertEqual(r1.completed_on_time, r2.completed_on_time)


if __name__ == "__main__":
    unittest.main()
