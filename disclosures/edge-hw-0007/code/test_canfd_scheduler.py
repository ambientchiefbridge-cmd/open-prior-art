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
"""Deterministic unit test suite for edge-hw-0007 CAN-FD scheduler."""
from __future__ import annotations

import unittest

from canfd_scheduler import (
    CANFDTiming,
    PhaseSlotTable,
    WatchdogController,
    WatchdogState,
    compute_wcrt_bounds,
    frame_airtime_us,
    quantize_canfd_dlc,
    run_canfd_simulation,
)


class TestCANFDScheduler(unittest.TestCase):
    def test_canfd_airtime_dlc_quantization_and_bounds(self) -> None:
        self.assertEqual(quantize_canfd_dlc(0), 0)
        self.assertEqual(quantize_canfd_dlc(8), 8)
        self.assertEqual(quantize_canfd_dlc(9), 12)
        self.assertEqual(quantize_canfd_dlc(33), 48)
        self.assertEqual(quantize_canfd_dlc(64), 64)

        timing = CANFDTiming()
        c8_nom = frame_airtime_us(8, timing, worst_case_stuffing=False)
        c8_wc = frame_airtime_us(8, timing, worst_case_stuffing=True)
        c64_wc = frame_airtime_us(64, timing, worst_case_stuffing=True)
        self.assertGreater(c8_wc, c8_nom)
        self.assertGreater(c64_wc, c8_wc)

        table = PhaseSlotTable(num_axes=6, period_us=1000.0, control_window_us=720.0, timing=timing)
        bounds = compute_wcrt_bounds(table, max_nrt_bytes=64)
        self.assertAlmostEqual(bounds["shaped_burst_wcrt_us"], table.control_busy_us, places=6)
        self.assertGreater(bounds["unshaped_blocking_burst_wcrt_us"], table.control_window_us)
        self.assertGreater(bounds["shaped_headroom_us"], 0.0)

    def test_zero_missed_deadlines_and_bounded_wcrt_under_burst(self) -> None:
        unshaped = run_canfd_simulation("unshaped_canfd", num_cycles=600, seed=20261221)
        no_guard = run_canfd_simulation("strict_priority_no_guard", num_cycles=600, seed=20261221)
        shaped = run_canfd_simulation("priority_ceiling_shaped", num_cycles=600, seed=20261221)

        self.assertEqual(shaped["missed_deadlines"], 0)
        self.assertEqual(shaped["nrt_blocking_events"], 0)
        self.assertEqual(shaped["watchdog_trips"], 0)
        self.assertAlmostEqual(shaped["peak_jitter_us"], 0.0, places=2)
        self.assertAlmostEqual(shaped["torque_rmse_nm"], 0.0, places=4)

        self.assertGreater(unshaped["missed_deadlines"], 0)
        self.assertGreater(no_guard["missed_deadlines"], 0)
        self.assertLess(shaped["max_wcrt_us"], no_guard["max_wcrt_us"])
        self.assertLess(shaped["max_wcrt_us"], unshaped["max_wcrt_us"])
        self.assertLess(shaped["peak_jitter_us"], no_guard["peak_jitter_us"])

    def test_priority_ceiling_eliminates_adversarial_nonpreemptive_blocking(self) -> None:
        no_guard = run_canfd_simulation(
            "strict_priority_no_guard",
            num_cycles=200,
            seed=42,
            adversarial_pre_tick=True,
        )
        shaped = run_canfd_simulation(
            "priority_ceiling_shaped",
            num_cycles=200,
            seed=42,
            adversarial_pre_tick=True,
        )

        self.assertGreater(no_guard["nrt_blocking_events"], 150)
        self.assertGreater(no_guard["missed_deadlines"], 0)
        self.assertEqual(shaped["nrt_blocking_events"], 0)
        self.assertEqual(shaped["missed_deadlines"], 0)
        self.assertAlmostEqual(shaped["peak_jitter_us"], 0.0, places=2)
        self.assertEqual(shaped["nrt_delivered"], shaped["nrt_total"])

    def test_token_bucket_bounds_bus_utilization_without_starvation(self) -> None:
        shaped = run_canfd_simulation("priority_ceiling_shaped", num_cycles=1000, seed=20261221)
        self.assertEqual(shaped["nrt_delivered"], shaped["nrt_total"])
        self.assertGreater(shaped["nrt_delivered"], 500)
        self.assertLessEqual(shaped["peak_bus_util_pct"], 100.0)
        self.assertEqual(shaped["missed_deadlines"], 0)

    def test_bus_off_watchdog_safe_torque_latch_and_recovery_guard(self) -> None:
        wd = WatchdogController(hold_decay=0.70, max_consecutive_misses=2)
        self.assertAlmostEqual(wd.step(10.0, delivered_on_time=True), 10.0)
        self.assertEqual(wd.state, WatchdogState.NORMAL)

        # Single miss decays torque safely in DEGRADED_HOLD
        held = wd.step(10.0, delivered_on_time=False)
        self.assertEqual(wd.state, WatchdogState.DEGRADED_HOLD)
        self.assertAlmostEqual(held, 7.0)

        # Second consecutive miss latches SAFE_TORQUE_OFF
        self.assertEqual(wd.step(10.0, delivered_on_time=False), 0.0)
        self.assertEqual(wd.state, WatchdogState.SAFE_TORQUE_OFF_LATCHED)
        self.assertEqual(wd.trips, 1)

        # Unsafe recovery requests must be refused
        self.assertFalse(wd.request_recovery(bus_healthy=True, zero_cmd_verified=False))
        self.assertFalse(wd.request_recovery(bus_healthy=False, zero_cmd_verified=True))
        self.assertEqual(wd.state, WatchdogState.SAFE_TORQUE_OFF_LATCHED)
        self.assertEqual(wd.step(5.0, delivered_on_time=True), 0.0)

        # Recovery succeeds only when both conditions hold
        self.assertTrue(wd.request_recovery(bus_healthy=True, zero_cmd_verified=True))
        self.assertEqual(wd.state, WatchdogState.NORMAL)

        # End-to-end simulation bus-off fault injection latches all axes
        sim = run_canfd_simulation(
            "priority_ceiling_shaped",
            num_cycles=300,
            bus_off_cycles=(120, 150),
        )
        self.assertEqual(sim["watchdog_trips"], 6)
        self.assertEqual(sim["final_watchdog_states"], ["SAFE_TORQUE_OFF_LATCHED"] * 6)

    def test_edge_cases_zero_nrt_oversized_payload_and_infeasible_schedule(self) -> None:
        quiet_run = run_canfd_simulation(
            "priority_ceiling_shaped",
            num_cycles=50,
            burst_enabled=False,
        )
        self.assertEqual(quiet_run["nrt_total"], 0)
        self.assertEqual(quiet_run["missed_deadlines"], 0)
        self.assertAlmostEqual(quiet_run["peak_jitter_us"], 0.0, places=2)

        with self.assertRaises(ValueError):
            quantize_canfd_dlc(-1)
        with self.assertRaises(ValueError):
            quantize_canfd_dlc(65)
        with self.assertRaises(ValueError):
            PhaseSlotTable(num_axes=12, period_us=1000.0, control_window_us=500.0)
        with self.assertRaises(ValueError):
            run_canfd_simulation("invalid_policy")


if __name__ == "__main__":
    unittest.main()
