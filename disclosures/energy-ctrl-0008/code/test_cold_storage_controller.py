# Copyright 2026 Open Prior Art Archive Contributors
# SPDX-License-Identifier: Apache-2.0
"""Deterministic unit tests for energy-ctrl-0008 cold-storage controller."""
from __future__ import annotations

import unittest

import numpy as np

from cold_storage_controller import (
    ControllerConfig,
    DefrostInterlock,
    WarehouseConfig,
    ZoneConfig,
    default_zones,
    simulate_warehouse,
)


class TestColdStorageController(unittest.TestCase):
    def setUp(self) -> None:
        self.zones = default_zones()
        self.wh = WarehouseConfig(seed=20261224)
        self.ctrl = ControllerConfig()

    def test_determinism_and_zero_product_core_violations(self) -> None:
        r1 = simulate_warehouse("thermal_arbitrage_interlock", self.zones, self.wh, self.ctrl)
        r2 = simulate_warehouse("thermal_arbitrage_interlock", self.zones, self.wh, self.ctrl)
        self.assertEqual(r1, r2)
        self.assertEqual(r1.core_violation_steps, 0)
        self.assertLessEqual(r1.max_t_core_c, self.wh.t_core_max_c)

    def test_defrost_mutual_exclusion_and_bounded_frost(self) -> None:
        prop = simulate_warehouse("thermal_arbitrage_interlock", self.zones, self.wh, self.ctrl)
        self.assertLessEqual(prop.max_concurrent_defrosts, 1)
        self.assertEqual(prop.concurrent_defrost_steps, 0)
        self.assertGreater(prop.total_defrost_cycles, 0)
        self.assertLess(prop.max_frost_level, 1.05)

    def test_beats_bang_bang_on_peak_kw_and_cost_with_zero_violations(self) -> None:
        bb = simulate_warehouse("thermostatic_bang_bang", self.zones, self.wh, self.ctrl)
        naive = simulate_warehouse("naive_peak_shedding", self.zones, self.wh, self.ctrl)
        prop = simulate_warehouse("thermal_arbitrage_interlock", self.zones, self.wh, self.ctrl)

        self.assertGreater(bb.concurrent_defrost_steps, 0)
        self.assertGreater(naive.core_violation_steps + naive.concurrent_defrost_steps, 0)
        self.assertLess(prop.peak_kw, bb.peak_kw * 0.70)
        self.assertLess(prop.total_cost_usd, bb.total_cost_usd * 0.85)
        self.assertLess(prop.mean_on_peak_kw, bb.mean_on_peak_kw * 0.70)
        self.assertEqual(prop.core_violation_steps, 0)
        self.assertEqual(prop.concurrent_defrost_steps, 0)

    def test_hocbf_override_protects_core_during_peak_door_spike(self) -> None:
        prop = simulate_warehouse(
            "thermal_arbitrage_interlock",
            self.zones,
            self.wh,
            self.ctrl,
            extra_peak_spike=True,
        )
        self.assertEqual(prop.core_violation_steps, 0)
        self.assertLessEqual(prop.max_t_core_c, self.wh.t_core_max_c)
        self.assertGreater(prop.cbf_override_events, 0)

    def test_hard_frost_preemption_remains_mutually_exclusive_on_peak(self) -> None:
        lock = DefrostInterlock(n_zones=3, duration_steps=4, min_gap_steps=2)
        frost = np.array([0.95, 0.92, 0.91])
        core = np.array([-19.0, -19.0, -19.0])
        flags = lock.step(frost, core, -18.0, "on_peak", 0.52, 0.88, 1.2)
        self.assertEqual(flags, [True, False, False])
        for _ in range(3):
            f_next = lock.step(frost, core, -18.0, "on_peak", 0.52, 0.88, 1.2)
            self.assertEqual(sum(f_next), 1)
            self.assertTrue(f_next[0])
        gap_1 = lock.step(frost, core, -18.0, "on_peak", 0.52, 0.88, 1.2)
        gap_2 = lock.step(frost, core, -18.0, "on_peak", 0.52, 0.88, 1.2)
        self.assertEqual(sum(gap_1), 0)
        self.assertEqual(sum(gap_2), 0)
        next_z = lock.step(np.array([0.0, 0.92, 0.91]), core, -18.0, "on_peak", 0.52, 0.88, 1.2)
        self.assertEqual(next_z, [False, True, False])

    def test_parameter_validation_and_single_zone_warehouse(self) -> None:
        with self.assertRaises(ValueError):
            ControllerConfig(f_soft=0.90, f_hard=0.80)
        with self.assertRaises(ValueError):
            WarehouseConfig(t_air_min_c=-17.0, t_core_max_c=-18.0)
        with self.assertRaises(ValueError):
            ZoneConfig(
                name="bad",
                c_air_kj_per_k=-1.0,
                c_core_kj_per_k=1000.0,
                r_amb_k_per_kw=4.0,
                r_ac_k_per_kw=2.0,
                q_cool_max_kw=30.0,
                cop_nominal=2.0,
                p_defrost_kw=15.0,
            )
        solo = simulate_warehouse("thermal_arbitrage_interlock", (self.zones[0],), self.wh, self.ctrl)
        self.assertEqual(solo.zones, 1)
        self.assertEqual(solo.core_violation_steps, 0)
        self.assertLessEqual(solo.max_concurrent_defrosts, 1)


if __name__ == "__main__":
    unittest.main()
