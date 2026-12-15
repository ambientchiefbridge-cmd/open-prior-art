# Copyright 2026 Open Prior Art Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""Deterministic unit tests for predictive harvest-floor supercapacitor scheduling."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from supercap_scheduler import (
    AtomicCheckpointSizer,
    FixedDutyCycleScheduler,
    HarvestFloorGuard,
    PredictiveHarvestFloorScheduler,
    SupercapConfig,
    SupercapPlant,
    generate_harvest_trace,
    run_simulation,
)


class TestSupercapScheduler(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = SupercapConfig()

    def test_zero_uncheckpointed_brownouts_across_all_scenarios(self) -> None:
        for scenario in ("solar_cloud_cliff", "vibration_bursty", "deep_eclipse_mixed"):
            trace = generate_harvest_trace(scenario, duration_s=1200, seed=20261215)
            m = run_simulation(PredictiveHarvestFloorScheduler(self.cfg), trace, scenario, cfg=self.cfg)
            self.assertEqual(m.uncheckpointed_brownouts, 0, f"Brownout in {scenario}")
            self.assertEqual(m.lost_samples, 0, f"Lost samples in {scenario}")
            self.assertGreaterEqual(m.min_terminal_voltage_v, self.cfg.v_brownout)

    def test_higher_completed_packet_yield_than_fixed_duty_cycle(self) -> None:
        for scenario in ("solar_cloud_cliff", "vibration_bursty", "deep_eclipse_mixed"):
            trace = generate_harvest_trace(scenario, duration_s=1200, seed=20261215)
            m_fixed = run_simulation(FixedDutyCycleScheduler(self.cfg), trace, scenario, cfg=self.cfg)
            m_prop = run_simulation(PredictiveHarvestFloorScheduler(self.cfg), trace, scenario, cfg=self.cfg)
            self.assertGreater(m_prop.completed_packets, m_fixed.completed_packets, f"Yield in {scenario}")
            self.assertGreater(m_prop.delivered_samples, m_fixed.delivered_samples, f"Samples in {scenario}")
            self.assertGreater(m_fixed.uncheckpointed_brownouts, 0, f"Baseline expected brownouts in {scenario}")

    def test_checkpoint_energy_scales_monotonically_with_dirty_bytes(self) -> None:
        sizer = AtomicCheckpointSizer(self.cfg)
        e_0 = sizer.checkpoint_energy_j(0, v_oc=2.3)
        e_96 = sizer.checkpoint_energy_j(96, v_oc=2.3)
        e_384 = sizer.checkpoint_energy_j(384, v_oc=2.3)
        e_768 = sizer.checkpoint_energy_j(768, v_oc=2.3)
        self.assertEqual(e_0, 0.0)
        self.assertLess(e_0, e_96)
        self.assertLess(e_96, e_384)
        self.assertLess(e_384, e_768)

    def test_esr_droop_gate_blocks_unsafe_peak_tx_on_aged_capacitor(self) -> None:
        aged_cfg = SupercapConfig(r_esr_ohm=3.20)
        plant = SupercapPlant(aged_cfg, v_init=2.38)
        plant.powered = True
        plant.dirty_samples = 1
        plant.dirty_bytes = aged_cfg.bytes_per_sample
        sched = PredictiveHarvestFloorScheduler(aged_cfg)
        sched.p_floor_w = 0.0005
        # With R_esr = 3.2 Ohm and low V_oc = 2.38 V, peak RF TX current risks droop brownout.
        p_tx = aged_cfg.p_tx_rail_w + aged_cfg.p_tx_per_sample_j / aged_cfg.t_tx_s
        admitted = sched._can_admit(plant, aged_cfg.t_tx_s, p_tx, 0)
        self.assertFalse(admitted)

    def test_harvest_floor_collapses_rapidly_on_sudden_cliff(self) -> None:
        guard = HarvestFloorGuard(window_size=16, quantile=0.15, slew_gain=0.85, ewma_alpha=0.45)
        for _ in range(16):
            p_steady = guard.update(0.022)
        self.assertGreater(p_steady, 0.016)
        p_drop_1 = guard.update(0.0003)
        p_drop_2 = guard.update(0.0003)
        self.assertLess(p_drop_1, 0.001)
        self.assertLess(p_drop_2, 0.0005)

    def test_atomic_checkpoint_preserves_dirty_data_across_total_eclipse(self) -> None:
        trace = [0.015] * 25 + [0.0] * 140 + [0.018] * 45
        plant = SupercapPlant(self.cfg, v_init=2.36)
        sched = PredictiveHarvestFloorScheduler(self.cfg)
        for p in trace:
            sched.step(plant, 1.0, p)
        self.assertEqual(plant.uncheckpointed_brownouts, 0)
        self.assertEqual(plant.lost_samples, 0)
        self.assertGreater(plant.atomic_checkpoints, 0)
        self.assertGreater(plant.power_off_sleeps, 0)
        self.assertGreater(plant.completed_packets, 0)

    def test_deterministic_replay_and_exact_joule_balance(self) -> None:
        trace = generate_harvest_trace("deep_eclipse_mixed", duration_s=900, seed=99)
        m1 = run_simulation(PredictiveHarvestFloorScheduler(self.cfg), trace, "deep_eclipse_mixed", cfg=self.cfg)
        m2 = run_simulation(PredictiveHarvestFloorScheduler(self.cfg), trace, "deep_eclipse_mixed", cfg=self.cfg)
        self.assertEqual(m1, m2)
        self.assertLess(abs(m1.energy_balance_residual_mj), 1e-4)


if __name__ == "__main__":
    unittest.main()
