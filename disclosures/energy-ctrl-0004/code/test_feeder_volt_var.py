# Copyright 2026 Open Prior Art Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""Deterministic unit tests for decentralized consensus feeder voltage regulation."""

from __future__ import annotations

from dataclasses import fields
from pathlib import Path
import sys
import unittest

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from feeder_volt_var import (
    ANSI_V_MAX,
    ANSI_V_MIN,
    ConsensusSensitivityVoltVarController,
    GossipMessage,
    InverterConfig,
    LocalIEEE1547Droop,
    RadialFeederPlant,
    UncontrolledUnityPF,
    capability_q_max,
    default_radial_feeder,
    generate_feeder_profile,
    run_feeder_simulation,
)


class TestFeederVoltVar(unittest.TestCase):
    def setUp(self) -> None:
        from feeder_volt_var import default_inverter_configs
        self.branches, self.inverter_buses, self.neighbors = default_radial_feeder()
        self.cfgs = default_inverter_configs(self.inverter_buses)

    def test_exact_bfs_power_flow_residual(self) -> None:
        plant = RadialFeederPlant(self.branches)
        p_net = {b: 0.085 for b in range(1, 13)}
        q_net = {b: -0.025 for b in range(1, 13)}
        v_mag, p_loss, max_res = plant.solve(p_net, q_net)
        self.assertLess(max_res, 1e-8)
        self.assertGreater(p_loss, 0.0)
        self.assertGreater(v_mag[10], v_mag[3])

    def test_ansi_compliance_under_cloud_transient_pv_ramps(self) -> None:
        profile = generate_feeder_profile("cloud_transient_0pct_drop", ticks=180, seed=20261215)
        m_unc = run_feeder_simulation(UncontrolledUnityPF(self.cfgs), "cloud_transient_0pct_drop", profile)
        m_prop = run_feeder_simulation(
            ConsensusSensitivityVoltVarController(self.cfgs, self.neighbors, p_drop=0.0, seed=7),
            "cloud_transient_0pct_drop",
            profile,
        )
        self.assertGreater(m_unc.peak_voltage_pu, ANSI_V_MAX)
        self.assertEqual(m_prop.post_settling_violation_bus_ticks, 0)
        self.assertLessEqual(m_prop.peak_voltage_pu, ANSI_V_MAX)
        self.assertGreaterEqual(m_prop.min_voltage_pu, ANSI_V_MIN)

    def test_resilience_under_30_percent_dropped_gossip_packets(self) -> None:
        profile = generate_feeder_profile("cloud_transient_25pct_drop", ticks=180, seed=20261215)
        ctrl = ConsensusSensitivityVoltVarController(self.cfgs, self.neighbors, p_drop=0.30, seed=99)
        m = run_feeder_simulation(ctrl, "cloud_transient_25pct_drop", profile)
        self.assertGreater(m.gossip_packets_dropped, 500)
        self.assertEqual(m.post_settling_violation_bus_ticks, 0)
        self.assertLessEqual(m.peak_voltage_pu, ANSI_V_MAX)
        self.assertGreaterEqual(m.min_voltage_pu, ANSI_V_MIN)

    def test_online_rls_tracks_spatial_sensitivity_gradient(self) -> None:
        profile = generate_feeder_profile("cloud_transient_0pct_drop", ticks=180, seed=20261215)
        ctrl = ConsensusSensitivityVoltVarController(self.cfgs, self.neighbors, p_drop=0.0, seed=11)
        m = run_feeder_simulation(ctrl, "cloud_transient_0pct_drop", profile)
        self.assertLess(ctrl.rls[3].s_hat, ctrl.rls[10].s_hat)
        self.assertLess(ctrl.rls[4].s_hat, ctrl.rls[12].s_hat)
        self.assertLess(m.mean_rls_rel_error_pct, 20.0)

    def test_gossip_payload_excludes_raw_power_and_voltage(self) -> None:
        msg_fields = {f.name for f in fields(GossipMessage)}
        self.assertEqual(msg_fields, {"sender_id", "tick", "masked_utilization"})
        profile = generate_feeder_profile("cloud_transient_0pct_drop", ticks=30, seed=5)
        ctrl = ConsensusSensitivityVoltVarController(self.cfgs, self.neighbors, p_drop=0.0, seed=5)
        run_feeder_simulation(ctrl, "cloud_transient_0pct_drop", profile)
        for msg in ctrl.last_messages:
            self.assertGreaterEqual(msg.masked_utilization, -1.15)
            self.assertLessEqual(msg.masked_utilization, 1.15)

    def test_strict_inverter_apparent_power_circle_bounds(self) -> None:
        plant = RadialFeederPlant(self.branches)
        profile = generate_feeder_profile("cloud_transient_0pct_drop", ticks=120, seed=20261215)
        ctrl = ConsensusSensitivityVoltVarController(self.cfgs, self.neighbors, p_drop=0.15, seed=3)
        for t, (p_pv, p_load, q_load) in enumerate(profile):
            p_net = {b: p_pv.get(b, 0.0) - p_load.get(b, 0.0) for b in range(1, 13)}
            q_net = {b: ctrl.q_inv.get(b, 0.0) - q_load.get(b, 0.0) for b in range(1, 13)}
            v_mag, _, _ = plant.solve(p_net, q_net)
            q_next = ctrl.step(t, v_mag, p_pv)
            for b in self.inverter_buses:
                q_cap = capability_q_max(self.cfgs[b].s_max_pu, p_pv[b])
                self.assertLessEqual(abs(q_next[b]), q_cap + 1e-9)

    def test_consensus_reduces_violations_and_sharing_imbalance_vs_local_droop(self) -> None:
        profile = generate_feeder_profile("cloud_transient_25pct_drop", ticks=180, seed=20261215)
        m_droop = run_feeder_simulation(LocalIEEE1547Droop(self.cfgs), "cloud_transient_25pct_drop", profile)
        m_prop = run_feeder_simulation(
            ConsensusSensitivityVoltVarController(self.cfgs, self.neighbors, p_drop=0.25, seed=20261215),
            "cloud_transient_25pct_drop",
            profile,
        )
        self.assertLess(m_prop.ansi_violation_bus_ticks, m_droop.ansi_violation_bus_ticks)
        self.assertLess(m_prop.peak_voltage_pu, m_droop.peak_voltage_pu)
        self.assertLess(m_prop.utilization_std_at_peak, m_droop.utilization_std_at_peak)


if __name__ == "__main__":
    unittest.main()
