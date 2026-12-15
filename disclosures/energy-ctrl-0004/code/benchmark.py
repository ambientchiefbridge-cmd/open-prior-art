# Copyright 2026 Open Prior Art Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""Reproducible multi-bus radial feeder benchmark for decentralized consensus
Volt-VAR regulation across cloud-transient ramps and lossy gossip links."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import sys

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from feeder_volt_var import (
    ConsensusSensitivityVoltVarController,
    InverterConfig,
    LocalIEEE1547Droop,
    UncontrolledUnityPF,
    default_radial_feeder,
    generate_feeder_profile,
    run_feeder_simulation,
)


def main() -> None:
    _, inverter_buses, neighbors = default_radial_feeder()
    from feeder_volt_var import default_inverter_configs
    cfgs = default_inverter_configs(inverter_buses)
    scenarios = [
        ("cloud_transient_0pct_drop", 0.00),
        ("cloud_transient_25pct_drop", 0.25),
        ("evening_undervoltage_ramp", 0.25),
    ]
    results = []

    print(
        f"{'Scenario':<26} {'Controller':<32} {'PeakV':>7} {'MinV':>7} "
        f"{'ANSI_BT':>7} {'PostBT':>6} {'UtilStd':>7} {'RLS_Err%':>8} {'Drop':>5}"
    )
    print("-" * 116)

    for scenario, p_drop in scenarios:
        profile = generate_feeder_profile(scenario, ticks=180, seed=20261215)
        controllers = [
            UncontrolledUnityPF(cfgs),
            LocalIEEE1547Droop(cfgs),
            ConsensusSensitivityVoltVarController(cfgs, neighbors, p_drop=p_drop, seed=20261215),
        ]
        for ctrl in controllers:
            m = run_feeder_simulation(ctrl, scenario, profile, settling_warmup_ticks=15)
            results.append(asdict(m))
            print(
                f"{m.scenario_name:<26} {m.controller_name:<32} {m.peak_voltage_pu:>7.4f} "
                f"{m.min_voltage_pu:>7.4f} {m.ansi_violation_bus_ticks:>7d} "
                f"{m.post_settling_violation_bus_ticks:>6d} {m.utilization_std_at_peak:>7.4f} "
                f"{m.mean_rls_rel_error_pct:>8.2f} {m.gossip_packets_dropped:>5d}"
            )

    print("\nJSON_RESULTS_BEGIN")
    print(json.dumps(results, indent=2))
    print("JSON_RESULTS_END")


if __name__ == "__main__":
    main()
