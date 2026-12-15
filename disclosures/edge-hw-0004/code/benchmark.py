# Copyright 2026 Open Prior Art Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""Reproducible benchmark comparing predictive harvest-floor atomic checkpoint
scheduling against fixed duty cycling and reactive voltage-threshold control."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import sys

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from supercap_scheduler import (
    FixedDutyCycleScheduler,
    PredictiveHarvestFloorScheduler,
    ReactiveThresholdScheduler,
    SupercapConfig,
    generate_harvest_trace,
    run_simulation,
)


def main() -> None:
    cfg = SupercapConfig()
    scenarios = ["solar_cloud_cliff", "vibration_bursty", "deep_eclipse_mixed"]
    results = []

    print(
        f"{'Scenario':<20} {'Scheduler':<34} {'Pkts':>5} {'Samples':>7} "
        f"{'Browns':>6} {'Lost':>5} {'MinVt(V)':>8} {'Ckpts':>5} {'Util%':>6} {'Res(mJ)':>11}"
    )
    print("-" * 116)

    for scenario in scenarios:
        trace = generate_harvest_trace(scenario, duration_s=1200, seed=20261215)
        schedulers = [
            FixedDutyCycleScheduler(cfg),
            ReactiveThresholdScheduler(cfg),
            PredictiveHarvestFloorScheduler(cfg),
        ]
        for sched in schedulers:
            m = run_simulation(sched, trace, scenario, cfg=cfg)
            results.append(asdict(m))
            print(
                f"{m.scenario_name:<20} {m.scheduler_name:<34} {m.completed_packets:>5d} "
                f"{m.delivered_samples:>7d} {m.uncheckpointed_brownouts:>6d} {m.lost_samples:>5d} "
                f"{m.min_terminal_voltage_v:>8.4f} {m.atomic_checkpoints:>5d} "
                f"{m.harvest_utilization_pct:>6.2f} {m.energy_balance_residual_mj:>11.6f}"
            )

    print("\nJSON_RESULTS_BEGIN")
    print(json.dumps(results, indent=2))
    print("JSON_RESULTS_END")


if __name__ == "__main__":
    main()
