# Copyright 2026 Open Prior Art Archive Contributors
# SPDX-License-Identifier: Apache-2.0
"""Reproducible benchmark for edge-hw-0008 stepper thermal-aware current regulator."""
from __future__ import annotations

from dataclasses import asdict
import json

from stepper_thermal_regulator import (
    PolicyName,
    StepperPlantConfig,
    RegulatorConfig,
    default_scenarios,
    simulate_policy,
)

POLICIES: tuple[PolicyName, ...] = (
    "fixed_peak_current",
    "fixed_eco_current",
    "thermal_aware_regulator",
)


def run_benchmark(seed: int = 20261224) -> dict[str, object]:
    plant = StepperPlantConfig()
    reg_cfg = RegulatorConfig(i_max_a=plant.i_max_a)
    scenarios = default_scenarios(seed=seed)

    results: dict[str, dict[str, object]] = {}
    for sc in scenarios:
        sc_rows: dict[str, object] = {}
        for pol in POLICIES:
            summary = simulate_policy(sc, pol, plant=plant, reg_cfg=reg_cfg)
            sc_rows[pol] = asdict(summary)
        peak = sc_rows["fixed_peak_current"]
        prop = sc_rows["thermal_aware_regulator"]
        assert isinstance(peak, dict) and isinstance(prop, dict)
        cu_saving_pct = 100.0 * (1.0 - float(prop["copper_energy_j"]) / float(peak["copper_energy_j"]))
        results[sc.name] = {
            "policies": sc_rows,
            "copper_energy_saving_vs_peak_pct": round(cu_saving_pct, 2),
        }

    return {
        "disclosure_id": "edge-hw-0008",
        "seed": seed,
        "plant_config": asdict(plant),
        "regulator_config": asdict(reg_cfg),
        "scenarios": results,
    }


def main() -> None:
    report = run_benchmark()
    print(json.dumps(report, indent=2))
    print("\nSummary:")
    for sc_name, sc_data in report["scenarios"].items():  # type: ignore[union-attr]
        print(f"\n[{sc_name}] (copper loss saving vs fixed_peak: {sc_data['copper_energy_saving_vs_peak_pct']}%)")
        print(
            f"{'Policy':<26} {'Slip':>6} {'MaxAng':>8} {'Cu(J)':>10} {'MeanI':>7} "
            f"{'MaxTw':>7} {'ObsRMSE':>8} {'CeilViol':>9} {'MinV':>7}"
        )
        for pol, row in sc_data["policies"].items():
            print(
                f"{pol:<26} {row['skipped_full_steps']:>6d} {row['max_abs_load_angle_deg']:>7.2f}d "
                f"{row['copper_energy_j']:>10.2f} {row['mean_current_a']:>7.3f} "
                f"{row['max_t_w_true_c']:>7.2f} {row['observer_rmse_c']:>8.3f} "
                f"{row['thermal_ceiling_violations']:>9d} {row['min_v_scale']:>7.3f}"
            )


if __name__ == "__main__":
    main()
