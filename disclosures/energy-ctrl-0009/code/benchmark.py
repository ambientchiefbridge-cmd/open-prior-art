# Copyright 2026 ambientchiefbridge-cmd (Open Prior Art Archive)
# SPDX-License-Identifier: Apache-2.0
"""Reproducible 48-hour benchmark comparing electrolyzer dispatch controllers."""
from __future__ import annotations

from dataclasses import asdict
import json

from electrolyzer_dispatch import (
    ControllerConfig,
    PlantConfig,
    PolicyName,
    default_stacks,
    simulate_plant,
)

POLICIES: tuple[PolicyName, ...] = (
    "naive_threshold_staging",
    "greedy_battery_staging",
    "thermal_barrier_dispatch",
)


def run_benchmark(seed: int = 20261227) -> dict[str, object]:
    stacks = default_stacks()
    plant = PlantConfig(seed=seed)
    ctrl = ControllerConfig()
    rows: dict[str, dict[str, object]] = {}
    for pol in POLICIES:
        rows[pol] = asdict(simulate_plant(pol, stacks=stacks, plant=plant, ctrl=ctrl))

    naive = rows["naive_threshold_staging"]
    greedy = rows["greedy_battery_staging"]
    prop = rows["thermal_barrier_dispatch"]

    h2_gain_vs_naive = 100.0 * (float(prop["total_h2_kg"]) / max(1e-9, float(naive["total_h2_kg"])) - 1.0)
    h2_gain_vs_greedy = 100.0 * (float(prop["total_h2_kg"]) / max(1e-9, float(greedy["total_h2_kg"])) - 1.0)
    curt_red_vs_naive = float(naive["curtailment_pct"]) - float(prop["curtailment_pct"])

    return {
        "disclosure_id": "energy-ctrl-0009",
        "seed": seed,
        "plant_config": asdict(plant),
        "controller_config": asdict(ctrl),
        "policies": rows,
        "comparisons": {
            "h2_yield_gain_vs_naive_pct": round(h2_gain_vs_naive, 2),
            "h2_yield_gain_vs_greedy_pct": round(h2_gain_vs_greedy, 2),
            "curtailment_drop_vs_naive_pp": round(curt_red_vs_naive, 2),
        },
    }


def main() -> None:
    report = run_benchmark()
    print(json.dumps(report, indent=2))
    print("\nSummary (48h, 4x100 kW stacks, seed=20261227):")
    print(
        f"{'Policy':<26} {'H2(kg)':>8} {'Curt%':>6} {'kWh/kg':>7} {'ColdSt':>6} "
        f"{'TDViol':>6} {'XTrips':>6} {'RampV':>6} {'MaxdT':>6} {'PViol':>5} {'MaxP':>6}"
    )
    for pol, r in report["policies"].items():  # type: ignore[union-attr]
        print(
            f"{pol:<26} {r['total_h2_kg']:>8.3f} {r['curtailment_pct']:>6.2f} "
            f"{r['specific_energy_kwh_per_kg']:>7.2f} {r['cold_start_cycles']:>6d} "
            f"{r['turndown_violation_steps']:>6d} {r['crossover_trips']:>6d} "
            f"{r['thermal_ramp_violations']:>6d} {r['max_abs_dt_dt_k_per_min']:>6.3f} "
            f"{r['pressure_violations']:>5d} {r['max_pressure_bar']:>6.2f}"
        )
    print(f"Comparisons: {report['comparisons']}")


if __name__ == "__main__":
    main()
