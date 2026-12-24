# Copyright 2026 Open Prior Art Archive Contributors
# SPDX-License-Identifier: Apache-2.0
"""Reproducible 72-hour benchmark for energy-ctrl-0008 cold-storage controller."""
from __future__ import annotations

from dataclasses import asdict
import json

from cold_storage_controller import (
    ControllerConfig,
    PolicyName,
    WarehouseConfig,
    default_zones,
    simulate_warehouse,
)

POLICIES: tuple[PolicyName, ...] = (
    "thermostatic_bang_bang",
    "naive_peak_shedding",
    "thermal_arbitrage_interlock",
)


def run_benchmark(seed: int = 20261224) -> dict[str, object]:
    zones = default_zones()
    wh = WarehouseConfig(seed=seed)
    ctrl = ControllerConfig()
    rows: dict[str, dict[str, object]] = {}
    for pol in POLICIES:
        rows[pol] = asdict(simulate_warehouse(pol, zones=zones, wh=wh, ctrl_cfg=ctrl))

    bb = rows["thermostatic_bang_bang"]
    prop = rows["thermal_arbitrage_interlock"]
    peak_red = 100.0 * (1.0 - float(prop["peak_kw"]) / float(bb["peak_kw"]))
    cost_red = 100.0 * (1.0 - float(prop["total_cost_usd"]) / float(bb["total_cost_usd"]))
    on_peak_red = 100.0 * (1.0 - float(prop["mean_on_peak_kw"]) / float(bb["mean_on_peak_kw"]))

    return {
        "disclosure_id": "energy-ctrl-0008",
        "seed": seed,
        "warehouse_config": asdict(wh),
        "controller_config": asdict(ctrl),
        "policies": rows,
        "savings_vs_bang_bang": {
            "peak_kw_reduction_pct": round(peak_red, 2),
            "total_cost_reduction_pct": round(cost_red, 2),
            "mean_on_peak_kw_reduction_pct": round(on_peak_red, 2),
        },
    }


def main() -> None:
    report = run_benchmark()
    print(json.dumps(report, indent=2))
    print("\nSummary (72h, 4 zones, seed=20261224):")
    print(
        f"{'Policy':<30} {'kWh':>8} {'Cost($)':>9} {'PeakKW':>7} {'OnPkKW':>7} "
        f"{'MaxCore':>8} {'CoreViol':>9} {'MaxDef':>7} {'ConcStep':>9}"
    )
    for pol, r in report["policies"].items():  # type: ignore[union-attr]
        print(
            f"{pol:<30} {r['total_energy_kwh']:>8.2f} {r['total_cost_usd']:>9.2f} "
            f"{r['peak_kw']:>7.2f} {r['mean_on_peak_kw']:>7.2f} "
            f"{r['max_t_core_c']:>7.2f}C {r['core_violation_steps']:>9d} "
            f"{r['max_concurrent_defrosts']:>7d} {r['concurrent_defrost_steps']:>9d}"
        )
    print(f"Savings vs bang-bang: {report['savings_vs_bang_bang']}")


if __name__ == "__main__":
    main()
