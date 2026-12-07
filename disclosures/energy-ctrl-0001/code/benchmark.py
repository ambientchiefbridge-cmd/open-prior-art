# Copyright 2026 ambientchiefbridge-cmd
# Licensed under the Apache License, Version 2.0 (see repository LICENSE).
"""Reproducible 7-day microgrid battery dispatch benchmark comparing PWL rainflow MPC vs baselines."""
from __future__ import annotations

import json
import time

from rainflow_mpc import (
    BatterySpec,
    GreedyTariffController,
    PiecewiseDoDSegments,
    RainflowRecedingHorizonController,
    generate_microgrid_profile,
    run_closed_loop,
)


def run_benchmark(seed: int = 20261207) -> dict:
    t0 = time.perf_counter()
    spec = BatterySpec()
    profile = generate_microgrid_profile(days=7, dt_hours=spec.dt_hours, seed=seed)
    segments = PiecewiseDoDSegments(spec)

    controllers = {
        "greedy": GreedyTariffController(spec),
        "blind_mpc": RainflowRecedingHorizonController(spec, horizon_steps=48, aging_mode="blind"),
        "flat_mpc": RainflowRecedingHorizonController(spec, horizon_steps=48, aging_mode="flat_linear"),
        "rainflow_pwl_mpc": RainflowRecedingHorizonController(spec, horizon_steps=48, aging_mode="pwl_rainflow"),
    }

    results = {name: run_closed_loop(ctrl, spec, profile) for name, ctrl in controllers.items()}
    greedy_age = results["greedy"]["rainflow_aging_cost_usd"]
    blind_age = results["blind_mpc"]["rainflow_aging_cost_usd"]
    pwl_age = results["rainflow_pwl_mpc"]["rainflow_aging_cost_usd"]

    summary = {
        "seed": seed,
        "sim_steps": int(profile["sim_steps"][0]),
        "segment_slopes_usd_per_kwh": [round(float(x), 5) for x in segments.marginal_cost_usd_per_kwh],
        "flat_slope_usd_per_kwh": round(float(segments.flat_slope_usd_per_kwh), 5),
        "controllers": results,
        "comparisons": {
            "aging_cost_reduction_vs_greedy_pct": round(100.0 * (greedy_age - pwl_age) / max(1e-9, greedy_age), 2),
            "aging_cost_reduction_vs_blind_pct": round(100.0 * (blind_age - pwl_age) / max(1e-9, blind_age), 2),
            "net_value_gain_vs_greedy_usd": round(
                results["rainflow_pwl_mpc"]["net_economic_value_usd"] - results["greedy"]["net_economic_value_usd"], 4
            ),
            "net_value_gain_vs_blind_usd": round(
                results["rainflow_pwl_mpc"]["net_economic_value_usd"] - results["blind_mpc"]["net_economic_value_usd"], 4
            ),
            "net_value_gain_vs_flat_usd": round(
                results["rainflow_pwl_mpc"]["net_economic_value_usd"] - results["flat_mpc"]["net_economic_value_usd"], 4
            ),
        },
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }
    return summary


if __name__ == "__main__":
    print(json.dumps(run_benchmark(), indent=2))
