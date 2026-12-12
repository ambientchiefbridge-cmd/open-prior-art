# Copyright 2026 Ambient Chief Bridge / Open Prior Art Archive
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Deterministic 7-day TOU pre-cooling and heat-pump load-shifting benchmark."""
from __future__ import annotations

import json
import time

from thermal_cbf_controller import (
    BuildingPlantConfig,
    ControllerConfig,
    build_weather_and_gain_trace,
    simulate_schedule,
)


def run_benchmark(seed: int = 20261212, days: int = 7) -> dict[str, object]:
    t0 = time.perf_counter()
    pcfg = BuildingPlantConfig()
    ccfg = ControllerConfig()
    trace = build_weather_and_gain_trace(days=days, dt_s=pcfg.dt_s, seed=seed)

    deadband = simulate_schedule("deadband", trace, pcfg, ccfg)
    naive_tou = simulate_schedule("naive_tou", trace, pcfg, ccfg)
    proposed = simulate_schedule("proposed", trace, pcfg, ccfg)

    db_peak_kwh = float(deadband["peak_window_kwh"])
    pr_peak_kwh = float(proposed["peak_window_kwh"])
    db_peak_kw = float(deadband["peak_window_avg_kw"])
    pr_peak_kw = float(proposed["peak_window_avg_kw"])
    db_cost = float(deadband["tou_cost_usd"])
    pr_cost = float(proposed["tou_cost_usd"])

    peak_kwh_reduction_pct = round(100.0 * (db_peak_kwh - pr_peak_kwh) / max(db_peak_kwh, 1e-9), 2)
    peak_kw_reduction_pct = round(100.0 * (db_peak_kw - pr_peak_kw) / max(db_peak_kw, 1e-9), 2)
    cost_reduction_pct = round(100.0 * (db_cost - pr_cost) / max(db_cost, 1e-9), 2)
    wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    return {
        "seed": seed,
        "days": days,
        "steps": len(trace),
        "comfort_band_c": [ccfg.t_min_c, ccfg.t_max_c],
        "peak_window_hours": [ccfg.peak_start_hour, ccfg.peak_end_hour],
        "peak_kwh_reduction_vs_deadband_pct": peak_kwh_reduction_pct,
        "peak_avg_kw_reduction_vs_deadband_pct": peak_kw_reduction_pct,
        "tou_cost_reduction_vs_deadband_pct": cost_reduction_pct,
        "wall_clock_ms": wall_ms,
        "results": [deadband, naive_tou, proposed],
    }


if __name__ == "__main__":
    print(json.dumps(run_benchmark(), indent=2))
