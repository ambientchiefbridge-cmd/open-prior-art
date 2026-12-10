# Copyright 2026 Ambient Chief Bridge / Open Prior Art Archive
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Deterministic microgrid transient benchmark comparing FixedDroopBaseline,
StaticVSMHardClipBaseline, and AdaptiveDroopInverter across load steps,
150 ms deep LVRT sags, matched-load unintentional islanding, and H_grid sweeps.
"""
from __future__ import annotations

import json
import random
import time
from typing import Callable

from inverter_controller import (
    AdaptiveDroopInverter,
    F_NOM_HZ,
    FixedDroopBaseline,
    GridPlantConfig,
    InverterConfig,
    StaticVSMHardClipBaseline,
    simulate_transient,
)


def _load_step_profile(rng: random.Random) -> Callable[[float], tuple[float, float, float, bool, float]]:
    # Precompute deterministic 10 ms sensor impulse spikes to keep comparison exact per step
    spikes = {560: 22.0, 561: -18.0, 1200: 16.0}
    noise_trace = [rng.gauss(0.0, 0.25) for _ in range(5000)]

    def profile(t: float) -> tuple[float, float, float, bool, float]:
        idx = min(len(noise_trace) - 1, int(round(t * 1000.0)))
        pload = 0.35 if t >= 0.50 else 0.0
        rnoise = noise_trace[idx] + spikes.get(idx, 0.0)
        return 1.0, 0.0, pload, False, rnoise

    return profile


def _lvrt_sag_profile(t: float) -> tuple[float, float, float, bool, float]:
    # 150 ms 0.35 pu voltage sag at t in [0.40, 0.55) with -0.35 rad fault phase jump
    if 0.40 <= t < 0.55:
        return 0.35, -0.35, 0.05, False, 0.0
    return 1.0, 0.0, 0.05 if t >= 0.40 else 0.0, False, 0.0


def _matched_island_profile(t: float) -> tuple[float, float, float, bool, float]:
    # Mains breaker opens onto matched local RLC tank at t = 0.40 s
    return 1.0, 0.0, 0.0, t >= 0.40, 0.0


def _evaluate_controller(name: str, factory: Callable[[], object], seed: int) -> dict[str, object]:
    rng = random.Random(seed)
    plant_low = GridPlantConfig(h_grid_s=1.2, d_grid_pu=0.8)

    # Scenario A: +0.35 pu load step
    res_a = simulate_transient(factory, 4.5, _load_step_profile(rng), plant_low)
    freqs_a: list[float] = res_a["freqs"]  # type: ignore[assignment]
    times_a: list[float] = res_a["times"]  # type: ignore[assignment]
    trips_a: list[bool] = res_a["trips"]  # type: ignore[assignment]
    nadir_hz = min(freqs_a)
    nadir_drop_hz = F_NOM_HZ - nadir_hz
    overshoot_hz = max(0.0, max(freqs_a[int(len(freqs_a) * 0.25) :]) - F_NOM_HZ)
    peak_rocof = max(abs((freqs_a[i] - freqs_a[i - 10]) / 0.010) for i in range(10, len(freqs_a)))
    f_ss = sum(freqs_a[-500:]) / 500.0
    unsettled = [t for t, f in zip(times_a, freqs_a) if t >= 0.50 and abs(f - f_ss) > 0.05]
    settling_s = max(0.0, unsettled[-1] - 0.50) if unsettled else 0.0
    load_false_trip = any(trips_a)

    # Scenario B: 150 ms 0.35 pu LVRT sag fault + phase jump
    res_b = simulate_transient(factory, 2.0, _lvrt_sag_profile, plant_low)
    i_mags_b: list[float] = res_b["i_mags"]  # type: ignore[assignment]
    freqs_b: list[float] = res_b["freqs"]  # type: ignore[assignment]
    errs_b: list[float] = res_b["pll_errs"]  # type: ignore[assignment]
    trips_b: list[bool] = res_b["trips"]  # type: ignore[assignment]
    times_b: list[float] = res_b["times"]  # type: ignore[assignment]
    peak_i_pu = max(i_mags_b)
    overcurrent_steps = sum(1 for im in i_mags_b if im > 1.201)
    nuisance_trip = any(trips_b)
    max_pll_err_rad = max(errs_b[600:])  # Post-recovery steady lock check
    post_sag_unsettled = [t for t, f in zip(times_b, freqs_b) if t >= 0.55 and abs(f - F_NOM_HZ) > 0.25]
    lvrt_recovery_s = max(0.0, post_sag_unsettled[-1] - 0.55) if post_sag_unsettled else 0.0

    # Scenario C: Matched-load unintentional islanding at t = 0.40 s
    res_c = simulate_transient(factory, 1.5, _matched_island_profile, plant_low)
    times_c: list[float] = res_c["times"]  # type: ignore[assignment]
    trips_c: list[bool] = res_c["trips"]  # type: ignore[assignment]
    trip_indices = [t for t, tr in zip(times_c, trips_c) if tr and t >= 0.40]
    island_trip_time_s = round(trip_indices[0] - 0.40, 4) if trip_indices else None

    # Scenario D: Stability sweep over H_grid in (0.8, 1.5, 3.0) s
    sweep_ss_err_hz = {}
    for h_val in (0.8, 1.5, 3.0):
        pcfg = GridPlantConfig(h_grid_s=h_val, d_grid_pu=0.8)
        res_d = simulate_transient(
            factory,
            3.5,
            lambda t: (1.0, 0.0, 0.25 if t >= 0.4 else 0.0, False, 0.0),
            pcfg,
        )
        fd: list[float] = res_d["freqs"]  # type: ignore[assignment]
        sweep_ss_err_hz[str(h_val)] = round(abs(F_NOM_HZ - (sum(fd[-300:]) / 300.0)), 4)

    return {
        "controller": name,
        "load_step_nadir_hz": round(nadir_hz, 4),
        "load_step_drop_hz": round(nadir_drop_hz, 4),
        "load_step_overshoot_hz": round(overshoot_hz, 4),
        "load_step_peak_rocof_hz_s": round(peak_rocof, 3),
        "load_step_settling_s": round(settling_s, 3),
        "load_step_false_trip": load_false_trip,
        "lvrt_peak_current_pu": round(peak_i_pu, 4),
        "lvrt_overcurrent_steps": overcurrent_steps,
        "lvrt_nuisance_trip": nuisance_trip,
        "lvrt_post_fault_max_pll_err_rad": round(max_pll_err_rad, 4),
        "lvrt_recovery_s": round(lvrt_recovery_s, 3),
        "island_trip_time_s": island_trip_time_s,
        "h_sweep_ss_err_hz": sweep_ss_err_hz,
    }


def run_benchmark(seed: int = 20261210) -> dict[str, object]:
    t0 = time.perf_counter()
    cfg = InverterConfig()
    rows = [
        _evaluate_controller("fixed_droop_no_inertia", lambda: FixedDroopBaseline(), seed),
        _evaluate_controller("static_vsm_hard_clip", lambda: StaticVSMHardClipBaseline(), seed),
        _evaluate_controller("proposed_adaptive_droop_lvrt", lambda: AdaptiveDroopInverter(cfg), seed),
    ]
    base_drop = float(rows[0]["load_step_drop_hz"])
    prop_drop = float(rows[2]["load_step_drop_hz"])
    nadir_reduction_pct = round(100.0 * (base_drop - prop_drop) / max(base_drop, 1e-9), 2)
    wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "seed": seed,
        "dt_s": cfg.dt,
        "f_nom_hz": F_NOM_HZ,
        "nadir_reduction_vs_fixed_droop_pct": nadir_reduction_pct,
        "wall_clock_ms": wall_ms,
        "results": rows,
    }


if __name__ == "__main__":
    print(json.dumps(run_benchmark(), indent=2))
