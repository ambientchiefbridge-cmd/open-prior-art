# Copyright 2026 Ambient Chief Bridge / Open Prior Art Archive
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Deterministic unittest verification suite for AdaptiveDroopInverter."""
from __future__ import annotations

import math
import unittest

from benchmark import run_benchmark
from inverter_controller import (
    AdaptiveDroopInverter,
    F_NOM_HZ,
    FixedDroopBaseline,
    GridPlantConfig,
    InverterConfig,
    StaticVSMHardClipBaseline,
    simulate_transient,
)


class TestAdaptiveDroopInverter(unittest.TestCase):
    def test_load_step_nadir_and_overshoot_improvement(self) -> None:
        pcfg = GridPlantConfig(h_grid_s=1.2, d_grid_pu=0.8)
        prof = lambda t: (1.0, 0.0, 0.35 if t >= 0.5 else 0.0, False, 0.0)
        fixed = simulate_transient(lambda: FixedDroopBaseline(), 4.0, prof, pcfg)
        vsm = simulate_transient(lambda: StaticVSMHardClipBaseline(), 4.0, prof, pcfg)
        prop = simulate_transient(lambda: AdaptiveDroopInverter(), 4.0, prof, pcfg)

        fixed_drop = F_NOM_HZ - min(fixed["freqs"])  # type: ignore[arg-type]
        prop_drop = F_NOM_HZ - min(prop["freqs"])  # type: ignore[arg-type]
        self.assertLess(prop_drop, fixed_drop * 0.85)
        self.assertFalse(any(prop["trips"]))  # type: ignore[arg-type]

        # Post-nadir return overshoot remains tightly damped
        vsm_peak = max(vsm["freqs"][int(len(vsm["freqs"]) * 0.25) :])  # type: ignore[index]
        prop_peak = max(prop["freqs"][int(len(prop["freqs"]) * 0.25) :])  # type: ignore[index]
        self.assertLessEqual(prop_peak, max(vsm_peak, F_NOM_HZ + 0.08))

    def test_lvrt_sag_current_limit_and_zero_nuisance_trip(self) -> None:
        pcfg = GridPlantConfig(h_grid_s=1.2, d_grid_pu=0.8)

        def sag_profile(t: float) -> tuple[float, float, float, bool, float]:
            if 0.40 <= t < 0.55:
                return 0.35, -0.35, 0.05, False, 0.0
            return 1.0, 0.0, 0.05 if t >= 0.40 else 0.0, False, 0.0

        fixed = simulate_transient(lambda: FixedDroopBaseline(), 2.0, sag_profile, pcfg)
        vsm = simulate_transient(lambda: StaticVSMHardClipBaseline(), 2.0, sag_profile, pcfg)
        prop = simulate_transient(lambda: AdaptiveDroopInverter(), 2.0, sag_profile, pcfg)

        self.assertTrue(any(fixed["trips"]))  # type: ignore[arg-type]
        self.assertGreater(max(vsm["i_mags"]), 1.201)  # type: ignore[arg-type]
        self.assertFalse(any(prop["trips"]))  # type: ignore[arg-type]
        self.assertLessEqual(max(prop["i_mags"]), 1.2005)  # type: ignore[arg-type]
        self.assertLess(max(prop["pll_errs"][650:]), 0.05)  # type: ignore[index]

    def test_bounded_rocof_clamping_rejects_sensor_spikes(self) -> None:
        cfg = InverterConfig()
        ctrl = AdaptiveDroopInverter(cfg)
        peaks = []
        for idx in range(150):
            spike = 120.0 if idx == 60 else (-120.0 if idx == 90 else 0.0)
            id_ref, iq_ref, tripped = ctrl.step(0.0, 1.0, spike)
            self.assertFalse(tripped)
            self.assertLessEqual(math.hypot(id_ref, iq_ref), cfg.i_max_pu + 1e-6)
            peaks.append(abs(ctrl.last_rocof_clamped_hz_s))
        self.assertLessEqual(max(peaks), cfg.rocof_max_hz_s + 1e-9)

    def test_fast_anti_islanding_on_matched_load_without_false_trips(self) -> None:
        pcfg = GridPlantConfig(h_grid_s=1.2, d_grid_pu=0.8)
        res = simulate_transient(
            lambda: AdaptiveDroopInverter(),
            1.5,
            lambda t: (1.0, 0.0, 0.0, t >= 0.40, 0.0),
            pcfg,
        )
        trips = res["trips"]  # type: ignore[assignment]
        times = res["times"]  # type: ignore[assignment]
        pre_island_trips = [tr for t, tr in zip(times, trips) if t < 0.40 and tr]
        post_island_times = [t for t, tr in zip(times, trips) if t >= 0.40 and tr]
        self.assertEqual(pre_island_trips, [])
        self.assertTrue(post_island_times, "Expected anti-islanding trip after mains separation")
        self.assertLessEqual(post_island_times[0] - 0.40, 0.25)

    def test_multi_inertia_stability_margins(self) -> None:
        for h_grid in (0.8, 1.5, 3.0):
            pcfg = GridPlantConfig(h_grid_s=h_grid, d_grid_pu=0.8)
            res = simulate_transient(
                lambda: AdaptiveDroopInverter(),
                3.5,
                lambda t: (1.0, 0.0, 0.25 if t >= 0.4 else 0.0, False, 0.0),
                pcfg,
            )
            freqs = res["freqs"]  # type: ignore[assignment]
            self.assertFalse(any(res["trips"]), f"Unexpected trip at H={h_grid}")  # type: ignore[arg-type]
            tail_spread = max(freqs[-300:]) - min(freqs[-300:])
            self.assertLess(tail_spread, 0.05)

    def test_benchmark_determinism_and_dominance(self) -> None:
        r1 = run_benchmark(seed=20261210)
        r2 = run_benchmark(seed=20261210)
        self.assertEqual(r1["results"], r2["results"])
        self.assertGreater(r1["nadir_reduction_vs_fixed_droop_pct"], 15.0)
        prop = r1["results"][2]  # type: ignore[index]
        self.assertFalse(prop["lvrt_nuisance_trip"])
        self.assertFalse(prop["load_step_false_trip"])
        self.assertEqual(prop["lvrt_overcurrent_steps"], 0)
        self.assertIsNotNone(prop["island_trip_time_s"])
        self.assertLessEqual(prop["island_trip_time_s"], 0.25)


if __name__ == "__main__":
    unittest.main()
