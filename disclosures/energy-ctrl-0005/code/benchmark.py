# Copyright 2026 Open Prior Art Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Reproducible depot EV charging benchmark for energy-ctrl-0005.

Compares 'uncontrolled_asap', 'thermal_round_robin', and the proposed
'thermal_laxity_proportional' controller across a 12-hour workplace/depot shift
plus fleet-density and ambient-heatwave stress sweeps.
"""
from __future__ import annotations

import math
import random
import time

from ev_thermal_scheduler import EVSession, TransformerParams, simulate_fleet


def generate_depot_scenario(
    num_vehicles: int = 28,
    peak_amb_c: float = 35.0,
    seed: int = 20261218,
    steps: int = 144,
) -> tuple[list[EVSession], list[float], list[float]]:
    rng = random.Random(seed)
    base_load_kw = []
    amb_temp_c = []
    for t in range(steps):
        hr = t * (5.0 / 60.0)
        # Diurnal ambient peaking around hour 7 (14:00 local)
        amb = (peak_amb_c - 10.0) + 10.0 * math.sin(math.pi * min(1.0, max(0.0, (hr + 1.0) / 14.0)))
        # Workplace base load peaking mid-day around ~85 kW
        base = 42.0 + 43.0 * math.exp(-0.5 * ((hr - 6.0) / 3.2) ** 2) + 4.0 * math.sin(hr * 0.7)
        amb_temp_c.append(amb)
        base_load_kw.append(base)

    sessions: list[EVSession] = []
    for idx in range(num_vehicles):
        cohort = idx % 3
        if cohort == 0:
            # Urgent early courier/service vans: short dwell (20-32 steps = 1.67-2.67 h)
            arr = rng.randint(4, 54)
            dwell = rng.randint(20, 32)
            req = round(rng.uniform(14.0, 22.0), 2)
            pmax = 11.5
        elif cohort == 1:
            # Standard midday fleet: medium dwell (44-68 steps = 3.67-5.67 h)
            arr = rng.randint(10, 62)
            dwell = rng.randint(44, 68)
            req = round(rng.uniform(24.0, 38.0), 2)
            pmax = 11.5
        else:
            # Full-shift vehicles: long dwell (72-104 steps = 6.0-8.67 h)
            arr = rng.randint(2, 36)
            dwell = rng.randint(72, 104)
            req = round(rng.uniform(28.0, 44.0), 2)
            pmax = 7.7
        dep = min(steps, arr + dwell)
        sessions.append(
            EVSession(
                vehicle_id=f"ev-{idx:02d}",
                arrival_step=arr,
                departure_step=dep,
                energy_needed_kwh=req,
                p_max_kw=pmax,
                eta_chg=0.92,
            )
        )
    return sessions, base_load_kw, amb_temp_c


def run_benchmark() -> None:
    params = TransformerParams()
    sessions, base_load, amb_temp = generate_depot_scenario(num_vehicles=28, peak_amb_c=35.0)
    print(f"Baseline 12-h scenario: N={len(sessions)} EVs, S_rated={params.s_rated_kva} kVA, ceiling={params.theta_hs_ceiling_c} C")
    for pol in ("uncontrolled_asap", "thermal_round_robin", "thermal_laxity_proportional"):
        t0 = time.perf_counter()
        s = simulate_fleet(sessions, base_load, amb_temp, params, pol)
        ms = (time.perf_counter() - t0) * 1000.0
        print(
            f"  {pol:27s} | max_hs={s.max_hot_spot_c:6.2f} C (viol={s.ceiling_violations:3d}) | "
            f"F_AA={s.mean_aging_faa:5.2f}x | done={s.completed_on_time:2d}/{s.total_vehicles} ({s.completion_rate*100:5.1f}%) | "
            f"shortfall={s.total_shortfall_kwh:6.2f} kWh (max={s.max_vehicle_shortfall_kwh:5.2f}) | "
            f"peak_ev={s.peak_ev_kw:6.2f} kW | delivered={s.energy_delivered_kwh:6.1f} kWh | {ms:.2f} ms"
        )

    print("Fleet density sweep (peak_amb=35 C):")
    for n_evs in (20, 28, 36, 44):
        sc_s, sc_b, sc_a = generate_depot_scenario(num_vehicles=n_evs, peak_amb_c=35.0)
        rr = simulate_fleet(sc_s, sc_b, sc_a, params, "thermal_round_robin")
        lp = simulate_fleet(sc_s, sc_b, sc_a, params, "thermal_laxity_proportional")
        print(
            f"  N={n_evs:2d} | RR: done={rr.completed_on_time}/{rr.total_vehicles} ({rr.completion_rate*100:5.1f}%), "
            f"sf={rr.total_shortfall_kwh:6.2f} kWh, max_hs={rr.max_hot_spot_c:5.2f} C | "
            f"Laxity: done={lp.completed_on_time}/{lp.total_vehicles} ({lp.completion_rate*100:5.1f}%), "
            f"sf={lp.total_shortfall_kwh:6.2f} kWh, max_hs={lp.max_hot_spot_c:5.2f} C"
        )

    print("Ambient temperature sweep (N=28 EVs):")
    for amb_pk in (28.0, 35.0, 40.0):
        sc_s, sc_b, sc_a = generate_depot_scenario(num_vehicles=28, peak_amb_c=amb_pk)
        rr = simulate_fleet(sc_s, sc_b, sc_a, params, "thermal_round_robin")
        lp = simulate_fleet(sc_s, sc_b, sc_a, params, "thermal_laxity_proportional")
        print(
            f"  peak_amb={amb_pk:4.1f} C | RR: done={rr.completion_rate*100:5.1f}%, sf={rr.total_shortfall_kwh:6.2f} kWh, max_hs={rr.max_hot_spot_c:5.2f} C (viol={rr.ceiling_violations}) | "
            f"Laxity: done={lp.completion_rate*100:5.1f}%, sf={lp.total_shortfall_kwh:6.2f} kWh, max_hs={lp.max_hot_spot_c:5.2f} C (viol={lp.ceiling_violations})"
        )


if __name__ == "__main__":
    run_benchmark()
