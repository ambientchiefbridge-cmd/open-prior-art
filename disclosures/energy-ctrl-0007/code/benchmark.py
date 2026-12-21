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
"""Reproducible benchmark for sub-second solar PV ramp-rate limiter."""
from __future__ import annotations

from pv_ramp_limiter import (
    PVUltracapParams,
    VALID_POLICIES,
    generate_cloud_transient_profile,
    run_pv_ramp_simulation,
)


def _print_row(label: str, r: dict[str, object]) -> None:
    print(
        f"| `{label}` | {r['ramp_compliance_pct']:.2f}% | {r['violation_steps']} "
        f"| {r['max_ramp_kw_per_s']:.2f} | {r['sat_downtime_s']:.1f} "
        f"| {r['min_soc']:.3f} / {r['max_soc']:.3f} | {r['peak_uc_kw']:.1f} "
        f"| {r['uc_throughput_kwh']:.2f} | {r['curtailment_pct']:.2f}% | {r['rms_ramp_kw_per_s']:.2f} |"
    )


def main() -> None:
    params = PVUltracapParams()
    profile = generate_cloud_transient_profile(
        n_steps=9000, dt_s=params.dt_s, p_rated_kw=params.p_rated_kw, seed=20261221
    )

    print("=== PV + Ultracapacitor Configuration ===")
    print(f"PV Rated: {params.p_rated_kw:.1f} kW | dt: {params.dt_s:.2f} s (5 Hz) | Duration: 1800.0 s (9000 steps)")
    print(f"Utility Ramp Ceiling R_max: {params.r_max_kw_per_s:.2f} kW/s ({100*params.r_max_kw_per_s/params.p_rated_kw:.2f}% P_rated/s)")
    print(f"Ultracapacitor Bank: {params.e_nom_kj:.0f} kJ ({params.e_nom_kj/3600.0:.2f} kWh) | SoC [{params.soc_min:.4f}, {params.soc_max:.2f}]")
    print(f"Dynamic SoC Target Range: [{params.soc_lo_target:.2f}, {params.soc_hi_target:.2f}] | Lookahead: {params.lookahead_s:.1f} s")
    print()

    print("=== 30-Minute Broken-Cumulus Cloud-Transient Benchmark (seed=20261221) ===")
    print(
        "| Policy | Compliance | Violations | Max Ramp (kW/s) | Sat. Down (s) "
        "| Min / Max SoC | Peak UC (kW) | Throughput (kWh) | Curtail (%) | RMS Ramp (kW/s) |"
    )
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for pol in VALID_POLICIES:
        r = run_pv_ramp_simulation(policy=pol, pv_kw=profile, params=params, seed=20261221)
        _print_row(pol, r)

    # Forecast uncertainty stress test (+/- 15% lookahead error)
    r_noisy = run_pv_ramp_simulation(
        policy="adaptive_centered_lookahead",
        pv_kw=profile,
        params=params,
        forecast_noise_frac=0.15,
        seed=20261221,
    )
    _print_row("adaptive_centered_lookahead (+/-15% noise)", r_noisy)


if __name__ == "__main__":
    main()
