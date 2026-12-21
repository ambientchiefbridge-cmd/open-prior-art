# Sub-Second Solar PV Ramp-Rate Limiter Using Dynamic Ultracapacitor State-of-Charge Centering and Lookahead Cloud-Edge Damping

**Disclosure ID:** `energy-ctrl-0007`  
**Domain Track:** `energy-ctrl`  
**CPC Classifications:** `H02J 3/38`, `G05B 13/04`, `Y02E 10/56`

## Problem Statement & Closest Prior Art

Passing broken-cumulus clouds drop photovoltaic (PV) array output by `70%` or more in `2–4` seconds, creating steep export ramps on distribution feeders that trigger voltage flicker, tap-changer hunting, and utility interconnection penalties. Adding an energy storage buffer such as an ultracapacitor bank absorbs the high-frequency difference between instantaneous solar power `P_pv` and the grid-export ceiling `R_max` (commonly `1.0% P_rated/s`).

Conventional ramp-rate limiters based on fixed first-order high-pass filters and a constant mid-band state-of-charge reference (`SoC_ref = 0.50`) fail under back-to-back cloud clusters for three physical reasons:

1. **Symmetric Reserve Waste Under Asymmetric Risk:** When a `250 kW` plant produces `235 kW` under clear sky, nearly all near-term disturbance energy is downward (a cloud shadow cannot be offset by curtailment). Holding `SoC_ref = 0.50` leaves half the ultracapacitor empty during full sun, capping usable downward cushion at `(0.50 - 0.0625) * 12,000 kJ = 5,250 kJ`. A single `190 kW` drop ramped at `2.50 kW/s` requires roughly `7,220 kJ` before accounting for conversion losses, driving the buffer into lower-rail exhaustion.
2. **Instantaneous Snap Violations on Depletion:** Once energy reaches `soc_min`, discharge capability collapses on the very next `0.20 s` sample tick, dropping grid export straight to `P_pv` and causing extreme spike ramps (`249.84 kW/s` in our baseline measurement).
3. **Reactive Control Over-Cycling:** Purely reactive limiters wait until the cloud edge hits the inverter bus before initiating the downward ramp, forcing the ultracapacitor to supply the entire early triangle of power deficit instead of pre-ramping gracefully within `R_max`.

The automated multi-source prior-art scan (`prior_art_report.json`, `2026-12-21T08:25:24Z`) screened `10` unique indexed references (`source_status.arxiv = "ok"`, `source_status.europepmc = "ok"`, `source_status.openalex = "error:HTTPError"`, `source_status.uspto_patentsview = "skipped_no_api_key"`), returning `novelty_verdict = "NOVEL_DELTA_CONFIRMED"` with `max_overlap_score = 0.0749` (threshold `0.75`). None of the five closest retrieved references combines a sub-second deadband ramp limiter, linear PV-coupled dynamic ultracapacitor `SoC_target(P_pv)` recentering clamped inside the strict slew-rate envelope, upstream short-horizon lookahead cloud-edge pre-damping, and upper-rail inverter curtailment:

- *An Approach to Implement Photovoltaic Self-Consumption and Ramp-Rate Control Algorithm with a Vanadium Redox Flow Battery Day-to-Day Forecast Charging* (arXiv, 2020, http://arxiv.org/abs/2012.11955v4, overlap `0.0749`) pairs building-scale flow batteries with day-to-day forecast charging rather than sub-second voltage-limited ultracapacitor physics with dynamic PV-coupled SoC centering and short-horizon cloud-edge pre-damping.
- *Solar Power Smoothing in a Nanogrid Testbed* (arXiv, 2022, http://arxiv.org/abs/2206.15323v1, overlap `0.0578`) evaluates general nanogrid power smoothing without specifying the asymmetric PV-coupled reserve target curve, deadband ripple suppression, and bounded pre-ramp trigger disclosed here.
- *A Dynamic Equivalent Method for PMSG-WTG Based Wind Farms Considering wind Speeds and Fault Severities* (arXiv, 2022, http://arxiv.org/abs/2211.12969v1, overlap `0.0314`) models wind-farm transient equivalents rather than PV inverter ramp-rate limiting.
- *Optimal Capacity of a Battery Energy Storage System based on Solar Variability Index to Smooth out Power Fluctuations in PV-Diesel Microgrids* (arXiv, 2020, http://arxiv.org/abs/2006.14762v1, overlap `0.0212`) derives static battery sizing correlations from variability indices rather than closed-loop sub-second ultracapacitor dispatch and lookahead pre-damping.
- *Degradation-based Energy Management for Microgrids in the Presence of Energy Storage Elements* (arXiv, 2025, http://arxiv.org/abs/2503.09028v2, overlap `0.0208`) optimizes battery degradation economics at slower microgrid dispatch timescales rather than enforcing hard `5 Hz` ramp ceilings without lower-rail saturation.

This disclosure specifies, implements, and benchmarks a pure Python standard-library controller and ultracapacitor plant simulator (`pv_ramp_limiter.py`) that raises ramp compliance from `41.32%` (`unfiltered_pv`) and `99.36%` (`fixed_highpass_filter`, `58` violations, `249.84 kW/s` peak snap, `33.8 s` saturation downtime) to `100.00%` (`0` violations, `2.50 kW/s` max ramp, `0.0 s` saturation downtime) over a `30`-minute (`9,000`-step) broken-cumulus trace, while lookahead damping cuts ultracapacitor energy throughput by `14.7%` and raises the minimum SoC floor from `0.169` to `0.242`.

## Detailed Technical Architecture

![Sub-Second Solar PV Ramp-Rate Limiter and Ultracapacitor Centering Architecture](diagrams/architecture.svg)

The controller runs every `dt_s = 0.20 s` (`5 Hz`) across four modular blocks:

1. **Physical Ultracapacitor Bank and Curtailment Plant (`UltracapPlant`):** Models stored energy `E` in kilojoules (`e_nom_kj = 12,000 kJ`, or `3.33 kWh`), voltage-scaled current power limit `p_avail = min(p_uc_max_kw, i_max_scale_kw * sqrt(soc))`, charge/discharge efficiencies (`eta_chg = eta_dis = 0.96`), standby self-discharge (`leak_kw = 0.15 kW`), and strict `[soc_min, soc_max] = [0.0625, 0.98]` clamping. Positive `p_uc_kw` discharges into the grid bus; negative `p_uc_kw` charges from excess PV. Whenever charging demand exceeds `p_chg_max`, active PV curtailment `p_curt >= 0` absorbs surplus solar energy so upward ramp compliance remains intact without overcharging the bank.
2. **PV-Coupled Dynamic SoC Centering Loop (`dynamic_soc_target`):** Replaces fixed `SoC_ref = 0.50` with a linear output-coupled reserve target `SoC_tgt(P_pv) = soc_lo_target + (soc_hi_target - soc_lo_target) * clamp(P_pv / P_rated, 0, 1)`, spanning `[0.22, 0.88]`. Full-sun operation (`P_pv ≈ 235 kW`) holds `SoC_tgt ≈ 0.84`, unlocking `9,330 kJ` of downward-ramp cushion above `soc_min = 0.0625` (`77.7%` more energy than a `0.50` mid-band reference). Low-irradiance periods drain toward `0.22`, opening `9,120 kJ` of upward surge headroom below `soc_max = 0.98`. A proportional centering term `k_center * (SoC - SoC_tgt)` nudges export power strictly inside the ramp ceiling.
3. **Calm-Plateaus Deadband Filter:** When `|P_pv - P_grid_prev| <= deadband_kw` (`0.40 kW`) and `|SoC - SoC_tgt| < 0.04`, the controller locks `p_base = P_grid_prev`, preventing high-frequency DC-DC converter ripple cycling during steady clear-sky plateaus.
4. **Causal Lookahead Cloud-Edge Pre-Damper (`build_lookahead_series`):** Uses an upstream short-horizon irradiance estimate `P_pv_ahead = P_pv(t + 6.0 s)` (representative of a local sky imager or perimeter pyranometer array). Whenever `|P_pv_ahead - P_pv| >= lookahead_drop_thresh_kw` (`20.0 kW`), the controller biases `p_desired` toward the impending level at `alpha_pre * R_max` (`0.88 * 2.50 = 2.20 kW/s`, or `0.44 kW` per tick). Final command `p_cmd` is always clamped strictly to `[P_grid_prev - R_max*dt, P_grid_prev + R_max*dt]`, guaranteeing zero ramp violations even under noisy forecasts.

## Algorithms, Data Structures & Operating Parameters

### Control Update Law and Stability Guarantee

At each discrete sample `k`, given previous actual grid export `P_prev`, measured PV power `P_pv`, current state of charge `SoC`, and optional lookahead signal `P_ahead`:

```text
max_step = R_max * dt_s
soc_tgt  = soc_lo_target + (soc_hi_target - soc_lo_target) * clamp(P_pv / P_rated, 0, 1)
p_base   = P_prev if (|P_pv - P_prev| <= deadband_kw and |SoC - soc_tgt| < 0.04) else P_pv
p_des    = clamp(p_base + k_center * (SoC - soc_tgt), 0, P_rated)

if lookahead enabled and |P_ahead - P_pv| >= lookahead_drop_thresh_kw:
    pre_step = lookahead_alpha_pre * max_step
    if P_ahead < P_pv and P_prev > P_ahead: p_des = min(p_des, P_prev - pre_step)
    if P_ahead > P_pv and P_prev < P_ahead: p_des = max(p_des, P_prev + pre_step)

p_cmd    = clamp(p_des, P_prev - max_step, P_prev + max_step)
```

Because `p_cmd` is unconditionally bounded within `[P_prev - R_max * dt_s, P_prev + R_max * dt_s]`, the actual grid export `P_grid(k)` satisfies `|P_grid(k) - P_grid(k - 1)| / dt_s <= R_max` whenever (a) `E(k)` remains strictly above `soc_min * E_nom` during discharge and (b) inverter curtailment `P_curt >= 0` handles any charging excess at `soc_max`. Moreover, the lookahead term triggers only in the direction matching the upcoming ramp and is clamped to `alpha_pre * max_step < max_step`, preventing forecast errors from ever introducing an overshoot violation.

### Operating Parameters

| Parameter | Default Value | Physical Meaning / Bound |
| --- | --- | --- |
| `p_rated_kw` / `dt_s` | `250.0 kW` / `0.20 s` | Utility-scale inverter rating and `5 Hz` loop period |
| `r_max_kw_per_s` | `2.50 kW/s` | `1.00% P_rated/s` utility ramp ceiling (`0.50 kW/tick`) |
| `e_nom_kj` | `12,000 kJ` (`3.33 kWh`) | Ultracapacitor bank energy at rated voltage |
| `soc_min` / `soc_max` | `0.0625` / `0.98` | Reflects `V_min = 0.25 * V_max` and upper voltage guard |
| `p_uc_max_kw` / `i_max_scale_kw` | `250.0 kW` / `360.0 kW` | Current-limited DC-DC power scaling `sqrt(SoC)` |
| `eta_chg` / `eta_dis` / `leak_kw` | `0.96` / `0.96` / `0.15 kW` | One-way conversion efficiency and standby loss |
| `deadband_kw` | `0.40 kW` | Calm-sky ripple suppression band |
| `soc_lo_target` / `soc_hi_target` | `0.22` / `0.88` | Dynamic PV-coupled reserve endpoints |
| `k_center_kw_per_soc` | `42.0 kW/SoC` | First-order recentering time constant `~298 s` |
| `lookahead_s` / `drop_thresh_kw` | `6.0 s` / `20.0 kW` | Short-horizon cloud-edge lead and activation threshold |
| `lookahead_alpha_pre` | `0.88` | Pre-ramp cap (`2.20 kW/s`, leaving `12%` slew margin) |

## Worked Example & Reproducible Benchmarks

### 30-Minute Broken-Cumulus Trace (`benchmark.py`, Seed `20261221`)

`generate_cloud_transient_profile` creates a deterministic `1,800.0 s` (`9,000`-step, `5 Hz`) broken-cumulus irradiance trace containing steep isolated cloud drops (`94% -> 24%` in `3 s`), clearing enhancement surges (`24% -> 98%` in `4 s`), two back-to-back multi-cloud clusters, and calm high-irradiance plateaus with `sigma = 0.0025 pu` measurement ripple. All three buffered policies share the exact same `UltracapPlant` physics, `12,000 kJ` capacity, `0.96` efficiencies, and upper-rail inverter curtailment fallback so the comparison isolates fixed mid-band centering versus dynamic PV-coupled centering and lookahead pre-damping.

Running `python -B disclosures/energy-ctrl-0007/code/benchmark.py` produces these exact measured results:

| Policy | Compliance | Violations | Max Ramp (kW/s) | Sat. Down (s) | Min / Max SoC | Peak UC (kW) | Throughput (kWh) | Curtail (%) | RMS Ramp (kW/s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `unfiltered_pv` | `41.32%` | `5281` | `74.39` | `0.0` | `0.500 / 0.500` | `0.0` | `0.00` | `0.00%` | `9.75` |
| `fixed_highpass_filter` | `99.36%` | `58` | `249.84` | `33.8` | `0.062 / 0.654` | `177.2` | `23.39` | `0.53%` | `3.53` |
| `adaptive_centered_no_lookahead` | `100.00%` | `0` | `2.50` | `0.0` | `0.169 / 0.841` | `180.2` | `22.92` | `0.01%` | `2.28` |
| `adaptive_centered_lookahead` | `100.00%` | `0` | `2.50` | `0.0` | `0.242 / 0.842` | `171.6` | `19.56` | `0.00%` | `2.26` |
| `adaptive_centered_lookahead (+/-15% noise)` | `100.00%` | `0` | `2.50` | `0.0` | `0.250 / 0.846` | `171.3` | `19.67` | `0.00%` | `2.30` |

Note that `0.062` in the table reflects three-decimal rounding of the hard lower floor `soc_min = 0.0625`. Under `fixed_highpass_filter`, static mid-band centering drains the bank dry during steep cloud shadows, producing `33.8 s` of lower-rail saturation downtime, `58` ramp violations, a `249.84 kW/s` snap drop when discharge power hits zero, and `0.53%` solar curtailment. Adding dynamic PV-coupled centering (`adaptive_centered_no_lookahead`) eliminates every violation and all saturation downtime while keeping `min_soc = 0.169`. Enabling the `6.0 s` lookahead cloud-edge pre-damper (`adaptive_centered_lookahead`) raises `min_soc` further to `0.242` (`+7.3` percentage points of energy margin), trims peak ultracapacitor power from `180.2 kW` to `171.6 kW`, eliminates curtailment (`0.00%`), and reduces cumulative throughput from `22.92 kWh` to `19.56 kWh` (`14.7%` less cycling, and `16.4%` less than `fixed_highpass_filter`). Even with `+/- 15%` uniform forecast error injected on every lookahead sample, the controller maintains `100.00%` compliance, `0` violations, `0.0 s` saturation downtime, and `19.67 kWh` throughput.

## Edge Cases & Failure Modes

1. **Extreme Upward Clearing Surges Near Full Charge:** Starting at `SoC = 0.96`, a step from `20 kW` to `250 kW` saturates charging headroom within seconds. Because the inverter invokes active curtailment `p_curt >= 0`, `max_soc` stays bounded at `<= 0.98` and grid export maintains zero ramp violations.
2. **Nighttime / Zero-Irradiance Standby:** When `P_pv = 0.0 kW` continuously, standby leakage drains energy slowly, yet `UltracapPlant.apply` clamps cleanly at `soc_min = 0.0625` without negative energy or ramp violations (`p_grid = 0.0 kW`).
3. **Calm-Sky Measurement Ripple:** Sub-kilowatt ripple (`+/- 0.15 kW` around `180 kW`) falls inside `deadband_kw = 0.40 kW`; when `SoC` lies within `0.04` of `SoC_tgt`, peak ultracapacitor power stays below `1.0 kW` instead of continuously toggling charge/discharge.
4. **Inaccurate or Offline Lookahead Sensor:** Because `lookahead_alpha_pre = 0.88` sits strictly inside `max_step`, noisy forecasts (`+/- 15%`) cannot violate `R_max`. If the sky imager or perimeter pyranometer drops offline entirely, setting `delta_ahead = 0` degrades smoothly to `adaptive_centered_no_lookahead`, which still achieved `100.00%` compliance and `0.0 s` saturation downtime on the `30`-minute trace.
5. **Invalid Parameter Configurations:** `PVUltracapParams.__post_init__` rejects non-positive ratings/time steps, inverted `[soc_min, soc_max]` bounds, efficiencies outside `(0, 1]`, and `lookahead_alpha_pre` outside `(0, 1]`.

## Verification Summary

All energy conservation equations, hard SoC rail bounds, dynamic centering convergence, ramp-compliance guarantees, forecast-noise robustness, curtailment fallback behavior, calm-sky deadband suppression, night-mode clamping, and parameter checks passed locally on Python (`3.14.3`, strictly Python `3.12+` standard library with zero external dependencies):

- `python -B -m unittest discover -s disclosures/energy-ctrl-0007/code -p "test_*.py" -v`: **`Ran 6 tests in 0.087s — OK`**, covering `test_ultracap_energy_conservation_and_soc_bounds`, `test_strict_ramp_compliance_and_lower_saturation_vs_fixed_hpf`, `test_dynamic_soc_centering_respects_ramp_ceiling`, `test_lookahead_damping_reduces_soc_excursion_and_tolerates_noise`, `test_upward_surge_curtailment_prevents_overcharge_violation`, and `test_deadband_calm_suppression_night_mode_and_param_validation`.
- `python -B disclosures/energy-ctrl-0007/code/benchmark.py`: confirmed `100.00%` ramp compliance (`0` violations, `0.0 s` saturation downtime, `2.50 kW/s` max ramp) for both adaptive policies and the `+/- 15%` noisy-lookahead stress test, versus `99.36%` (`58` violations, `33.8 s` saturation, `249.84 kW/s` snap) for `fixed_highpass_filter` and `41.32%` (`5,281` violations) for `unfiltered_pv`.
- `tools/verify_disclosure.py` (`Gate A`, `Gate B`, `Gate C`): executes isolated unittest checks, validates `prior_art_report.json` (`NOVEL_DELTA_CONFIRMED`), SVG sanitization, safety/confidentiality exclusion scans, multi-page PDF parsing, RFC 3161 `.tsr` digest binding, and exact SHA-256 checksums in `manifest.json`.

## License & AI-Assistance Disclosure

- **Technical Specification and Diagram (`disclosure.md`, `diagrams/architecture.svg`):** Dedicated to the public domain under **CC0 1.0 Universal (`CC0-1.0`)**.
- **Reference Implementation, Benchmark, and Unit Tests (`code/*.py`):** Licensed under the **Apache License, Version 2.0 (`Apache-2.0`)**, including its express patent grant.
- **AI-Assistance Disclosure:** Drafted, implemented, and verified with assistance from **Gemini 4** (`gemini-4-neon`). Every unit test, numerical trace measurement, and cited reference URL was executed and verified locally against the committed bundle files prior to publication.
