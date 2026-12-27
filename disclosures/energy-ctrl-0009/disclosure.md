# Electrolyzer Stack Thermal-Ramp and Minimum-Turndown Dispatch Controller with Hydrogen Buffer Pressure Barriers for Intermittent Renewable Feeds

**Disclosure ID:** `energy-ctrl-0009`  
**Domain Track:** `energy-ctrl`  
**CPC Classifications:** `H02J 3/14`, `G05B 13/04`, `Y02E 60/00`

## Problem Statement & Closest Prior Art

Modular proton exchange membrane (PEM) and alkaline electrolyzer banks coupled directly to variable wind and solar feeds face four interacting operational constraints: steep stack thermal ramps during cold starts or sudden cloud recoveries, hydrogen-in-oxygen gas crossover when active stacks drop below minimum turndown load, frequent cold restarts during overnight wind lulls or deep cloud transients, and pressurized hydrogen buffer overpressure during peak midday surpluses. Conventional rule-based staging leaves all four failure modes exposed:

1. **Unbuffered Threshold Staging (`naive_threshold_staging`):** Dividing instantaneous renewable power across fixed `100 kW` power bands with only a `2-minute` low-load drop debounce exposes active stacks to prolonged sub-turndown loading, rapid thermal excursions, cold restarts, and overpressure venting. Over our 48-hour four-stack simulation (`seed = 20261227`), `naive_threshold_staging` suffers `275` turndown violations, `275` hydrogen-crossover trips above `2.0%`, `368` thermal-ramp violations peaking at `3.088 K/min` (against a `1.5 K/min` ceiling), `74` buffer overpressure steps venting `1.115 kg` of hydrogen, and `16` cold-start cycles, yielding `119.776 kg` of captured hydrogen at `60.17 kWh/kg`.
2. **Unreserved Battery Smoothing (`greedy_battery_staging`):** Adding an identical `80 kWh / 60 kW` auxiliary battery energy storage system (BESS) without a bridge state-of-charge (SoC) reserve, warm-standby ring, or thermal/pressure barriers worsens equipment cycling rather than protecting stacks. By spending stored energy greedily whenever power is available, `greedy_battery_staging` depletes the battery to `soc_min = 0.15` before lulls arrive, triggering `31` cold starts, `296` turndown violations, `266` crossover trips, `433` thermal-ramp violations (`2.912 K/min`), and `106` overpressure steps venting `1.155 kg` of hydrogen (`119.801 kg` captured at `59.99 kWh/kg`).

The automated multi-source prior-art scan (`prior_art_report.json`, scanned `2026-12-27T08:21:32Z`) screened `7` unique indexed references across arXiv and Europe PMC (`source_status.arxiv = "ok"`, `source_status.europepmc = "ok"`, `source_status.openalex = "error:HTTPError"`, `source_status.uspto_patentsview = "skipped_no_api_key"`). It returned `novelty_verdict = "NOVEL_DELTA_CONFIRMED"` with `max_overlap_score = 0.0663` against a duplicate threshold of `0.75`. None of the five closest retrieved references couples per-stack thermal-ramp control barrier bisection (`TR-CBF`), an ideal-gas buffer-pressure control barrier (`BP-CBF`), a warm-standby hysteresis ring, a reserved-SoC BESS bridge for minimum-turndown protection, and two-pass efficiency-weighted stack power allocation:

- *Techno-economic optimization of renewable hydrogen infrastructure via AI-based dynamic pricing* (Europe PMC, 2025, https://doi.org/10.1038/s41598-025-17506-z, overlap `0.0663`) evaluates long-term sizing, LCOH, and NPC across hybrid PV-wind-electrolyzer-tank sites rather than closed-loop sub-minute thermal-ramp barriers, crossover ODE protection, or reserved-SoC bridge control.
- *Optimal Operation for Electricity-Hydrogen Integrated Energy System Accounting for Dynamic Traits of Proton Exchange Membrane Electrolyzer* (Europe PMC, 2026, https://doi.org/10.3390/membranes16040127, overlap `0.0596`) models degradation cost terms inside electricity-hydrogen energy system scheduling, without deterministic bisection-inverted thermal-ramp CBF caps, dual-zone BESS reserve partitioning, or online buffer-pressure barrier clamping tied to cooling-loop ramp limits.
- *A Comprehensive Review of Green Hydrogen Technology: Electrolysis Methods, Topologies and Control Strategies, Applications* (Europe PMC, 2025, https://doi.org/10.3390/ma18214826, overlap `0.0275`) surveys electrolysis materials, topologies, and broad control families rather than disclosing an executable multi-stack barrier-dispatch algorithm with verified invariant bounds.
- *A panoramic perspective on green hydrogen systems, economics, and policies: technology selection, cost drivers, and global strategic synergy* (Europe PMC, 2026, https://doi.org/10.3389/fchem.2026.1930519, overlap `0.0269`) addresses policy, cost drivers, and value-chain integration instead of real-time stack staging, turndown crossover control, or buffer-pressure CBF dispatch.
- *A review of electro-hydrogen synergistic systems: from key material breakthroughs, multi-timescale control to full-chain integration* (Europe PMC, 2026, https://doi.org/10.1039/d6ra02235a, overlap `0.0243`) reviews multi-timescale electro-hydrogen systems broadly without specifying the combined `TR-CBF`, `BP-CBF`, reserved BESS bridge, and two-pass mid-load allocation mechanism implemented here.

This disclosure specifies, implements, and verifies `electrolyzer_dispatch.py`, a deterministic `numpy` and Python standard-library controller. On the identical 48-hour trace, `thermal_barrier_dispatch` captures `120.669 kg` of hydrogen (`+0.75%` vs `naive_threshold_staging`, `+0.72%` vs `greedy_battery_staging`, `0.000 kg` vented), cuts specific energy to `57.14 kWh/kg` (`-5.04%` vs naive), reduces cold-start cycles by `75.0%` (`4` vs `16`) and `87.1%` vs greedy (`4` vs `31`), and records `0` turndown violations, `0` crossover trips, `0` thermal-ramp violations (`max |dT/dt| = 1.380 K/min`), and `0` buffer-pressure violations (`max P_buf = 196.96 bar`).

## Detailed Technical Architecture

![Electrolyzer Stack Thermal-Ramp, Minimum-Turndown and Buffer-Pressure Barrier Dispatch Architecture](diagrams/architecture.svg)

The closed-loop simulator and dispatcher execute at `dt_s = 60.0 s` across `2,880` intervals (`48.0 h`), integrating physical state dynamics over `6` internal `10.0 s` sub-steps per control tick across four deterministic modules inside `electrolyzer_dispatch.py`:

1. **Multi-Stack Thermal, Crossover, and Buffer Vessel Plant (`StackSpec`, `PlantConfig`, `simulate_plant`):** Four heterogeneous `100 kW` stacks (`S0`–`S3`) carry distinct thermal capacitances (`620` to `740 kJ/K`) and insulated enclosure resistances (`12.0` to `13.5 K/kW`), with `p_min_kw = 18.0 kW`, `p_standby_kw = 2.5 kW`, `t_cold_c = 40.0 C`, `t_warm_c = 50.0 C`, `t_op_c = 65.0 C`, and `t_max_c = 72.0 C`. Higher-heating-value conversion efficiency peaks near `35%–45%` rated load and drops slightly at cold stack temperatures. Waste heat enters the stack thermal mass while an active cooling loop engages smoothly near `t_op_c`. Gas crossover relaxes toward `0.32 / max(load_frac, 0.03)` percent when `ONLINE` (`tau = 40 s`) and purges toward `0%` (`tau = 30 s`) in `WARM_STANDBY` or `OFF`. Hydrogen enters an ideal-gas `2.5 m^3` buffer vessel (`30–200 bar`, `4.949 bar/kg H2` at `300 K`) serving a diurnal industrial offtake of `2.0–3.0 kg/h`.
2. **Buffer-Pressure Control Barrier (`BP-CBF`):** At each control tick, remaining vessel headroom `h_hi = p_buf_max_bar - p_buf_margin_bar - p_buf_bar` (`p_buf_margin_bar = 3.0 bar`) sets a discrete barrier step ceiling `max_dp_bar = max(0, gamma_p * h_hi)` (`gamma_p = 0.45`). Dividing `max_dp_bar` by `dp_per_kg * dt_h`, adding current offtake mass flow, and converting through the conservative upper-bound conversion factor (`0.78 / 39.41 kg/kWh`) produces a hard bank power cap `p_bank_cap_bp` that stops overpressure before relief valves open.
3. **Thermal-Ramp Control Barrier (`TR-CBF`):** Using a safety margin `r_margin_k_per_min = 0.12 K/min` inside the `1.5 K/min` limit (`r_safe = 1.38 K/min`), each stack computes its maximum allowable waste heat `Q_waste_cap = (r_safe / 60) * C_th + loss_kw + q_cool_avail` and solves `Q_waste(P) <= Q_waste_cap` via `24-step` monotone bisection to obtain `p_max_th[i]`. Above `t_op_c + 2.0 C`, an additional linear derating taper drives `p_max_th[i]` down as temperature approaches `t_max_c = 72.0 C`. Inside the plant sub-steps, the proposed controller also clamps active cooling power so rapid cooldown never breaches `-r_safe`.
4. **Turndown Guard, Dual-Zone BESS Reserve, Warm-Standby Ring & Two-Pass Allocator (`_choose_barrier_dispatch`):** Stacks are ordered with already-`ONLINE` and warm units first, breaking ties by lowest cumulative thermal stress and index. Any `ONLINE` stack receives a mandatory floor `p_guard = p_min_kw + p_turndown_guard_kw = 20.0 kW`. The `80 kWh` BESS splits usable energy into a smoothing zone (`SoC 0.28–0.90`) for absorbing surplus peaks and a reserved bridge zone (`SoC 0.15–0.28`) held strictly for keeping active stacks above `p_guard` or maintaining recently shut-down stacks in `WARM_STANDBY` (`2.5 kW`, up to `20` steps) across cloud dropouts and wind lulls. Surplus power below `p_bank_cap_bp` fills active stacks toward their `45%` peak-efficiency point in Pass 1 and shares remaining headroom proportionally to `p_max_th[i] - p_cmd[i]` in Pass 2.

## Algorithms, Data Structures & Operating Parameters

### Per-Step Coupled Barrier Dispatch Law

At each `60 s` control tick with renewable feed `P_ren`, offtake `m_off`, stack temperatures `T[i]`, prior states `S[i]`, buffer pressure `P_buf`, and battery `SoC`:

```text
# 1. Ideal-gas buffer-pressure barrier (BP-CBF)
h_hi          = p_buf_max_bar - p_buf_margin_bar - P_buf
m_dot_cap     = max(0, m_off + max(0, gamma_p * h_hi) / (dp_per_kg * dt_h))
P_bank_cap_bp = m_dot_cap / (0.78 / 39.41)
P_ren_cap     = min(P_ren, P_bank_cap_bp)

# 2. Per-stack thermal-ramp barrier (TR-CBF) via 24-step bisection
r_safe = r_max_k_per_min - r_margin_k_per_min  # 1.38 K/min
for each stack i:
    loss_i      = (T[i] - t_amb_c) / r_th[i]
    q_cool_i    = clip((T[i] - (t_op_c - 1.5)) * 6.5, 0, q_cool_max[i])
    q_waste_cap = (r_safe / 60) * c_th[i] + loss_i + q_cool_i
    P_max_th[i] = bisect_max_P(Q_waste(P, T[i]) <= q_waste_cap, [0, p_rated[i]])
    if T[i] > t_op_c + 2.0: apply linear derating taper toward t_max_c

# 3. Dual-zone BESS discharge limits
P_dis_smooth = min(p_bat_max, max(0, SoC - soc_bridge_reserve) * e_bat * eta / dt_h)
P_dis_total  = min(p_bat_max, max(0, SoC - soc_min) * e_bat * eta / dt_h)

# 4. Feasible warm-first staging with min-run protection and warm standby
feasible = [i sorted by (not online, not warm, -T[i], stress[i], i) if P_max_th[i] >= p_guard[i]]
select k_target online stacks using P_ren_cap + P_dis_total for retention and P_ren_cap + hysteresis for stage-up
hold recently online / warm stacks in WARM_STANDBY (2.5 kW) from remaining P_ren + P_dis_total budget

# 5. Two-pass efficiency-weighted power allocation within [p_guard[i], P_max_th[i]]
Pass 1: lift each active stack toward min(P_max_th[i], 0.45 * p_rated[i])
Pass 2: distribute remaining surplus proportionally to (P_max_th[i] - P_cmd[i])
BESS net command: charge excess (P_ren - sum(P_cmd)) or discharge deficit up to P_dis_total
```

Notice that `soc_bridge_reserve = 0.28` creates an asymmetric battery policy: the controller never accelerates stack expansion on battery power below `0.28` SoC, reserving `10.4 kWh` strictly to avoid crossover trips and cold-shutdown cycles during deep cloud or lull events. When `P_ren` exceeds `P_bank_cap_bp`, the surplus first charges the BESS up to `soc_max = 0.90` and only curtails once both the buffer barrier and battery ceiling bind.

### Operating Parameters

| Parameter | Default Value | Unit / Constraint | Role |
| --- | --- | --- | --- |
| `dt_s` / `horizon_h` / `substeps` | `60.0` / `48.0` / `6` | `s`, `h`, count | Control interval, horizon, `10 s` ODE sub-step |
| `p_rated_kw` / `p_min_kw` / `p_standby_kw` | `100.0` / `18.0` / `2.5` | `kW` (`4` stacks) | Per-stack rating, crossover floor, warm hold |
| `c_th_kj_per_k` / `r_th_k_per_kw` | `620–740` / `12.0–13.5` | `kJ/K`, `K/kW` | Heterogeneous thermal mass and insulation |
| `t_cold_c` / `t_warm_c` / `t_op_c` / `t_max_c` | `40` / `50` / `65` / `72` | `C` | Cold-start threshold, standby, nominal, ceiling |
| `v_tank_m3` / `p_buf_min` / `p_buf_init` / `p_buf_max` | `2.5` / `30` / `150` / `200` | `m^3`, `bar` | Ideal-gas H2 buffer (`4.949 bar/kg` at `300 K`) |
| `e_bat_kwh` / `p_bat_max_kw` / `eta_bat` | `80.0` / `60.0` / `0.95` | `kWh`, `kW`, ratio | Auxiliary BESS capacity, rating, one-way eff. |
| `soc_min` / `soc_bridge_reserve` / `soc_max` | `0.15` / `0.28` / `0.90` | fraction | Bridge reserve (`10.4 kWh`) and full SoC band |
| `r_max_k_per_min` / `r_margin_k_per_min` | `1.50` / `0.12` | `K/min` | Hard thermal ramp limit and TR-CBF buffer |
| `p_buf_margin_bar` / `gamma_p` | `3.0` / `0.45` | `bar`, `(0, 1]` | BP-CBF pressure cushion and contraction gain |
| `p_turndown_guard_kw` / `crossover_limit_pct` | `2.0` / `2.0` | `kW`, `%` | Guard above `p_min_kw` and H2-in-O2 trip limit |
| `standby_hold_steps` / `min_run_steps` | `20` / `4` | min | Warm-standby retention and minimum online run |

## Worked Example & Reproducible Benchmarks

Running `python -B disclosures/energy-ctrl-0009/code/benchmark.py` (`seed = 20261227`, `4` stacks totaling `400 kW`, `2,880` intervals over `48` hours, `7,576.74 kWh` cumulative renewable supply including AR(1) cloud attenuation, four deep `14–18 min` daytime cloud dropouts, and three deep overnight wind lulls; `117.600 kg` cumulative H2 offtake) produces:

| Policy | Captured H2 (kg) | Vented H2 (kg) | Curtail. (%) | Utilized (kWh) | kWh/kg | Cold Starts | TD Viol. | X-Trips | Ramp Viol. | Max `\|dT/dt\|` | P Viol. | Max P (bar) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `naive_threshold_staging` | `119.776` | `1.115` | `4.89` | `7,206.60` | `60.17` | `16` | `275` | `275` | `368` | `3.088` | `74` | `200.00` |
| `greedy_battery_staging` | `119.801` | `1.155` | `5.14` | `7,187.19` | `59.99` | `31` | `296` | `266` | `433` | `2.912` | `106` | `200.00` |
| `thermal_barrier_dispatch` | `120.669` | `0.000` | `9.00` | `6,895.06` | `57.14` | `4` | `0` | `0` | `0` | `1.380` | `0` | `196.96` |

All three policies satisfy `117.600 kg` offtake with `0.000 kg` shortfall. Key measured trade-offs and gains stand out directly from the trace:

- **Higher Captured Yield with Lower Input Energy:** `thermal_barrier_dispatch` captures `120.669 kg` of hydrogen (`+0.75%` vs `naive_threshold_staging`, `+0.72%` vs `greedy_battery_staging`) while consuming `4.32%` less renewable energy (`6,895.06 kWh` vs `7,206.60 kWh`). Mid-load efficiency weighting drops specific energy from `60.17` to `57.14 kWh/kg` (`-5.04%`), and `BP-CBF` eliminates `1.115–1.155 kg` of relief-valve hydrogen venting.
- **Zero Constraint Violations Across All Four Safety Axes:** Both `TR-CBF` (`1,182` active clamp steps) and `BP-CBF` (`458` active clamp steps) keep maximum ramp rate at `1.380 K/min` (exactly at `r_safe`) and peak tank pressure at `196.96 bar` (just below the `197.0 bar` buffered target). Warm-standby retention (`1,806` stack-steps) plus reserved BESS bridging (`SoC` spanning `0.150–0.900`) reduces cold starts by `75.0%` vs naive (`4` vs `16`) and `87.1%` vs greedy (`4` vs `31`) with `0` turndown violations and `0` crossover trips.
- **Curtailment Trade-Off:** Reported gross curtailment is higher for `thermal_barrier_dispatch` (`9.00%` vs `4.89%` for naive and `5.14%` for greedy) because the baselines keep driving stacks after the tank nears capacity and dump excess hydrogen through overpressure relief valves. On sites with exportable grid sales or larger tube-bundle storage (`> 2.5 m^3`), surplus curtailed power can be monetized or stored without relaxing safety barriers.

## Edge Cases & Failure Modes

1. **Zero-Offtake Full-Buffer Stress:** When industrial offtake drops to `0.0 kg/h` under sustained `380 kW` renewable supply starting at `188.0 bar`, `naive_threshold_staging` trips overpressure relief repeatedly (`pressure_violations > 0`), whereas `thermal_barrier_dispatch` clamps bank power down to zero smoothly via `BP-CBF` (`pressure_barrier_clamps > 0`, `0` violations, `max P_buf <= 200.0 bar`).
2. **Cold-Bank `22 C` Full-Power Startup:** Starting all four stacks cold at `22.0 C` under an abrupt `400 kW` step causes `naive_threshold_staging` to exceed `1.5 K/min` immediately. `TR-CBF` limits initial per-stack waste heat via monotone bisection, tapering power upward as stack temperatures rise so `max |dT/dt| <= 1.50 K/min` with `0` ramp violations.
3. **Deep 20-Minute Cloud Dropout:** During a sudden drop from `110 kW` to `5 kW` for `20` minutes, `thermal_barrier_dispatch` deploys its reserved BESS bridge (`SoC 0.15–0.28`) to maintain minimum turndown or warm standby with `0` turndown violations, `0` crossover trips, and `0` cold restarts, whereas naive threshold staging violates minimum turndown.
4. **Prolonged Overnight Wind Lulls Exceeding Reserve Energy:** The `10.4 kWh` reserve holds warm standby for roughly `1` hour across four stacks (`10 kW` total). Multi-hour lulls still exhaust `SoC` down to `0.15`, allowing unused stacks to cool cleanly into `OFF` (`4` cold starts over `48 h`) rather than attempting unsupported standby heating.
5. **Single-Stack Configuration and Parameter Guards:** Passing a single stack executes cleanly with `0` violations across all four safety metrics. Invalid `StackSpec`, `PlantConfig`, or `ControllerConfig` bounds (`p_min_kw >= p_rated_kw`, non-monotonic pressure/SoC bounds, out-of-range `gamma_p`, or negative margins) raise `ValueError` in dataclass `__post_init__`.
6. **Lumped-Parameter Model Mismatch:** The simulation assumes known lumped `C_th`, `R_th`, ideal-gas vessel compressibility, and stack efficiency curves. Physical deployments should apply real-gas compressibility factors at `200+ bar` and widen `r_margin_k_per_min` and `p_buf_margin_bar` to absorb sensor lag and ambient wind-chill variation.

## Verification Summary

All tests and benchmarks ran locally using `numpy` and the Python `3.12+` standard library (tested on Python `3.14.3`, zero warnings):

- `python -B -m unittest discover -s disclosures/energy-ctrl-0009/code -p "test_*.py" -v`: **`Ran 6 tests in 1.516s -- OK`**, covering:
  - `test_determinism_and_zero_safety_violations` (repeatability, `0` violations across turndown, crossover, thermal ramp, and buffer pressure)
  - `test_outperforms_baselines_on_h2_yield_cold_starts_and_safety` (higher captured H2 than both baselines, fewer cold starts, confirmed violations in naive baseline)
  - `test_cloud_drop_bridging_prevents_crossover_and_cold_start` (`20-min` drop to `5 kW` bridged cleanly with `0` crossover trips and `0` cold starts)
  - `test_buffer_pressure_barrier_prevents_overpressure_under_zero_offtake` (`0` pressure violations at `188 bar` initial pressure and zero offtake vs overpressure in naive baseline)
  - `test_cold_bank_startup_obeys_thermal_ramp_barrier` (`22 C` cold bank step-in held strictly within `1.5 K/min`)
  - `test_parameter_validation_and_single_stack_plant` (`ValueError` guards and clean `1-stack` execution)
- `python -B disclosures/energy-ctrl-0009/code/benchmark.py`: verified exact metrics tabulated above (`120.669 kg` captured H2, `0.000 kg` vented, `57.14 kWh/kg`, `4` cold starts, `0` violations, `1,182` `TR-CBF` clamps, `458` `BP-CBF` clamps).
- `tools/verify_disclosure.py` (`Gate A`, `Gate B`, `Gate C`): confirms isolated `unittest` execution, `prior_art_report.json` (`NOVEL_DELTA_CONFIRMED`), SVG integrity, safety/confidentiality scans, multi-page PDF integrity, RFC 3161 `.tsr` digest binding, and exact SHA-256 entries in `manifest.json`.

## License & AI-Assistance Disclosure

- **Technical Specification and Diagram (`disclosure.md`, `diagrams/architecture.svg`):** Dedicated to the public domain under **CC0 1.0 Universal (`CC0-1.0`)**.
- **Reference Implementation, Benchmark, and Unit Tests (`code/*.py`):** Licensed under the **Apache License, Version 2.0 (`Apache-2.0`)**, including its express patent license grant.
- **AI-Assistance Disclosure:** Drafted, implemented, and verified with assistance from **Gemini 4** (`gemini-4-neon`). Every unit test, numerical simulation figure, and cited reference URL was executed and verified locally against the committed bundle files before publication.
