# Transformer-Thermal-Ceiling EV Fleet Charging Scheduler Using Online Deadline-Laxity Proportional Allocation

**Disclosure ID:** `energy-ctrl-0005`  
**Domain Track:** `energy-ctrl`  
**CPC Classifications:** `H02J 7/00`, `B60L 53/63`, `Y02T 10/70`

## Problem Statement & Closest Prior Art

Workplace parking lots, parcel-delivery depots, and municipal transit yards frequently connect dozens of AC Level-2 electric vehicle supply equipment (EVSE) chargers behind a shared building service transformer rated near `100–250 kVA`. When multiple vehicles arrive across overlapping morning and midday shifts while building base demand and ambient outdoor temperature peak, unsynchronized full-rate charging pushes transformer winding hot-spot temperatures well beyond insulation design limits (`110 C`), accelerating thermal aging exponentially or tripping upstream protective breakers.

Simple fixed-power throttling and naive fair-share schedulers fail across distinct failure modes under mixed departure schedules:

1. **Thermal Overshoot Under Uncontrolled or Static-kW Charging:** Assigning a static current ceiling ignores transformer thermal time constants (long oil thermal inertia around 2 hours versus fast winding hot-spot response around 10 minutes), under-utilizing safe cool morning headroom while still overheating oil-immersed windings during afternoon ambient heatwaves when peak base load coincides with high solar irradiance.
2. **Equal Round-Robin Deadline Misses:** Dividing safe transformer power equally across every connected charger starves early-departing courier vans whose remaining dwell time matches their minimum charge duration, while pouring excess current into full-shift vehicles parked for eight hours that could easily finish later at lower ambient temperatures.
3. **Naive Least-Laxity-First (LLF) Domino Collapse:** Strictly allocating full budget to vehicles with negative laxity—vehicles that can no longer reach `100%` state of charge even at continuous `p_max` before departure—starves borderline feasible vehicles behind them, cascading into widespread missed departures under congested depot shifts.

Published energy-control literature investigates bi-level DSO aggregator flexibility bids, monetary delay-incentive vehicle routing, graph reinforcement-learning safety filters, multi-period AC optimal power flow simulations, and agrochemical actuator reviews without uniting a discrete IEEE C57.91-style two-state top-oil/hot-spot thermal-ceiling lookahead bisection solver with three-tier feasible-first deadline-laxity water-filling. *Coordinated Deliverable Energy Flexibility from EV Aggregators in Distribution Networks* (arXiv, 2025, http://arxiv.org/abs/2501.06679v1) formulates a DSO flexibility-market optimization model rather than an online per-step transformer hot-spot lookahead bisection guard coupled with feasible-first EVSE water-filling. *Incentive-aware Electric Vehicle Routing Problem: a Bi-level Model and a Joint Solution Algorithm* (arXiv, 2021, http://arxiv.org/abs/2110.06441v2) optimizes freight vehicle dispatch routing with customer compensation incentives rather than shared feeder-transformer winding thermal ceilings. *HetGPS: Scalable Graph Multi-Agent Reinforcement Learning with Physics-Anchored Adaptive Safety for EV Charging* (arXiv, 2026, http://arxiv.org/abs/2608.00679v1) trains learned graph policies paired with corrective intervention layers rather than a closed-form zero-training C57.91 thermal bisection controller and deterministic tiered laxity allocator. *BATTPOWER Application: Large-Scale Integration of EVs in an Active Distribution Grid -- A Norwegian Case Study* (arXiv, 2021, http://arxiv.org/abs/2102.02677v2) runs offline multi-period AC OPF simulations over transmission/distribution networks rather than real-time depot EVSE pilot allocation under strict hot-spot temperature ceilings. *Intelligent Perception, Decision-Making and Actuation Technologies for Precision Agrochemical Spraying: Current Advances and Future Perspectives* (EuropePMC, 2026, https://doi.org/10.3390/s26175403) reviews agricultural spraying actuation outside EV grid control.

This disclosure specifies and benchmarks `TransformerThermalModel`, `compute_safe_ev_power_cap`, `waterfill_weighted`, `allocate_laxity_proportional`, and `simulate_fleet` in pure Python, achieving strict zero-violation transformer thermal safety alongside substantially higher on-time charge completion than equal round-robin sharing.

## Detailed Technical Architecture

![Transformer-Thermal-Ceiling EV Fleet Scheduler Architecture](diagrams/architecture.svg)

Closed-loop depot dispatch runs identically at every discrete control interval `dt_min` (reference default `5.0` minutes) through four deterministic stages:

1. **Two-State IEEE C57.91-Style Thermal Observer (`TransformerThermalModel`, `ThermalState`):** Tracks instantaneous top-oil temperature rise `delta_theta_oil_c` (time constant `tau_oil_min = 120.0` min) and winding hottest-spot gradient rise `delta_theta_hs_c` (time constant `tau_w_min = 10.0` min) over measured building base active load `p_base_kw`, aggregate EV active power `p_ev_kw`, reactive components (`base_q_kvar_ratio = 0.30`, EV power factor `0.98`), and outdoor ambient temperature `theta_amb_c`. Apparent load `S_tot` scales normalized per-unit load `K = S_tot / S_rated` into nonlinear ultimate steady-state oil rise (`n_oil = 0.8`, loss ratio `R = 5.0`) and winding rise (`m_w = 0.8`). Exact exponential integration across `substeps = 5` sub-intervals per `dt_min` avoids Euler instability across steep load steps, while `aging_factor_faa()` records relative Arrhenius thermal aging against IEEE `110 C` reference insulation life (`exp(15000/383 - 15000/(T_hs + 273))`).
2. **Instantaneous Safety Interlock and Multi-Step Lookahead Bisection (`compute_safe_ev_power_cap`):** Before dispatching any EV power, the solver checks whether current `state.hot_spot_c()` already equals or exceeds `target_c = theta_hs_ceiling_c - safety_margin_c` (`105.0 - 0.5 = 104.5 C`). If breached, EV allocation drops immediately to `0.0 kW` until the transformer cools back strictly below `target_c`. Otherwise, monotonic 42-step bisection searches `P_ev in [0, site_kw_limit - p_base_kw]` to identify the maximum constant EV load whose predicted peak hot-spot across `guard_steps = 2` consecutive lookahead intervals (`10` minutes ahead) never exceeds `target_c`. Multi-step lookahead catches winding-inertia overshoot that single-step caps miss right before rapid ambient warming.
3. **Three-Tier Feasible-First Laxity Water-Filling Allocator (`allocate_laxity_proportional`):** Active vehicles (`arrival_step <= t < departure_step`, `rem_kwh > 0`) compute remaining time `tau_rem_h`, minimum full-power completion time `t_need_h`, required average rate `r_req_kw = rem_kwh / (eta * tau_rem_h)`, and laxity `laxity_h = tau_rem_h - t_need_h`. Eligible vehicles partition into Tier 1 (urgent feasible: `-1e-6 <= laxity_h <= 0.50 h`), Tier 2 (positive normal laxity: `laxity_h > 0.50 h`), and Tier 3 (strictly infeasible late arrivals: `laxity_h < -1e-6`). Exact active-set water-filling allocates available `p_cap_kw` greedily across tiers in strict priority order while respecting individual vehicle ceilings `min(p_max_kw, rem_kwh / (eta * dt_h))`.
4. **Closed-Loop Feedback Verification (`simulate_fleet`):** Applied setpoints drive the sub-stepped plant observer forward, logging per-step `T_hs(t)`, EV load trace, Arrhenius insulation aging `F_AA`, on-time completions (remaining shortfall `<= 0.05 kWh` at departure), and total fleet energy shortfall.

## Algorithms, Data Structures & Operating Parameters

### Thermal State Equations and Safe Headroom Bisection

At interval `t`, total apparent kVA combines building real/reactive power with EV charging real/reactive demand at fixed displacement power factor `pf = 0.98`:

```text
S_tot = hypot(P_base + P_ev, P_base * q_ratio + P_ev * tan(acos(pf)))
K     = S_tot / S_rated
d_oil_u = delta_oil_r * (((K^2 * R + 1) / (R + 1)) ^ n_oil)
d_hs_u  = delta_hs_r  * (K ^ (2 * m_w))
T_hs(t) = theta_amb(t) + delta_oil(t) + delta_hs(t)
```

Because `d_oil_u` and `d_hs_u` are strictly monotonically increasing in `K >= 0`, and `S_tot` is strictly monotonically increasing in `P_ev >= 0` for non-negative loads, multi-step predicted `peak_{s=1..g} T_hs(t + s)` is strictly monotonic in `P_ev`. Hence `42` iterations of bisection converge unconditionally to within `1e-10 kW` of the exact safe thermal ceiling cap.

### Exact `O(n^2)` Active-Set Weighted Water-Filling

Given tier vehicle power caps `c_i`, positive urgency weights `w_i`, and remaining transformer power budget `B`, `waterfill_weighted` determines multiplier `lambda` satisfying `sum_i min(c_i, lambda * w_i) = min(B, sum_i c_i)`:

```text
if sum(c) <= B: return c
active = [0 .. n-1]
rem = B
while active and rem > 0:
    scale = rem / sum(w[i] for i in active)
    saturated = [i for i in active if scale * w[i] >= c[i]]
    if not saturated:
        for i in active: alloc[i] = scale * w[i]
        break
    for i in saturated:
        alloc[i] = c[i]
        rem -= c[i]
    active = [i for i in active if i not in saturated]
```

Weight expressions balance urgency against required power magnitude: Tier 1 applies `w_i = r_req_i / (max(laxity_i, 0) + 0.05 h)`, strongly boosting nearly-zero-laxity EVs without starving simultaneous urgent peers; Tier 2 applies `w_i = r_req_i / (laxity_i + 0.15 h)`; Tier 3 absorbs leftover thermal headroom only after all feasible vehicles are satisfied, preventing domino failure of achievable deadlines during heavy fleet overload.

| Parameter | Value | Description / Rationale |
| --- | --- | --- |
| `s_rated_kva` | `150.0` kVA | Shared workplace/depot oil-immersed transformer rating |
| `theta_hs_ceiling_c` / guard | `105.0` C / `0.5` C | Conservative insulation ceiling (`104.5` C target cap) vs IEEE `110` C limit |
| `tau_oil_min` / `tau_w_min` | `120.0` / `10.0` min | Top-oil vs fast copper winding thermal time constants |
| `dt_min` / `guard_steps` | `5.0` min / `2` (`10` min) | Dispatch period and lookahead horizon preventing inertia overshoot |
| `urgent_band_h` / `eps_lax_h` | `0.50` h / `0.15` h | Tier 1 deadline urgency band and Tier 2 weight smoothing |

## Worked Example & Reproducible Benchmarks

### Baseline 12-Hour Workplace/Depot Evaluation (`benchmark.py`, Seed `20261218`)

Running `python -B disclosures/energy-ctrl-0005/code/benchmark.py` simulates `144` five-minute intervals (`12` hours) on a `150 kVA` transformer serving peaking building load (`~85 kW` mid-day) and diurnal outdoor temperature peaking at `35.0 C` across `N = 28` mixed-shift EVs (`1/3` urgent courier vans dwelling `1.67–2.67` h at `11.5 kW`, `1/3` medium midday shift dwelling `3.67–5.67` h at `11.5 kW`, `1/3` full-shift vehicles dwelling `6.0–8.67` h at `7.7 kW`, charging efficiency `eta = 0.92`):

| Policy | Peak Hot-Spot (C) | Ceiling Violations (`> 105 C`) | Mean Aging (`F_AA`) | Completed On Time (`<= 0.05 kWh` gap) | Total Shortfall (kWh) | Energy Delivered (kWh) | Sim Runtime (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `uncontrolled_asap` | `209.56` | `64 / 144` | `248.36x` | `23 / 28` (`82.1%`) | `10.91` | `780.4` | `0.67` |
| `thermal_round_robin` | `104.50` | `0` | `0.31x` | `7 / 28` (`25.0%`) | `223.86` | `567.4` | `8.96` |
| `thermal_laxity_proportional` | `104.50` | `0` | `0.33x` | **`12 / 28` (`42.9%`)** | **`196.65`** | **`594.6`** | `9.95` |

Uncoordinated full-rate charging (`239.10 kW` peak EV load) drives winding temperature to catastrophic failure (`209.56 C`, `248.36x` insulation aging acceleration). Both thermal-capped controllers hold peak winding temperature strictly at `104.50 C` (`0` violations, cutting insulation aging by **`753x–801x`**). Using tiered urgency allocation, `thermal_laxity_proportional` raises on-time charge completion from **`25.0%` to `42.9%`** (`+71.4%` more vehicles meeting departure targets) and delivers `+27.2 kWh` additional total energy (`594.6` vs `567.4 kWh`) in `9.95 ms` total simulation time (`~69 us` per control interval) by dispatching power to urgent vehicles before mid-day stalls go idle.

### Fleet-Density Sweep (`peak_amb = 35.0 C`) and Heatwave Sweep (`N = 28`)

| Scenario Sweep | Round-Robin Completion (Shortfall) | Proposed Laxity Completion (Shortfall) | Max Hot-Spot (Violations) |
| --- | --- | --- | --- |
| Density `N = 20` | `8 / 20` (`40.0%`, `94.28 kWh`) | **`15 / 20` (`75.0%`, `91.10 kWh`)** | `104.50 C` (`0`) |
| Density `N = 28` | `7 / 28` (`25.0%`, `223.86 kWh`) | **`12 / 28` (`42.9%`, `196.65 kWh`)** | `104.50 C` (`0`) |
| Density `N = 36` | `3 / 36` (`8.3%`, `394.04 kWh`) | **`8 / 36` (`22.2%`, `400.10 kWh`)** | `104.50 C` (`0`) |
| Density `N = 44` | `3 / 44` (`6.8%`, `572.59 kWh`) | **`12 / 44` (`27.3%`, `607.08 kWh`)** | `104.50 C` (`0`) |
| Ambient `peak = 28.0 C` | `35.7%` (`186.96 kWh`) | **`53.6%` (`148.49 kWh`)** | `104.50 C` (`0`) |
| Ambient `peak = 35.0 C` | `25.0%` (`223.86 kWh`) | **`42.9%` (`196.65 kWh`)** | `104.50 C` (`0`) |
| Ambient `peak = 40.0 C` | `14.3%` (`260.29 kWh`) | **`25.0%` (`266.04 kWh`)** | `104.50 C` (`0`) |

Under severe grid capacity deficits (`N = 36` or `44` vehicles, or `40 C` heatwave with `N = 28`), total fleet demand exceeds the safe `kWh` throughput of a `150 kVA` transformer: `thermal_laxity_proportional` concentrates scarce energy onto achievable vehicles (`27.3%` vs `6.8%` completion at `N = 44`), leaving slightly larger unserved remainders on infeasible late arrivals (`607.08` vs `572.59 kWh`) rather than spreading small fractional charges across all EVs so nearly every vehicle misses its target.

## Edge Cases & Failure Modes

1. **Instantaneous Winding Overshoot From Sudden Ambient or Base-Load Spikes:** If outdoor ambient temperature jumps or base building load spikes so `state.hot_spot_c()` reaches or exceeds `theta_hs_ceiling_c - safety_margin_c`, a one-step decay calculation could superficially permit small positive charging while cooling slightly. The explicit entry guard (`if state.hot_spot_c() >= target_c: return 0.0`) forces zero EV power until the winding physically cools strictly below `target_c`.
2. **Infeasible Tight-Arrival Vehicles Causing Domino Starvation:** Without Tier 3 separation, a single late vehicle arriving with `20 kWh` requested and `25` minutes left (`laxity_h < 0`) would hold near-zero/negative laxity and command top priority until departure while failing its own deadline anyway. Routing `laxity_h < -1e-6` exclusively into Tier 3 protects Tier 1 achievable deadlines unconditionally.
3. **Residual Power Conservation Near Rounding Boundaries:** Fixed-weight proportional clamps without water-filling waste thermal headroom whenever urgent chargers saturate at `p_max_kw`. Active-set water-filling redistributes saturated excess up to `sum(caps)` exactly within machine precision (`1e-12 kW`).
4. **Steep Current Ramp Instabilities in Discrete Timesteps:** Integrating `tau_w_min = 10` minutes with single-step Euler differences risks oscillatory drift across `dt_min = 5` minutes. Sub-stepping analytical exponential decay across five 1-minute slices preserves exact first-order response regardless of load jump amplitude.
5. **High-Reactive Base Load Distorting Power Limits:** Treating feeder limits purely in active kW overlooks apparent kVA copper heating (`I^2 R`). Including both base reactive load and EV displacement power factor inside `S_tot` prevents apparent current overload.

## Verification Summary

All thermal ceiling invariants, power-conservation bounds, staggered-deadline dominance, heatwave interlocks, and deterministic traces passed local verification on Python `3.12` using standard library modules only:

- `python -B -m unittest discover -s disclosures/energy-ctrl-0005/code -v`: **`Ran 7 tests in 0.030s — OK`**, confirming strict thermal monotonicity, zero ceiling breaches under sustained heavy load, exact `1e-9` water-filling conservation and EVSE clamping, urgency ranking vs high-laxity sessions, higher on-time completion and lower total shortfall than `thermal_round_robin`, zero-charge heatwave interlock at `42 C`, and trace determinism across repeated runs.
- `python -B disclosures/energy-ctrl-0005/code/benchmark.py`: produced all baseline and sweep metrics documented in Section 4 (`0` ceiling violations across every density and ambient test point).
- `tools/safety_and_redact.py`: confirmed zero redaction or policy findings (`[]`).
- `tools/desk.py render`, `tools/desk.py timestamp` (RFC 3161 TSA via `https://freetsa.org/tsr`), `tools/desk.py manifest`, and `tools/desk.py check` validate multi-page PDF structure, canonical payload SHA-256 binding, and full bundle integrity prior to merge.

## License & AI-Assistance Disclosure

- **Technical Specification and Diagram (`disclosure.md`, `diagrams/architecture.svg`):** Dedicated to the public domain under **CC0 1.0 Universal (`CC0-1.0`)**.
- **Reference Implementation, Benchmark, and Unit Tests (`code/*.py`):** Licensed under the **Apache License, Version 2.0 (`Apache-2.0`)**, including its express patent grant.
- **AI-Assistance Disclosure:** Drafted, implemented, and verified with assistance from **Gemini 4** (`gemini-4-neon`), with all thermal equations, unit tests, benchmark timings, and safety gates executed and verified against the committed code.
