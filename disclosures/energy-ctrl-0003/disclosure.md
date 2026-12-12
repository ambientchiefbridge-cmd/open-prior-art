# Thermal-Mass Pre-Cooling and Heat-Pump Load-Shifting Controller with Comfort-Envelope Barrier Functions

**Disclosure ID:** `energy-ctrl-0003`  
**Domain Track:** `energy-ctrl`  
**CPC Classifications:** `F24F 11/64`, `G05B 13/02`, `Y02B 30/00`

## Problem Statement & Closest Prior Art

Time-of-use (TOU) utility tariffs increasingly price late-afternoon distribution peaks (`16:00` to `20:00`) at three to four times off-peak rates while heat-pump coefficient of performance (COP) declines simultaneously at high outdoor dry-bulb temperatures. Residential and light-commercial HVAC controllers attempt to shift cooling energy away from peak windows by pre-cooling indoor spaces earlier in the day and raising temperature setpoints during peak hours. In field deployments, however, conventional pre-cooling and setback algorithms suffer three recurring engineering failures:

1. **Unmodeled Structural Thermal Mass Causes Premature Rebound or Blind Setbacks:** Single-node thermostats react exclusively to indoor air temperature `T_a` without tracking the latent temperature `T_m` of drywall, concrete slabs, and interior furnishings. Raising the cooling setpoint abruptly at `16:00` without first charging structural thermal mass leaves warm walls radiating heat into the indoor air, pushing room temperature past comfort limits (`> 25.0 C`) during multi-day heatwaves.
2. **Minimum Modulation Constraints Trigger Compressor Short-Cycling:** Variable-speed inverter heat pumps cannot operate continuously below their minimum compressor modulation threshold (`m_min = 0.20`, approximately `2.5` to `3.1 kW` thermal output under mild outdoor conditions). Naive relay setbacks hovering near an elevated setpoint (`25.0 C +/- 0.15 C`) violate mandatory `15-minute` minimum-on and minimum-off dwell times, accelerating mechanical wear and degrading part-load efficiency.
3. **One-Step Safety Guards Fail Under Mandatory Compressor Lockout Windows:** A discrete control barrier function (CBF) checked only one control step (`5 min`) ahead cannot prevent an upper temperature overshoot if switching the compressor OFF forces a mandatory `15-minute` (`3-step`) lockout while solar and internal gains climb, nor can it prevent lower comfort undershoot if starting the compressor locks it ON at `m_min` for `15 minutes`.

Published literature investigates thermal network identification, demand-response flexibility, remote room sensors, and phase-change materials without uniting a latent-mass Luenberger observer, an analytical-adjoint TOU pre-cooling optimizer, and a dwell-time-consistent discrete control barrier function (DT-CBF) filter inside a deterministic controller. *Data-driven identification of a thermal network in multi-zone building* (2018, http://arxiv.org/abs/1810.07400v1) estimates RC network topology and thermal resistances from building measurements rather than enforcing forward-invariant comfort bounds across mandatory compressor dwell intervals. *Occupant-Oriented Demand Response with Multi-Zone Thermal Building Control* (2023, http://arxiv.org/abs/2301.03376v3) coordinates occupant-weighted multi-zone load shifting without combining a worst-case disturbance DT-CBF safety filter with multi-step minimum-run-time hysteresis verification. *Unmasking the Role of Remote Sensors in Comfort, Energy and Demand Response* (2024, http://arxiv.org/abs/2404.15368v2) evaluates multi-room sensing hardware for thermostat spatial bias rather than single-sensor latent thermal mass observation coupled to analytical-adjoint pre-cooling optimization. *Quantification of flexibility from the thermal mass of residential buildings in England and Wales* (2023, http://arxiv.org/abs/2304.07881v1) quantifies aggregate national housing thermal-mass flexibility potential without specifying an executable closed-loop barrier-certified compressor scheduler. *High-Capacity High-Power Thermal Energy Storage Using Solid-Solid Martensitic Transformations* (2020, http://arxiv.org/abs/2011.12339v1) develops shape-memory thermal storage hardware materials rather than a software pre-cooling and short-cycle-safe inverter dispatch law.

This disclosure specifies and enables **`ThermalMassCBFController`**, **`ThermalMassObserver`**, and the closed-loop four-substep Runge-Kutta simulator **`TwoNodeThermalPlant`**. The controller integrates four mechanisms at each `300 s` (`5-minute`) control tick: (1) a discrete Luenberger observer (`l_air = 0.55`, `l_mass = 0.16`) tracking unmeasured structural mass temperature `T_m` from noisy air temperature measurements (`+/- 0.10 C` Gaussian sensor noise); (2) an exact linear-model analytical-adjoint receding-horizon TOU planner (`96` steps = `8 hours`, grouped into `6-step` `30-minute` modulation blocks) that exploits pre-peak COP and lower tariffs (`$0.12` and `$0.22/kWh` vs `$0.48/kWh`) to sub-cool structural mass; (3) closed-form upper and lower DT-CBF cooling bounds (`[q_cbf_min, q_cbf_max]`) buffered by a `+/- 0.55 kW` worst-case unmodeled disturbance margin and `0.25 C` guard band inside `[20.5 C, 25.0 C]`; and (4) a three-step (`15-minute`) dwell-time lookahead verifier (`_can_dwell_off` and `_can_dwell_on`) that vetoes compressor state transitions whenever remaining locked ON or OFF across the mandatory hysteresis horizon would breach comfort boundaries.

## Detailed Technical Architecture

![Thermal-Mass Pre-Cooling and DT-CBF Controller Architecture](diagrams/architecture.svg)

Each `300 s` discrete control cycle executes four deterministic stages connecting a physical or simulated two-node building thermal network to the variable-speed heat pump:

1. **Two-Node RC Building Thermal Plant (`TwoNodeThermalPlant`):** Indoor thermal dynamics are modeled by coupled air capacitance `C_a = 2,400 kJ/K` and structural mass capacitance `C_m = 30,000 kJ/K` connected via convective/radiative conductance `G_am = 2.40 kW/K`, outdoor-to-air envelope conductance `G_ao = 0.16 kW/K`, and outdoor-to-mass conductance `G_mo = 0.035 kW/K`. Solar insolation `Q_solar` splits `45%` directly to air and `55%` to structural mass, while internal occupancy/appliance heat `Q_int` enters the air node directly. Heat-pump electrical draw `P_elec = u_on * mod * P_elec_max` (`P_elec_max = 3.6 kW`, continuous modulation `mod in [0.20, 1.0]` when ON) converts to cooling `Q_cool = P_elec * COP(T_out)`, where `COP(T_out) = clamp(4.2 - 0.065 * (T_out - 25.0), 2.1, 4.8)`. State updates integrate four `75 s` fourth-order Runge-Kutta (RK4) substeps per `300 s` interval.
2. **Latent Structural Mass Luenberger Observer (`ThermalMassObserver`):** Because practical buildings lack embedded concrete-slab thermometers, the observer propagates `(t_air_hat, t_mass_hat)` across `_step_two_node` using nominal forecast solar/internal heat estimates and prior cooling `prev_q_cool_kw`, then corrects both states with innovation `innov = t_air_meas_c - ta_pred`: `t_air_hat = ta_pred + 0.55 * innov` and `t_mass_hat = tm_pred + 0.16 * innov`. Over the 7-day benchmark with unmodeled stochastic and heatwave heat-gain disturbances, latent mass RMSE settles to `0.0355 C`.
3. **Exact Linear-Adjoint TOU Pre-Cooling Planner (`_plan_precool_power`):** Using `_extract_linear_model`, the controller obtains the exact discrete-time Jacobian `(A_d, B_q)` of the two-node dynamics once at initialization. Every three steps (`15 min`), it precomputes exogenous free-drift increments `(w_a[i], w_m[i])` across an `8-hour` (`96-step`) forecast partitioned into `16` half-hour modulation blocks (`6` steps per block) and runs `28` iterations of projected gradient descent using an exact backward adjoint pass. By combining electricity cost `rate[i] * P_elec_max * dt_hr` (weighted `3.5x` inside the `16:00` to `20:00` peak tariff window to curb demand peaks), quadratic soft comfort barriers outside `[20.75 C, 24.75 C]`, and a terminal mass temperature penalty, the planner shifts cooling into higher-COP midday hours automatically.
4. **Dwell-Time-Consistent DT-CBF and Hysteresis Switch (`_cbf_bounds`, `_can_dwell_off`, `_can_dwell_on`):** From `(t_air_hat, t_mass_hat)`, the safety filter evaluates worst-case single-step warm drift (`q_int_est + 0.55 kW`) and cool drift (`q_int_est - 0.55 kW`) to compute analytical cooling bounds `[q_cbf_min, q_cbf_max]` satisfying `h_hi(k+1) >= (1 - 0.55) * h_hi(k)` and `h_lo(k+1) >= (1 - 0.55) * h_lo(k)`. After clamping the nominal plan inside `[q_cbf_min, q_cbf_max]`, the hysteresis state machine checks `min_on_steps = 3` and `min_off_steps = 3` (`15 min`). Before allowing an ON-to-OFF transition, `_can_dwell_off` rolls out `3` uncooled steps under `+0.55 kW` extra heat gain; if `T_a` would cross `24.75 C`, turn-OFF is vetoed. Symmetrically, before allowing an OFF-to-ON transition (unless upper overheating demands immediate cooling), `_can_dwell_on` rolls out `3` steps at minimum modulation `m_min = 0.20` under `-0.55 kW` disturbance to confirm `T_a` remains above `20.75 C`.

## Algorithms, Data Structures & Operating Parameters

### Discrete Control Barrier Function & Dwell-Time Safety Logic

```text
At each control tick k (dt = 300 s, effective guard band [T_min_eff, T_max_eff] = [20.75, 24.75] C):
  1. Observer Update:
       (ta_pred, tm_pred) = step_two_node(ta_hat, tm_hat, T_out, Q_sol_est, Q_int_est, prev_Q_cool)
       innov = T_air_meas - ta_pred
       ta_hat = ta_pred + 0.55 * innov
       tm_hat = tm_pred + 0.16 * innov

  2. Adjoint TOU Plan (refreshed every 3 steps):
       Forward rollout: x[i+1] = A_d * x[i] + B_q * (mods[block(i)] * Q_max[i]) + w[i], i = 0..95
       Backward adjoint pass: lam[i] = A_d^T * (lam[i+1] + dCost/dx[i]) -> exact grad wrt mods[b]
       mods[b] = clamp(mods[b] - lr * grad[b], 0.0, 1.0);  q_plan = mods[0] * Q_max[0]

  3. One-Step Robust DT-CBF Cooling Bounds (alpha_q = -B_q[0] > 0):
       ta_warm = step_two_node(ta_hat, tm_hat, ..., Q_int_est + d_worst, q_cool=0)[0]
       q_cbf_min = max(0.0, (ta_warm - (T_max_eff - (1 - gamma_hi) * (T_max_eff - ta_hat))) / alpha_q)
       ta_cool = step_two_node(ta_hat, tm_hat, ..., Q_int_est - d_worst, q_cool=0)[0]
       q_cbf_max = max(0.0, (ta_cool - (T_min_eff + (1 - gamma_lo) * (ta_hat - T_min_eff))) / alpha_q)
       q_safe = clamp(q_plan, q_cbf_min, q_cbf_max) if q_cbf_min <= q_cbf_max else clamp(q_cbf_min, 0, Q_max)

  4. Dwell-Time-Verified Hysteresis Switching (min_on = 3, min_off = 3):
       if u_on == 1:
           if on_steps < 3: stay ON in [Q_min_hw, min(Q_max_hw, max(Q_min_hw, q_cbf_max))]
           elif wants_off(q_safe, q_cbf_max, Q_min_hw) and can_dwell_off(3 steps, +d_worst): turn OFF
           else: hold ON (veto premature OFF if 15-min lockout would breach T_max_eff)
       else:
           if off_steps < 3: stay OFF (u_on = 0)
           elif (q_cbf_min > 0) or (wants_on(q_safe, q_cbf_max, Q_min_hw) and can_dwell_on(3 steps, -d_worst)):
               turn ON in [Q_min_hw, min(Q_max_hw, max(Q_min_hw, q_cbf_max))]
           else: stay OFF
```

### Operating Parameters (`BuildingPlantConfig` and `ControllerConfig`)

| Parameter | Reference Value | Physical / Control Function | Practical Range |
| --- | --- | --- | --- |
| `dt_s` / `substeps` | `300.0 s` / `4` | Control period (`5 min`) and RK4 substeps (`75 s`) | `180..600 s`, `2..8` |
| `c_air_kj_k` / `c_mass_kj_k` | `2,400` / `30,000 kJ/K` | Fast indoor air vs structural slab/drywall heat capacities | `1,500..4,000` / `15k..60k kJ/K` |
| `g_ao` / `g_am` / `g_mo` | `0.16` / `2.40` / `0.035 kW/K` | Envelope, air-mass convective, and deep-mass conductances | Building calibrated |
| `p_elec_max_kw` / `m_min` | `3.6 kW` / `0.20` | Heat-pump rated electrical power and minimum inverter turn-down | `2.5..6.0 kW`, `0.15..0.35` |
| `t_min_c` / `t_max_c` / `eps_guard_c` | `20.5` / `25.0` / `0.25 C` | Hard comfort envelope and inner barrier margin (`[20.75, 24.75] C`) | `[19.5..26.0] C`, `0.15..0.5 C` |
| `gamma_hi` / `gamma_lo` | `0.55` / `0.55` | DT-CBF class-K decay rate governing boundary approach speed | `0.30..0.80` |
| `dist_worst_kw` | `0.55 kW` | Worst-case unmodeled gain margin in CBF and dwell lookahead | `0.30..1.00 kW` |
| `min_on_steps` / `min_off_steps` | `3` / `3` (`15 min`) | Mandatory minimum compressor run and off lockout durations | `2..6` steps |
| `horizon_steps` / `block_steps` | `96` (`8 h`) / `6` (`30 min`) | Receding-horizon lookahead and piecewise-constant control blocks | `48..144`, `3..12` |
| `obs_gain_air` / `obs_gain_mass` | `0.55` / `0.16` | Luenberger observer air and latent mass innovation gains | `0.30..0.70` / `0.08..0.25` |

## Worked Example & Reproducible Benchmarks

The benchmark script `code/benchmark.py` drives a deterministic 7-day (`2,016` five-minute steps, `seed = 20261212`) summer cooling profile over the coupled `TwoNodeThermalPlant`. Outdoor temperature oscillates diurnally around `28.5 C +/- 6.0 C` on nominal days (`22.5 C` to `34.5 C`) and escalates during a two-day heatwave on Days 3 and 4 (`+4.5 C` shift, peaking at `39.0 C`, followed by `+1.5 C` on Day 5). Realistic forecast imperfections include unmodeled `+0.30 kW` afternoon heatwave internal gains, `+5%` unmodeled solar gains, stochastic internal gain fluctuations (`sigma = 0.12 kW`), and `+/- 0.10 C` Gaussian thermostat sensor noise. Electricity follows a three-tier TOU tariff: `$0.12/kWh` off-peak (`22:00` to `12:00`), `$0.22/kWh` mid-peak (`12:00` to `16:00` and `20:00` to `22:00`), and `$0.48/kWh` on-peak (`16:00` to `20:00`).

Three controllers are evaluated head-to-head on identical synthetic weather traces:

- **`deadband` (`DeadbandThermostatBaseline`):** Fixed thermostat maintaining `22.8 C +/- 0.6 C` with `15-minute` minimum ON/OFF lockouts and zero TOU awareness.
- **`naive_tou` (`NaiveTOUSetbackBaseline`):** Reactive TOU setback shifting the setpoint from `22.8 C` to `25.0 C +/- 0.15 C` during `16:00` to `20:00` without structural pre-cooling, minimum-run-time lockouts, or DT-CBF safeguards.
- **`proposed` (`ThermalMassCBFController`):** Full Luenberger mass observer, analytical-adjoint 8-hour TOU pre-cooling optimizer, DT-CBF safety bounds, and 3-step dwell-time lock-in verification.

Running `python -B benchmark.py` locally executes all three 7-day simulations (`6,048` closed-loop steps total) in `wall_clock_ms = 1078.74 ms` (`1.08 s`), producing the following measured results:

| Controller Variant | Comfort Violations | Max Overshoot (`C`) | Short-Cycle Violations | Compressor Starts | Total Energy (`kWh`) | Peak-Window `kWh` (`16:00-20:00`) | Peak-Window Avg `kW` | 7-Day TOU Cost (`USD`) | Indoor Air Range (`C`) | Mass Observer RMSE (`C`) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `deadband` | `0` | `0.0000` | `0` | `123` | `129.718` | `34.895` | `1.2462` | `$33.320` | `21.333 .. 23.788` | `N/A` |
| `naive_tou` | `96` | `0.3967` | `263` | `248` | `122.788` | `6.402` | `0.2287` | `$23.345` | `21.813 .. 25.397` | `N/A` |
| `proposed` | `0` | `0.0000` | `0` | `61` | `128.824` | `8.190` | `0.2925` | `$22.051` | `20.745 .. 24.493` | `0.0355` |

Relative to the comfort-compliant `deadband` baseline, `ThermalMassCBFController` reduces on-peak electricity consumption (`16:00` to `20:00`) from `34.895 kWh` down to `8.190 kWh` (**`76.53%` reduction**), cuts peak-window average power from `1.2462 kW` to `0.2925 kW` (**`76.53%` reduction**), lowers total 7-day TOU utility cost from `$33.320` to `$22.051` (**`33.82%` savings**), reduces total energy slightly (`128.824 kWh` vs `129.718 kWh`) by running during higher-COP midday hours, and halves compressor start cycles (`61` vs `123`). Compared with `naive_tou`, `ThermalMassCBFController` eliminates every one of its `96` comfort overshoot violations (capping indoor air strictly at `24.493 C` vs `25.397 C`) and eliminates all `263` compressor short-cycle violations (`0` vs `263`), while still achieving lower overall 7-day TOU cost (`$22.051` vs `$23.345`).

## Edge Cases & Failure Modes

1. **Premature Turn-OFF Immediately Before Peak Heat Gain (`_can_dwell_off`):** When indoor air sits near `24.65 C` under `38.0 C` ambient load and the nominal planner or hysteresis wants to switch OFF, a `15-minute` (`3-step`) mandatory OFF lockout would push indoor air above `24.75 C`. Rolling out `_can_dwell_off` under `+0.55 kW` disturbance detects the upcoming violation and holds the compressor ON safely at minimum modulation.
2. **Minimum-Modulation Over-Cooling at Mild Morning Loads (`_can_dwell_on` and Lower CBF):** When outdoor air drops near `22.5 C`, minimum compressor output (`m_min = 0.20` at `COP ~ 4.4`, `~3.17 kW` cooling) exceeds building sensible gain. Checking `q_cbf_max` during ON state and verifying `_can_dwell_on` under `-0.55 kW` cool disturbance prevents the compressor from driving `T_a` below `20.5 C` during `min_on_steps = 3` lock-in.
3. **Conflicting Upper vs Lower Barrier Bounds (`q_cbf_min > q_cbf_max`):** Under extreme sudden disturbances where one-step warm and cool margins cross, clamping `q_safe_des = clamp(q_cbf_min, 0.0, q_max_hw)` prioritizes upper heat-safety containment over lower over-cooling slack, ensuring bounded overshoot even under unmodeled disturbance bursts.
4. **Latent Mass Initialization Error & Sensor Noise:** Initializing the observer `3.8 C` away from true structural mass temperature (`21.0 C` vs `24.8 C`) under `+/- 0.10 C` measurement noise decays smoothly below `0.45 C` mean error in the last two hours of a single simulated day and achieves `0.0355 C` RMSE across Days 1–7.
5. **Severe Heatwave Forecast Error (`+6.0 C` Heatwave Excursion):** Pushing the heatwave offset from `+4.5 C` to `+6.0 C` (`40.5 C` ambient peak) causes the DT-CBF safety layer to intervene more aggressively during peak hours (`cbf_interventions > 0`), trading peak-kWh deferral dynamically to hold `comfort_violations = 0` and `short_cycle_violations = 0`.

## Verification Summary

All six deterministic unit tests in `code/test_thermal_cbf_controller.py` passed locally after final edits via `python -B -m unittest discover -s . -p "test_*.py" -v` (`Ran 6 tests in 3.631s`, exit code `0`, `OK`):

- `test_two_node_plant_energy_equilibrium_and_cop_curve`: verifies uncooled two-node RC passive thermal rise toward outdoor equilibrium (`T_air > 25.0 C`, `T_mass > 24.5 C`, `<= 30.0 C`) and strictly decreasing COP across warmer ambient temperatures (`COP(22 C) > COP(38 C)`).
- `test_mass_observer_convergence_under_sensor_noise`: injects a `3.8 C` initial mass estimation error (`21.0 C` vs `24.8 C`) plus stochastic gain and sensor noise, confirming steady convergence from `> 3.0 C` initial error down below `0.45 C` mean trailing error.
- `test_zero_comfort_violations_under_severe_heatwave`: simulates 7 days with a `+6.0 C` heatwave boost (`40.5 C` outdoor peak) and verifies `0` comfort violations, `0` short-cycling violations, and strict containment within `[20.5 C, 25.0 C]`.
- `test_dwell_time_cbf_blocks_premature_off_transition`: places `ThermalMassCBFController` at `24.65 C` under `38.0 C` outdoor heat load and confirms `_can_dwell_off` returns `False`, keeping the compressor ON (`u_next == 1`, `mod_next >= m_min`).
- `test_precooling_reduces_peak_kw_and_tou_cost_vs_baselines`: evaluates all three controllers over a 5-day trace (`seed = 777`), verifying `0` comfort and short-cycle violations, `> 30%` peak-window kWh reduction vs `deadband`, lower TOU cost, and elimination of `naive_tou` failures.
- `test_benchmark_determinism_and_dominance`: confirms bit-identical repeatability across two independent `run_benchmark(seed=20261212, days=7)` runs and verifies `0` comfort violations, `0` short-cycle violations, `> 30%` peak-kWh reduction (`76.53%`), and `> 8%` TOU cost savings (`33.82%`).

## License & AI-Assistance Disclosure

- **Disclosure Specification and Diagrams (`disclosure.md`, `disclosure.pdf`, `diagrams/*.svg`):** Dedicated to the public domain under **CC0-1.0** (Creative Commons Zero 1.0 Universal; see repository `LICENSE-DISCLOSURES`).
- **Reference Implementation, Benchmark, and Unit Tests (`code/*.py`):** Licensed under **Apache-2.0** (Apache License, Version 2.0, including Section 3 explicit patent license grant; see repository `LICENSE`).
- **AI-Assistance Disclosure:** This defensive prior-art specification, SVG architecture diagram, two-node RC thermal simulator, Luenberger mass observer, analytical-adjoint TOU pre-cooling planner, dwell-time DT-CBF controller, reproducible benchmark, and deterministic unit test suite were drafted and machine-verified with AI assistance (`Gemini 4`) under the Open Prior Art Archive (`ambientchiefbridge-cmd`). All code, benchmarks, and tests ran locally prior to publication, and the disclosure bundle is bound to an independent RFC 3161 timestamp (`timestamp.tsr`).
