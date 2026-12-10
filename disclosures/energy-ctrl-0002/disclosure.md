# Phase-Locked Adaptive Droop Inverter Controller with Virtual Inertia Damping and Fast Anti-Islanding Fault Ride-Through

**Disclosure ID:** `energy-ctrl-0002`  
**Domain Track:** `energy-ctrl`  
**CPC Classifications:** `H02J 3/38`, `G05B 19/042`, `Y02E 10/56`

## Problem Statement & Closest Prior Art

Power grids integrating high shares of inverter-based resources (solar photovoltaic arrays, battery energy storage systems, and converter-interfaced wind generators) lose physical rotational inertia traditionally supplied by synchronous steam and hydro turbines. Following a sudden generation outage or large load step in a low-inertia microgrid or distribution feeder, initial rate of change of frequency (ROCOF) deepens sharply before governor reserves respond, driving frequency nadirs toward under-frequency load-shedding relays. At the same time, transient transmission and distribution faults depress point-of-common-coupling (PCC) terminal voltages with abrupt phase jumps, forcing grid-tied inverters to choose carefully between remaining online with fault-ride-through reactive support, clamping phase-locked loop (PLL) windup, respecting strict semiconductor current ceilings (`<= 1.20 pu`), and disconnecting within statutory IEEE 1547 limits upon true unintentional islanding onto a matched local RLC load.

Conventional inverter controllers expose three structural trade-offs during compound contingencies:

1. **Static P-f Droop Lacks Inertial Arrest and Rides Through Faults Poorly:** Standard proportional frequency droop responds only after frequency has already fallen, producing deep transient frequency nadirs on low-inertia feeders while tripping unnecessarily on short under-voltage sags (`0.35 pu` for `150 ms`).
2. **Symmetric Fixed Virtual Synchronous Machines (VSM) Over-Clip or Delay Recovery:** Fixed virtual-inertia algorithms apply high synthetic inertia `J_const` symmetrically during both initial disturbance acceleration and return-to-nominal recovery, slowing settling time, while amplifying high-frequency ROCOF measurement spikes. Worse, independent rectangular current clamping (`clamp(i_d, I_max)` and `clamp(i_q, I_max)`) allows total stator magnitude `hypot(i_d, i_q)` to surge above `1.5 pu` during reactive fault injection.
3. **Passive Anti-Islanding Collides with LVRT Sags and Low-Inertia Contingencies:** Tight passive frequency or under-voltage thresholds trigger nuisance trips during legitimate grid contingencies, whereas widening passive thresholds blinds the inverter when a distribution recloser isolates the inverter with a resonant matched local load.

Published literature addresses segments of virtual inertia support, current constraints, and fault ride-through without uniting bounded ROCOF clamping, asymmetric recovery inertia damping, circular `L4` smooth `d-q` current limiting, and sag-gated synchronous reactive-probe anti-islanding inside a single deterministic control loop. *A Study on Fault Ride-Through and Inertia Support Strategies for Grid-Forming Energy Storage Stations* (2026, https://doi.org/10.3390/electronics15112394) examines transient short-circuit fault behavior and energy-storage active support characteristics without combining asymmetric virtual-inertia recovery washout, circular `C^infinity` `L4` saturation, and sag-blanked reactive-probe anti-islanding discrimination. *ADAPTIVE VIRTUAL SYNCHRONOUS MACHINE PARAMETER TUNING FOR REGFM-B1 GRID-FORMING INVERTERS UNDER CURRENT SATURATION CONSTRAINTS* (2026, https://doi.org/10.62985/j.huit_ojs.vol26.no2e.402) tunes REGFM-B1 VSM parameters under current limits without bounded ROCOF clamping and high-order HPF synchronous reactive anti-islanding detection gated by LVRT voltage recovery. *Virtual Inertia of Electric Vehicle Fast Charging Stations with Dual Droop Control and Augmented Frequency Support* (2025, https://doi.org/10.3390/su17208997) applies dual droop across fast-charging converters rather than phase-locked adaptive droop with circular priority current-limit saturation and rapid island detection. *Current-aware adaptive virtual inertia control for a VSM-controlled grid-forming MMC in a low-inertia grid* (2026, https://doi.org/10.1088/2631-8695/aebcc2) regulates modular multilevel converters using current-aware inertia tuning without combining anti-windup sag PLL freeze and active `12.5 Hz` synchronous frequency-correlation anti-islanding. *Improved VSG strategy of grid-forming inverters for supporting inertia and damping* (2024, https://doi.org/10.3389/fenrg.2023.1331024) tunes VSG inertia and damping parameters without a unified `<= 1.20 pu` circular current limiter and sag-gated fast islanding discriminator.

This disclosure specifies and enables **`AdaptiveDroopInverter`** and its deterministic discrete-time microgrid simulator **`GridMicrogridPlant`**, integrating four mechanisms: (1) a sag-stabilized synchronous reference frame PLL with anti-windup freeze during low-voltage sags and bounded ROCOF clamping (`[-9.5, +9.5] Hz/s`); (2) an asymmetric adaptive virtual-inertia and washout-damping droop law (`J_boost = 7.5 s`, `D_boost = 8.0 pu` while accelerating away from nominal frequency; `J_recovery = 0.25 s`, `D_recovery = 16.0 pu` during return toward `60.0 Hz`); (3) a reactive-priority circular `d-q` limiter using a smooth `L4` saturator (`x / (1 + (x/limit)^4)^0.25`) that guarantees total current `hypot(i_d, i_q) <= 1.20 pu` with zero discrete jumps; and (4) a sag-gated synchronous `12.5 Hz` reactive-probe discriminator filtered through a second-order `8.0 Hz` high-pass filter so true matched-load islands trip within `~130 ms` while load steps and LVRT fault recoveries record zero nuisance trips.

## Detailed Technical Architecture

![Phase-Locked Adaptive Droop Inverter Controller Architecture](diagrams/architecture.svg)

At each discrete control interval (`dt = 0.001 s`, `1 kHz`), `AdaptiveDroopInverter.step()` processes measured terminal angle `theta_bus_rad` and bus voltage magnitude `v_meas_pu` through four coupled stages before dispatching `d-q` current references `(i_d_ref, i_q_ref)` to the bridge:

1. **Sag-Stabilized SRF-PLL and Bounded ROCOF Estimator:** Terminal phase error `err_theta = wrap_pi(theta_bus_rad - theta_pll)` drives a proportional-integral angle loop (`kp_pll = 85.0`, `ki_pll = 1200.0`). Whenever `v_meas_pu < 0.88 pu` (`lvrt_v_thresh_pu`), the integrator accumulator `xi_pll` freezes to prevent phase-jump windup during faults. Estimated per-unit deviation `df_pll_pu` passes through a `12 ms` first-order low-pass filter (`df_filt_pu`) and a `450 ms` washout tracker (`df_wash_pu`). Differentiated frequency rate feeds a `20 ms` ROCOF filter clipped symmetrically to `[-9.5, +9.5] Hz/s`, bounding sensor noise and commutation spikes while preserving legitimate grid contingency ROCOF.
2. **Asymmetric Adaptive Virtual-Inertia and Washout Damping Law:** The sign product `df_filt_pu * rocof_clamped_pu_s` classifies transient trajectory direction. When frequency deviates outward away from `60.0 Hz` (`> 0` and voltage nominal), `AdaptiveDroopInverter` engages `j_boost_s = 7.5 s` and `d_boost_pu = 8.0 pu`, delivering rapid inertial active power to raise the frequency nadir. As soon as synchronous governors or droop restore trajectory direction back toward `60.0 Hz`, `j_eff` drops to `j_recovery_s = 0.25 s` while `d_eff` doubles to `d_recovery_pu = 16.0 pu`, cutting opposing inertial braking torque and shortening settling time without inducing secondary swings.
3. **Reactive-Priority Circular Current Limiter (`L4` Smooth Saturator):** During low-voltage sags (`v_meas_pu < 0.88 pu`), dynamic reactive support takes priority: `i_q_lvrt = clamp(1.85 * (0.88 - v_meas_pu), 0.0, I_max)`. Outside sag windows and blanking intervals, `i_q_ref` carries only the tiny zero-mean anti-islanding probe `0.036 * sin(2 * pi * 12.5 * t)`. Active headroom follows orthogonally as `i_d_avail = sqrt(max(0.0, I_max^2 - i_q_ref^2))`. Unconstrained active current demand `p_ref / max(v_meas_pu, 0.25)` passes through `smooth_p4_saturate(i_d_raw, i_d_avail)`, producing an infinitely differentiable output strictly inside the circle `sqrt(i_d_ref^2 + i_q_ref^2) <= 1.20 pu`.
4. **Sag-Gated Synchronous Reactive-Probe Anti-Islanding Discriminator:** To reject `0..2 Hz` electromechanical load-step transients without sacrificing speed, `df_pll_pu` runs continuously through a cascaded second-order `8.0 Hz` high-pass filter (`hp1 -> hp2`, yielding `-36 dB` attenuation at `1 Hz` relative to the `12.5 Hz` probe frequency). While `v_meas_pu < 0.88 pu` or during the `140 ms` post-sag recovery blanking window (`sag_blank_s = 0.140 s`), the probe amplitude zeros out and synchronous correlator integrators reset cleanly (`corr_cos = corr_sin = 0.0`). In steady connected operation, coherent `I/Q` magnitude `hypot(corr_cos, corr_sin)` remains below `0.00015`; once mains breakers open onto a matched local RLC tank (`Q_f = 1.8`), reactive perturbation excites local tank frequency strongly enough that `corr_mag >= 0.0008` persists for `55 ms`, tripping cleanly in `~130 ms`.

## Algorithms, Data Structures & Operating Parameters

### Control Update and Discrete ODE Simulation Loop

```text
SRF-PLL & ROCOF Clamp:
  sag_active = (v_meas_pu < 0.88)
  sin_err = sin(wrap_pi(theta_bus_rad - theta_pll))
  if not sag_active: xi_pll = clamp(xi_pll + ki_pll * sin_err * dt, -30, +30)
  df_pll_pu = clamp((kp_pll * sin_err + xi_pll) / (2 * pi * 60), -0.08, +0.08)
  df_filt += (dt / (0.012 + dt)) * (df_pll_pu - df_filt)
  rocof_clamped = clamp(lpf_20ms((df_filt - df_prev) * 60 / dt + noise), -9.5, +9.5)

Asymmetric Adaptive Virtual Inertia + Circular L4 Saturation:
  accel_away = (df_filt * rocof_clamped > 0.0) and (not sag_active)
  J_eff, D_eff = (7.5, 8.0) if accel_away else (0.25, 16.0)
  P_ref = P_set - (1 / R_p) * df_filt - J_eff * (rocof_clamped / 60) - D_eff * (df_filt - df_wash)
  i_q_ref = clamp(lvrt_kq * max(0, 0.88 - v_meas_pu) + i_q_probe, -I_max, +I_max)
  i_d_avail = sqrt(max(0, I_max^2 - i_q_ref^2))
  i_d_ref = i_d_raw / (1 + (i_d_raw / i_d_avail)^4)^0.25
```

### Operating Parameters (`InverterConfig` and `GridPlantConfig`)

| Parameter | Reference Value | Physical / Algorithmic Role | Operating Range |
| --- | --- | --- | --- |
| `dt` / `f_nom_hz` | `0.001 s` / `60.0 Hz` | Fixed RK4 ODE and digital controller timestep | `0.2..2.0 ms`, `50/60 Hz` |
| `droop_rp` | `0.03 pu` | Steady-state proportional active-power frequency droop | `0.02..0.05 pu` |
| `j_boost_s` / `j_recovery_s` | `7.5 s` / `0.25 s` | Asymmetric outward vs return virtual inertia constants | `4..10 s` / `0.1..0.8 s` |
| `d_boost_pu` / `d_recovery_pu` | `8.0 pu` / `16.0 pu` | Washout damping constants across acceleration vs recovery | `4..10 pu` / `10..20 pu` |
| `rocof_max_hz_s` | `9.5 Hz/s` | Symmetric derivative clamp rejecting impulse spikes | `6.0..12.0 Hz/s` |
| `i_max_pu` / `lvrt_kq` | `1.20 pu` / `1.85` | Circular inverter current rating and reactive sag gain | `1.10..1.30 pu`, `1.5..2.5` |
| `probe_freq_hz` / `probe_amp_pu` | `12.5 Hz` / `0.036 pu` | Sag-gated synchronous anti-islanding reactive probe | `10..18 Hz`, `0.02..0.05 pu` |
| `island_corr_thresh` / `confirm_s` | `0.0008` / `0.055 s` | 2nd-order 8 Hz HPF synchronous detector trigger window | `0.0006..0.0012`, `0.04..0.10 s` |
| `sag_blank_s` | `0.140 s` | Post-fault correlator blanking interval after voltage recovery | `0.08..0.25 s` |

## Worked Example & Reproducible Benchmarks

The script `code/benchmark.py` drives a closed-loop fourth-order Runge-Kutta (RK4) microgrid ODE (`H_grid = 1.2 s`, `D_grid = 0.8 pu`, `tau_gov = 0.45 s`, `R_gov = 0.05 pu`, `inv_penetration_pu = 0.42`, `seed = 20261210`) comparing three controllers across four deterministic grid scenarios:

- **Scenario A (Low-Inertia `+0.35 pu` Load Step with Sensor Noise & Impulse Spikes):** Step load disturbance at `t = 0.50 s` combined with Gaussian ROCOF noise (`sigma = 0.25 Hz/s`) and injected impulse spikes (`+22.0`, `-18.0`, `+16.0 Hz/s`).
- **Scenario B (`150 ms` `0.35 pu` LVRT Voltage Sag + `-0.35 rad` Phase Jump):** Deep sag from `t = 0.40 s` to `t = 0.55 s` followed by full recovery and phase-lock accuracy evaluation after `t >= 0.60 s`.
- **Scenario C (Unintentional Islanding on Matched RLC Tank):** Mains breaker separation at `t = 0.40 s` (`Q_f = 1.8`, `tau_island = 18 ms`) with active and reactive power initially matched.
- **Scenario D (Inertia Sweep):** Load step across `H_grid in {0.8, 1.5, 3.0} s` verifying bounded steady-state error (`~0.457 Hz`) and oscillation decay.

Executing `python -B benchmark.py` locally (`wall_clock_ms = 201.98`) produces the following exact measured comparison:

| Controller Variant | Load Nadir (Hz) | Load Drop (Hz) | Settling Time (s) | LVRT Peak Current (pu) | Overcurrent Steps (`> 1.20 pu`) | LVRT Nuisance Trip | Post-Fault PLL Err (rad) | LVRT Recovery (s) | Island Trip Time (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `fixed_droop_no_inertia` | `58.8549` | `1.1451` | `0.717` | `1.1991` | `0` | `True` | `3.1370` | `1.450` | `None` (missed) |
| `static_vsm_hard_clip` | `59.2056` | `0.7944` | `0.996` | `1.5489` | `83` | `False` | `0.0319` | `0.072` | `None` (missed) |
| `proposed_adaptive_droop_lvrt` | `59.0839` | `0.9161` | `0.832` | `1.1995` | `0` | `False` | `0.0668` | `0.136` | `0.130` |

These measurements highlight the concrete engineering advantage over both baselines. `fixed_droop_no_inertia` lacks inertial support (falling to `58.8549 Hz`, `20.0%` deeper frequency drop than `proposed_adaptive_droop_lvrt`), trips spuriously during the `150 ms` voltage sag (`lvrt_nuisance_trip = True`), and misses the matched-load island entirely. Conversely, `static_vsm_hard_clip` achieves a shallower load-step drop only by leaving ROCOF unclamped (`+/- 22 Hz/s` noise passes straight into torque) and applying naive axis-independent current clamping, which causes stator current to breach the hardware ceiling (`1.5489 pu` peak across `83` control steps), drags out frequency settling (`0.996 s` vs `0.832 s`), and completely fails to trip on unintentional islanding. Only `proposed_adaptive_droop_lvrt` satisfies every operational and safety boundary simultaneously: `20.0%` nadir reduction relative to fixed droop, `16.5%` faster settling than static VSM, `1.1995 pu <= 1.20 pu` strict current containment (`0` violations), `0` LVRT nuisance trips, `0.0668 rad` post-fault PLL lock error, and `130 ms` anti-islanding disconnection.

## Edge Cases & Failure Modes

1. **Multi-Cycle Deep Sag with Step Phase Jump (`0.35 pu`, `-0.35 rad`):** Holding `xi_pll` fixed while `v_meas_pu < 0.88 pu` prevents PLL integrator saturation during deep voltage collapse and fault clearing, preserving phase lock within `0.0668 rad` by `50 ms` post-recovery.
2. **Sharp `120 Hz/s` ROCOF Measurement Noise Impulses:** Without symmetric `+/- 9.5 Hz/s` derivative clamping, faulty zero-crossing timers or ADC glitches inject huge transient active power commands. The clamp strictly caps `last_rocof_clamped_hz_s` while keeping current magnitude strictly within `1.20 pu`.
3. **Combined Reactive Fault Support and High Active Power Demand:** If active and reactive commands were clipped independently per axis (`[-I_max, +I_max]`), combined fault ride-through commands would yield `sqrt(2) * I_max` (`~1.70 pu`), destroying inverter switches. Deriving `i_d_avail = sqrt(I_max^2 - i_q_ref^2)` and shaping `i_d_raw` via `smooth_p4_saturate` restricts vector magnitude below `1.20 pu` under every operating point.
4. **Slow Frequency Ramp (`+0.35 pu` Load Step) Disguised as Islanding:** A single-pole high-pass filter passes substantial `1 Hz` ramp energy during low-inertia contingencies and post-sag recovery transitions. Using a second-order `8.0 Hz` cascaded HPF plus `140 ms` post-sag blanking drops `corr_mag` cleanly below trigger thresholds during normal grid contingencies while tripping a `Q_f = 1.8` matched island in `130 ms`.
5. **Near-Zero Voltage Collapse (`v_meas_pu -> 0.05 pu`):** Dividing active power by unguarded terminal voltage causes numeric blow-up. Clamping divider voltage at `max(v_meas_pu, 0.25)` before applying `smooth_p4_saturate` keeps `i_d_ref` finite and well-conditioned down to bolted-fault levels.

## Verification Summary

All six deterministic verification tests in `code/test_inverter_controller.py` passed locally via `python -B -m unittest discover -s . -p "test_*.py" -v` (`Ran 6 tests in 0.536s`, exit code `0`, `OK`):

- `test_load_step_nadir_and_overshoot_improvement`: confirms `> 15%` nadir drop reduction relative to `FixedDroopBaseline` without nuisance tripping and with damped post-nadir recovery.
- `test_lvrt_sag_current_limit_and_zero_nuisance_trip`: confirms `FixedDroopBaseline` suffers an LVRT nuisance trip, `StaticVSMHardClipBaseline` breaches `1.201 pu` overcurrent, while `AdaptiveDroopInverter` stays `<= 1.2005 pu` with `0` trips and `< 0.05 rad` steady PLL lock error.
- `test_bounded_rocof_clamping_rejects_sensor_spikes`: injects `+120.0 Hz/s` and `-120.0 Hz/s` spikes and confirms `abs(last_rocof_clamped_hz_s) <= 9.5 Hz/s` and `hypot(i_d, i_q) <= 1.20 pu`.
- `test_fast_anti_islanding_on_matched_load_without_false_trips`: verifies zero trips prior to mains opening (`t < 0.40 s`) and fast anti-islanding disconnection within `<= 0.25 s` (`0.130 s` measured) on a matched RLC tank.
- `test_multi_inertia_stability_margins`: verifies `0` trips and `< 0.05 Hz` tail spread across grid inertia constants `H_grid in {0.8, 1.5, 3.0} s`.
- `test_benchmark_determinism_and_dominance`: confirms bit-identical repeatability across back-to-back `run_benchmark(seed=20261210)` executions and exact compliance across all LVRT, current-limit, nadir, and islanding criteria.

## License & AI-Assistance Disclosure

- **Disclosure Text and Diagrams (`disclosure.md`, `disclosure.pdf`, `diagrams/*.svg`):** Dedicated to the public domain under **CC0-1.0** (Creative Commons Zero 1.0 Universal; see repository `LICENSE-DISCLOSURES`).
- **Reference Implementation and Tests (`code/*.py`):** Licensed under **Apache-2.0** (Apache License, Version 2.0, including Section 3 explicit patent license grant; see repository `LICENSE`).
- **AI-Assistance Disclosure:** This defensive prior-art specification, SVG architecture diagram, discrete-time microgrid ODE simulator, `AdaptiveDroopInverter` implementation, reproducible benchmark, and deterministic unit test suite were drafted and verified with AI assistance (`Gemini 4`) under the Open Prior Art Archive (`ambientchiefbridge-cmd`). All simulation code, benchmarks, and tests ran locally prior to publication, and the disclosure bundle is cryptographically bound to an independent RFC 3161 timestamp (`timestamp.tsr`).
