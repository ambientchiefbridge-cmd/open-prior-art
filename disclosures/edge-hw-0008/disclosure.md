# Thermal-Aware Stepper-Motor Microstepping Current Regulator with Back-EMF Stall-Margin Estimation and Smooth Torque-Derating Envelope

**Disclosure ID:** `edge-hw-0008`  
**Domain Track:** `edge-hw`  
**CPC Classifications:** `H02P 8/12`, `H02P 8/32`, `B25J 9/16`

## Problem Statement & Closest Prior Art

Desktop fabrication machines, microscopy stages, and laboratory liquid handlers drive bipolar hybrid stepper motors in open-loop microstepping mode to avoid optical encoder cost. Fixed-current driving creates two coupled failure modes across changing friction and enclosure temperatures:

1. **Excess Copper Loss and Winding Overheating:** Sizing coil current statically for worst-case binding friction dissipates continuous `I^2 R` power during light cruise. Because copper winding resistance rises at `0.00393 /K`, hot enclosures amplify Joule losses nonlinearly. On our 120 s high-ambient benchmark (`T_amb = 50 C`, `T_ceiling = 100 C`), `fixed_peak_current` (`1.68 A`) dissipates `1,210.13 J` and pushes internal winding temperature to `106.11 C`, spending `36,513` control steps (`36.51 s`) above the insulation ceiling.
2. **Synchronization Loss Under Static Current Reduction:** Lowering coil current statically to save heat removes pull-out torque headroom during transient mechanical jams. On our 28 s variable-friction workload (`seed = 20261224`), `fixed_eco_current` (`1.00 A`) slips `34,580` full steps when rail friction ramps from `0.042 N*m` to `0.210 N*m` and loses synchronization for the rest of the traverse.

The automated multi-source prior-art scan (`prior_art_report.json`, scanned `2026-12-24T08:21:45Z`) screened `13` unique indexed references from arXiv (`source_status.arxiv = "ok"`, `source_status.openalex = "error:HTTPError"`, `source_status.uspto_patentsview = "skipped_no_api_key"`). It returned `novelty_verdict = "NOVEL_DELTA_CONFIRMED"` with `max_overlap_score = 0.0394` against the `0.75` duplicate threshold. None of the five closest retrieved references combines a two-node winding/housing RC Luenberger thermal observer initialized solely from a housing thermistor, a rectified back-EMF cosine stall-margin estimator with asymmetric slew hysteresis, and a C1 cubic-Hermite thermal ceiling that scales coil current and commanded velocity together:

- *Modular multi-axis stepper motor driver with remote control for use in microscopy* (arXiv, 2025, http://arxiv.org/abs/2511.09456v1, overlap `0.0394`) presents an open-source multi-axis microscopy stepper driver board with discrete safety interlocks rather than a coupled back-EMF stall-margin current regulator with an internal RC winding observer and smooth velocity-coupled thermal derating.
- *Design of Induction Machines using Reinforcement Learning* (arXiv, 2023, http://arxiv.org/abs/2306.17626v1, overlap `0.0369`) applies reinforcement learning to offline stator and rotor geometry selection for induction machines instead of real-time closed-loop stepper microstepping current regulation.
- *Rotor Thermal Monitoring Scheme for Direct-Torque-Controlled Interior Permanent Magnet Synchronous Machines via High-Frequency Rotating Flux or Torque Injection* (arXiv, 2021, http://arxiv.org/abs/2106.02116v3, overlap `0.0356`) estimates magnet temperature in DTC-IPMSM traction drives through high-frequency signal injection rather than using a housing-corrected two-node RC observer tied to load-angle stall-margin control and cubic-Hermite feed-rate derating on a hybrid stepper.
- *Precision geometric parameter gage for synchrotron radiation* (arXiv, 2001, http://arxiv.org/abs/physics/0111071v1, overlap `0.0318`) describes an instrumentation stage incorporating a commercial stepper axis without specifying adaptive current scaling or thermal envelope shaping.
- *Optimisation and Loss Analyses of Pulsed Field Magnetisation in a Superconducting Motor with Cryocooled Iron Cores* (arXiv, 2024, http://arxiv.org/abs/2412.01679v1, overlap `0.0275`) models pulsed field magnetization losses in superconducting cryocooled machines via offline finite-element simulation rather than runtime microstepping protection.

This disclosure specifies, implements, and verifies `stepper_thermal_regulator.py`, a deterministic `numpy` and Python standard-library controller tested across two physical scenarios (`seed = 20261224`). On variable friction (`28 s`, `25 C` ambient), `thermal_aware_regulator` records `0` skipped steps, cuts copper energy by `65.74%` (`79.52 J` vs `232.14 J`), and drops below even `fixed_eco_current` (`80.68 J`). On high-ambient thermal stress (`120 s`, `50 C` ambient), it cuts copper energy by `33.08%` (`809.87 J` vs `1,210.13 J`), keeps true winding temperature at `92.58 C` (`0` violations above `100 C`), smoothly scales feed rate down to `0.6386`, and holds `0` skipped steps.

## Detailed Technical Architecture

![Thermal-Aware Stepper Current Regulator Architecture](diagrams/architecture.svg)

The closed-loop architecture executes on a fixed `1 kHz` control tick (`dt = 0.001 s`) and couples three modules inside `stepper_thermal_regulator.py`:

1. **Electromechanical and Two-Node Thermal Plant (`StepperPlantConfig`, `_rk4_mech_step`):** Models a 50-pole-pair hybrid bipolar stepper motor (`200` full steps per revolution) driven by microstepping coil amplitude `I_coil` with sinusoidal torque `tau_em = K_t * I_coil * sin(delta)` where `delta` is the wrapped electrical load angle `theta_e_cmd - theta_e`. Rotor position and angular velocity advance through fourth-order Runge-Kutta (`RK4`) integration. When `|raw_delta| >= pi`, the plant increments `skipped_full_steps` in multiples of `4` full steps and wraps the command phase by `2 * pi`. Two thermal capacitances (`C_w = 8.0 J/K` winding, `C_h = 22.0 J/K` housing) couple through `R_wh = 1.2 K/W` and `R_ha = 7.6 K/W`, driven by temperature-dependent copper loss `I_coil^2 * R(T_w)` plus core loss `k_c * omega_m^2`.
2. **Dual Online Estimators (`BackEmfStallEstimator`, `WindingThermalObserver`):** No direct winding thermistor or shaft encoder is assumed. The back-EMF estimator consumes noisy in-phase (`e_in`) and quadrature (`e_quad`) phase voltages (`sigma = 0.025 V`), rectifies them relative to commanded rotation sign, clamps `e_quad` strictly positive so post-peak angles saturate cleanly to `pi / 2`, filters load angle with an exponential moving average (`alpha_emf = 0.28`), and outputs cosine stall margin `cos(delta_filt)`. Simultaneously, the two-node RC Luenberger observer integrates internal winding and housing states from commanded current and speed, correcting housing drift via `+L_h * (T_h_meas - T_h_hat)` (`L_h = 0.45 s^-1`) against noisy thermistor readings (`sigma = 0.35 C`). At boot, `T_w_hat` initializes blindly to the housing temperature rather than an oracle internal state.
3. **Asymmetric Current Scaler and C1 Thermal-Derating Envelope (`ThermalAwareStepperRegulator`):** Combines a hysteresis deadband `[margin_boost, margin_trim]` (`[0.74, 0.86]`) with asymmetric slew limits: fast urgency-scaled attack (`48.0 A/s * u`, `u` up to `3.0`) when `margin_hat < 0.74`, hold inside `[0.74, 0.86]`, and slow linear decay (`0.45 A/s`) above `0.86`. Above `T_soft = 82.0 C`, a C1 cubic-Hermite smoothstep `h(s) = 3s^2 - 2s^3` maps observed winding temperature across `[82.0 C, 98.2 C]` (`T_ceiling - thermal_guard_c`) to both a continuous thermal current ceiling `I_therm_cap` and a lockstep velocity scale `v_scale` toward `v_min_scale = 0.50`. Scaling commanded speed alongside coil current sheds viscous torque demand (`B_visc * omega_m`) so thermal derating avoids self-inflicted stalls.

## Algorithms, Data Structures & Operating Parameters

### Control Law and Thermal Envelope Equations

At each control step `k` with `dt = 0.001 s`, commanded mechanical speed `omega_cmd`, ambient temperature `T_amb`, and noisy measurements `(e_in_meas, e_quad_meas, T_h_meas)`:

```text
# 1. Two-node RC Luenberger winding temperature observer
R_hat     = R_25 * (1 + 0.00393 * (T_w_hat - 25.0))
P_loss    = I_cmd^2 * R_hat + k_core * (omega_cmd * v_scale)^2
dT_w_hat  = (P_loss - (T_w_hat - T_h_hat) / R_wh) / C_w
dT_h_hat  = ((T_w_hat - T_h_hat) / R_wh - (T_h_hat - T_amb) / R_ha) / C_h
            + L_h * (T_h_meas - T_h_hat)
T_w_hat  += dT_w_hat * dt ;  T_h_hat += dT_h_hat * dt

# 2. Rectified back-EMF load-angle stall-margin estimate
if |omega_cmd * v_scale| >= omega_emf_min:
    ei         = max(0, sign(omega_cmd) * e_in_meas)
    eq         = max(1e-4, sign(omega_cmd) * e_quad_meas)
    delta_inst = clip(atan2(ei, eq), 0, pi / 2)
    delta_filt = (1 - alpha_emf) * delta_filt + alpha_emf * delta_inst
    margin_hat = cos(delta_filt)
    blend      = clip((|omega_cmd * v_scale| - omega_emf_min) / max(1, omega_emf_min), 0, 1)

# 3. C1 cubic-Hermite current cap and lockstep velocity derating
T_eff   = T_ceiling - thermal_guard_c
P_safe  = max(0.1, (T_eff - max(T_amb, T_amb_ref)) / (R_wh + R_ha) - 0.08)
I_safe  = clip(sqrt(P_safe / R(T_eff)), I_min, I_max)
s       = clip((T_w_hat - T_soft) / (T_eff - T_soft), 0, 1)
h       = s * s * (3 - 2 * s)
I_cap   = I_max - h * (I_max - I_safe)
v_scale = 1.0 - h * (1.0 - v_min_scale)

# 4. Asymmetric slew with hysteresis deadband and low-speed floor
if emf_active:
    if margin_hat < margin_boost:
        u = min(3.0, 1.0 + 3.0 * (margin_boost - margin_hat))
        I_next = I_cmd + slew_up * u * dt
    elif margin_hat > margin_trim:
        I_next = I_cmd - slew_down * dt
    floor_a = I_min + (1 - blend) * (I_low_speed - I_min)
    I_next  = max(floor_a, I_next)
else:
    I_next = slew_toward(I_cmd, I_low_speed, slew_up, slew_down, dt)
I_cmd = clip(I_next, I_min, I_cap)
```

Using `h(s) = 3s^2 - 2s^3` eliminates derivative discontinuities at both `T_soft` (`h'(0) = 0`) and `T_eff` (`h'(1) = 0`), preventing step-command jitter and current chatter as the motor rides its thermal ceiling.

### Operating Parameters

| Parameter | Default Value | Unit / Constraint | Role |
| --- | --- | --- | --- |
| `pole_pairs` | `50` | `>= 1` | 200 full steps per mechanical revolution |
| `inertia_kg_m2` | `6.0e-5` | `kg*m^2` (`> 0`) | Combined rotor and reflected stage inertia |
| `torque_const_nm_per_a` | `0.24` | `N*m/A` (`> 0`) | Sine-commutated electromagnetic torque constant |
| `viscous_nm_s_per_rad` | `3.0e-3` | `N*m*s/rad` (`>= 0`) | Rail and belt viscous drag coefficient |
| `r_winding_25_ohm` | `2.8` | `ohm` (`> 0`) | Effective two-phase resistance at `25 C` |
| `c_winding_j_per_k` / `c_housing_j_per_k` | `8.0` / `22.0` | `J/K` (`> 0`) | Winding and housing lumped thermal capacitances |
| `r_wh_k_per_w` / `r_ha_k_per_w` | `1.2` / `7.6` | `K/W` (`> 0`) | Winding-to-housing and housing-to-ambient resistances |
| `i_min_a` / `i_low_speed_a` / `i_max_a` | `0.72` / `1.25` / `1.68` | `A` | Minimum, low-speed floor, and peak coil currents |
| `i_eco_a` | `1.00` | `A` | Reduced static baseline current |
| `margin_boost` / `margin_trim` | `0.74` / `0.86` | `0 < boost < trim < 1` | Cosine stall-margin hysteresis band |
| `slew_up_a_per_s` / `slew_down_a_per_s` | `48.0` / `0.45` | `A/s` (`> 0`) | Asymmetric attack and decay slew rates |
| `omega_emf_min_rad_s` / `alpha_emf` | `3.0` / `0.28` | `rad/s`, `(0, 1]` | Back-EMF activation speed and filter weight |
| `observer_gain_h` | `0.45` | `s^-1` (`> 0`) | Luenberger housing correction gain |
| `t_soft_c` / `t_ceiling_c` / `t_fault_c` | `82.0` / `100.0` / `115.0` | `C` | Derating onset, hard ceiling, and latch fault |
| `thermal_guard_c` / `v_min_scale` | `1.8` / `0.50` | `C`, `[0.05, 1.0]` | Safety reserve below ceiling and minimum speed scale |
| `dt_s` | `0.001` | `s` (`> 0`) | Fixed `1 kHz` simulation and control period |

## Worked Example & Reproducible Benchmarks

Running `python -B disclosures/edge-hw-0008/code/benchmark.py` (`seed = 20261224`) evaluates all three policies over two deterministic workloads. Scenario A (`28.0 s`, `T_amb = 25.0 C`, initial `T_w = 32.0 C`, `T_h = 28.0 C`) models a multi-phase fabrication gantry traverse with two rapid `120 ms` binding ramps (`0.210 N*m` at `t = 8.0-10.5 s` and `0.225 N*m` at `t = 20.0-24.0 s`). Scenario B (`120.0 s`, `T_amb = 50.0 C`, initial `T_w = 82.0 C`, `T_h = 74.0 C`) models a hot enclosure running sustained `0.215 N*m` load with `0.245 N*m` pulses at `35-43 s` and `85-93 s`.

### Scenario A: Variable-Friction Gantry (`28,000` steps)

| Policy | Skipped Steps | Max Angle (deg) | Copper Energy (J) | Mean Current (A) | Jam Peak (A) | Max `T_w` (C) | Obs. RMSE / Final Err (C) | Min `v_scale` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| `fixed_peak_current` | `0` | `34.89` | `232.14` | `1.6800` | `1.6800` | `41.68` | `1.741` / `0.309` | `1.0000` |
| `fixed_eco_current` | `34,580` | `179.99` | `80.68` | `1.0000` | `1.0000` | `33.30` | `1.726` / `0.324` | `1.0000` |
| `thermal_aware_regulator` | `0` | `74.83` | `79.52` | `0.9499` | `1.5036` | `33.81` | `1.717` / `0.289` | `1.0000` |

### Scenario B: High-Ambient Thermal Stress (`120,000` steps)

| Policy | Skipped Steps | Max Angle (deg) | Copper Energy (J) | Mean Current (A) | Max `T_w` (C) | Ceil. Viol. Steps | Obs. RMSE / Final Err (C) | Min `v_scale` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| `fixed_peak_current` | `0` | `63.62` | `1,210.13` | `1.6800` | `106.11` | `36,513` | `1.688` / `0.000` | `1.0000` |
| `fixed_eco_current` | `344,996` | `180.00` | `408.27` | `1.0000` | `82.00` | `0` | `1.696` / `0.127` | `1.0000` |
| `thermal_aware_regulator` | `0` | `97.94` | `809.87` | `1.3909` | `92.58` | `0` | `1.676` / `0.001` | `0.6386` |

In Scenario A, `thermal_aware_regulator` saves `65.74%` copper energy compared with `fixed_peak_current`, drops mean current below `fixed_eco_current` (`0.9499 A` vs `1.0000 A`), boosts dynamically to `1.5036 A` during binding ramps, and finishes with zero skipped steps and `0.289 C` observer residual after starting from a blind `4.0 C` boot offset. In Scenario B, `thermal_aware_regulator` saves `33.08%` copper energy compared with `fixed_peak_current`, eliminates all `36,513` thermal-ceiling violation steps, keeps true winding temperature at `92.58 C`, converges its blind `8.0 C` initial thermal error down to `0.001 C`, and reduces feed rate smoothly to `0.6386` without slipping.

## Edge Cases & Failure Modes

1. **Transient Post-Peak Swing Under Simultaneous Derating and Heavy Load:** In Scenario B, `max_abs_load_angle_deg` briefly reaches `97.94 deg` (`min_stall_margin_true = 0.0`) during the `0.245 N*m` pulse while thermally derated. Because `BackEmfStallEstimator` clamps negative `e_quad` to `1e-4`, `delta_inst` saturates at `90 deg` and pushes current instantly up to the smooth thermal cap while `v_scale` cuts viscous drag, recovering rotor phase without reaching the `180 deg` pole-slip boundary.
2. **Low-Speed and Standstill Back-EMF Dropout:** Below `omega_emf_min_rad_s = 3.0 rad/s`, induced voltage vanishes into the `25 mV` sensing noise floor. Disabling voltage-angle updates and slewing smoothly toward `i_low_speed_a = 1.25 A` preserves static holding torque and clean breakaway acceleration.
3. **Instantaneous Step-Load Discontinuities vs Ramped Jams:** An unphysical instantaneous `5x` torque step while cruising at minimum current can exceed pull-out torque within `5-6 ms`, before electromechanical lag moves enough phase current. Setting `i_min_a = 0.72 A` alongside `margin_boost = 0.74` ensures headroom against abrupt realistic binding ramps (`120 ms` tested here).
4. **Hard Fault Latch Beyond Thermal Ceiling:** If external enclosure heating or blocked cooling pushes `T_w_hat >= 115.0 C`, `fault_latched` locks outputs at `(i_min_a, v_min_scale)` until hardware reset rather than oscillating near the limit.
5. **Configuration Bounds Enforcement:** Both `StepperPlantConfig.__post_init__` and `RegulatorConfig.__post_init__` raise `ValueError` on non-positive thermal/mechanical parameters or inverted bounds such as `t_soft_c >= t_ceiling_c`, `i_min_a >= i_max_a`, or `margin_boost >= margin_trim`.
6. **Hardware Model Mismatch Limitation:** The reference simulation validates the Luenberger observer with matched nominal `R_wh` and `C_w` values and a blind initial temperature offset (`4 C` in A, `8 C` in B). On physical motors with unknown mounting heat-sinking, commissioning should increase `thermal_guard_c` to cover worst-case thermal resistance uncertainty.

## Verification Summary

All tests and benchmarks executed locally using `numpy` and the Python `3.12+` standard library (tested on Python `3.14.3`):

- `python -B -m unittest discover -s disclosures/edge-hw-0008/code -p "test_*.py" -v`: **`Ran 6 tests in 2.420s -- OK`**, covering:
  - `test_determinism_and_zero_skipped_steps_variable_friction` (exact replay determinism, `0` skipped steps, peak load angle `< 90 deg`)
  - `test_copper_loss_reduction_and_beats_eco_baseline_on_slip` (`>= 30%` saving verified at `65.74%`, `fixed_eco_current` slips, dynamic jam boost verified)
  - `test_rc_winding_thermal_observer_accuracy_under_sensor_noise` (blind housing-boot observer RMSE `< 2.0 C` and final error `< 0.5 C` in A and `< 0.2 C` in B)
  - `test_thermal_ceiling_enforced_with_smooth_derating_in_high_ambient` (`fixed_peak_current` breaches `100 C`, proposed records `0` violations, `0` skipped steps, and `min_v_scale = 0.6386`)
  - `test_low_speed_blend_safety_and_jam_attack_response` (cold start under binding profile completes with `0` skipped steps and safe low-speed current floor)
  - `test_config_validation_rejects_invalid_bounds` (`ValueError` on inverted thermal, current, margin, and thermal-capacitance inputs)
- `python -B disclosures/edge-hw-0008/code/benchmark.py`: verified exact metrics reported in both benchmark tables above (`65.74%` and `33.08%` copper-energy reductions, `0` skipped steps, `0` ceiling violations).
- `tools/verify_disclosure.py` (`Gate A`, `Gate B`, `Gate C`): confirms isolated `unittest` execution, `prior_art_report.json` (`NOVEL_DELTA_CONFIRMED`), SVG integrity, confidentiality/safety scans, multi-page PDF structure, RFC 3161 `.tsr` digest binding, and exact SHA-256 entries in `manifest.json`.

## License & AI-Assistance Disclosure

- **Technical Specification and Diagram (`disclosure.md`, `diagrams/architecture.svg`):** Dedicated to the public domain under **CC0 1.0 Universal (`CC0-1.0`)**.
- **Reference Implementation, Benchmark, and Unit Tests (`code/*.py`):** Licensed under the **Apache License, Version 2.0 (`Apache-2.0`)**, including its express patent license grant.
- **AI-Assistance Disclosure:** Drafted, implemented, and verified with assistance from **Gemini 4** (`gemini-4-neon`). Every unit test, numerical simulation figure, and cited reference URL was executed and verified locally against the committed bundle files before publication.
