# Sensorless Collision-Detection and Post-Impact Admittance Retraction Controller for Collaborative Robot Joints Using Momentum-Observer Residual Filtering and Friction-Aware Thresholds

**Disclosure ID:** `edge-hw-0009`  
**Domain Track:** `edge-hw`  
**CPC Classifications:** `B25J 9/16`, `G05B 19/406`, `G01L 5/00`

## Problem Statement & Closest Prior Art

Low-cost collaborative robot manipulators omit joint torque sensors and wrist force-torque cells to cut bill-of-materials cost. Without direct torque sensing, controllers must infer external contact strictly from motor-current torque commands and encoder position/velocity readings. Two standard detection baselines suffer a sharp trade-off between nuisance stops during rapid free-space moves and delayed force limiting during contact:

1. **Gravity-Adjusted Motor-Current Threshold (`raw_current_threshold`):** Monitoring `|tau_meas - g(q)|` folds inertial, Coriolis, and friction torques directly into the disturbance signal. On a `2.0 s`, `1 kHz` aggressive free-space trajectory (`seed = 20261226`), peak deviation reaches `[7.486, 3.693] Nm`, forcing calibrated safe thresholds of `[8.25, 4.10] Nm`. During a slow rigid collision (`K_env = 4,000 N/m`, `seed = 20261227`), detection lags to `74.0 ms`, contact force climbs to `11.81 N`, impulse reaches `1.494 N*s`, and damped braking takes `294.0 ms` to clear contact.
2. **Uncompensated Generalized-Momentum Observer (`uncompensated_momentum_observer`):** Removing rigid-body inertial and Coriolis torques cuts the free-space residual, yet ignoring nonlinear Stribeck joint friction still produces `[3.898, 2.410] Nm` free-space peaks. Calibrated safe thresholds of `[4.30, 2.65] Nm` keep false trips at zero but delay slow-collision detection to `18.0 ms` (`11.34 N` peak force, `0.957 N*s` impulse, `305.0 ms` clearance).

The automated multi-source prior-art scan (`prior_art_report.json`, scanned `2026-12-26T08:23:31Z` / `2026-12-26 02:23:31 CT`) screened `7` unique indexed references (`source_status.arxiv = "ok"`, `source_status.europepmc = "ok"`, `source_status.openalex = "error:HTTPError"`, `source_status.uspto_patentsview = "skipped_no_api_key"`). It returned `novelty_verdict = "NOVEL_DELTA_CONFIRMED"` with `max_overlap_score = 0.1085` against a duplicate threshold of `0.75`. None of the five closest retrieved references integrates a trapezoidal Stribeck-compensated momentum observer, a dual-path breakaway/viscous/acceleration-aware threshold envelope, and an overdamped (`zeta >= 1.0`) post-impact admittance retraction controller into a single sensorless pipeline:

- *Disturbance Recognition and Collision Detection of Manipulator Based on Momentum Observer* (Europe PMC, 2020, https://doi.org/10.3390/s20154187, overlap `0.1085`) treats friction as an uncompensated disturbance factor inside a momentum observer rather than pairing parametric Stribeck compensation with a dynamic velocity/acceleration threshold and overdamped admittance retraction.
- *MOB-Net: Limb-modularized Uncertainty Torque Learning of Humanoids for Sensorless External Torque Estimation* (arXiv, 2024, http://arxiv.org/abs/2402.11221v2, overlap `0.0868`) trains neural modules to estimate uncertainty torque residuals on high-dimensional humanoids rather than deterministic closed-form Stribeck compensation, dual-path thresholding, and zero-overshoot retraction.
- *Development of a Virtual Force Sensor for a Low-Cost Collaborative Robot and Applications to Safety Control* (Europe PMC, 2019, https://doi.org/10.3390/s19112603, overlap `0.0744`) estimates external force via a virtual sensor on a low-cost arm without the explicit breakaway/viscous/acceleration envelope and overdamped (`zeta = 1.25`) recoil filter specified here.
- *Contact Detection and Source Discrimination for Closed-Chain Dual-Arm Manipulation Using Momentum Residuals and Dual Wrist Force/Torque Sensing* (Europe PMC, 2026, https://doi.org/10.3390/s26237521, overlap `0.0521`) requires dual wrist force/torque sensors for closed-chain dual-arm disambiguation rather than sensorless single-chain collision retraction.
- *Finite-Time Disturbance Observer for Robotic Manipulators* (Europe PMC, 2019, https://doi.org/10.3390/s19081943, overlap `0.0474`) presents a finite-time disturbance observer for trajectory rejection without collision thresholding or post-impact retraction clearing.

This disclosure specifies, implements, and benchmarks `collision_admittance_controller.py`, a closed-loop `numpy` simulator of a 2-DOF planar collaborative manipulator running at `1 kHz` with explicit `8%` observer friction mismatch and `0.06 Nm` torque-measurement noise. Across both slow rigid and fast compliant impacts, the controller records zero free-space false trips (`peak_threshold_ratio = 0.422`), cuts slow-impact detection latency to `6.0 ms` (`-91.9%` vs `raw_current_threshold`, `-66.7%` vs `uncompensated_momentum_observer`), lowers peak contact force to `7.17 N` (`-39.3%` / `-36.8%`), reduces contact impulse to `0.062 N*s` (`-95.9%` / `-93.5%`), and clears contact in `7.0 ms` with zero re-impact bounces.

## Detailed Technical Architecture

![Sensorless Collision Detection and Admittance Retraction Controller](diagrams/architecture.svg)

The controller couples three closed-loop blocks executing sequentially inside each `1 ms` control tick:

1. **Stribeck-Compensated Generalized-Momentum Observer (`MomentumResidualObserver`):** Using the Lagrangian mass matrix `M(q)`, Christoffel Coriolis matrix `C(q, qd)`, gravity vector `g(q)`, and parametric Stribeck friction estimate `f_hat(qd)` (intentionally mismatched at `0.92x` of the true plant friction), the observer computes the generalized momentum `p = M(q) qd` and avoids numerical differentiation of joint velocity. A trapezoidal integral update driven by gain `K_o = [55.0, 60.0] rad/s` keeps the residual estimate unconditionally stable across discrete step sizes, followed by a first-order low-pass filter (`filter_alpha = 0.35`) yielding `r_filt`. In aggressive free-space motion, Stribeck compensation drops the peak residual from `[3.898, 2.410] Nm` down to `[0.318, 0.218] Nm`.
2. **Friction-Aware Dual-Path Threshold (`FrictionAwareThreshold`):** Because friction modeling error spikes near zero velocity (breakaway transition) and scales with viscous speed and desired inertial acceleration, the detector compares each joint residual against a time-varying envelope `theta_i(qd_i, qdd_ref_i)` combining constant base noise floor, Gaussian breakaway bump, viscous term, and acceleration term. To filter single-sample sensor spikes without delaying sharp impacts, `check()` requires `2` consecutive samples for moderate crossings (`ratio >= 1.0`) but trips in `1` sample on fast high-energy edges (`ratio >= 1.65`).
3. **Zero-Overshoot Admittance Retraction (`AdmittanceRetractionController`):** Immediately upon collision latch, control disconnects from the nominal trajectory and sets a retracted target offset `q_target = q_impact + 0.22 * (r_filt / ||r_filt||)` directly along the estimated external recoil direction (away from the obstacle). An overdamped second-order reference filter (`omega_n = 18.0 rad/s`, `zeta = 1.25 >= 1.0`) generates smooth, monotonic target kinematics `(q_cmd, qd_cmd, qdd_ref)`, tracked with gravity, Stribeck feedforward, and PD feedback clipped to joint torque limits `[38.0, 22.0] Nm`.

## Algorithms, Data Structures & Operating Parameters

### Rigid-Body Dynamics and Trapezoidal Momentum Observer

For the vertical 2-DOF planar manipulator with link masses `m1, m2`, lengths `l1, l2`, CoM offsets `lc1, lc2`, and central inertias `I1 = m1*l1^2/12`, `I2 = m2*l2^2/12`, the Christoffel Coriolis parameterization guarantees exact skew-symmetry of `M_dot - 2C`:

```text
a1 = I1 + m1*lc1^2 + I2 + m2*(l1^2 + lc2^2)
a2 = m2*l1*lc2,   a3 = I2 + m2*lc2^2
M(q)    = [[a1 + 2*a2*cos(q2),  a3 + a2*cos(q2)],
           [a3 + a2*cos(q2),    a3             ]]
h       = -a2*sin(q2)
C(q,qd) = [[h*qd2,  h*(qd1 + qd2)],
           [-h*qd1, 0            ]]

f_hat(qd) = s_m * ((f_c + (f_s - f_c)*exp(-(qd/v_s)^2)) * tanh(qd/v_eps) + f_v*qd)
u[k]      = tau_meas[k] + C(q,qd)^T * qd - g(q) - f_hat(qd)
u_mid     = 0.5 * (u[k-1] + u[k])
r_raw[k]  = K_o * ((p[k] - p0) - (I[k-1] + dt*u_mid + 0.5*dt*r_raw[k-1])) / (1 + 0.5*K_o*dt)
I[k]      = I[k-1] + dt*u_mid + 0.5*dt*(r_raw[k-1] + r_raw[k])
r_filt[k] = (1 - alpha) * r_filt[k-1] + alpha * r_raw[k]
```

### Friction-Aware Threshold and Overdamped Retraction Law

```text
theta_i(qd_i, qdd_ref_i) = base_i
                         + c_brk_i * exp(-(qd_i / v_brk)^2)
                         + c_visc_i * |qd_i|
                         + c_acc_i  * |qdd_ref_i|

ratio = max_i(|r_filt_i| / theta_i)
trip  = (ratio >= 1.65) or (consecutive_hits(ratio >= 1.0) >= 2)

# On collision latch at q_impact:
dir      = r_filt / max(||r_filt||, 1e-6)
q_target = q_impact + retract_rad * dir
qdd_ref  = omega_n^2 * (q_target - q_cmd) - 2*zeta*omega_n*qd_cmd   (zeta = 1.25)
tau_cmd  = clip(M(q)*qdd_ref + g(q) + f_hat(qd) + kp*(q_cmd-q) + kd*(qd_cmd-qd), -tau_max, tau_max)
```

### Plant, Observer, and Controller Parameters

| Parameter | Value | Role |
| --- | --- | --- |
| `m1`, `m2` / `l1`, `l2` | `2.4, 1.6 kg` / `0.45, 0.38 m` | 2-DOF planar manipulator link properties |
| `tau_max` | `(38.0, 22.0) Nm` | Joint actuator saturation limits |
| `f_c`, `f_s`, `f_v` | `(1.8, 1.1)`, `(2.8, 1.7) Nm`, `(1.2, 0.7) Nms/rad` | True plant Stribeck friction |
| `v_s`, `v_eps`, `friction_model_scale` | `0.08`, `0.02 rad/s`, `0.92` | Stribeck shape and `8%` model mismatch |
| `tau_noise_std`, `dt` | `0.06 Nm`, `0.001 s` | Current-torque noise and `1 kHz` control rate |
| `gain_ko`, `filter_alpha` | `(55.0, 60.0) rad/s`, `0.35` | Observer bandwidth and LPF smoothing |
| `base_nm`, `c_brk_nm`, `c_visc`, `c_acc` | `(0.55, 0.35)`, `(0.35, 0.22)`, `(0.14, 0.09)`, `(0.015, 0.01)` | Dynamic threshold envelope |
| `retract_rad`, `omega_n`, `zeta` | `0.22 rad`, `18.0 rad/s`, `1.25` | Overdamped zero-overshoot recoil law |

## Worked Example & Reproducible Benchmarks

All three controllers run identical RK4 plant dynamics (`dt = 1 ms`), identical Stribeck mismatch (`0.92x`), and identical seeded torque noise across three scenarios. Both baseline thresholds (`raw_th = [8.25, 4.10] Nm`, `uncomp_th = [4.30, 2.65] Nm`) are calibrated tightly at roughly `10%` above their exact `aggressive_free_space` peaks (`[7.486, 3.693]` and `[3.898, 2.410] Nm`) so neither baseline carries artificial slack.

Running `python -B disclosures/edge-hw-0009/code/benchmark.py` produced:

### Scenario 1: `aggressive_free_space` (`2.0 s`, no obstacle, `seed = 20261226`)

| Metric | `raw_current_threshold` | `uncompensated_momentum_observer` | `friction_aware_momentum_admittance` |
| --- | ---: | ---: | ---: |
| False Trips | `0` | `0` | `0` |
| Peak Threshold Ratio (`< 1.0` safe) | `0.907` | `0.909` | `0.422` |
| Max Absolute Torque (`Nm`) | `20.45` | `20.45` | `20.45` |
| States Finite | `True` | `True` | `True` |

### Scenario 2: `slow_rigid_collision` (`K_env = 4,000 N/m`, `C_env = 28 Ns/m`, `seed = 20261227`)

| Metric | `raw_current_threshold` | `uncompensated_momentum_observer` | `friction_aware_momentum_admittance` |
| --- | ---: | ---: | ---: |
| Detection Latency (`ms`) | `74.0` | `18.0` | `6.0` |
| Peak Contact Force (`N`) | `11.81` | `11.34` | `7.17` |
| Peak Penetration (`mm`) | `2.91` | `2.64` | `1.07` |
| Contact Impulse (`N*s`) | `1.494` | `0.957` | `0.062` |
| Clearance Time (`ms`) | `294.0` | `305.0` | `7.0` |
| Post-Clearance Re-Impacts | `0` | `0` | `0` |
| Max Absolute Torque (`Nm`) | `20.61` | `15.81` | `38.00` |

### Scenario 3: `fast_compliant_collision` (`K_env = 1,800 N/m`, `C_env = 20 Ns/m`, `seed = 20261228`)

| Metric | `raw_current_threshold` | `uncompensated_momentum_observer` | `friction_aware_momentum_admittance` |
| --- | ---: | ---: | ---: |
| Detection Latency (`ms`) | `19.0` | `7.0` | `4.0` |
| Peak Contact Force (`N`) | `25.09` | `19.62` | `14.69` |
| Peak Penetration (`mm`) | `12.59` | `9.88` | `4.60` |
| Contact Impulse (`N*s`) | `2.302` | `1.982` | `0.211` |
| Clearance Time (`ms`) | `549.0` | `572.0` | `19.0` |
| Post-Clearance Re-Impacts | `0` | `0` | `0` |
| Max Absolute Torque (`Nm`) | `18.06` | `16.31` | `38.00` |

The tables expose one real trade-off: rapid overdamped retraction saturates joint 1 briefly at its `38.0 Nm` actuator limit (`18.0 rad/s` bandwidth, `0.22 rad` recoil offset), whereas passive damped braking peaks at `15.81–20.61 Nm` while holding contact `16x` to `43x` longer (`294–572 ms` vs `7–19 ms`). Lowering `omega_n` or `retract_rad` trades slightly slower clearance for lower retraction torque peaks without disturbing detection latency.

## Edge Cases & Failure Modes

1. **Near-Zero Velocity Breakaway Spikes:** Coulomb-Stribeck sign flips occur sharply near `qd = 0`. Smoothing `sign(qd)` with `tanh(qd / 0.02)` and adding the Gaussian breakaway term `c_brk * exp(-(qd / 0.14)^2)` stops low-speed reversal false trips while keeping steady-motion thresholds compact.
2. **Symmetric Positive-Definiteness and Skew-Symmetry:** `test_dynamics_spd_and_skew_symmetry` verifies `M(q)` eigenvalues remain strictly positive and `|qd^T (M_dot - 2C) qd| < 1e-6`, guarding against energy creation in the modeled dynamics.
3. **Near-Zero Residual Recoil Direction:** If `||r_filt|| <= 1e-6` at latch time, `engage()` falls back to `-sign(qd)` (or normalized `[-1, 1]` when stationary) to avoid division by zero and guarantee a well-defined backoff target.
4. **Actuator Saturation During Fast Retraction:** `compute_torque()` clips commands strictly to `[-tau_max, tau_max]`, keeping states finite and bounded under violent impacts (`max_abs_torque_nm = 38.00 Nm`).
5. **Stationary Gravity-Hold Stability:** Holding zero velocity for `100` ticks under pure gravity compensation keeps observer residuals well inside `theta` with zero nuisance trips.
6. **Input Validation Guards:** Constructors and scenario entry points reject non-positive masses, lengths, `dt`, `v_s`, `v_eps`, `tau_max`, observer gains, zero-norm wall normals, underdamped retraction (`zeta < 1.0`), and unknown controller modes with `ValueError`.

## Verification Summary

All tests and benchmarks ran locally on Python `3.14.3` with `numpy`:

- `python -B -m unittest discover -s disclosures/edge-hw-0009/code -p "test_*.py" -v`: **`Ran 6 tests in 1.283s -- OK`**, verifying:
  - `test_dynamics_spd_and_skew_symmetry` (`M(q)` SPD and `|qd^T (M_dot - 2C) qd| < 1e-6`)
  - `test_zero_false_trips_on_aggressive_free_space` (`0` false trips, `peak_threshold_ratio = 0.422 < 1.0`)
  - `test_slow_collision_faster_detection_and_lower_peak_force` (`6.0 ms` latency, `7.17 N` peak, `0.062 N*s` impulse)
  - `test_zero_overshoot_admittance_retraction_clears_contact` (`7.0 ms` clearance, `0` re-impacts)
  - `test_fast_collision_torque_bounds_and_force_reduction` (`tau <= 38.0 Nm`, `14.69 N` peak, `0` re-impacts)
  - `test_stationary_hold_and_parameter_validation` (`100`-tick zero-trip hold, `ValueError` guards)
- `python -B disclosures/edge-hw-0009/code/benchmark.py`: produced the exact figures tabulated above across all three scenarios and modes.
- `tools/verify_disclosure.py` (`Gate A`, `Gate B`, `Gate C`): confirms isolated `unittest` execution, `prior_art_report.json` (`NOVEL_DELTA_CONFIRMED`), SVG integrity, safety/exclusion scans, multi-page PDF integrity, RFC 3161 `.tsr` digest binding, and exact SHA-256 entries in `manifest.json`.

## License & AI-Assistance Disclosure

- **Technical Specification and Diagram (`disclosure.md`, `diagrams/architecture.svg`):** Dedicated to the public domain under **CC0 1.0 Universal (`CC0-1.0`)**.
- **Reference Implementation, Benchmark, and Unit Tests (`code/*.py`):** Licensed under the **Apache License, Version 2.0 (`Apache-2.0`)**, including its express patent grant.
- **AI-Assistance Disclosure:** Drafted, implemented, and verified with assistance from **Gemini 4** (`gemini-4-neon`). Every unit test, numerical dynamics benchmark result, and cited reference URL was executed and verified locally against the committed bundle files before publication.
