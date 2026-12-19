# Sensorless Brushless DC/PMSM Back-EMF Sliding-Mode Observer with Smooth Sigmoid Chattering Suppression and Stall-Torque Recovery

**Disclosure ID:** `edge-hw-0005`  
**Domain Track:** `edge-hw`  
**CPC Classifications:** `H02P 21/18`, `H02P 6/18`, `B25J 9/16`

## Problem Statement & Closest Prior Art

Low-cost robotics actuators, mobile wheel hubs, drones, and industrial servo axes omit optical or magnetic rotor encoders to reduce bill-of-materials cost, harness routing complexity, and mechanical failure points. Sensorless field-oriented control (FOC) instead estimates rotor electrical angle `theta_e` and angular velocity `omega_e` directly from phase voltages and shunt current measurements by extracting the speed-proportional back electromotive force (back-EMF) in stationary `alpha-beta` coordinates.

Classical fixed-gain signum sliding-mode observers (`SignumSMO`) suffer three practical failure modes on embedded 20 kHz microcontrollers:

1. **High-Frequency Switching Chattering and Discrete-Time Instability:** Enforcing a discontinuous `k_slide * sign(i_hat - i)` law with fixed gain sized above peak high-speed back-EMF (`18 V` switching into `L_s = 1.8 mH` at `dt = 50 us`) produces current-estimate overshoot of roughly `0.5 A` per cycle, injecting severe harmonic noise into estimated back-EMF and destabilizing `atan2` angle extraction at low speeds where true back-EMF drops below `4 V`.
2. **Speed-Dependent Filter Phase Lag:** Extracting smooth back-EMF with a fixed cutoff low-pass filter (`LPF`) introduces lag `atan2(omega_e, omega_c)` that varies continuously with rotor speed. Static nominal compensation causes steady-state field-orientation misalignment, degrading torque-per-ampere efficiency during acceleration and load steps.
3. **Permanent Lock Loss After Mechanical Stall:** When a robotic joint strikes a hard stop or suffers a brief mechanical jam, true speed and back-EMF collapse to zero while current commands surge. Standard observers divide noise by near-zero back-EMF amplitude, drift out of phase, and spin uncontrollably or stay jammed once the obstacle clears.

Published motor-control papers examine single-sensor BLDC direct torque control, flywheel adaptive SMO filtering, port-Hamiltonian spacecraft formation control, conventional Simulink PMSM SMO vector control, and MPC-augmented speed controllers without unifying an adaptive-gain speed-scaled sigmoid boundary layer, a dynamic `atan2(omega_hat, omega_c)` lag-compensated normalized quadrature PLL, and a debounced current-ripple/back-EMF stall detector driving synchronous `I/f` torque recovery in an executable pure-Python closed-loop FOC reference. *Position Sensor-less and Adaptive Speed Design for Controlling Brush-less DC Motor Drives* (arXiv, 2018, http://arxiv.org/abs/1808.06768v1) studies single-current trapezoidal BLDC direct torque control rather than sinusoidal `alpha-beta` FOC with normalized PLL lag compensation and mechanical jam recovery. *Design of an improved adaptive sliding mode observer for charge/discharge control in flywheel energy storage systems* (EuropePMC, 2025, https://doi.org/10.1038/s41598-025-99386-x) targets high-speed flywheel energy storage without low-speed robotics mechanical jam detection and `I/f` stall handoff recovery. *Adaptive sliding mode formation control for space interferometer missions* (arXiv, 2026, http://arxiv.org/abs/2609.24693v1) applies adaptive boundary layers to spacecraft orbital control rather than sensorless actuator back-EMF estimation. *Simulation of Non-inductive Vector Control of Permanent Magnet Synchronous Motor Based on Sliding Mode Observer* (arXiv, 2023, http://arxiv.org/abs/2305.04046v1) simulates standard fixed-gain SMO tracking without integrated stall-torque recovery state machines. *Robust speed control of permanent magnet synchronous motors using model predictive and sliding mode strategies* (EuropePMC, 2026, https://doi.org/10.1371/journal.pone.0343999) replaces PI outer loops with predictive sliding-mode speed control rather than addressing sensorless observer chattering suppression and stall recovery.

This disclosure specifies and verifies `PMSMPlant`, `SignumSMO`, `AdaptiveSigmoidSMO`, and the full sensorless FOC closed-loop harness `run_closed_loop_scenario`, reducing chattering RMS by `94.77%` (`25.62 dB`) while recovering closed-loop rotor lock automatically in `47.60 ms` after a hard `200 ms` mechanical stall.

## Detailed Technical Architecture

![Sensorless PMSM Adaptive Sigmoid SMO Architecture](diagrams/architecture.svg)

At each `20 kHz` control tick (`dt_s = 50 us`), the observer and FOC loop execute four tightly coupled stages without encoder feedback:

1. **RK4 Actuator Plant & Current-Sensing Stage (`PMSMPlant`):** Models surface-mounted PMSM electrical dynamics `di/dt = (v - R_s * i - e) / L_s` and mechanical rotor equations `d(omega_m)/dt = (T_e - T_load - B * omega_m) / J` with `7` pole pairs, `psi_f = 0.035 Wb`, `v_bus = 48.0 V`, optional hard-stop clamping (`jammed = True`), and Gaussian shunt current noise (`sigma = 0.02 A`).
2. **Adaptive-Gain Smooth Sigmoid Sliding Law (`AdaptiveSigmoidSMO`):** Replaces discontinuous `sign(err)` switching with a smooth bounded sigmoid `S(err, phi) = 2 / (1 + exp(-clip(err / phi, -25, 25))) - 1`. Sliding gain tracks the instantaneous predicted back-EMF envelope (`k_s = max(k_min, 1.5 * e_pred + 1.5)`), shrinking automatically at low speed to minimize ripple while scaling cleanly above peak back-EMF at high speed. Boundary layer width `phi = max(0.03, phi_base + phi_speed_k * |omega_hat|)` widens slightly at higher speeds for smooth switching without sluggish low-speed response.
3. **Speed-Adaptive LPF with Dynamic Phase-Lag Compensation & Normalized PLL:** Filters switching output `z = (z_alpha, z_beta)` through an exact discrete first-order LPF whose cutoff tracks electrical speed (`omega_c = max(220.0, 3.0 * |omega_hat|)`). Rather than calling raw `atan2` on noisy vectors, a normalized quadrature phase-locked loop evaluates phase error directly at the lag-shifted angle `th_eval = theta_hat - atan2(omega_hat, omega_c)`: `err_pll = (-e_hat_a * cos(th_eval) - e_hat_b * sin(th_eval)) / max(e_mag, 0.5)`. Normalizing by `max(e_mag, 0.5)` keeps loop bandwidth constant across both low-speed (`18 rad/s`) and mid-speed (`60 rad/s`) operating points without dividing by zero near standstill.
4. **Debounced Stall-Torque Detector & `I/f` Recovery State Machine:** Monitors back-EMF magnitude `e_mag`, commanded torque current `|i_q_ref|`, and current-ripple EMA. When `e_mag < e_stall_v` (`1.2 V`) while `|i_q_ref| > i_stall_a` (`0.6 A`) persists for `250` consecutive ticks (`12.5 ms`), the observer transitions from `CLOSED_LOOP` to `STALL_RECOVERY`, holding a controlled open-loop `I/f` synchronous torque ramp (`omega_rec` ramping at `1200 rad/s^2` up to `210 rad/s` electrical, `i_q_ref = 3.0 A`). Once the mechanical jam releases and `e_mag > 3.0 V` with PLL alignment `|err_pll| < 0.35 rad` for `> 200` ticks (`10 ms`), the FSM returns seamlessly to `CLOSED_LOOP`.

## Algorithms, Data Structures & Operating Parameters

### Observer Laws, Exact Lag Cancellation, and Recovery FSM

For electrical angle `theta_e` aligned with the rotor `d`-axis and back-EMF `e = (-omega_e * psi_f * sin(theta_e), omega_e * psi_f * cos(theta_e))`, current error `err = i_hat - i` satisfies `d(err)/dt = (-R_s * err + e - z) / L_s`. On the sliding manifold, equivalent control `z_eq` equals `e`. After speed-adaptive filtering at cutoff `omega_c`:

```text
e_pred   = max(hypot(e_hat_a, e_hat_b), |omega_hat| * psi_f)
k_s      = max(k_min, 1.5 * e_pred + 1.5)
phi      = max(0.03, phi_base + 0.0005 * |omega_hat|)
z_a      = k_s * (2 / (1 + exp(-clip((i_hat_a - i_a) / phi, -25, 25))) - 1)
z_b      = k_s * (2 / (1 + exp(-clip((i_hat_b - i_b) / phi, -25, 25))) - 1)

omega_c  = max(220.0, 3.0 * |omega_hat|)
alpha    = 1 - exp(-omega_c * dt_s)
e_hat    = e_hat + alpha * (z - e_hat)
phi_lag  = atan2(omega_hat, omega_c)
th_eval  = theta_hat - phi_lag
err_pll  = (-e_hat_a * cos(th_eval) - e_hat_b * sin(th_eval)) / max(|e_hat|, 0.5)
```

Because `e_hat` trails true `e` by exactly `phi_lag = atan2(omega_e, omega_c)`, evaluating the quadrature sine detector at `th_eval = theta_hat - phi_lag` yields `sin((theta_e - phi_lag) - (theta_hat - phi_lag)) = sin(theta_e - theta_hat)`, eliminating speed-dependent lag bias without differentiating noisy signals.

### Actuator and Observer Operating Parameters

| Parameter | Value | Physical Role |
| --- | --- | --- |
| `rs_ohm` / `ls_h` | `0.85` Ohm / `1.8` mH | Stator winding resistance and phase inductance |
| `psi_f_wb` / `pole_pairs` | `0.035` Wb / `7` | Permanent-magnet flux linkage and pole-pair count |
| `v_bus` / `i_max_a` | `48.0` V / `10.0` A | Inverter bus voltage (`v_phase_max = 27.7 V`) and current cap |
| `dt_s` | `50` us (`20` kHz) | FOC current loop and observer update period |
| `phi_base` / `k_min` | `0.15` A / `2.0` V | Default sigmoid boundary layer and minimum sliding gain |
| `pll_kp` / `pll_ki` | `160.0` / `6000.0` | Normalized quadrature PLL proportional/integral gains |
| `e_stall_v` / `i_stall_a` | `1.2` V / `0.6` A | Stall trigger thresholds (`250`-tick = `12.5 ms` debounce) |

## Worked Example & Reproducible Benchmarks

### Four-Phase Actuator Trajectory (`benchmark.py`, `24,000` Steps @ `20 kHz`)

Running `python -B disclosures/edge-hw-0005/code/benchmark.py` executes a 1.2-second closed-loop FOC sequence with `0.02 A` Gaussian current noise and a `250 rad/s^2` speed command slew limiter:
- Phase 1 (`0.00–0.35 s`): `80 ms` open-loop `I/f` startup followed by closed-loop mid-speed cruise at `omega_m = 60 rad/s` (`T_load = 0.15 N*m`; steady window `0.20–0.35 s`).
- Phase 2 (`0.35–0.65 s`): Low-speed ramp to `18 rad/s` with a `3x` load torque step (`0.15 -> 0.45 N*m` at `0.45 s`; evaluation window `0.48–0.65 s`).
- Phase 3 (`0.65–0.85 s`): Hard mechanical jam (`jammed = True`, rotor forced to `0 rad/s` under `2.2 N*m` load).
- Phase 4 (`0.85–1.20 s`): Jam release and closed-loop acceleration back to `50 rad/s` (`T_load = 0.20 N*m`; steady evaluation window `1.00–1.20 s`).

| Observer Architecture | Mid-Speed RMSE (`deg`) | Low-Speed Load-Step RMSE (`deg`) | Chattering RMS (`V`) | Post-Stall RMSE (`deg`) | Recovery Time (`ms`) | Stalls Detected | Post-Stall Lock | Runtime (`ms`) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `signum_smo` (baseline) | `134.55` | `132.99` | `25.380` | `134.15` | `-1.00` (failed) | `0` | `False` | `93.9` |
| **`adaptive_sigmoid_smo`** | **`5.28`** | **`8.03`** | **`1.328`** | **`2.25`** | **`47.60`** | **`1`** | **`True`** | `106.1` |

`AdaptiveSigmoidSMO` suppresses switching chattering RMS by **`94.77%` (`25.62 dB`)** relative to the fixed-gain hard-switching `SignumSMO` baseline, which fails to maintain coherent closed-loop phase tracking at `dt = 50 us` under `±18 V` discrete switching spikes. After the `200 ms` hard jam clears, the proposed FSM exits `STALL_RECOVERY` and re-locks inside `< 20 deg` and `< 10 rad/s` of the `50 rad/s` target within **`47.60 ms`**, holding **`2.25 deg` RMSE** thereafter.

### Sigmoid Boundary-Layer Width (`phi_base`) Sweep

| `phi_base` (`A`) | Mid-Speed RMSE (`deg`) | Low-Speed Load-Step RMSE (`deg`) | Chattering RMS (`V`) | Post-Stall RMSE (`deg`) | Post-Stall Lock |
| --- | --- | --- | --- | --- | --- |
| `0.05` | `5.60` | `8.19` | `2.411` | `0.71` | `True` |
| `0.15` | `5.28` | `8.03` | `1.328` | `2.25` | `True` |
| `0.30` | `4.81` | `7.78` | `0.827` | `1.94` | `True` |
| `0.60` | `3.96` | `7.40` | `0.502` | `1.58` | `True` |

Widening `phi_base` from `0.05 A` to `0.60 A` cuts chattering RMS another `4.8x` (`2.411 -> 0.502 V`) while maintaining lock across every phase and improving steady-state tracking (`5.60 -> 3.96 deg`) by suppressing measurement-noise amplification inside the sigmoid slope.

## Edge Cases & Failure Modes

1. **Unramped Step Reversal Commands:** Commanding an instantaneous speed drop (`60 -> 18 rad/s` in one `50 us` tick) drives severe negative `i_q` braking torque, pushing actual rotor speed through zero before the observer's `omega_hat` polarity flips. Enforcing a `250 rad/s^2` reference slew limiter inside the FOC loop prevents unintended direction inversion and PLL polarity flip.
2. **Stall-Trigger False Positives During Light-Load Low-Speed Operation:** At very low speed without torque load, `e_mag` legitimately falls near `1.2 V`. Requiring simultaneous high torque command (`|i_q_ref| > 0.6 A`) plus `250` consecutive debounced ticks (`12.5 ms`) avoids nuisance transitions into `STALL_RECOVERY` during normal coasting.
3. **Sigmoid Overflow Under Large Transient Error:** Evaluating `exp(-err / phi)` directly when current error spikes during voltage saturation causes floating-point overflow. Clamping the normalized argument to `[-25.0, 25.0]` guarantees bounded numerical stability with exact saturation at `±1.0`.
4. **Angle Wraparound Discontinuity at `±pi`:** Subtracting raw angles near the `±180 deg` branch cut corrupts RMSE metrics and PLL updates. Applying `atan2(sin(a), cos(a))` consistently across plant stepping, observer integration, and error logging preserves continuity across the wrap boundary.
5. **Over-Wide Boundary Layer Under Extreme Stator Resistance Drift:** If `phi_base` grows excessively relative to current error under large `R_s` heating drift, steady-state observer gain weakens. Keeping `phi_base` within `0.10–0.60 A` (for a `10 A` drive) preserves robust tracking and rapid post-stall handoff across all tested points.

## Verification Summary

All plant physics, chattering attenuation targets, low-speed load-step margins, stall detection/recovery handoffs, dynamic phase-lag cancellation, wraparound continuity, and deterministic reproducibility passed local verification on Python `3.12`:

- `python -B -m unittest discover -s disclosures/edge-hw-0005/code -v`: **`Ran 7 tests in 0.500s — OK`**, confirming exact analytical back-EMF and torque sign alignment, `> 75%` chattering suppression and superior RMSE vs `SignumSMO`, `< 12 deg` low-speed load-step tracking, automatic stall detection (`stall_events >= 1`) and post-stall lock recovery (`< 12 deg` RMSE), `< 5 deg` zero-lag steady phase bias under dynamic LPF compensation, continuous `±pi` angle wrapping, and bit-identical closed-loop traces across runs.
- `python -B disclosures/edge-hw-0005/code/benchmark.py`: produced the four-phase comparison (`-94.77%` / `25.62 dB` chattering reduction, `47.60 ms` recovery) and `phi_base` sweep tables reported in Section 4.
- `tools/safety_and_redact.py`: confirmed zero confidentiality or dual-use findings (`[]`).
- `tools/desk.py render`, `tools/desk.py timestamp` (RFC 3161 TSA via `https://freetsa.org/tsr`), `tools/desk.py manifest`, and `tools/desk.py check` validate multi-page PDF structure, canonical payload SHA-256 digest binding, and full bundle integrity prior to merge.

## License & AI-Assistance Disclosure

- **Technical Specification and Diagram (`disclosure.md`, `diagrams/architecture.svg`):** Dedicated to the public domain under **CC0 1.0 Universal (`CC0-1.0`)**.
- **Reference Implementation, Benchmark, and Unit Tests (`code/*.py`):** Licensed under the **Apache License, Version 2.0 (`Apache-2.0`)**, including its express patent grant.
- **AI-Assistance Disclosure:** Drafted, implemented, and verified with assistance from **Gemini 4** (`gemini-4-neon`), with all control equations, RK4 closed-loop simulations, unit tests, and verification outputs directly measured against the committed files.
