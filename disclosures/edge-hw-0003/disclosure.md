# Closed-Loop Kinematic Self-Calibration for Low-Cost Articulated Arms Using Planar-Touch Constraints and Levenberg-Marquardt DH Parameter Identification

**Disclosure ID:** `edge-hw-0003`  
**Domain Track:** `edge-hw`  
**CPC Classifications:** `B25J 9/16`, `G05B 19/401`

## Problem Statement & Closest Prior Art

Low-cost articulated robotic manipulators built from 3D-printed housings, extruded aluminum links, and hobby or light-industrial gearmotors routinely suffer `5` to `15 mm` end-effector positioning errors across their reachable workspace. Those errors stem from mechanical assembly tolerances: joint encoder zero-offsets (`0.5` to `2.0 deg`), machined link-length and offset deviations (`1.5` to `3.0 mm`), and joint-axis perpendicularity twists (`0.4` to `0.7 deg`). While industrial integrators resolve these errors with laser trackers or optical coordinate measuring machines costing tens of thousands of dollars, makers, educational labs, and small automation cells lack external metrology hardware.

Touching an ordinary flat reference surface (such as a granite surface plate, float-glass sheet, or precision-milled tooling plate) with a single binary contact probe on the end effector eliminates external 3D trackers. In practice, however, naive planar-touch calibration fails for four structural reasons:

1. **Global Length-Scale Ambiguity:** Under a pure planar constraint `n^T p(q) - h = 0` with an uncalibrated plane height `h` and zero tool offset, multiplying every link length `a_i`, link offset `d_i`, and plane offset `h` by any positive scalar yields zero residual. Link lengths (`da_2`, `da_3`) become completely indistinguishable from plane height `h`.
2. **Base-Frame and Parallel-Axis Gauge Modes:** Base rotation `dtheta_1` and base height `dd_1` are mathematically collinear with the unknown plane tilt `(rx, ry)` and offset `h`. Worse, when shoulder and elbow axes are nominally parallel (`alpha_2 = alpha_3 = 0`), horizontal link offset `dd_4` has zero normal sensitivity on a horizontal plane. Including these gauge modes in unweighted Gauss-Newton or standard L2 Levenberg-Marquardt causes severe ill-conditioning or parameter drift.
3. **Ill-Conditioned Random Touch Sampling:** Sampling planar contact poses randomly clusters the shoulder angle `q_2` and wrist orientation, driving the Jacobian condition number above `210` and amplifying millimeter encoder noise into large link-length errors.
4. **Microswitch-Bounce and Surface-Debris Outliers:** Low-cost mechanical touch probes suffer premature chatter, wire-drag triggers, or surface particulates causing `3` to `5 mm` (`12` to `18 mrad`) contact glitches. Standard L2 least squares corrupts the entire kinematic fit in the presence of even `5%` outliers.

Published literature addresses multi-camera dual-arm self-calibration, RGB-D teleoperation correction, visual manipulator calibration, inverse kinematics, and additive-manufacturing ontologies without uniting an eccentric scale-anchoring L-stylus, Sherman-Morrison D-optimal pose selection, Huber iteratively reweighted least squares (IRLS), and singular-value-truncated Levenberg-Marquardt identification on a single unknown flat plane. *Automatic self-contained calibration of an industrial dual-arm robot with cameras using self-contact, planar constraints, and self-observation* (2020, http://arxiv.org/abs/2012.07548v3) pairs dual-arm self-contact with onboard cameras and self-observation rather than single-arm binary planar touch without optical sensors, greedy D-optimal selection, and Huber-IRLS outlier rejection. *Seeing Through Occlusion: Deterministic Arm Kinematic Correction for Robot Teleoperation* (2026, http://arxiv.org/abs/2606.19240v1) corrects human-arm RGB-D depth occlusion in teleoperation rather than identifying mechanical Denavit-Hartenberg fabrication tolerances on physical manipulators. *A Visual Kinematics Calibration Method for Manipulator Based on Nonlinear Optimization* (2020, http://arxiv.org/abs/2005.08420v1) relies on an external camera whose intrinsic calibration errors couple into robot pose estimates rather than closed-loop mechanical surface contact. *Analytical Inverse Kinematic Solution for "Moz1" NonSRS 7-DOF Robot arm with novel arm angle* (2025, http://arxiv.org/abs/2511.22996v2) derives analytical inverse kinematics for a fixed nominal 7-DOF geometry rather than estimating perturbed DH parameters from noisy touch constraints. *Neuro-Symbolic Closed-Loop Control of Laser Powder Bed Fusion with an In-Loop Ontology* (2026, http://arxiv.org/abs/2608.05773v1) applies ontology-driven process control to laser powder bed fusion rather than robot kinematic self-calibration.

This disclosure specifies and enables **`PlanarTouchCalibrator`**, **`select_d_optimal_poses`**, and **`generate_planar_touch_candidates`**, integrating four deterministic mechanisms: (1) a rigid, caliper-verified eccentric L-stylus (`p_tool = [0.045, 0.0, 0.085] m`) mounted to Link 6 that breaks global scale ambiguity across varied wrist-tilt touches; (2) an explicit observability partition separating the `11` identifiable DH tolerances (`dtheta_2..6`, `da_2`, `da_3`, `dd_5`, `dalpha_1..3`) plus `3` unknown tilted plane coordinates `(rx, ry, h)` from the `4` gauge modes `(dtheta_1, dd_1, da_1, dd_4)`; (3) a greedy Sherman-Morrison rank-1 D-optimal selector choosing `72` contact configurations from `240` collision-free candidates to minimize parameter variance (`cond = 122.75`); and (4) an IRLS Huber-weighted (`delta_huber = 0.45 mm`), SVD-truncated (`s_i > 1e-3 * s_max`) Levenberg-Marquardt solver that suppresses unobservable nullspace drift and rejects `~5.6%` contact outliers cleanly.

## Detailed Technical Architecture

![Closed-Loop Planar-Touch 6-DOF DH Self-Calibration Architecture](diagrams/architecture.svg)

Calibration proceeds through four deterministic software and kinematic stages without external cameras or laser trackers:

1. **6-DOF Kinematic Chain & Scale-Anchoring L-Stylus (`DHTable`, `forward_kinematics`):** The reference manipulator is parameterized by six standard Denavit-Hartenberg links (`d = [0.080, 0, 0, 0.045, 0.055, 0] m`, `a = [0.030, 0.240, 0.210, 0, 0, 0] m`, `alpha = [+pi/2, 0, 0, +pi/2, -pi/2, 0] rad`). Mounted on the sixth flange is a rigid L-shaped stylus probe with tip coordinates `p_tool = [0.045, 0.0, 0.085] m` verified with mechanical calipers or a reference jig. As wrist joints `(q_4, q_5, q_6)` vary across touches, the `45 mm` radial offset and `85 mm` axial extension project onto the unknown plane normal at varying angles, coupling `da_2`, `da_3`, and `dd_5` directly to the calibrated stylus scale and eliminating scale ambiguity without knowing plane height `h` or tilt `(rx, ry)` beforehand.
2. **Collision-Free Planar Contact Candidate Generator (`solve_q2_for_plane_touch`, `generate_planar_touch_candidates`):** Starting from diverse joint seeds spanning `q_1 in [-2.7, 2.7] rad`, elbow-up (`q_3 in [-2.35, -0.30]`) and elbow-down (`q_3 in [0.30, 2.25]`), and broad wrist orientations `(q_4, q_5, q_6)`, bisection on shoulder pitch `q_2 in [-0.65, 1.65] rad` locates exact surface contact `n(rx, ry)^T p_tip(q) - h = 0` (`< 1e-12 m` root tolerance). Every candidate passes a clearance check verifying all intermediate link origins (`origins[2:]`) remain at least `25 mm` above the reference plane, while radial reach `r_xy in [0.12, 0.50] m` and stylus attitude `|R_33| >= 0.18` exclude singular base collisions and grazing contacts.
3. **Greedy Sherman-Morrison D-Optimal Pose Selector (`select_d_optimal_poses`):** Evaluating the central-difference contact Jacobian `J_0` at nominal DH parameters across all `240` candidate poses, each column is normalized by its Euclidean norm to balance angular sensitivities (`m/rad`) and linear sensitivities (`m/m`). Starting from a weakly regularized inverse information matrix `P_0 = 10^4 * I_14`, the selector executes `72` rank-1 Sherman-Morrison updates picking the pose maximizing `log(1 + j_i^T P j_i)`, directly maximizing `log det(J^T J + eps I)` and cutting Jacobian condition number from `213.57` (random sampling) down to `122.75`.
4. **Huber-IRLS & SVD-Truncated Levenberg-Marquardt Identifier (`PlanarTouchCalibrator.calibrate`):** Starting from an automated plane estimate `(0, 0, median(z_nom))`, each LM iteration evaluates the `m` planar residuals `r_i = n(rx, ry)^T p_tip(q_i, delta_DH) - h` and Jacobian `J`. From iteration `1` onward, Huber IRLS assigns weight `w_i = 1.0` when `|r_i| <= 0.45 mm` and `w_i = 0.45 mm / |r_i|` otherwise, down-weighting `3` to `5 mm` microswitch glitches. The weighted Jacobian `J_w = diag(sqrt(w)) J` decomposes via `U S V^T = svd(J_w)`. Singular values below `1e-3 * s_max` are zeroed out cleanly while retained modes receive Levenberg-Marquardt damping `s_k / (s_k^2 + lambda)`. Step norms are capped at `0.25` per update to preserve linearization validity, and trust-region acceptance adapts `lambda` dynamically (`0.35x` on descent, `4.0x` on rejection) until convergence.

## Algorithms, Data Structures & Operating Parameters

### D-Optimal Selection & Huber-IRLS SVD-LM Update Equations

```text
Plane Normal & Contact Residual:
  n(rx, ry) = [sin(ry), -sin(rx)*cos(ry), cos(rx)*cos(ry)]^T
  r_i(theta) = n(rx, ry)^T * (p_flange(q_i, delta_DH) + R_6(q_i, delta_DH) * p_tool) - h

Greedy Sherman-Morrison D-Optimal Selector (N_cand = 240 -> N_touch = 72):
  Normalize columns of nominal Jacobian: J_norm[:, c] = J_0[:, c] / norm(J_0[:, c])
  Initialize P = 1e4 * I
  Repeat N_touch times:
      i* = argmax_{i remaining} (j_i^T * P * j_i)
      Select pose i*; update P <- P - (P * j_{i*} * j_{i*}^T * P) / (1 + j_{i*}^T * P * j_{i*})

Huber-IRLS & SVD-Filtered Levenberg-Marquardt Step:
  For iter = 0 .. max_iters - 1:
      w_i = 1.0 if (iter == 0 or |r_i| <= delta_huber) else (delta_huber / |r_i|)
      J_w = diag(sqrt(w)) * J;   r_w = diag(sqrt(w)) * r
      U, S, V^T = svd(J_w)
      filt_k = S_k / (S_k^2 + lambda)  if S_k > svd_rel_tol * S_0  else  0.0
      delta = -V * diag(filt) * U^T * r_w
      If norm_inf(delta) > 0.25: delta *= 0.25 / norm_inf(delta)
      Accept theta + delta and shrink lambda *= 0.35 if cost decreases; else grow lambda *= 4.0
```

### Operating Parameters (`DHTable` and `PlanarTouchCalibrator`)

| Parameter | Reference Value | Physical / Algorithmic Role | Operating Range |
| --- | --- | --- | --- |
| `p_tool` | `[0.045, 0.0, 0.085] m` | Rigid eccentric L-stylus vector anchoring length scale | `30..120 mm` radial/axial |
| `n_candidates` / `n_touch` | `240` / `72` poses | Candidate touch pool and D-optimal selected touch budget | `150..400` / `45..100` |
| `PARAM_NAMES_11` | `dtheta_2..6, da_2..3, dd_5, dalpha_1..3` | Identifiable 11 DH error parameters (+3 plane params = 14) | Observable planar subspace |
| `huber_delta_m` | `0.00045 m` (`0.45 mm`) | Huber IRLS transition threshold rejecting probe chatter | `0.25..0.80 mm` |
| `svd_rel_tol` | `1e-3` | Relative singular-value cutoff zeroing gauge nullspace drift | `1e-4..5e-3` |
| `init_lambda` / `max_iters` | `1e-3` / `35` | Initial LM trust-region damping and outer IRLS cap | `1e-4..1e-2`, `20..60` |
| `min_clearance_m` | `0.025 m` (`25 mm`) | Minimum clearance of intermediate link origins above plane | `15..50 mm` |

## Worked Example & Reproducible Benchmarks

The script `code/benchmark.py` executes a deterministic (`seed = 20261212`) calibration trial on a 6-DOF desktop manipulator perturbed by realistic manufacturing errors: joint zero-offsets `[+1.45, -1.20, +0.95, -1.10, +1.35] deg`, link-length/offset errors `[da_2 = +2.8 mm, da_3 = -2.4 mm, dd_5 = -1.8 mm]`, and joint twists `[+0.55, -0.48, +0.62] deg`. The arm touches an unknown slightly tilted reference surface (`rx = +0.018 rad`, `ry = -0.014 rad`, `h = 0.022 m`) across `72` poses drawn from `240` valid candidates. Measurement noise models averaged 14-bit magnetic encoders (`sigma_q = 0.00010 rad`) plus `4` injected microswitch-bounce or surface-debris outliers (`5.6%` contamination, `12` to `18 mrad` glitches in `q_2`) applied identically to both the random-pose sets and the D-optimal set.

Four variants are evaluated on `200` independent held-out 3D workspace configurations spanning the full 3D robot volume (`seed = 9999`, never restricted to the calibration plane):

- **`uncalibrated_nominal`:** Raw factory nominal DH table (`8.6765 mm` 3D workspace RMSE).
- **`random_pose_unweighted_gn`:** `72` random touch poses solved via lightly damped unweighted Gauss-Newton (`lambda_0 = 1e-7`).
- **`random_pose_l2_lm`:** `72` random touch poses solved via standard L2 Levenberg-Marquardt (`lambda_0 = 1e-3`, no Huber IRLS).
- **`proposed_dopt_huber_svd_lm`:** `72` D-optimal poses solved via Huber-IRLS (`delta = 0.45 mm`), SVD-truncated (`1e-3`) Levenberg-Marquardt.

Running `python -B benchmark.py` locally completes in `wall_clock_ms = 4957.34 ms` with the following measured results:

| Calibration Method | 3D Workspace RMSE (`mm`) | Max 3D Pose Error (`mm`) | Mean Orientation Error (`deg`) | RMSE Reduction (`%`) | DH Parameter RMS Error | Jacobian Cond (`kappa`) | Plane `h` Error (`mm`) | Plane Tilt Error (`deg`) | LM Iterations |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `uncalibrated_nominal` | `8.6765` | `13.7056` | `2.6609` | `0.00%` | `N/A` | `N/A` | `N/A` | `N/A` | `0` |
| `random_pose_unweighted_gn` | `10.9664` | `17.7291` | `3.3546` | `-26.39%` | `0.033108` | `213.57` | `1.653` | `0.0296` | `8` |
| `random_pose_l2_lm` | `10.9663` | `17.7286` | `3.3545` | `-26.39%` | `0.033108` | `213.57` | `1.653` | `0.0296` | `8` |
| `proposed_dopt_huber_svd_lm` | `0.5410` | `0.8420` | `0.1084` | `93.76%` | `0.001113` | `122.75` | `0.285` | `0.0029` | `6` |

Both unweighted Gauss-Newton and standard L2 Levenberg-Marquardt degrade accuracy under the `4` microswitch outliers and poorly conditioned random poses, worsening 3D workspace RMSE from `8.6765 mm` to `10.966 mm` (`-26.39%`). By contrast, `proposed_dopt_huber_svd_lm` cuts Jacobian condition number from `213.57` to `122.75`, rejects all `4` outlier contacts cleanly, recovers the unknown tilted plane to `0.285 mm` height and `0.0029 deg` tilt, and lowers held-out 3D workspace RMSE from `8.6765 mm` down to `0.5410 mm` (**`93.76%` reduction**, exceeding the `> 85%` target), cutting max 3D pose error by `16.3x` (`13.7056 mm` down to `0.8420 mm`) and mean orientation error from `2.6609 deg` to `0.1084 deg`. Across the `11` identifiable DH tolerances, `da_2` is recovered as `+2.390 mm` (`+2.800 mm` true), `da_3` as `-2.596 mm` (`-2.400 mm` true), `dd_5` as `-1.831 mm` (`-1.800 mm` true), and joint offsets `dtheta_2..6` and twists `dalpha_1..3` within `< 0.12 deg`.

## Edge Cases & Failure Modes

1. **Unobservable Base-Frame and Parallel-Axis Gauge Modes (`dtheta_1, dd_1, da_1, dd_4`):** When `include_gauge=True` passes all `15` DH parameters over a flat horizontal plane (`rx = ry = 0`), `dtheta_1` is strictly collinear with plane tilt while `dd_4` lies purely inside the horizontal plane at iteration `0`. SVD truncation (`s_i <= 1e-3 * s_max`) holds `|dtheta_1| < 1e-6 rad` and keeps `|dd_4| < 0.002 m` without singular blowup while converging to `< 0.05 mm` residual RMS.
2. **Global Scale Collapse Without Eccentric Stylus (`p_tool = 0`):** If probe tip offset were zeroed at the flange center, scaling `(a_2, a_3, d_5, h)` proportionally leaves planar residuals unchanged. Maintaining a non-zero radial and axial L-stylus (`p_tool = [0.045, 0.0, 0.085] m`) alongside varied wrist attitudes (`|R_33| >= 0.18`) anchors metric scale directly.
3. **Microswitch Chatter and Debris Outliers (`12..18 mrad` Bounce):** Unweighted L2 optimization shifts `param_rms_err` by `29.7x` (`0.033108` vs `0.001113`). Enabling Huber IRLS at `iter >= 1` drops outlier weights below `0.35` automatically without requiring prior outlier indices or manual cleaning.
4. **Grazing Incidence and Wrist-Link Collision Poses:** Naive random sampling near `q_2 = 0` can bring the forearm or elbow link below the workbench surface while touching the tip. Enforcing `min_clearance >= 0.025 m` across `origins[2:]` and `|R_33| >= 0.18` prevents physical link collision and degenerate contact Jacobians.
5. **Step Overshoot During Nonlinear LM Descent:** Large initial joint-offset errors (`~1.5 deg`) can trigger linearized overshoots during early Gauss-Newton steps. Capping `norm_inf(delta) <= 0.25` and backing off `lambda *= 4.0` on uphill trials enforces monotone residual descent in `6` iterations.

## Verification Summary

All seven deterministic unit tests in `code/test_kinematic_calibrator.py` passed locally after final edits via `python -B -m unittest discover -s . -p "test_*.py" -v` (`Ran 7 tests in 21.282s`, exit code `0`, `OK`):

- `test_dh_forward_kinematics_analytical_zero_pose`: verifies rotation orthogonality (`R^T R = I`, `det(R) = 1`) and exact closed-form zero-pose tip coordinates `(a_1 + a_2 + a_3 + p_tool_x, -(d_4 + p_tool_z), d_1 - d_5)` to `< 1e-11 m`.
- `test_planar_touch_generator_collision_free_and_exact`: generates `48` tilted-plane contact configurations and confirms `< 1e-10 m` surface residual alongside `>= 24.9 mm` clearance for every intermediate link origin.
- `test_noiseless_exact_parameter_recovery`: recovers all `11` injected DH tolerances within `< 1e-6` max error and `< 0.005 mm` held-out 3D workspace RMSE in the noiseless limit.
- `test_noisy_outlier_robustness_exceeds_85pct_rmse_reduction`: injects encoder noise plus `4` severe `15–16 mrad` microswitch bounces into `72` D-optimal touches, verifying `> 90%` 3D workspace RMSE reduction and Huber weights `< 0.35` on all four corrupted poses.
- `test_d_optimal_pose_selection_improves_observability`: compares `60` greedy Sherman-Morrison poses against `60` random poses, confirming strictly higher `log_det(J^T J)` and strictly lower Jacobian condition number.
- `test_svd_gauge_filter_stabilizes_unobservable_base_modes`: activates `include_gauge=True` (`15` DH + `3` plane parameters) on a horizontal plane, confirming `|dtheta_1| < 1e-6`, `|dd_4| < 0.002 m`, and `< 0.05 mm` residual RMS.
- `test_benchmark_determinism_and_dominance`: confirms bit-identical repeatability across back-to-back `run_benchmark(seed=20261212, n_touch=72)` calls and verifies `93.76%` (`> 88%`) RMSE reduction strictly outperforming both `random_pose_unweighted_gn` and `random_pose_l2_lm`.

## License & AI-Assistance Disclosure

- **Disclosure Specification and Diagrams (`disclosure.md`, `disclosure.pdf`, `diagrams/*.svg`):** Dedicated to the public domain under **CC0-1.0** (Creative Commons Zero 1.0 Universal; see repository `LICENSE-DISCLOSURES`).
- **Reference Implementation, Benchmark, and Unit Tests (`code/*.py`):** Licensed under **Apache-2.0** (Apache License, Version 2.0, including Section 3 explicit patent license grant; see repository `LICENSE`).
- **AI-Assistance Disclosure:** This defensive prior-art specification, SVG architecture diagram, 6-DOF Denavit-Hartenberg forward-kinematics engine, Sherman-Morrison D-optimal pose selector, Huber-IRLS SVD-filtered Levenberg-Marquardt solver, reproducible benchmark, and deterministic unit test suite were drafted and machine-verified with AI assistance (`Gemini 4`) under the Open Prior Art Archive (`ambientchiefbridge-cmd`). All code, benchmarks, and tests ran locally prior to publication, and the disclosure bundle is bound to an independent RFC 3161 timestamp (`timestamp.tsr`).
