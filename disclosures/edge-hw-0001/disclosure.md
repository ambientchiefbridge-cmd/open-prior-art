# Outlier-Rejecting Error-State Extended Kalman Filter (ES-EKF) with Huber-Weighted Mahalanobis Gating and Asynchronous Delayed-Measurement Ring Buffer

**Disclosure ID:** `edge-hw-0001`  
**Domain Track:** `edge-hw`  
**CPC Classifications:** `G01C 21/16`, `B25J 9/16`, `G05D 1/00`

## Problem Statement & Closest Prior Art

Resource-constrained mobile robots, quadrotors, and indoor autonomous vehicles routinely fuse high-rate (100 Hz) micro-electromechanical systems (MEMS) inertial measurement units (IMUs) with asynchronous, lower-rate aiding measurements such as ultra-wideband (UWB) time-of-flight ranges and monocular or fiducial visual odometry poses. Unlike co-located inertial sensors, radio ranging and camera pipelines incur variable transport, queuing, and compute delays (`60 ms` to `260 ms`) that cause packets to arrive out of chronological order relative to the current IMU integration step. Fusing a delayed measurement directly against the latest filter state introduces systematic spatial lag that biases velocity and attitude estimates during agile maneuvers. Conversely, blindly rewinding unbounded state histories exhausts microcontroller RAM, while naive unfiltered Kalman updates diverge catastrophically when non-line-of-sight UWB multipath reflections or visual tracking glitches inject `20-sigma` to `30-sigma` outliers.

Published state estimators address subsets of these failure modes without unifying bounded-memory chronological replay, smooth continuous outlier down-weighting, hard rejection, and anti-lockout recovery in a single deterministic 15-DOF filter. *Innovation Gating in an Extended Kalman Filter for Synchrophasor-Based Generator State Estimation: A Simulation Study Under False Data Injection* (2026, https://doi.org/10.5281/zenodo.23640616) examines binary chi-squared gating on a stationary single-machine power-grid estimator rather than a 3D SE(3) inertial navigation loop with out-of-order sensor arrivals or Huber soft transitions. *Pose estimation of CubeSats via sensor fusion and Error-State Extended Kalman Filter* (2024, http://arxiv.org/abs/2409.10815v1) and *Error State Extended Kalman Filter Multi-Sensor Fusion for Unmanned Aerial Vehicle Localization in GPS and Magnetometer Denied Indoor Environments* (2021, http://arxiv.org/abs/2109.04908v1) fuse IMU and relative UWB or indoor observations via ES-EKF formulations assuming immediate synchronous measurement application without a fixed-capacity out-of-order replay ring buffer or consecutive-rejection covariance recovery. *Robust Extended Kalman Filter for Land Navigation Using Massive Array of MEMS IMUs* (2026, http://arxiv.org/abs/2606.29271v1) aggregates redundant inertial sensor arrays against bursty MEMS bias jumps rather than asynchronously delayed ranging and vision packets. *CT-ESKF: A General Framework of Covariance Transformation-Based Error-State Kalman Filter* (2025, http://arxiv.org/abs/2511.00453v1) enforces geometric consistency across global and body frames through covariance transformations without ring-buffered delayed replay or two-tier Huber-Mahalanobis outlier suppression.

This disclosure specifies and enables a deterministic 15-DOF `RobustDelayedESEKF` architecture pairing: (1) a fixed-capacity (`64`-slot) circular `StateRingBuffer` with a sliding tail anchor that supports exact out-of-order rewind-and-replay in constant `O(1)` memory; (2) a two-tier `RobustInnovationGate` combining continuous Huber covariance inflation for moderate residuals (`2.0 < d_M <= 6.0`) with zero-mutation hard rejection above `6.0`; (3) an anti-lockout watchdog that detects persistent consecutive rejections caused by genuine unmodeled physical shocks and recovers lock via bounded covariance inflation; and (4) Joseph-form covariance updates with right-multiplicative `SO(3)` tangent-space reset.

## Detailed Technical Architecture

![Outlier-Rejecting ES-EKF with Huber-Mahalanobis Gating and Ring-Buffer Replay](diagrams/architecture.svg)

The estimator maintains a 16-scalar nominal state `NominalState(p, v, q, b_a, b_g)` (3D position, 3D velocity, unit Hamilton quaternion `q = [w, x, y, z]`, accelerometer bias, and gyroscope bias) alongside a symmetric positive-definite `15 x 15` error-state covariance matrix `P` covering `[dp, dv, dtheta, dba, dbg]`. Operation proceeds across four tightly coupled modules:

1. **High-Rate IMU Midpoint Propagator (`propagate_imu`):** At each `100 Hz` (`dt = 0.01 s`) inertial sample, unbiased body angular rate `w_b = gyro_meas - b_g` advances `q` via the quaternion exponential map `Exp(w_b * dt)`. World-frame specific force is averaged between pre-step and post-step rotation matrices `0.5 * (R(q_k) + R(q_{k+1})) * (accel_meas - b_a) + g_w` to integrate `p` and `v`. Error covariance propagates via `P_{k+1} = F_x P_k F_x^T + Q_i` using exact `SO(3)` Rodrigues terms, followed by explicit symmetrization `0.5 * (P + P^T)`.
2. **Fixed-Capacity Circular State Ring Buffer (`StateRingBuffer`):** Every IMU step appends a `RingSlot(timestamp_s, imu_from_prev, post_state, post_cov, measurements)` to a `deque` capped at `capacity = 64` (`630 ms` buffered history at `100 Hz`). Whenever the `65th` slot arrives, slot `0` evicts into `(tail_anchor_state, tail_anchor_cov)`, preserving exact pre-entry boundary conditions even when an incoming packet targets the oldest remaining slot `idx = 0`. Incoming packets older than `oldest_timestamp - 0.02 s` return `dropped_too_old` immediately in `O(1)` time without corrupting active state.
3. **Two-Tier Huber-Mahalanobis Gate & Watchdog (`RobustInnovationGate`):** When a measurement targets slot `idx` (either directly at the head or after rewinding to `idx`), the filter evaluates residual `y = z - h(x_hat)`, innovation covariance `S = H P H^T + R`, and normalized Mahalanobis distance `d_M = sqrt(y^T S^{-1} y / dim)`. Packets inside `d_M <= 2.0` enter nominally (`w = 1.0`). Moderate anomalies in `2.0 < d_M <= 6.0` enter with Huber weight `w = 2.0 / d_M`, inflating effective measurement noise `R_eff = R / w`. Gross outliers (`d_M > 6.0`) are rejected outright (`w = 0.0`), leaving nominal trajectory and covariance bit-identical. An anti-lockout counter tracks consecutive fresh hard rejections; hitting `lockout_limit = 8` scales `P` by `lockout_inflate_factor` (clamped by `max_cov_diag = 25.0`) so real unmodeled collisions never trap the filter permanently.
4. **Joseph-Form Error Injection & Forward Replay (`_fuse_measurement`):** Accepted delayed measurements insert chronologically into `slot[idx].measurements`, update `(x, P)` via the numerically stable Joseph form `P = (I - K H) P (I - K H)^T + K R_eff K^T`, inject `dx` into `NominalState`, apply the attitude tangent-reset Jacobian `G = diag(I_3, I_3, I_3 - 0.5*[dtheta]_x, I_6)`, and replay stored IMU samples and already-accepted later measurements across `slots[idx+1 .. head]` sequentially.

## Algorithms, Data Structures & Operating Parameters

### Chronological Rewind-and-Replay Invariance

When an asynchronous packet with sensor timestamp `t_m` arrives after the head state has already reached `t_head > t_m`, `find_target_index` locates slot `idx` minimizing `|slots[idx].timestamp_s - t_m|` within tolerance `max_gap_s = 0.02 s`. Rewind initializes `(cur_state, cur_cov)` from `slots[idx - 1].post_state` (or `tail_anchor` when `idx == 0`), steps forward across `slots[idx].imu_from_prev`, replays any pre-existing accepted measurements on slot `idx` ordered before `(t_m, kind)`, gates the new packet against the exact time-aligned state `x_hat(t_m)`, and—only if accepted or watchdog-triggered—stores the packet in `slot[idx].measurements` and replays all subsequent slots `idx + 1 .. N - 1` up to the current head. Because accepted measurements at every slot remain sorted by `(timestamp_s, kind, order_seq)` and re-evaluated in chronological sequence, any permutation of delayed arrival times inside the `630 ms` ring horizon yields state and covariance outputs identical to strict chronological arrival within `1e-10`.

### Two-Tier Huber-Mahalanobis & Joseph Covariance Equations

For scalar UWB range against anchor `b_i` (`dim = 1`), `h(x) = ||p - b_i||` and `H = [ (p - b_i)^T / ||p - b_i||, 0_{1x12} ]`. For 3D visual/fiducial pose (`dim = 3`), `h(x) = p` and `H = [ I_3, 0_{3x12} ]`. The gating and update equations executed at `t_m` are:

```text
y     = z - h(x_hat)
S     = H P H^T + R
d_M   = sqrt((y^T S^{-1} y) / dim)

weight(d_M) = 1.0                       if d_M <= delta_huber
            = delta_huber / d_M         if delta_huber < d_M <= gamma_hard
            = 0.0 (hard reject)         if d_M > gamma_hard

R_eff = R / weight
K     = P H^T (H P H^T + R_eff)^{-1}
dx    = K y
P_upd = (I - K H) P (I - K H)^T + K R_eff K^T
P_upd = 0.5 * (G P_upd G^T + (G P_upd G^T)^T)
```

Using `R_eff = R / w` inside the Joseph form guarantees symmetric positive-definiteness (`min_eig(P) > 0`) for all `w in (0, 1]`, eliminating the covariance underflow or asymmetry risks of naive `P - K H P` subtraction on single-precision or long-duration embedded runs.

### Operating Parameters

| Parameter | Reference Value | Operational Role | Recommended Deployment Range |
| --- | --- | --- | --- |
| `ring_capacity` | `64` slots (`630 ms` @ `100 Hz`) | Fixed-RAM historical window for delayed sensor replay | `32` to `256` slots depending on max transport delay |
| `sigma_accel_noise` / `sigma_gyro_noise` | `0.08 m/s^2` / `0.008 rad/s` | IMU white noise spectral terms in `Q_i` | Matched to MEMS datasheet noise density |
| `sigma_accel_walk` / `sigma_gyro_walk` | `0.004` / `0.0005` | Continuous-time bias random-walk spectral densities | Calibrated via Allan variance |
| `huber_delta` | `2.0` (normalized `d_M`) | Threshold transitioning from nominal update to Huber inflation | `1.5` to `3.0` |
| `hard_gate_gamma` | `6.0` (normalized `d_M`) | Hard Mahalanobis rejection ceiling (`w = 0` above threshold) | `4.5` to `8.0` |
| `lockout_limit` / `lockout_inflate_factor` | `8` consecutive rejections / `1.50` | Anti-lockout watchdog trigger count and `P` inflation gain | `5` to `15` rejections; `1.25` to `2.50` gain |
| `max_cov_diag` | `25.0` | Upper clamp preventing unbounded covariance blowup | `10.0` to `100.0` |

## Worked Example & Reproducible Benchmarks

The bundled script `code/benchmark.py` runs a deterministic `40.0`-second 3D figure-8 and vertical oscillation trajectory (`4,000` IMU steps at `100 Hz`, seed `20261207`) with realistic accelerometer bias (`[0.04, -0.03, 0.025] m/s^2`), gyroscope bias (`[-0.002, 0.0018, -0.0015] rad/s`), four 3D UWB anchors sampled at `10 Hz` (`sigma = 0.12 m`), and delayed visual pose updates at `4 Hz` (`sigma = 0.10 m`). Across `560` asynchronous packets, transport delays span `60 ms` to `260 ms` out of order, `58` non-stale packets carry `22-sigma` to `28-sigma` multipath/vision glitches, and `2` packets are deliberately delayed `780 ms` past the `630 ms` ring horizon to exercise stale-drop protection.

Running `python benchmark.py` locally on Python 3.14.3 (`numpy 2.5.2`) completes all four estimator modes in `1,871.37 ms` total with the following measured accuracy, robustness, and latency profile:

| Estimator Mode | 3D Pos RMSE (m) | Max Pos Error (m) | Vel RMSE (m/s) | Att RMSE (deg) | Outliers Rejected | Huber / Nominal | Dropped Stale | Rewinds (Max Slots) | Mean / p95 Update (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `imu_dead_reckoning` | `108.3384` | `282.2196` | `9.3374` | `3.8846` | `0 / 0` | `0 / 0` | `0` | `0 (1)` | `0.0000 / 0.0000` |
| `naive_es_ekf` | `0.6657` | `1.6304` | `0.6534` | `11.6622` | `0 / 58` (`0.0%`) | `0 / 0` | `0` | `0 (1)` | `0.0668 / 0.0710` |
| `hard_gate_no_rewind` | `0.4376` | `0.8055` | `0.4104` | `5.4375` | `58 / 58` (`100.0%`) | `0 / 501` | `0` | `0 (1)` | `0.0468 / 0.0657` |
| `proposed_huber_ring_es_ekf` | `0.1146` | `0.5507` | `0.1974` | `3.0497` | `58 / 58` (`100.0%`) | `12 / 488` | `2` | `500 (64)` | `1.0245 / 1.8864` |

Without gating or rewind, `naive_es_ekf` absorbs all `58` outliers, driving 3D position RMSE to `0.6657 m` and degrading attitude RMSE to `11.6622 deg`. Adding hard gating without time-aligned ring replay (`hard_gate_no_rewind`) stops the `20-sigma+` spikes (`100.0%` rejected), yet fusing delayed measurements at head time still leaves `0.4376 m` position RMSE and `5.4375 deg` attitude error. Enabling the `64`-slot ring buffer alongside two-tier Huber-Mahalanobis gating (`proposed_huber_ring_es_ekf`) cuts 3D position RMSE to `0.1146 m` (`82.79%` below `naive_es_ekf` and `73.81%` below `hard_gate_no_rewind`), trims attitude RMSE to `3.0497 deg`, smoothly down-weights `12` moderate tail residuals via Huber scaling, drops the `2` over-stale `780 ms` packets cleanly, keeps covariance strictly positive definite (`min_cov_eig = 3.892e-7`), and executes updates in `1.0245 ms` mean (`1.8864 ms` p95).

## Edge Cases & Failure Modes

1. **Ring-Buffer Horizon Overflow (Over-Stale Packets):** When network congestion delays a packet beyond `630 ms` (`64` IMU intervals at `100 Hz`), its state snapshot has already evicted from the ring. `find_target_index` detects `meas_timestamp_s < oldest_timestamp - 0.02 s` and returns `dropped_too_old` immediately rather than applying a stale observation to the wrong pose or allocating unbounded RAM.
2. **Burst Out-of-Order Measurement Reordering:** Multiple UWB anchors and vision keyframes delayed by different amounts can arrive in reverse chronological order within a single control cycle. Storing accepted measurements inside `slot[idx].measurements` sorted by `(timestamp_s, kind, order_seq)` and replaying `slots[idx..head]` ensures final head pose and covariance remain invariant to arrival order.
3. **Unmodeled Physical Collisions or Step Displacements (Anti-Lockout):** If an external impact or wheel slip shifts the robot physically by several meters without IMU observation, a tight covariance matrix could cause every subsequent valid measurement to exceed `d_M > 6.0`, locking the filter permanently onto drifted dead-reckoning. Counting consecutive hard rejections across fresh measurements (`lockout_limit = 8`) triggers bounded covariance inflation (`P *= lockout_inflate_factor`), expanding the Mahalanobis gate smoothly until valid observations re-lock.
4. **Tail-Slot Rewind Boundary (`idx == 0`):** If a delayed packet arrives matching the oldest surviving slot `slots[0]` after prior slots have already rotated out of the `64`-slot deque, `slots[-1]` no longer precedes `slots[0]`. Retaining `(tail_anchor_state, tail_anchor_cov)` upon eviction provides an exact pre-step state anchor for `idx == 0` replays without increasing ring capacity.
5. **Covariance Asymmetry and Singularity Under Repeated Updates:** Subtracting `K H P` in standard EKF form accumulates floating-point asymmetry and can produce negative eigenvalues during collinear beacon geometries. Evaluating the Joseph stabilized form `(I - K H) P (I - K H)^T + K R_eff K^T` with `0.5 * (P + P^T)` symmetrization preserves `P == P^T` and `min_eig(P) > 0` across thousands of updates.

## Verification Summary

All seven deterministic unit tests in `code/test_es_ekf.py` passed locally via `python -m unittest discover -s . -p "test_*.py" -v` (`Ran 7 tests in 3.972s`, exit code `0`, `OK`):

- `test_ring_buffer_fixed_capacity_and_stale_drop`: pushes 300 IMU steps into a 64-slot ring, confirms `max_occupancy == 64`, and verifies `dropped_too_old` rejection for a `1.0 s` stale measurement.
- `test_out_of_order_delayed_fusion_matches_chronological`: confirms reverse-order arrival of delayed `0.30 s` vision, `0.20 s` UWB, and `0.15 s` UWB packets matches exact chronological state and covariance within `1e-10`.
- `test_20sigma_outlier_rejected_with_zero_state_corruption`: injects a `>20-sigma` UWB spike and verifies `rejected_hard` status with bit-identical state and covariance arrays.
- `test_huber_soft_band_bounds_influence_monotonically`: verifies moderate `~3.5-sigma` innovations trigger `accepted_huber` (`0 < weight < 1`) and strictly smaller pose updates than unweighted fusion.
- `test_covariance_symmetry_and_positive_definiteness`: confirms `P == P.T` (`atol=1e-13`) and `min_eig(P) > 0` across 250 noisy IMU + delayed multi-sensor updates.
- `test_anti_lockout_watchdog_recovers_after_unmodeled_jump`: injects an unmodeled `5.0 m` step shock after covariance convergence and confirms watchdog inflation re-locks within `< 0.35 m`.
- `test_40s_benchmark_bounded_rmse_under_outliers_and_delays`: verifies repeatability across runs, `< 0.25 m` 3D RMSE (`0.1146 m` measured), `>= 98%` outlier rejection (`100.0%` measured), `<= 64` ring occupancy, and `> 50%` RMSE improvement over both `naive_es_ekf` and `hard_gate_no_rewind`.

## License & AI-Assistance Disclosure

- **Disclosure Text and Diagrams (`disclosure.md`, `disclosure.pdf`, `diagrams/*.svg`):** Dedicated to the public domain under **CC0-1.0** (Creative Commons Zero 1.0 Universal; see repository `LICENSE-DISCLOSURES`).
- **Reference Implementation and Tests (`code/*.py`):** Licensed under **Apache-2.0** (Apache License, Version 2.0, including its Section 3 explicit patent license grant; see repository `LICENSE`).
- **AI-Assistance Disclosure:** This defensive prior-art specification, SVG architecture diagram, NumPy reference implementation, 40-second trajectory benchmark, and unit test suite were drafted and machine-verified with AI assistance (`Gemini 4`) under the Open Prior Art Archive (`ambientchiefbridge-cmd`). All code, benchmarks, and unit tests executed locally prior to publication, and the final disclosure bundle is bound to an independent RFC 3161 cryptographic timestamp (`timestamp.tsr`).
