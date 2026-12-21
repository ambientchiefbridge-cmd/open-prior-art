# Zero-Jitter Deterministic CAN-FD Motor-Control Frame Scheduler with Priority-Ceiling Bus-Load Shaping and Missed-Deadline Watchdog Fallback

**Disclosure ID:** `edge-hw-0007`  
**Domain Track:** `edge-hw`  
**CPC Classifications:** `H04L 12/40`, `G05B 19/042`, `B25J 9/16`

## Problem Statement & Closest Prior Art

Multi-axis robotic manipulators, gantry stages, and mobile actuator chains routinely share one ISO 11898-1 CAN-FD fieldbus across six or more brushless drives to reduce harness weight and connector count. Each drive exchanges a periodic torque command and encoder feedback pair every control cycle (typically `1 kHz`, or `1,000 us`), while engineering consoles, health monitors, and logging services emit sporadic 32-byte telemetry and 64-byte diagnostic frames over the same twisted pair.

Standard CAN-FD arbitration resolves collisions strictly by lowest 11-bit identifier, yet cannot preempt a frame already occupying the wire. That physical constraint breaks real-time determinism under three interacting mechanisms:

1. **Priority Inversion from Unshaped Diagnostic Traffic:** When legacy firmware updaters, broadcast probes, or misconfigured diagnostic nodes transmit bursts with low numeric CAN identifiers or unbounded repetition rates, periodic torque frames wait behind multi-frame trains totaling hundreds of microseconds.
2. **Non-Preemptive Head-of-Line Blocking:** Even when every diagnostic and telemetry frame uses strictly lower-priority identifiers (`>= 0x200`) and passes a token-bucket rate limiter, a single 64-byte CAN-FD frame (`170.20 us` worst-case bit-stuffed airtime at `1 Mbps` nominal / `5 Mbps` BRS data rate) started `1 us` before a control cycle boundary delays the entire control burst past its window deadline.
3. **Unbounded Failure Behavior During Bus-Off or Repeated Misses:** Drives that simply hold their previous torque setpoint indefinitely after dropped frames or EMI-induced bus-off transitions continue applying stale energy to moving joints, whereas ad hoc resets allow a flapping bus to re-energize actuators without verifying zero torque command.

The automated multi-source prior-art scan (`prior_art_report.json`, `2026-12-21T08:20:26Z`) screened `9` unique arXiv records (`source_status.arxiv = "ok"`, `source_status.openalex = "error:HTTPError"`, `source_status.uspto_patentsview = "skipped_no_api_key"`), returning `novelty_verdict = "NOVEL_DELTA_CONFIRMED"` with `max_overlap_score = 0.0342` (well below the `0.75` duplicate threshold). None of the five closest retrieved references specifies a combined CAN-FD earliest-phase slot table, priority-ceiling non-preemptive guard band, dual-tier airtime token bucket, and two-condition safe-torque latch watchdog:

- *Simulation-Based Evaluation of Residual DDPG-Augmented Computed Torque Control for a Cable-Driven Lower-Limb Rehabilitation Robot Model under Disturbances and Parametric Uncertainties* (arXiv, 2026, http://arxiv.org/abs/2608.26739v2, overlap `0.0342`) evaluates learned residual torque control for a cable robot rather than deterministic fieldbus frame scheduling or non-preemptive CAN-FD blocking elimination.
- *Altered Thoughts, Altered Actions: Reasoning Chain as Control Surface for a Vision-Language-Action Policy* (arXiv, 2026, http://arxiv.org/abs/2603.12717v3, overlap `0.0273`) addresses text-conditioned robot policies above the motion-control layer and does not define bus-level slot reservation or hardware watchdog state transitions.
- *Towards a Reinforcement Learning Environment Toolbox for Intelligent Electric Motor Control* (arXiv, 2019, http://arxiv.org/abs/1910.09434v1, overlap `0.022`) provides a single-motor RL simulation framework without multi-axis CAN-FD arbitration, token-bucket bus shaping, or Response-Time Analysis (RTA) bounds.
- *Data-Driven Synthesis of Symbolic Abstractions with Guaranteed Confidence* (arXiv, 2022, http://arxiv.org/abs/2206.09397v1, overlap `0.0218`) constructs finite abstractions for unknown continuous dynamics using alternating bisimulation functions, rather than bounding worst-case airtime occupancy on an ISO 11898-1 shared fieldbus.
- *A system for the deterministic transfer of 2D materials under inert environmental conditions* (arXiv, 2020, http://arxiv.org/abs/2003.13391v1, overlap `0.0186`) describes mechanical glovebox wafer assembly and shares only the keyword "deterministic."

This disclosure specifies, implements, and benchmarks a pure Python standard-library scheduler and actuator-loop simulator (`canfd_scheduler.py`) that reduces missed control deadlines from `1,294` (`unshaped_canfd`) and `957` (`strict_priority_no_guard`) down to `0` across `24,000` periodic control frames, cuts peak scheduling jitter from `1,019.55 us` and `168.20 us` to `0.00 us`, delivers `1,680/1,680` non-realtime frames without starvation, and latches every axis into `SAFE_TORQUE_OFF_LATCHED` within one cycle during injected bus-off faults.

## Detailed Technical Architecture

![Zero-Jitter Deterministic CAN-FD Motor-Control Frame Scheduler Architecture](diagrams/architecture.svg)

The scheduling and fault-containment pipeline partitions each `1,000 us` control cycle across four tightly coupled components:

1. **ISO 11898-1 Airtime Estimator and Earliest-Phase Slot Table (`CANFDTiming`, `PhaseSlotTable`):** Payload byte counts are rounded up to valid CAN-FD Data Length Codes (`0..8, 12, 16, 20, 24, 32, 48, 64`). Airtime accounts for both the nominal arbitration/trailer phases (`1.0 Mbps`) and the Bit-Rate-Switched (BRS) data/CRC phases (`5.0 Mbps`), including conservative dynamic bit-stuffing bounds (`g + floor((g - 1) / 4)`) and fixed CRC stuff bits. For `N` axes, `PhaseSlotTable` places command frames (`0x010 + 2*a`) and feedback frames (`0x011 + 2*a`) contiguously at the front of each cycle `[0, control_busy_us]`, rejecting infeasible configurations where `control_busy_us > control_window_us`.
2. **Dual-Tier Airtime Token Bucket (`TokenBucketShaper`):** Instead of counting raw frame packets (which underestimates 64-byte diagnostic bursts by `3x` versus 8-byte frames), the shaper denominates tokens in microseconds of worst-case bus airtime. Total capacity splits deterministically between `diagnostic` (`65%`) and `telemetry` (`35%`) buckets so heavy diagnostic uploads cannot starve periodic health telemetry.
3. **Priority-Ceiling Non-Preemptive Guard-Band Gate (`admits_nrt_frame`):** Before any non-realtime frame can enter the CAN-FD TX arbitration queue, the gate checks two conditions: (a) the cycle-relative clock `rel` is outside `[0, control_busy_us)`, and (b) `now_us + airtime_us + safety_margin_us <= next_cycle_start`. Frames that fail either predicate wait inside the software queue until the next fitting NRT window, eliminating non-preemptive head-of-line blocking (`B_eff = 0 us`) against periodic control slots.
4. **Per-Axis Safe-Torque Watchdog FSM (`WatchdogController`, `AxisActuator`):** Each joint runs a deterministic three-state finite state machine paired with damped rotary joint dynamics (`J`, `b`). Healthy delivery stays in `NORMAL` (`tau_applied = target_torque_nm`). One isolated miss transitions to `DEGRADED_HOLD` and decays the prior valid torque by `hold_decay = 0.70`. Two consecutive misses or any `bus_off_fault` latches `SAFE_TORQUE_OFF_LATCHED` (`tau_applied = 0.0 Nm`). Clearing the latch via `request_recovery` requires both `bus_healthy == True` and `zero_cmd_verified == True`.

## Algorithms, Data Structures & Operating Parameters

### Worst-Case Bit-Stuffed Airtime and Guard-Band Proof

For an 11-bit standard CAN-FD BRS frame with quantized payload length `dlc_bytes`, nominal arbitration bits `arb_bits = 18` (SOF, 11-bit ID, RRS, IDE, FDF, r0, BRS, ESI), trailer bits `trailer_bits = 13` (CRC delimiter, ACK slot/delimiter, 7-bit EOF, 3-bit IFS), data bits `4 + 8 * dlc_bytes`, and CRC width `17` (`dlc_bytes <= 16`) or `21` (`dlc_bytes > 16`) plus `4` stuff-count bits:

```text
arb_total  = arb_bits + floor((arb_bits - 1) / 4)
data_total = data_bits + floor((data_bits - 1) / 4)
crc_total  = (raw_crc + 4) + ceil((raw_crc + 4) / 4)
airtime_us = (arb_total + trailer_bits) * 1e6 / nominal_bps
           + (data_total + crc_total)   * 1e6 / data_bps
```

At `1.0 Mbps / 5.0 Mbps`, this yields `57.20 us` for an 8-byte control frame, `106.20 us` for a 32-byte telemetry frame, and `170.20 us` for a 64-byte diagnostic frame. Because `admits_nrt_frame` admits an NRT frame starting at `t` only when `t >= k*T + control_busy_us` and `t + C_f + safety_margin_us <= (k + 1)*T`, every admitted NRT frame terminates at least `safety_margin_us = 2.0 us` before the next control cycle boundary `(k + 1)*T`. Therefore NRT blocking time `B_eff` at every control slot release equals `0.00 us` by induction over cycles `k >= 0`. By contrast, without the guard band, a single 64-byte NRT frame starting `1 us` before `(k + 1)*T` adds `169.20 us` of blocking, pushing the 12-frame burst finish time from `686.40 us` to `855.60 us` (bounded analytically by `856.60 us` when starting at `(k + 1)*T - 0 us`), exceeding `control_window_us = 720.00 us` by `136.60 us`.

### Operating Parameters

| Parameter | Default / Benchmark Value | Purpose / Bound |
| --- | --- | --- |
| `nominal_bps` / `data_bps` | `1.0 Mbps` / `5.0 Mbps` | Standard 11-bit BRS CAN-FD timing |
| `num_axes` / `period_us` | `6` / `1,000.0 us` | `12` control frames per `1 kHz` cycle |
| `control_window_us` | `720.0 us` | Leaves `280.0 us` minimum post-control budget |
| `control_busy_us` | `686.40 us` | `12 * 57.20 us` worst-case stuffed occupancy |
| `safety_margin_us` | `2.0 us` | Guard gap ahead of each cycle boundary |
| `nrt_rate_us_per_ms` / `burst` | `280.0 us/ms` / `520.0 us` | Airtime token-bucket steady rate and burst cap |
| `diag_share` | `0.65` | Reserves `35%` of NRT tokens for telemetry |
| `hold_decay` / `max_consecutive_misses` | `0.70` / `2` | Torque ramp-down before latching safe-torque-off |
| `inertia_kgm2` / `viscous_b` | `0.04 kg*m^2` / `0.25 N*m*s/rad` | Joint plant used for closed-loop RMSE tracking |

## Worked Example & Reproducible Benchmarks

### Multi-Axis Bursty Load and Adversarial Pre-Tick Blocking

`benchmark.py` drives `6` damped rotary joints with sinusoidal torque commands over `2,000` cycles (`2.0 s`, `24,000` control frames, `seed = 20261221`). Background traffic injects a 32-byte telemetry frame every `2` cycles, a six-frame 64-byte diagnostic burst every `25` cycles, and a near-boundary 64-byte diagnostic frame `2 us` before every 10th cycle (`1,680` NRT frames total). Three policies run on identical arrival patterns: `unshaped_canfd` (allowing urgent diagnostic IDs `0x008-0x009` with no shaper or guard), `strict_priority_no_guard` (strict lower-priority NRT IDs `>= 0x200` plus token bucket, omitting the guard band), and `priority_ceiling_shaped` (adding earliest-phase slots and the guard band).

Running `python -B disclosures/edge-hw-0007/code/benchmark.py` produces these exact measured results:

| Policy | Ctrl Frames | Missed | Max WCRT (us) | p99 RT (us) | Peak Jitter (us) | NRT Delivered | NRT Blocks | Peak Util (%) | Torque RMSE (Nm) | Trips |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `unshaped_canfd` | `24000` | `1294` | `1076.75` | `395.60` | `1019.55` | `1680/1680` | `675` | `100.00%` | `0.5040` | `1` |
| `strict_priority_no_guard` | `24000` | `957` | `225.40` | `225.40` | `168.20` | `1680/1680` | `693` | `100.00%` | `0.0634` | `0` |
| `priority_ceiling_shaped` | `24000` | `0` | `57.20` | `57.20` | `0.00` | `1680/1680` | `0` | `96.28%` | `0.0000` | `0` |

Relative to `unshaped_canfd`, `priority_ceiling_shaped` drops missed deadlines from `1,294` to `0`, lowers maximum response time by `18.8x` (`1,076.75 us` to `57.20 us`), eliminates `1,019.55 us` of peak jitter, and achieves `0.0000 Nm` tracking error. Even against `strict_priority_no_guard`, adding the guard band eliminates all `693` non-preemptive blocking events and `957` missed deadlines while delivering `100%` of the `1,680` non-realtime frames. Peak single-cycle bus utilization of `96.28%` reflects one cycle packing all `12` control frames (`686.40 us`), one `64 B` diagnostic frame (`170.20 us`), and one `32 B` telemetry frame (`106.20 us`), totaling `962.80 us` and leaving `37.20 us` free.

In a separate `500`-cycle adversarial pre-tick test placing a 64-byte diagnostic frame `1 us` before every cycle boundary (`499` frames):

| Policy | Ctrl Frames | Missed | Max WCRT (us) | p99 RT (us) | Peak Jitter (us) | NRT Delivered | NRT Blocks | Peak Util (%) | Torque RMSE (Nm) | Trips |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `strict_priority_no_guard` | `6000` | `1497` | `226.40` | `226.40` | `169.20` | `499/499` | `499` | `85.66%` | `0.5721` | `1` |
| `priority_ceiling_shaped` | `6000` | `0` | `57.20` | `57.20` | `0.00` | `499/499` | `0` | `85.66%` | `0.0000` | `0` |

Under an injected bus-off fault window across cycles `[200, 260)` (`500` cycles total), `720` control frames fail (`60 * 12`) and all `6` axes register `Watchdog trips: 6`, holding `SAFE_TORQUE_OFF_LATCHED` (`tau_applied = 0.0 Nm`) even after cycle `260` clears until explicit two-condition recovery.

## Edge Cases & Failure Modes

1. **Oversized Frames and Infeasible Schedules:** `quantize_canfd_dlc` raises `ValueError` for payloads outside `[0, 64]` bytes, and `PhaseSlotTable` rejects any axis count or window where `control_busy_us > control_window_us` before deployment rather than silently overrunning cycles.
2. **NRT Window Smaller Than `max_nrt_bytes`:** If a hardware variant configures a free NRT window narrower than `170.20 us + safety_margin_us`, a 64-byte frame could wait indefinitely. Production nodes should cap maximum diagnostic frame length to `<= window_free_us - safety_margin_us` (fragmenting larger ISO-TP payloads across 16-byte or 32-byte frames) and assert fit during slot-table initialization.
3. **Oscillator Clock Drift Between Nodes:** Because the guard band assumes shared cycle synchronization, crystal tolerances (typically `+/- 50 ppm`) accumulate relative drift between nodes. Increasing `safety_margin_us` above worst-case inter-node skew per sync interval preserves `B_eff = 0 us` without needing sub-microsecond hardware PTP.
4. **Error-Frame Retransmissions on Noisy Wiring:** Physical EMI bursts inject CAN error frames outside software scheduling control. The `WatchdogController` addresses residual wire faults directly by decaying torque on a single miss and latching `SAFE_TORQUE_OFF_LATCHED` on two consecutive misses or hardware bus-off events.
5. **Zero Non-Realtime Traffic:** With `burst_enabled=False`, the scheduler executes purely periodic slots with `0` missed deadlines and `0.00 us` peak jitter without timer stalls.

## Verification Summary

All scheduling bounds, non-preemptive blocking elimination, token-bucket utilization limits, safe-torque latch transitions, recovery guards, and edge-case validations passed locally on Python (`3.14.3`, using strictly Python `3.12+` standard library modules with zero external dependencies):

- `python -B -m unittest discover -s disclosures/edge-hw-0007/code -p "test_*.py" -v`: **`Ran 6 tests in 0.106s — OK`**, covering `test_canfd_airtime_dlc_quantization_and_bounds`, `test_zero_missed_deadlines_and_bounded_wcrt_under_burst`, `test_priority_ceiling_eliminates_adversarial_nonpreemptive_blocking`, `test_token_bucket_bounds_bus_utilization_without_starvation`, `test_bus_off_watchdog_safe_torque_latch_and_recovery_guard`, and `test_edge_cases_zero_nrt_oversized_payload_and_infeasible_schedule`.
- `python -B disclosures/edge-hw-0007/code/benchmark.py`: verified exact analytical RTA bounds (`856.60 us` unshaped vs `686.40 us` burst / `57.20 us` per-slot shaped), `0/24,000` missed deadlines under bursty load, `0/6,000` missed deadlines under adversarial pre-tick blocking, and `6/6` axes latched to `SAFE_TORQUE_OFF_LATCHED` during injected bus-off fault cycles `[200, 260)`.
- `tools/verify_disclosure.py` (`Gate A`, `Gate B`, `Gate C`): executes isolated unittest verification, checks `prior_art_report.json` (`NOVEL_DELTA_CONFIRMED`), validates SVG sanitization, scans for safety/confidentiality exclusions, parses the multi-page PDF, verifies RFC 3161 `.tsr` digest binding, and checks exact byte counts and SHA-256 checksums in `manifest.json`.

## License & AI-Assistance Disclosure

- **Technical Specification and Diagram (`disclosure.md`, `diagrams/architecture.svg`):** Dedicated to the public domain under **CC0 1.0 Universal (`CC0-1.0`)**.
- **Reference Implementation, Benchmark, and Unit Tests (`code/*.py`):** Licensed under the **Apache License, Version 2.0 (`Apache-2.0`)**, including its express patent grant.
- **AI-Assistance Disclosure:** Drafted, implemented, and verified with assistance from **Gemini 4** (`gemini-4-neon`). Every unit test, benchmark measurement, analytical bound, and cited reference URL was executed and confirmed locally against the committed bundle files prior to publication.
