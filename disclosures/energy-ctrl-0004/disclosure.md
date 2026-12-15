# Decentralized Consensus Feeder Voltage Regulator Using Local Reactive-Power Sensitivity Estimation and Privacy-Preserving Neighbor Gossip

- **Disclosure ID:** `energy-ctrl-0004`
- **Track:** `energy-ctrl`
- **CPC Classifications:** `H02J 13/00`, `G05B 23/02`, `Y02E 60/00`
- **Status:** Defensive Prior-Art Disclosure (Public Domain)
- **Publication Date (UTC):** `2026-12-15`
- **Licenses:** `CC0-1.0` (Specification & Diagram); `Apache-2.0` (Reference Code & Tests)
- **AI Assistance:** Drafted and verified with `Gemini 4`

## Problem Statement & Closest Prior Art

High rooftop photovoltaic (PV) penetration concentrated along mid-feeder and end-of-feeder residential laterals drives reverse power flows that push distribution voltages above the statutory ANSI C84.1 upper limit (`1.05 pu`) during clear-sky ramps. Most low-voltage and medium-voltage residential feeders lack real-time central SCADA telemetry and complete impedance models. Purely local piecewise Volt-VAR droop curves (such as IEEE 1547 Category B presets) fail under clustered downstream rooftop generation: tail-bus inverters reach their apparent-power reactive absorption ceiling `Q_cap = sqrt(max(0, S_max^2 - P_pv^2))` while upstream inverters closer to the substation observe voltages inside the local deadband (`[0.98, 1.02] pu`) and remain nearly idle. Meanwhile, naive linear consensus schemes that average reactive effort downward toward unstressed upstream buses weaken end-of-feeder response during abrupt cloud edges, and broadcasting raw customer active loads (`P_load`), solar output (`P_pv`), or local terminal voltages creates telemetry exposure across neighbors.

Public indexed prior art establishes five related reference points screened in `prior_art_report.json`:

1. **Introducing Decentralized EV Charging Coordination for the Voltage Regulation** (`arXiv:1509.08497v1`, 2015, `http://arxiv.org/abs/1509.08497v1`) uses a pre-computed feeder sensitivity matrix for electric vehicle active-power coordination rather than decentralized online harmonic lock-in RLS estimation of unknown self-sensitivity paired with masked neighbor utilization gossip.
2. **A Hybrid Optimization and Deep Learning Algorithm for Cyber-resilient DER Control** (`arXiv:2308.00152v1`, 2023, `http://arxiv.org/abs/2308.00152v1`) trains offline neural feedback policies using broader DER system features rather than explicit closed-form local DFT sensitivity identification and zero-raw-power temporal-mask gossip.
3. **Improved Voltage Regulation with Optimal Design of Decentralized Volt-VAr Control** (`arXiv:2510.14834v1`, 2025, `http://arxiv.org/abs/2510.14834v1`) tunes purely local droop slopes using offline linearized power-flow design without neighbor headroom sharing under tail-bus reactive saturation.
4. **Towards Distributed Energy Services: Decentralizing Optimal Power Flow with Machine Learning** (`arXiv:1806.06790v3`, 2018, `http://arxiv.org/abs/1806.06790v3`) mimics centralized OPF solutions via offline regression models instead of runtime neighbor consensus over normalized masked capacity utilization.
5. **Distributed Optimization using Reduced Network Equivalents for Radial Power Distribution Systems** (`arXiv:2012.02473v1`, 2020, `http://arxiv.org/abs/2012.02473v1`) exchanges reduced network optimization dual variables calibrated from circuit topology models rather than self-identifying impedance sensitivity locally while strictly excluding active power, solar generation, capacity rating, and terminal voltage from neighbor packets.

The distinctive delta disclosed here combines four mechanisms into a unified control loop: (1) local online voltage-sensitivity estimation via bus-unique DFT harmonic quadrature lock-in (`LocalSensitivityRLS`), using second-order finite differences and saturation/ramp gating to remain independent of pre-configured feeder impedance tables; (2) sensitivity-normalized proportional-integral control with fast cloud-drop anti-windup release; (3) anchored two-subround neighbor gossip (`MaskedNeighborGossip`) exchanging strictly bounded zero-mean temporally masked utilization ratios (`sender_id`, `tick`, `masked_utilization`) with row-stochastic drop tolerance; and (4) asymmetric boundary anchoring so upstream neighbors absorb downstream reactive burden without dragging stressed downstream buses below local demand.

## Detailed Technical Architecture

The controller governs smart inverters at buses `3..12` on a 12-bus branched radial feeder solved with exact complex nonlinear Backward-Forward Sweep (BFS) AC power flow (`RadialFeederPlant`, converging to `< 1e-10 pu` nodal voltage difference and verified KCL complex power mismatch near `1e-11 pu`).

![Architecture of the decentralized consensus feeder voltage regulator with local reactive-power sensitivity estimation and masked neighbor gossip](diagrams/architecture.svg)

Bus `0` holds the substation slack voltage at `1.00 + 0j pu`. Trunk buses `1..10` increment segment resistance (`0.0080` to `0.0225 pu`) and reactance (`0.0105` to `0.0255 pu`) with distance from the substation, and lateral buses `11, 12` branch from bus `5`. Upstream buses `3..5` carry larger community/trunk inverter capacity (`S_max = 0.210 pu`), while mid/tail buses `6..12` carry residential rooftop ratings (`S_max = 0.144 pu`). At peak clustered downstream PV (`up to 0.139 pu`), tail reactive capability shrinks to roughly `0.0376 pu`, whereas upstream buses retain over `0.19 pu` of unused reactive headroom.

Each inverter agent closes three loops cleanly:
- **Probe-separated voltage acquisition & normalization**: When consecutive voltage ticks differ by less than `0.0045 pu`, the local regulator smooths `v_ctrl = 0.5 * (V_i(t) + V_i(t-1))` to attenuate probe-band coupling across buses; larger cloud-edge swings bypass smoothing with zero lag.
- **Anchored neighbor stress consensus (`u_coop`)**: Neighboring buses along bounded `1`-to-`2` hop feeder overlay links exchange strictly minimal `GossipMessage` structs (`sender_id`, `tick`, `masked_utilization`). Neither `P_load`, `P_pv`, `Q_load`, `S_max`, nor terminal `V_i` ever traverses the wire.
- **Harmonic sensitivity estimator (`LocalSensitivityRLS`)**: Each bus superposes a low-amplitude carrier `A_probe * cos(2 * pi * k_i * t / 24)` using its distinct DFT harmonic index `k_i in {2..11}` and tracks local self-sensitivity `s_hat_i = dV_i / dQ_i` across unsaturated, non-impulsive 24-tick blocks.

## Algorithms, Data Structures & Operating Parameters

### Harmonic Lock-In Huber-RLS Sensitivity Estimator

In a radial feeder, neighbor reactive swings share common trunk impedance `X_ij`, biasing naive tick-by-tick `dV_i / dQ_i` estimates toward coupled network sensitivity whenever inverters move together. `LocalSensitivityRLS` eliminates cross-bus coupling and linear cloud trends without circuit tables:

1. Compute second finite differences `ddV_i(t) = dV_i(t) - dV_i(t-1)` and `ddQ_i(t) = dQ_i(t) - dQ_i(t-1)`, which annihilate DC offsets and linear solar/control ramps identically.
2. Buffer `(ddV_i, ddQ_i, cos_k, sin_k)` over period `N = 24` aligned to `t - 2`. Skip block updates if the inverter clipped on `Q_cap` or slew limits, or if peak `|ddV_i|` in the window exceeds `0.011 pu`.
3. Project onto the bus's 2D harmonic subspace: compute cosine/sine correlations `(yc, ys)` for `ddV_i` and `(xc, xs)` for `ddQ_i`. With distinct frequencies `k_i in {2..11}` across the 10 buses, orthogonal components from other buses cancel over `N = 24` regardless of phase lag.
4. Set `x_norm = hypot(xc, xs)` and `proj_y = (yc * xc + ys * xs) / x_norm`. Accept physically valid slopes `ratio = proj_y / x_norm in (0.015, 0.26]`, weight residuals `err = proj_y - s_hat_i * x_norm` via Huber threshold `huber_delta = 0.0008`, and run exponential forgetting-factor RLS (`forgetting = 0.985`).

### Masked Neighbor Gossip and Anchored Reactive Dispatch

For every tick `t`:
1. **Local demand with anti-windup release**: Against inner deadband `[0.980, 1.018] pu`, `e_v` feeds normalized integral step `gain_v * e_v / (s_hat_i * max(Q_cap_i, 0.025))` blended (`65% / 35%`) with instantaneous proportional control `u_prop`. If `V_i < 1.003` while `u_int < 0` (or `V_i > 0.997` while `u_int > 0`), `u_int` decays by `0.35x` so rapid cloud shadows never trap stale reactive absorption into an undervoltage sag.
2. **Correlated mask encoding**: Each sub-round emits `masked = clamp(u_i + delta_i, -1.08, 1.08)` with `delta_i = clamp(w_i(t) - 0.85 * w_i(t-1), -0.05, 0.05)` and `w_i ~ Uniform(-0.020, 0.020)`. Low-pass receiver smoothing `rx_smooth = 0.55 * nbr_raw + 0.45 * rx_smooth` cancels zero-mean mask jitter cleanly across dropped links.
3. **Anchored consensus & boundary protection**: Over `2` gossip sub-rounds, agents update `u_shared` toward received neighbor averages (omitting dropped packets cleanly), anchor congested buses (`min(u_cand, u_local)` for overvoltage, `max(u_cand, u_local)` for undervoltage) so idle upstream neighbors cannot pull stressed buses off regulation, and scale shared effort down near opposite rail boundaries before clamping `|Q_i| <= sqrt(S_max^2 - P_pv^2)` and ramp rate `0.095 pu/tick`.

### Operating Parameters Table

| Component | Parameter | Value | Role |
| --- | --- | --- | --- |
| Radial Grid | `N_buses` / `V_sub` / `Tol` | `12` / `1.00 pu` / `1e-10 pu` | Exact AC Backward-Forward Sweep plant |
| Inverter Ratings | `S_max` (trunk `3..5` / tail `6..12`) | `0.210 pu` / `0.144 pu` | Asymmetric community vs rooftop headroom |
| Deadband & Limits | `[v_inner_low, v_inner_high]` | `[0.980, 1.018] pu` | Inner margin inside ANSI `[0.95, 1.05] pu` |
| RLS Estimator | `HARMONIC_PERIOD` / `forgetting` | `24` / `0.985` | Orthogonal lock-in sensitivity tracking |
| Gossip Mask | `mask_sigma` / `rho` | `0.020` / `0.85` | Temporally anti-correlated effort mask |
| Communication | `gossip_subrounds` / `alpha_gossip` | `2` / `0.45` | Multi-hop stress sharing on lossy links |
| Hardware Limits | `q_slew_per_tick_pu` | `0.095 pu/tick` | Per-step reactive ramp and circle enforcement |

## Worked Example & Reproducible Benchmarks

During ticks `28..68` of `cloud_transient_25pct_drop`, downstream solar on buses `6..12` ramps sharply up to `0.139 pu` (`Q_cap = 0.0376 pu`), pushing uncontrolled end-of-feeder bus `10` to `1.07725 pu` (`466` ANSI violation bus-ticks). Under `static_ieee1547_local_droop`, buses `7..12` hit reactive absorption limits while upstream buses `3` and `4` stay below `1.02 pu`, leaving `69` ANSI violation bus-ticks (`peak 1.05179 pu`, `UtilStd = 0.3649`). Under `proposed_consensus_rls_volt_var`, bus `10` identifies its higher sensitivity (`s_hat` scales inverse gain cleanly against stiff bus `3`), anchors `u_local` negative, and propagates negative utilization upstream through `masked_utilization` messages even as `2,914` of `11,880` packets (`~24.5%`) drop stochastically. Upstream buses `3..5` absorb surplus VARs safely within `S_max = 0.210 pu`, holding feeder peak at `1.04112 pu` with zero ANSI violations.

Running `python -B benchmark.py` across three `180`-tick scenarios (`seed = 20261215`) reproduces the exact metrics below:

| Scenario | Controller | Peak V (pu) | Min V (pu) | ANSI Viol (bus-ticks) | Post-Settling Viol | Util Std (Peak) | Mean RLS Err (%) | Packets Dropped | Max KCL Res (pu) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cloud_transient_0pct_drop` | `uncontrolled_unity_pf` | 1.07725 | 0.99206 | 466 | 466 | 0.0000 | 0.00 | 0 | 8.35e-12 |
| `cloud_transient_0pct_drop` | `static_ieee1547_local_droop` | 1.05179 | 0.98954 | 69 | 69 | 0.3649 | 0.00 | 0 | 1.05e-11 |
| `cloud_transient_0pct_drop` | `proposed_consensus_rls_volt_var` | 1.04057 | 0.97195 | 0 | 0 | 0.3204 | 19.16 | 0 | 1.03e-11 |
| `cloud_transient_25pct_drop` | `uncontrolled_unity_pf` | 1.07725 | 0.99206 | 466 | 466 | 0.0000 | 0.00 | 0 | 8.35e-12 |
| `cloud_transient_25pct_drop` | `static_ieee1547_local_droop` | 1.05179 | 0.98954 | 69 | 69 | 0.3649 | 0.00 | 0 | 1.05e-11 |
| `cloud_transient_25pct_drop` | `proposed_consensus_rls_volt_var` | 1.04112 | 0.97115 | 0 | 0 | 0.3479 | 22.39 | 2914 | 1.11e-11 |
| `evening_undervoltage_ramp` | `uncontrolled_unity_pf` | 1.04287 | 0.91177 | 1036 | 1036 | 0.0000 | 0.00 | 0 | 7.72e-12 |
| `evening_undervoltage_ramp` | `static_ieee1547_local_droop` | 1.04227 | 0.95032 | 0 | 0 | 0.0000 | 0.00 | 0 | 7.34e-12 |
| `evening_undervoltage_ramp` | `proposed_consensus_rls_volt_var` | 1.04227 | 0.96857 | 0 | 0 | 0.0000 | 36.88 | 2914 | 9.45e-12 |

Across all scenarios, `proposed_consensus_rls_volt_var` eliminates every ANSI C84.1 excursion (`0` total and post-settling violations vs `69` under IEEE 1547 local droop and `466`/`1,036` uncontrolled), trims cloud-transient peak overvoltage margin from `1.05179` down to `1.04057–1.04112 pu`, raises evening-load undervoltage floor from `0.95032` to `0.96857 pu`, and preserves convergence with `2,914` dropped packets.

## Edge Cases & Failure Modes

1. **Sustained Network Partition or Total Packet Loss (`rx == []`)**: When all incoming gossip packets from neighbor buses drop in a tick, `gossip_term` evaluates cleanly to `0.0` without stale buffer extrapolation. Each bus seamlessly reverts to `u_local` driven by its calibrated `s_hat_i`, retaining full local stability without communication blocking.
2. **Inverter Saturation at Full Solar Output (`P_pv -> S_max`)**: When active generation drives `Q_cap -> 0`, the controller clamps both probe excitation (`probe_amp -> 0`) and command torque inside `[-Q_cap, +Q_cap]`, and flags `next_unsat = False` so partial square-wave clipping never biases `LocalSensitivityRLS`.
3. **Abrupt Cloud Passage Followed by Heavy Load**: If high reactive absorption (`u < 0`) stays latched when a dense cloud suddenly clears `P_pv`, `Q_cap` expands abruptly as apparent-power headroom frees up. The fast anti-windup decay (`u_int *= 0.35` when crossing `1.003 pu`) releases negative VAR bias within a single tick, keeping `MinV >= 0.97115 pu`.
4. **Feeder Reconfiguration or Switching Events**: A utility tie-switch event changes bus reactance sensitivity abruptly while generating a voltage step transient. The `|ddV| <= 0.011 pu` window gate drops the step block cleanly from RLS regression, while `forgetting = 0.985` adapts `s_hat_i` smoothly over clean post-switching harmonic blocks.
5. **Malicious or Faulty Extreme Gossip Report**: Every incoming neighbor `masked_utilization` field is physically clamped into `[-1.08, 1.08]` on encoding and checked over received averages, while boundary-anchoring guards (`u_cand` scaling near `0.968` and `1.032 pu`) prevent out-of-band neighbor bias from forcing a calm bus outside ANSI limits.

## Verification Summary

All verification commands executed locally after the final code edit using `python -B`:

- **Benchmark command:** `python -B disclosures/energy-ctrl-0004/code/benchmark.py` (exit `0`; maximum exact AC BFS nodal complex power mismatch `<= 1.11e-11 pu` across all 9 scenario runs).
- **Test suite command:** `python -B -m unittest discover -s disclosures/energy-ctrl-0004/code -p "test_*.py" -v` (`Ran 7 tests in 0.172s`, `OK`):
  - `test_exact_bfs_power_flow_residual`: Verifies complex KCL mismatch `< 1e-8 pu` and radial voltage rise on branched topology.
  - `test_ansi_compliance_under_cloud_transient_pv_ramps`: Confirms strict `[0.95, 1.05] pu` compliance (`0` violations) while uncontrolled PV exceeds `1.07 pu`.
  - `test_resilience_under_30_percent_dropped_gossip_packets`: Confirms `0` post-settling ANSI violations even with `> 500` dropped gossip frames at `p_drop = 0.30`.
  - `test_online_rls_tracks_spatial_sensitivity_gradient`: Verifies `s_hat[3] < s_hat[10]`, `s_hat[4] < s_hat[12]`, and `< 20%` mean estimation error against numerical finite-difference Jacobians.
  - `test_gossip_payload_excludes_raw_power_and_voltage`: Verifies exact `GossipMessage` schema contains only `sender_id`, `tick`, and bounded `masked_utilization`.
  - `test_strict_inverter_apparent_power_circle_bounds`: Confirms `|Q_inv| <= sqrt(S_max^2 - P_pv^2) + 1e-9` at every bus and tick.
  - `test_consensus_reduces_violations_and_sharing_imbalance_vs_local_droop`: Confirms strictly lower ANSI violation counts, lower peak voltage, and lower reactive utilization standard deviation than local IEEE 1547 droop under `25%` dropped packets.

## License & AI-Assistance Disclosure

- **Specification and Diagram License:** All text in this disclosure document and the accompanying vector diagram (`diagrams/architecture.svg`) are dedicated to the public domain under **Creative Commons Zero 1.0 Universal (`CC0-1.0`)**.
- **Software Implementation License:** All reference source files, benchmarks, and unit tests under `disclosures/energy-ctrl-0004/code/` are licensed under the **Apache License, Version 2.0 (`Apache-2.0`)**, including its express patent license grant.
- **AI-Assistance Disclosure:** This specification, exact nonlinear AC feeder simulator, harmonic lock-in RLS controller, benchmark harness, vector architecture diagram, and test suite were drafted and verified using `Gemini 4` against local Python execution and public prior-art search results retrieved in `prior_art_report.json`.
