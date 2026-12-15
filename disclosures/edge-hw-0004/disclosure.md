# Energy-Neutral Supercapacitor Duty-Cycle Scheduler with Predictive Harvest-Floor Guarding and Atomic Non-Volatile Checkpoint Sizing

- **Disclosure ID:** `edge-hw-0004`
- **Track:** `edge-hw`
- **CPC Classifications:** `H02J 7/34`, `H04W 52/02`, `G06F 1/32`
- **Status:** Defensive Prior-Art Disclosure (Public Domain)
- **Publication Date (UTC):** `2026-12-15`
- **Licenses:** `CC0-1.0` (Specification & Diagram); `Apache-2.0` (Reference Code & Tests)
- **AI Assistance:** Drafted and verified with `Gemini 4`

## Problem Statement & Closest Prior Art

Battery-free wireless sensor nodes powered by small supercapacitors suffer recurrent mid-transmission brownouts when indoor solar or mechanical vibration intake drops rapidly. A sub-GHz or BLE radio transmit burst demands roughly two orders of magnitude more regulated power than idle retention. If the scheduler begins a radio burst based only on instantaneous open-circuit voltage (`V_oc`) or a rigid periodic timer, a sudden 90 percent irradiance cliff or high equivalent series resistance (`R_esr`) drags terminal voltage (`V_term`) below the microcontroller brownout threshold (`V_brownout`). Every uncheckpointed brownout destroys buffered sensor readings in volatile SRAM, wastes the RF energy already expended in the partial frame, and triggers a cold-boot cycle that burns extra start-up energy before reaching `V_boot`.

Conversely, overly conservative fixed duty cycles waste harvested energy whenever steady irradiance fills the supercapacitor to its clamp limit (`V_max`), forcing shunt regulators to dump incoming power. Reactive threshold schedulers that flush the entire SRAM array to non-volatile memory at a fixed low-voltage cutoff also pay unnecessary FRAM write energy during stable periods and can still brown out if dirty payload size or capacitor `R_esr` shifts operating headroom.

Public indexed prior art establishes five related reference points screened in `prior_art_report.json`:

1. **Routing for Intermittently-Powered Sensing Systems** (`arXiv:2305.12550v2`, 2023, `http://arxiv.org/abs/2305.12550v2`) focuses on multi-hop network routing across intermittently powered devices rather than single-node supercapacitor ESR droop prediction, harvest-floor quantile guarding, and dirty-byte-scaled atomic checkpoint admission.
2. **SecuCode: Intrinsic PUF Entangled Secure Wireless Code Dissemination for Computational RFID Devices** (`arXiv:1807.10463v4`, 2018, `http://arxiv.org/abs/1807.10463v4`) addresses physically unclonable function code authentication over RF energy harvesting for CRFID tags, leaving local runtime energy-neutral duty scheduling and variable-length FRAM reserve sizing unaddressed.
3. **IRC: Cross-layer design exploration of Intermittent Robust Computation units for IoTs** (`arXiv:1904.10564v1`, 2019, `http://arxiv.org/abs/1904.10564v1`) studies hardware microarchitecture and static checkpoint tradeoffs for intermittent compute units rather than combining an empirical negative-slew harvest floor with quadratic ESR terminal voltage admissibility.
4. **Towards Fast, Flexible and Sensor-Free Control of Standalone PVDG Systems** (`arXiv:2007.05266v1`, 2020, `http://arxiv.org/abs/2007.05266v1`) examines DC microgrid photovoltaic conversion control rather than coin-cell/milliFarad edge supercapacitor brownout avoidance with volatile-to-FRAM state migration.
5. **Now or Never: Continuous Surveillance AIoT System for Ephemeral Events in Intermittent Sensor Networks** (`arXiv:2512.24179v1`, 2025, `http://arxiv.org/abs/2512.24179v1`) studies event availability gaps and neural inference pipelines across intermittent nodes rather than closed-loop coupling of rolling lower-tail harvest guarding, exact `E_ckpt(dirty_bytes)` sizing, and pre-cliff power-off state transfer.

None of those references combines a rolling quantile-plus-negative-slew harvest-floor estimator (`HarvestFloorGuard`), an exact dirty-payload non-volatile commit sizer paired with quadratic ESR droop admissibility (`AtomicCheckpointSizer`), and opportunistic surplus packet coalescing that drains above upper voltage bands while flushing atomically to low-leakage retention ahead of dark intervals.

## Detailed Technical Architecture

The mechanism couples four modules around a monitored storage supercapacitor: a physics-grounded capacitor charge monitor (`SupercapPlant`), the rolling harvest-floor estimator (`HarvestFloorGuard`), the dynamic atomic checkpoint and ESR gate (`AtomicCheckpointSizer`), and the admission scheduler (`PredictiveHarvestFloorScheduler`).

![Architecture of the predictive harvest-floor supercapacitor duty-cycle scheduler with dynamic atomic checkpoint sizing](diagrams/architecture.svg)

Incoming ambient power `P_harv(t)` charges a supercapacitor of capacitance `C_f` (`0.047 F`), internal equivalent series resistance `R_esr` (`1.20 Ohm`), maximum clamp voltage `V_max` (`3.30 V`), brownout limit `V_brownout` (`1.80 V`), and cold-start threshold `V_boot` (`2.35 V`). When regulated rail load `P_rail` runs through a DC-DC buck/boost converter of efficiency `eta(V_oc)`, capacitor terminal demand is `P_term = P_rail / eta(V_oc)` plus voltage-dependent parallel leakage `P_leak`. Terminal current `I_cap` satisfies the quadratic relation `(V_oc - I_cap * R_esr) * I_cap = P_term - P_harv`, yielding terminal voltage `V_term = V_oc - I_cap * R_esr` and instantaneous internal Joule balance `dE_int/dt = P_harv_eff - P_term - I_cap^2 * R_esr - P_leak`.

The microcontroller runs two power-retention states:
- **Powered volatile SRAM mode (`powered = True`)**: Keeps dirty sensor records buffered in SRAM (`96` bytes per sample, up to `8` samples) at a retention rail draw of `320 uW`, avoiding redundant non-volatile writes when energy is healthy.
- **FRAM-backed power-off mode (`powered = False`)**: Entered only after flushing all `dirty_bytes` into a dual-bank atomic FRAM buffer (page A / page B + CRC32 + atomic commit flag flip), cutting off SRAM bias so sleep rail draw falls 17.8x to `18 uW`.

Whenever `PredictiveHarvestFloorScheduler` evaluates a `sense` or coalesced `tx` burst, it first updates `P_floor` from `HarvestFloorGuard`. It next computes the exact energy required to safely commit any dirty bytes remaining *after* the candidate task (`E_ckpt(B_after)`), adds the quadratic ESR-droop floor energy `E_floor(I_peak)`, and checks both terminal voltage under peak current and post-task stored energy under `P_floor`. If stored headroom enters the shutdown band or a sustained harvest cliff collapses `P_floor`, the scheduler commits `dirty_bytes` proportionally into FRAM and powers off SRAM before reaching `V_brownout`.

## Algorithms, Data Structures & Operating Parameters

### Harvest-Floor Quantile and Negative-Slew Estimator

`HarvestFloorGuard` maintains a circular deque of the last `W = 18` one-second harvest samples and an exponential moving average `P_ewma` (`alpha = 0.45`). At tick `t`:

1. Insert clamped intake `p = max(0.0, P_harv(t))` into `window`.
2. Update `P_ewma_t = alpha * p + (1 - alpha) * P_ewma_{t-1}` and compute negative slew `dp_neg = max(0.0, P_ewma_{t-1} - P_ewma_t) + 0.5 * max(0.0, p_{t-1} - p)`.
3. Sort `window` and pick empirical quantile `P_q` at `quantile = 0.15`.
4. Output `P_floor = max(0.0, min(P_q, 0.90 * p) - k_slew * dp_neg)` with `k_slew = 0.85`.

Taking `min(P_q, 0.90 * p)` minus the negative-slew penalty forces `P_floor` downward within a single tick when a sharp cloud shadow or machine shutdown begins, yet avoids slow zero-floor stalls during normal cyclical modulation.

### Dynamic Atomic Checkpoint Sizing and Quadratic ESR Gate

`AtomicCheckpointSizer` eliminates both static full-SRAM over-allocation and low-voltage terminal collapse:

- **Proportional checkpoint reserve (`checkpoint_energy_j`)**: For `B` dirty bytes (`B = 0` yields `0.0 J`), `E_ckpt(B) = 1.08 * (E_hdr + B * e_byte + E_crc) / eta(V_oc)`, where `E_hdr = 0.28 mJ`, `e_byte = 4.2 uJ/B`, and `E_crc = 0.12 mJ`. The `1.08` factor covers voltage decay across the write duration (`12 ms + 35 us/B`).
- **ESR droop energy floor (`esr_floor_energy_j`)**: Given peak commit or task current `I_peak`, the open-circuit voltage needed so `V_term` never drops below `V_brownout` plus `V_margin = 0.06 V` is `V_req = V_brownout + I_peak * R_esr + V_margin`, giving `E_floor = 0.5 * C_f * V_req^2`.
- **Admissibility (`_can_admit`)**: Before launching `sense` (`0.14 s`, `22 mW` rail) or coalesced `tx` (`0.24 s`, `98 mW` base rail + `1.2 mJ/sample` up to `3` samples/packet), verify that the quadratic current solver at `P_harv = P_floor` yields a positive discriminant (`V_oc^2 - 4 * R_esr * P_net >= 0`), terminal voltage satisfies `V_term >= V_brownout + 0.06 V` for both the task and a follow-on checkpoint, and worst-case net post-task energy leaves `E_int - E_task_net >= E_floor + E_ckpt(B_after) + 4.0 mJ`.

### Operating Parameters Table

| Component | Parameter | Value | Purpose |
| --- | --- | --- | --- |
| Supercapacitor | `capacitance_f` / `r_esr_ohm` | `0.047 F` / `1.20 Ohm` | Primary storage element and series ESR |
| Voltage Rails | `v_brownout` / `v_boot` / `v_max` | `1.80 V` / `2.35 V` / `3.30 V` | Hardware cutoff, cold boot, and shunt limit |
| Standby Modes | `p_retention_rail_w` / `p_off_rail_w` | `320 uW` / `18 uW` | SRAM-on sleep vs FRAM-backed power-off |
| Harvest Guard | `window_size` / `quantile` / `slew_gain` | `18` / `0.15` / `0.85` | Lower-tail + cliff slew-rate prediction |
| Sense Task | `t_sense_s` / `p_sense_rail_w` / `bytes` | `0.14 s` / `22 mW` / `96 B` | Acquire reading into volatile SRAM ring |
| Radio TX | `t_tx_s` / `p_tx_rail_w` / `batch_max` | `0.24 s` / `98 mW` / `3` | Coalesced multi-sample packet transmission |
| FRAM Commit | `e_ckpt_header_j` / `e_ckpt_per_byte_j` | `0.28 mJ` / `4.2 uJ/B` | Proportional dual-bank atomic checkpoint |

## Worked Example & Reproducible Benchmarks

Consider a node in `deep_eclipse_mixed` holding `2` buffered dirty readings (`B = 192 B`) at `V_oc = 2.40 V` (`E_int = 135.36 mJ`) right as a `0 mW` eclipse begins. Within two `1 s` ticks, `HarvestFloorGuard` drives `P_floor` below `1.2 mW` (`low_floor_streak` advances). Under `P_floor = 0 mW`, the TX admission gate rejects a `98 mW` radio burst (`E_task_net ~ 28.4 mJ`, `I_cap ~ 0.056 A`) because post-TX energy plus ESR droop cushion would narrow margin below `E_floor + 12 mJ` retention cushion. Instead, `_needs_preemptive_checkpoint` sizes the atomic write to `B = 192 B`: `e_rail = 0.28 + 192 * 0.0042 + 0.12 = 1.206 mJ` (`~1.57 mJ` from capacitor including `1.08 / eta`), flushes both samples safely to FRAM (`atomic_checkpoints += 1`), sets `dirty_bytes = 0`, and cuts SRAM bias to `18 uW`. Across a `100 s` `0 mW` eclipse, `V_oc` decays only minimally (`MinVt = 1.9414 V`), preserving both samples for transmission after sunlight returns.

Running `python -B benchmark.py` across three deterministic `1200 s` scenarios (`seed = 20261215`, `dt = 1.0 s`) compares `fixed_duty_cycle` (`T = 8 s`), `reactive_voltage_threshold` (`V_on = 2.15 V`, `V_tx = 2.22 V`, static full-SRAM checkpoint at `V_ckpt = 1.92 V`), and `proposed_harvest_floor_atomic_ckpt`:

| Scenario | Scheduler | Packets | Samples | Unckpt Browns | Lost Samples | Min `V_term` (V) | Atomic Ckpts | Harvest Util (%) | Balance Res (mJ) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `solar_cloud_cliff` | `fixed_duty_cycle` | 128 | 128 | 3 | 2 | 1.7559 | 0 | 32.43 | -0.000000 |
| `solar_cloud_cliff` | `reactive_voltage_threshold` | 228 | 459 | 0 | 0 | 1.8355 | 0 | 62.85 | -0.000000 |
| `solar_cloud_cliff` | `proposed_harvest_floor_atomic_ckpt` | 359 | 740 | 0 | 0 | 1.9398 | 9 | 100.00 | 0.000000 |
| `vibration_bursty` | `fixed_duty_cycle` | 96 | 96 | 8 | 8 | 1.7739 | 0 | 48.09 | 0.000000 |
| `vibration_bursty` | `reactive_voltage_threshold` | 137 | 277 | 0 | 0 | 1.7994 | 5 | 75.19 | -0.000000 |
| `vibration_bursty` | `proposed_harvest_floor_atomic_ckpt` | 183 | 380 | 0 | 0 | 1.9441 | 33 | 100.00 | 0.000000 |
| `deep_eclipse_mixed` | `fixed_duty_cycle` | 122 | 122 | 3 | 3 | 1.7466 | 0 | 34.94 | -0.000000 |
| `deep_eclipse_mixed` | `reactive_voltage_threshold` | 230 | 460 | 0 | 0 | 1.7791 | 1 | 70.55 | -0.000000 |
| `deep_eclipse_mixed` | `proposed_harvest_floor_atomic_ckpt` | 329 | 633 | 0 | 0 | 1.9414 | 5 | 100.00 | 0.000000 |

Across all three environments (`14,427.063 mJ`, `7,493.277 mJ`, and `12,861.421 mJ` gross ambient input), the proposed scheduler eliminates every uncheckpointed brownout and lost sample, holds terminal voltage strictly at or above `1.9398 V` (well clear of `1.80 V`, whereas both baselines dip below `1.78 V` under vibration or eclipse runs), captures `100.00%` of usable harvest without shunt curtailment, and increases completed packets by `180.5%` on `solar_cloud_cliff`, `90.6%` on `vibration_bursty`, and `169.7%` on `deep_eclipse_mixed` relative to fixed duty cycling (`+57.5%`, `+33.6%`, and `+43.0%` over reactive thresholding).

## Edge Cases & Failure Modes

1. **Capacitor Aging and ESR Growth (`R_esr` Drift):** Electrochemical aging raises `R_esr` over operating temperature extremes, shrinking the quadratic discriminant `V_oc^2 - 4 * R_esr * P_net`. Because `esr_floor_energy_j` and `predict_terminal_voltage` take live or calibrated `R_esr` directly as an input, aged cells (`3.20 Ohm` verified in tests) raise `E_floor` automatically and block high-current RF TX bursts before terminal collapse occurs.
2. **Power Loss During Atomic Pointer Flip:** An unexpected mechanical disconnect mid-checkpoint could corrupt a single in-place metadata sector. Dual-bank (ping-pong) FRAM allocation writes payload and CRC32 into the inactive slot first and switches an atomic generation word last; any incomplete write reverts to the prior committed bank on reboot.
3. **Extended Multi-Hour Zero-Harvest Eclipse:** After `enter_controlled_sleep()` sets `dirty_bytes = 0` and powers down SRAM, prolonged self-discharge (`18 uW` + `I_leak`) can still lower `V_oc` below `1.80 V` after many minutes. Because all queued records already reside safely in FRAM (`dirty_bytes == 0`, `powered == False`), cold shutdown incurs zero sample loss and zero brownout thrashing; the node restarts directly into `V_boot` when harvest resumes.
4. **High-Irradiance Shunt Saturation (`V_oc -> V_max`):** Fixed-period and static-threshold schedulers saturate `3.30 V` for long intervals, wasting `3,787` to `9,748 mJ` of ambient harvest. Lowering batch trigger to `1` sample and cadence to `1 s` when `V_oc >= 2.85 V` drains surplus energy into delivered telemetry packets rather than shunt heat.
5. **Rapid Positive/Negative Oscillation (Flicker Harvest):** High-frequency indoor lighting or machine chatter can bias mean estimators upward. Using a lower `0.15` empirical quantile paired with a negative-slew guard ensures single downward excursions pull `P_floor` down immediately without waiting for the entire `18`-sample buffer to flush.

## Verification Summary

All verification commands ran locally after final edits using `python -B`:

- **Benchmark command:** `python -B disclosures/edge-hw-0004/code/benchmark.py` (exit `0`; exact Joule conservation residual `0.000000 mJ` across all 9 scenario runs).
- **Test suite command:** `python -B -m unittest discover -s disclosures/edge-hw-0004/code -p "test_*.py" -v` (`Ran 7 tests in 0.590s`, `OK`):
  - `test_zero_uncheckpointed_brownouts_across_all_scenarios`: Confirms `0` brownouts, `0` lost samples, and `MinVt >= 1.80 V` across all three intermittent traces.
  - `test_higher_completed_packet_yield_than_fixed_duty_cycle`: Confirms higher completed packets and delivered samples than fixed duty cycling while confirming the baseline hits repeated brownouts.
  - `test_checkpoint_energy_scales_monotonically_with_dirty_bytes`: Confirms exact monotonic scaling (`0 < E(96B) < E(384B) < E(768B)`).
  - `test_esr_droop_gate_blocks_unsafe_peak_tx_on_aged_capacitor`: Confirms admission gate rejects unsafe peak TX at `R_esr = 3.20 Ohm` and low `V_oc = 2.38 V`.
  - `test_harvest_floor_collapses_rapidly_on_sudden_cliff`: Confirms `P_floor` drops from `> 16 mW` to `< 1 mW` on the first sample of a cliff.
  - `test_atomic_checkpoint_preserves_dirty_data_across_total_eclipse`: Confirms non-zero atomic commits (`atomic_checkpoints > 0`), clean power-off sleep (`power_off_sleeps > 0`), and `0` lost records across a `140 s` zero-harvest eclipse.
  - `test_deterministic_replay_and_exact_joule_balance`: Confirms bitwise identical metric replay and conservation error `< 1e-4 mJ`.

## License & AI-Assistance Disclosure

- **Specification and Diagram License:** All text in this disclosure document and the accompanying vector diagram (`diagrams/architecture.svg`) are dedicated to the public domain under **Creative Commons Zero 1.0 Universal (`CC0-1.0`)**.
- **Software Implementation License:** All reference source files, benchmarks, and unit tests under `disclosures/edge-hw-0004/code/` are licensed under the **Apache License, Version 2.0 (`Apache-2.0`)**, including its express patent license grant.
- **AI-Assistance Disclosure:** This specification, executable capacitor simulation, benchmark harness, vector architecture diagram, and test suite were drafted and verified using `Gemini 4` against local Python execution and public prior-art search results retrieved in `prior_art_report.json`.
