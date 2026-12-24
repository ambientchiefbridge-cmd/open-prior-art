# Cold-Storage Warehouse Thermal-Inertia Arbitrage Controller with Defrost-Cycle Interlock and Product-Core Temperature Barriers

**Disclosure ID:** `energy-ctrl-0008`  
**Domain Track:** `energy-ctrl`  
**CPC Classifications:** `H02J 3/14`, `F25B 49/02`, `Y02B 70/30`

## Problem Statement & Closest Prior Art

Multi-zone frozen food and cold-chain warehouses store substantial thermal inertia inside palletized product cores. Under time-of-use (ToU) electricity tariffs and monthly demand charges, utilities penalize both afternoon kilowatt-hour consumption and single-interval peak kilowatt draw. Conventional facility controls leave two costly failure modes unresolved:

1. **Coincident Defrost Spikes and High Peak Demand:** Independent thermostatic controllers trigger electric defrost heaters whenever local evaporator frost hits a hard limit, allowing two or more zones to defrost simultaneously alongside running compressors. Over our 72-hour four-zone benchmark (`seed = 20261224`), `thermostatic_bang_bang` experiences `4` concurrent defrost steps (`max_concurrent_defrosts = 2`), reaches `74.56 kW` facility peak demand (`39.82 kW` mean on-peak), and incurs `$563.61` total electricity cost (`$429.40` energy plus `$134.21` demand charge).
2. **Uncoordinated Peak Shedding:** Simple air-band setback (`naive_peak_shedding`) shifts some afternoon energy away from peak hours (`33.46 kW` mean on-peak) yet ignores evaporator defrost coordination and coupled product-core thermal lag. It suffers `9` concurrent defrost steps (`max_concurrent_defrosts = 2`), increases total energy draw from `2,344.60 kWh` to `2,479.81 kWh` (`+5.8%`), and actually raises peak demand to `74.87 kW` (`$547.88` total cost).

The automated multi-source prior-art scan (`prior_art_report.json`, scanned `2026-12-24T08:25:35Z`) screened `11` unique indexed references across arXiv and Europe PMC (`source_status.arxiv = "ok"`, `source_status.europepmc = "ok"`, `source_status.openalex = "error:HTTPError"`, `source_status.uspto_patentsview = "skipped_no_api_key"`). It returned `novelty_verdict = "NOVEL_DELTA_CONFIRMED"` with `max_overlap_score = 0.0509` (duplicate threshold `0.75`). None of the five closest retrieved references couples a two-node air-and-product RC higher-order control barrier function (HO-CBF) for product-core temperature limits with a strict single-slot defrost mutual-exclusion interlock and a safety-first feeder kilowatt allocator:

- *Heat Transport Architecture Governs the Performance of Large-Area Flexible Thermoelectric Cooling* (Europe PMC, 2026, https://doi.org/10.3390/ma19234986, overlap `0.0509`) analyzes solid-state flexible thermoelectric surface cooling architectures rather than multi-zone vapor-compression warehouse load shifting with defrost interlocking.
- *Food-Embedded Cold Energy Flows in Decentralised Solar Cold Chains* (arXiv, 2026, http://arxiv.org/abs/2605.05987v2, overlap `0.0437`) develops an hourly techno-economic planning model for solar-powered market cold chains without real-time discrete HO-CBF core temperature enforcement, defrost cooldown mutex scheduling, or feeder peak-cap dispatch.
- *A Novel Feeder-level Microgrid Unit Commitment Algorithm Considering Cold-load Pickup, Phase Balancing, and Reconfiguration* (arXiv, 2023, http://arxiv.org/abs/2301.08350v1, overlap `0.0413`) solves two-stage feeder unit commitment across microgrid generators and batteries rather than evaporator-level frost dynamics and coupled air-product thermal barrier control inside a refrigerated warehouse.
- *HyperLoad: A Cross-Modality Enhanced Large Language Model-Based Framework for Green Data Center Cooling Load Prediction* (arXiv, 2025, http://arxiv.org/abs/2512.19114v1, overlap `0.0384`) forecasts cooling demand for data centers via multimodal language models instead of controlling multi-zone sub-zero storage with mutually exclusive defrost cycles and deterministic core-temperature barriers.
- *A Scenario-Based Hardware-in-the-Loop Platform for Real-Time Road-Load Emulation on Production Micromobility Drives* (Europe PMC, 2026, https://doi.org/10.3390/s26196320, overlap `0.0297`) addresses hardware-in-the-loop road-load emulation for electric scooters and does not cover cold-storage thermal arbitrage or refrigeration defrost interlocking.

This disclosure specifies, implements, and verifies `cold_storage_controller.py`, a deterministic `numpy` and Python standard-library control system. Over the identical 72-hour four-zone simulation, `thermal_arbitrage_interlock` matches baseline energy consumption (`2,345.52 kWh` vs `2,344.60 kWh`) while reducing peak demand by `35.49%` (`48.10 kW` vs `74.56 kW`), mean on-peak demand by `33.85%` (`26.34 kW` vs `39.82 kW`), and total electricity cost by `17.77%` (`$463.47` vs `$563.61`), with `0` product-core violations (`max T_core = -18.53 C`) and `0` concurrent defrost steps (`max_concurrent_defrosts = 1`).

## Detailed Technical Architecture

![Cold-Storage Thermal-Inertia Arbitrage Controller Architecture](diagrams/architecture.svg)

The controller executes every `300 s` (`5 min`) across `864` intervals in a `72-hour` horizon and integrates four deterministic components inside `cold_storage_controller.py`:

1. **Multi-Zone Coupled RC Thermal and Frost Plant (`ZoneConfig`, `simulate_warehouse`):** Four heterogeneous frozen zones (`Z0_blast`, `Z1_produce`, `Z2_seafood`, `Z3_pallets`) model separate air-plus-racking (`C_air` from `950` to `1,300 kJ/K`) and product-core (`C_core` from `14,000` to `19,500 kJ/K`) capacitances linked via internal resistance `R_ac` (`1.9` to `2.3 K/kW`) and envelope resistance `R_amb` (`3.8` to `4.6 K/kW`). Exterior ambient temperature follows a `22 C` to `36 C` diurnal sine curve affecting compressor coefficient of performance (`cop_eff`). Ten `30 s` Euler sub-steps per `5-min` control tick integrate envelope heat, loading-dock door bursts, defrost parasitic heat (`35%` of electric heater power), and frost-derated evaporator cooling `eta_frost = 1 / (1 + 0.60 * F[z])`.
2. **Staggered Defrost-Cycle Mutual-Exclusion Interlock (`DefrostInterlock`):** Enforces a hard single-zone mutex (`max_concurrent_defrosts <= 1`) plus a `2-step` (`10 min`) cooldown gap after each `4-step` (`20 min`) electric defrost cycle. Priority 1 grants exclusive emergency defrost even during peak tariff if any zone reaches `F[z] >= f_hard` (`0.88`). Priority 2 schedules proactive single-zone defrosts during off-peak and mid-peak windows when `F[z] >= f_soft` (`0.56`) provided core margin stays at or above `1.2 C` (or frost hits `0.78`), keeping coils clean ahead of peak tariffs.
3. **Discrete Higher-Order Product-Core Barrier (`_cbf_floor_duty`):** Evaluates primary core headroom `h1 = T_core_max - T_core[z]` and forward-projected barrier `h2 = h1 - tau_cbf * max(0, dT_core/dt) - 0.65 C` with lookahead `tau_cbf = 2,400 s`. Translating `h1` and `R_ac * C_core / tau_cbf` yields an analytically bounded safe air ceiling `t_air_safe` (clamped at `-15.5 C`), producing a mandatory minimum compressor duty `u_min_cbf[z]` that guarantees `T_core[z] <= -18.0 C` even during dock door openings and coasting intervals.
4. **ToU Pre-Cooling Arbitrage and Safety-First Feeder Allocator (`compute_action`):** Sets target air temperature to `-25.5 C` during off-peak (`00:00-07:00`, `22:00-24:00`) and pre-peak charging (`13:00-15:00`), `-22.8 C` during mid-peak, and coasts upward toward `u_min_cbf[z]` during expensive on-peak hours (`15:00-20:00`, `$0.36/kWh`). When allocating electric power against `p_feeder_cap_kw = 46.0 kW`, the allocator reserves active defrost load and all `u_min_cbf` safety floors first, then distributes remaining kilowatt headroom to discretionary pre-cooling sorted by tightest `h2` barrier margin (deterministic zone index tie-break).

## Algorithms, Data Structures & Operating Parameters

### Per-Step Barrier, Mutex, and Allocation Control Law

At each `5-min` step `t` with ambient temperature `T_amb`, tariff period `period`, door heat vector `Q_door`, and states `(T_air, T_core, F)`:

```text
# 1. Single-slot defrost mutual-exclusion interlock
defrost_flags = interlock.step(F, T_core, T_core_max, period, f_soft=0.56, f_hard=0.88, cushion=1.2)
# Priority 1: emergency F[z] >= f_hard (any tariff, strictly 1 zone, 2-step gap)
# Priority 2: non-peak F[z] >= f_soft if (T_core_max - T_core[z] >= 1.2 C or F[z] >= 0.78)

# 2. Target air setpoint for ToU arbitrage
if period == off_peak or 13:00 <= hour < 15:00:  T_set = -25.5 C
elif period == mid_peak:                         T_set = -22.8 C
else (on_peak 15:00-20:00):                      T_set = -9.0 C  # coast on core inertia

# 3. Coupled air-product HO-CBF minimum cooling duty per non-defrosting zone z
h1         = T_core_max - T_core[z]
d_core_dt  = (T_air[z] - T_core[z]) / (R_ac[z] * C_core[z])
h2         = h1 - tau_cbf * max(0, d_core_dt) - margin_c
t_air_safe = clip(T_core[z] + max(0, h1 - margin_c) * (R_ac[z] * C_core[z]) / tau_cbf, T_air_min, -15.5)
if T_air[z] <= t_air_safe and h2 > 0.12:
    u_min[z] = 0.0
else:
    target_air = min(t_air_safe, T_air[z] - gamma_cbf * max(0, T_air[z] - t_air_safe))
    q_needed   = Q_wall + Q_door[z] - Q_ac + C_air[z] * (T_air[z] - target_air) / dt_s
    if h2 <= 0.12: q_needed = max(q_needed, Q_avail[z])
    u_min[z]   = clip(q_needed / Q_avail[z], 0, 1)

# 4. Safety-first feeder kilowatt allocation
u_out = u_min.copy()
p_rem = max(0, p_feeder_cap_kw - sum(P_defrost[active]) - dot(u_out, P_unit))
for z in argsort((h2[z], z)):
    grant = min((u_des[z] - u_out[z]) * P_unit[z], p_rem)
    u_out[z] += grant / P_unit[z]
    p_rem    -= grant
```

Notice the structural property of step 4: `u_min` is never throttled to satisfy the soft feeder cap. If an acute loading-dock heat spike coincides with defrosting, safety overrides the kilowatt cap (`48.10 kW` measured peak vs `46.0 kW` soft target), keeping `core_violation_steps = 0` while still cutting peak draw by `35.49%` relative to `thermostatic_bang_bang`.

### Operating Parameters

| Parameter | Default Value | Unit / Constraint | Role |
| --- | --- | --- | --- |
| `dt_s` / `horizon_h` / `substeps` | `300.0` / `72.0` / `10` | `s`, `h`, count | `5-min` control tick, `30 s` RC integration |
| `t_core_max_c` / `t_air_min_c` | `-18.0` / `-26.0` | `C` | Product-core safety ceiling and air floor |
| `frost_beta` / `defrost_duration_steps` | `0.60` / `4` | ratio, steps | Frost cooling penalty and `20-min` defrost cycle |
| `off_peak` / `mid_peak` / `on_peak` | `$0.08` / `$0.15` / `$0.36` | `USD/kWh` | Daily three-tier electricity tariff |
| `demand_charge_usd_per_kw` | `1.80` | `USD/kW` | Prorated 72-hour peak-demand charge |
| `t_air_precool_c` / `t_air_prepeak_c` / `t_air_mid_c` | `-25.5` / `-25.5` / `-22.8` | `C` | ToU thermal-battery charging setpoints |
| `tau_cbf_s` / `core_safety_margin_c` / `gamma_cbf` | `2400.0` / `0.65` / `0.35` | `s`, `C`, `(0, 1]` | HO-CBF lookahead, buffer, and decay rate |
| `f_soft` / `f_hard` | `0.56` / `0.88` | `0 < soft < hard` | Non-peak proactive and emergency frost triggers |
| `min_defrost_gap_steps` | `2` | steps (`10 min`) | Mandatory cooldown between zone defrosts |
| `pre_defrost_cushion_c` | `1.2` | `C` | Minimum core margin for optional defrost |
| `p_feeder_cap_kw` | `46.0` | `kW` (`> 0`) | Soft feeder ceiling for discretionary cooling |

## Worked Example & Reproducible Benchmarks

Running `python -B disclosures/energy-ctrl-0008/code/benchmark.py` (`seed = 20261224`, `4` zones, `864` intervals over `72` hours) drives identical diurnal ambient swings (`22-36 C`) and stochastic daytime loading-dock door heat bursts across all three policies:

| Policy | Energy (kWh) | Energy Cost ($) | Demand ($) | Total Cost ($) | Peak kW | Mean On-Peak kW | Max `T_core` (C) | Core Viol. | Max Def. (Conc. Steps) | Defrost Cycles | Max Frost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| `thermostatic_bang_bang` | `2,344.60` | `429.40` | `134.21` | `563.61` | `74.56` | `39.82` | `-19.37` | `0` | `2` (`4`) | `20` | `0.898` |
| `naive_peak_shedding` | `2,479.81` | `413.12` | `134.77` | `547.88` | `74.87` | `33.46` | `-18.91` | `0` | `2` (`9`) | `20` | `0.910` |
| `thermal_arbitrage_interlock` | `2,345.52` | `376.90` | `86.57` | `463.47` | `48.10` | `26.34` | `-18.53` | `0` | `1` (`0`) | `29` | `0.894` |

Three quantitative outcomes emerge directly from the trace. First, `thermal_arbitrage_interlock` achieves virtually zero total-energy penalty (`2,345.52 kWh` vs `2,344.60 kWh`, `+0.04%`) because cooler nighttime ambient air raises compressor COP, offsetting conduction loss during `-25.5 C` pre-cooling. Second, shifting load out of `$0.36/kWh` on-peak hours cuts energy cost by `12.23%` (`$376.90` vs `$429.40`), while mutually exclusive defrost staggering plus feeder capping cuts demand charge by `35.49%` (`$86.57` vs `$134.21`), delivering `$100.14` total savings (`-17.77%`) over the 72-hour window. Third, eliminating overlapping defrost cycles drops facility peak from `74.56 kW` (`74.87 kW` for `naive_peak_shedding`) to `48.10 kW` (`-35.49%`) with `0` concurrent defrost steps and `0` product-core violations.

## Edge Cases & Failure Modes

1. **Trade-Off Between Soft Defrost Frequency and Peak Clearance:** Setting `f_soft = 0.56` runs `29` defrost cycles versus `20` for reactive `f_hard = 0.88` baselines. Higher cycle count keeps evaporator frost lower entering afternoon peak windows and eliminates concurrent defrost overlap, though sites with high electric-heater wear costs can raise `f_soft` toward `0.62-0.66` to trade fewer cycles against slightly higher on-peak risk.
2. **Hard-Frost Preemption During Peak Tariffs:** When sustained moisture ingress drives multiple zones past `f_hard = 0.88` during an on-peak window, `DefrostInterlock` still serializes them strictly one at a time separated by the `2-step` cooldown gap, verified directly by `test_hard_frost_preemption_remains_mutually_exclusive_on_peak`.
3. **Acute Dock-Open Heat Spike During On-Peak Coasting:** Injecting a `50-minute`, `24.0 kW` loading-dock burst on `Z0_blast` during peak hours triggers immediate HO-CBF override (`cbf_override_events > 0`), maintaining `max T_core <= -18.0 C` with `0` violation steps.
4. **Safety-Over-Cap Priority:** Because `u_min_cbf` floors are granted before feeder capping trims discretionary pre-cooling, measured peak power (`48.10 kW`) exceeds the soft `46.0 kW` target by `2.10 kW` during transient high-load overlap rather than risking frozen-product spoilage.
5. **Single-Zone Degenerate Configuration and Parameter Validation:** A one-zone warehouse executes cleanly with `0` core violations and `max_concurrent_defrosts <= 1`. Invalid parameter combinations (`f_soft >= f_hard`, `t_air_min_c >= t_core_max_c`, non-positive capacitances/resistances, or out-of-range `gamma_cbf`) raise `ValueError` in dataclass `__post_init__`.
6. **Model-Mismatch Limitation:** The simulation assumes known lumped `R_ac`, `C_core`, and `Q_door` estimates at control time. Deployed PLC or SCADA implementations should pad `core_safety_margin_c` to cover product palletization variability and unmeasured door-infiltration flow.

## Verification Summary

All tests and benchmarks executed locally using `numpy` and the Python `3.12+` standard library (tested on Python `3.14.3`):

- `python -B -m unittest discover -s disclosures/energy-ctrl-0008/code -p "test_*.py" -v`: **`Ran 6 tests in 0.319s -- OK`**, covering:
  - `test_determinism_and_zero_product_core_violations` (repeatability and `0` core violations, `max T_core <= -18.0 C`)
  - `test_defrost_mutual_exclusion_and_bounded_frost` (`max_concurrent_defrosts <= 1`, `0` concurrent steps, bounded frost)
  - `test_beats_bang_bang_on_peak_kw_and_cost_with_zero_violations` (`peak_kw < 0.70 * bang_bang`, `total_cost < 0.85 * bang_bang`, `mean_on_peak_kw < 0.70 * bang_bang`, both baselines incur concurrent defrosts)
  - `test_hocbf_override_protects_core_during_peak_door_spike` (`50-min`, `24 kW` peak dock burst handled with `0` core violations and active HO-CBF overrides)
  - `test_hard_frost_preemption_remains_mutually_exclusive_on_peak` (three simultaneous hard-frost zones serialized strictly with `2-step` cooldown gap)
  - `test_parameter_validation_and_single_zone_warehouse` (`ValueError` guards and clean 1-zone execution)
- `python -B disclosures/energy-ctrl-0008/code/benchmark.py`: verified exact metrics reported in the benchmark table (`-35.49%` peak kW, `-33.85%` mean on-peak kW, `-17.77%` total cost, `0` core violations, `0` concurrent defrost steps).
- `tools/verify_disclosure.py` (`Gate A`, `Gate B`, `Gate C`): confirms isolated `unittest` execution, `prior_art_report.json` (`NOVEL_DELTA_CONFIRMED`), SVG integrity, safety/confidentiality scans, multi-page PDF integrity, RFC 3161 `.tsr` digest binding, and exact SHA-256 entries in `manifest.json`.

## License & AI-Assistance Disclosure

- **Technical Specification and Diagram (`disclosure.md`, `diagrams/architecture.svg`):** Dedicated to the public domain under **CC0 1.0 Universal (`CC0-1.0`)**.
- **Reference Implementation, Benchmark, and Unit Tests (`code/*.py`):** Licensed under the **Apache License, Version 2.0 (`Apache-2.0`)**, including its express patent license grant.
- **AI-Assistance Disclosure:** Drafted, implemented, and verified with assistance from **Gemini 4** (`gemini-4-neon`). Every unit test, numerical simulation figure, and cited reference URL was executed and verified locally against the committed bundle files before publication.
