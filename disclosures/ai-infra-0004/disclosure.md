# Cost-Aware Multi-Model Cascade Scheduler Using Conformal Risk Control on Online Prefix Difficulty Signals

**Disclosure ID:** `ai-infra-0004`  
**Domain Track:** `ai-infra`  
**CPC Classifications:** `G06N 3/08`, `G06F 9/48`

## Problem Statement & Closest Prior Art

Inference serving stacks routinely pair a compact, inexpensive draft or small model (`M_small`, `1.0x` cost, `45 ms` latency) with a frontier reasoning model (`M_large`, `12.0x` cost, `320 ms` latency) through a confidence-gated cascade. Rather than completing an entire small-model generation before deciding whether to escalate, prefix-monitoring schedulers inspect early decoding signals (token entropy, top-two logit margin deficit, peak entropy spikes, and prefix verifier anomaly scores) after a tiny initial window (`0.20x` cost, `12 ms`) and abort early whenever prefix difficulty exceeds an escalation threshold `tau`.

Static cascade schedulers calibrated once on a held-out validation slice fail in live production workloads under three compounding operational realities:

1. **Abrupt Distribution Shifts Break Exchangeability:** When incoming traffic shifts from routine formatting or factual queries to multi-step reasoning or domain-specific workloads, small-model error jumps above `50%` while static thresholds fail to lower escalation boundaries, breaching quality service-level agreements (SLAs).
2. **Score Miscalibration Under Out-of-Distribution (OOD) Prompts:** OOD queries frequently exhibit deceptive moderate prefix confidence while producing wrong completions. Static cascades calibrated under in-distribution calibration curves suffer `> 55%` errors on OOD bursts unless risk feedback actively depresses `tau`.
3. **Slow Recovery vs Persistent Conservative Waste and Partial Feedback:** Naive online quantile updates using one fixed small step size react too sluggishly during sudden regime shifts (`> 10%` transient error bursts), whereas permanently lowering `tau` or omitting unbiased weighting when only a random fraction of production outputs undergo delayed verification leaves costs elevated or biases the effective SLA downward.

Published AI-infrastructure literature explores conformal calibration on full responses, contrastive prompt embeddings, multi-agent cascade deliberation, routing taxonomies, and adversarial routing defense without uniting online early-prefix abort telemetry, Page-Hinkley/CUSUM-triggered dual-rate conformal risk control, automatic post-shift compute reclamation, and Horvitz-Thompson inverse-probability-weighted (IPW) delayed auditing. *Conformal Cascade: Distribution-Free Accuracy Guarantees for Multi-Tier LLM Inference* (2026, http://arxiv.org/abs/2607.25018v3) tunes static cascade deferral thresholds using exchangeable calibration sets on complete model outputs rather than running online non-stationary conformal risk control over early-prefix telemetry with CUSUM shift-rate adaptation and partial IPW auditing. *Cost-Aware Contrastive Routing for LLMs* (2025, http://arxiv.org/abs/2508.12491v3) maps prompts and models into contrastive embedding spaces without distribution-free online risk bounds or dynamic prefix abort gating. *CascadeDebate: Multi-Agent Deliberation for Cost-Aware LLM Cascades* (2026, http://arxiv.org/abs/2604.12262v1) introduces multi-agent deliberation between cascade stages rather than a lightweight scalar prefix controller enforcing a target error SLA `alpha`. *Three Types of Cost-Aware LLM Routing* (2026, http://arxiv.org/abs/2612.07500v1) categorizes static and predictive routing strategies without an adaptive dual-rate conformal threshold loop for delayed sparse verification. *RerouteGuard: Understanding and Mitigating Adversarial Risks for LLM Routing* (2026, http://arxiv.org/abs/2601.21380v1) hardens neural routers against crafted adversarial prompt triggers rather than controlling online empirical error rates across shifting query regimes.

This disclosure specifies and enables **`ConformalCascadeScheduler`** and **`PrefixDifficultySignal`**, uniting four online mechanisms: (1) early-prefix difficulty scoring (`0.40 * mean_entropy + 0.25 * margin_deficit + 0.20 * peak_entropy + 0.15 * verifier_anomaly`) enabling cheap early-prefix abort (`0.20x` cost) prior to full small-model decoding; (2) an online adaptive conformal risk controller updating escalation threshold `tau_t in [-0.10, 1.10]` via `tau_{t+1} = clamp(tau_t - eta_t * (loss_hat_t - alpha))`, guaranteeing finite-sample adversarial error tracking near `alpha = 0.08` while automatically raising `tau_t` during benign periods to reclaim compute savings; (3) a CUSUM excess-risk detector (`g_t = max(0, g_{t-1} + loss_hat_t - alpha - 0.045)`, threshold `2.35`) that temporarily switches step size from `eta_base = 0.035` to `eta_fast = 0.140` for `16` updates during genuine distribution shifts without chattering on isolated errors; and (4) an exact Horvitz-Thompson IPW estimator (`loss_hat = L_t / audit_rate` when audited, `0.0` otherwise, applied on every query cycle) that preserves exact unbiasedness `E[loss_hat] = L_t` even under `10`-query feedback delays and `50%` label auditing.

## Detailed Technical Architecture

![Cost-Aware Multi-Model Cascade Scheduler Architecture](diagrams/architecture.svg)

Each incoming inference request traverses four deterministic scheduling and feedback-control stages:

1. **Prefix Telemetry Extraction & Scoring (`PrefixDifficultySignal`):** On query arrival, `M_small` evaluates a short prefix window (`cost_prefix = 0.20`, `lat_prefix_ms = 12.0 ms`) and computes four normalized `[0, 1]` uncertainty features: mean token Shannon entropy, top-two probability margin deficit, peak per-token entropy spike, and auxiliary prefix verifier anomaly score. The convex combination `difficulty_score()` produces a scalar difficulty estimate `s_t in [0, 1]` in constant `O(1)` time without running an external embedding model.
2. **Conformal Escalation Gate (`ConformalCascadeScheduler.decide`):** If `s_t >= tau_t`, the scheduler aborts `M_small` immediately after the prefix and routes the request to `M_large` (`cost_prefix + cost_large = 12.20`, `lat_prefix_ms + lat_large_ms = 332.0 ms`). If `s_t < tau_t`, `M_small` finishes decoding (`cost_small = 1.0`, `lat_small_ms = 45.0 ms`). Allowing `tau_t` to span `[-0.10, 1.10]` ensures clean boundary saturation (`tau_t <= 0` escalates `100%` of queries; `tau_t >= 1` routes `100%` to `M_small`) while preventing clipping from violating the telescoping conformal drift identity.
3. **Delayed & Sparse Horvitz-Thompson Auditing (`observe_feedback`):** Production verification signals (automated unit/schema checks, reference-model spot audits, or delayed user outcomes) often arrive `D` requests late (`feedback_delay = 10`) and cover only a fraction `p = audit_rate` (`0.50`) of queries. Crucially, skipping the conformal update on unaudited queries (`not audited`) would silently shift the stationary fixed point from `alpha` down to `p * alpha`, triggering severe over-escalation. Instead, the scheduler applies the unbiased IPW loss `loss_hat = (L_t / p)` when audited and `0.0` when unaudited on every arriving feedback slot, preserving exact unbiased expectation `E[loss_hat - alpha] = E[L_t] - alpha`.
4. **CUSUM-Triggered Dual-Rate Step Adaptation (`cusum_g`, `eta_base` / `eta_fast`):** Stationary conformal risk control keeps `eta_base = 0.035` so `tau_t` maintains low variance during steady traffic. Simultaneously, a one-sided Page-Hinkley/CUSUM accumulator tracks sustained excess risk above `alpha + 0.045`. When cumulative excess risk reaches `2.35` (requiring roughly `3` to `5` closely spaced errors rather than a single isolated mistake), CUSUM resets and activates a `16`-update fast adaptation burst (`eta_fast = 0.140`, `4x` base step size), snapping `tau_t` rapidly downward to cap shift overshoot, then automatically decaying back to `eta_base` as realized risk falls below `alpha` and allowing benign traffic to raise `tau_t` again.

## Algorithms, Data Structures & Operating Parameters

### Online Conformal Risk Control & CUSUM Step Update Logic

```text
Routing Decision (query t with prefix telemetry sig_t):
  s_t = clamp(0.40*mean_ent + 0.25*margin_def + 0.20*peak_ent + 0.15*ver_anom, 0.0, 1.0)
  escalate_t = (s_t >= tau_t)
  If escalate_t: abort small prefix, run M_large (cost = 12.20, latency = 332 ms)
  Else:          complete M_small (cost = 1.00, latency = 45 ms)

Unbiased IPW + CUSUM-Accelerated Conformal Update (on each due feedback record):
  loss_hat = (realized_loss / audit_rate) if audited else 0.0
  cusum_g = max(0.0, cusum_g + (loss_hat - alpha - cusum_drift))
  if cusum_g >= cusum_thresh:
      cusum_triggers += 1
      cusum_g = 0.0
      fast_rem = fast_window_updates
  eta_t = eta_fast if fast_rem > 0 else eta_base
  if fast_rem > 0: fast_rem -= 1
  tau_{t+1} = clamp(tau_t - eta_t * (loss_hat - alpha), tau_min, tau_max)
```

### Operating Parameters (`CascadeConfig`)

| Parameter | Reference Value | Control / Operational Role | Recommended Range |
| --- | --- | --- | --- |
| `alpha` | `0.08` (`8.0%`) | Target cascade error SLA bound across online stream | `0.02..0.15` |
| `eta_base` / `eta_fast` | `0.035` / `0.140` | Nominal stationary conformal step vs CUSUM shift-burst step | `0.02..0.05` / `0.10..0.25` |
| `tau_min` / `tau_max` | `-0.10` / `1.10` | Extended conformal bounds enabling full `0%..100%` escalation | `[-0.20, 1.20]` |
| `cusum_drift` / `cusum_thresh` | `0.045` / `2.35` | Excess-risk reference drift and trigger preventing false benign trips | `0.02..0.07`, `1.8..3.5` |
| `fast_window_updates` | `16` updates | Duration of `eta_fast` acceleration after CUSUM triggers | `10..30` updates |
| `cost_small` / `cost_prefix` / `cost_large` | `1.0` / `0.20` / `12.0` | Normalized compute cost units per query tier | Workload calibrated |
| `lat_small` / `lat_prefix` / `lat_large` | `45` / `12` / `320 ms` | Simulated single-request serving latency per tier | Hardware calibrated |

## Worked Example & Reproducible Benchmarks

The benchmark `code/benchmark.py` drives a deterministic (`seed = 20261213`) non-stationary inference stream of `2,400` queries split equally across four sequential `600`-query regimes targeting error SLA `alpha = 0.08`:

- **Regime 1 (`0..599`, Benign Baseline):** Small model baseline error is `7.33%` with well-calibrated prefix uncertainty.
- **Regime 2 (`600..1199`, Abrupt Hard Reasoning Shift):** Mean difficulty shifts sharply upward (`0.34 -> 0.63`), pushing unassisted `M_small` error to `58.50%`.
- **Regime 3 (`1200..1799`, Miscalibrated OOD Burst):** Prefix entropy remains deceptively moderate (`0.44`) while `M_small` fails on `72.33%` of queries unless escalated.
- **Regime 4 (`1800..2399`, Benign Return):** Traffic returns to baseline (`5.00%` `M_small` error), testing automatic threshold relaxation and cost recovery.

Six scheduler variants are evaluated identically: `always_small`, `always_large`, `static_threshold_cascade` (calibrated on the first `300` Regime 1 queries), `conformal_crc_fixed_eta` (ablation without CUSUM boost), `proposed_conformal_crc_dts`, and `proposed_delayed10_audit50_ipw` (`feedback_delay = 10`, `audit_rate = 0.50`). Executing `python -B benchmark.py` locally completes in `wall_clock_ms = 22.43 ms` with the following exact measured profile:

| Scheduler Variant | Overall Error (`SLA <= 0.08`) | Escalation Rate | Mean Cost (`units`) | Mean / p95 Latency (`ms`) | Regime 2 Error (Hard) | Regime 3 Error (OOD) | Regime 4 Esc / Cost | CUSUM Triggers |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `always_small` | `0.3579` | `0.00%` | `1.000` | `45.0 / 45.0` | `0.5850` | `0.7233` | `0.00% / 1.000` | `0` |
| `always_large` | `0.0150` | `100.00%` | `12.000` | `320.0 / 320.0` | `0.0267` | `0.0167` | `100.0% / 12.000` | `0` |
| `static_threshold_cascade` | `0.2179` | `19.71%` | `3.207` | `101.6 / 332.0` | `0.1950` | `0.5700` | `2.67% / 1.299` | `0` |
| `conformal_crc_fixed_eta` | `0.0733` | `42.63%` | `5.774` | `167.3 / 332.0` | `0.1050` | `0.0883` | `3.33% / 1.373` | `0` |
| `proposed_conformal_crc_dts` | `0.0667` | `43.75%` | `5.900` | `170.6 / 332.0` | `0.0900` | `0.0800` | `2.33% / 1.261` | `6` |
| `proposed_delayed10_audit50_ipw` | `0.0496` | `48.75%` | `6.460` | `184.9 / 332.0` | `0.0517` | `0.0517` | `4.00% / 1.448` | `16` |

While `static_threshold_cascade` breaks SLA severely across Regime 2 (`19.50%` error) and Regime 3 (`57.00%` error, `21.79%` overall), `proposed_conformal_crc_dts` fires `6` targeted CUSUM shift bursts, holds overall cascade error at **`6.67%` (`<= 8.0%` SLA)**, cuts Regime 2 and Regime 3 error below `conformal_crc_fixed_eta` (`0.0900` vs `0.1050` and `0.0800` vs `0.0883`), reclaims cost immediately in Regime 4 (`2.33%` escalation, `1.261` mean cost), and saves **`50.83%`** compute cost relative to `always_large` (`5.900` vs `12.000` units, `170.56 ms` vs `320.0 ms` mean latency). Even under a `10`-query feedback lag and `50%` label auditing, `proposed_delayed10_audit50_ipw` holds `4.96%` overall error and `46.2%` compute cost savings (`6.460` vs `12.000`).

## Edge Cases & Failure Modes

1. **Biased Fixed Point from Skipping Unaudited Conformal Steps:** If `observe_feedback` returned early on unaudited records (`not audited`) rather than injecting `loss_hat = 0.0`, the stationary update expectation shifts to `E[L_t] = audit_rate * alpha` (`4.0%` instead of `8.0%`), doubling escalation cost unnecessarily. Applying `loss_hat = 0.0` on unaudited arrivals keeps `E[loss_hat] = L_t` exact.
2. **Spurious Shift Triggers on Isolated Benign Errors (`cusum_thresh`):** Setting `cusum_thresh < 0.90` causes every single benign `1.0` error to trip `eta_fast`, increasing escalation jitter. Setting `cusum_thresh = 2.35` with `cusum_drift = 0.045` keeps triggers strictly confined to genuine distribution shifts (`6` total triggers across `2,400` queries).
3. **Adversarial Non-Stationary Sequence Without Exchangeability:** Even against a deterministic adversarial stream where `M_small` fails `100%` of the time above score `0.45`, the extended unclipped interval `[-0.10, 1.10]` maintains the finite-sample telescoping bound `|emp_err - alpha| <= (tau_max - tau_min + 2 * eta) / (eta * T)`.
4. **Stale Escalation Lock-In After Shift Recovery:** Without negative drift `(0 - alpha) < 0` on clean completions, a router that dropped `tau` near `0.0` during an OOD burst remains trapped routing easy traffic to `M_large`. The conformal step naturally increments `tau` by `+eta_base * alpha` on every clean output, dropping Regime 4 escalation from `85.83%` back to `2.33%`.
5. **Boundary Clamp Near `0.0` or `1.0` Prefix Score Saturation:** Standard `[0, 1]` clipping stalls `tau` right at `0.0` or `1.0` so boundary queries (`score == 0.0` or `1.0`) behave inconsistently. Extending `[tau_min, tau_max]` to `[-0.10, 1.10]` cleanly covers both `100%` small-model and `100%` large-model routing states.

## Verification Summary

All six deterministic unit tests in `code/test_conformal_cascade.py` passed locally after final edits via `python -B -m unittest discover -s . -p "test_*.py" -v` (`Ran 6 tests in 0.084s`, exit code `0`, `OK`):

- `test_prefix_difficulty_monotonicity_and_bounds`: verifies `PrefixDifficultySignal.difficulty_score()` stays strictly within `[0.0, 1.0]` and rises monotonically from easy (`0.10..0.15`) to hard (`0.90..0.98`) prefix signals.
- `test_theoretical_conformal_risk_bound_under_adversarial_sequence`: drives `2,500` adversarial non-stationary steps (`alpha = 0.10`, `eta_base = 0.05`) and verifies `|emp_err - alpha|` remains strictly inside the analytical telescoping bound.
- `test_abrupt_distribution_shift_sla_control_vs_static`: compares `ConformalCascadeScheduler` against `StaticThresholdCascade` on `2,400` shifted queries (`seed = 20261213`), verifying `overall_error_rate <= alpha + 0.012`, `cusum_triggers > 0`, and `> 45%` error reduction in Regime 3 relative to static routing (`0.0800` vs `0.5700`).
- `test_benign_return_cost_reclamation`: tests `seed = 99` across all 4 regimes, confirming Regime 2 escalation exceeds `55%` and Regime 4 escalation drops by `> 25` percentage points upon returning to benign traffic.
- `test_delayed_and_partial_audit_feedback_stability`: injects `12`-step feedback delay and `50%` random audit sampling (`seed = 1234`), verifying `overall_error_rate <= alpha + 0.015` and `mean_cost_per_query < 7.2` (`>= 40%` cheaper than `always_large`).
- `test_benchmark_determinism_and_dominance`: confirms bit-identical `run_benchmark(seed=20261213, n_per_regime=600)` results across back-to-back runs, `overall_error_rate <= 0.088` (`0.0667`), `> 50%` cost savings (`50.83%`), lower overall error than `static_threshold_cascade`, and tighter Regime 2 shift error than `conformal_crc_fixed_eta`.

## License & AI-Assistance Disclosure

- **Disclosure Specification and Diagrams (`disclosure.md`, `disclosure.pdf`, `diagrams/*.svg`):** Dedicated to the public domain under **CC0-1.0** (Creative Commons Zero 1.0 Universal; see repository `LICENSE-DISCLOSURES`).
- **Reference Implementation, Benchmark, and Unit Tests (`code/*.py`):** Licensed under **Apache-2.0** (Apache License, Version 2.0, including Section 3 explicit patent license grant; see repository `LICENSE`).
- **AI-Assistance Disclosure:** This defensive prior-art specification, SVG architecture diagram, online prefix conformal risk scheduler, CUSUM shift controller, Horvitz-Thompson partial-audit simulator, reproducible benchmark, and deterministic unit test suite were drafted and machine-verified with AI assistance (`Gemini 4`) under the Open Prior Art Archive (`ambientchiefbridge-cmd`). All synthetic stream simulations, benchmarks, and unit tests executed locally prior to publication, and the disclosure bundle is bound to an independent RFC 3161 timestamp (`timestamp.tsr`).
