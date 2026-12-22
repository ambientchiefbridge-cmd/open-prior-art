# Speculative Draft-Tree Verification Scheduler with Adaptive Acceptance-Depth Horizon and KV-Tail Rollback Budgeting

**Disclosure ID:** `ai-infra-0007`  
**Domain Track:** `ai-infra`  
**CPC Classifications:** `G06N 3/045`, `G06F 9/50`

## Problem Statement & Closest Prior Art

Speculative decoding accelerates autoregressive inference by proposing a draft sequence or tree of candidate tokens and verifying them in one parallel forward pass of the target model. Fixed draft lengths perform poorly whenever output entropy shifts inside a single generation stream:

1. **Under-Utilization on Predictable Spans:** A short static chain (`fixed_k2_chain`) yields only `2.157` tokens per target step even during repetitive boilerplate where `92%+` of drafted tokens would be accepted, capping effective speedup at `1.661x`.
2. **Rollback Thrashing on High-Entropy Spans:** A deep static chain (`fixed_k6_chain`) or static tree (`fixed_tree_d4_b2`) speculates `6` nodes every step even when draft alignment collapses. In our mixed-entropy benchmark, `fixed_k6_chain` rejects `2,465` speculative KV-tail slots (`3.864` per step) and drives token-bucket rollback debt to `396.00` (`586` exceedances above the `16.0` ceiling), reducing effective speedup to `1.575x`. Static `fixed_tree_d4_b2` performs even worse (`2,717` rejected slots, `457.00` peak debt, `607` exceedances, `1.482x` speedup).
3. **Top-2 Misalignment in Bimodal Code:** Single-branch chains miss runner-up alternatives when target mass splits evenly across two plausible tokens (`0.48` vs `0.42`) and the draft model reverses their order (`0.41` vs `0.48`).

The automated multi-source prior-art scan (`prior_art_report.json`, `2026-12-22T09:03:35Z`) screened `16` unique indexed references (`source_status.arxiv = "ok"`, `source_status.openalex = "error:HTTPError"`, `source_status.uspto_patentsview = "skipped_no_api_key"`), returning `novelty_verdict = "NOVEL_DELTA_CONFIRMED"` with `max_overlap_score = 0.0942` (duplicate threshold `0.75`). None of the five closest retrieved references combines dual EWMA spine and sibling-hit acceptance tracking, a bounded step-to-step depth-hysteresis cost-utility optimizer over spine-plus-alt trees, a token-bucket KV-tail rollback-debt ceiling guaranteeing zero exceedances, and exact sequential residual multi-branch rejection sampling using independent top-1-excluded sibling proposals:

- *OPT-Tree: Speculative Decoding with Adaptive Draft Tree Structure* (arXiv, 2024, http://arxiv.org/abs/2406.17276v4, overlap `0.0942`) searches dynamic tree topologies to maximize expected accepted length without coupling online dual-EWMA acceptance adaptation to a hard token-bucket KV-tail rollback-debt ceiling and depth-hysteresis penalty.
- *Learning to Draft: Adaptive Speculative Decoding with Reinforcement Learning* (arXiv, 2026, http://arxiv.org/abs/2603.01639v1, overlap `0.0762`) trains a reinforcement-learning policy to allocate draft time rather than using a closed-form zero-training EWMA optimizer with deterministic rollback-debt clamping.
- *AdaEAGLE: Optimizing Speculative Decoding via Explicit Modeling of Adaptive Draft Structures* (arXiv, 2024, http://arxiv.org/abs/2412.18910v1, overlap `0.0735`) fits explicit runtime cost models for EAGLE-style draft trees without enforcing a worst-case KV-tail rollback token bucket (`max_allowed_nodes <= floor(D_max - D + allowance)`) or independent top-1-excluded residual verification.
- *MemSpec: Memory-Aware Runtime for Adaptive Draft Scheduling in Speculative Decoding on Edge Devices* (arXiv, 2026, http://arxiv.org/abs/2608.10362v1, overlap `0.065`) constrains draft size against static device memory capacity rather than tracking cumulative rejected-slot rollback debt via a replenishing token bucket with hysteresis override on debt spikes.
- *PEARL: Parallel Speculative Decoding with Adaptive Draft Length* (arXiv, 2024, http://arxiv.org/abs/2408.11850v3, overlap `0.065`) overlaps draft and verify stages with adaptive linear draft length rather than scheduling shallow top-2 spine-plus-alt trees under exact telescoping residual multi-branch verification and rollback-debt accounting.

This disclosure specifies, implements, and benchmarks a pure Python standard-library scheduler (`spec_tree_scheduler.py`) achieving `1.39e-17` maximum analytical marginal error against the target distribution, `100%` exact greedy token identity across all five policies, `2.172x` effective speedup (`+30.8%` over `fixed_k2_chain`, `+37.9%` over `fixed_k6_chain`, `+46.6%` over `fixed_tree_d4_b2`), `69.47%` draft acceptance, `596` total rejected KV slots (`75.8%` fewer than `fixed_k6_chain`), and `0` rollback budget exceedances (`peak_debt = 7.00 / 16.00`).

## Detailed Technical Architecture

![Speculative Draft-Tree Verification Scheduler Architecture](diagrams/architecture.svg)

Each decoding iteration executes four tightly coupled stages inside `run_policy`:

1. **Dual-EWMA Acceptance Estimator (`AdaptiveTreeScheduler`):** Maintains two bounded online estimates updated after every target verification step with smoothing factor `ewma_alpha = 0.28`: `alpha_hat` (primary spine token acceptance probability, initialized at `0.55` and clamped to `[0.05, 0.98]`) and `alt_hit_hat` (empirical acceptance rate of the alternative sibling branch conditioned on primary rejection, initialized at `0.30` and clamped to `[0.02, 0.95]`).
2. **Token-Bucket KV-Tail Rollback Guard (`KVRollbackBudgeter`):** Models KV-tail thrashing as a replenishing debt bucket `D` bounded by `max_rollback_debt = 16.0` with per-step drain `rollback_allowance_per_step = 3.5`. Before drafting, it computes the strict node cap `cap = clamp(floor(D_max - D + allowance), 1, max_nodes_per_step)`. Even if every drafted node rejects in the worst case, `D_next = max(0, D + cap - allowance) <= D_max`, guaranteeing zero budget exceedances.
3. **Spine-Plus-Alt Tree Selector (`choose_config` and `_draft_tree_for_step`):** Evaluates candidate `(depth, branch_width)` tuples with `depth` in `[1..8]`, `branch_width` in `{1, 2}`, and `tree_node_count(d, b) <= cap`. Under `branch_width = 1`, `node_count = d`. Under `branch_width = 2`, alternative leaf siblings attach only at depths `0` and `1` (so `node_count = d + min(d, 2)`, avoiding exponential binary-tree explosion). Step-to-step depth changes stay within `|d - d_prev| <= 2` unless budget contraction leaves zero hysteresis-eligible candidates, in which case the debt cap overrides hysteresis immediately. The optimizer picks `(d, b)` maximizing `E[tokens] / E[cost]`.
4. **Exact Sequential Residual Multi-Branch Verifier (`verify_node_residual`):** Walks the draft tree level by level against the target distribution. At each forked level, sibling `0` proposes from `q_0 = draft_probs`, and sibling `1` proposes from `q_1 = normalize(draft_probs with argmax zeroed out)` — a deterministic distribution independent of sibling `0`'s random draw `c_0`. Accepted tokens plus one bonus token at leaf termination commit to `kv_prefix`, `kv_tail_len` resets atomically to `0`, and `rejected = drafted_nodes - draft_accepted` updates debt `D`.

## Algorithms, Data Structures & Operating Parameters

### Telescoping Marginal-Equivalence Theorem

At any verified tree node with target distribution `p` (sum `1.0`) and `m` sibling proposal distributions `q_0, ..., q_{m-1}` such that each `q_j` is independent of draws `c_0, ..., c_{j-1}`, initialize unnormalized residual `r_0(x) = p(x)` and total mass `Z_0 = 1.0`:

```text
for j = 0 .. m - 1:
    accept c_j ~ q_j with probability a_j(c_j) = min(1, r_j[c_j] / (Z_j * q_j[c_j]))
    if accepted:
        emit c_j and stop
    r_{j+1}[x] = max(0, r_j[x] - Z_j * q_j[x])   for all x
    Z_{j+1} = sum_x r_{j+1}[x]
emit fallback drawn from r_m / Z_m
```

At sibling step `j`, `P(reach j) = Z_j`, and the probability of emitting `x` at step `j` given reach `j` equals `q_j(x) * min(1, r_j(x) / (Z_j * q_j(x))) = (r_j(x) - r_{j+1}(x)) / Z_j`. Multiplying by `Z_j` gives `r_j(x) - r_{j+1}(x)`. Summing across `j = 0 .. m - 1` plus the fallback term `Z_m * (r_m(x) / Z_m) = r_m(x)` telescopes identically to `r_0(x) = p(x)` for every token `x`. Independence of `q_1` from `c_0` ensures this identity holds even when `q_0` and `q_1` share overlapping support or when `draft` and `target` have disjoint support.

### Closed-Form Expected Utility Objective

For candidate `(d, b)` with `a = alpha_hat` and `h_alt = alt_hit_hat`:

- When `b = 1`, `E[tokens] = sum_{i=0}^{d} a^i`.
- When `b = 2`, backward recursion evaluates `e_rem` from `lvl = d - 1` down to `0` initialized at `e_rem = 1.0`. For `lvl <= 1`, `p_alt = (1 - a) * h_alt`, `p_fb = max(0, 1 - a - p_alt)`, and `e_rem = a * (1 + e_rem) + p_alt * 2 + p_fb`. For `lvl > 1`, `e_rem = a * (1 + e_rem) + (1 - a)`.
- Given `nodes = tree_node_count(d, b)`, `E[draft_acc] = max(0, E[tokens] - 1)`, `E[rej] = max(0, nodes - E[draft_acc])`, and `E[cost] = cost_target_base + nodes * (cost_draft_node + cost_verify_node) + E[rej] * cost_rollback_slot`.

### Operating Parameters

| Parameter | Default Value | Role / Bound |
| --- | --- | --- |
| `vocab_size` | `32` (`>= 4`; `>= 12` workload) | Discrete synthetic token vocabulary |
| `d_min` / `d_max` | `1` / `8` | Allowed speculative spine depth range |
| `max_branch` | `2` (`{1, 2}`) | Alt sibling leaves attach at depths `0` and `1` |
| `ewma_alpha` | `0.28` (`(0, 1]`) | Smoothing weight for `alpha_hat` and `alt_hit_hat` |
| `max_depth_delta` | `2` (`>= 1`) | Hysteresis cap unless rollback debt overrides |
| `rollback_allowance_per_step` | `3.5` | Per-step debt drain of token-bucket guard |
| `max_rollback_debt` | `16.0` | Hard ceiling enforcing `0` exceedances |
| `max_nodes_per_step` | `12` | Parallel verification slot ceiling |
| `kv_page_size` | `16` | Paged KV prefix accounting granularity |
| `cost_target_base` | `1.0` | Normalized single target forward-pass cost |
| `cost_draft_node` / `cost_verify_node` | `0.08` / `0.04` | Marginal per-node draft and verify cost |
| `cost_rollback_slot` | `0.07` | Marginal KV-tail rollback and eviction penalty |

## Worked Example & Reproducible Benchmarks

`MixedEntropyWorkload` cycles every `500` emitted tokens across four deterministic regimes that depend strictly on `(pos, prev_tok)` so every policy faces identical conditional target distributions:

1. **Boilerplate (`0–32%`):** Sharp target (`0.93` top-1, `0.04` runner-up) closely matched by draft (`0.92` / `0.04`).
2. **Ambiguous Code (`32–56%`):** Bimodal top-2 (`0.48` / `0.42` target) where draft reverses ordering (`0.41` / `0.48`), rewarding shallow top-2 forks.
3. **High-Entropy Burst (`56–80%`):** Diffuse misaligned target (`8` tokens at `0.11` each, shifted away from draft top-1 `0.65`), punishing deep speculation.
4. **Recovery (`80–100%`):** Moderate-high alignment (`0.78` / `0.12` target vs `0.76` / `0.14` draft).

Running `python -B disclosures/ai-infra-0007/code/benchmark.py` (`num_tokens = 2,000`, `seed = 20261222`, `vocab_size = 32`) yielded `max_abs_marginal_err = 1.39e-17`, `greedy_all_exact = True`, `125` committed KV pages, and `max_tail_leak = 0` for every policy:

| Policy | Target Steps | Tok/Step | Speedup | Draft Acc (%) | Rej. KV Slots | Mean Rej/Step | Max Rej | Peak Debt | Exceedances |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `target_only` | `2,000` | `1.000` | `1.000x` | `0.00%` | `0` | `0.000` | `0` | `0.00` | `0` |
| `fixed_k2_chain` | `927` | `2.157` | `1.661x` | `57.93%` | `780` | `0.841` | `2` | `0.00` | `0` |
| `fixed_k6_chain` | `638` | `3.135` | `1.575x` | `35.61%` | `2,465` | `3.864` | `6` | `396.00` | `586` |
| `fixed_tree_d4_b2` | `674` | `2.967` | `1.482x` | `32.81%` | `2,717` | `4.031` | `6` | `457.00` | `607` |
| `adaptive_budgeted_tree` | `645` | `3.101` | `2.172x` | `69.47%` | `596` | `0.924` | `8` | `7.00` | `0` |

`adaptive_budgeted_tree` matches `fixed_k6_chain`'s target-step count (`645` vs `638` steps, `3.101` vs `3.135` tokens/step) while cutting total drafted nodes nearly in half (`1,952` vs `3,828`), raising draft acceptance from `35.61%` to `69.47%`, eliminating `75.8%` of wasted KV-tail rollbacks (`596` vs `2,465`), and raising effective speedup from `1.575x` to `2.172x`. Compared against `fixed_k2_chain`, it cuts target steps by `30.4%` (`645` vs `927`), trims rejected KV slots by `23.6%` (`596` vs `780`), and improves effective speedup by `30.8%` (`2.172x` vs `1.661x`). Note that during transient step-down from depth `8` upon entering a high-entropy burst, a single step can reject up to `8` slots (`Max Rej = 8`), pushing debt briefly to `7.00` — still strictly below `max_rollback_debt = 16.00` with zero exceedances.

## Edge Cases & Failure Modes

1. **Disjoint Draft and Target Support:** When `target = (0.0, 0.0, 0.6, 0.4)` and `draft = (0.5, 0.5, 0.0, 0.0)`, every sibling proposal rejects cleanly, residual `r_m` preserves full target mass, and analytical marginal error stays below `1e-12`.
2. **One-Hot Deterministic Draft Distribution:** When `draft_probs` puts `1.0` mass on a single token, `build_alt_proposal` finds zero remaining mass and returns `None`, collapsing the level safely to single-branch verification without division by zero.
3. **Adversarial Worst-Case All-Reject Storm:** Tested over `40` consecutive steps with `rollback_allowance_per_step = 2.0`, `max_rollback_debt = 6.0`, and `0` accepted draft tokens every step. `max_allowed_nodes()` throttles drafting down automatically so `rollback_debt <= 6.0`, `budget_exceedances == 0`, and `kv_tail_len == 0` on every step.
4. **Hysteresis vs Emergency Contraction:** If debt spikes and `max_allowed_nodes()` excludes every configuration within `|d - prev_depth| <= max_depth_delta`, `choose_config` falls back immediately to the full budget-eligible pool (or `(1, 1)` if empty) so hard debt bounds always take precedence over depth smoothing.
5. **Invalid Parameter Bounds:** `SchedulerParams.__post_init__` rejects `vocab_size < 4`, inverted `[d_min, d_max]`, `max_branch` outside `{1, 2}`, `ewma_alpha` outside `(0, 1]`, `max_rollback_debt < 1.0`, and non-positive `cost_target_base`.

## Verification Summary

All unit tests and benchmarks executed locally on Python `3.14.3` (strictly Python `3.12+` standard library, zero external dependencies):

- `python -B -m unittest discover -s disclosures/ai-infra-0007/code -p "test_*.py" -v`: **`Ran 6 tests in 0.231s — OK`**, covering:
  - `test_exact_greedy_token_equivalence_across_all_policies` (`1,000` tokens, all `5` policies exact, `max_tail_leak == 0`)
  - `test_exact_stochastic_distribution_equivalence_analytical_and_empirical` (analytical error `< 1e-12`; `30,000`-trial Monte Carlo max error `< 0.012`)
  - `test_kv_tail_rollback_budget_and_prefix_integrity_invariants` (`40`-step adversarial all-reject storm, `0` exceedances)
  - `test_adaptive_horizon_tracks_entropy_regime_shifts` (expands to `d >= 6` under full alignment, contracts to `d <= 2, b = 1` under zero alignment)
  - `test_adaptive_budgeted_scheduler_beats_fixed_baselines_on_mixed_entropy`
  - `test_edge_cases_disjoint_support_tight_budget_and_param_validation`
- `python -B disclosures/ai-infra-0007/code/benchmark.py`: verified `max_abs_marginal_err = 1.39e-17`, `greedy_all_exact = True`, and `adaptive_budgeted_tree` effective speedup `2.172x` (`69.47%` acceptance, `596` rejected slots, `peak_debt = 7.00`, `0` exceedances) versus `fixed_k2_chain` (`1.661x`), `fixed_k6_chain` (`1.575x`, `586` exceedances), and `fixed_tree_d4_b2` (`1.482x`, `607` exceedances).
- `tools/verify_disclosure.py` (`Gate A`, `Gate B`, `Gate C`): executes isolated unittest checks, validates `prior_art_report.json` (`NOVEL_DELTA_CONFIRMED`), SVG sanitization, safety/confidentiality exclusion scans, multi-page PDF structure, RFC 3161 `.tsr` digest binding, and exact SHA-256 entries in `manifest.json`.

## License & AI-Assistance Disclosure

- **Technical Specification and Diagram (`disclosure.md`, `diagrams/architecture.svg`):** Dedicated to the public domain under **CC0 1.0 Universal (`CC0-1.0`)**.
- **Reference Implementation, Benchmark, and Unit Tests (`code/*.py`):** Licensed under the **Apache License, Version 2.0 (`Apache-2.0`)**, including its express patent grant.
- **AI-Assistance Disclosure:** Drafted, implemented, and verified with assistance from **Gemini 4** (`gemini-4-neon`). Every unit test, synthetic benchmark measurement, and cited reference URL was executed and verified locally against the committed bundle files prior to publication.
