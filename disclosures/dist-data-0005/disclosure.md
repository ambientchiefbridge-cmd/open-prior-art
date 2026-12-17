# Profile-Guided E-Graph Rewrite Budget Scheduler for Deterministic Domain-Specific Tensor and SQL Kernel Fusion

**Disclosure ID:** `dist-data-0005`  
**Domain Track:** `dist-data`  
**CPC Classifications:** `G06F 8/44`, `G06F 9/30`

## Problem Statement & Closest Prior Art

Equality saturation over equivalence graphs (e-graphs) eliminates classical compiler phase-ordering conflicts by encoding multiple algebraically equivalent rewrites compactly in one congruence-closed graph and deferring operator selection to a global cost extractor. When applied to deep domain-specific operator DAGs spanning neural-network tensor pipelines and multi-stage SQL analytical queries, unguided equality saturation quickly exhausts node and compile-time budgets before productive kernel fusions complete. Structural axioms such as associativity, commutativity, and distributivity generate combinatorially many equivalent parenthesizations whose e-node count grows exponentially with expression depth while contributing zero immediate reduction in extracted execution cost.

Under strict production compiler limits on total e-nodes (`max_enodes`), rule applications (`max_rule_apps`), and scheduler iterations (`max_iters`), naive round-robin rule saturation fails across three dimensions:

1. **Structural-Rule Node Starvation:** Giving associative and distributive rules the same execution cadence as fusion rules consumes nearly the entire e-node budget on shallow algebraic permutations during early iterations, leaving late fusion sites downstream unvisited.
2. **All-or-Nothing Rule Locking Risk:** Completely disabling structural rules avoids bloat yet blocks legitimate fusions that require an enabling permutation step—for example commuting `add(bias, mul(alpha, x))` into `add(mul(alpha, x), bias)` before emitting fused multiply-add (`fma`), or refactoring a SQL `filter(filter(scan, p1), p2)` chain hidden below `project`.
3. **Non-Deterministic Tie-Breaking and Extraction Cycles:** Hash-set iteration order or pointer-based union-find leaders introduce cross-run plan drift, and introducing simplifying rewrites (`x + 0 <-> x` or distribution pairs) forms cycles inside the e-graph that trap naive recursive extractors.

Published compiler literature investigates Monte Carlo tree search over e-graphs, Julia compiler IR equality saturation, canonical term-rewriting verification, CUDA second-order optimizer fusion, and persistent compiler e-graph abstractions without specifying a deterministic pure-budget online cost-drop-per-node utility estimator coupled with binary exponential cooldown on expansive axioms and phase-order-invariant SQL/tensor kernel fusion. *Optimizing Tensor Computation Graphs with Equality Saturation and Monte Carlo Tree Search* (arXiv, 2024, http://arxiv.org/abs/2410.05534v1) explores stochastic Monte Carlo tree search over e-graph action trajectories rather than a deterministic non-random online gain-per-allocated-node scheduler with strict `max_enodes` gating and multiplicative structural backoff. *Equality Saturation for Optimizing High-Level Julia IR* (OpenAlex, 2026, https://doi.org/10.1145/3795883) embeds equality saturation into dynamic Julia IR passes without budgeted per-rule cost-drop-per-node utility ranking across mixed tensor-arithmetic and relational filter-project operators. *Caviar: an e-graph based TRS for automatic code optimization* (OpenAlex, 2022, https://doi.org/10.1145/3497776.3517781) investigates e-graphs for algebraic simplification verification rather than tight node-budgeted compiler kernel fusion scheduling. *CAFIN: CUDA-accelerated Adaptive Fisher Information Matrix Network Optimization via GPU-Native Kernel Fusion* (OpenAlex, 2026, https://doi.org/10.48550/arxiv.2611.14589) implements domain-specific GPU kernels for Fisher matrix approximations rather than general equality-saturation budget scheduling. *E-Graphs as a Persistent Compiler Abstraction* (arXiv, 2026, https://arxiv.org/abs/2602.16707v2) designs persistent in-compiler e-graph IR storage without online rule utility feedback or exponential zero-gain throttling under tight e-node caps.

This disclosure provides and benchmarks a complete pure-Python engine comprising `EGraph`, `CostModel`, `extract_best`, `ProfileGuidedScheduler`, and comparative baseline `NaiveRoundRobinScheduler`, demonstrating deterministic semantic-preserving optimization across tensor (`matmul+bias+relu`, `fma`, algebraic factoring) and SQL (`filter` merge + `fused_filter_project`) workloads.

## Detailed Technical Architecture

![Profile-Guided E-Graph Rewrite Budget Scheduler Architecture](diagrams/architecture.svg)

Optimization executes cleanly across four deterministic stages:

1. **Unified Algebraic Tensor & Relational IR (`Expr`, `eval_expr`):** Immutable `Expr` trees represent both scalar/vector/matrix tensor computations (`var`, `const`, `add`, `sub`, `mul`, `relu`, `matmul`, `fma`, `fused_matmul_bias_relu`) and relational query pipelines (`scan`, `pred`, `and_pred`, `filter`, `project`, `fused_filter_project`). Exact reference evaluator `eval_expr(expr, env)` computes deterministic outputs over nested matrix/vector/scalar inputs and tuple-backed database rows, verifying equivalence directly without symbolic proxies.
2. **Deterministic Hash-Consed E-Graph (`EGraph`):** Equivalence classes assign canonical leaders deterministically via union-find taking the numerically smaller e-class ID (`rb < ra -> parent[rb] = ra`) rather than rank heuristics or pointer addresses. All `add_enode` allocations hash-cons against `self.memo` first and stop cleanly before creating any fresh node once `enode_count() >= max_enodes`, while unioning two already existing e-classes remains free (`0` allocated nodes). Worklist congruence closure (`rebuild()`) repairs parent indices until fixpoint and refreshes canonical node sets deterministically.
3. **Two-Phase Match-then-Apply Rewrite Scheduler (`ProfileGuidedScheduler`):** Every rewrite rule performs read-only sorted pattern scanning across e-classes first and mutates the graph in a separate pass bounded by `(max_enodes, rule.batch_limit, max_rule_apps)`. Separating read and write phases prevents iterator aliasing during mid-rule unions. When a rule produces matches (`applied > 0`), the scheduler rebuilds congruence closure, runs bottom-up cost extraction, attributes observed root-cost improvement `cost_drop = max(0, cur_cost - new_cost)` to that rule, updates its Bayesian utility estimate, and applies binary exponential cooldown whenever an expansive rule allocates nodes without cost progress.
4. **Positive-Cost Fixed-Point Cost Extractor (`CostModel`, `extract_best`):** Operator costs are strictly positive (`>= 1`, modeling compute latency plus intermediate buffer materialization), ensuring optimal substructures satisfy `best_cost(parent) > best_cost(child)` across all extracted choices. Bellman-Ford sweeps over sorted canonical class IDs with deterministic lexicographic tie-breaking `(cost, op, value, children)` converge without extraction cycles and materialize the final bit-identical fused `Expr`.

## Algorithms, Data Structures & Operating Parameters

### Online Utility Scoring and Exponential Cooldown Schedule

Let `RuleStats(r)` track cumulative applications `apps(r)`, newly allocated e-nodes `nodes_added(r)`, cumulative root cost reduction `cost_drop_total(r)`, and zero-gain streak `zero_gain_streak(r)`. Before each iteration `it`, any rule whose `it < next_eligible_iter(r)` is skipped (`skipped_backoff += 1`), except in the fallback case where all rules are simultaneously cooled down and global application budget remains. Eligible rules are sorted by descending utility `(-u(r), r.name)`:

```text
prior_gain(r)  = r.prior_bonus            if not r.is_expansive
               = 0.1 + 0.1 * r.prior_bonus  otherwise
prior_nodes(r) = 1.0                      if not r.is_expansive
               = 4.0                      otherwise

utility(r) = (prior_gain(r) + cost_drop_total(r)) / (prior_nodes(r) + nodes_added(r))
             - (0.25 * zero_gain_streak(r) if r.is_expansive else 0.0)
```

After running `applied = r.apply_fn(eg, max_enodes, cap)` where `cap = min(rem_apps, r.batch_limit, apps_per_rule_cap)`:

```text
if applied > 0:
    eg.rebuild()
    new_cost = extract_best(eg, root_id, cost_model)
    cost_drop = max(0, cur_cost - new_cost)
    if cost_drop > 0:
        zero_gain_streak = 0
        cooldown_stride = 1
        next_eligible_iter = it + 1
    elif r.is_expansive or delta_nodes > 0:
        zero_gain_streak += 1
        cooldown_stride = min(max_backoff_stride, max(2, cooldown_stride * 2))
        next_eligible_iter = it + cooldown_stride
```

High-gain rules (`matmul_bias_relu_fuse`, `mul_add_to_fma`, `filter_project_fuse`, `filter_merge`, `dist_factor_mul`, `algebraic_simplify`) immediately boost their denominator-normalized score whenever they reduce root cost, jumping ahead of zero-gain axioms, while expansive rules (`add_comm`: `batch_limit=4`; `assoc`/`dist_expand`: `batch_limit=2`) still wake periodically on strides `2 -> 4 -> 8` so enabling permutations (such as commuting operands before `fma`) remain reachable under larger budgets without starving downstream fusions.

### Operator Cost Parameters and Phase-Order-Invariant Fusion Rules

| Operator / Rule | Kind | Operator Cost | Cost Delta / Mechanics |
| --- | --- | --- | --- |
| `var`, `const`, `pred` | Leaf | `1` | Base leaf inputs and scalar literals |
| `scan`, `and_pred` | SQL Leaf / Pred | `2` | Base relation scan and fused conjunction |
| `add`, `sub`, `relu` | Arithmetic | `4` | Element-wise launch + materialized output buffer |
| `mul`, `project` | Multiply / Project | `5` | Scalar/tensor multiply or standalone column slice |
| `filter`, `fma` | Filter / Fused FMA | `6` / `6` | `fma` saves `3` vs `mul(5) + add(4) = 9` |
| `fused_filter_project` | SQL Fused Kernel | `7` | Saves `4` vs `project(5) + filter(6) = 11` |
| `matmul` | Matrix Kernel | `12` | Standalone GEMM launch with output write |
| `fused_matmul_bias_relu` | Fused MLP Kernel | `13` | Saves `7` vs `matmul(12) + add(4) + relu(4) = 20` |

Note that `_rule_filter_merge` handles both `filter(filter(r, p1), p2)` and `fused_filter_project(filter(r, p1), p2, cols) -> fused_filter_project(r, and_pred(p1, p2), cols)`. Supporting predicate absorption directly inside an existing `fused_filter_project` eliminates any ordering dependence between predicate merging and filter-projection fusion.

## Worked Example & Reproducible Benchmarks

### Worked Example (`commuted_fma_tensor_graph`)

Consider `commuted_fma_tensor_graph` (`initial_cost = 125`): a four-term reduction `acc = ((a0 + a1) + (a2 + a3))` feeding `block1 = relu(add(matmul(A1, acc), c1))`, wrapped inside a commuted affine stage `block2 = add(bias_tail, mul(alpha, block1))`, replicated inside factorable branches `add(mul(p, block2), mul(q, block2))`, and summed with dead expression `mul(const(0), dead_branch)`.

1. **Iteration 0:** `ProfileGuidedScheduler` executes highest-prior productive rules first: `matmul_bias_relu_fuse` turns `block1` into `fused_matmul_bias_relu` (`cost` drops by `7`), `dist_factor_mul` factors `add(mul(p, block2), mul(q, block2))` into `mul(add(p, q), block2)` (`cost` drops by `4`), and `algebraic_simplify` eliminates `mul(0, dead_branch)` + `add(..., 0)` (`cost` drops substantially). Structural rules then run once under strict batch limits: `add_comm` swaps up to `4` `add` nodes—exposing `add(mul(alpha, block1), bias_tail)` inside `block2`—while `add_assoc` and `dist_expand` record zero root cost drop and back off to `cooldown_stride = 2`.
2. **Iteration 1 (Tight Budget `max_enodes = 50`):** Cooled-down associativity/expansion rules are skipped entirely (`skipped_backoff`), preserving remaining node slots so `mul_add_to_fma` converts swapped `block2` into `fma(alpha, block1, bias_tail)` cleanly within the `50`-node budget. By contrast, `NaiveRoundRobinScheduler` spends iteration-0 nodes on associative re-parenthesizations of `acc` first, hitting `max_enodes = 50` at cost `125` with zero kernel fusions (`fused = 0`).

### Measured Benchmark Across Tight, Medium, and Wide Budgets (`benchmark.py`)

Running `python -B disclosures/dist-data-0005/code/benchmark.py` evaluates three workloads (`tensor_mlp_pipeline`, `commuted_fma_tensor_graph`, `sql_analytics_pipeline`) across budgets `tight_50` (`max_enodes=50, max_apps=90`), `medium_90` (`90, 160`), and `wide_180` (`180, 280`). Every extracted plan passed exact numerical (`1e-9`) and relational row-tuple equality checks (`Semantic equivalence failures: 0`).

| Budget Tier | Workload | Initial Cost | Naive Cost (Nodes, Fused, Time) | Profile-Guided Cost (Nodes, Fused, Time) | Cost Delta vs Naive |
| --- | --- | --- | --- | --- | --- |
| `tight_50` | `tensor_mlp_pipeline` | `169` | `169` (`50`, `0`, `0.69 ms`) | **`65`** (`50`, `3`, `1.40 ms`) | **`-61.54%`** |
| `tight_50` | `commuted_fma_tensor_graph` | `125` | `125` (`50`, `0`, `0.59 ms`) | **`58`** (`50`, `1`, `1.47 ms`) | **`-53.60%`** |
| `tight_50` | `sql_analytics_pipeline` | `28` | `16` (`20`, `3`, `0.47 ms`) | `16` (`20`, `3`, `0.46 ms`) | `0.00%` |
| `medium_90` | `tensor_mlp_pipeline` | `169` | `65` (`90`, `3`, `1.35 ms`) | `65` (`90`, `3`, `4.90 ms`) | `0.00%` |
| `medium_90` | `commuted_fma_tensor_graph` | `125` | `55` (`90`, `2`, `1.29 ms`) | **`53`** (`90`, `1`, `5.94 ms`) | **`-3.64%`** |
| `medium_90` | `sql_analytics_pipeline` | `28` | `16` (`20`, `3`, `0.46 ms`) | `16` (`20`, `3`, `0.46 ms`) | `0.00%` |
| `wide_180` | `tensor_mlp_pipeline` | `169` | `65` (`180`, `3`, `4.88 ms`) | `65` (`180`, `3`, `25.89 ms`) | `0.00%` |
| `wide_180` | `commuted_fma_tensor_graph` | `125` | `50` (`180`, `2`, `3.97 ms`) | `50` (`177`, `2`, `23.55 ms`) | `0.00%` (fewer nodes) |
| `wide_180` | `sql_analytics_pipeline` | `28` | `16` (`20`, `3`, `0.46 ms`) | `16` (`20`, `3`, `0.45 ms`) | `0.00%` |

Aggregate totals across `tight_50` confirm initial cost `322`, naive cost `310`, and profile-guided cost **`139`** (**`55.16%` lower cost than naive equality saturation** and **`56.83%` below unoptimized IR**). Across all nine benchmark pairs, profile-guided aggregate cost totals **`404`** vs **`577`** for naive (**`-29.98%`**) and `966` unoptimized (**`-58.18%`**). Note the measured compile-time cost of per-rule Bellman-Ford telemetry: on `wide_180` tensor graphs (`180` nodes), `ProfileGuidedScheduler` takes `23.55–25.89 ms` vs `3.97–4.88 ms` for blind round-robin, reflecting repeated re-extraction only when an applied rule mutates the graph.

## Edge Cases & Failure Modes

1. **Zero-Cost Operators Inducing Extraction Cycles:** If an operator cost were allowed to be `<= 0`, an e-class containing a self-referential equivalence cycle (`add(x, const(0)) == x`) could settle on cyclic child pointers during Bellman-Ford extraction. `CostModel.cost_of` rejects any operator cost `< 1` up front, proving strictly decreasing child costs along every extracted subtree path so `extract_best` terminates in an acyclic AST.
2. **All Rules Simultaneously Cooled Down While Global Budget Remains:** If aggressive zero-gain bursts push every eligible rule into future iterations before `max_iters` or `max_rule_apps` expires, restricting strictly to `eligible` could prematurely halt with unused node capacity. Whenever `eligible` is empty, `ProfileGuidedScheduler` wakes `self.rules` deterministically on the next iteration while keeping `cost_drop_total`-sorted ordering intact.
3. **Enabling Structural Rule Masked Behind Larger DAG Prefix:** When an expression has more commutative `add`/`mul` nodes than `batch_limit = 4`, the first pass swaps the four lowest-ID classes only and backs off once. Subsequent wakeup strides (`2, 4, 8`) revisit remaining classes gradually, preventing associative explosions while preserving reachability on larger graphs.
4. **Budget Exhaustion Mid-Rule During Multi-Node Expansions:** Rules like `dist_expand` allocate up to three fresh e-nodes (`ac`, `bc`, `add`). Passing `max_enodes` cleanly into every `add_enode` call aborts partially constructed expansions before creating the parent `union`, guaranteeing `enode_count() <= max_enodes` holds as a hard invariant.
5. **Cross-Run Non-Determinism from Python Set Iteration:** Iterating raw Python `set`s of e-nodes or e-class IDs varies across process hash seeds (`PYTHONHASHSEED`). Sorting `sorted(eg.classes)`, `sorted(nodes, key=_sort_enode_key)`, and taking deterministic smaller-ID union-find roots ensures bit-exact plans, costs, and telemetry histories across executions.

## Verification Summary

All core e-graph invariants, algebraic/relational semantics, strict node/application limits, cooldown throttling, and deterministic reproducibility were verified locally on Python `3.12`:

- `python -B -m unittest discover -s disclosures/dist-data-0005/code -v`: **`Ran 7 tests in 0.013s — OK`**, covering smaller-ID union-find + congruence closure repair, tensor/arithmetic algebraic equivalence across 20 test points within `1e-9`, nested SQL `filter`+`project` fusion row-tuple equality, hard `max_enodes=40` / `max_rule_apps=35` cap enforcement on an associative chain, tight-budget victory over `NaiveRoundRobinScheduler`, exact cross-run bit-level plan & telemetry determinism, and confirmed backoff skipping of zero-gain `add_assoc_lr` while preserving `fused_matmul_bias_relu`.
- `python -B disclosures/dist-data-0005/code/benchmark.py`: verified `0` semantic equivalence failures across all 9 benchmark cells and recorded `55.16%` tight-budget cost improvement (`139` vs `310` naive).
- `tools/safety_and_redact.py`: confirmed zero redaction or policy hits (`[]`).
- `tools/desk.py render`, `tools/desk.py timestamp` (RFC 3161 TSA via `https://freetsa.org/tsr`), `tools/desk.py manifest`, and `tools/desk.py check` validate the PDF, timestamp binding, and SHA-256 checksums before pull-request submission.

## License & AI-Assistance Disclosure

- **Technical Specification and Diagram (`disclosure.md`, `diagrams/architecture.svg`):** Dedicated to the public domain under **CC0 1.0 Universal (`CC0-1.0`)**.
- **Reference Implementation, Benchmark, and Unit Tests (`code/*.py`):** Licensed under the **Apache License, Version 2.0 (`Apache-2.0`)**, including its express patent grant.
- **AI-Assistance Disclosure:** Drafted, implemented, and verified with assistance from **Gemini 4** (`gemini-4-neon`), with all unit assertions, equivalence checks, benchmark latencies, and verification outputs directly measured against the committed code.
