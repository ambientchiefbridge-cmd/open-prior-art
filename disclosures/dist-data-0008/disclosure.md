# Consistent-Hashing Partition Rebalancer with Bounded-Load Virtual-Node Migration Quotas and Tail-Latency Hysteresis

**Disclosure ID:** `dist-data-0008`  
**Domain Track:** `dist-data`  
**CPC Classifications:** `G06F 9/50`, `H04L 67/1008`

## Problem Statement & Closest Prior Art

Distributed key-value caches, sharded object stores, and stateful routing layers map keys across storage nodes using consistent hashing so topology changes move only a fraction of partitions. Two operational hazards degrade naive rebalancing during live traffic:

1. **Unbounded Churn Bursts During Joins and Drains:** When two nodes join or one node drains under standard Ketama hashing or unconstrained bounded-load hashing, every affected virtual node migrates in a single epoch. On our 40-epoch benchmark (`12,000` keys, `512` virtual nodes, `cluster_byte_budget_mb = 240.0`, `node_bw_cap_mb = 96.0`), `ketama_standard` pushes `347.33 MB` cluster-wide (`177.51 MB` on one node) and drives simulated p99 latency to `117.14 ms` (`3` budget-exceedance epochs). `unconstrained_bounded_load` moves `367.89 MB` (`196.21 MB` on one node) and drives p99 latency to `138.74 ms` (`3` exceedance epochs).
2. **Ping-Pong Key Thrashing Under Transient Hotspots:** Re-evaluating bounded-load placement on every epoch causes a brief single-epoch traffic spike to evict hot partitions away from an incumbent node and then pull them straight back once traffic normalizes. In our benchmark, a single-epoch `1.48x` hot-key wobble on `node-00` causes `unconstrained_bounded_load` to churn `574` unnecessary keys across epochs `23` and `24`.

The automated multi-source prior-art scan (`prior_art_report.json`, scanned `2026-12-23T08:27:12Z`) screened `20` unique indexed references across OpenAlex and arXiv (`source_status.openalex = "ok"`, `source_status.arxiv = "ok"`, `source_status.uspto_patentsview = "skipped_no_api_key"`). It returned `novelty_verdict = "NOVEL_DELTA_CONFIRMED"` with `max_overlap_score = 0.076` (duplicate threshold `0.75`). None of the five closest retrieved references couples bounded-load HRW target planning to a dual-threshold skew hysteresis gate validated above `1 + load_epsilon`, an EWMA tail-latency backpressure latch, and a two-tier executor enforcing hard per-epoch cluster byte, shared node ingress/egress byte, and virtual-node count quotas:

- *Local Rendezvous Hashing: Bounded Loads and Minimal Churn via Cache-Local Candidates* (arXiv, 2025, http://arxiv.org/abs/2512.23434v1, overlap `0.076`) restricts Highest Random Weight candidate probing to a cache-local ring window for lookup speed and load bounds without gating partition migration through per-epoch transfer quotas, dual-threshold skew hysteresis, or EWMA tail-latency backpressure.
- *Benchmarking Hashing Algorithms for Load Balancing in a Distributed Database Environment* (arXiv, 2022, http://arxiv.org/abs/2211.00741v1, overlap `0.0471`) compares steady-state placement metrics of consistent-hashing variants without implementing a stateful closed-loop migration executor or tail-latency pause latch.
- *COLE+: Towards Practical Column-based Learned Storage for Blockchain Systems* (arXiv, 2026, http://arxiv.org/abs/2603.00509v1, overlap `0.0431`) optimizes columnar authenticated storage layouts rather than consistent-hashing shard rebalancing under bandwidth and p99 ceilings.
- *Episod: KV-Cache Affinity Routing for Distributed Multi-Turn LLM Serving* (arXiv, 2026, http://arxiv.org/abs/2612.22988v1, overlap `0.0394`) routes multi-turn prompts for prefix-cache affinity across inference workers rather than scheduling atomic stateful partition migrations with shared node ingress/egress byte ceilings and skew hysteresis.
- *DxHash: A Scalable Consistent Hash Based on the Pseudo-Random Sequence* (arXiv, 2021, http://arxiv.org/abs/2107.07930v2, overlap `0.0348`) reduces memory footprint and lookup latency via pseudo-random probe sequences without rate-limiting physical byte movement or pausing optional rebalancing during p99 tail-latency spikes.

This disclosure specifies, implements, and benchmarks a pure Python standard-library rebalancer (`bounded_ring_rebalancer.py`). Across identical node joins, a `2.0x` traffic burst concurrent with a node drain, a transient hotspot wobble, and a second drain, `quota_hysteresis_rebalancer` records `0` budget-exceedance epochs, caps peak cluster migration at `68.41 MB` (`-81.4%` vs `unconstrained_bounded_load`, `-80.3%` vs `ketama_standard`), caps peak single-node migration at `64.04 MB`, lowers peak p99 latency to `39.29 ms` (`-71.7%` vs `unconstrained_bounded_load`, `-66.5%` vs `ketama_standard`), absorbs the transient wobble with `0` unnecessary key moves, and maintains `1.1184` final steady skew (`12,000 / 12,000` keys conserved every epoch).

## Detailed Technical Architecture

![Consistent-Hashing Partition Rebalancer Architecture](diagrams/architecture.svg)

The controller splits placement computation from physical migration execution across four deterministic stages inside `bounded_ring_rebalancer.py`:

1. **Fixed-Slot Hash Ring and Target Planner (`build_vnode_ring`, `compute_target_owners`):** The keyspace partitions statically into `num_vnodes = 512` evenly spaced slots across `[0, 2^64)`. Keys map to slots via `bisect_right` in `O(log M)` time and resolve to physical nodes in `O(1)`. Target ownership computes bounded-load Highest Random Weight (HRW) assignments over active non-draining nodes with per-node capacity `C_target = (1 + load_epsilon) * mean_load`.
2. **Dual-Threshold Skew Hysteresis State Machine (`HysteresisGate`):** Separates mandatory topology transitions from optional load balancing. Node drains (`draining_vnodes > 0`) and newly joined empty nodes (`has_empty_active_node`) open `REBALANCING` immediately. Pure load skew opens `REBALANCING` only after `skew_ratio > skew_high` (`1.24`) persists for `hysteresis_hold_epochs = 2` consecutive epochs, and closes back to `STEADY` only when zero draining virtual nodes remain and `skew_ratio <= skew_low` (`1.14`). Enforcing `1.0 + load_epsilon < skew_low < skew_high` prevents the controller from getting stuck permanently in `REBALANCING` after bounded-load convergence.
3. **EWMA Tail-Latency Backpressure Latch (`observe_p99`, `plan_budgets`):** Tracks smoothed worst-node p99 latency (`ewma_alpha = 0.35`). Below `p99_soft_ms = 28.0 ms`, full migration budgets apply. Between `28.0 ms` and `p99_hard_ms = 45.0 ms`, cluster bytes, per-node bytes, and virtual-node count scale down linearly (with floors of `15%`, `35%`, and `1` virtual node). At or above `45.0 ms`, `latency_paused` latches `True`, halting optional balancing while allowing at most `1` emergency drain virtual node per epoch until smoothed p99 drops to `p99_resume_ms = 34.0 ms`.
4. **Two-Tier Quota-Bounded Executor (`_execute_bounded_moves`):** Ranks candidate `(vnode_id, src, dst)` moves into Tier 1 (draining-node evacuations sorted by `load / size_mb`) and Tier 2 (load-relief transfers sorted by `(src_excess + dst_deficit + 0.05 * load) / size_mb`). Each move must fit inside remaining cluster byte budget, shared source and destination `node_bw_cap_mb` (ingress plus egress), and `vnode_quota_per_epoch`. Tier 1 retries with `allow_soft_overflow = True` if strict target load caps would block evacuation, preventing drain deadlock.

## Algorithms, Data Structures & Operating Parameters

### Budget-Scaling and Hysteresis Control Law

At epoch `t` with observed `skew_ratio`, `draining_vnodes`, and smoothed latency `L = smoothed_p99_ms`:

```text
if draining_vnodes > 0 or has_empty_active_node:
    mode = REBALANCING; high_skew_streak = 0
elif mode == STEADY:
    high_skew_streak = high_skew_streak + 1 if skew_ratio > skew_high else 0
    if high_skew_streak >= hysteresis_hold_epochs: mode = REBALANCING
elif skew_ratio <= skew_low:
    mode = STEADY; high_skew_streak = 0

if latency_paused and L <= p99_resume_ms: latency_paused = False
elif not latency_paused and L >= p99_hard_ms: latency_paused = True

if mode == STEADY and draining_vnodes == 0:
    return (0 MB, 0 MB, 0 vnodes)
if latency_paused:
    return (min(B_c, B_n), B_n, 1) if draining_vnodes > 0 else (0 MB, 0 MB, 0)
if L > p99_soft_ms:
    scale = max(0.15, (p99_hard_ms - L) / (p99_hard_ms - p99_soft_ms))
    return (B_c * scale, B_n * max(0.35, scale), max(1, floor(Q_v * scale)))
return (B_c, B_n, Q_v)
```

Notice the structural distinction between cluster byte budget `B_c`, shared node bandwidth cap `B_n`, and virtual-node count cap `Q_v`. Counting ingress and egress jointly against `B_n` ensures a newly joined node receiving partitions and a draining node shedding partitions each stay strictly within NIC and disk saturation ceilings.

### Convex Serving and Migration Tail-Latency Model

To compare policies deterministically without network hardware variance, `_compute_cluster_p99` evaluates each participating node `u` as:

```text
util(u)      = load_qps(u) / node_capacity_qps
mig_ratio(u) = node_mig_mb(u) / node_bw_cap_mb
p99(u)       = base_p99_ms + load_latency_coeff * util(u)^2 + mig_latency_coeff * mig_ratio(u)^2
cluster_p99  = max_u p99(u)
```

Because migration I/O enters quadratically relative to `node_bw_cap_mb`, dumping `196 MB` onto one node in a single epoch generates an acute latency cliff, whereas pacing transfers below `96 MB/node/epoch` preserves headroom for live reads and writes.

### Operating Parameters

| Parameter | Default Value | Role / Constraint |
| --- | --- | --- |
| `num_vnodes` | `512` (`>= 16`) | Fixed canonical ring slots across `[0, 2^64)` |
| `ketama_vnodes_per_node` | `64` (`>= 4`) | Virtual ring points per node for Ketama baseline |
| `load_epsilon` | `0.12` (`(0, 1.0]`) | Bounded-load multiplier `(1 + eps) * mean_load` |
| `cluster_byte_budget_mb` | `240.0` (`> 0`) | Hard cluster-wide migration cap per epoch |
| `node_bw_cap_mb` | `96.0` (`> 0`) | Hard shared ingress + egress cap per node per epoch |
| `vnode_quota_per_epoch` | `16` (`>= 1`) | Hard virtual-node migration count cap per epoch |
| `skew_low` / `skew_high` | `1.14` / `1.24` | Must satisfy `1.0 + load_epsilon < skew_low < skew_high` |
| `hysteresis_hold_epochs` | `2` (`>= 1`) | Consecutive high-skew epochs before optional rebalance |
| `p99_soft_ms` / `p99_resume_ms` / `p99_hard_ms` | `28.0` / `34.0` / `45.0` | Linear throttle band and pause/resume hysteresis latch |
| `ewma_alpha` | `0.35` (`(0, 1.0]`) | Smoothing weight for observed cluster p99 latency |
| `base_p99_ms` / `load_coeff` / `mig_coeff` | `10.0` / `18.0` / `30.0` | Tail-latency contention model coefficients |
| `node_capacity_qps` | `1200.0` (`> 0`) | Per-node serving throughput denominator |

## Worked Example & Reproducible Benchmarks

Running `python -B disclosures/dist-data-0008/code/benchmark.py` (`seed = 20261223`, `12,000` keys, `512` virtual nodes, `8` initial nodes) drives all three policies across an identical 40-epoch schedule: steady baseline (`0-7`), join `node-08` and `node-09` (`8`), settle (`9-13`), `2.0x` traffic burst (`14-18`) with `node-02` drain starting at epoch `15`, recovery (`19-22`), single-epoch `1.48x` hot-key wobble on `node-00` (`23`) and recovery (`24`), steady mid-phase (`25-27`), `node-05` drain (`28`), settle (`29-34`), and final steady window (`35-39`).

| Policy | VNodes Moved | Keys Moved | Total MB | Peak Epoch MB | Peak Node MB | Exceed. Epochs | Peak p99 (ms) | Mean Burst p99 (ms) | Wobble Keys | Final Max Skew | Drain Lags (`n02` / `n05`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `ketama_standard` | `190` | `4,468` | `668.54` | `347.33` | `177.51` | `3` | `117.14` | `49.27` | `0` | `1.1751` | `0` / `0` |
| `unconstrained_bounded_load` | `239` | `5,670` | `849.93` | `367.89` | `196.21` | `3` | `138.74` | `57.76` | `574` | `1.1175` | `0` / `0` |
| `quota_hysteresis_rebalancer` | `210` | `4,934` | `737.45` | `68.41` | `64.04` | `0` | `39.29` | `37.78` | `0` | `1.1184` | `4` / `2` |

All three policies preserve exact key conservation (`12,000` keys stored every epoch). Relative to `unconstrained_bounded_load`, `quota_hysteresis_rebalancer` cuts total moved keys by `13.0%` (`4,934` vs `5,670`), total moved bytes by `13.2%` (`737.45 MB` vs `849.93 MB`), peak single-epoch migration by `81.4%` (`68.41 MB` vs `367.89 MB`), peak per-node migration by `67.4%` (`64.04 MB` vs `196.21 MB`), peak p99 latency by `71.7%` (`39.29 ms` vs `138.74 ms`), and mean burst p99 latency by `34.6%` (`37.78 ms` vs `57.76 ms`), while matching bounded-load final skew (`1.1184` vs `1.1175`).

The epoch trace around the wobble confirms hysteresis behavior: `node-02` finishes evacuating at epoch `19` (`skew = 1.1181`), the controller exits `REBALANCING` to `STEADY` at epoch `20`, absorbs the `1.3324` skew spike at epoch `23` with `0` moves (`high_skew_streak = 1 < 2`), and remains cleanly in `STEADY` at epoch `24` (`skew = 1.1181`). During the `2.0x` burst (`epochs 14-18`), linear latency scaling throttles virtual-node quotas from `16` down to `9-13` moves per epoch (`p99 = 35.69..39.29 ms`), still completing `node-02` evacuation in `4` epochs (and `node-05` in `2` epochs under normal traffic).

## Edge Cases & Failure Modes

1. **Misconfigured Hysteresis Exit Threshold:** Setting `skew_low <= 1.0 + load_epsilon` causes the state machine to remain latched in `REBALANCING` forever after convergence (an issue caught directly by our early prototype test when `skew_low = 1.08` sat below converged skew `1.1181` under `load_epsilon = 0.12`). `RebalancerConfig.__post_init__` rejects any configuration violating `1.0 + load_epsilon < skew_low < skew_high`.
2. **Last-Node Drain Rejection:** Attempting to drain the sole remaining active node raises `ValueError` before mutating ownership, preventing orphaned keys.
3. **Single-Node Placement:** With one active node (`solo-0`), `compute_target_owners` assigns all virtual nodes cleanly to that node without division-by-zero or capacity loops.
4. **Drain Deadlock Under Tight Load Caps:** If every active node sits near `(1 + load_epsilon) * mean_load` while a draining node still holds partitions, Tier 1 falls back to `allow_soft_overflow = True` and chooses the least-loaded feasible node within `node_bw_cap_mb` so evacuation finishes cleanly.
5. **Latency Pause Latch Hysteresis:** When `smoothed_p99_ms >= 45.0 ms`, `latency_paused` latches `True`, blocking optional rebalancing completely (`0` bytes, `0` moves) while allowing at most `1` emergency drain virtual node. It remains latched at `38.0 ms` and clears only once latency falls to `<= 34.0 ms`, avoiding rapid pause/resume oscillation.
6. **Trade-Off Against Instantaneous Drain:** Pacing evacuation across `2-4` epochs keeps live traffic below `40 ms` p99, yet assumes a departing node stays reachable during graceful drain. Sudden hardware crashes still require replica promotion outside the rebalancer loop.

## Verification Summary

All tests and benchmarks ran locally on Python `3.14.3` using only the Python `3.12+` standard library:

- `python -B -m unittest discover -s disclosures/dist-data-0008/code -p "test_*.py" -v`: **`Ran 6 tests in 0.888s -- OK`**, covering:
  - `test_exact_key_conservation_and_determinism_under_churn` (repeatability and `12,000`-key conservation across all 40 epochs)
  - `test_hard_per_epoch_cluster_node_and_vnode_quotas_never_exceeded` (`cluster_mig_mb <= 240.0`, `max_node_mig_mb <= 96.0`, `vnodes_moved <= 16` every epoch)
  - `test_skew_hysteresis_ignores_transient_wobble_and_latency_backpressure_throttles` (2-epoch entry hold, `1.14-1.24` band retention, `45/34 ms` pause latch, `1`-vnode emergency drain)
  - `test_draining_node_evacuates_completely_under_burst_without_reassignment` (`node-02` and `node-05` complete evacuation, `0` remaining draining vnodes)
  - `test_proposed_rebalancer_beats_ketama_and_unconstrained_bounded_load` (`0` exceedances, lower peak p99 than both baselines, lower final skew than Ketama, `0` wobble keys vs `574`)
  - `test_edge_cases_single_node_last_node_drain_and_param_validation` (single node, last-node drain `ValueError`, hysteresis and latency bound validation)
- `python -B disclosures/dist-data-0008/code/benchmark.py`: verified `0` budget-exceedance epochs, `68.41 MB` peak epoch migration (`-81.4%` vs unconstrained bounded-load), `64.04 MB` peak node migration, `39.29 ms` peak p99 (`-71.7%` vs unconstrained), `0` wobble keys moved (`-100%` vs `574`), and `1.1184` final steady skew.
- `tools/verify_disclosure.py` (`Gate A`, `Gate B`, `Gate C`): executes isolated unittest checks, validates `prior_art_report.json` (`NOVEL_DELTA_CONFIRMED`), SVG sanitization, safety/confidentiality scans, multi-page PDF integrity, RFC 3161 `.tsr` digest binding, and exact SHA-256 entries in `manifest.json`.

## License & AI-Assistance Disclosure

- **Technical Specification and Diagram (`disclosure.md`, `diagrams/architecture.svg`):** Dedicated to the public domain under **CC0 1.0 Universal (`CC0-1.0`)**.
- **Reference Implementation, Benchmark, and Unit Tests (`code/*.py`):** Licensed under the **Apache License, Version 2.0 (`Apache-2.0`)**, including its express patent license grant.
- **AI-Assistance Disclosure:** Drafted, implemented, and verified with assistance from **Gemini 4** (`gemini-4-neon`). Every unit test, synthetic benchmark figure, and cited reference URL was executed and verified locally against the committed bundle files prior to publication.
