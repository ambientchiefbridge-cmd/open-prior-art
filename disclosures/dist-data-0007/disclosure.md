# Workload-Aware Learned Range-Filter Builder with Bounded False-Positive Drift Guard and Zero-Stall Shadow Rebuild

**Disclosure ID:** `dist-data-0007`  
**Domain Track:** `dist-data`  
**CPC Classifications:** `G06F 16/22`, `G06F 16/245`

## Problem Statement & Closest Prior Art

Log-structured merge-tree (LSM) storage engines place auxiliary per-SSTable filters in RAM to avoid unnecessary disk reads when a query searches for absent keys. Point Bloom filters serve equality lookups cleanly, yet break down on range predicates `[lo, hi]`: enumerating every candidate key inside `[lo, hi]` fails as soon as range width exceeds a small threshold, forcing a conservative return of `True` and an avoidable SSTable read. Fixed-shift prefix Bloom filters reduce range blowup only when both `lo` and `hi` share one aligned block prefix; any query crossing a power-of-two boundary must fall back to reading disk to preserve zero false negatives.

Static learned range filters built from uniform-quantile piecewise-linear cumulative distribution functions (CDFs) solve arbitrary-width lookups in theory, yet fail under skewed key layouts and shifting query workloads for three coupled reasons:

1. **Coarse-Edge Resolution Loss on Heavy-Skewed Keys:** When a dense cluster sits adjacent to a wide empty gap ending at a distant outlier inside a single uniform-quantile segment, linear interpolation stretches a small fixed bit allocation across millions of key values. Any empty range query landing just beyond the dense cluster rounds onto the same bit as the cluster edge, causing sustained false-positive rates above 70%.
2. **Workload Drift Without Bounded Adaptation:** Even if a filter is tuned once at SSTable flush time, read hotspots migrate across key ranges over time. Static filters cannot reallocate segment boundaries toward newly queried empty gaps, while naive continuous retraining causes thrashing on irreducible queries that overlap real keys.
3. **Inline Rebuild Tail-Latency Spikes:** Rebuilding a learned range filter synchronously on the foreground lookup path whenever false positives climb freezes concurrent reads for milliseconds while re-sorting segments and re-populating every key into the bitset.

Published literature explores dynamic range filters, learned Bloom filters for LSM-trees, and value-log resharding without combining key-rank decayed false-positive gap tracking, hybrid piecewise-linear plus single-bit exact empty-gap sentinel segments (`gap_flags`), Page-Hinkley plus sliding-window drift detection, and non-blocking chunked shadow rebuilds guarded by hysteresis validation. *Diva++: Dynamic Range Filtering over Hard Workloads* (OpenAlex, 2026, https://doi.org/10.48550/arxiv.2608.27616) targets dynamic range filtering over hard workloads rather than specifying a monotone hybrid linear-plus-exact-gap-sentinel CDF bitset coupled to a Page-Hinkley drift guard, hysteresis swap gate, and chunked background shadow builder. *Learned LSM-trees: Two Approaches Using Learned Bloom Filters* (OpenAlex, 2025, https://doi.org/10.48550/arxiv.2508.00882) applies learned classifiers to point-lookup Bloom filters rather than zero-false-negative piecewise CDF range pruning with non-blocking shadow swaps. *SharK: Enabling High-Performance Range Queries in Key-Value Store Through Vlog Resharding* (OpenAlex, 2025, https://doi.org/10.1109/access.2025.3638766) improves LSM range-scan locality via value-log resharding rather than in-memory range-emptiness filtering. Two remaining top automated keyword-scan hits—*A Noise-aware Enhancement Method for Underexposed Images* (arXiv, 2019, http://arxiv.org/abs/1904.10961v1) and *Bayesian inference for spatial compositional data with exact zeros using gradient-informed MCMC* (OpenAlex, 2026, https://lup.lub.lu.se/record/c8efc44f-19d0-44d5-a7f8-86360decc257)—concern unrelated image-processing and spatial-statistics problems surfaced by the term "dynamic range" and "exact zeros," confirming low conceptual overlap (`max_overlap_score = 0.0688`).

This disclosure specifies, implements, and benchmarks a pure Python standard-library architecture (`learned_range_filter.py`) that drops overall empty SSTable read false positives from `72.11%` (`StaticCDF`), `68.71%` (`PointBloom`), and `63.10%` (`PrefixBloom`) down to `1.03%` across a three-phase shifting workload at identical bit budget (`49,152` bits, `12 bpk`), while cutting worst-case foreground read latency from `1,986.20 us` (inline blocking rebuild) to `10.20 us`.

## Detailed Technical Architecture

![Drift-Guarded Learned Range Filter with Zero-Stall Shadow Rebuild Architecture](diagrams/architecture.svg)

The controller divides range pruning, drift sensing, and filter reconstruction across four decoupled modules:

1. **Monotone Hybrid CDF Filter (`PiecewiseCDFRangeFilter`):** Keys are stored implicitly in a compact 64-bit word bitset (`array("Q")`) paired with a cumulative word-popcount array (`prefix_ones`, `array("I")`). For any range query `[lo, hi]`, clamping to `[min_key, max_key]` and projecting through `map_key` yields `[b_lo, b_hi]`. Range-emptiness testing inspects at most one masked tail word, one `O(1)` subtraction `prefix_ones[w_hi] - prefix_ones[w_lo + 1]`, and one masked head word, keeping query latency constant regardless of range width. Each segment `[knots[s], knots[s+1]]` carries a 1-bit `gap_flags[s]` marker. Normal segments use integer linear interpolation; pure empty-gap segments (containing zero stored keys strictly inside `(k_lo, k_hi)`) reserve just `2` bit positions so `k_lo -> b_lo`, every interior key `k_lo < k < k_hi -> b_lo + 1` (guaranteed `0`), and `k_hi -> b_hi`.
2. **Key-Rank Decayed Heatmap and Gap Tracker (`WorkloadHeatmap`):** Mapping empty-query false positives into uniform key-value buckets loses precision on 32-bit or 64-bit sparse keyspaces. Instead, `WorkloadHeatmap` maps each query endpoint via `bisect_left(sorted_keys, key)` into `256` key-rank bins with exponential decay `0.996^16` applied every 16 updates. Simultaneously, a bounded dictionary (`max_hot_gaps = 32`) tracks the exact adjacent stored-key bracket `(prev_key, next_key)` containing the midpoint of each failing empty query, allowing hot gap detection regardless of whether the gap is `100` units or `10^8` units wide.
3. **Dual-Criterion Drift Monitor (`DriftMonitor`):** Every confirmed empty query updates a bounded sliding window (`window_size = 256`, `min_samples = 64`) and a Page-Hinkley cumulative excess accumulator `ph_sum = max(0.0, ph_sum + (is_fp - (target_fpr + ph_delta)))`. A rebuild triggers only when `(emp_fpr > target_fpr + fpr_margin OR ph_sum > ph_threshold)`, `queries_since_swap >= cooldown_queries`, and `rebuilds_done < max_rebuilds`.
4. **Incremental Shadow Builder and Hysteresis Gate (`ShadowBuildJob`, `ShadowFilterController`):** On trigger, foreground queries keep reading `active_filter` without locks or rebuild pauses. `ShadowBuildJob` computes hybrid knots and exact-gap allocations once, then populates `sorted_keys` into the candidate bitset in bounded slices (`keys_per_tick = 256`) via `advance_background`, computing `prefix_ones` only after `cursor == N`. Before committing the atomic pointer swap (`active_filter = candidate; generation += 1`), the controller evaluates both `active_filter` and `candidate` against the recent empty-query buffer (`deque(maxlen=256)`). Only candidates improving empirical FPR by at least `min_improvement_margin` replace `active_filter`; rejected candidates are discarded with a `1.4x` cooldown backoff (capped at `4,096` queries).

## Algorithms, Data Structures & Operating Parameters

### Strict Monotonicity and Exact Empty-Gap Sentinel Proof

Let segment `s` cover `[k_lo, k_hi]` and bit range `[b_lo, b_hi]` where `bit_bounds[0] = 0` and `bit_bounds[S] = num_bits - 1`. When `gap_flags[s]` is `True`, construction verifies `bisect_left(sorted_keys, k_hi) - bisect_right(sorted_keys, k_lo) == 0` (zero stored keys strictly between `k_lo` and `k_hi`) and `_allocate_bit_bounds` guarantees `b_hi - b_lo >= 2`. Projection `map_key(k)` evaluates as:

```text
if gap_flags[s] and (b_hi - b_lo) >= 2:
    if k <= k_lo: return b_lo
    if k >= k_hi: return b_hi
    return b_lo + 1
else:
    return clamp(b_lo + ((k - k_lo) * (b_hi - b_lo)) // max(1, k_hi - k_lo), b_lo, b_hi)
```

For all `k1 <= k2` inside one segment, `map_key(k1) <= map_key(k2)` holds in both branches (`b_lo < b_lo + 1 < b_hi` for gap segments; non-negative integer floor division for linear segments). Across segments `s1 < s2`, `map_key(k1) <= bit_bounds[s1+1] <= bit_bounds[s2] <= map_key(k2)`. Therefore any stored key `k` inside `[lo, hi]` forces `map_key(lo) <= map_key(k) <= map_key(hi)` with bit `map_key(k) == 1`, guaranteeing **zero false negatives** unconditionally. Meanwhile, every empty query strictly inside a sealed hot gap `(k_lo, k_hi)` maps `[b_lo + 1, b_lo + 1]`, returning `False` with just `1` empty sentinel bit instead of expending thousands of linear bits across a sparse span.

### Operating Parameters

| Parameter | Default / Benchmark Value | Purpose / Bound |
| --- | --- | --- |
| `num_bits` (`M`) | `49,152` bits (`12 bpk`) | `6,144 B` bitset; identical `M` across all five compared filters |
| `num_segments` (`S`) | `64` | Bounded metadata table; `<= 65` knots plus `8 B` `gap_flags` bitmask |
| `num_buckets` / `max_hot_gaps` | `256` / `32` | Fixed-size key-rank heatmap and bounded gap bracket cache |
| `decay` | `0.996` per update | Applied in batches (`0.996^16` every 16 FPs) to forget stale hotspots |
| `fp_weight` | `0.78` (`0.80` benchmark) | Balances dense-segment resolution against active empty-query heat |
| `target_fpr` / `fpr_margin` | `0.05` / `0.06` (`0.04` / `0.05` bench) | Triggers rebuild when sliding-window FPR exceeds ceiling |
| `ph_delta` / `ph_threshold` | `0.02` / `14.0` | Page-Hinkley accumulator catching gradual sustained drift |
| `cooldown_queries` / `max_rebuilds` | `320` (`300` bench) / `16` | Prevents thrashing; `1.4x` backoff on rejected candidates |
| `keys_per_tick` | `256` | Bounds background construction step (`16` ticks for `4,096` keys) |
| `min_improvement_margin` | `0.015` | Hysteresis gate blocking noisy swaps with marginal gain |

## Worked Example & Reproducible Benchmarks

### Three-Phase Workload Shift Trace

In `benchmark.py`, an SSTable contains `4,096` sorted keys organized into `16` skewed regions (`256` keys per region). Each region packs `255` keys densely within `[base, base + 2,550]` and places one outlier key at `base + 2,000,000`. Under `StaticCDF` (`64` uniform-quantile segments, `~768` bits per `64`-key segment), the segment spanning the outlier covers roughly `2,604` key units per bit, so empty range queries of width `16`, `128`, or `512` landing inside `[base + 2,560, base + 5,500]` collide with the dense cluster edge bit on `71.94%–72.28%` of empty lookups. The workload sends `4,000` queries (10% positive key hits, 90% empty gap queries) to region `2` (Phase 1), shifts abruptly to region `7` (Phase 2), and shifts again to region `13` (Phase 3).

As Phase 1 false positives accumulate, `WorkloadHeatmap` records the exact gap bracket `(base + 2,550, base + 2,000,000)` in `hot_gaps`, `DriftMonitor` trips once past `min_samples`, and `ShadowBuildJob` constructs a replacement filter inserting knots on both endpoints with `gap_flags[s] = True` over `16` background ticks. The hysteresis gate verifies the FPR drop against the `256`-entry recent buffer and performs an atomic swap. Phase 2 and Phase 3 repeat the cycle cleanly, yielding `3` triggers and `3` accepted swaps across `12,000` queries.

### Measured Benchmark Comparison (`benchmark.py`, Seed `20261220`)

Running `python -B disclosures/dist-data-0007/code/benchmark.py` (`N_keys=4,096`, `M_bits=49,152`, `12,000` queries) measures exact false negatives, phase-by-phase empty-query FPR, empty reads pruned, foreground latency percentiles (`p50`, `p99`, `max`), rebuild/swap counts, and resident memory bytes:

| Architecture | FN | Phase 1 FPR | Phase 2 FPR | Phase 3 FPR | Overall FPR | Empty Reads Pruned | `p50` (us) | `p99` (us) | `max` (us) | Rebuilds / Swaps | Memory (B) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `PointBloom` (`max_enum=64`) | `0` | `69.19%` | `68.69%` | `68.25%` | `68.71%` | `31.29%` | `0.10` | `20.70` | `201.30` | `0/0` | `6,144` |
| `PrefixBloom` (`shift=12`) | `0` | `83.44%` | `5.86%` | `100.00%` | `63.10%` | `36.90%` | `2.20` | `2.70` | `9.80` | `0/0` | `6,144` |
| `StaticCDF` (uniform quantile) | `0` | `71.94%` | `72.28%` | `72.11%` | `72.11%` | `27.89%` | `0.60` | `0.90` | `1,020.30` | `0/0` | `10,008` |
| `BlockingAdaptiveCDF` (inline) | `0` | `1.22%` | `0.42%` | `0.42%` | `0.69%` | `99.31%` | `1.40` | `1.70` | `1,986.20` | `3/3` | `9,996` |
| `DriftShadowCDF` (proposed) | `0` | `1.53%` | `0.78%` | `0.78%` | `1.03%` | `98.97%` | `0.60` | `1.00` | `10.20` | `3/3` | `9,996` |

Relative to `StaticCDF` at identical bitset budget `M = 49,152` bits (`6,144 B` raw bitset), `DriftShadowCDF` reduces overall FPR by **`70.0x`** (`72.11%` to `1.03%`) and raises empty-SSTable read pruning from `27.89%` to `98.97%`. Relative to inline `BlockingAdaptiveCDF`, `DriftShadowCDF` accepts a tiny `0.34`-percentage-point transient FPR cost while the shadow job completes over `16` ticks (`1.03%` vs `0.69%`), in exchange for lowering worst-case foreground read latency by **`194.7x`** (`1,986.20 us` to `10.20 us`) and cutting median latency from `1.40 us` to `0.60 us`. Resident memory accounts transparently for the `3,076 B` cumulative word-popcount array and `~776 B` segment metadata alongside the `6,144 B` bitset (`9,996 B` total versus `6,144 B` for Bloom baselines). Note that `PrefixBloom` exhibits wide phase variance (`5.86%` in Phase 2 versus `100.00%` in Phase 3) strictly because aligned `4,096`-wide blocks happened not to straddle keys in Phase 2 while overlapping the Phase 3 gap boundary.

## Edge Cases & Failure Modes

1. **Irreducible False-Positive Loops (Queries Overlapping Real Keys or Tiny Gaps):** If incoming queries repeatedly hit ranges close to real stored keys where no reallocation of `M` bits or `S` knots can reduce FPR, an unguarded controller would rebuild continuously. Enforcing `min_improvement_margin`, `1.4x` cooldown backoff on rejected swaps, and hard cap `max_rebuilds` bounds worst-case background CPU cost cleanly.
2. **Simultaneous Shift Beyond `S // 2` Hot Gaps:** Because `hot_mid_knots` keeps at most `max_knots // 4` gap pairs (`16` brackets when `S = 64`), an adversary spraying uniform queries across hundreds of distinct gaps cannot evict linear quantile coverage completely; `WorkloadHeatmap` naturally concentrates brackets on the highest decayed-density gaps, degrading gracefully toward `StaticCDF` rather than losing zero-FN soundness.
3. **Degenerate Key Sets (Empty, Single-Key, Duplicates, Tiny Bit Budgets):** Empty SSTables set `empty=True` and return `False` for all ranges. Single-key and all-duplicate SSTables map exclusively to bit `0` and reject ranges outside `[k, k]`. When `num_bits < len(sorted_keys)`, `_allocate_bit_bounds` clamps `min_bits_per_seg` safely so `map_key` stays in `[0, num_bits - 1]` with zero false negatives.
4. **Inverted Query Ranges (`lo > hi`):** `may_contain_range` checks `lo > hi` before key clamping and returns `False` immediately, matching empty-set semantics.
5. **Memory Overhead During Concurrent Shadow Build:** While `ShadowBuildJob` runs for `16` ticks, both `active_filter` and `candidate` reside transiently in RAM (`~20 KB` combined for `4,096` keys at `12 bpk`). Once the validation gate accepts or rejects `candidate`, the unused filter is dereferenced immediately.

## Verification Summary

All zero-false-negative invariants, monotonicity guarantees, drift-triggered adaptation, incremental non-blocking shadow swapping, hysteresis rejection, baseline dominance, and degenerate edge cases were verified locally on Python (`3.14.3`, targeting Python `3.12+` standard library with zero external dependencies):

- `python -B -m unittest discover -s disclosures/dist-data-0007/code -v`: **`Ran 7 tests in 0.025s — OK`**, covering exhaustive point/range + `3,000` random queries (`0` false negatives), strict monotonicity across all keys and knot boundaries, drift-triggered rebuild lowering post-shift FPR below `StaticCDF`, incremental `ShadowBuildJob` progress across ticks before atomic generation bump, hysteresis rejection + cooldown backoff on irreducible overlapping queries, strict FPR improvement over `PointBloom`, `PrefixBloom`, and `StaticCDF` with `0` FNs, and empty/single/duplicate/small-budget/inverted-range edge cases.
- `python -B disclosures/dist-data-0007/code/benchmark.py`: verified `0` false negatives across all `5` architectures and `12,000` queries, confirming `70.0x` lower overall FPR vs `StaticCDF` (`1.03%` vs `72.11%`) and `194.7x` lower max read latency vs `BlockingAdaptiveCDF` (`10.20 us` vs `1,986.20 us`).
- `tools/safety_and_redact.py`: checked for zero confidentiality, credential, or dual-use pattern hits.
- `tools/desk.py render`, `tools/desk.py timestamp` (RFC 3161 TSA), `tools/desk.py manifest`, and `tools/desk.py check` validate multi-page PDF integrity, cryptographic timestamp binding, and SHA-256 manifest checksums before PR merge.

## License & AI-Assistance Disclosure

- **Technical Specification and Diagram (`disclosure.md`, `diagrams/architecture.svg`):** Dedicated to the public domain under **CC0 1.0 Universal (`CC0-1.0`)**.
- **Reference Implementation, Benchmark, and Unit Tests (`code/*.py`):** Licensed under the **Apache License, Version 2.0 (`Apache-2.0`)**, including its express patent grant.
- **AI-Assistance Disclosure:** Drafted, implemented, and verified with assistance from **Gemini 4** (`gemini-4-neon`), with all unit tests, benchmark timings, prior-art citations, and verification checks executed and measured deterministically against the committed files.
