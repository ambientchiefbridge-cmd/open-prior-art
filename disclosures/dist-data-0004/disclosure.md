# Memory-Bounded Streaming Temporal Window Join Using Adaptive Watermark Slack and Spill-Sorted Key-Range Buckets

**Disclosure ID:** `dist-data-0004`  
**Domain Track:** `dist-data`  
**CPC Classifications:** `G06F 16/2453`, `G06F 16/2458`

## Problem Statement & Closest Prior Art

Distributed telemetry pipelines, financial tick correlators, and microservice trace aggregators continuously execute temporal equi-joins between two event streams `L` and `R`: emitting every pair `(l, r)` sharing `l.key == r.key` whose event timestamps satisfy `l.event_ts - w_before <= r.event_ts <= l.event_ts + w_after`. Network congestion, mobile client buffering, and upstream retry queues cause events to arrive heavily out of order relative to wall-clock time, while hot-key traffic bursts concentrate `70%` of arrivals onto a narrow key subset.

Conventional streaming temporal window join engines break down along a rigid three-way operational trade-off:

1. **Fixed Tight Watermark Slack Suffers Silent Data Loss During Delay Bursts:** Choosing a small fixed slack (`2.0 s`) bounds in-memory state nicely during smooth operation, yet drops `> 6%` of incoming events (`24%` missing join matches) whenever upstream transport delays expand into a `10` to `13 s` tail burst.
2. **Fixed Wide Watermark Slack Exhausts Resident Memory:** Hard-coding a conservative `15.0 s` slack preserves completeness during bursts, yet retains every buffered record across quiescent and skewed phases alike (`881` peak buffered records even with periodic expiry, growing unboundedly under traffic spikes without external spill).
3. **Naive Spilling Breaks Exactly-Once Join Semantics:** Offloading in-memory hash partitions to temporary disk files without strict cross-epoch invariants either drops pairs split between RAM and disk or emits duplicate pairs when flushed slices re-probe overlapping runs, while unlinking old disk runs before hot-RAM events flush creates subtle missing-pair bugs.

Published streaming and query-optimization literature explores multimodal video memory compression, streaming dialogue recall, static invariant-specialized operator synthesis, semantic video prefix compression, and quantum join-order heuristics without uniting empirical lateness-quantile adaptive watermark control (`ewma_up` / `ewma_down`), key-range bucket spilling with `O(1)`-RAM two-pointer run merges, and a provable epoch-disjoint hot-vs-spilled invariant guaranteeing zero missed or duplicated accepted pairs. *StreamFlow: Dynamic Memory Flows for Streaming Video Understanding* (2026, http://arxiv.org/abs/2608.10949v1) compresses visual frame caches under fixed token budgets rather than executing exact relational temporal window joins with disk spill-merge equivalence. *Proactive Memory for Ad-Hoc Recall over Streaming Dialogues* (2026, http://arxiv.org/abs/2603.04885v2) targets conversational LLM retrieval buffers rather than out-of-order relational event-time watermarks and sorted key-range runs. *SLIM: Synthesizing Bespoke Streaming Jobs under Guarded Invariants* (2026, http://arxiv.org/abs/2612.09179v2) specializes continuous operator code under pre-declared static arrival invariants rather than dynamically resizing watermark slack from live empirical lateness quantiles and spilling hot-key buckets when RAM caps hit. *FOLIO: Focused Semantic Memory for Streaming Video Understanding* (2026, http://arxiv.org/abs/2607.13298v2) curates semantic video keyframes rather than bounding exact sorted-run relational window joins. *Hype or Heuristic? Quantum Reinforcement Learning for Join Order Optimisation* (2024, http://arxiv.org/abs/2405.07770v1) optimizes multi-table relational join trees statically rather than streaming bounded-RAM out-of-order temporal window joins.

This disclosure specifies and enables **`SpillableTemporalWindowJoin`**, **`AdaptiveWatermarkController`**, and **`_merge_join_sorted_l_r`**, integrating four mechanisms: (1) an empirical `0.98`-quantile lateness tracker over a `256`-sample ring buffer smoothed with asymmetric EWMA gains (`ewma_up = 0.35`, `ewma_down = 0.08`) that expands watermark slack rapidly during delay bursts (`1.33 -> 10.50 s`) and decays cleanly back (`2.30 s`) after recovery; (2) `16` contiguous key-range buckets partitioning hot in-memory slices (`hot_l`, `hot_r`) and immutable sorted on-disk TSV runs (`runs_l`, `runs_r`); (3) an **Epoch-Disjoint Hot-vs-Spilled Invariant** guaranteeing every accepted pair `(l, r)` executes once on arrival (`hot_l x hot_r`) or once on flush/eviction (`new_l x runs_r`, `new_r x runs_l`, never `new_l x new_r`), plus safe disk-run unlinking conditioned on both watermark expiry AND hot opposite-side timestamp clearance; and (4) a streaming two-pointer sliding-window run join consuming `O(1)` extra RAM per disk merge.

## Detailed Technical Architecture

![Memory-Bounded Streaming Temporal Window Join Architecture](diagrams/architecture.svg)

Incoming stream records pass through four deterministic coordination stages from arrival through final flush:

1. **Empirical Lateness-Quantile Watermark (`AdaptiveWatermarkController`):** For each side (`L` and `R`), the controller tracks the maximum observed `event_ts` and logs arrival lateness `max(0, max_side_ts - event_ts)` into a fixed `256`-entry circular buffer. Whenever at least `16` observations accumulate, the controller evaluates the `0.98`-quantile scaled by `1.15` (`q_val`) and updates `current_slack` via asymmetric EWMA: rising sharply with `alpha = 0.35` when `q_val > current_slack`, and decaying conservatively with `alpha = 0.08` when delays subside. The monotonic watermark advances as `W = max(W, min(max_ts_l, max_ts_r) - current_slack)`. Any arriving record strictly older than `W` increments `late_drops` and exits in `O(1)` time.
2. **Key-Range Hot Buckets (`hot_l[b]`, `hot_r[b]`):** Accepted events hash deterministically into `16` ordered key-range buckets (`b = clamp((key * 16) // key_space, 0, 15)`). Upon arrival, each event probes ONLY the matching in-memory hot list on the opposite side (`hot_r[b]` or `hot_l[b]`), appends to its own hot list, and increments `in_mem_records`. Every `64` accepted events, `_reclaim_expired_hot_and_runs()` clears watermark-expired hot and disk state before triggering spills unnecessarily.
3. **Epoch-Disjoint Spill & Merge Engine (`_spill_coldest_bucket`, `_merge_join_sorted_l_r`):** Whenever `in_mem_records` exceeds `max_in_mem_records` (`300`), the engine first attempts watermark reclamation (`_reclaim_expired_hot_and_runs`). If RAM remains above budget, it selects the bucket with maximum hot occupancy (breaking ties toward lower activity), sorts `hot_l[b]` and `hot_r[b]` in place by `(key, event_ts, seq_id)`, and invokes `_join_slice_against_runs`: joining `hot_l[b]` against overlapping `runs_r[b]` and `hot_r[b]` against overlapping `runs_l[b]` via time-range pruning (`[run.min_ts, run.max_ts]`) and a streaming two-pointer sliding window (`deque` over matching key bounds `[l.ts - w_before, l.ts + w_after]`). It deliberately omits joining `hot_l[b]` with `hot_r[b]` because pairs co-resident in hot RAM already matched on arrival. Sorted slices write out to compact TSV run files, freeing hot RAM immediately back below `max_in_mem_records`.
4. **Safe Run Unlinking & Finalization (`finalize`):** Even after `W > run_l.max_ts + w_after` guarantees no future arrival can match `run_l`, an older record `r` currently sitting in `hot_r[b]` might still predate `run_l.max_ts + w_after`. Consequently, `_reclaim_expired_hot_and_runs` unlinks `run_l` only when `min(r.event_ts for r in hot_r[b]) > run_l.max_ts + w_after` (or `hot_r[b]` is empty). Symmetrically, before dropping any expired hot slice `exp_l` from RAM, it probes `exp_l` against overlapping `runs_r[b]`. On stream end, `finalize()` drains all remaining hot slices against disk runs and cleans up the temporary spill directory.

## Algorithms, Data Structures & Operating Parameters

### Epoch-Disjoint Hot/Spill Protocol & Two-Pointer Run Merge

```text
On Event Arrival (ev):
  W = wm.observe(ev.side, ev.event_ts)
  if ev.event_ts < W: late_drops += 1; return
  b = bucket_for(ev.key)
  emit_matches(ev, hot_opposite[b])          # Matches any pair co-resident in RAM once
  hot_own[b].append(ev); in_mem_records += 1
  if accepted_events % 64 == 0: reclaim_expired()
  while in_mem_records > max_in_mem_records:
      reclaim_expired()
      if in_mem_records > max_in_mem_records:
          b* = argmax_b (|hot_l[b]| + |hot_r[b]|, -activity[b])
          sort hot_l[b*], hot_r[b*] by (key, event_ts, seq_id)
          merge_join(hot_l[b*], runs_r[b*])  # Only cross-epoch pairs (hot_L vs old disk R)
          merge_join(runs_l[b*], hot_r[b*])  # Only cross-epoch pairs (old disk L vs hot_R)
          write_sorted_runs(hot_l[b*], hot_r[b*]); clear hot[b*]

Safe Disk-Run Unlinking (Bucket b):
  Unlink run_l iff (W > run_l.max_ts + w_after) AND (hot_r[b] empty OR min_ts(hot_r[b]) > run_l.max_ts + w_after)
  Unlink run_r iff (W > run_r.max_ts + w_before) AND (hot_l[b] empty OR min_ts(hot_l[b]) > run_r.max_ts + w_before)
```

### Operating Parameters (`JoinConfig`)

| Parameter | Reference Value | Streaming / Memory Role | Operating Range |
| --- | --- | --- | --- |
| `w_before_s` / `w_after_s` | `5.0 s` / `5.0 s` | Asymmetric or symmetric inclusive temporal join bounds | `0.5..60.0 s` |
| `max_in_mem_records` | `300` records | Strict hot-buffer ceiling triggering spill-sorted runs | `64..10,000` records |
| `num_buckets` | `16` | Contiguous key-range partition count isolating hot keys | `4..64` buckets |
| `target_quantile` / `slack_margin` | `0.98` / `1.15` | Empirical lateness tail target and safety slack multiplier | `0.90..0.99`, `1.05..1.30` |
| `lateness_window` | `256` events | Bounded circular buffer storing recent per-side arrival lag | `64..1,024` events |
| `ewma_up` / `ewma_down` | `0.35` / `0.08` | Fast burst rise vs smooth recovery watermark smoothing | `0.20..0.50` / `0.03..0.15` |
| `min_slack_s` / `max_slack_s` | `0.5 s` / `35.0 s` | Floor and ceiling clamping adaptive watermark slack | `0.2..60.0 s` |

## Worked Example & Reproducible Benchmarks

The benchmark `code/benchmark.py` constructs a deterministic (`seed = 20261214`) three-phase `12,000`-event stream (`6,000` left and `6,000` right events spanning `[0, 300 s]`, `22,494` true batch join pairs across `200` keys with inclusive `[-5.0, +5.0] s` windows):

- **Phase 1 (`0..100 s`, Mild Jitter):** Uniform arrival delays (`0..1.4 s`) over uniform keys `0..199`.
- **Phase 2 (`100..200 s`, Out-of-Order & Hot-Key Burst):** `45%` of arrivals suffer heavy-tail exponential delays up to `13.5 s`, while `70%` of traffic concentrates on hot keys `0..15`.
- **Phase 3 (`200..300 s`, Recovery):** Delays and key distributions revert to Phase 1 smoothness.

Three join configurations run identically with periodic `64`-event watermark reclamation enabled: `unbounded_fixed_slack_2s` (`allow_spill=False`), `unbounded_fixed_slack_15s` (`allow_spill=False`), and `proposed_adaptive_spill_join` (`max_in_mem_records = 300`, `adaptive_slack=True`, `allow_spill=True`). Executing `python -B benchmark.py` locally completes in `wall_clock_ms = 652.69 ms` with the following exact measured comparison:

| Join Configuration | Late Drops (`%`) | Peak RAM (`records`) | Spill Runs Created / Reclaimed | Emitted Pairs | Duplicate Pairs | Exact Match on Accepted Events | Precision | Recall | F1 Score | Mean Slack P1 / P2 / P3 (`s`) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `unbounded_fixed_slack_2s` | `832` (`6.93%`) | `360` | `0 / 0` | `17,059` | `0` | `True` | `1.0000` | `0.7584` | `0.8626` | `2.00 / 2.00 / 2.00` |
| `unbounded_fixed_slack_15s` | `0` (`0.00%`) | `881` | `0 / 0` | `22,494` | `0` | `True` | `1.0000` | `1.0000` | `1.0000` | `15.00 / 15.00 / 15.00` |
| `proposed_adaptive_spill_join` | `84` (`0.70%`) | `301` | `74 / 74` | `21,966` | `0` | `True` | `1.0000` | `0.9765` | `0.9881` | `1.33 / 10.50 / 2.30` |

Against the wide `15 s` baseline (`881` peak in-memory records), `proposed_adaptive_spill_join` reduces peak RAM by **`65.83%`** down to `301` records—even lower than the tight `2 s` baseline (`360` records)—creating and cleanly reclaiming all `74` temporary sorted spill runs. Simultaneously, empirical quantile watermark expansion (`1.33 -> 10.50 -> 2.30 s`) slashes late drops by `9.9x` (`84` vs `832`, `0.70%` vs `6.93%`), lifting join recall from `0.7584` to **`0.9765`** (`F1 = 0.9881` vs `0.8626`) with `0` duplicate pairs and `100%` exact equivalence against `batch_reference_join` over all accepted events.

## Edge Cases & Failure Modes

1. **Cross-Epoch Missed Joins Before Disk-Run Unlinking:** Even when `W > run_l.max_ts + w_after` ensures future arrivals cannot match `run_l`, an older record `r` currently buffered in `hot_r[b]` could still fall inside `[run_l.min_ts, run_l.max_ts + w_after]`. Conditioning run deletion on `min(r.event_ts for r in hot_r[b]) > run_l.max_ts + w_after` prevents premature unlinking while keeping `accepted_exact_match == True` across `74` disk spills.
2. **Duplicate Pairs When Flushing Left and Right Simultaneously:** If `hot_l[b]` and `hot_r[b]` were joined against each other inside `_spill_coldest_bucket`, every pair co-resident in RAM would emit twice. Keeping arrival-time probing strictly hot-only (`hot_l x hot_r`) and spill-time merging strictly cross-epoch (`new_l x existing_runs_r`, `new_r x existing_runs_l`) enforces `duplicate_pairs == 0`.
3. **Expiring Hot Records While Opposite Runs Remain on Disk:** Dropping a watermark-expired `exp_l` directly from `hot_l[b]` without checking `runs_r[b]` misses valid pairs if the matching right event was previously spilled to disk. `_reclaim_expired_hot_and_runs` joins `exp_l` against overlapping `runs_r[b]` prior to eviction.
4. **Hot-Key Skew Concentration (`70%` Traffic in `keys 0..15`):** Under severe key skew, uniform LRU across keys still hits individual large buckets. Selecting `argmax_b (|hot_l[b]| + |hot_r[b]|, -activity[b])` guarantees RAM stays strictly bounded (`<= 141` or `<= 301` records) even when one key range dominates bursts.
5. **Exact Asymmetric Window Boundaries (`-2.0 s`, `+6.0 s`):** Boundary checks `lo_ts <= r.event_ts <= hi_ts` match `batch_reference_join` inclusively at exact endpoints (`98.0` and `106.0` for `100.0`) while excluding `97.99` and `106.01` even under `max_in_mem_records = 2`.

## Verification Summary

All six deterministic unit tests in `code/test_temporal_window_join.py` passed locally after final edits via `python -B -m unittest discover -s . -p "test_*.py" -v` (`Ran 6 tests in 1.258s`, exit code `0`, `OK`):

- `test_exact_batch_equivalence_under_heavy_spilling`: forces heavy disk spilling (`max_in_mem_records = 64`, `> 5` runs) across `1,000` shuffled events (`late_drops = 0`), proving bit-for-bit equality with `batch_reference_join` and `0` duplicates.
- `test_strict_memory_cap_enforcement_under_skew_burst`: runs a `3,600`-event skewed three-phase burst with `max_in_mem_records = 140`, asserting `peak_in_mem_records <= 141`, `>= 6` spill runs created, and reclaimed runs `> 0`.
- `test_adaptive_watermark_slack_expands_and_recovers`: verifies mean adaptive slack rises by `> 2.5 s` during Phase 2 out-of-order burst and decays by `> 1.0 s` during Phase 3 recovery.
- `test_exact_accepted_event_equivalence_with_late_drops`: verifies `set(out) == batch_reference_join(accepted)` and `0` duplicate pairs when adaptive late drops occur alongside active spilling (`max_in_mem_records = 120`).
- `test_asymmetric_window_and_boundary_inclusivity`: checks asymmetric inclusive boundaries `[-2.0, +6.0] s` under extreme `max_in_mem_records = 2` spilling (`{(1, 2), (1, 3)}` exact match).
- `test_benchmark_determinism_and_dominance`: verifies bit-identical `run_benchmark(seed=20261214)` metrics across back-to-back runs, `accepted_exact_match == True`, `duplicate_pairs == 0`, `peak_in_mem_records <= 601` (`301`), `> 55%` RAM reduction vs wide fixed slack (`65.83%`), and `> 0.10` recall gain over tight fixed slack (`0.9765` vs `0.7584`).

## License & AI-Assistance Disclosure

- **Disclosure Specification and Diagrams (`disclosure.md`, `disclosure.pdf`, `diagrams/*.svg`):** Dedicated to the public domain under **CC0-1.0** (Creative Commons Zero 1.0 Universal; see repository `LICENSE-DISCLOSURES`).
- **Reference Implementation, Benchmark, and Unit Tests (`code/*.py`):** Licensed under **Apache-2.0** (Apache License, Version 2.0, including Section 3 explicit patent license grant; see repository `LICENSE`).
- **AI-Assistance Disclosure:** This defensive prior-art specification, SVG architecture diagram, pure-Python empirical lateness-quantile watermark controller, epoch-disjoint spill-sorted temporal window join engine, reproducible benchmark, and deterministic unit test suite were drafted and machine-verified with AI assistance (`Gemini 4`) under the Open Prior Art Archive (`ambientchiefbridge-cmd`). All synthetic stream benchmarks and unit tests executed locally prior to publication, and the disclosure bundle is bound to an independent RFC 3161 timestamp (`timestamp.tsr`).
