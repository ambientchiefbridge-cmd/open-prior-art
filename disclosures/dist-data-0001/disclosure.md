# Causal-Barrier Delta-State CRDT Compactor with Bounded Tombstone Garbage Collection and Epoch-Watermarked Anti-Entropy

**Disclosure ID:** `dist-data-0001`  
**Domain Track:** `dist-data`  
**CPC Classifications:** `G06F 16/27`, `G06F 16/23`, `H04L 67/1095`

## Problem Statement & Closest Prior Art

Geo-replicated key-value stores built on conflict-free replicated data types (CRDTs) achieve high write availability under partitions, yet delete-heavy workloads cause unbounded memory growth. To preserve causality when add and delete operations reorder across asynchronous networks, observed-remove maps retain metadata tombstones and causal histories for deleted keys. Without safe reclamation, tombstones accumulate indefinitely, slowing state synchronization and inflating heap consumption. Conversely, naive TTL-based tombstone purging creates a severe correctness hazard: if a partitioned replica reconnects after healthy nodes purge a deletion record, replayed pre-purge write deltas can silently resurrect deleted keys.

Prior approaches mitigate parts of this tradeoff without closing the partition-eviction and stale-delta gap. *Merkle Search Trees: Efficient State-Based CRDTs in Open Networks* (2019, https://inria.hal.science/hal-02303490) compresses state-based synchronization trees for open networks, while *ACC: Cloud-Assisted Database Synchronization for End-to-Cloud Mobile Collaboration under Intermittent Connectivity* (2026, https://doi.org/10.1007/s41019-026-00377-3) coordinates intermittent mobile updates through cloud intermediaries. Neither pairs dotted version-vector causal barriers with lease-bounded member eviction and epoch-watermarked anti-entropy fencing so replicas can purge stable tombstones while preserving concurrent post-barrier writes from rejoining nodes. Mathematical perturbation work such as *Criterion for robustness of global asymptotic stability to perturbations of linear time-varying systems* (2019, http://arxiv.org/abs/1903.00873v2) addresses continuous linear control stability rather than discrete replicated state convergence.

This disclosure specifies and enables a deterministic CRDT compactor combining four coupled mechanisms: (1) an add-wins observed-remove map (`AWOR-Map`) backed by a compact dotted causal context (`vv + cloud`) that folds contiguous dots in place; (2) a cluster stability watermark `W` computed from per-peer version vectors with bounded grace-window eviction when a stalled replica forces tombstone counts above `max_tombstones`; (3) monotonic causal barrier (`barrier_vv`) and `compaction_epoch` advancement that reclaims stable tombstones and prunes covered delta logs; and (4) an epoch-watermarked anti-entropy guard and snapshot resync handshake that rejects stale pre-barrier zombie deltas while retaining concurrent post-barrier local writes made during partitions.

## Detailed Technical Architecture

![Causal-Barrier Delta-State CRDT Compactor and Epoch-Watermarked Anti-Entropy Architecture](diagrams/architecture.svg)

Each replica operates an autonomous `CausalBarrierReplica` instance coordinating four internal subsystems:

1. **Compact Dotted Causal Context (`CausalContext`):** Causal knowledge is split into a contiguous dense vector `vv` (`actor -> max_contiguous_seq`) and a sparse out-of-order set `cloud` (`{(actor, seq)}`). Whenever `add()`, `advance_floor()`, or `merge()` executes, `compact()` sorts pending dots per actor and promotes any dot matching `vv[actor] + 1` into `vv`, keeping memory linear in replica count under normal delivery while tolerating arbitrary message reordering.
2. **Dotted AWOR-Map and Tombstone Tracker (`entries`, `tombstones`, `delta_log`):** Every `put(key, value)` generates a fresh unique dot `(replica_id, next_seq)`, removes the live dots previously held under `key`, stores `{dot: value}`, removes any prior tombstone on `key`, and appends a compact `DeltaPayload` to `delta_log`. Every `delete(key)` allocates a deletion dot, clears observed live dots for `key`, and records a `TombstoneRecord(key, delete_dot, tracked_dots)` combining `delete_dot` with the cleared dots. When `entries[key]` becomes non-empty through a concurrent remote `put`, the live add wins and `tombstones[key]` is cleared deterministically; when multiple concurrent deletes target the same key, their `TombstoneRecord` objects merge via set union over `tracked_dots` and maximal `(seq, actor_id)` selection.
3. **Causal Stability Watermark & Lease Eviction Compactor (`run_compaction`):** Each replica tracks `peer_vv[member]` and `last_seen_tick[member]` across `active_members`. The stability watermark `W[s]` takes the minimum observed contiguous sequence number for actor `s` across all active replicas, bounded above by the local replica's own `ctx.vv[s]`. Under normal connectivity, `barrier_vv` advances to `W` directly. If a partitioned member stalls past `eviction_grace_ticks` while `len(tombstones) > max_tombstones`, `run_compaction` moves the stalled peer into `evicted_members`, increments `compaction_epoch`, recomputes `W` over healthy members, advances `barrier_vv`, purges every tombstone whose `tracked_dots` all lie at or below `barrier_vv`, and prunes `delta_log` payloads covered by `barrier_vv`.
4. **Epoch-Watermarked Anti-Entropy Guard & Snapshot Resync (`apply_delta`, `export_snapshot`, `install_snapshot`, `sync_from_peer`):** Before mutating local state, `apply_delta` checks whether the sender belongs to `evicted_members` or whether a delta from an older `sender_epoch < compaction_epoch` carries pre-barrier dots (`seq <= barrier_vv[actor]`) without dominating `barrier_vv`. Matching zombie deltas are rejected with `MergeOutcome(status="RESYNC_REQUIRED")`. To rejoin safely, the lagging replica pulls a `ResyncSnapshot` from any healthy peer and runs `install_snapshot()`. That procedure discards local pre-barrier dots absent from the authoritative snapshot (eliminating deleted-key resurrection), preserves any local post-barrier concurrent writes (`seq > snapshot.barrier_vv[actor]`), adopts `snapshot.barrier_vv` and `compaction_epoch`, and returns a `resync_certified` delta that restores membership across healthy peers.

## Algorithms, Data Structures & Operating Parameters

### Join-Semilattice Merge and Barrier Fencing

For each affected key `k` during `apply_delta(delta)`, live dot sets `L = local.entries[k]` and `R = delta.deltas_entries[k]` combine according to the dotted observed-remove join:

```text
merged(k) = { (d, v) in L : d in R or not delta.delta_ctx.contains(d) }
         U  { (d, v) in R : d in L or not local.ctx.contains(d) }
```

This expression is associative, commutative, and idempotent regardless of message order or duplicates. When `merged(k)` is empty, any matching `TombstoneRecord` from `delta.tombstones[k]` is merged via union of `tracked_dots` and discarded immediately if `tombstone.is_stable_under(barrier_vv)` holds (`all(seq <= barrier_vv[actor] for actor, seq in tracked_dots)`). Because `local.ctx.vv` always dominates `local.barrier_vv`, any pre-barrier dot arriving later in a delayed un-evicted packet is already covered by `local.ctx.contains(d)` and cannot re-enter `entries[k]`.

### Snapshot Resync With Post-Barrier Write Preservation

Let `S` denote an exported `ResyncSnapshot` from a healthy peer carrying `S.barrier_vv`, `S.ctx`, `S.entries`, and `S.compaction_epoch`. A rejoining replica `r` partitions its local `r.entries` into pre-barrier dots (`seq <= S.barrier_vv[actor]`) and concurrent post-barrier dots (`not S.ctx.contains(dot)` and `seq > S.barrier_vv[actor]`). Pre-barrier dots absent from `S.entries` were deleted and compacted behind the barrier and are dropped permanently. Surviving post-barrier dots merge with `S.entries` and are broadcast in a `DeltaPayload(is_resync_certified=True)` carrying `sender_epoch = S.compaction_epoch`. Receiving healthy peers verify that no unmerged entry dot lies below their own `barrier_vv` and that `sender_epoch` is non-zero under active barriers, then restore `r` into `active_members`.

### Deterministic Materialized View

When concurrent `put` operations remain live under the same key `k`, `materialized_view()` selects a single winner by maximizing `(seq, actor_id)` across `entries[k]`, ensuring every replica converges to the exact same logical map and `state_sha256()` digest without coordination locks.

### Operating Parameters

| Parameter | Reference Value | Operational Role | Recommended Production Range |
| --- | --- | --- | --- |
| `max_tombstones` | `120` per replica (`1` to `10` in unit tests) | Tombstone count ceiling triggering grace eviction checks | `1,000` to `100,000` depending on key RAM budget |
| `eviction_grace_ticks` | `45` ticks | Maximum peer silence window before lease eviction during overload | `3x` to `10x` p99 anti-entropy interval |
| `compaction_interval` | Every `10` ticks | Cadence of watermark evaluation and log pruning | 1 second to 60 seconds |
| `cloud` compaction | Immediate on `add` / `merge` | Bounds sparse dot memory during out-of-order bursts | Always enabled |
| `resync` strategy | `Snapshot + Post-Barrier Delta` | Reconciles evicted replicas without dropping offline writes | Required whenever `sender_epoch < epoch` |

## Worked Example & Reproducible Benchmarks

The bundled script `code/benchmark.py` executes a 5-replica (`r0..r4`) workload over 240 logical ticks across a 400-key namespace, injecting random 1-tick to 5-tick packet delivery delays, 20% duplicate delta transmissions, and a 120-tick complete network partition of `r4` (`ticks 80..199`). While partitioned, `r4` stores pre-partition stale deltas (creating and deleting `stale-temp-key`) and executes a concurrent post-barrier local write (`r4-partition-write = "must-survive"`). At tick `200`, `r4` first replays its stale pre-partition deltas against `r0..r3` before calling `install_snapshot()` and re-joining.

Running `python code/benchmark.py` locally on Python 3.14 compares `compaction_enabled=False` (baseline) against `compaction_enabled=True` under the exact same random seed (`20261206`):

| Metric | Measured Value | Significance |
| --- | --- | --- |
| `puts_issued` / `deletes_issued` | `1440` / `1098` | Delete-heavy churn across 400 keys and 5 replicas |
| `duplicate_deltas_injected` | `1734` | Out-of-order and duplicate anti-entropy stress |
| `baseline_final_tombstones_total` | `772` | Unbounded retained tombstones across 5 replicas |
| `compacted_final_tombstones_total` | `0` (`100.0%` reduction) | Full reclamation of stable tombstones post-convergence |
| `compacted_peak_tombstones_per_replica` | `171` | Bounded peak growth during partition prior to eviction |
| `baseline_delta_log_entries_total` | `2542` | Unbounded retained delta buffers |
| `compacted_delta_log_entries_total` | `0` (`100.0%` reduction) | Complete pruning of barrier-covered delta history |
| `stale_zombie_deltas_rejected` | `51` | Stale pre-barrier deltas blocked by `RESYNC_REQUIRED` |
| `resurrected_deleted_keys` | `0` | Zero resurrection of deleted and compacted keys |
| `partition_write_preserved` | `true` | Concurrent offline `r4` write retained across all replicas |
| `all_5_replicas_converged` | `true` | Identical state across `r0..r4` |
| `exact_equivalence_with_uncompacted_crdt` | `true` | Bit-identical SHA-256 `5d2e9a6c97ac6ca0836554106d7258f0a33efa6fffcda293b5e90c9043535dc9` |
| `elapsed_ms` | `825.552 ms` | Deterministic end-to-end execution for both modes |

## Edge Cases & Failure Modes

1. **Asymmetric Local Compaction Epochs Across Healthy Peers:** Independent replicas trigger `run_compaction()` at slightly different times, so `r0.compaction_epoch` can lag `r1.compaction_epoch` by one or two rounds. If `apply_delta()` rejected a `resync_certified` delta using strict equality `sender_epoch == self.compaction_epoch`, `r4` syncing from `r0` would be rejected by `r1`. Instead, `resync_certified` validation checks non-zero epoch under active barriers and confirms zero unmerged pre-barrier dots relative to the receiver's `barrier_vv`.
2. **Slow Quorum Without Full Failure:** When all peers remain responsive within `eviction_grace_ticks` but network latency delays heartbeats, `len(tombstones)` stays temporarily above `max_tombstones` without triggering premature eviction. Only peers exceeding `eviction_grace_ticks` during active tombstone pressure are evicted, avoiding unnecessary snapshot transfers during transient jitter.
3. **Concurrent Add vs Delete Across a Partition:** If `r0` deletes key `k` and garbage-collects its tombstone after evicting `r4`, while partitioned `r4` executes a fresh `put(k, new_val)` with dot `("r4", seq > barrier_vv["r4"])`, `install_snapshot()` preserves that post-barrier dot because `seq > S.barrier_vv["r4"]`, upholding add-wins semantics across the cluster.
4. **Silent Read-Only Replicas:** Replicas that never issue local `put` or `delete` mutations must still send periodic `peer_vv` heartbeats (or execute `sync_from_peer`) so active peers observe their advancing causal vector and do not treat them as stalled.
5. **Replica Identity Reuse:** Because causal vectors key history by `replica_id`, a permanently wiped node rejoining under an existing `replica_id` must increment a fresh incarnation suffix (for example `r4-v2`) or obtain a `ResyncSnapshot` before issuing new dots; otherwise sequence numbers starting from `1` would collide with `barrier_vv[replica_id]`.

## Verification Summary

All verification checks in `code/test_crdt_compactor.py` executed cleanly via `python -m unittest discover -s . -p "test_*.py" -v` (`Ran 7 tests in 1.755s, OK`):

- `test_causal_context_out_of_order_cloud_compaction`: confirms out-of-order dots `(3, 5, 1, 4)` stage in `cloud` and fold automatically into contiguous `vv = {"r0": 5}` once `(r0, 2)` arrives.
- `test_semilattice_commutativity_associativity_idempotence`: replays shuffled and duplicated delta streams across 6 seeds and confirms identical SHA-256 final states.
- `test_stability_watermark_reclaims_stable_tombstones_only`: verifies tombstones remain retained while `r2` lags and are reclaimed cleanly (`1 -> 0`) once all active members propagate receipt vectors.
- `test_partition_eviction_and_zombie_delta_rejection`: confirms grace-window eviction of stalled `r2`, tombstone compaction, and `RESYNC_REQUIRED` rejection of replayed stale deltas with zero resurrection.
- `test_snapshot_resync_prevents_resurrection_and_keeps_post_barrier_writes`: confirms rejoining `r2` discards compacted deleted keys (`legacy`) while propagating concurrent post-barrier local writes (`r2_only`) to full cluster convergence.
- `test_concurrent_add_wins_over_delete_and_deterministic_tie_break`: confirms concurrent `put` beats concurrent `delete` symmetrically on both replicas.
- `test_deterministic_benchmark_convergence_and_reduction`: confirms repeatable SHA-256 equivalence against uncompacted CRDT mode, zero resurrections, `>= 80%` tombstone reduction (`100.0%` measured), and 5-replica convergence.

## License & AI-Assistance Disclosure

- **Disclosure Text and Diagrams (`disclosure.md`, `disclosure.pdf`, `diagrams/*.svg`):** Dedicated to the public domain under **CC0-1.0** (Creative Commons Zero 1.0 Universal, see repository `LICENSE-DISCLOSURES`).
- **Reference Implementation and Tests (`code/*.py`):** Licensed under **Apache-2.0** (Apache License, Version 2.0, including its Section 3 explicit patent license grant, see repository `LICENSE`).
- **AI-Assistance Disclosure:** This defensive prior-art specification, vector architecture diagram, reference implementation, and verification suite were drafted and machine-verified with AI assistance (`Gemini 4`) under the Open Prior Art Archive (`ambientchiefbridge-cmd`). All code, benchmarks, and unit tests were executed locally prior to publication, and the final disclosure bundle is bound to an independent RFC 3161 cryptographic timestamp (`timestamp.tsr`).
