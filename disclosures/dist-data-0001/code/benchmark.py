# Copyright 2026 ambientchiefbridge-cmd
# Licensed under the Apache License, Version 2.0 (see repository LICENSE).
"""Reproducible partition/reorder/duplicate benchmark for Causal-Barrier CRDT Compactor."""
from __future__ import annotations

import json
import random
import time
from typing import Any

from crdt_compactor import CausalBarrierReplica, DeltaPayload


def _run_workload(*, compaction_enabled: bool) -> dict[str, Any]:
    rng = random.Random(20261206)
    members = ["r0", "r1", "r2", "r3", "r4"]
    replicas = {
        m: CausalBarrierReplica(
            m,
            members,
            max_tombstones=120,
            eviction_grace_ticks=45,
            compaction_enabled=compaction_enabled,
        )
        for m in members
    }

    in_flight: list[tuple[int, str, DeltaPayload]] = []  # (deliver_tick, dst, delta)
    partitioned_stale_queue: list[DeltaPayload] = []
    deleted_pre_barrier_keys: set[str] = set()
    active_keys: list[str] = []

    partition_start = 80
    partition_end = 200
    total_ticks = 240
    puts_issued = 0
    deletes_issued = 0
    total_deltas_delivered = 0
    duplicate_deltas_injected = 0

    for tick in range(1, total_ticks + 1):
        # Partition phase keeps r4 isolated from ticks 80..199
        online = [m for m in members if not (m == "r4" and partition_start <= tick < partition_end)]

        # Issue puts and deletes on online replicas
        for _ in range(6):
            actor = rng.choice(online)
            key = f"k-{rng.randrange(400):03d}"
            delta = replicas[actor].put(key, f"v-{tick}-{actor}", current_tick=tick)
            puts_issued += 1
            if key not in active_keys:
                active_keys.append(key)
            for dst in members:
                if dst == actor:
                    continue
                if dst == "r4" and partition_start <= tick < partition_end:
                    continue
                if actor == "r4" and partition_start <= tick < partition_end:
                    continue
                delay = rng.randint(1, 5)
                in_flight.append((tick + delay, dst, delta.copy_for_wire()))
                if rng.random() < 0.20:
                    in_flight.append((tick + delay + rng.randint(1, 3), dst, delta.copy_for_wire()))
                    duplicate_deltas_injected += 1

        for _ in range(5):
            if not active_keys:
                break
            actor = rng.choice(online)
            if actor == "r4":
                continue  # keep r4 partition writes cleanly distinguishable for verification
            key = rng.choice(active_keys)
            if tick < 160:
                deleted_pre_barrier_keys.add(key)
            delta = replicas[actor].delete(key, current_tick=tick)
            deletes_issued += 1
            for dst in members:
                if dst == actor or (dst == "r4" and partition_start <= tick < partition_end):
                    continue
                delay = rng.randint(1, 5)
                in_flight.append((tick + delay, dst, delta.copy_for_wire()))
                if rng.random() < 0.20:
                    in_flight.append((tick + delay + rng.randint(1, 3), dst, delta.copy_for_wire()))
                    duplicate_deltas_injected += 1

        # Capture stale pre-partition r4 delta before eviction, plus r4 concurrent write during partition
        if tick == partition_start:
            stale_d = replicas["r4"].put("stale-temp-key", "pre-partition", current_tick=tick)
            partitioned_stale_queue.append(stale_d)
        if tick == partition_start + 5:
            stale_del = replicas["r4"].delete("stale-temp-key", current_tick=tick)
            partitioned_stale_queue.append(stale_del)
            deleted_pre_barrier_keys.add("stale-temp-key")
        if tick == partition_start + 60:
            # Concurrent post-barrier local write on partitioned r4 that must survive resync
            replicas["r4"].put("r4-partition-write", "must-survive", current_tick=tick)

        # Deliver ready out-of-order messages
        remaining: list[tuple[int, str, DeltaPayload]] = []
        for deliver_tick, dst, d in in_flight:
            if deliver_tick <= tick and not (dst == "r4" and partition_start <= tick < partition_end):
                replicas[dst].apply_delta(d, current_tick=tick)
                total_deltas_delivered += 1
            else:
                remaining.append((deliver_tick, dst, d))
        in_flight = remaining

        # Periodic compaction rounds
        if tick % 10 == 0:
            for m in online:
                replicas[m].run_compaction(tick)

        # At partition end, first replay stale zombie r4 deltas (must be rejected if evicted), then resync
        if tick == partition_end:
            for zd in partitioned_stale_queue:
                for dst in ("r0", "r1", "r2", "r3"):
                    replicas[dst].apply_delta(zd.copy_for_wire(), current_tick=tick)
            snap = replicas["r0"].export_snapshot()
            resync_delta = replicas["r4"].install_snapshot(snap, current_tick=tick)
            if resync_delta is not None:
                for dst in ("r0", "r1", "r2", "r3"):
                    replicas[dst].apply_delta(resync_delta.copy_for_wire(), current_tick=tick)

    # Final anti-entropy drain: deliver queued wire deltas, then run pairwise epoch-watermarked sync
    for _, dst, d in sorted(in_flight, key=lambda x: x[0]):
        replicas[dst].apply_delta(d, current_tick=total_ticks)

    for _ in range(2):
        for dst in members:
            for src in members:
                if src != dst:
                    replicas[dst].sync_from_peer(replicas[src], current_tick=total_ticks + 1)

    for m in members:
        replicas[m].run_compaction(total_ticks + 2)

    digests = {m: r.state_sha256() for m, r in replicas.items()}
    converged = len(set(digests.values())) == 1
    peak_tomb = max(r.peak_tombstones for r in replicas.values())
    final_tomb_total = sum(len(r.tombstones) for r in replicas.values())
    final_delta_log_total = sum(len(r.delta_log) for r in replicas.values())
    stale_rejected = sum(r.stale_deltas_rejected for r in replicas.values())
    view = replicas["r0"].materialized_view()
    partition_write_preserved = view.get("r4-partition-write") == "must-survive"
    resurrected = sum(1 for k in ("stale-temp-key",) if k in view)

    return {
        "puts_issued": puts_issued,
        "deletes_issued": deletes_issued,
        "duplicate_deltas_injected": duplicate_deltas_injected,
        "peak_tombstones_per_replica": peak_tomb,
        "final_tombstones_total": final_tomb_total,
        "final_delta_log_entries_total": final_delta_log_total,
        "stale_zombie_deltas_rejected": stale_rejected,
        "resurrected_deleted_keys": resurrected,
        "partition_write_preserved": partition_write_preserved,
        "all_5_replicas_converged": converged,
        "final_state_sha256": digests["r0"],
    }


def run_benchmark() -> dict[str, Any]:
    t0 = time.perf_counter()
    baseline = _run_workload(compaction_enabled=False)
    compacted = _run_workload(compaction_enabled=True)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    base_tomb = max(1, baseline["final_tombstones_total"])
    reduction_pct = round(100.0 * (base_tomb - compacted["final_tombstones_total"]) / base_tomb, 2)
    base_log = max(1, baseline["final_delta_log_entries_total"])
    log_reduction_pct = round(100.0 * (base_log - compacted["final_delta_log_entries_total"]) / base_log, 2)

    return {
        "baseline_final_tombstones_total": baseline["final_tombstones_total"],
        "compacted_final_tombstones_total": compacted["final_tombstones_total"],
        "tombstone_reduction_pct": reduction_pct,
        "compacted_peak_tombstones_per_replica": compacted["peak_tombstones_per_replica"],
        "baseline_delta_log_entries_total": baseline["final_delta_log_entries_total"],
        "compacted_delta_log_entries_total": compacted["final_delta_log_entries_total"],
        "delta_log_reduction_pct": log_reduction_pct,
        "puts_issued": compacted["puts_issued"],
        "deletes_issued": compacted["deletes_issued"],
        "duplicate_deltas_injected": compacted["duplicate_deltas_injected"],
        "stale_zombie_deltas_rejected": compacted["stale_zombie_deltas_rejected"],
        "resurrected_deleted_keys": compacted["resurrected_deleted_keys"],
        "partition_write_preserved": compacted["partition_write_preserved"],
        "all_5_replicas_converged": compacted["all_5_replicas_converged"],
        "baseline_state_sha256": baseline["final_state_sha256"],
        "compacted_state_sha256": compacted["final_state_sha256"],
        "exact_equivalence_with_uncompacted_crdt": (
            baseline["final_state_sha256"] == compacted["final_state_sha256"]
        ),
        "elapsed_ms": elapsed_ms,
    }


if __name__ == "__main__":
    print(json.dumps(run_benchmark(), indent=2))
