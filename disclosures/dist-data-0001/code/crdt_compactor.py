# Copyright 2026 ambientchiefbridge-cmd
# Licensed under the Apache License, Version 2.0 (see repository LICENSE).
"""Causal-Barrier Delta-State CRDT Compactor with Bounded Tombstone GC and Epoch Anti-Entropy."""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from typing import Any

Dot = tuple[str, int]


def _dot_sort_key(dot: Dot) -> tuple[int, str]:
    return (dot[1], dot[0])


def _vv_dominates(lhs: dict[str, int], rhs: dict[str, int]) -> bool:
    return all(lhs.get(actor, 0) >= seq for actor, seq in rhs.items())


def _vv_covered(dot: Dot, vv: dict[str, int]) -> bool:
    return dot[1] <= vv.get(dot[0], 0)


class CausalContext:
    """Compact dotted version vector combining contiguous prefixes (vv) with sparse cloud dots."""

    def __init__(self, vv: dict[str, int] | None = None, cloud: set[Dot] | None = None) -> None:
        self.vv: dict[str, int] = dict(vv or {})
        self.cloud: set[Dot] = set(cloud or set())
        self.compact()

    def copy(self) -> CausalContext:
        return CausalContext(self.vv, self.cloud)

    @classmethod
    def from_dots(cls, dots: set[Dot] | frozenset[Dot]) -> CausalContext:
        return cls(cloud=set(dots))

    def contains(self, dot: Dot) -> bool:
        actor, seq = dot
        return seq <= self.vv.get(actor, 0) or dot in self.cloud

    def compact(self) -> None:
        if not self.cloud:
            return
        by_actor: dict[str, list[int]] = {}
        for actor, seq in self.cloud:
            if seq > self.vv.get(actor, 0):
                by_actor.setdefault(actor, []).append(seq)
        new_cloud: set[Dot] = set()
        for actor, seqs in by_actor.items():
            cur = self.vv.get(actor, 0)
            for s in sorted(set(seqs)):
                if s == cur + 1:
                    cur = s
                elif s > cur + 1:
                    new_cloud.add((actor, s))
            if cur > 0:
                self.vv[actor] = cur
        self.cloud = new_cloud

    def add(self, dot: Dot) -> None:
        actor, seq = dot
        if seq <= self.vv.get(actor, 0):
            return
        self.cloud.add(dot)
        self.compact()

    def advance_floor(self, floor_vv: dict[str, int]) -> None:
        for actor, seq in floor_vv.items():
            if seq > self.vv.get(actor, 0):
                self.vv[actor] = seq
        self.cloud = {d for d in self.cloud if d[1] > self.vv.get(d[0], 0)}
        self.compact()

    def merge(self, other: CausalContext) -> None:
        for actor, seq in other.vv.items():
            if seq > self.vv.get(actor, 0):
                self.vv[actor] = seq
        for dot in other.cloud:
            if dot[1] > self.vv.get(dot[0], 0):
                self.cloud.add(dot)
        self.compact()

    def all_dots_bounded(self, vv_floor: dict[str, int]) -> bool:
        for actor, seq in self.vv.items():
            if seq > vv_floor.get(actor, 0):
                return False
        return all(_vv_covered(d, vv_floor) for d in self.cloud)


@dataclass(frozen=True)
class TombstoneRecord:
    key: str
    delete_dot: Dot
    tracked_dots: frozenset[Dot]

    def merge(self, other: TombstoneRecord) -> TombstoneRecord:
        best_dot = max(self.delete_dot, other.delete_dot, key=_dot_sort_key)
        return TombstoneRecord(
            key=self.key,
            delete_dot=best_dot,
            tracked_dots=self.tracked_dots | other.tracked_dots,
        )

    def is_stable_under(self, barrier_vv: dict[str, int]) -> bool:
        return all(_vv_covered(d, barrier_vv) for d in self.tracked_dots)


@dataclass(frozen=True)
class DeltaPayload:
    sender_id: str
    sender_epoch: int
    sender_barrier_vv: dict[str, int]
    sender_vv_snapshot: dict[str, int]
    deltas_entries: dict[str, dict[Dot, Any]]
    delta_ctx: CausalContext
    tombstones: dict[str, TombstoneRecord]
    is_resync_certified: bool = False

    def copy_for_wire(self) -> DeltaPayload:
        return DeltaPayload(
            sender_id=self.sender_id,
            sender_epoch=self.sender_epoch,
            sender_barrier_vv=dict(self.sender_barrier_vv),
            sender_vv_snapshot=dict(self.sender_vv_snapshot),
            deltas_entries={k: dict(v) for k, v in self.deltas_entries.items()},
            delta_ctx=self.delta_ctx.copy(),
            tombstones=dict(self.tombstones),
            is_resync_certified=self.is_resync_certified,
        )


@dataclass(frozen=True)
class ResyncSnapshot:
    source_id: str
    compaction_epoch: int
    barrier_vv: dict[str, int]
    active_members: frozenset[str]
    evicted_members: frozenset[str]
    entries: dict[str, dict[Dot, Any]]
    ctx: CausalContext
    tombstones: dict[str, TombstoneRecord]


@dataclass(frozen=True)
class MergeOutcome:
    status: str  # "APPLIED" | "RESYNC_REQUIRED" | "DUPLICATE_IGNORED"
    reason: str
    affected_keys: tuple[str, ...] = ()


@dataclass(frozen=True)
class CompactionReport:
    epoch_before: int
    epoch_after: int
    tombstones_before: int
    tombstones_after: int
    tombstones_reclaimed: int
    evicted_now: tuple[str, ...]
    deltas_pruned: int
    barrier_vv: dict[str, int]


class CausalBarrierReplica:
    """Delta-state AWOR-Map CRDT with dotted causal stability watermarks and bounded tombstone GC."""

    def __init__(
        self,
        replica_id: str,
        members: list[str] | set[str],
        *,
        max_tombstones: int = 128,
        eviction_grace_ticks: int = 40,
        compaction_enabled: bool = True,
    ) -> None:
        self.replica_id = replica_id
        self.max_tombstones = max_tombstones
        self.eviction_grace_ticks = eviction_grace_ticks
        self.compaction_enabled = compaction_enabled

        all_members = set(members) | {replica_id}
        self.active_members: set[str] = set(all_members)
        self.evicted_members: set[str] = set()
        self.entries: dict[str, dict[Dot, Any]] = {}
        self.ctx = CausalContext()
        self.tombstones: dict[str, TombstoneRecord] = {}
        self.delta_log: list[DeltaPayload] = []

        self.barrier_vv: dict[str, int] = {}
        self.compaction_epoch: int = 0
        self.peer_vv: dict[str, dict[str, int]] = {m: {} for m in all_members}
        self.last_seen_tick: dict[str, int] = {m: 0 for m in all_members}
        self._seq: int = 0

        # Telemetry counters
        self.stale_deltas_rejected: int = 0
        self.peak_tombstones: int = 0

    def _next_dot(self) -> Dot:
        self._seq += 1
        return (self.replica_id, self._seq)

    def _record_peak_tombstones(self) -> None:
        if len(self.tombstones) > self.peak_tombstones:
            self.peak_tombstones = len(self.tombstones)

    def _make_delta(
        self,
        deltas_entries: dict[str, dict[Dot, Any]],
        delta_ctx: CausalContext,
        tombstones: dict[str, TombstoneRecord],
        *,
        is_resync_certified: bool = False,
    ) -> DeltaPayload:
        self.peer_vv[self.replica_id] = dict(self.ctx.vv)
        payload = DeltaPayload(
            sender_id=self.replica_id,
            sender_epoch=self.compaction_epoch,
            sender_barrier_vv=dict(self.barrier_vv),
            sender_vv_snapshot=dict(self.ctx.vv),
            deltas_entries=deltas_entries,
            delta_ctx=delta_ctx,
            tombstones=tombstones,
            is_resync_certified=is_resync_certified,
        )
        self.delta_log.append(payload)
        return payload.copy_for_wire()

    def put(self, key: str, value: Any, current_tick: int = 0) -> DeltaPayload:
        """Insert or overwrite key using dotted add-wins semantics and emit a compact delta."""
        self.last_seen_tick[self.replica_id] = max(self.last_seen_tick.get(self.replica_id, 0), current_tick)
        dot = self._next_dot()
        cleared = set(self.entries.get(key, {}).keys())
        self.entries[key] = {dot: value}
        self.tombstones.pop(key, None)

        self.ctx.add(dot)
        for old_d in cleared:
            self.ctx.add(old_d)

        d_ctx = CausalContext.from_dots(cleared | {dot})
        return self._make_delta({key: {dot: value}}, d_ctx, {})

    def delete(self, key: str, current_tick: int = 0) -> DeltaPayload:
        """Delete key by clearing observed dots and recording a compact tombstone."""
        self.last_seen_tick[self.replica_id] = max(self.last_seen_tick.get(self.replica_id, 0), current_tick)
        del_dot = self._next_dot()
        cleared = frozenset(self.entries.pop(key, {}).keys())
        all_dots = cleared | {del_dot}

        self.ctx.add(del_dot)
        for old_d in cleared:
            self.ctx.add(old_d)

        trec = TombstoneRecord(key=key, delete_dot=del_dot, tracked_dots=all_dots)
        existing_t = self.tombstones.get(key)
        if existing_t is not None:
            trec = existing_t.merge(trec)
        if not (self.compaction_enabled and trec.is_stable_under(self.barrier_vv)):
            self.tombstones[key] = trec
        self._record_peak_tombstones()

        d_ctx = CausalContext.from_dots(set(all_dots))
        return self._make_delta({key: {}}, d_ctx, {key: trec})

    def _has_pre_barrier_dots(self, delta: DeltaPayload) -> bool:
        for dot_map in delta.deltas_entries.values():
            for dot in dot_map:
                if _vv_covered(dot, self.barrier_vv):
                    return True
        for actor, seq in delta.delta_ctx.vv.items():
            if seq <= self.barrier_vv.get(actor, 0):
                return True
        for dot in delta.delta_ctx.cloud:
            if _vv_covered(dot, self.barrier_vv):
                return True
        return False

    def apply_delta(self, delta: DeltaPayload, current_tick: int = 0) -> MergeOutcome:
        """Merge a delta with epoch-watermarked anti-entropy fencing against zombie resurrection."""
        # Epoch-watermarked anti-entropy guard
        if delta.is_resync_certified:
            if delta.sender_epoch == 0 and self.compaction_epoch > 0 and self.barrier_vv:
                self.stale_deltas_rejected += 1
                return MergeOutcome("RESYNC_REQUIRED", "resync delta lacks post-compaction epoch")
            for dot_map in delta.deltas_entries.values():
                for dot in dot_map:
                    if _vv_covered(dot, self.barrier_vv) and not self.ctx.contains(dot):
                        self.stale_deltas_rejected += 1
                        return MergeOutcome("RESYNC_REQUIRED", "resync delta carries pre-barrier dot")
            if delta.sender_id in self.evicted_members:
                self.evicted_members.discard(delta.sender_id)
                self.active_members.add(delta.sender_id)
        else:
            if delta.sender_id in self.evicted_members:
                self.stale_deltas_rejected += 1
                return MergeOutcome("RESYNC_REQUIRED", f"sender {delta.sender_id} is evicted; snapshot resync required")
            if (
                delta.sender_epoch < self.compaction_epoch
                and not _vv_dominates(delta.sender_vv_snapshot, self.barrier_vv)
                and self._has_pre_barrier_dots(delta)
            ):
                self.stale_deltas_rejected += 1
                return MergeOutcome("RESYNC_REQUIRED", "stale pre-barrier delta from prior compaction epoch")

        self.last_seen_tick[delta.sender_id] = max(self.last_seen_tick.get(delta.sender_id, 0), current_tick)
        sender_peer = self.peer_vv.setdefault(delta.sender_id, {})
        for actor, seq in delta.sender_vv_snapshot.items():
            if seq > sender_peer.get(actor, 0):
                sender_peer[actor] = seq

        affected: list[str] = []
        keys_to_merge = set(delta.deltas_entries.keys()) | set(delta.tombstones.keys())
        for key in keys_to_merge:
            local_dots = self.entries.get(key, {})
            remote_dots = delta.deltas_entries.get(key, {})
            merged_dots: dict[Dot, Any] = {}

            for dot, val in local_dots.items():
                if dot in remote_dots or not delta.delta_ctx.contains(dot):
                    merged_dots[dot] = val
            for dot, val in remote_dots.items():
                if dot in local_dots or not self.ctx.contains(dot):
                    merged_dots[dot] = val

            if merged_dots:
                if merged_dots != local_dots:
                    affected.append(key)
                self.entries[key] = merged_dots
                self.tombstones.pop(key, None)
            else:
                if key in self.entries:
                    self.entries.pop(key, None)
                    affected.append(key)
                remote_t = delta.tombstones.get(key)
                if remote_t is not None:
                    local_t = self.tombstones.get(key)
                    combined_t = remote_t if local_t is None else local_t.merge(remote_t)
                    if self.compaction_enabled and combined_t.is_stable_under(self.barrier_vv):
                        self.tombstones.pop(key, None)
                    else:
                        self.tombstones[key] = combined_t

        self.ctx.merge(delta.delta_ctx)
        self.peer_vv[self.replica_id] = dict(self.ctx.vv)
        self._record_peak_tombstones()

        if not affected and not keys_to_merge:
            return MergeOutcome("DUPLICATE_IGNORED", "empty or already observed delta")
        return MergeOutcome("APPLIED", "ok", tuple(sorted(set(affected))))

    def compute_stability_watermark(self) -> dict[str, int]:
        """Compute global causal stability watermark across all active members."""
        self.peer_vv[self.replica_id] = dict(self.ctx.vv)
        if not self.active_members:
            return dict(self.barrier_vv)
        actors = set(self.ctx.vv.keys()) | set(self.barrier_vv.keys())
        for m in self.active_members:
            actors |= set(self.peer_vv.get(m, {}).keys())
        watermark: dict[str, int] = {}
        for actor in actors:
            min_seen = min(self.peer_vv.get(m, {}).get(actor, 0) for m in self.active_members)
            if min_seen > 0:
                watermark[actor] = min_seen
        return watermark

    def run_compaction(self, current_tick: int) -> CompactionReport:
        """Advance causal barrier, optionally evict stalled partitions, and reclaim stable tombstones."""
        tomb_before = len(self.tombstones)
        epoch_before = self.compaction_epoch
        if not self.compaction_enabled:
            return CompactionReport(
                epoch_before=epoch_before,
                epoch_after=epoch_before,
                tombstones_before=tomb_before,
                tombstones_after=tomb_before,
                tombstones_reclaimed=0,
                evicted_now=(),
                deltas_pruned=0,
                barrier_vv=dict(self.barrier_vv),
            )

        evicted_now: list[str] = []
        if len(self.tombstones) > self.max_tombstones:
            for member in sorted(self.active_members):
                if member == self.replica_id:
                    continue
                lag = current_tick - self.last_seen_tick.get(member, 0)
                if lag > self.eviction_grace_ticks:
                    self.active_members.discard(member)
                    self.evicted_members.add(member)
                    evicted_now.append(member)

        watermark = self.compute_stability_watermark()
        advanced = False
        for actor, seq in watermark.items():
            if seq > self.barrier_vv.get(actor, 0):
                self.barrier_vv[actor] = seq
                advanced = True

        if evicted_now or advanced:
            self.compaction_epoch += 1

        reclaim_keys = [k for k, trec in self.tombstones.items() if trec.is_stable_under(self.barrier_vv)]
        for k in reclaim_keys:
            self.tombstones.pop(k, None)

        before_log = len(self.delta_log)
        self.delta_log = [d for d in self.delta_log if not d.delta_ctx.all_dots_bounded(self.barrier_vv)]
        deltas_pruned = before_log - len(self.delta_log)

        return CompactionReport(
            epoch_before=epoch_before,
            epoch_after=self.compaction_epoch,
            tombstones_before=tomb_before,
            tombstones_after=len(self.tombstones),
            tombstones_reclaimed=len(reclaim_keys),
            evicted_now=tuple(evicted_now),
            deltas_pruned=deltas_pruned,
            barrier_vv=dict(self.barrier_vv),
        )

    def export_snapshot(self) -> ResyncSnapshot:
        return ResyncSnapshot(
            source_id=self.replica_id,
            compaction_epoch=self.compaction_epoch,
            barrier_vv=dict(self.barrier_vv),
            active_members=frozenset(self.active_members),
            evicted_members=frozenset(self.evicted_members),
            entries={k: dict(v) for k, v in self.entries.items()},
            ctx=self.ctx.copy(),
            tombstones=dict(self.tombstones),
        )

    def install_snapshot(self, snapshot: ResyncSnapshot, current_tick: int = 0) -> DeltaPayload | None:
        """Resync a lagging/evicted replica with zero deleted-key resurrection while keeping post-barrier writes."""
        self.last_seen_tick[self.replica_id] = max(self.last_seen_tick.get(self.replica_id, 0), current_tick)
        preserved_post_barrier: dict[str, dict[Dot, Any]] = {}
        preserved_dots: set[Dot] = set()

        for key, dot_map in self.entries.items():
            for dot, val in dot_map.items():
                if not _vv_covered(dot, snapshot.barrier_vv) and not snapshot.ctx.contains(dot):
                    preserved_post_barrier.setdefault(key, {})[dot] = val
                    preserved_dots.add(dot)

        # Merge authoritative snapshot entries with local post-barrier concurrent writes
        new_entries: dict[str, dict[Dot, Any]] = {}
        all_keys = set(snapshot.entries.keys()) | set(preserved_post_barrier.keys())
        for key in all_keys:
            merged: dict[Dot, Any] = {}
            for dot, val in snapshot.entries.get(key, {}).items():
                if not self.ctx.contains(dot) or dot in self.entries.get(key, {}):
                    merged[dot] = val
            for dot, val in preserved_post_barrier.get(key, {}).items():
                merged[dot] = val
            if merged:
                new_entries[key] = merged

        self.entries = new_entries
        self.barrier_vv = dict(snapshot.barrier_vv)
        self.compaction_epoch = snapshot.compaction_epoch
        self.active_members = set(snapshot.active_members) | {self.replica_id}
        self.evicted_members = set(snapshot.evicted_members) - {self.replica_id}

        self.ctx.merge(snapshot.ctx)
        self.ctx.advance_floor(self.barrier_vv)
        self.peer_vv[self.replica_id] = dict(self.ctx.vv)
        self.peer_vv[snapshot.source_id] = dict(snapshot.ctx.vv)

        new_tombstones: dict[str, TombstoneRecord] = {}
        for k, trec in snapshot.tombstones.items():
            if k not in self.entries and not trec.is_stable_under(self.barrier_vv):
                new_tombstones[k] = trec
        self.tombstones = new_tombstones
        self.delta_log = [d for d in self.delta_log if not d.delta_ctx.all_dots_bounded(self.barrier_vv)]
        self._record_peak_tombstones()

        if not preserved_post_barrier:
            return self._make_delta({}, CausalContext(), {}, is_resync_certified=True)
        return self._make_delta(
            preserved_post_barrier,
            CausalContext.from_dots(preserved_dots),
            {},
            is_resync_certified=True,
        )

    def sync_from_peer(self, peer: CausalBarrierReplica, current_tick: int = 0) -> int:
        """Epoch-watermarked anti-entropy: pull missing deltas or snapshot-resync if behind peer barrier."""
        self.last_seen_tick[peer.replica_id] = max(self.last_seen_tick.get(peer.replica_id, 0), current_tick)
        peer.last_seen_tick[self.replica_id] = max(peer.last_seen_tick.get(self.replica_id, 0), current_tick)
        if self.replica_id in peer.evicted_members or not _vv_dominates(self.ctx.vv, peer.barrier_vv):
            resync_delta = self.install_snapshot(peer.export_snapshot(), current_tick=current_tick)
            if resync_delta is not None:
                peer.apply_delta(resync_delta, current_tick=current_tick)
            return 1

        applied = 0
        for d in list(peer.delta_log):
            if d.delta_ctx.all_dots_bounded(self.ctx.vv):
                continue
            outcome = self.apply_delta(d.copy_for_wire(), current_tick=current_tick)
            if outcome.status == "RESYNC_REQUIRED":
                resync_delta = self.install_snapshot(peer.export_snapshot(), current_tick=current_tick)
                if resync_delta is not None:
                    peer.apply_delta(resync_delta, current_tick=current_tick)
                return applied + 1
            applied += 1

        # Update peer's knowledge of our vector even when no new deltas were needed
        peer.peer_vv[self.replica_id] = {
            actor: max(peer.peer_vv.get(self.replica_id, {}).get(actor, 0), seq)
            for actor, seq in self.ctx.vv.items()
        }
        return applied

    def materialized_view(self) -> dict[str, Any]:
        """Resolve concurrent puts deterministically by maximal (seq, actor_id)."""
        view: dict[str, Any] = {}
        for key in sorted(self.entries.keys()):
            dot_map = self.entries[key]
            if not dot_map:
                continue
            winner = max(dot_map.keys(), key=_dot_sort_key)
            view[key] = dot_map[winner]
        return view

    def state_sha256(self) -> str:
        canonical = json.dumps(self.materialized_view(), sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
