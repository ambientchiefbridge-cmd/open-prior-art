# Copyright 2026 Ambient Chief Bridge / Open Prior Art Archive
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Fencing-token deterministic workflow execution journal with atomic transactional
outbox and monotonic lease epoch validation at both storage and external-sink
boundaries.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from typing import Any


GENESIS_HASH = "0" * 64


class StaleEpochError(RuntimeError):
    """Raised when a stalled or partitioned worker presents a fencing epoch below the high-water mark."""


class JournalCorruptionError(RuntimeError):
    """Raised when journal hash-chain continuity fails integrity verification."""


def canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def compute_outbox_idempotency_key(workflow_id: str, step_id: str) -> str:
    payload = f"opa-outbox-v1|{workflow_id}|{step_id}".encode("utf-8")
    return sha256_hex(payload)


def compute_entry_hash(
    prev_hash: str,
    workflow_id: str,
    seq: int,
    fencing_epoch: int,
    step_id: str,
    payload_hash: str,
) -> str:
    raw = f"opa-journal-v1|{prev_hash}|{workflow_id}|{seq}|{fencing_epoch}|{step_id}|{payload_hash}".encode("utf-8")
    return sha256_hex(raw)


@dataclass(frozen=True)
class LeaseToken:
    workflow_id: str
    worker_id: str
    fencing_epoch: int
    acquired_at_ms: int
    expires_at_ms: int


@dataclass(frozen=True)
class JournalEntry:
    seq: int
    workflow_id: str
    worker_id: str
    fencing_epoch: int
    step_id: str
    payload_hash: str
    prev_hash: str
    entry_hash: str
    state_snapshot: dict[str, Any]


@dataclass
class OutboxRecord:
    idempotency_key: str
    workflow_id: str
    step_id: str
    fencing_epoch: int
    effect_payload: dict[str, Any]
    dispatched: bool = False
    dispatch_attempts: int = 0


class MonotonicLeaseCoordinator:
    """Issues monotonically increasing fencing tokens per workflow lease handoff."""

    def __init__(self, default_ttl_ms: int = 500) -> None:
        self.default_ttl_ms = default_ttl_ms
        self._leases: dict[str, LeaseToken] = {}
        self._max_epoch: dict[str, int] = {}

    def acquire_or_takeover(
        self,
        workflow_id: str,
        worker_id: str,
        now_ms: int,
        ttl_ms: int | None = None,
    ) -> LeaseToken | None:
        ttl = ttl_ms if ttl_ms is not None else self.default_ttl_ms
        cur = self._leases.get(workflow_id)
        if cur is not None and now_ms < cur.expires_at_ms and cur.worker_id != worker_id:
            return None  # Active lease held by another healthy worker

        new_epoch = self._max_epoch.get(workflow_id, 0) + 1
        self._max_epoch[workflow_id] = new_epoch
        tok = LeaseToken(
            workflow_id=workflow_id,
            worker_id=worker_id,
            fencing_epoch=new_epoch,
            acquired_at_ms=now_ms,
            expires_at_ms=now_ms + ttl,
        )
        self._leases[workflow_id] = tok
        return tok

    def force_fence_takeover(self, workflow_id: str, worker_id: str, now_ms: int, ttl_ms: int | None = None) -> LeaseToken:
        ttl = ttl_ms if ttl_ms is not None else self.default_ttl_ms
        new_epoch = self._max_epoch.get(workflow_id, 0) + 1
        self._max_epoch[workflow_id] = new_epoch
        tok = LeaseToken(
            workflow_id=workflow_id,
            worker_id=worker_id,
            fencing_epoch=new_epoch,
            acquired_at_ms=now_ms,
            expires_at_ms=now_ms + ttl,
        )
        self._leases[workflow_id] = tok
        return tok

    def renew(self, token: LeaseToken, now_ms: int, ttl_ms: int | None = None) -> LeaseToken:
        ttl = ttl_ms if ttl_ms is not None else self.default_ttl_ms
        cur = self._leases.get(token.workflow_id)
        if cur is None or cur.fencing_epoch != token.fencing_epoch or cur.worker_id != token.worker_id:
            raise StaleEpochError(f"Cannot renew evicted lease for {token.workflow_id} epoch={token.fencing_epoch}")
        if now_ms >= cur.expires_at_ms:
            raise StaleEpochError(f"Lease expired before renewal at {now_ms} ms")
        renewed = LeaseToken(
            workflow_id=token.workflow_id,
            worker_id=token.worker_id,
            fencing_epoch=token.fencing_epoch,
            acquired_at_ms=token.acquired_at_ms,
            expires_at_ms=now_ms + ttl,
        )
        self._leases[token.workflow_id] = renewed
        return renewed

    def max_epoch(self, workflow_id: str) -> int:
        return self._max_epoch.get(workflow_id, 0)


class FencedExternalSink:
    """Downstream effect executor enforcing BOTH monotonic epoch fencing and idempotency-key dedup."""

    def __init__(self) -> None:
        self.high_water_epoch: dict[str, int] = {}
        self.executed_keys: set[str] = set()
        self.effect_executions: list[dict[str, Any]] = []
        self.stale_rejections: int = 0
        self.duplicate_ignores: int = 0

    def observe_epoch_fence(self, workflow_id: str, fencing_epoch: int) -> None:
        hw = self.high_water_epoch.get(workflow_id, 0)
        if fencing_epoch < hw:
            self.stale_rejections += 1
            raise StaleEpochError(f"Sink fenced stale epoch={fencing_epoch} < high_water={hw} for {workflow_id}")
        self.high_water_epoch[workflow_id] = fencing_epoch

    def apply(
        self,
        idempotency_key: str,
        workflow_id: str,
        step_id: str,
        fencing_epoch: int,
        effect_payload: dict[str, Any],
    ) -> str:
        hw = self.high_water_epoch.get(workflow_id, 0)
        if fencing_epoch < hw:
            self.stale_rejections += 1
            raise StaleEpochError(f"Sink fenced stale epoch={fencing_epoch} < high_water={hw} for {workflow_id}")
        self.high_water_epoch[workflow_id] = fencing_epoch
        if idempotency_key in self.executed_keys:
            self.duplicate_ignores += 1
            return "DEDUP_IGNORED"

        self.executed_keys.add(idempotency_key)
        self.effect_executions.append(
            {
                "idempotency_key": idempotency_key,
                "workflow_id": workflow_id,
                "step_id": step_id,
                "fencing_epoch": fencing_epoch,
                "effect_payload": dict(effect_payload),
            }
        )
        return "EXECUTED"


class FencedStorageBoundary:
    """Transactional workflow journal + outbox validating monotonic fencing epochs atomically."""

    def __init__(self) -> None:
        self.high_water_epoch: dict[str, int] = {}
        self.journals: dict[str, list[JournalEntry]] = {}
        self.committed_by_step: dict[str, dict[str, JournalEntry]] = {}
        self.outbox: dict[str, dict[str, OutboxRecord]] = {}
        self.workflow_state: dict[str, dict[str, Any]] = {}
        self.fenced_stale_writes: int = 0
        self.idempotent_replays: int = 0

    def observe_epoch_fence(self, workflow_id: str, fencing_epoch: int) -> None:
        """Advance storage fence barrier immediately upon lease acquisition or takeover."""
        hw = self.high_water_epoch.get(workflow_id, 0)
        if fencing_epoch < hw:
            self.fenced_stale_writes += 1
            raise StaleEpochError(f"Epoch {fencing_epoch} behind high-water {hw} for {workflow_id}")
        self.high_water_epoch[workflow_id] = fencing_epoch

    def commit_step_and_outbox(
        self,
        workflow_id: str,
        worker_id: str,
        fencing_epoch: int,
        step_id: str,
        effect_payload: dict[str, Any],
        state_delta: dict[str, Any] | None = None,
    ) -> tuple[str, JournalEntry, OutboxRecord]:
        hw = self.high_water_epoch.get(workflow_id, 0)
        if fencing_epoch < hw:
            self.fenced_stale_writes += 1
            raise StaleEpochError(
                f"Storage fenced stale write: workflow={workflow_id} worker={worker_id} epoch={fencing_epoch} < high_water={hw}"
            )

        self.high_water_epoch[workflow_id] = fencing_epoch
        step_map = self.committed_by_step.setdefault(workflow_id, {})
        out_map = self.outbox.setdefault(workflow_id, {})

        if step_id in step_map:
            self.idempotent_replays += 1
            return "ALREADY_COMMITTED", step_map[step_id], out_map[step_id]

        # Atomic state transition + hash-chained journal append + outbox row creation
        journal = self.journals.setdefault(workflow_id, [])
        seq = len(journal)
        prev_hash = journal[-1].entry_hash if journal else GENESIS_HASH
        new_state = dict(self.workflow_state.get(workflow_id, {}))
        if state_delta:
            new_state.update(state_delta)
        payload_hash = sha256_hex(canonical_json_bytes({"effect": effect_payload, "delta": state_delta or {}}))
        entry_hash = compute_entry_hash(prev_hash, workflow_id, seq, fencing_epoch, step_id, payload_hash)

        entry = JournalEntry(
            seq=seq,
            workflow_id=workflow_id,
            worker_id=worker_id,
            fencing_epoch=fencing_epoch,
            step_id=step_id,
            payload_hash=payload_hash,
            prev_hash=prev_hash,
            entry_hash=entry_hash,
            state_snapshot=dict(new_state),
        )
        idem_key = compute_outbox_idempotency_key(workflow_id, step_id)
        record = OutboxRecord(
            idempotency_key=idem_key,
            workflow_id=workflow_id,
            step_id=step_id,
            fencing_epoch=fencing_epoch,
            effect_payload=dict(effect_payload),
        )

        # Commit all structures atomically
        self.workflow_state[workflow_id] = new_state
        journal.append(entry)
        step_map[step_id] = entry
        out_map[step_id] = record
        return "COMMITTED", entry, record

    def replay_state(self, workflow_id: str) -> tuple[set[str], dict[str, Any]]:
        journal = self.journals.get(workflow_id, [])
        done_steps = {e.step_id for e in journal}
        snapshot = dict(journal[-1].state_snapshot) if journal else {}
        return done_steps, snapshot

    def dispatch_outbox(self, workflow_id: str, sink: FencedExternalSink, max_retries: int = 1) -> int:
        dispatched_now = 0
        out_map = self.outbox.get(workflow_id, {})
        for rec in out_map.values():
            if rec.dispatched:
                continue
            for _ in range(max(1, max_retries)):
                rec.dispatch_attempts += 1
                res = sink.apply(
                    rec.idempotency_key,
                    rec.workflow_id,
                    rec.step_id,
                    rec.fencing_epoch,
                    rec.effect_payload,
                )
                if res == "EXECUTED":
                    dispatched_now += 1
            rec.dispatched = True
        return dispatched_now

    def verify_journal_chain(self, workflow_id: str) -> bool:
        journal = self.journals.get(workflow_id, [])
        expected_prev = GENESIS_HASH
        prev_epoch = 0
        for idx, entry in enumerate(journal):
            if entry.seq != idx:
                raise JournalCorruptionError(f"Sequence mismatch at {idx}: got {entry.seq}")
            if entry.prev_hash != expected_prev:
                raise JournalCorruptionError(f"Broken prev_hash at seq={idx}")
            if entry.fencing_epoch < prev_epoch:
                raise JournalCorruptionError(f"Non-monotonic epoch at seq={idx}: {entry.fencing_epoch} < {prev_epoch}")
            recomputed = compute_entry_hash(
                entry.prev_hash,
                entry.workflow_id,
                entry.seq,
                entry.fencing_epoch,
                entry.step_id,
                entry.payload_hash,
            )
            if entry.entry_hash != recomputed:
                raise JournalCorruptionError(f"Corrupted entry_hash at seq={idx}")
            expected_prev = entry.entry_hash
            prev_epoch = entry.fencing_epoch
        return True


class DeterministicWorkflowRunner:
    """Resumes workflows from storage journal and commits steps strictly inside an active fenced lease."""

    def __init__(self, coordinator: MonotonicLeaseCoordinator, storage: FencedStorageBoundary, sink: FencedExternalSink) -> None:
        self.coordinator = coordinator
        self.storage = storage
        self.sink = sink

    def run_steps(
        self,
        workflow_id: str,
        worker_id: str,
        token: LeaseToken,
        steps: list[tuple[str, dict[str, Any], dict[str, Any]]],
    ) -> dict[str, int]:
        self.storage.observe_epoch_fence(workflow_id, token.fencing_epoch)
        self.sink.observe_epoch_fence(workflow_id, token.fencing_epoch)
        done_steps, _ = self.storage.replay_state(workflow_id)
        committed = 0
        skipped = 0
        for step_id, effect_payload, state_delta in steps:
            if step_id in done_steps:
                skipped += 1
                continue
            status, _, _ = self.storage.commit_step_and_outbox(
                workflow_id=workflow_id,
                worker_id=worker_id,
                fencing_epoch=token.fencing_epoch,
                step_id=step_id,
                effect_payload=effect_payload,
                state_delta=state_delta,
            )
            if status == "COMMITTED":
                committed += 1
        dispatched = self.storage.dispatch_outbox(workflow_id, self.sink)
        return {"committed": committed, "replayed_skipped": skipped, "dispatched": dispatched}
