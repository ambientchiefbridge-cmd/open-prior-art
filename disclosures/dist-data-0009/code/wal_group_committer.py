# SPDX-License-Identifier: Apache-2.0
"""Reference implementation: adaptive backpressure-aware WAL group committer.

Pure Python standard-library discrete-event simulator comparing:
1. immediate_fsync: one fsync per write record, no coalescing.
2. fixed_window: static coalescing timer without jitter/backpressure adaptation.
3. adaptive_group_commit: asymmetric fsync-latency EWMA, SLA-headroom dynamic
   batch window, soft/hard in-flight byte backpressure, and monotonic
   epoch-ordered SHA-256 commit barriers.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import hashlib
import heapq
import json
import math
import random
from typing import Any


GENESIS_HASH = "0" * 64


@dataclass(frozen=True)
class CommitterConfig:
    """Operating parameters for the WAL group-commit simulator."""

    sla_p99_ms: float = 12.0
    min_window_ms: float = 0.0
    max_window_ms: float = 4.0
    fixed_window_ms: float = 6.0
    max_batch_bytes: int = 262_144
    max_batch_records: int = 128
    soft_inflight_bytes: int = 131_072
    max_inflight_bytes: int = 524_288
    alpha_up: float = 0.35
    alpha_down: float = 0.12
    alpha_dev: float = 0.25
    k_sigma: float = 1.5
    margin_factor: float = 1.15
    sparse_iat_ratio: float = 0.75
    max_concurrent_flushes: int = 1
    initial_fsync_ms: float = 1.0
    initial_dev_ms: float = 0.2
    base_fsync_ms: float = 0.75
    disk_bw_bytes_per_ms: float = 250_000.0

    def __post_init__(self) -> None:
        if self.sla_p99_ms <= 0.0:
            raise ValueError("sla_p99_ms must be > 0")
        if self.min_window_ms < 0.0 or self.max_window_ms < self.min_window_ms:
            raise ValueError("invalid window bounds")
        if self.fixed_window_ms < 0.0:
            raise ValueError("fixed_window_ms must be >= 0")
        if self.max_batch_bytes <= 0 or self.max_batch_records <= 0:
            raise ValueError("batch limits must be > 0")
        if self.soft_inflight_bytes < 0 or self.max_inflight_bytes <= self.soft_inflight_bytes:
            raise ValueError("must satisfy 0 <= soft_inflight_bytes < max_inflight_bytes")
        if not (0.0 < self.alpha_down <= self.alpha_up <= 1.0):
            raise ValueError("must satisfy 0 < alpha_down <= alpha_up <= 1")
        if not (0.0 < self.alpha_dev <= 1.0):
            raise ValueError("alpha_dev must be in (0, 1]")
        if self.k_sigma < 0.0 or self.margin_factor < 0.0:
            raise ValueError("k_sigma and margin_factor must be >= 0")
        if self.max_concurrent_flushes < 1:
            raise ValueError("max_concurrent_flushes must be >= 1")
        if self.base_fsync_ms < 0.0 or self.disk_bw_bytes_per_ms <= 0.0:
            raise ValueError("invalid disk service parameters")


@dataclass(frozen=True)
class WriteRecord:
    """Single synthetic WAL write request."""

    lsn: int
    arrival_ms: float
    payload_bytes: int
    tenant_id: str
    payload_digest: str
    stall_ms: float = 0.0


@dataclass(frozen=True)
class CommitEpochBarrier:
    """Durable batch metadata chained to the preceding epoch digest."""

    epoch_id: int
    start_lsn: int
    end_lsn: int
    record_count: int
    batch_bytes: int
    flush_start_ms: float
    flush_end_ms: float
    prev_epoch_hash: str
    epoch_hash: str


@dataclass(frozen=True)
class CommittedRecord:
    """Completion record emitted strictly after epoch barrier release."""

    lsn: int
    epoch_id: int
    arrival_ms: float
    admitted_ms: float
    durable_at_ms: float
    latency_ms: float


def compute_epoch_hash(
    epoch_id: int,
    start_lsn: int,
    end_lsn: int,
    record_count: int,
    batch_bytes: int,
    prev_epoch_hash: str,
    batch_digest: str,
) -> str:
    """Compute canonical domain-separated SHA-256 digest for one commit epoch."""
    canonical = json.dumps(
        {
            "batch_bytes": batch_bytes,
            "batch_digest": batch_digest,
            "end_lsn": end_lsn,
            "epoch_id": epoch_id,
            "prev_epoch_hash": prev_epoch_hash,
            "record_count": record_count,
            "start_lsn": start_lsn,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(b"wal-epoch-v1:" + canonical).hexdigest()


def compute_batch_digest(records: list[WriteRecord]) -> str:
    """Hash the ordered payload digests belonging to a commit batch."""
    h = hashlib.sha256(b"wal-batch-v1:")
    for rec in records:
        h.update(f"{rec.lsn}:{rec.payload_bytes}:{rec.payload_digest};".encode("ascii"))
    return h.hexdigest()


class FsyncEstimator:
    """Asymmetric EWMA estimator for fsync latency and positive deviation."""

    def __init__(self, cfg: CommitterConfig) -> None:
        self.cfg = cfg
        self.mu_ms = cfg.initial_fsync_ms
        self.dev_ms = cfg.initial_dev_ms
        self.samples = 0

    def observe(self, duration_ms: float) -> float:
        if duration_ms < 0.0:
            raise ValueError("duration_ms must be >= 0")
        err = duration_ms - self.mu_ms
        alpha = self.cfg.alpha_up if err >= 0.0 else self.cfg.alpha_down
        self.mu_ms = (1.0 - alpha) * self.mu_ms + alpha * duration_ms
        abs_err = abs(err)
        dev_alpha = self.cfg.alpha_up if abs_err > self.dev_ms else self.cfg.alpha_dev
        self.dev_ms = (1.0 - dev_alpha) * self.dev_ms + dev_alpha * abs_err
        self.samples += 1
        return self.upper_bound_ms

    @property
    def upper_bound_ms(self) -> float:
        return self.mu_ms + self.cfg.k_sigma * self.dev_ms


class AdaptiveWindowPolicy:
    """Computes dynamic coalescing window from SLA headroom and backpressure."""

    def __init__(self, cfg: CommitterConfig) -> None:
        self.cfg = cfg

    def compute_window_ms(
        self,
        estimator: FsyncEstimator,
        inflight_bytes: int,
        iat_ewma_ms: float,
    ) -> float:
        headroom = self.cfg.sla_p99_ms - self.cfg.margin_factor * estimator.upper_bound_ms
        if headroom <= self.cfg.min_window_ms:
            return 0.0
        base_window = min(self.cfg.max_window_ms, headroom)
        if inflight_bytes >= self.cfg.max_inflight_bytes:
            return 0.0
        if inflight_bytes > self.cfg.soft_inflight_bytes:
            span = self.cfg.max_inflight_bytes - self.cfg.soft_inflight_bytes
            util = min(1.0, (inflight_bytes - self.cfg.soft_inflight_bytes) / span)
            base_window *= 1.0 - util
        if iat_ewma_ms > self.cfg.max_window_ms * self.cfg.sparse_iat_ratio:
            return 0.0
        return max(self.cfg.min_window_ms, base_window)


class EpochBarrierLedger:
    """Orders out-of-order device flush completions into monotonic epoch releases."""

    def __init__(self) -> None:
        self._next_epoch_id = 1
        self._next_release_epoch = 1
        self._prev_hash = GENESIS_HASH
        self._pending: dict[int, tuple[CommitEpochBarrier, list[tuple[WriteRecord, float]]]] = {}
        self._completed: dict[int, tuple[float, CommitEpochBarrier, list[tuple[WriteRecord, float]]]] = {}
        self.released_barriers: list[CommitEpochBarrier] = []
        self._last_released_end_lsn = 0

    def register_epoch(
        self,
        records: list[WriteRecord],
        flush_start_ms: float,
        predicted_end_ms: float,
    ) -> CommitEpochBarrier:
        if not records:
            raise ValueError("cannot register empty epoch")
        epoch_id = self._next_epoch_id
        self._next_epoch_id += 1
        start_lsn = records[0].lsn
        end_lsn = records[-1].lsn
        batch_bytes = sum(r.payload_bytes for r in records)
        batch_digest = compute_batch_digest(records)
        ehash = compute_epoch_hash(
            epoch_id=epoch_id,
            start_lsn=start_lsn,
            end_lsn=end_lsn,
            record_count=len(records),
            batch_bytes=batch_bytes,
            prev_epoch_hash=self._prev_hash,
            batch_digest=batch_digest,
        )
        barrier = CommitEpochBarrier(
            epoch_id=epoch_id,
            start_lsn=start_lsn,
            end_lsn=end_lsn,
            record_count=len(records),
            batch_bytes=batch_bytes,
            flush_start_ms=flush_start_ms,
            flush_end_ms=predicted_end_ms,
            prev_epoch_hash=self._prev_hash,
            epoch_hash=ehash,
        )
        self._prev_hash = ehash
        self._pending[epoch_id] = (barrier, [])
        return barrier

    def attach_records(
        self,
        epoch_id: int,
        admitted_records: list[tuple[WriteRecord, float]],
    ) -> None:
        barrier, _ = self._pending[epoch_id]
        self._pending[epoch_id] = (barrier, admitted_records)

    def complete_epoch(
        self,
        epoch_id: int,
        actual_end_ms: float,
    ) -> list[tuple[CommitEpochBarrier, list[CommittedRecord]]]:
        """Mark one epoch durable on disk and release all contiguous ready epochs."""
        if epoch_id not in self._pending:
            raise KeyError(f"unknown or already completed epoch_id={epoch_id}")
        barrier, admitted_records = self._pending.pop(epoch_id)
        updated = CommitEpochBarrier(
            epoch_id=barrier.epoch_id,
            start_lsn=barrier.start_lsn,
            end_lsn=barrier.end_lsn,
            record_count=barrier.record_count,
            batch_bytes=barrier.batch_bytes,
            flush_start_ms=barrier.flush_start_ms,
            flush_end_ms=actual_end_ms,
            prev_epoch_hash=barrier.prev_epoch_hash,
            epoch_hash=barrier.epoch_hash,
        )
        self._completed[epoch_id] = (actual_end_ms, updated, admitted_records)

        released: list[tuple[CommitEpochBarrier, list[CommittedRecord]]] = []
        release_floor_ms = actual_end_ms
        while self._next_release_epoch in self._completed:
            done_ms, ready_barrier, rec_pairs = self._completed.pop(self._next_release_epoch)
            durable_ms = max(done_ms, release_floor_ms)
            release_floor_ms = durable_ms
            committed: list[CommittedRecord] = []
            for rec, admitted_ms in rec_pairs:
                committed.append(
                    CommittedRecord(
                        lsn=rec.lsn,
                        epoch_id=ready_barrier.epoch_id,
                        arrival_ms=rec.arrival_ms,
                        admitted_ms=admitted_ms,
                        durable_at_ms=durable_ms,
                        latency_ms=durable_ms - rec.arrival_ms,
                    )
                )
            self._last_released_end_lsn = ready_barrier.end_lsn
            self.released_barriers.append(ready_barrier)
            released.append((ready_barrier, committed))
            self._next_release_epoch += 1
        return released


def verify_epoch_chain(
    barriers: list[CommitEpochBarrier],
    records_by_epoch: dict[int, list[WriteRecord]],
) -> bool:
    """Independently verify monotonic epochs, contiguous LSNs, and SHA-256 chain."""
    prev_hash = GENESIS_HASH
    expected_epoch = 1
    expected_lsn = 1
    for barrier in barriers:
        if barrier.epoch_id != expected_epoch:
            return False
        if barrier.prev_epoch_hash != prev_hash:
            return False
        recs = records_by_epoch.get(barrier.epoch_id)
        if not recs or len(recs) != barrier.record_count:
            return False
        if recs[0].lsn != expected_lsn or barrier.start_lsn != expected_lsn:
            return False
        if barrier.end_lsn != recs[-1].lsn:
            return False
        for offset, rec in enumerate(recs):
            if rec.lsn != expected_lsn + offset:
                return False
        batch_bytes = sum(r.payload_bytes for r in recs)
        if batch_bytes != barrier.batch_bytes:
            return False
        recomputed = compute_epoch_hash(
            epoch_id=barrier.epoch_id,
            start_lsn=barrier.start_lsn,
            end_lsn=barrier.end_lsn,
            record_count=barrier.record_count,
            batch_bytes=barrier.batch_bytes,
            prev_epoch_hash=barrier.prev_epoch_hash,
            batch_digest=compute_batch_digest(recs),
        )
        if recomputed != barrier.epoch_hash:
            return False
        prev_hash = barrier.epoch_hash
        expected_epoch += 1
        expected_lsn = barrier.end_lsn + 1
    return True


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return ordered[lo]
    frac = rank - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def generate_workload(
    scenario: str,
    seed: int,
    num_writes: int = 6000,
) -> list[WriteRecord]:
    """Generate deterministic synthetic WAL write workloads with disk stalls."""
    if num_writes < 0:
        raise ValueError("num_writes must be >= 0")
    rng = random.Random(seed)
    records: list[WriteRecord] = []
    t_ms = 0.0
    tenants = ("tenant-a", "tenant-b", "tenant-c", "tenant-d")

    for i in range(1, num_writes + 1):
        phase = (i // 300) % 4
        if scenario == "bursty_jitter_mixed":
            # Alternates between sparse arrivals and dense 8x bursts with periodic disk stalls.
            if phase in (0, 2):
                iat_ms = rng.expovariate(1.0 / 2.2)
            else:
                iat_ms = rng.expovariate(1.0 / 0.16)
            payload_bytes = rng.randint(512, 6144)
            stall_ms = rng.uniform(5.0, 11.0) if (i % 140 == 0) else 0.0
        elif scenario == "sustained_stall_overload":
            # Heavy sustained arrival stream with clustered storage-flush stalls.
            if phase == 0:
                iat_ms = rng.expovariate(1.0 / 0.25)
            else:
                iat_ms = rng.expovariate(1.0 / 0.11)
            payload_bytes = rng.randint(1024, 8192)
            in_stall_cluster = (i % 250) in range(40, 48)
            stall_ms = rng.uniform(6.0, 13.0) if in_stall_cluster else 0.0
        else:
            raise ValueError(f"unknown scenario: {scenario!r}")

        t_ms += iat_ms
        digest = hashlib.sha256(f"{scenario}:{seed}:{i}:{payload_bytes}".encode("ascii")).hexdigest()
        records.append(
            WriteRecord(
                lsn=i,
                arrival_ms=t_ms,
                payload_bytes=payload_bytes,
                tenant_id=tenants[(i - 1) % len(tenants)],
                payload_digest=digest,
                stall_ms=stall_ms,
            )
        )
    return records


def _flush_service_ms(batch: list[WriteRecord], cfg: CommitterConfig) -> float:
    batch_bytes = sum(r.payload_bytes for r in batch)
    stall_ms = max((r.stall_ms for r in batch), default=0.0)
    return cfg.base_fsync_ms + (batch_bytes / cfg.disk_bw_bytes_per_ms) + stall_ms


def simulate_wal_policy(
    workload: list[WriteRecord],
    policy: str,
    cfg: CommitterConfig | None = None,
    immediate_fsync_count: int | None = None,
) -> dict[str, Any]:
    """Run discrete-event WAL group-commit simulation for one scheduling policy."""
    if cfg is None:
        cfg = CommitterConfig()
    if policy not in ("immediate_fsync", "fixed_window", "adaptive_group_commit"):
        raise ValueError(f"unknown policy: {policy!r}")

    n = len(workload)
    if n == 0:
        return {
            "policy": policy,
            "total_writes": 0,
            "fsync_count": 0,
            "avg_batch_size": 0.0,
            "fsync_reduction_vs_immediate_pct": 0.0,
            "p50_latency_ms": 0.0,
            "p95_latency_ms": 0.0,
            "p99_latency_ms": 0.0,
            "max_latency_ms": 0.0,
            "sla_violation_rate_pct": 0.0,
            "peak_inflight_bytes": 0,
            "backpressure_events": 0,
            "durability_order_violations": 0,
            "epoch_chain_valid": True,
            "throughput_ops_per_sec": 0.0,
            "total_elapsed_ms": 0.0,
            "window_collapses": 0,
        }

    estimator = FsyncEstimator(cfg)
    window_policy = AdaptiveWindowPolicy(cfg)
    ledger = EpochBarrierLedger()

    pending_admission: deque[WriteRecord] = deque()
    batch: list[tuple[WriteRecord, float]] = []
    active_flushes: list[tuple[float, int, float]] = []  # (end_ms, epoch_id, start_ms)
    records_by_epoch: dict[int, list[WriteRecord]] = {}
    committed: list[CommittedRecord] = []

    idx = 0
    now = 0.0
    inflight_bytes = 0
    peak_inflight_bytes = 0
    backpressure_events = 0
    window_collapses = 0
    fsync_count = 0
    last_arrival_ms: float | None = None
    iat_ewma_ms = 0.5
    enforce_bp = policy == "adaptive_group_commit"

    def admit_ready(cur_time: float) -> None:
        nonlocal inflight_bytes, peak_inflight_bytes
        while pending_admission:
            head = pending_admission[0]
            if enforce_bp and inflight_bytes > 0 and (inflight_bytes + head.payload_bytes > cfg.max_inflight_bytes):
                break
            rec = pending_admission.popleft()
            batch.append((rec, cur_time))
            inflight_bytes += rec.payload_bytes
            if inflight_bytes > peak_inflight_bytes:
                peak_inflight_bytes = inflight_bytes

    def current_batch_deadline() -> float:
        if not batch:
            return math.inf
        oldest_admitted = batch[0][1]
        if policy == "immediate_fsync":
            return oldest_admitted
        if policy == "fixed_window":
            return oldest_admitted + cfg.fixed_window_ms
        win = window_policy.compute_window_ms(estimator, inflight_bytes, iat_ewma_ms)
        return oldest_admitted + win

    def should_flush_now(cur_time: float) -> bool:
        nonlocal window_collapses
        if not batch or len(active_flushes) >= cfg.max_concurrent_flushes:
            return False
        if policy == "immediate_fsync":
            return True
        batch_bytes = sum(r.payload_bytes for r, _ in batch)
        if len(batch) >= cfg.max_batch_records or batch_bytes >= cfg.max_batch_bytes:
            return True
        if policy == "fixed_window":
            return cur_time >= batch[0][1] + cfg.fixed_window_ms - 1e-12
        win = window_policy.compute_window_ms(estimator, inflight_bytes, iat_ewma_ms)
        if win <= 0.0:
            window_collapses += 1
            return True
        return cur_time >= batch[0][1] + win - 1e-12

    def start_flush(cur_time: float) -> None:
        nonlocal fsync_count
        if policy == "immediate_fsync":
            chosen = [batch.pop(0)]
        else:
            chosen = batch[:]
            batch.clear()
        recs = [r for r, _ in chosen]
        service_ms = _flush_service_ms(recs, cfg)
        end_ms = cur_time + service_ms
        barrier = ledger.register_epoch(recs, flush_start_ms=cur_time, predicted_end_ms=end_ms)
        ledger.attach_records(barrier.epoch_id, chosen)
        records_by_epoch[barrier.epoch_id] = recs
        heapq.heappush(active_flushes, (end_ms, barrier.epoch_id, cur_time))
        fsync_count += 1

    while idx < n or pending_admission or batch or active_flushes:
        # Step 1: admit ready writes and dispatch flushes eligible at current time.
        admit_ready(now)
        while should_flush_now(now):
            start_flush(now)
            admit_ready(now)

        if not (idx < n or pending_admission or batch or active_flushes):
            break

        # Step 2: advance simulation clock to next chronological event.
        next_arrival = workload[idx].arrival_ms if idx < n else math.inf
        next_flush_done = active_flushes[0][0] if active_flushes else math.inf
        next_deadline = (
            current_batch_deadline()
            if (batch and len(active_flushes) < cfg.max_concurrent_flushes)
            else math.inf
        )
        next_time = min(next_arrival, next_flush_done, next_deadline)
        if math.isinf(next_time):
            break
        now = max(now, next_time)

        # Step 3a: finish all flushes completing at or before now.
        while active_flushes and active_flushes[0][0] <= now + 1e-12:
            done_ms, epoch_id, start_ms = heapq.heappop(active_flushes)
            estimator.observe(done_ms - start_ms)
            released_list = ledger.complete_epoch(epoch_id, done_ms)
            for ready_barrier, rec_list in released_list:
                inflight_bytes -= ready_barrier.batch_bytes
                committed.extend(rec_list)

        # Step 3b: admit queued records freed by completed epochs.
        admit_ready(now)

        # Step 3c: ingest arrivals at or before now.
        while idx < n and workload[idx].arrival_ms <= now + 1e-12:
            rec = workload[idx]
            idx += 1
            if last_arrival_ms is not None:
                gap = max(0.0, rec.arrival_ms - last_arrival_ms)
                iat_ewma_ms = 0.8 * iat_ewma_ms + 0.2 * gap
            last_arrival_ms = rec.arrival_ms
            if enforce_bp and inflight_bytes > 0 and (inflight_bytes + rec.payload_bytes > cfg.max_inflight_bytes):
                backpressure_events += 1
            pending_admission.append(rec)
        admit_ready(now)

    # Compute exact durability-order violations against monotonic LSN and non-decreasing durable time.
    order_violations = 0
    for i in range(1, len(committed)):
        prev_c = committed[i - 1]
        cur_c = committed[i]
        if cur_c.lsn != prev_c.lsn + 1 or cur_c.durable_at_ms + 1e-9 < prev_c.durable_at_ms:
            order_violations += 1
    if len(committed) != n or (committed and committed[0].lsn != 1):
        order_violations += abs(n - len(committed))

    latencies = [c.latency_ms for c in committed]
    sla_violations = sum(1 for lat in latencies if lat > cfg.sla_p99_ms)
    total_elapsed_ms = max(c.durable_at_ms for c in committed) - workload[0].arrival_ms
    throughput = (n / (total_elapsed_ms / 1000.0)) if total_elapsed_ms > 0.0 else 0.0
    base_fsyncs = immediate_fsync_count if immediate_fsync_count is not None else n
    reduction_pct = ((base_fsyncs - fsync_count) / base_fsyncs * 100.0) if base_fsyncs > 0 else 0.0

    return {
        "policy": policy,
        "total_writes": n,
        "fsync_count": fsync_count,
        "avg_batch_size": round(n / max(1, fsync_count), 2),
        "fsync_reduction_vs_immediate_pct": round(reduction_pct, 2),
        "p50_latency_ms": round(_percentile(latencies, 50.0), 3),
        "p95_latency_ms": round(_percentile(latencies, 95.0), 3),
        "p99_latency_ms": round(_percentile(latencies, 99.0), 3),
        "max_latency_ms": round(max(latencies), 3),
        "sla_violation_rate_pct": round(sla_violations / n * 100.0, 2),
        "peak_inflight_bytes": peak_inflight_bytes,
        "backpressure_events": backpressure_events,
        "durability_order_violations": order_violations,
        "epoch_chain_valid": verify_epoch_chain(ledger.released_barriers, records_by_epoch),
        "throughput_ops_per_sec": round(throughput, 1),
        "total_elapsed_ms": round(total_elapsed_ms, 2),
        "window_collapses": window_collapses,
    }
