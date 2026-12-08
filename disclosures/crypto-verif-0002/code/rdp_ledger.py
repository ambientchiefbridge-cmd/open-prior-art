# Copyright 2026 ambientchiefbridge-cmd
# Licensed under the Apache License, Version 2.0 (see repository LICENSE).
"""Hierarchical Renyi Differential Privacy (RDP) Budget Ledger with Atomic
Two-Phase Reservation Leases, Data-Touch Barrier, Zero-Leakage Pre-Touch Rollback,
Conservative Crash Reclamation, and SHA-256 Hash-Chained Audit Log.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
import threading
import time
from typing import Iterable, Sequence

import numpy as np

DEFAULT_ORDERS: tuple[float, ...] = (
    1.25, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0,
    12.0, 16.0, 20.0, 24.0, 32.0, 48.0, 64.0, 128.0,
)


class BudgetExhaustedError(RuntimeError):
    """Raised when a budget reservation would breach a node or ancestor ceiling."""


class RollbackForbiddenError(RuntimeError):
    """Raised when attempting zero-leakage rollback after private data access."""


class LeaseStateError(RuntimeError):
    """Raised on invalid lease state transition or unknown lease identifier."""


def _logsumexp(values: Sequence[float]) -> float:
    if not values:
        return -math.inf
    m = max(values)
    if m == -math.inf:
        return -math.inf
    s = sum(math.exp(v - m) for v in values)
    return m + math.log(s)


def rdp_gaussian(sigma_rel: float, orders: Sequence[float] = DEFAULT_ORDERS) -> np.ndarray:
    """Exact RDP vector of Gaussian mechanism with relative noise sigma / sensitivity."""
    if sigma_rel <= 0.0:
        raise ValueError("sigma_rel must be > 0")
    denom = 2.0 * sigma_rel * sigma_rel
    return np.array([float(a) / denom for a in orders], dtype=np.float64)


def rdp_laplace(scale_rel: float, orders: Sequence[float] = DEFAULT_ORDERS) -> np.ndarray:
    """Exact numerically stable RDP vector of Laplace mechanism (Mironov 2017, Prop. 4)."""
    if scale_rel <= 0.0:
        raise ValueError("scale_rel must be > 0")
    lam = 1.0 / scale_rel
    out = np.empty(len(orders), dtype=np.float64)
    for idx, alpha in enumerate(orders):
        a = float(alpha)
        if a <= 1.0:
            raise ValueError("Renyi order must exceed 1.0")
        t1 = math.log(a / (2.0 * a - 1.0)) + (a - 1.0) * lam
        t2 = math.log((a - 1.0) / (2.0 * a - 1.0)) - a * lam
        out[idx] = _logsumexp((t1, t2)) / (a - 1.0)
    return out


def _subsampled_gaussian_int(q: float, sigma_rel: float, alpha_int: int) -> float:
    """Exact integer-order Poisson-subsampled Gaussian RDP (Mironov-Talwar-Zhang 2019)."""
    if q >= 1.0:
        return float(alpha_int) / (2.0 * sigma_rel * sigma_rel)
    if q <= 0.0:
        return 0.0
    log_q = math.log(q)
    log_1mq = math.log1p(-q)
    inv_2s2 = 1.0 / (2.0 * sigma_rel * sigma_rel)
    lg_a1 = math.lgamma(alpha_int + 1)
    terms: list[float] = []
    for k in range(alpha_int + 1):
        log_binom = lg_a1 - math.lgamma(k + 1) - math.lgamma(alpha_int - k + 1)
        log_moment = (k * (k - 1)) * inv_2s2
        terms.append(log_binom + (alpha_int - k) * log_1mq + k * log_q + log_moment)
    return _logsumexp(terms) / (alpha_int - 1.0)


def rdp_subsampled_gaussian(
    q: float,
    sigma_rel: float,
    orders: Sequence[float] = DEFAULT_ORDERS,
) -> np.ndarray:
    """Sound Poisson-subsampled Gaussian RDP across integer and fractional orders."""
    if not (0.0 < q <= 1.0):
        raise ValueError("subsampling rate q must lie in (0, 1]")
    if sigma_rel <= 0.0:
        raise ValueError("sigma_rel must be > 0")
    out = np.empty(len(orders), dtype=np.float64)
    cache_int: dict[int, float] = {}

    def get_int(ai: int) -> float:
        if ai not in cache_int:
            cache_int[ai] = _subsampled_gaussian_int(q, sigma_rel, ai)
        return cache_int[ai]

    for idx, alpha in enumerate(orders):
        a = float(alpha)
        if a <= 1.0:
            raise ValueError("Renyi order must exceed 1.0")
        if abs(a - round(a)) < 1e-12:
            out[idx] = get_int(int(round(a)))
        elif a < 2.0:
            # Monotonicity of Renyi divergence gives D_alpha <= D_2, capped by full Gaussian
            d2 = get_int(2)
            full_g = a / (2.0 * sigma_rel * sigma_rel)
            out[idx] = min(d2, full_g)
        else:
            lo = int(math.floor(a))
            hi = int(math.ceil(a))
            f = a - lo
            cgf_interp = (1.0 - f) * ((lo - 1.0) * get_int(lo)) + f * ((hi - 1.0) * get_int(hi))
            out[idx] = cgf_interp / (a - 1.0)
    return out


def rdp_to_eps(
    rdp_vec: np.ndarray,
    delta: float,
    orders: Sequence[float] = DEFAULT_ORDERS,
    method: str = "balle2020",
) -> tuple[float, float]:
    """Convert an RDP curve into minimum (epsilon, best_order) for fixed delta."""
    if not (0.0 < delta < 1.0):
        raise ValueError("delta must lie in (0, 1)")
    if len(rdp_vec) != len(orders):
        raise ValueError("rdp_vec length mismatch with orders")
    if float(np.max(rdp_vec)) <= 0.0:
        return 0.0, float(orders[0])

    log_delta = math.log(delta)
    best_eps = math.inf
    best_order = float(orders[0])
    for idx, alpha in enumerate(orders):
        a = float(alpha)
        r = float(rdp_vec[idx])
        if method == "mironov2017":
            cand = r - log_delta / (a - 1.0)
        elif method == "balle2020":
            # Balle et al. (2020) Theorem 21 tight hypothesis-testing conversion
            cand = r + math.log((a - 1.0) / a) - (log_delta + math.log(a)) / (a - 1.0)
        else:
            raise ValueError(f"Unknown conversion method: {method!r}")
        cand = max(0.0, cand)
        if cand < best_eps:
            best_eps = cand
            best_order = a
    return best_eps, best_order


@dataclass
class BudgetNode:
    node_id: str
    parent_id: str | None
    eps_max: float
    delta: float
    composition: str  # "sequential" or "parallel"
    n_orders: int
    children: list[str] = field(default_factory=list)
    committed_rdp: np.ndarray = field(init=False)
    reserved_rdp: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        if self.composition not in ("sequential", "parallel"):
            raise ValueError("composition must be 'sequential' or 'parallel'")
        self.committed_rdp = np.zeros(self.n_orders, dtype=np.float64)
        self.reserved_rdp = np.zeros(self.n_orders, dtype=np.float64)


@dataclass
class BudgetLease:
    lease_id: str
    node_id: str
    rdp_vec: np.ndarray
    created_at_s: float
    expires_at_s: float
    query_tag: str = ""
    state: str = "RESERVED"  # RESERVED | DATA_TOUCHED | COMMITTED | ROLLED_BACK | EXPIRED_ROLLED_BACK | EXPIRED_COMMITTED_CONSERVATIVE
    data_touched: bool = False


@dataclass(frozen=True)
class LedgerEntry:
    seq: int
    event: str
    lease_id: str
    node_id: str
    state: str
    data_touched: bool
    rdp_sha256: str
    root_eps_after: float
    timestamp_s: float
    prev_hash: str
    entry_hash: str


class HierarchicalRDPLedger:
    """Thread-safe hierarchical RDP odometer with two-phase leases and hash-chained log."""

    def __init__(
        self,
        root_eps_max: float,
        root_delta: float = 1e-6,
        root_composition: str = "parallel",
        orders: Sequence[float] = DEFAULT_ORDERS,
        conversion_method: str = "balle2020",
    ) -> None:
        self.orders = tuple(float(a) for a in orders)
        self.n_orders = len(self.orders)
        self.conversion_method = conversion_method
        self._lock = threading.RLock()
        self._nodes: dict[str, BudgetNode] = {
            "root": BudgetNode(
                node_id="root",
                parent_id=None,
                eps_max=float(root_eps_max),
                delta=float(root_delta),
                composition=root_composition,
                n_orders=self.n_orders,
            )
        }
        self._leases: dict[str, BudgetLease] = {}
        self._lease_counter = 0
        self._audit_log: list[LedgerEntry] = []
        self._last_hash = "0" * 64
        self.pre_touch_rollbacks = 0
        self.post_touch_commits = 0
        self.post_touch_crash_commits = 0

    def add_node(
        self,
        node_id: str,
        parent_id: str,
        eps_max: float,
        delta: float | None = None,
        composition: str = "sequential",
    ) -> None:
        with self._lock:
            if node_id in self._nodes:
                raise ValueError(f"Duplicate node_id: {node_id!r}")
            if parent_id not in self._nodes:
                raise KeyError(f"Missing parent_id: {parent_id!r}")
            parent = self._nodes[parent_id]
            use_delta = parent.delta if delta is None else float(delta)
            self._nodes[node_id] = BudgetNode(
                node_id=node_id,
                parent_id=parent_id,
                eps_max=float(eps_max),
                delta=use_delta,
                composition=composition,
                n_orders=self.n_orders,
            )
            parent.children.append(node_id)

    def _effective_rdp(self, node_id: str, override: dict[str, np.ndarray] | None = None) -> np.ndarray:
        if override and node_id in override:
            return override[node_id]
        node = self._nodes[node_id]
        own = node.committed_rdp + node.reserved_rdp
        if not node.children:
            return own
        child_vecs = [self._effective_rdp(cid, override) for cid in node.children]
        if node.composition == "sequential":
            agg = np.sum(child_vecs, axis=0)
        else:
            agg = np.max(child_vecs, axis=0)
        return own + agg

    def _committed_rdp(self, node_id: str) -> np.ndarray:
        node = self._nodes[node_id]
        own = node.committed_rdp.copy()
        if not node.children:
            return own
        child_vecs = [self._committed_rdp(cid) for cid in node.children]
        agg = np.sum(child_vecs, axis=0) if node.composition == "sequential" else np.max(child_vecs, axis=0)
        return own + agg

    def current_eps(self, node_id: str = "root", committed_only: bool = False) -> float:
        with self._lock:
            vec = self._committed_rdp(node_id) if committed_only else self._effective_rdp(node_id)
            eps, _ = rdp_to_eps(vec, self._nodes[node_id].delta, self.orders, self.conversion_method)
            return eps

    def _append_audit(
        self,
        event: str,
        lease_id: str,
        node_id: str,
        state: str,
        data_touched: bool,
        rdp_vec: np.ndarray,
        ts: float,
    ) -> None:
        rdp_hash = hashlib.sha256(np.asarray(rdp_vec, dtype=np.float64).tobytes()).hexdigest()
        root_eps, _ = rdp_to_eps(
            self._effective_rdp("root"),
            self._nodes["root"].delta,
            self.orders,
            self.conversion_method,
        )
        seq = len(self._audit_log)
        payload = json.dumps(
            {
                "seq": seq,
                "event": event,
                "lease_id": lease_id,
                "node_id": node_id,
                "state": state,
                "data_touched": data_touched,
                "rdp_sha256": rdp_hash,
                "root_eps_after": round(root_eps, 12),
                "timestamp_s": round(ts, 6),
                "prev_hash": self._last_hash,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        ehash = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        self._audit_log.append(
            LedgerEntry(
                seq=seq,
                event=event,
                lease_id=lease_id,
                node_id=node_id,
                state=state,
                data_touched=data_touched,
                rdp_sha256=rdp_hash,
                root_eps_after=round(root_eps, 12),
                timestamp_s=round(ts, 6),
                prev_hash=self._last_hash,
                entry_hash=ehash,
            )
        )
        self._last_hash = ehash

    def verify_audit_chain(self) -> bool:
        """Recompute SHA-256 chain from genesis across all recorded ledger entries."""
        with self._lock:
            prev = "0" * 64
            for seq, entry in enumerate(self._audit_log):
                if entry.seq != seq or entry.prev_hash != prev:
                    return False
                payload = json.dumps(
                    {
                        "seq": entry.seq,
                        "event": entry.event,
                        "lease_id": entry.lease_id,
                        "node_id": entry.node_id,
                        "state": entry.state,
                        "data_touched": entry.data_touched,
                        "rdp_sha256": entry.rdp_sha256,
                        "root_eps_after": entry.root_eps_after,
                        "timestamp_s": entry.timestamp_s,
                        "prev_hash": prev,
                    },
                    sort_keys=True,
                    separators=(",", ":"),
                )
                expected = hashlib.sha256(payload.encode("utf-8")).hexdigest()
                if entry.entry_hash != expected:
                    return False
                prev = entry.entry_hash
            return True

    def audit_entries(self) -> list[LedgerEntry]:
        with self._lock:
            return list(self._audit_log)

    def reserve_lease(
        self,
        node_id: str,
        rdp_vec: np.ndarray,
        ttl_s: float = 30.0,
        now_s: float | None = None,
        query_tag: str = "",
    ) -> str:
        """Phase 1: Atomically verify node + all ancestors and lock a budget lease."""
        vec = np.asarray(rdp_vec, dtype=np.float64)
        if vec.shape != (self.n_orders,) or not np.all(np.isfinite(vec)) or np.any(vec < 0.0):
            raise ValueError("Invalid non-negative finite rdp_vec expected")
        if ttl_s <= 0.0:
            raise ValueError("ttl_s must be > 0")
        ts = time.monotonic() if now_s is None else float(now_s)

        with self._lock:
            if node_id not in self._nodes:
                raise KeyError(f"Unknown budget node: {node_id!r}")

            # Propagate tentative effective RDP up from node_id to root
            overrides: dict[str, np.ndarray] = {}
            cur_id: str | None = node_id
            while cur_id is not None:
                node = self._nodes[cur_id]
                if cur_id == node_id:
                    cand_vec = self._effective_rdp(cur_id) + vec
                else:
                    child_vecs = [self._effective_rdp(cid, overrides) for cid in node.children]
                    agg = (
                        np.sum(child_vecs, axis=0)
                        if node.composition == "sequential"
                        else np.max(child_vecs, axis=0)
                    )
                    cand_vec = node.committed_rdp + node.reserved_rdp + agg
                cand_eps, _ = rdp_to_eps(cand_vec, node.delta, self.orders, self.conversion_method)
                if cand_eps > node.eps_max + 1e-12:
                    raise BudgetExhaustedError(
                        f"Node {cur_id!r} cap exceeded ({cand_eps:.6f} > {node.eps_max:.6f})"
                    )
                overrides[cur_id] = cand_vec
                cur_id = node.parent_id

            # Commit reservation phase
            self._lease_counter += 1
            lid = f"lease-{self._lease_counter:06d}"
            self._nodes[node_id].reserved_rdp += vec
            lease = BudgetLease(
                lease_id=lid,
                node_id=node_id,
                rdp_vec=vec.copy(),
                created_at_s=ts,
                expires_at_s=ts + ttl_s,
                query_tag=query_tag,
                state="RESERVED",
                data_touched=False,
            )
            self._leases[lid] = lease
            self._append_audit("RESERVE", lid, node_id, lease.state, False, vec, ts)
            return lid

    def mark_data_touched(self, lease_id: str, now_s: float | None = None) -> None:
        """Irreversible barrier before touching private data: forbids rollback."""
        ts = time.monotonic() if now_s is None else float(now_s)
        with self._lock:
            lease = self._leases.get(lease_id)
            if lease is None:
                raise LeaseStateError(f"Unknown lease: {lease_id!r}")
            if lease.state != "RESERVED":
                raise LeaseStateError(f"Cannot mark_data_touched from state {lease.state!r}")
            lease.data_touched = True
            lease.state = "DATA_TOUCHED"
            self._append_audit("TOUCH_DATA", lease_id, lease.node_id, lease.state, True, lease.rdp_vec, ts)

    def rollback_lease(self, lease_id: str, now_s: float | None = None) -> None:
        """Zero-leakage rollback permitted strictly while data_touched == False."""
        ts = time.monotonic() if now_s is None else float(now_s)
        with self._lock:
            lease = self._leases.get(lease_id)
            if lease is None:
                raise LeaseStateError(f"Unknown lease: {lease_id!r}")
            if lease.data_touched or lease.state == "DATA_TOUCHED":
                raise RollbackForbiddenError(
                    f"Rollback forbidden for {lease_id}: private data was already accessed"
                )
            if lease.state != "RESERVED":
                raise LeaseStateError(f"Cannot rollback lease in state {lease.state!r}")
            node = self._nodes[lease.node_id]
            node.reserved_rdp = np.maximum(0.0, node.reserved_rdp - lease.rdp_vec)
            lease.state = "ROLLED_BACK"
            self.pre_touch_rollbacks += 1
            self._append_audit("ROLLBACK", lease_id, lease.node_id, lease.state, False, lease.rdp_vec, ts)

    def commit_lease(self, lease_id: str, now_s: float | None = None) -> None:
        """Finalize budget spend permanently upon query completion."""
        ts = time.monotonic() if now_s is None else float(now_s)
        with self._lock:
            lease = self._leases.get(lease_id)
            if lease is None:
                raise LeaseStateError(f"Unknown lease: {lease_id!r}")
            if lease.state not in ("RESERVED", "DATA_TOUCHED"):
                raise LeaseStateError(f"Cannot commit lease in state {lease.state!r}")
            node = self._nodes[lease.node_id]
            node.reserved_rdp = np.maximum(0.0, node.reserved_rdp - lease.rdp_vec)
            node.committed_rdp += lease.rdp_vec
            if lease.data_touched:
                self.post_touch_commits += 1
            lease.state = "COMMITTED"
            self._append_audit(
                "COMMIT",
                lease_id,
                lease.node_id,
                lease.state,
                lease.data_touched,
                lease.rdp_vec,
                ts,
            )

    def reap_expired_leases(self, now_s: float | None = None) -> dict[str, int]:
        """Sweep expired leases: pre-touch expires cleanly, post-touch commits conservatively."""
        ts = time.monotonic() if now_s is None else float(now_s)
        rolled = 0
        committed = 0
        with self._lock:
            for lid, lease in list(self._leases.items()):
                if lease.state not in ("RESERVED", "DATA_TOUCHED"):
                    continue
                if ts < lease.expires_at_s:
                    continue
                node = self._nodes[lease.node_id]
                node.reserved_rdp = np.maximum(0.0, node.reserved_rdp - lease.rdp_vec)
                if not lease.data_touched:
                    lease.state = "EXPIRED_ROLLED_BACK"
                    self.pre_touch_rollbacks += 1
                    rolled += 1
                    self._append_audit("REAP_ROLLBACK", lid, lease.node_id, lease.state, False, lease.rdp_vec, ts)
                else:
                    node.committed_rdp += lease.rdp_vec
                    lease.state = "EXPIRED_COMMITTED_CONSERVATIVE"
                    self.post_touch_crash_commits += 1
                    committed += 1
                    self._append_audit("REAP_COMMIT", lid, lease.node_id, lease.state, True, lease.rdp_vec, ts)
        return {"rolled_back": rolled, "conservative_committed": committed}


class NaiveCheckThenActAccountant:
    """Unsynchronized baseline illustrating concurrent TOCTOU budget overspend."""

    def __init__(self, root_eps_max: float, root_delta: float = 1e-6) -> None:
        self.root_eps_max = float(root_eps_max)
        self.root_delta = float(root_delta)
        self.rdp_sum = np.zeros(len(DEFAULT_ORDERS), dtype=np.float64)
        self.committed = 0

    def try_run_query(
        self,
        rdp_vec: np.ndarray,
        pre_touch_abort: bool = False,
        post_touch_crash: bool = False,
        prepare_delay_s: float = 0.0008,
    ) -> bool:
        # Non-atomic check outside any lock
        snap = self.rdp_sum.copy()
        cand_eps, _ = rdp_to_eps(snap + rdp_vec, self.root_delta)
        if cand_eps > self.root_eps_max + 1e-12:
            return False
        if prepare_delay_s > 0.0:
            time.sleep(prepare_delay_s)
        if pre_touch_abort:
            return False
        # Non-atomic commit overwrites / accumulates concurrently passed checks
        self.rdp_sum = self.rdp_sum + rdp_vec
        if not post_touch_crash:
            self.committed += 1
        return not post_touch_crash

    def current_eps(self) -> float:
        eps, _ = rdp_to_eps(self.rdp_sum, self.root_delta)
        return eps


class BasicCompositionLockAccountant:
    """Atomic baseline using basic linear (eps, delta) composition without RDP or parallel shards."""

    def __init__(self, root_eps_max: float, root_delta: float = 1e-6) -> None:
        self.root_eps_max = float(root_eps_max)
        self.root_delta = float(root_delta)
        self._lock = threading.Lock()
        self.eps_spent = 0.0
        self.committed = 0

    def try_run_query(
        self,
        rdp_vec: np.ndarray,
        per_query_delta: float = 1e-8,
        pre_touch_abort: bool = False,
        post_touch_crash: bool = False,
    ) -> bool:
        q_eps, _ = rdp_to_eps(rdp_vec, per_query_delta)
        with self._lock:
            if self.eps_spent + q_eps > self.root_eps_max + 1e-12:
                return False
            if pre_touch_abort:
                return False
            self.eps_spent += q_eps
            if not post_touch_crash:
                self.committed += 1
            return not post_touch_crash


class FlatRDPLockAccountant:
    """Atomic flat RDP baseline lacking hierarchical parallel composition and pre-touch rollback."""

    def __init__(self, root_eps_max: float, root_delta: float = 1e-6) -> None:
        self.root_eps_max = float(root_eps_max)
        self.root_delta = float(root_delta)
        self._lock = threading.Lock()
        self.rdp_sum = np.zeros(len(DEFAULT_ORDERS), dtype=np.float64)
        self.committed = 0
        self.wasted_pre_touch_aborts = 0

    def try_run_query(
        self,
        rdp_vec: np.ndarray,
        pre_touch_abort: bool = False,
        post_touch_crash: bool = False,
    ) -> bool:
        with self._lock:
            cand_eps, _ = rdp_to_eps(self.rdp_sum + rdp_vec, self.root_delta)
            if cand_eps > self.root_eps_max + 1e-12:
                return False
            # Without two-phase leases, upfront debit wastes budget on pre-touch aborts
            self.rdp_sum += rdp_vec
            if pre_touch_abort:
                self.wasted_pre_touch_aborts += 1
                return False
            if not post_touch_crash:
                self.committed += 1
            return not post_touch_crash

    def current_eps(self) -> float:
        with self._lock:
            eps, _ = rdp_to_eps(self.rdp_sum, self.root_delta)
            return eps
