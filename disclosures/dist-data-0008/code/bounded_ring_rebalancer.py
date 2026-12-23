# SPDX-License-Identifier: Apache-2.0
"""Consistent-hashing partition rebalancer with migration quotas and tail-latency hysteresis.

Pure Python 3.12+ standard-library simulator comparing:
1. ketama_standard: classic ring hashing (64 virtual ring points per node), unconstrained.
2. unconstrained_bounded_load: (1 + eps) bounded-load HRW placement, immediate migration.
3. quota_hysteresis_rebalancer: bounded-load target placement gated by dual-threshold
   skew hysteresis, EWMA tail-latency backpressure, and strict per-epoch cluster/node/vnode
   transfer ceilings.
"""
from __future__ import annotations

import bisect
from collections import defaultdict
from dataclasses import dataclass
import hashlib
import math
import random
from typing import Any

_MASK_64 = (1 << 64) - 1


def hash_u64(label: str) -> int:
    """Return a deterministic unsigned 64-bit SHA-256 hash."""
    return int.from_bytes(hashlib.sha256(label.encode("utf-8")).digest()[:8], "big") & _MASK_64


@dataclass(frozen=True)
class RebalancerConfig:
    num_vnodes: int = 512
    ketama_vnodes_per_node: int = 64
    load_epsilon: float = 0.12
    cluster_byte_budget_mb: float = 240.0
    node_bw_cap_mb: float = 96.0
    vnode_quota_per_epoch: int = 16
    skew_high: float = 1.24
    skew_low: float = 1.14
    hysteresis_hold_epochs: int = 2
    p99_soft_ms: float = 28.0
    p99_resume_ms: float = 34.0
    p99_hard_ms: float = 45.0
    ewma_alpha: float = 0.35
    base_p99_ms: float = 10.0
    load_latency_coeff: float = 18.0
    mig_latency_coeff: float = 30.0
    node_capacity_qps: float = 1200.0

    def __post_init__(self) -> None:
        if self.num_vnodes < 16:
            raise ValueError("num_vnodes must be >= 16")
        if self.ketama_vnodes_per_node < 4:
            raise ValueError("ketama_vnodes_per_node must be >= 4")
        if not (0.0 < self.load_epsilon <= 1.0):
            raise ValueError("load_epsilon must be in (0, 1.0]")
        if self.cluster_byte_budget_mb <= 0.0 or self.node_bw_cap_mb <= 0.0:
            raise ValueError("byte budgets must be positive")
        if self.vnode_quota_per_epoch < 1:
            raise ValueError("vnode_quota_per_epoch must be >= 1")
        if not (1.0 + self.load_epsilon < self.skew_low < self.skew_high):
            raise ValueError("must satisfy 1.0 + load_epsilon < skew_low < skew_high")
        if self.hysteresis_hold_epochs < 1:
            raise ValueError("hysteresis_hold_epochs must be >= 1")
        if not (0.0 < self.p99_soft_ms < self.p99_resume_ms < self.p99_hard_ms):
            raise ValueError("must satisfy 0 < p99_soft_ms < p99_resume_ms < p99_hard_ms")
        if not (0.0 < self.ewma_alpha <= 1.0):
            raise ValueError("ewma_alpha must be in (0, 1.0]")
        if self.node_capacity_qps <= 0.0 or self.base_p99_ms <= 0.0:
            raise ValueError("node_capacity_qps and base_p99_ms must be positive")


@dataclass(frozen=True)
class VNodeState:
    vnode_id: int
    token: int
    key_count: int
    size_mb: float
    base_qps: float


@dataclass
class EpochMetrics:
    epoch: int
    phase: str
    mode: str
    latency_paused: bool
    active_nodes: int
    draining_remaining_vnodes: int
    vnodes_moved: int
    keys_moved: int
    cluster_mig_mb: float
    max_node_mig_mb: float
    budget_exceeded: bool
    skew_ratio: float
    p99_ms: float
    total_keys_stored: int


@dataclass
class SimulationResult:
    policy: str
    epochs: list[EpochMetrics]
    total_keys_expected: int
    drain_events: dict[str, int]
    drain_completion_epoch: dict[str, int | None]

    def summary(self) -> dict[str, Any]:
        total_keys_moved = sum(e.keys_moved for e in self.epochs)
        total_vnodes_moved = sum(e.vnodes_moved for e in self.epochs)
        total_mig_mb = sum(e.cluster_mig_mb for e in self.epochs)
        peak_epoch_mb = max(e.cluster_mig_mb for e in self.epochs)
        peak_node_mb = max(e.max_node_mig_mb for e in self.epochs)
        exceed_epochs = sum(1 for e in self.epochs if e.budget_exceeded)
        peak_p99 = max(e.p99_ms for e in self.epochs)
        burst_p99s = [e.p99_ms for e in self.epochs if e.phase == "burst_and_drain"]
        mean_burst_p99 = sum(burst_p99s) / max(1, len(burst_p99s))
        wobble_keys = sum(e.keys_moved for e in self.epochs if e.phase in ("wobble", "wobble_recover"))
        steady_end = [e.skew_ratio for e in self.epochs if e.phase == "steady_final"]
        final_skew = max(steady_end) if steady_end else self.epochs[-1].skew_ratio
        conservation_ok = all(e.total_keys_stored == self.total_keys_expected for e in self.epochs)
        drain_lags = {
            nid: (self.drain_completion_epoch[nid] - start_ep if self.drain_completion_epoch[nid] is not None else None)
            for nid, start_ep in self.drain_events.items()
        }
        return {
            "policy": self.policy,
            "total_vnodes_moved": total_vnodes_moved,
            "total_keys_moved": total_keys_moved,
            "total_mig_mb": round(total_mig_mb, 2),
            "peak_epoch_mig_mb": round(peak_epoch_mb, 2),
            "peak_node_mig_mb": round(peak_node_mb, 2),
            "budget_exceedance_epochs": exceed_epochs,
            "peak_p99_ms": round(peak_p99, 2),
            "mean_burst_p99_ms": round(mean_burst_p99, 2),
            "wobble_window_keys_moved": wobble_keys,
            "steady_final_max_skew": round(final_skew, 4),
            "drain_completion_lags": drain_lags,
            "key_conservation_ok": conservation_ok,
        }


def build_vnode_ring(num_vnodes: int) -> list[int]:
    """Build deterministic evenly spaced 64-bit partition slot tokens."""
    step = (1 << 64) // num_vnodes
    return [i * step for i in range(num_vnodes)]


def route_key_to_vnode(key_id: str, vnode_tokens: list[int]) -> int:
    """Route a key to a virtual node slot in O(log M)."""
    h = hash_u64(key_id)
    idx = bisect.bisect_right(vnode_tokens, h) - 1
    return idx if idx >= 0 else len(vnode_tokens) - 1


def generate_synthetic_keyspace(
    num_keys: int = 12000,
    num_vnodes: int = 512,
    seed: int = 20261223,
) -> tuple[list[int], list[VNodeState]]:
    """Generate synthetic keys mapped to vnodes with Zipfian hotness and variable sizes."""
    rng = random.Random(seed)
    tokens = build_vnode_ring(num_vnodes)
    counts = [0] * num_vnodes
    sizes = [0.0] * num_vnodes
    qps = [0.0] * num_vnodes
    for k in range(num_keys):
        vid = route_key_to_vnode(f"obj-{k:06d}", tokens)
        counts[vid] += 1
        sizes[vid] += rng.uniform(0.08, 0.22)
        qps[vid] += rng.uniform(0.25, 0.60)
    # Mild persistent Zipf-like skew across hot vnodes
    for vid in range(num_vnodes):
        rank = (hash_u64(f"hot-{seed}-{vid}") % num_vnodes) + 1
        qps[vid] *= 1.0 + (2.5 / math.sqrt(rank))
    vnodes = [
        VNodeState(
            vnode_id=i,
            token=tokens[i],
            key_count=counts[i],
            size_mb=round(sizes[i], 3),
            base_qps=round(qps[i], 3),
        )
        for i in range(num_vnodes)
    ]
    return tokens, vnodes


def _hrw_order(vnode_id: int, active_nodes: list[str]) -> list[str]:
    return sorted(active_nodes, key=lambda nid: hash_u64(f"hrw:{vnode_id}:{nid}"), reverse=True)


def compute_target_owners(
    vnodes: list[VNodeState],
    vnode_loads: list[float],
    active_nodes: list[str],
    load_epsilon: float,
) -> dict[int, str]:
    """Compute bounded-load HRW placement over active nodes with cap (1 + eps) * mean."""
    if not active_nodes:
        raise ValueError("cannot place vnodes with zero active nodes")
    sorted_active = sorted(active_nodes)
    total_load = sum(vnode_loads)
    mean_load = total_load / len(sorted_active)
    cap = (1.0 + load_epsilon) * mean_load
    node_load: dict[str, float] = {n: 0.0 for n in sorted_active}
    target: dict[int, str] = {}
    for vn in vnodes:
        ld = vnode_loads[vn.vnode_id]
        prefs = _hrw_order(vn.vnode_id, sorted_active)
        chosen: str | None = None
        for cand in prefs:
            if node_load[cand] + ld <= cap + 1e-9:
                chosen = cand
                break
        if chosen is None:
            chosen = min(sorted_active, key=lambda n: (node_load[n], n))
        target[vn.vnode_id] = chosen
        node_load[chosen] += ld
    return target


def _compute_skew(node_loads: dict[str, float], active_nodes: list[str]) -> float:
    if not active_nodes:
        return 1.0
    vals = [node_loads.get(n, 0.0) for n in active_nodes]
    mean = sum(vals) / len(vals)
    if mean <= 1e-9:
        return 1.0
    return max(vals) / mean


def _compute_cluster_p99(
    node_loads: dict[str, float],
    node_mig_mb: dict[str, float],
    all_nodes: list[str],
    cfg: RebalancerConfig,
) -> float:
    worst = cfg.base_p99_ms
    for nid in all_nodes:
        ld = node_loads.get(nid, 0.0)
        mb = node_mig_mb.get(nid, 0.0)
        if ld <= 0.0 and mb <= 0.0:
            continue
        util = ld / cfg.node_capacity_qps
        mig_ratio = mb / cfg.node_bw_cap_mb
        p99 = cfg.base_p99_ms + cfg.load_latency_coeff * (util * util) + cfg.mig_latency_coeff * (mig_ratio * mig_ratio)
        if p99 > worst:
            worst = p99
    return worst


class HysteresisGate:
    """Dual-threshold skew hysteresis and EWMA tail-latency backpressure controller."""

    def __init__(self, cfg: RebalancerConfig) -> None:
        self.cfg = cfg
        self.mode: str = "STEADY"
        self.high_skew_streak: int = 0
        self.latency_paused: bool = False
        self.smoothed_p99_ms: float = cfg.base_p99_ms

    def observe_p99(self, measured_p99_ms: float) -> None:
        a = self.cfg.ewma_alpha
        self.smoothed_p99_ms = a * measured_p99_ms + (1.0 - a) * self.smoothed_p99_ms

    def plan_budgets(
        self,
        skew_ratio: float,
        draining_vnodes: int,
        has_empty_active_node: bool,
    ) -> tuple[str, float, float, int]:
        """Return (mode, cluster_byte_budget_mb, node_bw_cap_mb, max_vnode_moves)."""
        cfg = self.cfg
        # Update skew hysteresis state machine
        if draining_vnodes > 0 or has_empty_active_node:
            self.mode = "REBALANCING"
            self.high_skew_streak = 0
        elif self.mode == "STEADY":
            if skew_ratio > cfg.skew_high:
                self.high_skew_streak += 1
                if self.high_skew_streak >= cfg.hysteresis_hold_epochs:
                    self.mode = "REBALANCING"
            else:
                self.high_skew_streak = 0
        else:
            if skew_ratio <= cfg.skew_low:
                self.mode = "STEADY"
                self.high_skew_streak = 0

        # Update tail-latency pause latch with hysteresis band [p99_resume_ms, p99_hard_ms]
        if self.latency_paused:
            if self.smoothed_p99_ms <= cfg.p99_resume_ms:
                self.latency_paused = False
        elif self.smoothed_p99_ms >= cfg.p99_hard_ms:
            self.latency_paused = True

        if self.mode == "STEADY" and draining_vnodes == 0:
            return self.mode, 0.0, 0.0, 0

        if self.latency_paused:
            # Pause optional rebalancing; allow at most 1 emergency drain vnode within node cap
            if draining_vnodes > 0:
                return self.mode, min(cfg.cluster_byte_budget_mb, cfg.node_bw_cap_mb), cfg.node_bw_cap_mb, 1
            return self.mode, 0.0, 0.0, 0

        if self.smoothed_p99_ms > cfg.p99_soft_ms:
            span = cfg.p99_hard_ms - cfg.p99_soft_ms
            scale = max(0.15, (cfg.p99_hard_ms - self.smoothed_p99_ms) / span)
            c_bud = cfg.cluster_byte_budget_mb * scale
            n_bud = cfg.node_bw_cap_mb * max(0.35, scale)
            q_bud = max(1, int(math.floor(cfg.vnode_quota_per_epoch * scale)))
            return self.mode, c_bud, n_bud, q_bud

        return self.mode, cfg.cluster_byte_budget_mb, cfg.node_bw_cap_mb, cfg.vnode_quota_per_epoch


class _KetamaRing:
    def __init__(self, vnodes_per_node: int) -> None:
        self.vnodes_per_node = vnodes_per_node
        self._tokens: list[int] = []
        self._owners: list[str] = []

    def rebuild(self, active_nodes: list[str]) -> None:
        pts: list[tuple[int, str]] = []
        for nid in sorted(active_nodes):
            for r in range(self.vnodes_per_node):
                pts.append((hash_u64(f"ketama:{nid}:{r}"), nid))
        pts.sort()
        self._tokens = [p[0] for p in pts]
        self._owners = [p[1] for p in pts]

    def owner_for_token(self, token: int) -> str:
        idx = bisect.bisect_right(self._tokens, token)
        if idx == len(self._tokens):
            idx = 0
        return self._owners[idx]


def _default_schedule() -> list[dict[str, Any]]:
    """40-epoch churn schedule: joins, burst+drain, 1-epoch hot-key wobble, second drain."""
    sched: list[dict[str, Any]] = []
    for ep in range(40):
        add: list[str] = []
        drain: list[str] = []
        qps_mult = 1.0
        wobble_active = False
        phase = "steady_init"
        if ep == 8:
            add = ["node-08", "node-09"]
            phase = "join"
        elif 9 <= ep <= 13:
            phase = "post_join"
        elif 14 <= ep <= 18:
            qps_mult = 2.0
            phase = "burst_and_drain"
            if ep == 15:
                drain = ["node-02"]
        elif 19 <= ep <= 22:
            phase = "post_burst"
        elif ep == 23:
            wobble_active = True
            phase = "wobble"
        elif ep == 24:
            phase = "wobble_recover"
        elif 25 <= ep <= 27:
            phase = "steady_mid"
        elif ep == 28:
            drain = ["node-05"]
            phase = "drain_2"
        elif 29 <= ep <= 34:
            phase = "drain_2_settle"
        elif ep >= 35:
            phase = "steady_final"
        sched.append({
            "epoch": ep,
            "phase": phase,
            "add": add,
            "drain": drain,
            "qps_mult": qps_mult,
            "wobble": wobble_active,
        })
    return sched


def _epoch_vnode_loads(
    vnodes: list[VNodeState],
    owners: dict[int, str],
    qps_mult: float,
    wobble: bool,
    hot_target_node: str,
) -> list[float]:
    loads: list[float] = []
    for vn in vnodes:
        ld = vn.base_qps * qps_mult
        if wobble and owners[vn.vnode_id] == hot_target_node:
            ld *= 1.48
        loads.append(ld)
    return loads


def _node_loads_from_owners(
    vnodes: list[VNodeState],
    owners: dict[int, str],
    vnode_loads: list[float],
    active_nodes: list[str],
    draining_nodes: set[str],
) -> dict[str, float]:
    totals = {n: 0.0 for n in active_nodes}
    for n in draining_nodes:
        totals[n] = 0.0
    for vn in vnodes:
        o = owners[vn.vnode_id]
        totals[o] = totals.get(o, 0.0) + vnode_loads[vn.vnode_id]
    return totals


def _execute_bounded_moves(
    vnodes: list[VNodeState],
    owners: dict[int, str],
    target_owners: dict[int, str],
    vnode_loads: list[float],
    active_nodes: list[str],
    draining_nodes: set[str],
    cluster_budget_mb: float,
    node_bw_cap_mb: float,
    max_vnode_moves: int,
    load_epsilon: float,
) -> tuple[int, int, float, dict[str, float]]:
    node_mig: dict[str, float] = defaultdict(float)
    if max_vnode_moves <= 0 or cluster_budget_mb <= 0.0 or node_bw_cap_mb <= 0.0:
        return 0, 0, 0.0, dict(node_mig)

    cur_load: dict[str, float] = defaultdict(float)
    for vn in vnodes:
        cur_load[owners[vn.vnode_id]] += vnode_loads[vn.vnode_id]
    mean_load = sum(vnode_loads) / len(active_nodes)
    cap_load = (1.0 + load_epsilon) * mean_load

    tier1_drain: list[tuple[float, int, str]] = []
    tier2_balance: list[tuple[float, int, str]] = []

    for vn in vnodes:
        src = owners[vn.vnode_id]
        dst = target_owners[vn.vnode_id]
        if src == dst:
            continue
        ld = vnode_loads[vn.vnode_id]
        ratio = ld / max(vn.size_mb, 1e-6)
        if src in draining_nodes:
            tier1_drain.append((ratio, vn.vnode_id, dst))
        else:
            src_excess = max(0.0, cur_load[src] - mean_load)
            dst_deficit = max(0.0, mean_load - cur_load[dst])
            gain = (src_excess + dst_deficit + 0.05 * ld) / max(vn.size_mb, 1e-6)
            tier2_balance.append((gain, vn.vnode_id, dst))

    tier1_drain.sort(key=lambda item: (-item[0], item[1]))
    tier2_balance.sort(key=lambda item: (-item[0], item[1]))

    moved_vnodes = 0
    moved_keys = 0
    cluster_used = 0.0

    def try_commit(vid: int, dst: str, allow_soft_overflow: bool) -> bool:
        nonlocal moved_vnodes, moved_keys, cluster_used
        if moved_vnodes >= max_vnode_moves:
            return False
        vn = vnodes[vid]
        src = owners[vid]
        if src == dst:
            return False
        sz = vn.size_mb
        if cluster_used + sz > cluster_budget_mb + 1e-9:
            return False
        if node_mig[src] + sz > node_bw_cap_mb + 1e-9:
            return False
        chosen_dst = dst
        if node_mig[chosen_dst] + sz > node_bw_cap_mb + 1e-9 or (
            not allow_soft_overflow and cur_load[chosen_dst] + vnode_loads[vid] > cap_load + 1e-9
        ):
            # Pick best feasible active node under both bandwidth and load caps
            cands = [
                n for n in sorted(active_nodes)
                if n != src
                and node_mig[n] + sz <= node_bw_cap_mb + 1e-9
                and (allow_soft_overflow or cur_load[n] + vnode_loads[vid] <= cap_load + 1e-9)
            ]
            if not cands:
                return False
            chosen_dst = min(cands, key=lambda n: (cur_load[n], n))
        owners[vid] = chosen_dst
        cur_load[src] -= vnode_loads[vid]
        cur_load[chosen_dst] += vnode_loads[vid]
        node_mig[src] += sz
        node_mig[chosen_dst] += sz
        cluster_used += sz
        moved_vnodes += 1
        moved_keys += vn.key_count
        return True

    for _, vid, dst in tier1_drain:
        if not try_commit(vid, dst, allow_soft_overflow=False):
            try_commit(vid, dst, allow_soft_overflow=True)
        if moved_vnodes >= max_vnode_moves:
            break

    if moved_vnodes < max_vnode_moves:
        for _, vid, dst in tier2_balance:
            try_commit(vid, dst, allow_soft_overflow=False)
            if moved_vnodes >= max_vnode_moves:
                break

    return moved_vnodes, moved_keys, cluster_used, dict(node_mig)


def run_scenario(
    policy: str,
    cfg: RebalancerConfig | None = None,
    schedule: list[dict[str, Any]] | None = None,
    seed: int = 20261223,
    num_keys: int = 12000,
    initial_nodes: int = 8,
) -> SimulationResult:
    """Run one policy across an identical multi-phase churn, burst, and wobble scenario."""
    if policy not in ("ketama_standard", "unconstrained_bounded_load", "quota_hysteresis_rebalancer"):
        raise ValueError(f"unknown policy: {policy}")
    cfg = cfg or RebalancerConfig()
    sched = schedule if schedule is not None else _default_schedule()
    _, vnodes = generate_synthetic_keyspace(num_keys=num_keys, num_vnodes=cfg.num_vnodes, seed=seed)
    active_nodes = [f"node-{i:02d}" for i in range(initial_nodes)]
    draining_nodes: set[str] = set()
    drain_events: dict[str, int] = {}
    drain_done: dict[str, int | None] = {}

    ketama = _KetamaRing(cfg.ketama_vnodes_per_node)
    if policy == "ketama_standard":
        ketama.rebuild(active_nodes)
        owners = {vn.vnode_id: ketama.owner_for_token(vn.token) for vn in vnodes}
    else:
        init_loads = [vn.base_qps for vn in vnodes]
        owners = compute_target_owners(vnodes, init_loads, active_nodes, cfg.load_epsilon)

    gate = HysteresisGate(cfg)
    epochs_out: list[EpochMetrics] = []
    hot_target = "node-00"

    for step in sched:
        ep = int(step["epoch"])
        phase = str(step["phase"])
        for nid in step.get("add") or []:
            if nid not in active_nodes:
                active_nodes.append(nid)
        active_nodes.sort()
        for nid in step.get("drain") or []:
            if nid in active_nodes:
                if len(active_nodes) <= 1:
                    raise ValueError("cannot drain the last active node")
                active_nodes.remove(nid)
                draining_nodes.add(nid)
                drain_events[nid] = ep
                drain_done[nid] = None

        qps_mult = float(step.get("qps_mult", 1.0))
        wobble = bool(step.get("wobble", False))
        # Choose a live active node to receive the transient hot-key wobble
        if hot_target not in active_nodes:
            hot_target = active_nodes[0]

        vnode_loads = _epoch_vnode_loads(vnodes, owners, qps_mult, wobble, hot_target)
        pre_node_loads = _node_loads_from_owners(vnodes, owners, vnode_loads, active_nodes, draining_nodes)
        pre_skew = _compute_skew(pre_node_loads, active_nodes)
        draining_vnodes = sum(1 for vn in vnodes if owners[vn.vnode_id] in draining_nodes)
        has_empty_active = any(pre_node_loads.get(n, 0.0) <= 1e-9 for n in active_nodes)

        mode = "IMMEDIATE"
        lat_paused = False
        moved_vnodes = 0
        moved_keys = 0
        cluster_mig = 0.0
        node_mig: dict[str, float] = {}

        if policy == "ketama_standard":
            if step.get("add") or step.get("drain"):
                ketama.rebuild(active_nodes)
            nm: dict[str, float] = defaultdict(float)
            for vn in vnodes:
                src = owners[vn.vnode_id]
                dst = ketama.owner_for_token(vn.token)
                if src != dst:
                    owners[vn.vnode_id] = dst
                    moved_vnodes += 1
                    moved_keys += vn.key_count
                    cluster_mig += vn.size_mb
                    nm[src] += vn.size_mb
                    nm[dst] += vn.size_mb
            node_mig = dict(nm)
        elif policy == "unconstrained_bounded_load":
            target = compute_target_owners(vnodes, vnode_loads, active_nodes, cfg.load_epsilon)
            nm = defaultdict(float)
            for vn in vnodes:
                src = owners[vn.vnode_id]
                dst = target[vn.vnode_id]
                if src != dst:
                    owners[vn.vnode_id] = dst
                    moved_vnodes += 1
                    moved_keys += vn.key_count
                    cluster_mig += vn.size_mb
                    nm[src] += vn.size_mb
                    nm[dst] += vn.size_mb
            node_mig = dict(nm)
        else:
            mode, c_bud, n_bud, v_quota = gate.plan_budgets(pre_skew, draining_vnodes, has_empty_active)
            lat_paused = gate.latency_paused
            if draining_vnodes > 0 or (mode == "REBALANCING" and v_quota > 0):
                target = compute_target_owners(vnodes, vnode_loads, active_nodes, cfg.load_epsilon)
                moved_vnodes, moved_keys, cluster_mig, node_mig = _execute_bounded_moves(
                    vnodes=vnodes,
                    owners=owners,
                    target_owners=target,
                    vnode_loads=vnode_loads,
                    active_nodes=active_nodes,
                    draining_nodes=draining_nodes,
                    cluster_budget_mb=c_bud,
                    node_bw_cap_mb=n_bud,
                    max_vnode_moves=v_quota,
                    load_epsilon=cfg.load_epsilon,
                )

        # Remove fully evacuated draining nodes
        for nid in sorted(list(draining_nodes)):
            rem = sum(1 for vn in vnodes if owners[vn.vnode_id] == nid)
            if rem == 0:
                draining_nodes.remove(nid)
                drain_done[nid] = ep

        post_node_loads = _node_loads_from_owners(vnodes, owners, vnode_loads, active_nodes, draining_nodes)
        post_skew = _compute_skew(post_node_loads, active_nodes)
        all_involved = sorted(set(active_nodes) | draining_nodes | set(node_mig.keys()))
        p99 = _compute_cluster_p99(post_node_loads, node_mig, all_involved, cfg)
        gate.observe_p99(p99)

        max_node_mb = max(node_mig.values()) if node_mig else 0.0
        exceeded = (
            cluster_mig > cfg.cluster_byte_budget_mb + 1e-9
            or max_node_mb > cfg.node_bw_cap_mb + 1e-9
            or moved_vnodes > cfg.vnode_quota_per_epoch
        )
        draining_rem_after = sum(1 for vn in vnodes if owners[vn.vnode_id] in draining_nodes)
        total_keys_stored = sum(vn.key_count for vn in vnodes if owners[vn.vnode_id] in (set(active_nodes) | draining_nodes))

        epochs_out.append(
            EpochMetrics(
                epoch=ep,
                phase=phase,
                mode=mode,
                latency_paused=lat_paused,
                active_nodes=len(active_nodes),
                draining_remaining_vnodes=draining_rem_after,
                vnodes_moved=moved_vnodes,
                keys_moved=moved_keys,
                cluster_mig_mb=round(cluster_mig, 3),
                max_node_mig_mb=round(max_node_mb, 3),
                budget_exceeded=exceeded,
                skew_ratio=round(post_skew, 4),
                p99_ms=round(p99, 2),
                total_keys_stored=total_keys_stored,
            )
        )

    return SimulationResult(
        policy=policy,
        epochs=epochs_out,
        total_keys_expected=num_keys,
        drain_events=drain_events,
        drain_completion_epoch=drain_done,
    )
