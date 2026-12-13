# Copyright 2026 Ambient Chief Bridge / Open Prior Art Archive
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Order-invariant structural variant (SV) breakpoint reconciler using an
augmented interval tree, microhomology-shift affinity clustering, anchor-clique
graph partitioning, and strand-consistent evidence scoring.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, Sequence


CANONICAL_STRANDS: dict[str, tuple[str, ...]] = {
    "DEL": ("+-",),
    "DUP": ("-+",),
    "INV": ("++", "--"),
    "INS": ("+", "-"),
}


def clamp_int(val: int, lo: int, hi: int) -> int:
    return lo if val < lo else (hi if val > hi else val)


def clamp_float(val: float, lo: float, hi: float) -> float:
    return lo if val < lo else (hi if val > hi else val)


@dataclass(frozen=True)
class SVCall:
    """Single structural variant call emitted by an upstream caller."""

    call_id: str
    caller: str
    chrom: str
    start: int
    end: int
    svtype: str
    svlen: int
    strand: str
    support_reads: int
    mapq: int
    cipos: int = 10
    ciend: int = 10
    mh_len: int = 0

    @property
    def ci_width(self) -> int:
        return max(abs(self.cipos), abs(self.ciend))

    def canonical_key(self) -> tuple[str, str, int, int, int, str, str, str]:
        return (
            self.chrom,
            self.svtype,
            self.start,
            self.end,
            self.svlen,
            self.strand,
            self.caller,
            self.call_id,
        )


@dataclass(frozen=True)
class ReconcilerConfig:
    base_bp_tol: int = 55
    max_mh_shift_bp: int = 280
    shape_tol_bp: int = 45
    min_ro: float = 0.72
    min_size_sim: float = 0.72
    min_reconciled_score: float = 0.56


@dataclass(frozen=True)
class ReconciledSV:
    """Deterministic consensus structural variant emitted by SVBreakpointReconciler."""

    cluster_id: str
    chrom: str
    svtype: str
    start: int
    end: int
    svlen: int
    strand: str
    callers: tuple[str, ...]
    member_ids: tuple[str, ...]
    total_support_reads: int
    reconciled_score: float
    mean_affinity: float
    max_shift_bp: int


def compute_microhomology_length(seq: str, start: int, end: int, max_scan: int = 300) -> int:
    """Scan synthetic reference bases around [start, end) for flanking repeat homology."""
    n = len(seq)
    if start < 0 or end <= start or end > n:
        return 0
    fwd = 0
    lim_fwd = min(max_scan, end - start, n - end)
    while fwd < lim_fwd and seq[start + fwd] == seq[end + fwd]:
        fwd += 1
    bwd = 0
    lim_bwd = min(max_scan, start, end - start)
    while bwd < lim_bwd and seq[start - 1 - bwd] == seq[end - 1 - bwd]:
        bwd += 1
    return fwd + bwd


class _IntervalNode:
    __slots__ = ("low", "high", "max_high", "payload_idx", "left", "right")

    def __init__(
        self,
        low: int,
        high: int,
        max_high: int,
        payload_idx: int,
        left: "_IntervalNode | None",
        right: "_IntervalNode | None",
    ) -> None:
        self.low = low
        self.high = high
        self.max_high = max_high
        self.payload_idx = payload_idx
        self.left = left
        self.right = right


class AugmentedIntervalTree:
    """Balanced static augmented interval tree supporting O(log N + K) overlap queries."""

    def __init__(self, intervals: Sequence[tuple[int, int, int]]) -> None:
        ordered = sorted(intervals, key=lambda x: (x[0], x[1], x[2]))
        self._root = self._build(ordered)

    def _build(self, items: list[tuple[int, int, int]]) -> _IntervalNode | None:
        if not items:
            return None
        mid = len(items) // 2
        low, high, idx = items[mid]
        left = self._build(items[:mid])
        right = self._build(items[mid + 1 :])
        max_h = high
        if left is not None and left.max_high > max_h:
            max_h = left.max_high
        if right is not None and right.max_high > max_h:
            max_h = right.max_high
        return _IntervalNode(low, high, max_h, idx, left, right)

    def query_overlaps(self, q_low: int, q_high: int) -> list[int]:
        out: list[int] = []
        stack: list[_IntervalNode | None] = [self._root]
        while stack:
            node = stack.pop()
            if node is None or node.max_high < q_low:
                continue
            if node.left is not None and node.left.max_high >= q_low:
                stack.append(node.left)
            if node.low <= q_high and node.high >= q_low:
                out.append(node.payload_idx)
            if node.right is not None and node.low <= q_high:
                stack.append(node.right)
        return out


def is_valid_strand_for_type(svtype: str, strand: str) -> bool:
    allowed = CANONICAL_STRANDS.get(svtype)
    return allowed is not None and strand in allowed


def strand_compatible(u: SVCall, v: SVCall) -> bool:
    if u.chrom != v.chrom or u.svtype != v.svtype:
        return False
    if not is_valid_strand_for_type(u.svtype, u.strand):
        return False
    if not is_valid_strand_for_type(v.svtype, v.strand):
        return False
    return u.strand == v.strand


def _reciprocal_overlap(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    ov = max(0.0, min(a_end, b_end) - max(a_start, b_start))
    denom = max(1.0, max(a_end - a_start, b_end - b_start))
    return ov / denom


def homology_shift_affinity(
    u: SVCall,
    v: SVCall,
    cfg: ReconcilerConfig,
) -> tuple[bool, float, int]:
    """Check strand-consistent homology-shift compatibility and compute edge affinity."""
    if not strand_compatible(u, v):
        return False, 0.0, 0

    len_u = max(1, abs(u.svlen))
    len_v = max(1, abs(v.svlen))
    size_sim = min(len_u, len_v) / max(len_u, len_v)
    if size_sim < cfg.min_size_sim:
        return False, 0.0, 0

    mh_budget = min(cfg.max_mh_shift_bp, max(u.mh_len, v.mh_len, u.ci_width, v.ci_width))

    if u.svtype == "INS":
        delta_shift = v.start - u.start
        abs_shift = abs(delta_shift)
        if abs_shift > mh_budget + cfg.base_bp_tol:
            return False, 0.0, abs_shift
        excess = max(0, abs_shift - mh_budget)
        prox = max(0.0, 1.0 - (excess / max(1.0, float(cfg.base_bp_tol))))
        aff = 0.50 * prox + 0.35 * size_sim + 0.15 * math.exp(-excess / 25.0)
        return True, round(aff, 6), abs_shift

    # Rigid translation shift & span-shape difference for DEL / DUP / INV
    delta_shift = 0.5 * ((v.start - u.start) + (v.end - u.end))
    abs_shift = int(round(abs(delta_shift)))
    if abs_shift > mh_budget + cfg.base_bp_tol:
        return False, 0.0, abs_shift

    shape_err = 0.5 * abs((v.start - u.start) - (v.end - u.end))
    max_shape = cfg.shape_tol_bp + 0.05 * min(len_u, len_v)
    if shape_err > max_shape:
        return False, 0.0, abs_shift

    applied_shift = clamp_float(delta_shift, -float(mh_budget), float(mh_budget))
    ro_shifted = _reciprocal_overlap(
        float(u.start),
        float(u.end),
        float(v.start) - applied_shift,
        float(v.end) - applied_shift,
    )
    if ro_shifted < cfg.min_ro:
        return False, 0.0, abs_shift

    excess = max(0.0, abs(delta_shift) - float(mh_budget))
    aff = 0.45 * ro_shifted + 0.35 * size_sim + 0.20 * math.exp(-(excess + shape_err) / 30.0)
    return True, round(aff, 6), abs_shift


def _weighted_median(values_weights: Sequence[tuple[int, float]]) -> int:
    ordered = sorted(values_weights, key=lambda x: x[0])
    total_w = sum(w for _, w in ordered)
    if total_w <= 0.0:
        return ordered[len(ordered) // 2][0]
    half = 0.5 * total_w
    acc = 0.0
    for val, w in ordered:
        acc += w
        if acc >= half:
            return val
    return ordered[-1][0]


class SVBreakpointReconciler:
    """Order-invariant interval-tree + anchor-clique SV breakpoint reconciler."""

    def __init__(self, cfg: ReconcilerConfig | None = None) -> None:
        self.cfg = cfg or ReconcilerConfig()

    def _evidence_weight(self, call: SVCall) -> float:
        mapq_factor = clamp_float(call.mapq / 60.0, 0.15, 1.0)
        ci_penalty = 1.0 / (1.0 + 0.005 * float(call.ci_width))
        return max(0.05, math.log1p(max(0, call.support_reads)) * mapq_factor * ci_penalty)

    def _call_confidence(self, call: SVCall) -> float:
        read_term = 1.0 - math.exp(-max(0, call.support_reads) / 6.0)
        mapq_term = clamp_float(call.mapq / 60.0, 0.1, 1.0)
        strand_term = 1.0 if is_valid_strand_for_type(call.svtype, call.strand) else 0.35
        return clamp_float(0.65 * read_term + 0.35 * mapq_term, 0.05, 0.99) * strand_term

    def reconcile(self, calls: Iterable[SVCall], apply_score_filter: bool = True) -> list[ReconciledSV]:
        cfg = self.cfg
        # Canonical pre-sort guarantees strict input-permutation invariance
        buckets: dict[tuple[str, str], list[SVCall]] = {}
        for call in calls:
            buckets.setdefault((call.chrom, call.svtype), []).append(call)

        reconciled: list[ReconciledSV] = []
        pad = cfg.max_mh_shift_bp + cfg.base_bp_tol

        for (chrom, svtype) in sorted(buckets.keys()):
            bucket = sorted(buckets[(chrom, svtype)], key=lambda c: c.canonical_key())
            n = len(bucket)
            intervals: list[tuple[int, int, int]] = []
            for idx, c in enumerate(bucket):
                hi_base = c.start + 1 if svtype == "INS" else max(c.start + 1, c.end)
                intervals.append((c.start - pad, hi_base + pad, idx))
            tree = AugmentedIntervalTree(intervals)

            adj: list[dict[int, tuple[float, int]]] = [{} for _ in range(n)]
            for i in range(n):
                u = bucket[i]
                hi_u = u.start + 1 if svtype == "INS" else max(u.start + 1, u.end)
                for j in tree.query_overlaps(u.start - pad, hi_u + pad):
                    if j <= i:
                        continue
                    v = bucket[j]
                    ok, aff, shift_bp = homology_shift_affinity(u, v, cfg)
                    if ok:
                        adj[i][j] = (aff, shift_bp)
                        adj[j][i] = (aff, shift_bp)

            # Extract connected components deterministically
            visited = [False] * n
            components: list[list[int]] = []
            for i in range(n):
                if visited[i]:
                    continue
                comp: list[int] = []
                stack = [i]
                visited[i] = True
                while stack:
                    cur = stack.pop()
                    comp.append(cur)
                    for nb in adj[cur]:
                        if not visited[nb]:
                            visited[nb] = True
                            stack.append(nb)
                comp.sort()
                components.append(comp)

            # Partition each connected component into cliques anchored by highest remaining weight
            for comp in components:
                remaining = set(comp)
                while remaining:
                    anchor = min(
                        remaining,
                        key=lambda u: (
                            -round(sum(adj[u][v][0] for v in adj[u] if v in remaining), 9),
                            -sum(1 for v in adj[u] if v in remaining),
                            u,
                        ),
                    )
                    clique = [anchor]
                    candidates = sorted(
                        (v for v in adj[anchor] if v in remaining),
                        key=lambda v: (-adj[anchor][v][0], v),
                    )
                    for cand in candidates:
                        if all(cand in adj[m] for m in clique):
                            clique.append(cand)
                    clique.sort()
                    for m in clique:
                        remaining.remove(m)

                    members = [bucket[m] for m in clique]
                    weights = [self._evidence_weight(c) for c in members]
                    start_c = _weighted_median([(c.start, w) for c, w in zip(members, weights)])
                    end_c = _weighted_median([(c.end, w) for c, w in zip(members, weights)])
                    svlen_c = _weighted_median([(c.svlen, w) for c, w in zip(members, weights)])
                    if svtype != "INS" and end_c <= start_c:
                        end_c = start_c + max(1, abs(svlen_c))

                    # Strand consensus weighted by evidence
                    strand_scores: dict[str, float] = {}
                    for c, w in zip(members, weights):
                        strand_scores[c.strand] = strand_scores.get(c.strand, 0.0) + w
                    strand_c = max(sorted(strand_scores.keys()), key=lambda s: strand_scores[s])

                    # Multi-caller evidence fusion + affinity calibration
                    caller_best: dict[str, float] = {}
                    for c in members:
                        conf = self._call_confidence(c)
                        if c.caller not in caller_best or conf > caller_best[c.caller]:
                            caller_best[c.caller] = conf
                    miss_prob = 1.0
                    for p_c in caller_best.values():
                        miss_prob *= 1.0 - p_c
                    raw_ev = 1.0 - miss_prob

                    pair_affs: list[float] = []
                    pair_shifts: list[int] = []
                    for a_i in range(len(clique)):
                        for b_i in range(a_i + 1, len(clique)):
                            aff_ab, sh_ab = adj[clique[a_i]][clique[b_i]]
                            pair_affs.append(aff_ab)
                            pair_shifts.append(sh_ab)
                    mean_aff = sum(pair_affs) / len(pair_affs) if pair_affs else 1.0
                    max_shift = max(pair_shifts) if pair_shifts else 0
                    score = clamp_float(raw_ev * (0.78 + 0.22 * mean_aff), 0.0, 1.0)

                    if apply_score_filter and score < cfg.min_reconciled_score:
                        continue

                    reconciled.append(
                        ReconciledSV(
                            cluster_id=f"{chrom}:{svtype}:{start_c}:{end_c}:{len(reconciled)}",
                            chrom=chrom,
                            svtype=svtype,
                            start=start_c,
                            end=end_c,
                            svlen=svlen_c,
                            strand=strand_c,
                            callers=tuple(sorted({c.caller for c in members})),
                            member_ids=tuple(sorted(c.call_id for c in members)),
                            total_support_reads=sum(c.support_reads for c in members),
                            reconciled_score=round(score, 4),
                            mean_affinity=round(mean_aff, 4),
                            max_shift_bp=max_shift,
                        )
                    )

        reconciled.sort(key=lambda r: (r.chrom, r.start, r.end, r.svtype, r.strand))
        return reconciled


def reconcile_greedy_baseline(
    calls: Sequence[SVCall],
    max_bp_tol: int = 50,
    min_ro: float = 0.50,
    check_strand: bool = True,
    min_score_reads: int = 5,
) -> list[ReconciledSV]:
    """Order-dependent greedy baseline scanning calls sequentially without homology
    shift awareness or clique constraints (models fixed-50bp and loose-350bp mergers).
    """
    clusters: list[list[SVCall]] = []
    for c in calls:
        matched_idx = -1
        for idx, cl in enumerate(clusters):
            rep = cl[0]
            if c.chrom != rep.chrom or c.svtype != rep.svtype:
                continue
            if check_strand and c.strand != rep.strand:
                continue
            if abs(c.start - rep.start) > max_bp_tol:
                continue
            if c.svtype != "INS":
                if abs(c.end - rep.end) > max_bp_tol:
                    continue
                if _reciprocal_overlap(float(rep.start), float(rep.end), float(c.start), float(c.end)) < min_ro:
                    continue
            else:
                len_u, len_v = max(1, abs(rep.svlen)), max(1, abs(c.svlen))
                if min(len_u, len_v) / max(len_u, len_v) < 0.70:
                    continue
            matched_idx = idx
            break
        if matched_idx >= 0:
            clusters[matched_idx].append(c)
        else:
            clusters.append([c])

    out: list[ReconciledSV] = []
    for cl in clusters:
        callers = tuple(sorted({x.caller for x in cl}))
        total_reads = sum(x.support_reads for x in cl)
        if len(callers) == 1 and total_reads < min_score_reads:
            continue
        s_med = sorted(x.start for x in cl)[len(cl) // 2]
        e_med = sorted(x.end for x in cl)[len(cl) // 2]
        l_med = sorted(x.svlen for x in cl)[len(cl) // 2]
        out.append(
            ReconciledSV(
                cluster_id=f"{cl[0].chrom}:{cl[0].svtype}:{s_med}:{e_med}:{len(out)}",
                chrom=cl[0].chrom,
                svtype=cl[0].svtype,
                start=s_med,
                end=e_med,
                svlen=l_med,
                strand=cl[0].strand,
                callers=callers,
                member_ids=tuple(sorted(x.call_id for x in cl)),
                total_support_reads=total_reads,
                reconciled_score=round(min(1.0, 0.35 * len(callers) + 0.03 * total_reads), 4),
                mean_affinity=1.0,
                max_shift_bp=0,
            )
        )
    out.sort(key=lambda r: (r.chrom, r.start, r.end, r.svtype, r.strand))
    return out
