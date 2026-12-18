# Copyright 2026 Open Prior Art Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Dead-volume-minimizing liquid-handling plate scheduler with DAG tip-reuse.

Provides:
1. ContaminationGraph: directed compatibility model specifying permitted
   tip-exposure transitions (u -> v) and protected sterile stock sources.
2. verify_plan_invariants: independent instruction-stream replay verifier
   enforcing zero cross-contamination violations across aspirated sources and
   dispensed wells, tip volume cushion bounds, wet-well immersion propagation,
   and exact per-well reagent volume conservation.
3. Three plate schedulers:
   - schedule_naive_row_order: fresh tip and individual aspiration per transfer.
   - schedule_reagent_grouped_unpooled: clean single-reagent tip reuse without
     multi-dispense dead-volume pooling or cross-reagent chaining.
   - schedule_dag_pooled: non-contact/contact separation, First-Fit Decreasing
     (FFD) dead-volume pooling, and exact Kuhn bipartite-matching minimum DAG
     path cover over contamination-safe reagent chains.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence


@dataclass(frozen=True)
class TransferSpec:
    """Single requested aspiration-and-dispense liquid transfer."""

    transfer_id: str
    reagent: str
    dest_well: str
    volume_ul: float
    contact_dispense: bool = False


class ContaminationGraph:
    """Directed tip-reuse compatibility graph with default-deny isolation."""

    def __init__(
        self,
        allowed_edges: Iterable[tuple[str, str]] = (),
        protected_sources: Iterable[str] = (),
        forbid_same_reagent_reuse: Iterable[str] = (),
    ) -> None:
        self.allowed_edges: set[tuple[str, str]] = {
            (u, v) for u, v in allowed_edges if u != v
        }
        self.protected_sources: set[str] = set(protected_sources)
        self.forbid_same_reagent_reuse: set[str] = set(forbid_same_reagent_reuse)

    @classmethod
    def from_ladders(
        cls,
        ladders: Sequence[Sequence[str]],
        protected_sources: Iterable[str] = (),
        forbid_same_reagent_reuse: Iterable[str] = (),
    ) -> "ContaminationGraph":
        """Build transitive compatibility edges within ordered dilution ladders."""
        edges: set[tuple[str, str]] = set()
        for ladder in ladders:
            for i in range(len(ladder)):
                for j in range(i + 1, len(ladder)):
                    edges.add((ladder[i], ladder[j]))
        return cls(
            allowed_edges=edges,
            protected_sources=protected_sources,
            forbid_same_reagent_reuse=forbid_same_reagent_reuse,
        )

    def can_tip_aspirate(self, history: frozenset[str], reagent: str) -> bool:
        if not history:
            return True
        if history == frozenset({reagent}):
            return reagent not in self.forbid_same_reagent_reuse
        if reagent in self.protected_sources:
            return False
        return all(h == reagent or (h, reagent) in self.allowed_edges for h in history)

    def can_tip_enter_well(
        self,
        history: frozenset[str],
        incoming_reagent: str,
        existing_well_reagents: Iterable[str],
    ) -> bool:
        """Foreign trace h != incoming_reagent in tip must be compatible with well contents."""
        foreign = {h for h in history if h != incoming_reagent}
        if not foreign:
            return True
        existing = tuple(existing_well_reagents)
        for h in foreign:
            if h in existing:
                continue
            if not all((h, w_reg) in self.allowed_edges for w_reg in existing):
                return False
        return True


@dataclass(frozen=True)
class LiquidCommand:
    """Atomic robotic liquid-handling deck instruction."""

    op: str  # PICK_TIP, ASPIRATE, DISPENSE, BLOWOUT_WASTE, DROP_TIP
    tip_id: str
    reagent: str = ""
    well: str = ""
    volume_ul: float = 0.0
    contact_dispense: bool = False


@dataclass(frozen=True)
class PlanVerificationResult:
    """Independent replay audit result for a scheduled liquid-handling plan."""

    ok: bool
    violations: tuple[str, ...]
    tips_used: int
    aspirations_count: int
    dead_volume_wasted_ul: float
    total_dispensed_ul: float


def verify_plan_invariants(
    transfers: Sequence[TransferSpec],
    commands: Sequence[LiquidCommand],
    graph: ContaminationGraph,
    tip_capacity_ul: float = 200.0,
    dead_vol_ul: float = 15.0,
) -> PlanVerificationResult:
    """Replay commands independently to enforce zero contamination and mass balance."""
    violations: list[str] = []
    tips_used = 0
    aspirations = 0
    dead_wasted = 0.0
    total_dispensed = 0.0

    active_tips: dict[str, dict[str, object]] = {}
    retired_tips: set[str] = set()
    well_contents: dict[str, dict[str, float]] = {}

    for step_idx, cmd in enumerate(commands):
        tid = cmd.tip_id
        if cmd.op == "PICK_TIP":
            if tid in active_tips or tid in retired_tips:
                violations.append(f"step {step_idx}: reused tip_id {tid!r} on PICK_TIP")
                continue
            tips_used += 1
            active_tips[tid] = {"vol": 0.0, "reagent": None, "history": set()}

        elif cmd.op == "ASPIRATE":
            st = active_tips.get(tid)
            if st is None:
                violations.append(f"step {step_idx}: ASPIRATE with inactive tip {tid!r}")
                continue
            cur_vol = float(st["vol"])  # type: ignore[arg-type]
            if cur_vol > 1e-9 and st["reagent"] != cmd.reagent:
                violations.append(
                    f"step {step_idx}: mixed-reagent aspiration into non-empty tip {tid!r}"
                )
            if cmd.volume_ul <= 0.0:
                violations.append(f"step {step_idx}: non-positive aspirate {cmd.volume_ul}")
            if cur_vol + cmd.volume_ul > tip_capacity_ul + 1e-9:
                violations.append(
                    f"step {step_idx}: tip {tid!r} overfilled ({cur_vol + cmd.volume_ul:.2f} > {tip_capacity_ul})"
                )
            hist = frozenset(st["history"])  # type: ignore[arg-type]
            if not graph.can_tip_aspirate(hist, cmd.reagent):
                violations.append(
                    f"step {step_idx}: contamination violation aspirating {cmd.reagent!r} with tip history {sorted(hist)}"
                )
            st["vol"] = cur_vol + cmd.volume_ul
            st["reagent"] = cmd.reagent
            st["history"].add(cmd.reagent)  # type: ignore[union-attr]
            aspirations += 1

        elif cmd.op == "DISPENSE":
            st = active_tips.get(tid)
            if st is None:
                violations.append(f"step {step_idx}: DISPENSE with inactive tip {tid!r}")
                continue
            cur_vol = float(st["vol"])  # type: ignore[arg-type]
            if cmd.volume_ul <= 0.0:
                violations.append(f"step {step_idx}: non-positive dispense {cmd.volume_ul}")
            if st["reagent"] != cmd.reagent:
                violations.append(
                    f"step {step_idx}: tip {tid!r} carries {st['reagent']!r}, cannot dispense {cmd.reagent!r}"
                )
            if cur_vol - cmd.volume_ul < dead_vol_ul - 1e-6:
                violations.append(
                    f"step {step_idx}: dispense leaves {cur_vol - cmd.volume_ul:.2f} uL below dead cushion {dead_vol_ul} uL"
                )
            well_map = well_contents.setdefault(cmd.well, {})
            hist = frozenset(st["history"])  # type: ignore[arg-type]
            if cmd.contact_dispense and well_map:
                if not graph.can_tip_enter_well(hist, cmd.reagent, well_map.keys()):
                    violations.append(
                        f"step {step_idx}: wet contact violation tip {sorted(hist)} into well {cmd.well} ({sorted(well_map)})"
                    )
                st["history"].update(well_map.keys())  # type: ignore[union-attr]
            st["vol"] = cur_vol - cmd.volume_ul
            well_map[cmd.reagent] = well_map.get(cmd.reagent, 0.0) + cmd.volume_ul
            total_dispensed += cmd.volume_ul

        elif cmd.op == "BLOWOUT_WASTE":
            st = active_tips.get(tid)
            if st is None:
                violations.append(f"step {step_idx}: BLOWOUT_WASTE with inactive tip {tid!r}")
                continue
            dead_wasted += float(st["vol"])  # type: ignore[arg-type]
            st["vol"] = 0.0
            st["reagent"] = None

        elif cmd.op == "DROP_TIP":
            st = active_tips.pop(tid, None)
            if st is None:
                violations.append(f"step {step_idx}: DROP_TIP with inactive tip {tid!r}")
                continue
            dead_wasted += float(st["vol"])  # type: ignore[arg-type]
            retired_tips.add(tid)
        else:
            violations.append(f"step {step_idx}: unknown op {cmd.op!r}")

    if active_tips:
        violations.append(f"unretired tips remaining at end: {sorted(active_tips)}")

    expected: dict[tuple[str, str], float] = {}
    for tr in transfers:
        expected[(tr.dest_well, tr.reagent)] = expected.get((tr.dest_well, tr.reagent), 0.0) + tr.volume_ul

    actual: dict[tuple[str, str], float] = {}
    for w, rmap in well_contents.items():
        for reg, v in rmap.items():
            actual[(w, reg)] = v

    all_keys = set(expected) | set(actual)
    for k in sorted(all_keys):
        ev = expected.get(k, 0.0)
        av = actual.get(k, 0.0)
        if abs(ev - av) > 1e-6:
            violations.append(
                f"volume mismatch for {k}: expected {ev:.4f} uL, dispensed {av:.4f} uL"
            )

    return PlanVerificationResult(
        ok=len(violations) == 0,
        violations=tuple(violations),
        tips_used=tips_used,
        aspirations_count=aspirations,
        dead_volume_wasted_ul=dead_wasted,
        total_dispensed_ul=total_dispensed,
    )


def _split_oversized(
    transfers: Sequence[TransferSpec], usable_cap: float
) -> list[TransferSpec]:
    out: list[TransferSpec] = []
    for tr in transfers:
        if tr.volume_ul <= usable_cap + 1e-9:
            out.append(tr)
            continue
        rem = tr.volume_ul
        part = 0
        while rem > 1e-9:
            chunk = min(usable_cap, rem)
            out.append(
                TransferSpec(
                    transfer_id=f"{tr.transfer_id}#p{part}",
                    reagent=tr.reagent,
                    dest_well=tr.dest_well,
                    volume_ul=chunk,
                    contact_dispense=tr.contact_dispense,
                )
            )
            rem -= chunk
            part += 1
    return out


def schedule_naive_row_order(
    transfers: Sequence[TransferSpec],
    graph: ContaminationGraph,
    tip_capacity_ul: float = 200.0,
    dead_vol_ul: float = 15.0,
) -> list[LiquidCommand]:
    """Naive row-order baseline: fresh tip + separate aspiration for every chunk."""
    usable = tip_capacity_ul - dead_vol_ul
    if usable <= 0.0:
        raise ValueError("tip_capacity_ul must exceed dead_vol_ul")
    chunks = _split_oversized(transfers, usable)
    cmds: list[LiquidCommand] = []
    for idx, tr in enumerate(chunks):
        tid = f"naive-{idx:04d}"
        cmds.append(LiquidCommand("PICK_TIP", tid))
        cmds.append(LiquidCommand("ASPIRATE", tid, reagent=tr.reagent, volume_ul=tr.volume_ul + dead_vol_ul))
        cmds.append(
            LiquidCommand(
                "DISPENSE",
                tid,
                reagent=tr.reagent,
                well=tr.dest_well,
                volume_ul=tr.volume_ul,
                contact_dispense=tr.contact_dispense,
            )
        )
        cmds.append(LiquidCommand("DROP_TIP", tid))
    return cmds


def schedule_reagent_grouped_unpooled(
    transfers: Sequence[TransferSpec],
    graph: ContaminationGraph,
    tip_capacity_ul: float = 200.0,
    dead_vol_ul: float = 15.0,
) -> list[LiquidCommand]:
    """Group non-contact transfers by reagent on one tip without multi-dispense pooling."""
    usable = tip_capacity_ul - dead_vol_ul
    if usable <= 0.0:
        raise ValueError("tip_capacity_ul must exceed dead_vol_ul")
    chunks = _split_oversized(transfers, usable)
    clean = [tr for tr in chunks if not tr.contact_dispense]
    contact = [tr for tr in chunks if tr.contact_dispense]

    by_reagent: dict[str, list[TransferSpec]] = {}
    for tr in clean:
        by_reagent.setdefault(tr.reagent, []).append(tr)

    cmds: list[LiquidCommand] = []
    tip_counter = 0
    for reg in sorted(by_reagent):
        items = by_reagent[reg]
        if reg in graph.forbid_same_reagent_reuse:
            for tr in items:
                tid = f"grp-{tip_counter:04d}"
                tip_counter += 1
                cmds.append(LiquidCommand("PICK_TIP", tid))
                cmds.append(LiquidCommand("ASPIRATE", tid, reagent=reg, volume_ul=tr.volume_ul + dead_vol_ul))
                cmds.append(LiquidCommand("DISPENSE", tid, reagent=reg, well=tr.dest_well, volume_ul=tr.volume_ul))
                cmds.append(LiquidCommand("DROP_TIP", tid))
        else:
            tid = f"grp-{tip_counter:04d}"
            tip_counter += 1
            cmds.append(LiquidCommand("PICK_TIP", tid))
            for i, tr in enumerate(items):
                if i > 0:
                    cmds.append(LiquidCommand("BLOWOUT_WASTE", tid))
                cmds.append(LiquidCommand("ASPIRATE", tid, reagent=reg, volume_ul=tr.volume_ul + dead_vol_ul))
                cmds.append(LiquidCommand("DISPENSE", tid, reagent=reg, well=tr.dest_well, volume_ul=tr.volume_ul))
            cmds.append(LiquidCommand("DROP_TIP", tid))

    for tr in contact:
        tid = f"grp-{tip_counter:04d}"
        tip_counter += 1
        cmds.append(LiquidCommand("PICK_TIP", tid))
        cmds.append(LiquidCommand("ASPIRATE", tid, reagent=tr.reagent, volume_ul=tr.volume_ul + dead_vol_ul))
        cmds.append(
            LiquidCommand(
                "DISPENSE",
                tid,
                reagent=tr.reagent,
                well=tr.dest_well,
                volume_ul=tr.volume_ul,
                contact_dispense=True,
            )
        )
        cmds.append(LiquidCommand("DROP_TIP", tid))
    return cmds


def _topo_ranks(reagents: Sequence[str], graph: ContaminationGraph) -> dict[str, int]:
    """Deterministic Kahn topological rank assignment breaking any ties by name."""
    nodes = sorted(set(reagents))
    adj: dict[str, set[str]] = {r: set() for r in nodes}
    indeg: dict[str, int] = {r: 0 for r in nodes}
    for u, v in sorted(graph.allowed_edges):
        if u in adj and v in adj and u != v and v not in adj[u]:
            adj[u].add(v)
            indeg[v] += 1
    ready = sorted(r for r, d in indeg.items() if d == 0)
    rank: dict[str, int] = {}
    cur = 0
    while ready:
        u = ready.pop(0)
        rank[u] = cur
        cur += 1
        for v in sorted(adj[u]):
            indeg[v] -= 1
            if indeg[v] == 0:
                ready.append(v)
        ready.sort()
    # Fallback for any remaining cyclic components in rank order
    for r in nodes:
        if r not in rank:
            rank[r] = cur
            cur += 1
    return rank


def _is_chain_dag_compatible(
    pools: Sequence[tuple[str, list[TransferSpec]]],
    idx_a: int,
    idx_b: int,
    graph: ContaminationGraph,
    ranks: Mapping[str, int],
) -> bool:
    reg_a = pools[idx_a][0]
    reg_b = pools[idx_b][0]
    if reg_a == reg_b:
        return idx_a < idx_b and reg_a not in graph.forbid_same_reagent_reuse
    if ranks[reg_a] >= ranks[reg_b]:
        return False
    if reg_b in graph.protected_sources:
        return False
    return (reg_a, reg_b) in graph.allowed_edges


def _kuhn_min_path_cover(n: int, dag_adj: Sequence[Sequence[int]]) -> list[list[int]]:
    """Compute exact minimum path cover of an acyclic pool DAG via Kuhn matching."""
    match_right: list[int] = [-1] * n
    match_left: list[int] = [-1] * n

    def dfs(u: int, visited: list[bool]) -> bool:
        for v in dag_adj[u]:
            if visited[v]:
                continue
            visited[v] = True
            if match_right[v] == -1 or dfs(match_right[v], visited):
                match_right[v] = u
                match_left[u] = v
                return True
        return False

    for u in range(n):
        visited = [False] * n
        dfs(u, visited)

    chains: list[list[int]] = []
    for i in range(n):
        if match_right[i] == -1:
            chain = []
            cur = i
            while cur != -1:
                chain.append(cur)
                cur = match_left[cur]
            chains.append(chain)
    return chains


def schedule_dag_pooled(
    transfers: Sequence[TransferSpec],
    graph: ContaminationGraph,
    tip_capacity_ul: float = 200.0,
    dead_vol_ul: float = 15.0,
) -> list[LiquidCommand]:
    """Proposed FFD multi-dispense pooling + DAG bipartite-matching tip-reuse scheduler."""
    usable = tip_capacity_ul - dead_vol_ul
    if usable <= 0.0:
        raise ValueError("tip_capacity_ul must exceed dead_vol_ul")

    chunks = _split_oversized(transfers, usable)
    clean = [tr for tr in chunks if not tr.contact_dispense]
    contact = [tr for tr in chunks if tr.contact_dispense]

    # Step 1: First-Fit Decreasing (FFD) bin packing per reagent for dead-volume pooling
    by_reg: dict[str, list[TransferSpec]] = {}
    for tr in clean:
        by_reg.setdefault(tr.reagent, []).append(tr)

    pools: list[tuple[str, list[TransferSpec]]] = []
    ranks = _topo_ranks(list(by_reg.keys()), graph)
    for reg in sorted(by_reg, key=lambda r: (ranks[r], r)):
        items = sorted(by_reg[reg], key=lambda t: (-t.volume_ul, t.dest_well, t.transfer_id))
        bins: list[tuple[float, list[TransferSpec]]] = []
        for tr in items:
            placed = False
            for b_idx, (used, blist) in enumerate(bins):
                if used + tr.volume_ul <= usable + 1e-9:
                    blist.append(tr)
                    bins[b_idx] = (used + tr.volume_ul, blist)
                    placed = True
                    break
            if not placed:
                bins.append((tr.volume_ul, [tr]))
        for _used, blist in bins:
            pools.append((reg, blist))

    # Step 2: Build strict transitive-safe compatibility DAG across pools & run Kuhn path cover
    m = len(pools)
    dag_adj: list[list[int]] = [[] for _ in range(m)]
    # Precompute ancestor compatibility sets per reagent so cumulative chain histories stay valid
    reagent_ancestors: dict[str, set[str]] = {r: set() for r in by_reg}
    for r in sorted(by_reg, key=lambda x: (ranks[x], x)):
        anc = {r}
        for prev in by_reg:
            if (prev, r) in graph.allowed_edges:
                anc.update(reagent_ancestors.get(prev, {prev}))
        reagent_ancestors[r] = anc

    for i in range(m):
        reg_i = pools[i][0]
        for j in range(i + 1, m):
            reg_j = pools[j][0]
            if not _is_chain_dag_compatible(pools, i, j, graph, ranks):
                continue
            # Ensure every possible cumulative ancestor before reg_i is compatible with reg_j
            if all(a == reg_j or (a, reg_j) in graph.allowed_edges for a in reagent_ancestors[reg_i]):
                dag_adj[i].append(j)

    chains = _kuhn_min_path_cover(m, dag_adj)

    cmds: list[LiquidCommand] = []
    tip_counter = 0
    for chain in chains:
        tid = f"dag-{tip_counter:04d}"
        tip_counter += 1
        cmds.append(LiquidCommand("PICK_TIP", tid))
        for p_idx, pool_node in enumerate(chain):
            reg, batch = pools[pool_node]
            if p_idx > 0:
                cmds.append(LiquidCommand("BLOWOUT_WASTE", tid))
            asp_vol = sum(t.volume_ul for t in batch) + dead_vol_ul
            cmds.append(LiquidCommand("ASPIRATE", tid, reagent=reg, volume_ul=asp_vol))
            for tr in batch:
                cmds.append(
                    LiquidCommand(
                        "DISPENSE",
                        tid,
                        reagent=reg,
                        well=tr.dest_well,
                        volume_ul=tr.volume_ul,
                        contact_dispense=False,
                    )
                )
        cmds.append(LiquidCommand("DROP_TIP", tid))

    # Step 3: Wet-contact transfers run last with dedicated single-use tips to isolate deck state
    for tr in sorted(contact, key=lambda t: (t.dest_well, t.reagent, t.transfer_id)):
        tid = f"dag-{tip_counter:04d}"
        tip_counter += 1
        cmds.append(LiquidCommand("PICK_TIP", tid))
        cmds.append(LiquidCommand("ASPIRATE", tid, reagent=tr.reagent, volume_ul=tr.volume_ul + dead_vol_ul))
        cmds.append(
            LiquidCommand(
                "DISPENSE",
                tid,
                reagent=tr.reagent,
                well=tr.dest_well,
                volume_ul=tr.volume_ul,
                contact_dispense=True,
            )
        )
        cmds.append(LiquidCommand("DROP_TIP", tid))

    return cmds
