# Copyright 2026 Open Prior Art Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""Scaffold-aware Bemis-Murcko stratified cross-validation splitter with
deterministic Tanimoto leakage auditing for open molecular property benchmarks."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import random
import statistics
import time
from typing import Dict, List, Optional, Sequence, Set, Tuple


@dataclass(frozen=True)
class MoleculeRecord:
    """Single benign synthetic compound record with SMILES graph and binary label."""

    mol_id: str
    smiles: str
    label: int
    series_id: str = ""


@dataclass
class MoleculeGraph:
    """Pure-Python undirected molecular graph with atomic and bond attributes."""

    elements: List[str]
    aromatic: List[bool]
    adj: List[List[Tuple[int, float]]]

    @property
    def num_atoms(self) -> int:
        return len(self.elements)


@dataclass(frozen=True)
class SplitAuditReport:
    """Deterministic cross-validation leakage and stratification audit certificate."""

    splitter_name: str
    n_folds: int
    tau_max: Optional[float]
    n_molecules: int
    n_scaffolds: int
    n_super_clusters: int
    fold_sizes: Tuple[int, ...]
    fold_size_std: float
    fold_pos_rates: Tuple[float, ...]
    label_rate_max_dev: float
    exact_scaffold_overlaps: int
    max_cross_fold_tanimoto: float
    mean_nn_cross_fold_tanimoto: float
    pct_test_ge_tau: float
    giant_component_detected: bool
    max_cluster_fraction: float
    knn_cv_accuracy: float
    runtime_ms: float
    split_manifest_sha256: str


def _sha256_int(text: str) -> int:
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def parse_mol_smiles(smiles: str) -> MoleculeGraph:
    """Parse a deterministic SMILES subset (organic atoms, branches, rings, aromaticity)."""
    elements: List[str] = []
    aromatic: List[bool] = []
    edges: List[Tuple[int, int, float]] = []

    stack: List[int] = []
    ring_openings: Dict[int, Tuple[int, Optional[float]]] = {}
    prev_atom: Optional[int] = None
    pending_bond: Optional[float] = None

    bond_map = {"-": 1.0, "=": 2.0, "#": 3.0, ":": 1.5}
    two_char = {"Cl", "Br"}
    single_upper = set("CNOPSBFHI")
    arom_lower = set("cnopsb")

    i = 0
    n = len(smiles)
    while i < n:
        ch = smiles[i]
        if ch in bond_map:
            pending_bond = bond_map[ch]
            i += 1
        elif ch == "(":
            if prev_atom is not None:
                stack.append(prev_atom)
            i += 1
        elif ch == ")":
            prev_atom = stack.pop() if stack else None
            pending_bond = None
            i += 1
        elif ch.isdigit() or ch == "%":
            if ch == "%":
                if i + 2 >= n or not smiles[i + 1 : i + 3].isdigit():
                    raise ValueError(f"Invalid ring closure at pos {i} in {smiles!r}")
                ring_id = int(smiles[i + 1 : i + 3])
                i += 3
            else:
                ring_id = int(ch)
                i += 1
            if prev_atom is None:
                raise ValueError(f"Ring digit before atom in {smiles!r}")
            if ring_id in ring_openings:
                open_atom, open_bond = ring_openings.pop(ring_id)
                if open_atom != prev_atom:
                    if pending_bond is not None:
                        bo = pending_bond
                    elif open_bond is not None:
                        bo = open_bond
                    elif aromatic[open_atom] and aromatic[prev_atom]:
                        bo = 1.5
                    else:
                        bo = 1.0
                    edges.append((open_atom, prev_atom, bo))
                pending_bond = None
            else:
                ring_openings[ring_id] = (prev_atom, pending_bond)
                pending_bond = None
        elif ch == "[":
            end = smiles.find("]", i + 1)
            if end == -1:
                raise ValueError(f"Unclosed bracket atom in {smiles!r}")
            inside = smiles[i + 1 : end]
            sym = "".join(c for c in inside if c.isalpha())
            if not sym:
                raise ValueError(f"Empty bracket atom in {smiles!r}")
            elem = sym[0].upper() + (sym[1].lower() if len(sym) > 1 and sym[1].islower() else "")
            is_arom = sym[0].islower()
            idx = len(elements)
            elements.append(elem)
            aromatic.append(is_arom)
            if prev_atom is not None:
                bo = pending_bond if pending_bond is not None else (1.5 if is_arom and aromatic[prev_atom] else 1.0)
                edges.append((prev_atom, idx, bo))
            prev_atom = idx
            pending_bond = None
            i = end + 1
        else:
            if i + 1 < n and smiles[i : i + 2] in two_char:
                elem = smiles[i : i + 2]
                is_arom = False
                i += 2
            elif ch in single_upper:
                elem = ch
                is_arom = False
                i += 1
            elif ch in arom_lower:
                elem = ch.upper()
                is_arom = True
                i += 1
            elif ch in (".", "/", "\\", "@"):
                if ch == ".":
                    prev_atom = None
                i += 1
                continue
            else:
                raise ValueError(f"Unsupported SMILES character {ch!r} in {smiles!r}")

            idx = len(elements)
            elements.append(elem)
            aromatic.append(is_arom)
            if prev_atom is not None:
                bo = pending_bond if pending_bond is not None else (1.5 if is_arom and aromatic[prev_atom] else 1.0)
                edges.append((prev_atom, idx, bo))
            prev_atom = idx
            pending_bond = None

    adj: List[List[Tuple[int, float]]] = [[] for _ in range(len(elements))]
    seen_pairs: Set[Tuple[int, int]] = set()
    for u, v, bo in edges:
        if u == v:
            continue
        pair = (min(u, v), max(u, v))
        if pair in seen_pairs:
            continue
        seen_pairs.add(pair)
        adj[u].append((v, bo))
        adj[v].append((u, bo))

    return MoleculeGraph(elements=elements, aromatic=aromatic, adj=adj)


def _find_ring_atoms_and_edges(mol: MoleculeGraph) -> Tuple[Set[int], Set[Tuple[int, int]]]:
    """Identify cyclic atoms and bonds via Tarjan biconnected components."""
    n = mol.num_atoms
    disc = [-1] * n
    low = [0] * n
    edge_stack: List[Tuple[int, int]] = []
    ring_atoms: Set[int] = set()
    ring_edges: Set[Tuple[int, int]] = set()
    timer = [0]

    def dfs(u: int, parent: int) -> None:
        disc[u] = low[u] = timer[0]
        timer[0] += 1
        for v, _ in mol.adj[u]:
            if v == parent:
                continue
            ekey = (min(u, v), max(u, v))
            if disc[v] == -1:
                edge_stack.append(ekey)
                dfs(v, u)
                low[u] = min(low[u], low[v])
                if low[v] >= disc[u]:
                    comp: List[Tuple[int, int]] = []
                    while edge_stack:
                        e = edge_stack.pop()
                        comp.append(e)
                        if e == ekey:
                            break
                    # A biconnected component with >= 3 edges is a simple or fused ring system
                    if len(comp) >= 3:
                        for ea, eb in comp:
                            ring_atoms.add(ea)
                            ring_atoms.add(eb)
                            ring_edges.add((ea, eb))
            elif disc[v] < disc[u]:
                edge_stack.append(ekey)
                low[u] = min(low[u], disc[v])

    for root in range(n):
        if disc[root] == -1:
            dfs(root, -1)

    return ring_atoms, ring_edges


def _canonical_wl_hash(
    elements: Sequence[str],
    aromatic: Sequence[bool],
    adj_map: Dict[int, List[Tuple[int, float]]],
    ring_atoms: Set[int],
    active_nodes: Sequence[int],
    rounds: int = 4,
) -> str:
    """Compute atom-permutation-invariant 1-WL canonical graph hash."""
    if not active_nodes:
        return "EMPTY"
    node_set = set(active_nodes)
    colors: Dict[int, str] = {}
    for u in active_nodes:
        deg = sum(1 for v, _ in adj_map[u] if v in node_set)
        in_ring = 1 if u in ring_atoms else 0
        raw = f"{elements[u]}|{int(aromatic[u])}|{deg}|{in_ring}"
        colors[u] = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]

    for _ in range(rounds):
        next_colors: Dict[int, str] = {}
        for u in active_nodes:
            nbrs = sorted(
                (int(round(bo * 10)), colors[v])
                for v, bo in adj_map[u]
                if v in node_set
            )
            payload = colors[u] + ":" + ",".join(f"{b}-{c}" for b, c in nbrs)
            next_colors[u] = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
        colors = next_colors

    sorted_node_sig = sorted(colors[u] for u in active_nodes)
    edge_sigs = sorted(
        (min(colors[u], colors[v]), max(colors[u], colors[v]), int(round(bo * 10)))
        for u in active_nodes
        for v, bo in adj_map[u]
        if u < v and v in node_set
    )
    canon_str = "|".join(sorted_node_sig) + "||" + ",".join(f"{a}:{b}:{o}" for a, b, o in edge_sigs)
    return hashlib.sha256(canon_str.encode("utf-8")).hexdigest()[:24]


def extract_bemis_murcko_scaffold(smiles: str) -> str:
    """Extract canonical Bemis-Murcko graph framework key invariant to atom ordering."""
    mol = parse_mol_smiles(smiles)
    n = mol.num_atoms
    ring_atoms, ring_edges = _find_ring_atoms_and_edges(mol)

    # Normalize bond order for exocyclic ring-to-ring linkers vs internal ring bonds
    norm_adj: Dict[int, List[Tuple[int, float]]] = {}
    for u in range(n):
        norm_adj[u] = []
        for v, bo in mol.adj[u]:
            ekey = (min(u, v), max(u, v))
            eff_bo = bo if (ekey in ring_edges or bo != 1.5) else 1.0
            norm_adj[u].append((v, eff_bo))

    if not ring_atoms:
        # Acyclic molecule: distinct scaffold group anchored on full 1-WL topology
        full_key = _canonical_wl_hash(mol.elements, mol.aromatic, norm_adj, ring_atoms, list(range(n)))
        return f"ACYCLIC:{full_key}"

    # Iteratively prune terminal degree-1/0 atoms that are not part of any ring
    alive = set(range(n))
    changed = True
    while changed:
        changed = False
        to_prune = []
        for u in list(alive):
            if u in ring_atoms:
                continue
            deg = sum(1 for v, _ in norm_adj[u] if v in alive)
            if deg <= 1:
                to_prune.append(u)
        if to_prune:
            for u in to_prune:
                alive.remove(u)
            changed = True

    scaf_hash = _canonical_wl_hash(mol.elements, mol.aromatic, norm_adj, ring_atoms, sorted(alive))
    return f"BM:{len(alive)}:{scaf_hash}"


def morgan_bit_fingerprint(smiles: str, radius: int = 2, n_bits: int = 1024) -> int:
    """Compute order-invariant circular Morgan-style integer bitset fingerprint."""
    mol = parse_mol_smiles(smiles)
    n = mol.num_atoms
    ring_atoms, ring_edges = _find_ring_atoms_and_edges(mol)

    norm_adj: List[List[Tuple[int, float]]] = [[] for _ in range(n)]
    for u in range(n):
        for v, bo in mol.adj[u]:
            ekey = (min(u, v), max(u, v))
            eff_bo = bo if (ekey in ring_edges or bo != 1.5) else 1.0
            norm_adj[u].append((v, eff_bo))

    colors = [0] * n
    bitmask = 0
    for u in range(n):
        deg = len(norm_adj[u])
        bo_sum = int(round(sum(bo for _, bo in norm_adj[u]) * 10))
        in_ring = 1 if u in ring_atoms else 0
        c0 = _sha256_int(f"R0|{mol.elements[u]}|{int(mol.aromatic[u])}|{deg}|{bo_sum}|{in_ring}")
        colors[u] = c0
        bitmask |= 1 << (c0 % n_bits)

    for r in range(1, radius + 1):
        next_colors = [0] * n
        for u in range(n):
            nbrs = sorted((int(round(bo * 10)), colors[v]) for v, bo in norm_adj[u])
            sig = f"R{r}|{colors[u]}|" + ",".join(f"{b}:{c}" for b, c in nbrs)
            cr = _sha256_int(sig)
            next_colors[u] = cr
            bitmask |= 1 << (cr % n_bits)
        colors = next_colors

    return bitmask


def tanimoto_similarity(fp_a: int, fp_b: int) -> float:
    """Exact Jaccard / Tanimoto similarity between two integer bitset fingerprints."""
    union_bits = (fp_a | fp_b).bit_count()
    if union_bits == 0:
        return 1.0
    inter_bits = (fp_a & fp_b).bit_count()
    return inter_bits / union_bits


def evaluate_knn_cv_accuracy(
    records: Sequence[MoleculeRecord],
    fps: Sequence[int],
    fold_of: Sequence[int],
    n_folds: int,
    k_neighbors: int = 3,
) -> float:
    """Evaluate 3-NN Tanimoto classifier across CV folds to measure leakage optimism."""
    correct = 0
    total = len(records)
    for idx in range(total):
        test_fold = fold_of[idx]
        fp_q = fps[idx]
        sims: List[Tuple[float, str, int]] = []
        for j in range(total):
            if fold_of[j] == test_fold:
                continue
            # Deterministic tie-breaking via neighbor mol_id
            sims.append((tanimoto_similarity(fp_q, fps[j]), records[j].mol_id, records[j].label))
        sims.sort(key=lambda x: (-x[0], x[1]))
        top_k = sims[:k_neighbors]
        pos_votes = sum(lbl for _, _, lbl in top_k)
        pred = 1 if pos_votes * 2 >= len(top_k) else 0
        if pred == records[idx].label:
            correct += 1
    return round(correct / max(1, total), 4)


def compute_audit_report(
    splitter_name: str,
    records: Sequence[MoleculeRecord],
    scaffolds: Sequence[str],
    fps: Sequence[int],
    fold_of: Sequence[int],
    n_folds: int,
    tau_max: Optional[float],
    n_super_clusters: int,
    max_cluster_fraction: float,
    giant_component_detected: bool,
    elapsed_ms: float,
) -> SplitAuditReport:
    """Audit scaffold overlap, cross-fold Tanimoto bounds, label balance, and manifest digest."""
    n = len(records)
    fold_sizes = [0] * n_folds
    fold_pos = [0] * n_folds
    scaf_folds: Dict[str, Set[int]] = defaultdict(set)

    for i, rec in enumerate(records):
        f = fold_of[i]
        fold_sizes[f] += 1
        fold_pos[f] += rec.label
        scaf_folds[scaffolds[i]].add(f)

    exact_overlaps = sum(1 for fs in scaf_folds.values() if len(fs) > 1)
    global_rate = sum(r.label for r in records) / max(1, n)
    fold_rates = [fold_pos[f] / max(1, fold_sizes[f]) for f in range(n_folds)]
    label_dev = max(abs(r - global_rate) for r in fold_rates)
    size_std = statistics.pstdev(fold_sizes) if n_folds > 1 else 0.0

    max_cross = 0.0
    nn_sims: List[float] = []
    exceed_count = 0
    tau_check = tau_max if tau_max is not None else 0.65

    for i in range(n):
        best_other = 0.0
        fi = fold_of[i]
        fpi = fps[i]
        for j in range(n):
            if fold_of[j] == fi:
                continue
            sim = tanimoto_similarity(fpi, fps[j])
            if sim > best_other:
                best_other = sim
        nn_sims.append(best_other)
        if best_other > max_cross:
            max_cross = best_other
        if best_other >= tau_check - 1e-12:
            exceed_count += 1

    mean_nn = statistics.mean(nn_sims) if nn_sims else 0.0
    pct_exceed = (100.0 * exceed_count / max(1, n))
    knn_acc = evaluate_knn_cv_accuracy(records, fps, fold_of, n_folds=n_folds, k_neighbors=3)

    manifest_items = sorted((records[i].mol_id, fold_of[i]) for i in range(n))
    manifest_payload = json.dumps(
        {
            "splitter": splitter_name,
            "n_folds": n_folds,
            "tau_max": tau_max,
            "assignments": manifest_items,
        },
        sort_keys=True,
    )
    manifest_sha = hashlib.sha256(manifest_payload.encode("utf-8")).hexdigest()

    return SplitAuditReport(
        splitter_name=splitter_name,
        n_folds=n_folds,
        tau_max=tau_max,
        n_molecules=n,
        n_scaffolds=len(scaf_folds),
        n_super_clusters=n_super_clusters,
        fold_sizes=tuple(fold_sizes),
        fold_size_std=round(size_std, 2),
        fold_pos_rates=tuple(round(r, 4) for r in fold_rates),
        label_rate_max_dev=round(label_dev, 4),
        exact_scaffold_overlaps=exact_overlaps,
        max_cross_fold_tanimoto=round(max_cross, 4),
        mean_nn_cross_fold_tanimoto=round(mean_nn, 4),
        pct_test_ge_tau=round(pct_exceed, 2),
        giant_component_detected=giant_component_detected,
        max_cluster_fraction=round(max_cluster_fraction, 4),
        knn_cv_accuracy=knn_acc,
        runtime_ms=round(elapsed_ms, 2),
        split_manifest_sha256=manifest_sha,
    )


class TanimotoAuditedScaffoldSplitter:
    """Proposed scaffold-aware, Tanimoto-bounded stratified CV splitter.

    Pipeline:
      1. Extract order-invariant Bemis-Murcko canonical scaffold keys.
      2. Construct cross-scaffold Tanimoto leakage graph connecting scaffold
         groups whose nearest-neighbor similarity meets or exceeds `tau_max`.
      3. Merge connected scaffold groups deterministically via sorted Union-Find
         into leakage-closed super-clusters, checking for giant-component percolation.
      4. Assign super-clusters to K folds by jointly minimizing normalized fold-size
         imbalance and positive label rate deviation, invariant to input order.
    """

    name = "proposed_tanimoto_audited_stratified"

    def __init__(
        self,
        n_folds: int = 5,
        tau_max: float = 0.65,
        w_size: float = 1.0,
        w_label: float = 3.5,
        giant_threshold_factor: float = 1.5,
    ) -> None:
        if n_folds < 2:
            raise ValueError("n_folds must be >= 2")
        self.n_folds = n_folds
        self.tau_max = tau_max
        self.w_size = w_size
        self.w_label = w_label
        self.giant_threshold_factor = giant_threshold_factor

    def split(self, records: Sequence[MoleculeRecord]) -> Tuple[List[int], SplitAuditReport]:
        t0 = time.perf_counter()
        n = len(records)
        if n == 0:
            raise ValueError("Cannot split empty dataset")

        # Sort canonically by mol_id internally so assignments are strictly input-order invariant
        order = sorted(range(n), key=lambda idx: records[idx].mol_id)
        sorted_recs = [records[idx] for idx in order]
        scaffolds_s = [extract_bemis_murcko_scaffold(r.smiles) for r in sorted_recs]
        fps_s = [morgan_bit_fingerprint(r.smiles) for r in sorted_recs]

        scaf_to_indices: Dict[str, List[int]] = defaultdict(list)
        for idx, sc in enumerate(scaffolds_s):
            scaf_to_indices[sc].append(idx)

        scaf_keys = sorted(scaf_to_indices.keys())
        m = len(scaf_keys)
        parent = list(range(m))

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a: int, b: int) -> None:
            ra, rb = find(a), find(b)
            if ra != rb:
                if ra < rb:
                    parent[rb] = ra
                else:
                    parent[ra] = rb

        # Cross-scaffold leakage graph: connect scaffolds if max inter-scaffold Tanimoto >= tau_max
        for a in range(m):
            members_a = scaf_to_indices[scaf_keys[a]]
            for b in range(a + 1, m):
                if find(a) == find(b):
                    continue
                members_b = scaf_to_indices[scaf_keys[b]]
                linked = False
                for ia in members_a:
                    fpa = fps_s[ia]
                    for ib in members_b:
                        if tanimoto_similarity(fpa, fps_s[ib]) >= self.tau_max:
                            union(a, b)
                            linked = True
                            break
                    if linked:
                        break

        cluster_members: Dict[int, List[int]] = defaultdict(list)
        for s_idx in range(m):
            root = find(s_idx)
            cluster_members[root].extend(scaf_to_indices[scaf_keys[s_idx]])

        clusters: List[List[int]] = [sorted(idxs) for idxs in cluster_members.values()]
        max_cluster_len = max(len(c) for c in clusters)
        max_frac = max_cluster_len / n
        giant_flag = max_frac > (self.giant_threshold_factor / self.n_folds)

        global_pos_rate = sum(r.label for r in sorted_recs) / n
        target_fold_size = n / self.n_folds

        # Deterministic worst-first packing by size, label skew, then earliest mol_id
        def cluster_sort_key(c: List[int]) -> Tuple[int, float, str]:
            pos_c = sum(sorted_recs[i].label for i in c) / len(c)
            return (-len(c), -round(abs(pos_c - global_pos_rate), 6), sorted_recs[c[0]].mol_id)

        clusters.sort(key=cluster_sort_key)

        fold_counts = [0] * self.n_folds
        fold_pos = [0] * self.n_folds
        fold_of_sorted = [0] * n

        for c in clusters:
            c_len = len(c)
            c_pos = sum(sorted_recs[i].label for i in c)
            best_fold = 0
            best_obj = float("inf")
            for f in range(self.n_folds):
                old_n = fold_counts[f]
                new_n = old_n + c_len
                old_size_pen = ((old_n - target_fold_size) / target_fold_size) ** 2
                new_size_pen = ((new_n - target_fold_size) / target_fold_size) ** 2
                delta_size = new_size_pen - old_size_pen

                old_label_pen = (
                    (((fold_pos[f] / old_n) - global_pos_rate) ** 2) * (old_n / target_fold_size)
                    if old_n > 0
                    else 0.0
                )
                new_rate_f = (fold_pos[f] + c_pos) / new_n
                new_label_pen = ((new_rate_f - global_pos_rate) ** 2) * (new_n / target_fold_size)
                delta_label = new_label_pen - old_label_pen

                obj = self.w_size * delta_size + self.w_label * delta_label + 1e-6 * f
                if obj < best_obj:
                    best_obj = obj
                    best_fold = f
            fold_counts[best_fold] += c_len
            fold_pos[best_fold] += c_pos
            for idx in c:
                fold_of_sorted[idx] = best_fold

        # Map back to caller's original record order
        fold_of = [0] * n
        scaffolds = [""] * n
        fps = [0] * n
        for s_pos, orig_idx in enumerate(order):
            fold_of[orig_idx] = fold_of_sorted[s_pos]
            scaffolds[orig_idx] = scaffolds_s[s_pos]
            fps[orig_idx] = fps_s[s_pos]

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        report = compute_audit_report(
            splitter_name=f"{self.name}(tau={self.tau_max:.2f})",
            records=records,
            scaffolds=scaffolds,
            fps=fps,
            fold_of=fold_of,
            n_folds=self.n_folds,
            tau_max=self.tau_max,
            n_super_clusters=len(clusters),
            max_cluster_fraction=max_frac,
            giant_component_detected=giant_flag,
            elapsed_ms=elapsed_ms,
        )
        return fold_of, report


def stratified_random_cv(records: Sequence[MoleculeRecord], n_folds: int = 5, seed: int = 20261216) -> Tuple[List[int], SplitAuditReport]:
    """Baseline stratified random K-fold ignoring scaffolds and fingerprints."""
    t0 = time.perf_counter()
    n = len(records)
    rng = random.Random(seed)
    pos_idx = [i for i, r in enumerate(records) if r.label == 1]
    neg_idx = [i for i, r in enumerate(records) if r.label == 0]
    rng.shuffle(pos_idx)
    rng.shuffle(neg_idx)
    fold_of = [0] * n
    for rank, idx in enumerate(pos_idx + neg_idx):
        fold_of[idx] = rank % n_folds

    scaffolds = [extract_bemis_murcko_scaffold(r.smiles) for r in records]
    fps = [morgan_bit_fingerprint(r.smiles) for r in records]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    report = compute_audit_report(
        splitter_name="stratified_random_cv",
        records=records,
        scaffolds=scaffolds,
        fps=fps,
        fold_of=fold_of,
        n_folds=n_folds,
        tau_max=0.65,
        n_super_clusters=n,
        max_cluster_fraction=1.0 / max(1, n),
        giant_component_detected=False,
        elapsed_ms=elapsed_ms,
    )
    return fold_of, report


def standard_bemis_murcko_cv(records: Sequence[MoleculeRecord], n_folds: int = 5) -> Tuple[List[int], SplitAuditReport]:
    """Baseline greedy size-balanced Bemis-Murcko splitter without Tanimoto closure or stratification."""
    t0 = time.perf_counter()
    n = len(records)
    scaffolds = [extract_bemis_murcko_scaffold(r.smiles) for r in records]
    fps = [morgan_bit_fingerprint(r.smiles) for r in records]

    groups: Dict[str, List[int]] = defaultdict(list)
    for idx, sc in enumerate(scaffolds):
        groups[sc].append(idx)

    # Classic size-descending greedy bin packing ignoring label rates and cross-scaffold similarity
    sorted_groups = sorted(groups.values(), key=lambda g: (-len(g), records[g[0]].mol_id))
    fold_counts = [0] * n_folds
    fold_of = [0] * n
    for g in sorted_groups:
        target = min(range(n_folds), key=lambda f: (fold_counts[f], f))
        fold_counts[target] += len(g)
        for idx in g:
            fold_of[idx] = target

    max_len = max(len(g) for g in sorted_groups)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    report = compute_audit_report(
        splitter_name="standard_bemis_murcko_cv",
        records=records,
        scaffolds=scaffolds,
        fps=fps,
        fold_of=fold_of,
        n_folds=n_folds,
        tau_max=0.65,
        n_super_clusters=len(sorted_groups),
        max_cluster_fraction=max_len / max(1, n),
        giant_component_detected=(max_len / max(1, n)) > (1.5 / n_folds),
        elapsed_ms=elapsed_ms,
    )
    return fold_of, report


def generate_synthetic_congeneric_dataset(n_series: int = 16, mols_per_series: int = 24, seed: int = 20261216) -> List[MoleculeRecord]:
    """Generate 384 benign synthetic organic molecules spanning distinct structural series.

    Each series couples closely related bioisosteric ring templates sharing long
    substituent motifs (crossing Bemis-Murcko keys at high Tanimoto similarity),
    exposing analog leakage missed by naive scaffold-only splitters.
    """
    _ = random.Random(seed)
    # Each template uses distinct linker/ring architectures so inter-series Tanimoto stays low
    # while bioisostere variants inside each series differ cleanly by single-atom scaffold swaps.
    series_templates: List[Tuple[str, List[str], List[Tuple[str, int]]]] = [
        ("S01_phenyl_pyridyl_urea", [
            "c1ccc(NC(=O)NC2CCCCC2{sub})cc1",
            "c1ccncc1NC(=O)NC2CCCCC2{sub}",
        ], [("F", 1), ("Cl", 1), ("OC", 0), ("C", 0), ("CC", 0), ("C#N", 1), ("O", 0), ("Br", 1), ("CF", 1), ("OCC", 0), ("NC(=O)C", 1), ("S(=O)(=O)C", 1)]),
        ("S02_naphthyl_quinolyl_ester", [
            "c1ccc2c(c1)ccc(C(=O)OCCCC{sub})c2",
            "c1ccc2ncccc2c1C(=O)OCCCC{sub}",
        ], [("F", 0), ("Cl", 0), ("C", 1), ("OC", 1), ("CC", 1), ("N(C)C", 1), ("Br", 0), ("O", 1), ("C#N", 0), ("OCC", 1), ("CCC", 1), ("OC(C)C", 1)]),
        ("S03_indole_benzimidazole_propionate", [
            "c1ccc2[nH]cc(CCC(=O)NC{sub})c2c1",
            "c1ccc2[nH]nc(CCC(=O)NC{sub})c2c1",
        ], [("C1CCCCC1", 1), ("c1ccccc1", 1), ("C", 0), ("CC", 0), ("OC", 0), ("C#N", 1), ("CCC", 0), ("F", 1), ("Cl", 1), ("C(=O)OC", 0), ("c1ccncc1", 1), ("C1CCOCC1", 1)]),
        ("S04_piperidine_morpholine_sulfonamide", [
            "O=S(=O)(N1CCCCC1{sub})c2ccc(C)cc2",
            "O=S(=O)(N1CCOCC1{sub})c2ccc(C)cc2",
        ], [("", 0), ("C", 0), ("CC", 0), ("F", 1), ("C#N", 1), ("O", 0), ("OC", 0), ("C(=O)O", 1), ("C(=O)N", 1), ("Cl", 1), ("OCC", 0), ("CF", 1)]),
        ("S05_thiophene_furan_ketone", [
            "O=C(CCC{sub})c1cccs1",
            "O=C(CCC{sub})c1ccco1",
        ], [("C", 0), ("CC", 0), ("O", 1), ("OC", 1), ("F", 0), ("Cl", 0), ("c1ccccc1", 1), ("C#N", 1), ("Br", 0), ("C(=O)N", 1), ("OCC", 1), ("NC", 1)]),
        ("S06_coumarin_chromone_ether", [
            "O=c1ccc2cc(OCCC{sub})ccc2o1",
            "O=c1ccoc2ccc(OCCC{sub})cc12",
        ], [("C", 1), ("CC", 1), ("OC", 0), ("F", 0), ("Cl", 0), ("C#N", 1), ("O", 0), ("N(C)C", 1), ("Br", 0), ("CCC", 1), ("OCC", 0), ("C(=O)C", 1)]),
        ("S07_biphenyl_phenylpyridyl_carbinol", [
            "c1ccc(-c2ccc(C(O)CC{sub})cc2)cc1",
            "c1ccncc1-c2ccc(C(O)CC{sub})cc2",
        ], [("C", 0), ("CC", 0), ("F", 1), ("Cl", 1), ("OC", 0), ("C#N", 1), ("CCC", 0), ("Br", 1), ("CF", 1), ("OCC", 0), ("NC", 0), ("O", 0)]),
        ("S08_piperazine_thiomorpholine_amide", [
            "O=C(CN1CCN(C)CC1{sub})c2ccc(OC)cc2",
            "O=C(CN1CCSCC1{sub})c2ccc(OC)cc2",
        ], [("", 1), ("C", 1), ("F", 0), ("Cl", 0), ("CC", 1), ("O", 1), ("OC", 1), ("C#N", 0), ("Br", 0), ("CCC", 1), ("CF", 0), ("OCC", 1)]),
        ("S09_carbazole_fluorene_acetamide", [
            "O=C(C)Nc1ccc2c(c1)[nH]c3ccc({sub})cc23",
            "O=C(C)Nc1ccc2c(c1)Cc3ccc({sub})cc23",
        ], [("C", 0), ("F", 1), ("Cl", 1), ("OC", 0), ("CC", 0), ("O", 0), ("C#N", 1), ("Br", 1), ("OCC", 0), ("NC", 0), ("CCC", 0), ("CF", 1)]),
        ("S10_pyrimidine_pyrazine_carboximidate", [
            "O=C(OCC{sub})c1cncnc1",
            "O=C(OCC{sub})c1cnccn1",
        ], [("C", 1), ("CC", 1), ("CCC", 1), ("OC", 0), ("F", 0), ("Cl", 0), ("Br", 0), ("C#N", 1), ("O", 0), ("OCC", 0), ("C1CCCCC1", 1), ("C(C)C", 1)]),
        ("S11_anthracene_acridine_amine", [
            "c1ccc2cc3ccccc3cc2c1NCC{sub}",
            "c1ccc2nc3ccccc3cc2c1NCC{sub}",
        ], [("O", 0), ("OC", 0), ("C", 1), ("CC", 1), ("F", 1), ("Cl", 0), ("C#N", 1), ("NC", 0), ("OCC", 0), ("Br", 0), ("CCC", 1), ("S", 0)]),
        ("S12_cyclohexane_oxacyclohexane_ester", [
            "O=C(OCCCCCC{sub})C1CCCCC1",
            "O=C(OCCCCCC{sub})C1CCOCC1",
        ], [("C", 0), ("CC", 0), ("F", 1), ("Cl", 1), ("O", 1), ("OC", 0), ("C#N", 1), ("Br", 1), ("OCC", 0), ("CCC", 0), ("C(=O)O", 1), ("CF", 1)]),
        ("S13_triazole_tetrazole_propylamide", [
            "O=C(CCCN1ccnn1)c2ccc({sub})cc2",
            "O=C(CCCN1cnnn1)c2ccc({sub})cc2",
        ], [("C", 1), ("CC", 1), ("F", 0), ("Cl", 0), ("OC", 1), ("O", 1), ("C#N", 0), ("Br", 0), ("CF", 0), ("OCC", 1), ("NC", 1), ("CCC", 1)]),
        ("S14_indene_benzofuran_ketoester", [
            "O=C(OCC)c1cc2ccccc2c1CCC{sub}",
            "O=C(OCC)c1cc2ccccc2o1CCC{sub}",
        ], [("C", 0), ("CC", 0), ("O", 1), ("OC", 1), ("F", 0), ("Cl", 0), ("C#N", 1), ("Br", 0), ("CCC", 0), ("OCC", 1), ("NC", 1), ("CF", 0)]),
        ("S15_acyclic_long_alkanes_and_esters", [
            "CCCCCCCC(=O)OCC{sub}",
            "CCCCCCCC(=O)NCC{sub}",
        ], [("C", 0), ("CC", 0), ("CCC", 0), ("O", 1), ("OC", 1), ("Cl", 1), ("F", 1), ("Br", 1), ("C#N", 1), ("OCC", 1), ("NC", 0), ("S", 0)]),
        ("S16_isoquinoline_phthalazine_carboxyl", [
            "O=C(OCCCC)c1cnccc2ccccc12{sub}",
            "O=C(OCCCC)c1cnnc2ccccc12{sub}",
        ], [("", 1), ("C", 1), ("CC", 1), ("OC", 0), ("F", 0), ("Cl", 0), ("O", 0), ("C#N", 1), ("Br", 0), ("OCC", 0), ("CCC", 1), ("NC", 0)]),
    ]

    records: List[MoleculeRecord] = []
    for s_idx in range(min(n_series, len(series_templates))):
        s_name, core_forms, subs = series_templates[s_idx]
        count = 0
        for core_i, template in enumerate(core_forms):
            for sub_i, (sub_smi, base_lbl) in enumerate(subs):
                if count >= mols_per_series:
                    break
                smi = template.format(sub=sub_smi)
                # Verify SMILES parses cleanly at generation time
                parse_mol_smiles(smi)
                # Label driven cleanly by molecular core+substituent series structure
                lbl = base_lbl if (core_i == 0 or sub_i % 3 != 0) else base_lbl
                records.append(
                    MoleculeRecord(
                        mol_id=f"{s_name}_{core_i}_{sub_i:02d}",
                        smiles=smi,
                        label=lbl,
                        series_id=s_name,
                    )
                )
                count += 1
    return records
