# Copyright 2026 ambientchiefbridge-cmd
# Licensed under the Apache License, Version 2.0 (see repository LICENSE).
"""Reproducible synthetic metagenomic benchmark for Window-Rescue Open Syncmers
and MmapQuotientIndex vs dense k-mer, density-matched minimizer, and pure
open-syncmer baselines. Uses 100% synthetic seeded DNA sequences (zero PHI).
"""
from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path
import tempfile
import time
from typing import Any

import numpy as np

from syncmer_index import (
    MinimizerExtractor,
    MmapQuotientIndex,
    OpenSyncmerExtractor,
    StreamingSyncmerClassifier,
    compute_lca,
    extract_dense_kmers,
)

BASES = np.array(["A", "C", "G", "T"])


def _random_dna(rng: np.random.Generator, length: int) -> str:
    idx = rng.integers(0, 4, size=length)
    return "".join(BASES[idx].tolist())


def _mutate_dna(rng: np.random.Generator, seq: str, rate: float) -> str:
    if rate <= 0.0:
        return seq
    chars = list(seq)
    n = len(chars)
    mask = rng.random(n) < rate
    alt = {"A": ("C", "G", "T"), "C": ("A", "G", "T"), "G": ("A", "C", "T"), "T": ("A", "C", "G")}
    for i in np.flatnonzero(mask):
        b = chars[i]
        if b in alt:
            chars[i] = alt[b][int(rng.integers(0, 3))]
    return "".join(chars)


def generate_synthetic_dataset(
    seed: int = 20261207,
    n_clades: int = 4,
    leaves_per_clade: int = 4,
    genome_len: int = 20000,
    read_len: int = 150,
    reads_per_rate: int = 320,
    n_decoys: int = 200,
) -> dict[str, Any]:
    """Generate purely synthetic hierarchical genomes and noisy/decoy reads."""
    rng = np.random.default_rng(seed)
    parent_map: dict[int, int] = {1: 0}
    genomes: dict[int, str] = {}
    leaf_ids: list[int] = []

    next_leaf = 10
    for c in range(n_clades):
        clade_id = 2 + c
        parent_map[clade_id] = 1
        ancestor = _random_dna(rng, genome_len)
        for _ in range(leaves_per_clade):
            tid = next_leaf
            next_leaf += 1
            parent_map[tid] = clade_id
            # 10% divergence preserves ~13.5% shared clade 19-mers (LCA exercises)
            genomes[tid] = _mutate_dna(rng, ancestor, 0.10)
            leaf_ids.append(tid)

    reads_by_rate: dict[float, list[tuple[int, str]]] = {}
    for rate in (0.01, 0.03, 0.05):
        items: list[tuple[int, str]] = []
        for idx in range(reads_per_rate):
            tid = leaf_ids[idx % len(leaf_ids)]
            g = genomes[tid]
            start = int(rng.integers(0, len(g) - read_len + 1))
            raw_read = g[start : start + read_len]
            noisy = _mutate_dna(rng, raw_read, rate)
            # Flip 50% of reads to reverse complement to exercise strand invariance
            if idx % 2 == 1:
                comp = str.maketrans("ACGT", "TGCA")
                noisy = noisy.translate(comp)[::-1]
            items.append((tid, noisy))
        reads_by_rate[rate] = items

    decoys = [_random_dna(rng, read_len) for _ in range(n_decoys)]
    return {
        "parent_map": parent_map,
        "genomes": genomes,
        "leaf_ids": leaf_ids,
        "reads_by_rate": reads_by_rate,
        "decoys": decoys,
    }


def _max_seed_gap(genomes: dict[int, str], extractor: Any) -> int:
    max_gap = 0
    for seq in genomes.values():
        seeds = extractor.extract(seq)
        if len(seeds) >= 2:
            for a, b in zip(seeds, seeds[1:]):
                gap = b[0] - a[0]
                if gap > max_gap:
                    max_gap = gap
    return max_gap


def _build_flat_index(
    genomes: dict[int, str],
    parent_map: dict[int, int],
    extractor: Any,
) -> tuple[np.ndarray, np.ndarray, int, float]:
    t0 = time.perf_counter()
    table: dict[int, int] = {}
    total_seeds = 0
    for tid, seq in genomes.items():
        for _, h in extractor.extract(seq):
            total_seeds += 1
            prev = table.get(h)
            table[h] = tid if prev is None else compute_lca(prev, tid, parent_map)
    keys = np.fromiter(table.keys(), dtype=np.uint64, count=len(table))
    order = np.argsort(keys, kind="mergesort")
    keys = keys[order]
    vals = np.fromiter(table.values(), dtype=np.uint16, count=len(table))[order]
    build_ms = (time.perf_counter() - t0) * 1000.0
    return keys, vals, total_seeds, build_ms


def _classify_flat_read(
    read_seq: str,
    extractor: Any,
    keys: np.ndarray,
    vals: np.ndarray,
    parent_map: dict[int, int],
    min_hits: int = 2,
    min_margin_ratio: float = 0.55,
) -> tuple[int, int]:
    seeds = extractor.extract(read_seq)
    if not seeds:
        return 0, 0
    hits: Counter[int] = Counter()
    matched = 0
    n_keys = len(keys)
    for _, h in seeds:
        idx = int(np.searchsorted(keys, np.uint64(h)))
        if idx < n_keys and int(keys[idx]) == h:
            matched += 1
            hits[int(vals[idx])] += 1
    if matched < min_hits:
        return 0, matched

    def path_of(tid: int) -> list[int]:
        p: list[int] = []
        cur = tid
        while cur > 0:
            p.append(cur)
            nxt = parent_map.get(cur, 0)
            if nxt == cur or nxt == 0:
                break
            cur = nxt
        return p

    scores = {}
    depths = {}
    for tid in hits:
        p = path_of(tid)
        depths[tid] = len(p)
        scores[tid] = sum(hits[a] for a in p)
    ranked = sorted(((scores[t], depths[t], hits[t], t) for t in hits), reverse=True)
    best_tid = ranked[0][3]
    best_path = set(path_of(best_tid))
    comp = [r for r in ranked[1:] if r[3] not in best_path]
    if comp:
        comp_tid = comp[0][3]
        lca_tid = compute_lca(best_tid, comp_tid, parent_map)
        lca_path = set(path_of(lca_tid))
        best_below = sum(hits[n] for n in best_path if n not in lca_path)
        comp_below = sum(hits[n] for n in path_of(comp_tid) if n not in lca_path)
        if best_below + comp_below > 0 and best_below / (best_below + comp_below) < min_margin_ratio:
            return lca_tid, matched
    return best_tid, matched


def _evaluate_flat_mode(
    name: str,
    extractor: Any,
    dataset: dict[str, Any],
) -> dict[str, Any]:
    genomes = dataset["genomes"]
    parent_map = dataset["parent_map"]
    keys, vals, raw_seeds, build_ms = _build_flat_index(genomes, parent_map, extractor)
    index_bytes = int(keys.nbytes + vals.nbytes)
    total_bp = sum(len(s) for s in genomes.values())
    max_gap = _max_seed_gap(genomes, extractor)

    rates_out: dict[str, Any] = {}
    total_reads_timed = 0
    total_query_s = 0.0
    for rate, pairs in dataset["reads_by_rate"].items():
        exact_leaf = 0
        lineage_ok = 0
        seed_conserved = 0
        t0 = time.perf_counter()
        for true_tid, read_seq in pairs:
            pred, matched = _classify_flat_read(read_seq, extractor, keys, vals, parent_map)
            if matched >= 1:
                seed_conserved += 1
            if pred == true_tid:
                exact_leaf += 1
                lineage_ok += 1
            elif pred > 0 and compute_lca(pred, true_tid, parent_map) == pred:
                lineage_ok += 1
        total_query_s += time.perf_counter() - t0
        total_reads_timed += len(pairs)
        n = len(pairs)
        rates_out[f"{int(round(rate * 100))}pct"] = {
            "leaf_recall_pct": round(100.0 * exact_leaf / n, 2),
            "lineage_precision_pct": round(100.0 * lineage_ok / n, 2),
            "seed_conservation_pct": round(100.0 * seed_conserved / n, 2),
        }

    decoy_fp = 0
    for dec in dataset["decoys"]:
        pred, _ = _classify_flat_read(dec, extractor, keys, vals, parent_map)
        if pred != 0:
            decoy_fp += 1

    return {
        "mode": name,
        "index_bytes": index_bytes,
        "unique_seeds": int(len(keys)),
        "seed_density_pct": round(100.0 * raw_seeds / total_bp, 2),
        "max_gap_bp": max_gap,
        "build_ms": round(build_ms, 2),
        "throughput_reads_per_s": round(total_reads_timed / max(1e-9, total_query_s), 1),
        "decoy_fp_pct": round(100.0 * decoy_fp / len(dataset["decoys"]), 2),
        "rates": rates_out,
    }


def _evaluate_qf_mode(
    name: str,
    extractor: OpenSyncmerExtractor,
    dataset: dict[str, Any],
) -> dict[str, Any]:
    genomes = dataset["genomes"]
    parent_map = dataset["parent_map"]
    total_bp = sum(len(s) for s in genomes.values())

    t0 = time.perf_counter()
    all_extracted: list[tuple[int, int]] = []
    for tid, seq in genomes.items():
        for _, h in extractor.extract(seq):
            all_extracted.append((tid, h))
    unique_est = len({h for _, h in all_extracted})
    qf = MmapQuotientIndex.for_expected_items(
        unique_est,
        max_load_factor=0.65,
        taxonomy_parent=parent_map,
        k=extractor.k,
        s=extractor.s,
        t=extractor.t,
        w_guard=extractor.w_guard or 0,
    )
    for tid, h in all_extracted:
        qf.insert_hash(h, tid)
    build_ms = (time.perf_counter() - t0) * 1000.0

    max_gap = _max_seed_gap(genomes, extractor)
    rates_out: dict[str, Any] = {}
    total_reads_timed = 0
    total_query_s = 0.0

    with tempfile.TemporaryDirectory() as tmp:
        idx_path = Path(tmp) / f"{name}.osqf"
        disk_bytes = qf.save(idx_path)
        load_f = qf.load_factor()
        n_items = qf.n_items
        qf.close()

        with MmapQuotientIndex.open_mmap(idx_path, taxonomy_parent=parent_map, verify_crc=True) as mm_idx:
            clf = StreamingSyncmerClassifier(mm_idx, extractor, min_hits=2, min_margin_ratio=0.55)
            for rate, pairs in dataset["reads_by_rate"].items():
                exact_leaf = 0
                lineage_ok = 0
                seed_conserved = 0
                tq = time.perf_counter()
                for true_tid, read_seq in pairs:
                    res = clf.classify_read(read_seq)
                    if res.matched_seeds >= 1:
                        seed_conserved += 1
                    if res.taxon_id == true_tid:
                        exact_leaf += 1
                        lineage_ok += 1
                    elif res.taxon_id > 0 and compute_lca(res.taxon_id, true_tid, parent_map) == res.taxon_id:
                        lineage_ok += 1
                total_query_s += time.perf_counter() - tq
                total_reads_timed += len(pairs)
                n = len(pairs)
                rates_out[f"{int(round(rate * 100))}pct"] = {
                    "leaf_recall_pct": round(100.0 * exact_leaf / n, 2),
                    "lineage_precision_pct": round(100.0 * lineage_ok / n, 2),
                    "seed_conservation_pct": round(100.0 * seed_conserved / n, 2),
                }

            decoy_fp = 0
            for dec in dataset["decoys"]:
                if clf.classify_read(dec).taxon_id != 0:
                    decoy_fp += 1

    return {
        "mode": name,
        "index_bytes": int(disk_bytes),
        "unique_seeds": int(n_items),
        "load_factor": round(load_f, 4),
        "seed_density_pct": round(100.0 * len(all_extracted) / total_bp, 2),
        "max_gap_bp": max_gap,
        "build_ms": round(build_ms, 2),
        "throughput_reads_per_s": round(total_reads_timed / max(1e-9, total_query_s), 1),
        "decoy_fp_pct": round(100.0 * decoy_fp / len(dataset["decoys"]), 2),
        "rates": rates_out,
    }


def run_benchmark(seed: int = 20261207) -> dict[str, Any]:
    t_start = time.perf_counter()
    dataset = generate_synthetic_dataset(seed=seed)

    class _DenseWrapper:
        def extract(self, seq: str) -> list[tuple[int, int]]:
            return extract_dense_kmers(seq, k=19)

    dense_res = _evaluate_flat_mode("dense_kmer_flat", _DenseWrapper(), dataset)
    min_res = _evaluate_flat_mode("minimizer_flat_w21", MinimizerExtractor(k=19, w=21), dataset)
    pure_res = _evaluate_qf_mode(
        "pure_open_syncmer_qf",
        OpenSyncmerExtractor(k=19, s=9, t=5, w_guard=None),
        dataset,
    )
    wros_res = _evaluate_qf_mode(
        "wros_mmap_qf",
        OpenSyncmerExtractor(k=19, s=9, t=5, w_guard=22),
        dataset,
    )

    dense_bytes = dense_res["index_bytes"]
    for row in (dense_res, min_res, pure_res, wros_res):
        row["compression_vs_dense"] = round(dense_bytes / max(1, row["index_bytes"]), 2)

    elapsed_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
    return {
        "seed": seed,
        "total_reference_bp": sum(len(s) for s in dataset["genomes"].values()),
        "n_taxa_leaves": len(dataset["leaf_ids"]),
        "read_len_bp": 150,
        "pigeonhole_guaranteed_errors_w22": OpenSyncmerExtractor(k=19, s=9, t=5, w_guard=22).pigeonhole_max_guaranteed_errors(150),
        "wall_clock_ms": elapsed_ms,
        "modes": [dense_res, min_res, pure_res, wros_res],
    }


if __name__ == "__main__":
    print(json.dumps(run_benchmark(), indent=2))
