# Copyright 2026 ambientchiefbridge-cmd
# Licensed under the Apache License, Version 2.0 (see repository LICENSE).
"""Deterministic 8-cycle streaming lakehouse compaction benchmark (seed=20261208).

Evaluates four policies (no_compaction, size_tiered_binpack, eager_full_zorder,
and heatmap_zorder_bounded) across 96 ingested micro-partitions (~28,000 rows)
and 800 skewed multi-dimensional range queries with a mid-run predicate hotspot shift.
"""
from __future__ import annotations

import json
import time
from typing import Any

import numpy as np

from compaction_planner import (
    QueryHeatmap,
    TableSnapshot,
    ZOrderCompactionPlanner,
    run_eager_full_zorder,
    run_size_tiered_binpack,
)


def generate_workload(seed: int = 20261208, n_cycles: int = 8) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    cycles: list[dict[str, Any]] = []
    next_row_id = 1

    for c_idx in range(n_cycles):
        batches: list[tuple[np.ndarray, np.ndarray]] = []
        # 12 streaming micro-partitions per cycle spanning wide overlapping bands in (x, y)
        for p_idx in range(12):
            n_rows = int(rng.integers(220, 340))
            rids = np.arange(next_row_id, next_row_id + n_rows, dtype=np.int64)
            next_row_id += n_rows
            # Each streaming batch spans one wide band across [0, 1]^2 (strong 2D overlap)
            if p_idx % 2 == 0:
                x = rng.uniform(0.0, 1.0, size=n_rows)
                y_lo = float(rng.uniform(0.0, 0.45))
                y = rng.uniform(y_lo, y_lo + 0.55, size=n_rows)
            else:
                x_lo = float(rng.uniform(0.0, 0.45))
                x = rng.uniform(x_lo, x_lo + 0.55, size=n_rows)
                y = rng.uniform(0.0, 1.0, size=n_rows)
            coords = np.column_stack([x, y]).astype(np.float64)
            batches.append((rids, coords))

        # 100 skewed range queries per cycle; hotspot shifts from (0.2, 0.2) to (0.78, 0.78) at cycle 4
        queries: list[tuple[np.ndarray, np.ndarray]] = []
        for q_idx in range(100):
            if q_idx < 85:
                if c_idx < 4:
                    cx, cy = float(rng.normal(0.22, 0.08)), float(rng.normal(0.22, 0.08))
                else:
                    cx, cy = float(rng.normal(0.78, 0.08)), float(rng.normal(0.78, 0.08))
            else:
                cx, cy = float(rng.uniform(0.08, 0.92)), float(rng.uniform(0.08, 0.92))
            cx = min(0.94, max(0.06, cx))
            cy = min(0.94, max(0.06, cy))
            w = float(rng.uniform(0.04, 0.08))
            h = float(rng.uniform(0.04, 0.08))
            qmin = np.array([max(0.0, cx - w / 2.0), max(0.0, cy - h / 2.0)], dtype=np.float64)
            qmax = np.array([min(1.0, cx + w / 2.0), min(1.0, cy + h / 2.0)], dtype=np.float64)
            queries.append((qmin, qmax))

        cycles.append({"cycle": c_idx, "batches": batches, "queries": queries})
    return cycles


def _run_policy(mode: str, cycles: list[dict[str, Any]], wa_ratio_cap: float = 1.5) -> dict[str, Any]:
    t0 = time.perf_counter()
    snap = TableSnapshot(dims=2, bytes_per_row=64)
    heatmap = QueryHeatmap(grid_res=16, domain_min=(0.0, 0.0), domain_max=(1.0, 1.0), decay=0.985)
    planner = ZOrderCompactionPlanner(target_rows=600, max_group_files=12)

    files_scanned_all: list[int] = []
    bytes_scanned_all: list[int] = []
    pruning_rates: list[float] = []
    ref_digests: list[str] = []
    max_cycle_wa_violation = 0

    for cyc in cycles:
        ingested_this_cycle = 0
        for rids, coords in cyc["batches"]:
            mp = snap.add_partition(rids, coords, count_ingested=True)
            ingested_this_cycle += mp.size_bytes
        ref_digests.append(snap.data_digest())

        # Record predicates and run queries
        for qmin, qmax in cyc["queries"]:
            heatmap.record_query(qmin, qmax)
            _, f_scan, b_scan = snap.query_scan(qmin, qmax)
            total_f = max(1, snap.file_count())
            files_scanned_all.append(f_scan)
            bytes_scanned_all.append(b_scan)
            pruning_rates.append(100.0 * (1.0 - f_scan / total_f))

        budget_bytes = int(wa_ratio_cap * ingested_this_cycle)
        if mode == "no_compaction":
            rewritten = 0
        elif mode == "size_tiered_binpack":
            rewritten = run_size_tiered_binpack(snap, budget_bytes, target_rows=600)
        elif mode == "eager_full_zorder":
            rewritten = run_eager_full_zorder(snap, planner)
        elif mode == "heatmap_zorder_bounded":
            stats = planner.plan_and_compact(snap, heatmap, budget_bytes)
            rewritten = stats["bytes_rewritten"]
        else:
            raise ValueError(f"Unknown mode: {mode!r}")

        if mode in ("size_tiered_binpack", "heatmap_zorder_bounded") and rewritten > budget_bytes:
            max_cycle_wa_violation += 1

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    total_ing = snap.total_ingested_bytes
    total_rew = snap.total_rewritten_bytes
    wa_ratio = total_rew / max(1, total_ing)
    mean_prune = float(np.mean(pruning_rates))
    rewritten_mb = total_rew / (1024.0 * 1024.0)

    return {
        "mode": mode,
        "total_rows": snap.total_rows(),
        "final_file_count": snap.file_count(),
        "ingested_mb": round(total_ing / (1024.0 * 1024.0), 4),
        "rewritten_mb": round(rewritten_mb, 4),
        "write_amplification": round(wa_ratio, 4),
        "wa_budget_violations": max_cycle_wa_violation,
        "mean_files_scanned": round(float(np.mean(files_scanned_all)), 2),
        "mean_kb_scanned": round(float(np.mean(bytes_scanned_all)) / 1024.0, 2),
        "scan_pruning_rate_pct": round(mean_prune, 2),
        "pruning_pct_per_rewritten_mb": round(mean_prune / max(1e-6, rewritten_mb), 2) if rewritten_mb > 0 else 0.0,
        "final_digest": snap.data_digest(),
        "elapsed_ms": round(elapsed_ms, 2),
    }


def run_benchmark(seed: int = 20261208, n_cycles: int = 8) -> dict[str, Any]:
    t0 = time.perf_counter()
    cycles = generate_workload(seed=seed, n_cycles=n_cycles)

    modes = [
        _run_policy("no_compaction", cycles, wa_ratio_cap=1.5),
        _run_policy("size_tiered_binpack", cycles, wa_ratio_cap=1.5),
        _run_policy("eager_full_zorder", cycles, wa_ratio_cap=1.5),
        _run_policy("heatmap_zorder_bounded", cycles, wa_ratio_cap=1.5),
    ]
    baseline_digest = modes[0]["final_digest"]
    for m in modes:
        m["data_preserved"] = m["final_digest"] == baseline_digest

    return {
        "seed": seed,
        "n_cycles": n_cycles,
        "total_queries": n_cycles * 100,
        "wa_ratio_cap": 1.5,
        "wall_clock_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "modes": modes,
    }


if __name__ == "__main__":
    print(json.dumps(run_benchmark(), indent=2))
