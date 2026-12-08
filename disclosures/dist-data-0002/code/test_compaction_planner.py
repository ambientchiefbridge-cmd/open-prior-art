# Copyright 2026 ambientchiefbridge-cmd
# Licensed under the Apache License, Version 2.0 (see repository LICENSE).
"""Deterministic unittest suite for dist-data-0002 Write-Amplification-Bounded
Lakehouse Micro-Partition Compaction Planner.
"""
from __future__ import annotations

import unittest

import numpy as np

from benchmark import run_benchmark
from compaction_planner import (
    QueryHeatmap,
    TableSnapshot,
    ZOrderCompactionPlanner,
    morton_encode_2d,
    morton_encode_3d,
)


class TestCompactionPlanner(unittest.TestCase):
    def test_morton_code_exact_bit_interleaving_and_monotonicity(self) -> None:
        self.assertEqual(morton_encode_2d(0, 0), 0)
        self.assertEqual(morton_encode_2d(1, 0), 1)
        self.assertEqual(morton_encode_2d(0, 1), 2)
        self.assertEqual(morton_encode_2d(1, 1), 3)
        self.assertEqual(morton_encode_2d(0b10, 0b01), 0b0110)

        self.assertEqual(morton_encode_3d(1, 0, 0), 1)
        self.assertEqual(morton_encode_3d(0, 1, 0), 2)
        self.assertEqual(morton_encode_3d(0, 0, 1), 4)
        self.assertEqual(morton_encode_3d(1, 1, 1), 7)

        # Diagonal monotonicity in 2D Morton curve
        codes = [morton_encode_2d(i, i) for i in range(0, 500, 25)]
        self.assertEqual(codes, sorted(codes))

    def test_exact_data_preservation_and_query_equivalence(self) -> None:
        rng = np.random.default_rng(101)
        snap = TableSnapshot(dims=2, bytes_per_row=64)
        all_rows = []
        rid = 1
        for _ in range(10):
            n = 180
            ids = np.arange(rid, rid + n, dtype=np.int64)
            rid += n
            coords = rng.uniform(0.0, 1.0, size=(n, 2))
            snap.add_partition(ids, coords)
            all_rows.append((ids, coords))

        digest_before = snap.data_digest()
        queries = [
            (
                np.array([float(a), float(b)]),
                np.array([float(a + 0.2), float(b + 0.2)]),
            )
            for a, b in rng.uniform(0.0, 0.8, size=(30, 2))
        ]
        results_before = [snap.query_scan(qmin, qmax)[0] for qmin, qmax in queries]

        heatmap = QueryHeatmap(grid_res=16)
        for qmin, qmax in queries:
            heatmap.record_query(qmin, qmax)
        planner = ZOrderCompactionPlanner(target_rows=450, max_group_files=10)
        stats = planner.plan_and_compact(snap, heatmap, wa_budget_bytes=snap.total_bytes())

        self.assertGreater(stats["groups_compacted"], 0)
        self.assertEqual(snap.data_digest(), digest_before)
        for (qmin, qmax), exp_ids in zip(queries, results_before):
            got_ids, _, _ = snap.query_scan(qmin, qmax)
            np.testing.assert_array_equal(got_ids, exp_ids)

    def test_strict_write_amplification_budget_cap(self) -> None:
        rng = np.random.default_rng(202)
        for ratio in (0.5, 1.0, 1.5):
            snap = TableSnapshot(dims=2, bytes_per_row=64)
            heatmap = QueryHeatmap(grid_res=16)
            planner = ZOrderCompactionPlanner(target_rows=500, max_group_files=8)
            rid = 1
            for _ in range(4):
                ingested = 0
                for _ in range(6):
                    ids = np.arange(rid, rid + 200, dtype=np.int64)
                    rid += 200
                    coords = rng.uniform(0.0, 1.0, size=(200, 2))
                    ingested += snap.add_partition(ids, coords).size_bytes
                heatmap.record_query((0.1, 0.1), (0.3, 0.3))
                budget = int(ratio * ingested)
                res = planner.plan_and_compact(snap, heatmap, wa_budget_bytes=budget)
                self.assertLessEqual(res["bytes_rewritten"], budget)

    def test_heatmap_prioritizes_hot_cluster_and_adapts_on_shift(self) -> None:
        rng = np.random.default_rng(303)
        snap = TableSnapshot(dims=2, bytes_per_row=64)
        rid = 1
        cluster_a_ids: set[int] = set()
        cluster_b_ids: set[int] = set()

        # Cluster A in [0.05, 0.35]^2, Cluster B in [0.65, 0.95]^2 (identical geometry & size)
        for _ in range(4):
            ids_a = np.arange(rid, rid + 200, dtype=np.int64)
            rid += 200
            mp_a = snap.add_partition(ids_a, rng.uniform(0.05, 0.35, size=(200, 2)))
            cluster_a_ids.add(mp_a.file_id)

            ids_b = np.arange(rid, rid + 200, dtype=np.int64)
            rid += 200
            mp_b = snap.add_partition(ids_b, rng.uniform(0.65, 0.95, size=(200, 2)))
            cluster_b_ids.add(mp_b.file_id)

        heatmap = QueryHeatmap(grid_res=16, decay=0.80)
        for _ in range(25):
            heatmap.record_query((0.10, 0.10), (0.28, 0.28))

        planner = ZOrderCompactionPlanner(target_rows=400, max_group_files=8)
        one_cluster_budget = 4 * 200 * 64  # Only enough WA budget to compact 1 cluster
        planner.plan_and_compact(snap, heatmap, wa_budget_bytes=one_cluster_budget)

        # Cluster A files replaced, Cluster B untouched
        self.assertTrue(all(fid not in snap.partitions for fid in cluster_a_ids))
        self.assertTrue(all(fid in snap.partitions for fid in cluster_b_ids))

        # Shift query heat strongly to Cluster B
        for _ in range(60):
            heatmap.record_query((0.70, 0.70), (0.90, 0.90))
        planner.plan_and_compact(snap, heatmap, wa_budget_bytes=one_cluster_budget)
        self.assertTrue(all(fid not in snap.partitions for fid in cluster_b_ids))

    def test_edge_cases_empty_zero_budget_degenerate_and_disjoint(self) -> None:
        planner = ZOrderCompactionPlanner(target_rows=500, max_group_files=8)
        heatmap = QueryHeatmap(grid_res=16)

        # 1. Empty snapshot
        empty = TableSnapshot(dims=2)
        self.assertEqual(planner.plan_and_compact(empty, heatmap, 100000)["groups_compacted"], 0)

        # 2. Zero budget
        snap = TableSnapshot(dims=2, bytes_per_row=64)
        snap.add_partition(np.arange(1, 201), np.full((200, 2), 0.5))
        snap.add_partition(np.arange(201, 401), np.full((200, 2), 0.5))
        self.assertEqual(planner.plan_and_compact(snap, heatmap, 0)["bytes_rewritten"], 0)

        # 3. Degenerate zero-volume identical point bounding boxes
        heatmap.record_query((0.45, 0.45), (0.55, 0.55))
        res_deg = planner.plan_and_compact(snap, heatmap, 100000)
        self.assertEqual(res_deg["groups_compacted"], 1)
        self.assertEqual(snap.file_count(), 1)

        # 4. Already-disjoint properly sized partitions trigger zero rewrites
        disj = TableSnapshot(dims=2, bytes_per_row=64)
        rng = np.random.default_rng(404)
        disj.add_partition(np.arange(1, 601), rng.uniform(0.0, 0.4, size=(600, 2)))
        disj.add_partition(np.arange(601, 1201), rng.uniform(0.6, 1.0, size=(600, 2)))
        self.assertEqual(planner.plan_and_compact(disj, heatmap, 500000)["groups_compacted"], 0)

    def test_benchmark_pruning_and_wa_dominance(self) -> None:
        r1 = run_benchmark(seed=20261208, n_cycles=8)
        r2 = run_benchmark(seed=20261208, n_cycles=8)

        for m1, m2 in zip(r1["modes"], r2["modes"]):
            for field in (
                "total_rows",
                "final_file_count",
                "write_amplification",
                "mean_files_scanned",
                "scan_pruning_rate_pct",
                "final_digest",
                "data_preserved",
            ):
                self.assertEqual(m1[field], m2[field])

        by_mode = {m["mode"]: m for m in r1["modes"]}
        for m in r1["modes"]:
            self.assertTrue(m["data_preserved"])

        prop = by_mode["heatmap_zorder_bounded"]
        no_cmp = by_mode["no_compaction"]
        binpk = by_mode["size_tiered_binpack"]
        eager = by_mode["eager_full_zorder"]

        self.assertEqual(prop["wa_budget_violations"], 0)
        self.assertLessEqual(prop["write_amplification"], r1["wa_ratio_cap"])
        self.assertGreater(prop["scan_pruning_rate_pct"], no_cmp["scan_pruning_rate_pct"])
        self.assertGreater(prop["scan_pruning_rate_pct"], binpk["scan_pruning_rate_pct"])
        self.assertLess(prop["mean_kb_scanned"], no_cmp["mean_kb_scanned"])
        self.assertLess(prop["mean_kb_scanned"], binpk["mean_kb_scanned"])
        self.assertLess(prop["write_amplification"], 0.5 * eager["write_amplification"])


if __name__ == "__main__":
    unittest.main()
