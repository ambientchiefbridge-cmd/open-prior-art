# Copyright 2026 Ambient Chief Bridge / Open Prior Art Archive
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Deterministic verification suite for order-invariant SV breakpoint reconciliation."""
from __future__ import annotations

import random
import unittest

from benchmark import generate_synthetic_sv_dataset, run_benchmark
from sv_reconciler import (
    AugmentedIntervalTree,
    ReconcilerConfig,
    SVBreakpointReconciler,
    SVCall,
    compute_microhomology_length,
)


class TestSVBreakpointReconciler(unittest.TestCase):
    def test_interval_tree_exact_parity_with_bruteforce(self) -> None:
        rng = random.Random(101)
        items = []
        for idx in range(250):
            lo = rng.randint(0, 50000)
            hi = lo + rng.randint(20, 1200)
            items.append((lo, hi, idx))
        tree = AugmentedIntervalTree(items)
        for _ in range(40):
            ql = rng.randint(0, 50000)
            qh = ql + rng.randint(10, 1500)
            got = sorted(tree.query_overlaps(ql, qh))
            exp = sorted(idx for lo, hi, idx in items if lo <= qh and hi >= ql)
            self.assertEqual(got, exp)

    def test_microhomology_scanner_and_shift_reconciliation(self) -> None:
        rng = random.Random(202)
        tract = "ACGTGCAATTCGATGCCAATGCTA" * 6  # 144 bp synthetic repeat tract
        prefix = "".join(rng.choice("ACGT") for _ in range(300))
        mid = "".join(rng.choice("ACGT") for _ in range(700))
        suffix = "".join(rng.choice("ACGT") for _ in range(300))
        start = len(prefix)
        end = start + len(tract) + len(mid)
        seq = prefix + tract + mid + tract + suffix
        mh_len = compute_microhomology_length(seq, start, end)
        self.assertGreaterEqual(mh_len, 144)

        c1 = SVCall("c1", "short_read_sr", "chrSim1", start, end, "DEL", end - start, "+-", 10, 55, mh_len=mh_len)
        c2 = SVCall("c2", "long_read_lr", "chrSim1", start + 140, end + 140, "DEL", end - start, "+-", 16, 60, mh_len=mh_len)
        rec = SVBreakpointReconciler().reconcile([c1, c2])
        self.assertEqual(len(rec), 1)
        self.assertEqual(rec[0].callers, ("long_read_lr", "short_read_sr"))
        self.assertGreaterEqual(rec[0].max_shift_bp, 140)
        self.assertGreater(rec[0].reconciled_score, 0.85)

    def test_strand_consistency_blocks_cross_type_and_wrong_strand_merges(self) -> None:
        inv_pp = SVCall("inv1", "short_read_sr", "chrSim2", 4000, 5200, "INV", 1200, "++", 12, 58, mh_len=20)
        inv_mm = SVCall("inv2", "long_read_lr", "chrSim2", 4005, 5205, "INV", 1200, "--", 14, 58, mh_len=20)
        del_ok = SVCall("del1", "short_read_sr", "chrSim2", 8000, 9100, "DEL", 1100, "+-", 12, 55, mh_len=15)
        del_bad = SVCall("del2", "long_read_lr", "chrSim2", 8002, 9102, "DEL", 1100, "++", 12, 55, mh_len=15)
        rec = SVBreakpointReconciler().reconcile([inv_pp, inv_mm, del_ok, del_bad], apply_score_filter=False)
        # Opposite-strand inversions and mis-stranded deletions must remain unmerged
        self.assertEqual(len(rec), 4)
        for item in rec:
            self.assertEqual(len(item.member_ids), 1)

    def test_clique_clustering_prevents_transitive_chaining(self) -> None:
        # Construct A-B compatible, B-C compatible, but A-C incompatible (> budget): clique blocks A+B+C chain
        cfg = ReconcilerConfig(base_bp_tol=55, max_mh_shift_bp=60, min_ro=0.70, min_reconciled_score=0.1)
        a = SVCall("a", "c1", "chrSim3", 1000, 1600, "DEL", 600, "+-", 12, 55, mh_len=25)
        b = SVCall("b", "c2", "chrSim3", 1075, 1675, "DEL", 600, "+-", 14, 58, mh_len=25)
        c = SVCall("c", "c3", "chrSim3", 1150, 1750, "DEL", 600, "+-", 12, 55, mh_len=25)
        rec = SVBreakpointReconciler(cfg).reconcile([a, b, c], apply_score_filter=False)
        self.assertEqual(len(rec), 2)
        for cluster in rec:
            self.assertFalse(set(cluster.member_ids) == {"a", "b", "c"})

    def test_strict_input_permutation_invariance(self) -> None:
        _, calls, _ = generate_synthetic_sv_dataset(seed=505, n_truth=120)
        reconciler = SVBreakpointReconciler()
        baseline = reconciler.reconcile(calls)
        rng = random.Random(606)
        for _ in range(12):
            perm = list(calls)
            rng.shuffle(perm)
            got = reconciler.reconcile(perm)
            self.assertEqual(got, baseline)

    def test_benchmark_determinism_and_f1_dominance(self) -> None:
        b1 = run_benchmark(seed=20261213, n_truth=300)
        b2 = run_benchmark(seed=20261213, n_truth=300)
        self.assertEqual(b1["results"], b2["results"])
        rows = {r["method"]: r for r in b1["results"]}  # type: ignore[index]
        prop = rows["proposed_homology_tree_clique"]
        fixed = rows["fixed_window_greedy_50bp"]
        loose = rows["loose_window_greedy_350bp"]
        self.assertEqual(float(prop["order_invariance_pct"]), 100.0)
        self.assertGreater(float(prop["f1"]), 0.94)
        self.assertGreater(float(prop["f1"]), float(fixed["f1"]))
        self.assertGreater(float(prop["f1"]), float(loose["f1"]))
        self.assertLess(int(prop["duplicate_splits"]), int(fixed["duplicate_splits"]))
        self.assertLess(int(prop["over_merge_errors"]), int(loose["over_merge_errors"]))


if __name__ == "__main__":
    unittest.main()
