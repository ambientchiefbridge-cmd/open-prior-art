# Copyright 2026 Open Prior Art Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""Deterministic unit tests for Bemis-Murcko Tanimoto-audited stratified CV splitting."""

from __future__ import annotations

from pathlib import Path
import random
import sys
import unittest

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from scaffold_splitter import (
    MoleculeRecord,
    TanimotoAuditedScaffoldSplitter,
    extract_bemis_murcko_scaffold,
    generate_synthetic_congeneric_dataset,
    morgan_bit_fingerprint,
    standard_bemis_murcko_cv,
    tanimoto_similarity,
)


class TestScaffoldSplitter(unittest.TestCase):
    def setUp(self) -> None:
        self.records = generate_synthetic_congeneric_dataset(n_series=16, mols_per_series=24, seed=20261216)

    def test_bemis_murcko_strips_substituents_and_keeps_inter_ring_linkers(self) -> None:
        # Substituted biphenyl analogs must collapse to the same Bemis-Murcko scaffold key
        sc_parent = extract_bemis_murcko_scaffold("c1ccccc1-c2ccccc2")
        sc_sub_a = extract_bemis_murcko_scaffold("Cc1ccc(-c2ccc(OC)cc2)cc1")
        sc_sub_b = extract_bemis_murcko_scaffold("FCc1ccc(-c2ccc(C#N)cc2)cc1")
        # Linker molecule must keep its inter-ring bridge distinct from direct biphenyl
        sc_linked = extract_bemis_murcko_scaffold("c1ccc(CCCc2ccccc2)cc1")
        self.assertEqual(sc_parent, sc_sub_a)
        self.assertEqual(sc_parent, sc_sub_b)
        self.assertNotEqual(sc_parent, sc_linked)

    def test_canonical_scaffold_and_fingerprint_permutation_invariance(self) -> None:
        pairs = [
            ("Cc1ccc(C(=O)O)cc1", "O=C(O)c1ccc(C)cc1"),
            ("n1ccc(-c2ccccc2)cc1", "c1ccccc1-c2ccncc2"),
            ("Cc1ccnc(C(=O)N)c1", "NC(=O)c1cc(C)ccn1"),
        ]
        for smi_a, smi_b in pairs:
            self.assertEqual(extract_bemis_murcko_scaffold(smi_a), extract_bemis_murcko_scaffold(smi_b))
            self.assertEqual(morgan_bit_fingerprint(smi_a), morgan_bit_fingerprint(smi_b))

    def test_zero_scaffold_overlap_and_bounded_tanimoto_leakage(self) -> None:
        splitter = TanimotoAuditedScaffoldSplitter(n_folds=5, tau_max=0.65)
        _, report = splitter.split(self.records)
        self.assertEqual(report.exact_scaffold_overlaps, 0)
        self.assertLess(report.max_cross_fold_tanimoto, 0.65)
        self.assertEqual(report.pct_test_ge_tau, 0.0)
        self.assertFalse(report.giant_component_detected)

    def test_bioisostere_ring_hop_analogs_kept_in_same_fold(self) -> None:
        # Construct close bioisostere pair (phenyl vs pyridyl carrying shared long amide tail)
        mols = [
            MoleculeRecord("M1_phenyl", "O=C(NCCCCCCOC)c1ccccc1", 1),
            MoleculeRecord("M2_pyridyl", "O=C(NCCCCCCOC)c1ccncc1", 1),
            MoleculeRecord("D1_fur", "O=C(OCC)c1ccco1", 0),
            MoleculeRecord("D2_thio", "O=C(OCC)c1cccs1", 0),
            MoleculeRecord("D3_alk", "CCCCCCCCCC(=O)O", 0),
        ]
        self.assertNotEqual(
            extract_bemis_murcko_scaffold(mols[0].smiles),
            extract_bemis_murcko_scaffold(mols[1].smiles),
        )
        sim = tanimoto_similarity(
            morgan_bit_fingerprint(mols[0].smiles),
            morgan_bit_fingerprint(mols[1].smiles),
        )
        self.assertGreaterEqual(sim, 0.65)
        folds, _ = TanimotoAuditedScaffoldSplitter(n_folds=3, tau_max=0.65).split(mols)
        self.assertEqual(folds[0], folds[1])

    def test_input_order_invariance_and_deterministic_certificate(self) -> None:
        splitter = TanimotoAuditedScaffoldSplitter(n_folds=5, tau_max=0.65)
        folds_orig, rep_orig = splitter.split(self.records)

        shuffled = list(self.records)
        random.Random(99).shuffle(shuffled)
        folds_shuf, rep_shuf = splitter.split(shuffled)

        map_orig = {self.records[i].mol_id: folds_orig[i] for i in range(len(self.records))}
        map_shuf = {shuffled[i].mol_id: folds_shuf[i] for i in range(len(shuffled))}
        self.assertEqual(map_orig, map_shuf)
        self.assertEqual(rep_orig.split_manifest_sha256, rep_shuf.split_manifest_sha256)

    def test_label_stratification_beats_unstratified_scaffold_split(self) -> None:
        _, rep_base = standard_bemis_murcko_cv(self.records, n_folds=5)
        _, rep_prop = TanimotoAuditedScaffoldSplitter(n_folds=5, tau_max=0.65).split(self.records)
        self.assertGreater(rep_base.pct_test_ge_tau, 0.0)
        self.assertLessEqual(rep_prop.label_rate_max_dev, rep_base.label_rate_max_dev + 0.02)

    def test_giant_component_guard_flags_overly_low_threshold(self) -> None:
        splitter = TanimotoAuditedScaffoldSplitter(n_folds=5, tau_max=0.18)
        _, rep = splitter.split(self.records)
        self.assertTrue(rep.giant_component_detected)
        self.assertGreater(rep.max_cluster_fraction, 1.5 / 5)


if __name__ == "__main__":
    unittest.main()
