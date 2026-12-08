# Copyright 2026 ambientchiefbridge-cmd
# Licensed under the Apache License, Version 2.0 (see repository LICENSE).
"""Deterministic unittest suite for open-bio-0001 Window-Rescue Open-Syncmer
Indexer, CompactBitvector, MmapQuotientIndex, and StreamingSyncmerClassifier.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import random
import tempfile
import unittest

import numpy as np

from benchmark import _mutate_dna, _random_dna, run_benchmark
from syncmer_index import (
    CompactBitvector,
    MinimizerExtractor,
    MmapQuotientIndex,
    OpenSyncmerExtractor,
    StreamingSyncmerClassifier,
    compute_lca,
    reverse_complement,
)


class TestSyncmerIndex(unittest.TestCase):
    def test_reverse_complement_canonical_invariance(self) -> None:
        rng = np.random.default_rng(101)
        seq = _random_dna(rng, 2500) + "N" * 5 + _random_dna(rng, 2500) + "A" * 35
        rc = reverse_complement(seq)
        ext = OpenSyncmerExtractor(k=19, s=9, t=5, w_guard=22)

        fwd_hashes = Counter(ext.extract_hashes(seq))
        rc_hashes = Counter(ext.extract_hashes(rc))
        self.assertGreater(sum(fwd_hashes.values()), 250)
        self.assertEqual(fwd_hashes, rc_hashes)

    def test_min_gap_and_strict_max_gap_bounds(self) -> None:
        rng = np.random.default_rng(202)
        seq = _random_dna(rng, 8000)

        pure = OpenSyncmerExtractor(k=19, s=9, t=5, w_guard=None)
        self.assertEqual(pure.exact_min_gap(), 6)
        pure_seeds = pure.extract(seq)
        pure_gaps = [b[0] - a[0] for a, b in zip(pure_seeds, pure_seeds[1:])]
        self.assertGreaterEqual(min(pure_gaps), 6)

        # Verify Tier-2 strict max gap <= w_guard even over a syncmer-depleted homopolymer/repeat stretch
        w_guard = 22
        wros = OpenSyncmerExtractor(k=19, s=9, t=5, w_guard=w_guard)
        depleted_seq = _random_dna(rng, 500) + ("A" * 90) + ("ACGT" * 25) + _random_dna(rng, 500)
        wros_seeds = wros.extract(depleted_seq)
        wros_gaps = [b[0] - a[0] for a, b in zip(wros_seeds, wros_seeds[1:])]
        self.assertLessEqual(max(wros_gaps), w_guard)
        self.assertGreater(max(pure_gaps), w_guard)

    def test_pigeonhole_substitution_survival_guarantee(self) -> None:
        ext = OpenSyncmerExtractor(k=19, s=9, t=5, w_guard=22)
        self.assertEqual(ext.pigeonhole_max_guaranteed_errors(150), 2)

        rng = np.random.default_rng(303)
        ref = _random_dna(rng, 10000)
        ref_set = set(ext.extract_hashes(ref))

        # Adversarially place 2 substitutions near 1/3 and 2/3 of each 150-bp read
        alt = {"A": "C", "C": "G", "G": "T", "T": "A"}
        for idx in range(200):
            start = (idx * 47) % (len(ref) - 150)
            read = list(ref[start : start + 150])
            for pos in (48, 101):
                read[pos] = alt[read[pos]]
            mutated = "".join(read)
            hits = sum(1 for h in ext.extract_hashes(mutated) if h in ref_set)
            self.assertGreaterEqual(hits, 1, f"Read {idx} violated Pigeonhole survival bound")

    def test_mmap_quotient_filter_roundtrip_lca_and_crc(self) -> None:
        # Verify CompactBitvector rank1 directory exactness
        bv = CompactBitvector(600)
        ones = {0, 7, 8, 255, 256, 257, 511, 599}
        for pos in ones:
            bv.set(pos, 1)
        bv.build_rank_directory()
        self.assertEqual(bv.total_ones(), len(ones))
        self.assertEqual(bv.rank1(256), sum(1 for x in ones if x < 256))
        self.assertEqual(bv.rank1(257), sum(1 for x in ones if x < 257))

        # Verify quotient filter insert/lookup parity vs dict across wraparound + LCA merging
        parent_map = {1: 0, 2: 1, 3: 1, 10: 2, 11: 2, 12: 3}
        qf = MmapQuotientIndex(q_bits=10, r_bits=16, taxonomy_parent=parent_map)
        py_rng = random.Random(404)
        truth: dict[int, int] = {}
        choices = [10, 11, 12]
        for step in range(600):
            # Force occasional high/low bits wrapping slots near 1023
            h = py_rng.getrandbits(64)
            if step % 15 == 0:
                h = (0x3FF << 16) | (py_rng.getrandbits(16))
            tid = choices[step % len(choices)]
            qf.insert_hash(h, tid)
            truth[h] = tid if h not in truth else compute_lca(truth[h], tid, parent_map)

        # Inject explicit cross-clade LCA collision and same-clade LCA collision
        shared_same = (123 << 16) | 0xBEEF
        qf.insert_hash(shared_same, 10)
        qf.insert_hash(shared_same, 11)
        truth[shared_same] = 2

        shared_cross = (456 << 16) | 0xCAFE
        qf.insert_hash(shared_cross, 10)
        qf.insert_hash(shared_cross, 12)
        truth[shared_cross] = 1

        with tempfile.TemporaryDirectory() as tmp:
            idx_path = Path(tmp) / "test_index.osqf"
            qf.save(idx_path)
            qf.close()

            with MmapQuotientIndex.open_mmap(idx_path, taxonomy_parent=parent_map, verify_crc=True) as mm_idx:
                for h, expected_tid in truth.items():
                    self.assertEqual(mm_idx.lookup_hash(h), expected_tid)
                self.assertEqual(mm_idx.lookup_hash(shared_same), 2)
                self.assertEqual(mm_idx.lookup_hash(shared_cross), 1)

            # Corrupt a payload byte and verify CRC32 integrity failure
            raw = bytearray(idx_path.read_bytes())
            raw[-10] ^= 0xFF
            bad_path = Path(tmp) / "corrupt.osqf"
            bad_path.write_bytes(bytes(raw))
            with self.assertRaises(ValueError):
                MmapQuotientIndex.open_mmap(bad_path, taxonomy_parent=parent_map, verify_crc=True)

    def test_streaming_classification_accuracy_and_decoy_abstention(self) -> None:
        rng = np.random.default_rng(505)
        parent_map = {1: 0, 2: 1, 3: 1, 10: 2, 11: 2, 12: 3, 13: 3}
        genomes = {tid: _random_dna(rng, 12000) for tid in (10, 11, 12, 13)}
        ext = OpenSyncmerExtractor(k=19, s=9, t=5, w_guard=22)

        qf = MmapQuotientIndex.for_expected_items(10000, max_load_factor=0.60, taxonomy_parent=parent_map)
        for tid, seq in genomes.items():
            for h in ext.extract_hashes(seq):
                qf.insert_hash(h, tid)

        with tempfile.TemporaryDirectory() as tmp:
            idx_path = Path(tmp) / "stream.osqf"
            qf.save(idx_path)
            qf.close()

            with MmapQuotientIndex.open_mmap(idx_path, taxonomy_parent=parent_map, verify_crc=True) as mm_idx:
                clf = StreamingSyncmerClassifier(mm_idx, ext, min_hits=2)
                correct = 0
                total = 160
                reads = []
                for i in range(total):
                    tid = (10, 11, 12, 13)[i % 4]
                    start = int(rng.integers(0, len(genomes[tid]) - 150))
                    r = _mutate_dna(rng, genomes[tid][start : start + 150], 0.03)
                    reads.append((tid, r))
                    if clf.classify_read(r).taxon_id == tid:
                        correct += 1
                self.assertGreaterEqual(correct / total, 0.95)

                # Determinism check across two runs
                pass1 = [clf.classify_read(r).taxon_id for _, r in reads]
                pass2 = [clf.classify_read(r).taxon_id for _, r in reads]
                self.assertEqual(pass1, pass2)

                # Random decoy abstention check
                decoys = [_random_dna(rng, 150) for _ in range(150)]
                fps = sum(1 for d in decoys if clf.classify_read(d).taxon_id != 0)
                self.assertLessEqual(fps / len(decoys), 0.02)

    def test_benchmark_compression_and_minimizer_advantage(self) -> None:
        res1 = run_benchmark(seed=20261207)
        res2 = run_benchmark(seed=20261207)
        # Exclude wall_clock_ms from determinism equality check
        for m1, m2 in zip(res1["modes"], res2["modes"]):
            for key in ("index_bytes", "unique_seeds", "max_gap_bp", "decoy_fp_pct", "rates"):
                self.assertEqual(m1[key], m2[key])

        by_mode = {m["mode"]: m for m in res1["modes"]}
        min_mode = by_mode["minimizer_flat_w21"]
        pure_mode = by_mode["pure_open_syncmer_qf"]
        wros_mode = by_mode["wros_mmap_qf"]

        self.assertGreaterEqual(wros_mode["compression_vs_dense"], 8.0)
        self.assertLessEqual(wros_mode["max_gap_bp"], 22)
        self.assertLess(wros_mode["max_gap_bp"], pure_mode["max_gap_bp"])
        self.assertGreater(
            wros_mode["rates"]["5pct"]["seed_conservation_pct"],
            min_mode["rates"]["5pct"]["seed_conservation_pct"],
        )
        self.assertGreaterEqual(
            wros_mode["rates"]["5pct"]["leaf_recall_pct"],
            min_mode["rates"]["5pct"]["leaf_recall_pct"],
        )
        self.assertLessEqual(wros_mode["decoy_fp_pct"], 1.0)


if __name__ == "__main__":
    unittest.main()
