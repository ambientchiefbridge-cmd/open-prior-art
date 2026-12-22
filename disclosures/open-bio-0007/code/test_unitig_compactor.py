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
"""Deterministic unittest suite for open-bio-0007."""
from __future__ import annotations

import gc
import random
import tracemalloc
import unittest

from unitig_compactor import (
    CompactorParams,
    CountingBloomFilter4Bit,
    ExactHashDBGCompactor,
    StreamingBloomDBGCompactor,
    UnprunedBloomDBGCompactor,
    decode_kmer,
    encode_kmer,
    generate_synthetic_dataset,
    iter_canonical_kmers,
    revcomp_kmer,
    revcomp_seq,
)


class TestStreamingUnitigCompactor(unittest.TestCase):
    def test_rolling_2bit_encoder_and_revcomp_roundtrip(self) -> None:
        k = 11
        seq = "ACGTNNNACGTACGTGCATGCGTAACGT"
        got = list(iter_canonical_kmers(seq, k))
        expected: list[int] = []
        for i in range(len(seq) - k + 1):
            sub = seq[i : i + k]
            if "N" in sub:
                continue
            fwd = encode_kmer(sub)
            rc = revcomp_kmer(fwd, k)
            self.assertEqual(decode_kmer(fwd, k), sub)
            self.assertEqual(decode_kmer(rc, k), revcomp_seq(sub))
            expected.append(min(fwd, rc))
        self.assertEqual(got, expected)

    def test_cbf_zero_false_negatives_and_conservative_update(self) -> None:
        cbf = CountingBloomFilter4Bit(num_counters=4096, num_hashes=4)
        rng = random.Random(12345)
        truth: dict[int, int] = {}
        for _ in range(1500):
            key = rng.randrange(0, 1 << 32)
            reps = rng.choice([1, 1, 1, 2, 3, 5, 8])
            truth[key] = truth.get(key, 0) + reps
            for _ in range(reps):
                cbf.add(key, conservative=True)
        for key, true_count in truth.items():
            est = cbf.estimate(key)
            self.assertGreaterEqual(est, min(15, true_count))

        # Verify conservative update never inflates already-above-min counters.
        cbf2 = CountingBloomFilter4Bit(num_counters=64, num_hashes=4)
        for _ in range(6):
            cbf2.add(42, conservative=True)
        self.assertEqual(cbf2.estimate(42), 6)

    def test_exact_unitig_equivalence_with_repeats_bubbles_and_errors(self) -> None:
        reads, _ = generate_synthetic_dataset(
            seed=777,
            chrom_len=2_000,
            repeat_len=80,
            plasmid_len=600,
            read_len=90,
            coverage=24,
            error_rate=0.015,
            snp_alt_copy=True,
        )
        params = CompactorParams(
            k=19,
            min_abundance=3,
            cbf_counters=131_072,
            cbf_hashes=4,
            sbf_bits=65_536,
            sbf_hashes=5,
            num_partitions=8,
            cycle_window_radius=24,
        )
        exact = ExactHashDBGCompactor(params).compact(reads)
        stream = StreamingBloomDBGCompactor(params).compact(reads)
        self.assertEqual(exact.solid_kmers, stream.solid_kmers)
        self.assertGreaterEqual(len(exact.unitigs), 6)
        self.assertEqual(exact.unitigs, stream.unitigs)
        self.assertEqual(exact.isolated_cycles, stream.isolated_cycles)
        self.assertEqual(exact.isolated_cycles, 1)

    def test_isolated_circular_plasmid_and_homopolymer_self_loop_recovery(self) -> None:
        rng = random.Random(99)
        plasmid = "".join(rng.choices("ACGT", k=180))
        doubled = plasmid + plasmid[:20]
        reads: list[str] = []
        for _ in range(4):
            for st in range(0, len(plasmid), 15):
                reads.append(doubled[st : st + 40])
            reads.append("A" * 20)

        params = CompactorParams(
            k=11,
            min_abundance=3,
            cbf_counters=4096,
            cbf_hashes=4,
            sbf_bits=2048,
            sbf_hashes=4,
            num_partitions=4,
            cycle_window_radius=8,
        )
        exact = ExactHashDBGCompactor(params).compact(reads)
        stream = StreamingBloomDBGCompactor(params).compact(reads)
        self.assertEqual(exact.unitigs, stream.unitigs)
        self.assertEqual(exact.isolated_cycles, 2)
        self.assertEqual(stream.isolated_cycles, 2)
        self.assertIn("A" * 11, stream.unitigs)
        self.assertTrue(any(len(u) == len(plasmid) + params.k - 1 for u in stream.unitigs))

    def test_high_fp_bloom_stress_pruning_vs_unpruned_fragmentation(self) -> None:
        reads, _ = generate_synthetic_dataset(
            seed=20261222,
            chrom_len=2_000,
            repeat_len=80,
            plasmid_len=600,
            read_len=90,
            coverage=20,
            error_rate=0.018,
            snp_alt_copy=False,
        )
        stress_params = CompactorParams(
            k=21,
            min_abundance=3,
            cbf_counters=131_072,
            cbf_hashes=4,
            sbf_bits=16_384,
            sbf_hashes=4,
            num_partitions=8,
            cycle_window_radius=20,
        )
        exact = ExactHashDBGCompactor(stress_params).compact(reads)
        unpruned = UnprunedBloomDBGCompactor(stress_params).compact(reads)
        pruned = StreamingBloomDBGCompactor(stress_params).compact(reads)

        self.assertNotEqual(unpruned.unitigs, exact.unitigs)
        self.assertGreater(len(unpruned.unitigs), len(exact.unitigs))
        self.assertGreater(pruned.cfp_pruned, 0)
        self.assertEqual(pruned.unitigs, exact.unitigs)
        self.assertEqual(pruned.isolated_cycles, exact.isolated_cycles)

    def test_peak_memory_reduction_and_parameter_validation(self) -> None:
        reads, _ = generate_synthetic_dataset(
            seed=20261222,
            chrom_len=4_500,
            repeat_len=120,
            plasmid_len=1_200,
            read_len=100,
            coverage=26,
            error_rate=0.018,
            snp_alt_copy=True,
        )
        params = CompactorParams(
            k=21,
            min_abundance=3,
            cbf_counters=262_144,
            cbf_hashes=4,
            sbf_bits=131_072,
            sbf_hashes=5,
            num_partitions=8,
            cycle_window_radius=32,
        )
        gc.collect()
        tracemalloc.start()
        exact = ExactHashDBGCompactor(params).compact(reads)
        _, exact_peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        gc.collect()
        tracemalloc.start()
        stream = StreamingBloomDBGCompactor(params).compact(reads)
        _, stream_peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        self.assertEqual(exact.unitigs, stream.unitigs)
        self.assertLess(stream_peak, exact_peak * 0.5)

        with self.assertRaises(ValueError):
            CompactorParams(k=20)
        with self.assertRaises(ValueError):
            CompactorParams(min_abundance=16)
        with self.assertRaises(ValueError):
            CompactorParams(cbf_counters=15)
        with self.assertRaises(ValueError):
            CompactorParams(sbf_bits=100)
        with self.assertRaises(ValueError):
            CompactorParams(num_partitions=0)


if __name__ == "__main__":
    unittest.main()
