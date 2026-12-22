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
"""Reproducible benchmark for open-bio-0007 streaming unitig compaction."""
from __future__ import annotations

import gc
import json
import tracemalloc

from unitig_compactor import (
    CompactionResult,
    CompactorParams,
    ExactHashDBGCompactor,
    StreamingBloomDBGCompactor,
    UnprunedBloomDBGCompactor,
    generate_synthetic_dataset,
)


def _measure_run(compactor, reads: list[str]) -> tuple[CompactionResult, int]:
    gc.collect()
    tracemalloc.start()
    try:
        res = compactor.compact(reads)
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return res, peak_bytes


def run_benchmark() -> dict:
    reads, meta = generate_synthetic_dataset(
        seed=20261222,
        chrom_len=4_500,
        repeat_len=120,
        plasmid_len=1_200,
        read_len=100,
        coverage=26,
        error_rate=0.018,
        snp_alt_copy=True,
    )

    std_params = CompactorParams(
        k=21,
        min_abundance=3,
        cbf_counters=262_144,  # 128 KiB packed 4-bit
        cbf_hashes=4,
        sbf_bits=131_072,  # 16 KiB packed 1-bit (~12.4 bits/solid k-mer)
        sbf_hashes=5,
        num_partitions=8,
        cycle_window_radius=32,
    )
    tight_params = CompactorParams(
        k=21,
        min_abundance=3,
        cbf_counters=262_144,  # 128 KiB packed 4-bit
        cbf_hashes=4,
        sbf_bits=65_536,  # 8 KiB packed 1-bit (~6.2 bits/solid k-mer)
        sbf_hashes=4,
        num_partitions=8,
        cycle_window_radius=32,
    )
    tiny_params = CompactorParams(
        k=21,
        min_abundance=3,
        cbf_counters=262_144,  # 128 KiB packed 4-bit
        cbf_hashes=4,
        sbf_bits=32_768,  # 4 KiB packed 1-bit (~3.1 bits/solid k-mer, high-FP stress)
        sbf_hashes=4,
        num_partitions=8,
        cycle_window_radius=32,
    )

    cases = [
        ("exact_hash_dbg", ExactHashDBGCompactor(std_params), std_params.sbf_bits),
        ("unpruned_bloom_16KiB", UnprunedBloomDBGCompactor(std_params), std_params.sbf_bits),
        ("streaming_pruned_16KiB", StreamingBloomDBGCompactor(std_params), std_params.sbf_bits),
        ("unpruned_bloom_8KiB", UnprunedBloomDBGCompactor(tight_params), tight_params.sbf_bits),
        ("streaming_pruned_8KiB", StreamingBloomDBGCompactor(tight_params), tight_params.sbf_bits),
        ("unpruned_bloom_4KiB", UnprunedBloomDBGCompactor(tiny_params), tiny_params.sbf_bits),
        ("streaming_pruned_4KiB", StreamingBloomDBGCompactor(tiny_params), tiny_params.sbf_bits),
    ]

    exact_set: set[str] | None = None
    exact_peak = 0
    rows: list[dict] = []

    print(
        f"Dataset: seed={meta['seed']}, reads={meta['num_reads']}, "
        f"read_bp={meta['total_read_bp']}, chrom1={meta['chrom1_len']}bp, "
        f"chrom2={meta['chrom2_len']}bp, plasmid={meta['plasmid_len']}bp"
    )
    print(
        f"{'Case':<24} {'Exact?':>6} {'Unitigs':>7} {'TotalBP':>8} {'N50':>6} "
        f"{'Solid':>7} {'cFP':>6} {'Cyc':>3} {'PeakMiB':>8} {'MemRed':>7} {'Time(s)':>7}"
    )
    print("-" * 102)

    for label, compactor, sbf_bits in cases:
        res, peak_bytes = _measure_run(compactor, reads)
        if exact_set is None:
            exact_set = set(res.unitigs)
            exact_peak = peak_bytes
        exact_match = set(res.unitigs) == exact_set
        peak_mib = peak_bytes / (1024 * 1024)
        mem_ratio = exact_peak / max(1, peak_bytes)
        row = {
            "case": label,
            "sbf_kib": sbf_bits // 8192,
            "exact_match": exact_match,
            "unitig_count": len(res.unitigs),
            "total_bp": res.total_bp,
            "n50": res.n50,
            "solid_kmers": res.solid_kmers,
            "cbf_pass_unique": res.cbf_pass_unique,
            "cfp_pruned": res.cfp_pruned,
            "start_seeds": res.start_seeds,
            "isolated_cycles": res.isolated_cycles,
            "peak_bytes": peak_bytes,
            "peak_mib": round(peak_mib, 3),
            "memory_reduction_x": round(mem_ratio, 2),
            "runtime_s": round(res.runtime_s, 3),
        }
        rows.append(row)
        print(
            f"{label:<24} {str(exact_match):>6} {len(res.unitigs):>7} {res.total_bp:>8} "
            f"{res.n50:>6} {res.solid_kmers:>7} {res.cfp_pruned:>6} {res.isolated_cycles:>3} "
            f"{peak_mib:>8.3f} {mem_ratio:>6.2f}x {res.runtime_s:>7.3f}"
        )

    summary = {"dataset": meta, "results": rows}
    print("\nJSON_SUMMARY=" + json.dumps(summary))
    return summary


if __name__ == "__main__":
    run_benchmark()
