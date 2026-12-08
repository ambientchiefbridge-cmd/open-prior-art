# Syncmer-Indexed Streaming Genomic Read Classifier with Exact Minimizer-Gap Error Bounds and Memory-Mapped Compressed Bitvectors

**Disclosure ID:** `open-bio-0001`  
**Domain Track:** `open-bio`  
**CPC Classifications:** `G16B 30/10`, `G16B 50/30`

## Problem Statement & Closest Prior Art

High-throughput taxonomic classification and metagenomic read binning routinely map short and noisy sequencing reads (`100` to `300 bp`) against multi-genome reference catalogs using exact `k`-mer or subsampled seed dictionaries. Storing every canonical `k`-mer across large reference collections inflates hash-table RAM into tens of gigabytes, while dropping subsampling density via standard `(w, k)`-minimizers creates a well-known vulnerability under base substitutions: because a minimizer depends on the minimum hash across `w` overlapping `k`-mers, a single base substitution outside a selected `k`-mer can still overwrite the local minimum of its enclosing window and invalidate an otherwise untouched `k`-mer. Pure open syncmers avoid that context-window coupling by selecting each `k`-mer solely from its internal `s`-mer order, yielding higher conservation under point mutations. However, pure open syncmers impose no upper bound on spacing between consecutive seeds, producing drought spans exceeding `35` to `60` consecutive positions where short mutated reads lose every seed hit. Conversely, pairing sparse subsampling with conventional in-memory hash tables fails to constrain disk-to-RAM working set footprints on edge laptops or streaming containers.

Published indexing and sketching schemes solve individual pieces of this pipeline while leaving a specific architectural gap around worst-case gap-bounded open syncmers coupled directly to memory-mapped quotient-filter bitvectors with lowest-common-ancestor (LCA) collision merging. *Syncmers are more sensitive than minimizers for selecting conserved k-mers in biological sequences* (2021, https://doi.org/10.7717/peerj.10805) introduced open and closed syncmers as context-free alternatives to minimizers and empirically demonstrated superior mutation conservation, without bounding worst-case drought gaps via a conditional sliding-window rescue pass or embedding seeds inside a quotient filter. *Parameterized syncmer schemes improve long-read mapping* (2022, https://doi.org/10.1371/journal.pcbi.1010638) generalized syncmer offset subsets (`p`-syncmers) for noisy long reads without pairing them with a Pigeonhole-bounded `w_guard` fallback and read-only `mmap` quotient-filter rank bitvectors. *Movi Color: fast and accurate long-read classification with the move structure* (2025, https://doi.org/10.1101/2025.05.22.655637) builds compressed BWT move-structure full-text indexes for variable-length exact matching rather than subsampled syncmer quotient tables with explicit worst-case gap rescue. *Super Bloom: Fast and Precise Filter for Streaming k-Mer Queries* (2026, https://doi.org/10.1177/15578666261493564) accelerates approximate set-membership Bloom queries for streaming `k`-mers without storing deterministic taxonomic LCA values inside quotient runs. *Batch, Prefetch, Skip, Orient, Squeeze: Faster, Smaller k-mer dictionaries via the Spectral Burrows-Wheeler transform* (2026, https://doi.org/10.64898/2026.11.09.765318) optimizes SBWT dictionary lookups for dense `k`-mer sets rather than coupling gap-bounded open syncmers to a self-contained binary quotient-filter layout.

This disclosure specifies and enables a deterministic **Window-Rescue Open-Syncmer and Memory-Mapped Quotient Index (`WROS-OSQF`)** combining four mechanisms: (1) a symmetric centered Tier-1 open-syncmer rule (`k = 19, s = 9, t = 5`) guaranteeing minimum spacing `d_min >= 6 bp` and zero context-window fragility; (2) a strand-invariant Tier-2 sliding-window rescue guard (`w_guard = 22`) that fires only inside syncmer droughts to bound maximum inter-seed spacing strictly to `<= w_guard` and prove exact Pigeonhole hit survival for up to `e = 2` arbitrary substitutions on `150 bp` reads; (3) a packed `MmapQuotientIndex` using three `CompactBitvector` metadata arrays (`is_occupied`, `is_continuation`, `is_shifted`) with `256`-bit superblock `rank1` directories, `16`-bit remainders, inline taxonomy LCA merging, and CRC32 header verification over zero-copy read-only `mmap`; and (4) an `O(read_len)`-RAM `StreamingSyncmerClassifier` using root-to-taxon path scoring and branch-margin LCA fallback.

## Detailed Technical Architecture

![Window-Rescue Open-Syncmer Extractor and Memory-Mapped Quotient Filter Architecture](diagrams/architecture.svg)

Processing proceeds across four deterministic stages shared identically between reference index construction and streaming read classification:

1. **Canonical 2-Bit Rolling Encoder (`_encode_seq_bytes` and `SplitMix64`):** Input ASCII nucleotide sequences are mapped through a 256-entry lookup table (`A=0, C=1, G=2, T=3`, ambiguity characters `< 0`) and partitioned into contiguous valid `ACGT` runs. Along each run, two rolling integer registers track the `2*k`-bit forward `k`-mer and its bit-reversed `2*k`-bit complement simultaneously, alongside rolling forward and reverse `2*s`-bit registers. Every canonical `s`-mer (`min(fwd_s, rc_s)`) and canonical `k`-mer (`min(fwd_k, rc_k)`) is hashed via deterministic 64-bit `splitmix64` bijections (`0xA5...` domain salt for `s`-mers, `0x5A...` domain salt for `k`-mers), guaranteeing identical canonical hashes regardless of strand orientation.
2. **Two-Tier Window-Rescue Open-Syncmer Extractor (`OpenSyncmerExtractor`):** Each `k`-mer at offset `i` inspects the `L = k - s + 1 = 11` constituent `s`-mer hashes in `[i, i + L - 1]`. Because `t = 5` sits at the exact symmetric center `(L - 1) / 2`, Tier-1 selects position `i` if and only if the `s`-mer at offset `i + t` is strictly smaller than all `10` neighboring `s`-mers in that window. Tier-2 then scans a sliding window of `w_guard = 22` consecutive `k`-mer positions using an incremental Tier-1 counter. Whenever a window `[start, start + w_guard - 1]` contains zero Tier-1 open syncmers, Tier-2 selects the minimum-hash canonical `k`-mer in that window (applying a palindromic frame tie-break over canonical codes if equal hashes repeat inside low-complexity spans).
3. **Packed Bitvector Quotient Filter (`CompactBitvector` & `MmapQuotientIndex`):** Each extracted 64-bit seed hash `h` splits into a `16`-bit remainder `rem = h & 0xFFFF` and a `q`-bit quotient `quot = (h >> 16) & ((1 << q) - 1)`, with power-of-two capacity `2^q` sized so load factor stays `<= 0.65`. Slot metadata lives in three packed bitvectors (`is_occupied`, `is_continuation`, `is_shifted`) augmented with cumulative `256`-bit superblock popcount directories enabling `O(1)` `rank1(pos)` queries. Remainders within each canonical run stay sorted ascending, while duplicate `(quot, rem)` insertions from distinct synthetic leaves merge their stored `uint16` payload via `compute_lca(existing_tid, new_tid, taxonomy_parent)`. Calling `save()` writes a 28-byte `OSQF0001` header containing parameters, item count, and a `CRC32` over header and payload; `open_mmap()` verifies `CRC32` and maps read-only views directly over the file.
4. **Streaming LCA Read Classifier (`StreamingSyncmerClassifier`):** Each incoming read extracts canonical seed hashes in `O(read_len)` memory and queries `mm_idx.lookup_hash(h)` without allocating reference hash tables in Python heap memory. Matched taxon IDs tally counts by node; reads below `min_hits = 2` abstain (`taxon_id = 0`). Remaining reads evaluate root-to-node path scores (`sum` of hits along the ancestor path to `tid`), compare exclusive descendant support below the LCA against the strongest non-ancestor competitor, and emit either the winning leaf taxon or step up cleanly to their LCA when exclusive support falls below `min_margin_ratio = 0.55`.

## Algorithms, Data Structures & Operating Parameters

### Minimum Spacing, Maximum Drought Bound, and Pigeonhole Survival Proof

Let `k = 19`, `s = 9`, `L = k - s + 1 = 11`, and `t = 5`. Consider two distinct Tier-1 open syncmers starting at positions `i < j` with `delta = j - i`. If `1 <= delta <= min(t, L - 1 - t) = 5`, then both `s`-mer center `i + t` and `s`-mer center `j + t` lie inside the intersection `[j, i + L - 1]` of both `k`-mers' `s`-mer windows. Strict uniqueness at offset `t` then requires `rank(i + t) < rank(j + t)` (from `i`) and `rank(j + t) < rank(i + t)` (from `j`), a contradiction. Hence every adjacent pair of Tier-1 open syncmers obeys `d_min >= min(t, L - 1 - t) + 1 = 6 bp`.

Tier-2 enforces the complementary upper bound and exact substitution survival theorem:

```text
Tier-1 rule:   select k-mer[i]  iff  rank(s-mer[i + t]) < rank(s-mer[i + u]) for all u != t in 0..L-1
Tier-2 guard:  for every window [start, start + w_guard - 1] with count(Tier-1) == 0:
                   emit argmin_{p in [start, start + w_guard - 1]} hash64(canon(k-mer[p]))

Max inter-seed gap:   gap_max <= w_guard   (every w_guard consecutive k-mers contain >= 1 seed)

Pigeonhole survival on read length R with e arbitrary single-base substitutions:
  M = R - k + 1  total k-mers
  Each substitution disrupts at most k overlapping k-mers -> intact k-mers >= M - e * k
  Across e + 1 intact runs between substitutions, longest intact k-mer run satisfies:
    L_intact >= ceil((R - k + 1 - e * k) / (e + 1))

  Guarantee condition:  L_intact >= w_guard   ==>   >= 1 exact intact seed survives
  For R = 150, k = 19, w_guard = 22:
    e = 2  ==>  M - 2*19 = 132 - 38 = 94  ==>  ceil(94 / 3) = 32 >= 22  (100% guaranteed)
    e = 3  ==>  M - 3*19 = 132 - 57 = 75  ==>  ceil(75 / 4) = 19 <  22  (empirical 99.06% at 5% rate)
```

### Binary Quotient-Filter Memory Layout and Rank Directory

Each `MmapQuotientIndex` occupies exact size `28 + 3 * ceil(2^q / 8) + 4 * 2^q` bytes on disk (`4.375` bytes per allocated slot regardless of `k`):

```text
Offset 0..27   : Header (magic="OSQF0001", version=1, k, s, t, w_guard, q_bits, r_bits=16, n_slots, n_items, crc32)
Offset 28..    : is_occupied bitvector     (ceil(n_slots / 8) bytes, 1 bit/slot)
                 is_continuation bitvector (ceil(n_slots / 8) bytes, 1 bit/slot)
                 is_shifted bitvector      (ceil(n_slots / 8) bytes, 1 bit/slot)
                 remainders array          (n_slots * uint16, little-endian)
                 taxon_id array            (n_slots * uint16, little-endian)
```

Rank queries `CompactBitvector.rank1(pos)` add the precomputed `uint32` cumulative popcount at `superblock[pos >> 8]` (`256`-bit stride, `1.56%` RAM metadata overhead) plus at most `31` byte popcounts (`int.bit_count()`) and one masked trailing byte, delivering constant-time bit counting without allocating `64`-bit pointer tables.

### Operating Parameters

| Parameter | Reference Value | Operational Role | Recommended Range |
| --- | --- | --- | --- |
| `k` / `s` / `t` | `19` / `9` / `5` | Canonical `k`-mer size, internal `s`-mer size, symmetric offset (`t = (L-1)/2`) | `k in [15, 31]`, `s in [7, 13]` |
| `w_guard` | `22` `k`-mers | Tier-2 drought rescue window capping max inter-seed gap | `16` to `32` `k`-mers |
| `r_bits` | `16` bits | Quotient remainder width (`uint16`, `2^-16` per-probe FP rate) | `16` bits (`uint16` aligned) |
| `max_load_factor` | `0.65` | Auto-sizing ceiling keeping average quotient clusters short | `0.40` to `0.75` |
| `min_hits` | `2` seeds | Minimum matched seeds required before emitting a non-zero call | `2` to `4` seeds |
| `min_margin_ratio` | `0.55` | Exclusive branch evidence ratio below which classifier steps up to LCA | `0.50` to `0.75` |

## Worked Example & Reproducible Benchmarks

The bundled script `code/benchmark.py` constructs a purely synthetic hierarchical benchmark (`seed = 20261207`, zero biological or personal data) of `16` synthetic genomes (`20,000 bp` each, `320,000 bp` total) arranged in `4` clades of `4` leaves diverging by `10%` from shared synthetic clade ancestors. That divergence retains roughly `13.5%` shared `19`-mers across sibling leaves, exercising deterministic LCA merging inside the index. From those genomes, `960` paired-strand `150 bp` reads (`320` each at `1%`, `3%`, and `5%` uniform base substitution noise) plus `200` random synthetic decoy reads are evaluated across four index architectures:

1. `dense_kmer_flat`: all `311,362` unique canonical `19`-mers stored in sorted `uint64` + `uint16` arrays (`10` bytes/entry).
2. `minimizer_flat_w21`: canonical `(21, 19)`-minimizers density-matched (`9.06%` vs `9.09%`) to open syncmers in sorted flat arrays.
3. `pure_open_syncmer_qf`: Tier-1 open syncmers (`k=19, s=9, t=5`, `w_guard=None`) stored in `MmapQuotientIndex` (`q=16`, `65,536` slots).
4. `wros_mmap_qf`: Proposed Tier-1 + Tier-2 Window-Rescue Open Syncmers (`k=19, s=9, t=5, w_guard=22`) in `MmapQuotientIndex`.

Running `python benchmark.py` locally on Python `3.14.3` (`numpy 2.5.2`) completes the entire suite in `3,983.31 ms` with the following exact measurements:

| Method | Index Bytes | Compression vs Dense | Unique Seeds (Density %) | Max Gap (bp) | 1% Err Recall / Cons. | 3% Err Recall / Cons. | 5% Err Leaf Recall (Lineage Prec.) | 5% Seed Cons. | Decoy FP % | Read Throughput (reads/s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `dense_kmer_flat` | `3,113,620` | `1.00x` | `311,362` (`99.91%`) | `1` | `100.00%` / `100.00%` | `100.00%` / `100.00%` | `99.69%` (`99.69%`) | `100.00%` | `0.00%` | `4,105.7` |
| `minimizer_flat_w21` | `284,460` | `10.95x` | `28,446` (`9.06%`) | `21` | `100.00%` / `100.00%` | `95.94%` / `99.38%` | `85.31%` (`85.94%`) | `97.19%` | `0.00%` | `6,276.7` |
| `pure_open_syncmer_qf` | `286,748` | `10.86x` | `28,343` (`9.09%`) | `37` | `100.00%` / `100.00%` | `98.44%` / `100.00%` | `93.44%` (`94.06%`) | `99.06%` | `0.00%` | `5,703.2` |
| `wros_mmap_qf` | `286,748` | `10.86x` | `28,858` (`9.26%`) | `22` | `100.00%` / `100.00%` | `98.44%` / `100.00%` | `93.75%` (`94.38%`) | `99.06%` | `0.00%` | `4,404.0` |

Adding Tier-2 window rescue adds only `515` seeds (`+0.17%` sequence density, `28,858` vs `28,343`), stays inside the identical `286,748`-byte `q = 16` memory-mapped quotient index (`10.86x` smaller than `dense_kmer_flat` at `0.4403` load factor), cuts maximum inter-seed gap from `37 bp` down to the exact `22 bp` ceiling, and outperforms density-matched `(21, 19)`-minimizers by `+8.44` percentage points in leaf recall (`93.75%` vs `85.31%`) and `+1.87` percentage points in seed conservation (`99.06%` vs `97.19%`) at a `5%` substitution rate while holding decoy false positives at `0.00%`.

## Edge Cases & Failure Modes

1. **Homopolymer and Low-Complexity `s`-Mer Tie Droughts:** Inside stretches such as `A * 35` or tandem dinucleotide/tetranucleotide repeats, all `L = 11` internal `s`-mers hash identically, causing Tier-1 open syncmers to reject every `k`-mer and create arbitrarily long seedless gaps. Tier-2 sliding-window rescue still triggers across every `w_guard = 22` span and applies canonical frame tie-breaking over `(hash64(canon_k), fwd_seq < rev_seq)`, enforcing `gap_max <= 22 bp` while keeping forward and reverse-complement seed multisets identical.
2. **Ambiguity Bases (`N`) Splitting Contiguous `ACGT` Runs:** Non-`ACGT` characters invalidate any `k`-mer spanning them. Partitioning sequences into maximal `ACGT` runs before rolling bit-shift extraction prevents corrupted `2`-bit encodings from leaking across masked gaps while avoiding false cross-gap `k`-mers.
3. **Quotient-Filter Cluster Wraparound and Capacity Exhaustion:** Inserting keys past `0.65` load lengthens linear-probing clusters, and inserting `n_slots` distinct keys would wrap around modulo `2^q`. `MmapQuotientIndex.for_expected_items` sizes `q_bits` dynamically for `<= 0.65` load, while `insert_hash` raises an explicit `OverflowError` before corrupting cluster boundaries and `_find_cluster_start` guards against full-ring cycles.
4. **Cross-Clade Seed Collisions:** Identical `k`-mers shared across sibling synthetic genomes inside a clade would bias downstream votes toward whichever genome happened to be inserted last under naive overwrite semantics. Intercepting matching `(quotient, remainder)` pairs inside `insert_hash` and merging via `compute_lca` shifts shared seeds upward to their exact taxonomic ancestor in place with zero extra slot allocation.
5. **Corrupt, Truncated, or Non-Closed Windows `mmap` Handles:** Partial disk writes or flipped storage bytes silently poison quotient lookups unless validated before read mapping. `open_mmap` enforces exact file size (`HEADER_SIZE + 3 * bv_len + 4 * n_slots`) plus end-to-end header/body `CRC32` verification (raising `ValueError` on mismatch), and `close()` releases cast views before slice views prior to closing the `mmap` and OS file handle so temporary directories unlink cleanly without `WinError 32` descriptor locks.

## Verification Summary

All six deterministic unit tests in `code/test_syncmer_index.py` passed locally via `python -B -m unittest discover -s . -p "test_*.py" -v` (`Ran 6 tests in 8.560s`, exit code `0`, `OK`):

- `test_reverse_complement_canonical_invariance`: validates exact equality of canonical seed hash multisets across forward and reverse-complement strands containing ambiguity bases and homopolymers.
- `test_min_gap_and_strict_max_gap_bounds`: verifies Tier-1 minimum spacing `d_min >= 6 bp` and Tier-2 worst-case gap `<= 22 bp` across both random DNA and engineered syncmer-depleted repeat stretches.
- `test_pigeonhole_substitution_survival_guarantee`: confirms `pigeonhole_max_guaranteed_errors(150) == 2` and verifies `100.0%` seed survival across `200` synthetic `150 bp` reads bearing worst-case evenly spaced `e = 2` substitutions.
- `test_mmap_quotient_filter_roundtrip_lca_and_crc`: validates `CompactBitvector.rank1` superblock parity, `600`-key wraparound quotient insertion parity against Python `dict`, cross-clade LCA merge accuracy, zero-copy `mmap` round-trip, and `ValueError` rejection on a single flipped payload byte.
- `test_streaming_classification_accuracy_and_decoy_abstention`: verifies `>= 95%` leaf classification accuracy on `3%`-mutated synthetic reads, `<= 2%` false positives on random decoys, and bit-identical repeatability across two streaming passes.
- `test_benchmark_compression_and_minimizer_advantage`: confirms bit-identical repeatability of `run_benchmark(seed=20261207)`, `10.86x` compression (`>= 8x`), `22 bp` max gap strictly below `pure_open_syncmer_qf` (`37 bp`), higher `5%` seed conservation and leaf recall than `minimizer_flat_w21`, and `0.0%` decoy false positives.

## License & AI-Assistance Disclosure

- **Disclosure Text and Diagrams (`disclosure.md`, `disclosure.pdf`, `diagrams/*.svg`):** Dedicated to the public domain under **CC0-1.0** (Creative Commons Zero 1.0 Universal; see repository `LICENSE-DISCLOSURES`).
- **Reference Implementation and Tests (`code/*.py`):** Licensed under **Apache-2.0** (Apache License, Version 2.0, including its Section 3 explicit patent license grant; see repository `LICENSE`).
- **AI-Assistance Disclosure:** This defensive prior-art specification, SVG architecture diagram, Python/NumPy reference implementation, synthetic benchmark suite, and deterministic unit tests were drafted and machine-verified with AI assistance (`Gemini 4`) under the Open Prior Art Archive (`ambientchiefbridge-cmd`). All benchmarks and unit tests ran locally on purely synthetic data prior to publication, and the final disclosure bundle is bound to an independent RFC 3161 cryptographic timestamp (`timestamp.tsr`).
