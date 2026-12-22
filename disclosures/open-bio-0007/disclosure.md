# Streaming De Bruijn Graph Unitig Compactor with Bloom-Filter False-Edge Pruning for Low-Memory Reference-Free Read Assembly

**Disclosure ID:** `open-bio-0007`  
**Domain Track:** `open-bio`  
**CPC Classifications:** `G16B 30/20`, `G16B 40/00`

## Problem Statement & Closest Prior Art

Reference-free sequence assembly starts by extracting solid `k`-mers (occurring at least `min_abundance` times) from noisy reads and compacting maximal non-branching paths of the double-stranded de Bruijn graph (dBG) into canonical unitigs. Storing all observed `k`-mers in a hash table wastes most of workstation RAM on singleton and doubleton substitution errors. On our synthetic benchmark (`2,808` reads, `280,800 bp`, `1.8%` substitution error rate, `k = 21`, `min_abundance = 3`), only `10,291` canonical `k`-mers are solid, yet an exact Python `dict` consumes `5.566 MiB` of peak traced heap memory because it retains every low-abundance error `k`-mer simultaneously.

Replacing the solid `k`-mer hash table with a packed 1-bit Bloom filter cuts memory drastically, but unpruned Bloom queries create false-positive vertices adjacent to real solid `k`-mers. Each false-positive neighbor appears to add a phantom branch (`in_deg > 1` or `out_deg > 1`) or phantom extension edge, shattering real unitigs and creating spurious single-`k`-mer outputs. Under a `16 KiB` solid Bloom filter (`12.74 bits` per solid `k`-mer), unpruned compaction fragments `21` exact unitigs into `487` pieces and collapses `N50` from `1,571 bp` to `57 bp`. Under extreme `4 KiB` sizing (`3.18 bits` per solid `k`-mer), unpruned compaction emits `25,888` unitigs totaling `550,747 bp` (`51x` the true `10,711 bp` assembly) and peaks at `8.240 MiB` — worse than the exact hash table.

The automated multi-source prior-art scan (`prior_art_report.json`, `2026-12-22T08:22:35Z`) screened `12` unique indexed references (`source_status.arxiv = "ok"`, `source_status.europepmc = "ok"`, `source_status.openalex = "error:HTTPError"`, `source_status.uspto_patentsview = "skipped_no_api_key"`), returning `novelty_verdict = "NOVEL_DELTA_CONFIRMED"` with `max_overlap_score = 0.07` (duplicate threshold `0.75`). None of the five closest retrieved references combines a conservative-update 4-bit counting Bloom pre-filter, partitioned solid extraction into a 1-bit Bloom filter, partitioned critical false-positive (`cFP`) pruning via `O(1)` paired `(fwd, rev)` neighbor expansion over verified solid partition sets `S_p`, and partitioned deduplicated window-minimum isolated-cycle compaction in pure standard-library code:

- *Π-cyc: A Reference-free SNP Discovery Application using Parallel Graph Search* (arXiv, 2018, http://arxiv.org/abs/1809.06700v1, overlap `0.07`) enumerates SNP bubbles in colored de Bruijn graphs for variant discovery rather than performing bounded-memory streaming unitig compaction with conservative-update CBF pre-filtering and deterministic `cFP` edge pruning.
- *Scalable, ultra-fast, and low-memory construction of compacted de Bruijn graphs with Cuttlefish 2* (Europe PMC, 2022, https://doi.org/10.1186/s13059-022-02743-6, overlap `0.0478`) compacts dBGs using minimal perfect hash functions and per-vertex state arrays built over exact `k`-mer sets rather than a four-pass packed-CBF plus SBF pipeline that eliminates cross-partition false-positive edges into `cFP` without retaining all solid vertices in RAM.
- *A Reference-Free Algorithm for Computational Normalization of Shotgun Sequencing Data* (arXiv, 2012, http://arxiv.org/abs/1203.4802v2, overlap `0.0433`) performs probabilistic digital normalization by downsampling high-coverage reads with a Count-Min sketch rather than recovering exact maximal non-branching unitigs and isolated cycles.
- *ProGenFixer: An Ultrafast and Accurate Tool for Correcting Prokaryotic Genome Sequences Using a Mapping-Free Algorithm* (Europe PMC, 2026, https://doi.org/10.34133/csbj.0183, overlap `0.0395`) targets mapping-free assembly polishing via `k`-mer profile comparison rather than streaming read-to-unitig compaction with false-edge pruning.
- *Accelerating K-mer Frequency Counting with GPU and Non-Volatile Memory* (arXiv, 2017, http://arxiv.org/abs/1712.03254v1, overlap `0.0296`) accelerates raw `k`-mer histogramming on GPU/NVM hardware rather than specifying a CPU-portable, exact-equivalence unitig compaction protocol with Bloom false-edge removal.

This disclosure specifies, implements, and benchmarks a pure Python standard-library four-pass compactor (`unitig_compactor.py`) that achieves `100%` exact canonical unitig equivalence to an exact hash-table dBG while cutting peak traced Python heap memory from `5.566 MiB` to `0.378 MiB` (`14.73x` reduction) at `16 KiB` SBF sizing, and from `5.566 MiB` (exact) and `8.240 MiB` (unpruned) to `3.417 MiB` even under a `4 KiB` high-false-positive stress configuration (`32,962` critical false positives pruned).

## Detailed Technical Architecture

![Streaming De Bruijn Graph Unitig Compactor Architecture](diagrams/architecture.svg)

The pipeline processes an arbitrary sequence of synthetic ACGT reads across four sequential phases using a shared `O(1)` rolling 2-bit canonical `k`-mer encoder (`iter_oriented_kmers` and `iter_canonical_kmers`, with `A=0, C=1, G=2, T=3` and automatic state reset on any non-ACGT symbol such as `N`):

1. **Pass 1 — Conservative-Update 4-Bit Counting Bloom Pre-Filter (`CountingBloomFilter4Bit`):** Streams every canonical read `k`-mer into a packed `bytearray` storing two saturating 4-bit counters per byte (`cbf_counters = 262,144` counters = `128 KiB`). For each insertion, the filter computes `cbf_hashes = 4` double-hashed indices, finds `min_val`, and increments only slots equal to `min_val` (capped at `15`). Conservative updates prevent already-elevated collision slots from drifting upward needlessly while preserving the zero-false-negative invariant: `estimate(x) >= min(15, true_count(x))`.
2. **Pass 2 — Partitioned Solid Extraction into 1-Bit SBF (`_build_cbf_and_sbf`):** Loops over deterministic hash partitions `part = 0 .. num_partitions - 1`. In each iteration, it streams reads, counts only canonical `k`-mers falling in `part` with `cbf.estimate(canon) >= min_abundance` inside a transient `dict`, inserts verified solid `k`-mers (`count >= min_abundance`) into the packed 1-bit `SolidBloomFilter` (`16 KiB`, `8 KiB`, or `4 KiB`), and frees the bucket immediately. After Pass 2 finishes, the `128 KiB` CBF is freed before Pass 3 begins.
3. **Pass 3 — Partitioned Deterministic Critical False-Positive (`cFP`) Pruning:** Eliminates every false positive capable of corrupting Pass 4. For each partition `part`: (a) it counts SBF-positive canonical read `k`-mers falling in `part`, splitting them into the exact partition solid set `S_p` (`count >= min_abundance`) and read false positives (`count < min_abundance`, added directly to `cfp_set`); (b) it expands all `8` directed 1-step graph neighbors of every `u` in `S_p` in `O(1)` using paired `(u, rc)` bit shifts, recording any SBF-positive neighbor outside `S_p` and `cfp_set` into `cand_p`; (c) it discards `S_p` and runs one scan over reads counting keys in `cand_p` with zero neighbor expansion, moving every key with exact count `< min_abundance` into `cfp_set`.
4. **Pass 4 — Partitioned Deduplicated Compaction and Window-Minimum Cycle Extraction (`_compact_paired`):** Streams reads per partition with a transient `seen_p` set so each solid canonical `k`-mer is inspected exactly once per strand orientation rather than once per read copy. Degree checks (`unique_in`, `unique_out`) return `(deg, fwd, rev)` scalar tuples with zero list allocations. Non-branching interior vertices (`in_deg == 1`, `out_deg == 1`, `out_deg(pred) == 1`) enter an alternating bidirectional local-hash-minimum check over radius `r = 32` to capture isolated cycles without maintaining a global visited vertex set. Start seeds and canonical cycle starts are then compacted into sorted canonical unitig strings.

## Algorithms, Data Structures & Operating Parameters

### Exactness Invariant of Critical False-Positive Pruning

Define the membership oracle used in Pass 4 as:

```text
is_exact_solid(canon) := sbf.contains(canon) and (canon not in cfp_set)
```

Because `CountingBloomFilter4Bit` never undercounts and `SolidBloomFilter` has zero false negatives, every true solid `k`-mer `x` satisfies `sbf.contains(x) == True` and is never placed in `cfp_set` (its exact read count is `>= min_abundance` in both Pass 3a and Pass 3c). Conversely, any false positive queried during Pass 4 falls into one of three categories:

1. **Read-resident false positive:** Occurs at least once (and fewer than `min_abundance` times) in the input reads. It is counted during Pass 3a in its owning partition `part = partition_of(x)` and placed into `cfp_set`.
2. **1-step neighbor false positive adjacent to a solid vertex `u`:** Since `u` is solid, `u` enters `S_p` in its owning partition `part = partition_of(u)`. Pass 3b inspects all four outgoing successors and four incoming predecessors of `u` (and by double-strand symmetry, the exact same eight canonical neighbors of `rc(u)`). If the neighbor passes `sbf.contains`, it enters `cand_p`, receives its exact read count in Pass 3c (including `0` for phantom `k`-mers absent from reads), and is placed into `cfp_set`.
3. **Neighborhood queries on `pred(u)` and walk steps:** Pass 4 computes `out_deg(pred(u))` only when `in_deg(u) == 1` and `pred(u)` is already verified solid; every walk step visits only verified solid vertices. Therefore every single query issued to `is_exact_solid` during Pass 4 is guaranteed exact.

### Alternating Bidirectional Window-Minimum Cycle Rule

On an isolated pure cycle of `L` solid `k`-mers (`in_deg == out_deg == 1` everywhere), no node qualifies as a linear start seed. For any simple interior vertex `u` with unique successor `succ(u)`:

- If `succ(u) == u` (length-1 homopolymer self-loop), insert `min(u, rc(u))` directly into `cycle_starts`.
- Otherwise step forward `(ff, fr)` and backward `(bf, br)` in lockstep for up to `r` iterations, checking `(hash64(v), v) >= (hash64(u), u)` and `deg == 1` at each step. If either walk returns to `u`, the component is confirmed as a short isolated cycle immediately. If a walk encounters a smaller hash key or a branch, stop early (rejecting random interior non-minima in `O(1)` expected steps).
- Only strict local minima (roughly `1` per `2r + 1` vertices) are recorded in `checked_local_min` and walked backward until reaching either a branch (linear unitig) or `u` (isolated cycle). Every confirmed cycle is canonicalized to `s* = min(cycle_nodes ∪ rc_cycle_nodes)`, which is strictly unique because `k` is odd (`v != rc(v)` always), and emits `L + k - 1` bases so each cycle `k`-mer appears once.

### Operating Parameters

| Parameter | Default / Benchmark Value | Role / Constraint |
| --- | --- | --- |
| `k` | `21` (`3 <= k <= 31`, odd) | Odd `k` forbids self-palindromic `k`-mers |
| `min_abundance` | `3` (`1 <= m <= 15`) | Solid threshold bounded by 4-bit CBF saturation |
| `cbf_counters` / `cbf_hashes` | `262,144` (`128 KiB`) / `4` | Packed nibble counters with conservative update |
| `sbf_bits` / `sbf_hashes` | `131,072` (`16 KiB`) / `5` | Also tested at `8 KiB` (`4` h.) and `4 KiB` (`4` h.) |
| `num_partitions` | `8` (`1..256`) | Bounds Pass 2, Pass 3 `S_p`, and Pass 4 `seen_p` |
| `cycle_window_radius` | `32` (`1..512`) | Strict local-minimum probe radius `[-r, +r]` |
| `hash_pair` / `partition_of` | 64-bit multiplicative | Double-hashing probe step forced odd |

## Worked Example & Reproducible Benchmarks

`generate_synthetic_dataset` (`seed = 20261222`) constructs two `4,620 bp` linear synthetic chromosomes sharing an exact `120 bp` interspersed repeat (creating two-in, two-out branching junctions), one heterozygous SNP alternate segment (`241 bp` flanking a single substitution bubble), and one `1,200 bp` circular plasmid (using staggered double-stranded reads so every plasmid base has uninterrupted coverage). Sampling at `26x` coverage, `100 bp` read length, and uniform `1.8%` random substitution errors produces `2,808` reads (`280,800 bp`) containing `10,291` solid canonical `k`-mers alongside tens of thousands of low-abundance error `k`-mers. Zero clinical, personal, or real-world sequencing data are used.

Running `python -B disclosures/open-bio-0007/code/benchmark.py` (peak heap measured in isolated `tracemalloc` sessions per method; wall-clock timings include `tracemalloc` instrumentation overhead) produced:

| Case | SBF (b/solid) | Exact? | Unitigs | Total BP | N50 (bp) | Solid | cFP Pruned | Cyc | Peak Heap (MiB) | Reduction vs Exact | Time (s, traced) |
| --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `exact_hash_dbg` | N/A | `True` | `21` | `10,711` | `1,571` | `10,291` | `0` | `0` | `5.566` | `1.00x` | `4.605` |
| `unpruned_bloom_16KiB` | `12.74` | `False` | `487` | `20,296` | `57` | `10,291` | `0` | `0` | `0.297` | `18.75x` | `25.031` |
| `streaming_pruned_16KiB` | `12.74` | `True` | `21` | `10,711` | `1,571` | `10,291` | `448` | `0` | `0.378` | `14.73x` | `48.843` |
| `unpruned_bloom_8KiB` | `6.37` | `False` | `5,701` | `128,338` | `21` | `10,291` | `0` | `0` | `1.771` | `3.14x` | `22.320` |
| `streaming_pruned_8KiB` | `6.37` | `True` | `21` | `10,711` | `1,571` | `10,291` | `5,901` | `0` | `0.995` | `5.59x` | `49.444` |
| `unpruned_bloom_4KiB` | `3.18` | `False` | `25,888` | `550,747` | `21` | `10,291` | `0` | `0` | `8.240` | `0.68x` | `22.335` |
| `streaming_pruned_4KiB` | `3.18` | `True` | `21` | `10,711` | `1,571` | `10,291` | `32,962` | `0` | `3.417` | `1.63x` | `50.312` |

In Pass 1, only `10,484` unique `k`-mers passed the `128 KiB` conservative-update CBF (`193` false-positive error `k`-mers above the `10,291` solid set). At `16 KiB` SBF sizing, adding `cFP` pruning costs `0.081 MiB` over the unpruned ablation (`0.378` vs `0.297 MiB`) while restoring exact equivalence (`21` unitigs, `N50 = 1,571 bp` vs `487` fragmented unitigs, `N50 = 57 bp`) at `14.73x` less memory than `exact_hash_dbg`. Under tight `8 KiB` and `4 KiB` SBF budgets, `streaming_pruned` beats `unpruned_bloom` on both exactness and peak memory (`0.995` vs `1.771 MiB`; `3.417` vs `8.240 MiB`) because unpruned phantom branches blow up `start_seeds` to `10,783` and `47,823`, whereas pruning holds `start_seeds` constant at `42`.

Note on `Cyc = 0` in the main benchmark trace: under uniform `1.8%` random errors and `min_abundance = 3`, a convergent triple-substitution error tip attaches to the `1,200 bp` plasmid ring, turning the isolated cycle into a degree-1 branch junction while still recovering the complete `1,220 bp` plasmid unitig inside the `21` exact unitigs. Dedicated unit tests verify `isolated_cycles == 1` and `isolated_cycles == 2` on error-tip-free rings and homopolymer self-loops.

In an untraced timing profile on the same `16 KiB` workload, `exact_hash_dbg` completed in `0.623 s`, Passes 1–2 took `1.187 s`, Pass 3 took `1.470 s` (`P3a = 0.901 s`, `P3b = 0.085 s`, `P3c = 0.484 s`), and pre-dedup Pass 4 took `13.623 s` before switching to partitioned `seen_p` deduplication and zero-allocation degree probes. The trade-off between `4.6 s` (exact hash table, traced) and `48.8 s` (streaming pruned, traced) represents standard CPU-pass-for-RAM exchange in interpreted Python.

## Edge Cases & Failure Modes

1. **Isolated Circular Plasmids and Length-1 Homopolymer Self-Loops:** Tested explicitly with a `180 bp` circular plasmid (`k = 11`, producing unitig length `180 + 11 - 1 = 190 bp`) and an `A` homopolymer read (`A` x `20`, producing self-loop unitig `A` x `11`). Both `ExactHashDBGCompactor` and `StreamingBloomDBGCompactor` report `isolated_cycles == 2` and identical unitig tuples.
2. **Extreme Undersized Bloom Filter (`cFP` Growth Trade-Off):** When `sbf_bits` drops to `3.18 bits` per solid `k`-mer (`4 KiB`), `cFP` grows to `32,962` entries, driving peak heap to `3.417 MiB`. While still exact and `1.63x` smaller than the exact hash table (`2.41x` smaller than unpruned Bloom), sizing SBF near `10–14 bits` per solid `k`-mer keeps `cFP` below `5%` of solid count (`448` / `10,291` = `4.35%`) and maximizes memory savings (`14.73x`).
3. **4-Bit Counter Saturation (`min_abundance > 15`):** Because each CBF nibble saturates at `15`, setting `min_abundance > 15` would lose exact filtering semantics; `CompactorParams.__post_init__` rejects `min_abundance` outside `[1, 15]`.
4. **Non-ACGT Ambiguous Symbols (`N`) and Invalid Parameters:** `iter_oriented_kmers` resets its rolling bit window on any non-ACGT base so ambiguous runs never pollute `k`-mer counts or bridge unrelated segments. `CompactorParams` rejects even `k`, `k` outside `[3, 31]`, odd `cbf_counters`, non-byte-aligned `sbf_bits`, and zero `num_partitions`.
5. **Memory-Bound vs Pass-Count Trade-Off:** Increasing `num_partitions` shrinks transient `bucket`, `S_p`, and `seen_p` dictionaries linearly at the cost of additional sequential read passes (useful when reads live on disk or SSD).

## Verification Summary

All tests and benchmarks executed locally on Python `3.14.3` (strictly Python `3.12+` standard library, zero external dependencies):

- `python -B -m unittest discover -s disclosures/open-bio-0007/code -p "test_*.py" -v`: **`Ran 6 tests in 66.158s — OK`**, verifying:
  - `test_rolling_2bit_encoder_and_revcomp_roundtrip`
  - `test_cbf_zero_false_negatives_and_conservative_update`
  - `test_exact_unitig_equivalence_with_repeats_bubbles_and_errors`
  - `test_isolated_circular_plasmid_and_homopolymer_self_loop_recovery`
  - `test_high_fp_bloom_stress_pruning_vs_unpruned_fragmentation`
  - `test_peak_memory_reduction_and_parameter_validation`
- `python -B disclosures/open-bio-0007/code/benchmark.py`: verified `exact_match = True` (`21` unitigs, `10,711 bp`, `N50 = 1,571 bp`) across all three pruned SBF sizes (`16 KiB`: `0.378 MiB`, `14.73x` reduction, `cFP = 448`; `8 KiB`: `0.995 MiB`, `5.59x`, `cFP = 5,901`; `4 KiB`: `3.417 MiB`, `1.63x`, `cFP = 32,962`) versus `exact_hash_dbg` (`5.566 MiB`) and fragmented unpruned Bloom baselines (`487`, `5,701`, and `25,888` unitigs).
- `tools/verify_disclosure.py` (`Gate A`, `Gate B`, `Gate C`): executes isolated unittest checks, validates `prior_art_report.json` (`NOVEL_DELTA_CONFIRMED`), SVG sanitization, safety/confidentiality exclusion scans, multi-page PDF structure, RFC 3161 `.tsr` digest binding, and exact SHA-256 entries in `manifest.json`.

## License & AI-Assistance Disclosure

- **Technical Specification and Diagram (`disclosure.md`, `diagrams/architecture.svg`):** Dedicated to the public domain under **CC0 1.0 Universal (`CC0-1.0`)**.
- **Reference Implementation, Benchmark, and Unit Tests (`code/*.py`):** Licensed under the **Apache License, Version 2.0 (`Apache-2.0`)**, including its express patent grant.
- **AI-Assistance Disclosure:** Drafted, implemented, and verified with assistance from **Gemini 4** (`gemini-4-neon`). Every unit test, synthetic benchmark measurement, and cited reference URL was executed and verified locally against the committed bundle files prior to publication.
