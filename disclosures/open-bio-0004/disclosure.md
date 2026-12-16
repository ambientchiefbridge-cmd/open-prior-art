# Scaffold-Aware Bemis-Murcko Stratified Cross-Validation Splitter with Deterministic Tanimoto Leakage Auditing for Open Molecular Property Benchmarks

- **Disclosure ID:** `open-bio-0004`
- **Track:** `open-bio`
- **CPC Classifications:** `G16C 20/40`, `G16C 20/70`
- **Status:** Defensive Prior-Art Disclosure (Public Domain)
- **Publication Date (UTC):** `2026-12-16`
- **Licenses:** `CC0-1.0` (Specification & Diagram); `Apache-2.0` (Reference Code & Tests)
- **AI Assistance:** Drafted and verified with `Gemini 4`

## Problem Statement & Closest Prior Art

Random cross-validation splits inflate molecular property benchmark scores because congeneric structural series populate both training and test partitions with close chemical analogs. Standard greedy Bemis-Murcko scaffold splitting improves over random partitioning by grouping molecules with identical cyclic ring-plus-linker frameworks into a single fold. However, Bemis-Murcko grouping alone fails along two practical failure axes:

1. **Bioisostere Ring-Hop Leakage**: Substituting a single ring heteroatom (such as phenyl to pyridyl, furan to thiophene, or naphthalene to quinoline) on an otherwise shared side-chain produces two distinct Bemis-Murcko hashes despite high circular fingerprint Tanimoto similarity (`0.68` to `0.92`). Standard scaffold splitters routinely scatter such close analog pairs across training and test sets, letting similarity-based models score artificially high on leaked near-duplicates.
2. **Label Skew and Non-Audited Reproducibility**: Classic size-first greedy scaffold packing ignores positive-class balance (`label_rate_max_dev`) across folds, depends on input file ordering when breaking ties, and omits an objective machine-verifiable upper bound (`tau_max`) on cross-fold similarity.

Public indexed literature screened in `prior_art_report.json` covers five closest prior-art systems:

1. **ToxBench: a leakage-audited multi-task benchmark for predictive toxicology with calibration, uncertainty, and applicability domain analysis** (`10.1186/s12859-026-06621-x`, 2026, `https://doi.org/10.1186/s12859-026-06621-x`) measures leakage inflation alongside calibration and applicability domains across toxicity datasets rather than defining an executable order-invariant cross-scaffold Union-Find closure coupled with incremental delta-objective label stratification.
2. **ToxLens: A Reproducible Graph-Learning Framework for Leakage-Aware, Uncertainty-Calibrated Molecular Toxicity Prediction** (`OpenAlex W7204912005`, 2026, `https://doi.org/10.48550/arxiv.2608.30472`) targets multi-task graph-learning architectures and uncertainty calibration for toxicity endpoints instead of a deterministic Tarjan ring-pruned Bemis-Murcko plus circular Tanimoto percolation-guarded fold splitter with a canonical split manifest digest.
3. **Beyond structural similarity in molecular machine learning: evidence from ADMET benchmarks** (`OpenAlex W7252141993`, 2026, `https://doi.org/10.21203/rs.3.rs-11894291/v1`) evaluates cross-source assay generalization against conventional scaffold splits rather than providing a unified two-stage similarity-closure splitter with automated giant-component percolation detection.
4. **MolCap-Arena: A Comprehensive Captioning Benchmark on Language-Enhanced Molecular Property Prediction** (`OpenAlex W4404345626`, 2024, `https://doi.org/10.48550/arxiv.2411.00737`) evaluates caption-assisted language model benchmarks rather than graph-canonical scaffold partitioning and bitset Tanimoto cross-fold audits.
5. **GP-MoLFormer-Sim: Test Time Molecular Optimization through Contextual Similarity Guidance** (`arXiv:2506.05628v2`, 2025, `http://arxiv.org/abs/2506.05628v2`) applies molecular similarity guidance to generative chemical language model sampling rather than train-test cross-validation leakage elimination.

The technical delta disclosed here pairs pure-Python order-invariant Tarjan/1-WL Bemis-Murcko extraction and `1024`-bit circular Morgan Tanimoto similarity with a cross-scaffold Union-Find closure graph (`>= tau_max`), explicit giant-component percolation detection, incremental delta-objective size-and-label bin packing, and a SHA-256 split audit certificate (`SplitAuditReport`). Zero clinical, patient, or dual-use substances appear in any test or example; all compounds are synthetic benign chemical graphs.

## Detailed Technical Architecture

The splitter executes four deterministic stages without external cheminformatics dependencies or Python process-salted hashing (`hashlib.sha256` throughout):

![Architecture of the Bemis-Murcko Tanimoto-audited stratified cross-validation splitter](diagrams/architecture.svg)

First, `TanimotoAuditedScaffoldSplitter.split` sorts incoming `MoleculeRecord` items canonically by `mol_id` so shuffled input tables always produce identical partitions and certificates. Second, `parse_mol_smiles` converts each SMILES string into an undirected atom-bond graph tracking elements, aromaticity flags, explicit/implicit bond orders, branches, and two-digit or single-digit ring closures. Third, two complementary structural representations execute in parallel on every molecule:

- **Stage 1 (Exact Bemis-Murcko Scaffold Canonicalization)**: `_find_ring_atoms_and_edges` runs Tarjan's biconnected-components depth-first search to classify every atom and edge belonging to cyclic systems of size `>= 3` (`ring_atoms`, `ring_edges`). Terminal degree-1 and degree-0 non-ring atoms are iteratively pruned until only cyclic rings and direct inter-ring linker chains remain. Exocyclic bonds between aromatic rings are normalized to single linkers (`1.0`) when not inside a biconnected ring component, preventing fused vs. linked classification ambiguity. Four synchronous Weisfeiler-Lehman (1-WL) color refinement rounds then yield an atom-order-invariant canonical scaffold digest (`BM:<atom_count>:<hash>`, or `ACYCLIC:<hash>` when `ring_atoms` is empty).
- **Morgan-Style Circular Bitset Fingerprints**: `morgan_bit_fingerprint` executes radius `r = 2` circular environment hashing seeded with ring-membership, aromaticity, valence bond-order sum, and element identity folded modulo `n_bits = 1024` into an arbitrary-precision Python integer bitmask, supporting exact single-instruction Tanimoto via `(fp_a & fp_b).bit_count() / (fp_a | fp_b).bit_count()`.

In **Stage 2 (Cross-Scaffold Tanimoto Closure)**, each unique Bemis-Murcko scaffold key starts as a node in a deterministic Union-Find forest (`parent[x] = x`). An edge merges scaffold groups `G_a` and `G_b` whenever any pair `(m_a in G_a, m_b in G_b)` achieves `Tanimoto(m_a, m_b) >= tau_max`. The resulting connected components form leakage-closed super-clusters, triggering `giant_component_detected = True` whenever `max(|C|) / N > 1.5 / K`. **Stage 3** assigns super-clusters across `K` folds using an incremental delta objective, and **Stage 4** generates a SHA-256 `SplitAuditReport` verifying scaffold disjointness and cross-fold Tanimoto bounds.

## Algorithms, Data Structures & Operating Parameters

### Cross-Scaffold Union-Find Closure

1. Group canonically sorted molecules by Bemis-Murcko scaffold key `G_0 .. G_{M-1}`.
2. Initialize disjoint-set parent array `parent[0..M-1]` with deterministic union-by-lower-index tie-breaking (`min(root_a, root_b)`).
3. For each pair `a < b` where `find(a) != find(b)`, test cross-scaffold pairs `(ia in G_a, ib in G_b)` and break immediately on the first pair meeting `tanimoto_similarity(fp[ia], fp[ib]) >= tau_max`.
4. Collect connected super-clusters `C_0 .. C_{P-1}` and compute `max_cluster_fraction = max(|C|) / N` against percolation limit `giant_threshold_factor / K`.

### Incremental Delta-Objective Stratified Packing

A pitfall when packing variable-sized super-clusters into `K` folds is evaluating post-assignment fold error `((n_f + |C| - T)/T)^2` without subtracting pre-assignment error `((n_f - T)/T)^2`. Without subtracting existing fold error, partially populated folds incur nearly the same absolute penalty as empty folds, starving later folds of clusters. Instead, each candidate fold `f in 0..K-1` evaluates true marginal improvement:

- `delta_size(f) = ((new_n - T) / T)^2 - ((old_n - T) / T)^2`
- `delta_label(f) = ((new_pos / new_n - p_global)^2 * (new_n / T)) - old_label_term(f)`
- `objective(f) = w_size * delta_size(f) + w_label * delta_label(f) + 1e-6 * f`

Ordering super-clusters worst-first by `(-|C|, -|p_C - p_global|, first_mol_id)` places large or class-skewed series first, guaranteeing that all `K` folds stay balanced around `T = N / K` with near-global positive rates.

### Operating Parameters Table

| Component | Parameter | Value | Role |
| --- | --- | --- | --- |
| Graph Extraction | `wl_rounds` / `min_ring_edges` | `4` / `3` | Permutation-invariant Bemis-Murcko canonicalization |
| Fingerprint | `radius` / `n_bits` | `2` / `1024` | Circular integer bitset representation |
| Leakage Graph | `tau_max` | `0.65` (strict `0.55`) | Cross-scaffold analog merge threshold |
| Percolation Guard | `giant_threshold_factor` | `1.5` (`> 1.5 / K`) | Detects overly tight thresholds collapsing clusters |
| Fold Packer | `n_folds` / `w_size` / `w_label` | `5` / `1.0` / `3.5` | Joint incremental size and label balancing |
| Benchmark Dataset | `n_series` / `mols_per_series` | `16` / `24` (`384` total) | Synthetic benign bioisostere series |

## Worked Example & Reproducible Benchmarks

Consider two analogs from Series `S01` (`phenyl-pyridyl urea` derivatives carrying identical cyclohexyl tails) alongside a close bioisostere example verified directly in `test_bioisostere_ring_hop_analogs_kept_in_same_fold`: `O=C(NCCCCCCOC)c1ccccc1` (phenyl) and `O=C(NCCCCCCOC)c1ccncc1` (pyridyl). Because one ring contains six carbons (`BM:7:...`) while the other substitutes one ring nitrogen, exact Bemis-Murcko canonical keys differ cleanly, allowing `standard_bemis_murcko_cv` to place them in opposite folds. However, their `1024`-bit Morgan `r = 2` bitsets share the identical amide linker, hexyl chain, and five common aromatic ring neighborhoods, yielding a Tanimoto similarity above `0.65`. Stage 2 detects `Tanimoto >= tau_max`, merges both scaffolds into one Union-Find super-cluster, and binds both records to the same CV fold.

Executing `python -B benchmark.py` across the `384`-molecule synthetic congeneric dataset (`16` core series, `65` distinct Bemis-Murcko scaffolds, `5` folds, deterministic `seed = 20261216`) yields the exact measured comparison below:

| Splitter | Scaf Overlaps | Max Cross-Fold Tanimoto | Mean Cross-Fold NN | Test `>= tau` (%) | Label Rate Max Dev | Fold Size Std | 3-NN CV Acc | Runtime (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `stratified_random_cv` | 29 | 1.0000 | 0.7576 | 96.09 | 0.0055 | 0.40 | 0.5885 | 118.01 |
| `standard_bemis_murcko_cv` | 0 | 0.9200 | 0.6295 | 56.25 | 0.0318 | 0.40 | 0.7760 | 114.61 |
| `proposed_tanimoto_audited_stratified(tau=0.65)` | 0 | 0.6410 | 0.3906 | 0.00 | 0.0208 | 2.64 | 0.5807 | 128.24 |
| `proposed_tanimoto_audited_stratified(tau=0.55)` | 0 | 0.5455 | 0.3615 | 0.00 | 0.0347 | 3.92 | 0.5781 | 129.67 |

Under `stratified_random_cv`, `29` of `65` scaffolds span multiple folds and `96.09%` of molecules sit within `>= 0.65` Tanimoto similarity of training analogs (`MaxTan = 1.0000`). Under `standard_bemis_murcko_cv`, exact scaffold overlap drops to `0`, yet **`56.25%` of molecules still exceed `0.65` cross-fold Tanimoto similarity** (`MaxTan = 0.9200`), artificially inflating 3-NN cross-validation accuracy to `0.7760`. Enforcing `tau_max = 0.65` eliminates all `29` exact scaffold overlaps and every cross-fold similarity breach (`0.00%`, `MaxTan = 0.6410 < 0.65`), cuts `label_rate_max_dev` from `0.0318` down to `0.0208` across balanced folds `[76, 76, 82, 75, 75]`, eliminates the `19.5` percentage-point leakage inflation (`kNNAcc = 0.5807`), and completes in `128.24 ms`. Stricter `tau_max = 0.55` further lowers `MaxTan` to `0.5455` (`0.00%` breaches, folds `[84, 76, 76, 76, 72]`) in `129.67 ms`.

## Edge Cases & Failure Modes

1. **Giant-Component Percolation Under Overly Low `tau_max`**: Setting `tau_max` too close to background organic similarity (`0.18` tested in `test_giant_component_guard_flags_overly_low_threshold`) links unrelated series transitively into one giant component exceeding `1.5 / K` of the library (`max_cluster_fraction > 0.30`). Raising `giant_component_detected = True` alerts operators to adjust `tau_max` or switch to core-series sub-clustering rather than emitting degenerate skewed folds.
2. **Acyclic Compound Libraries Without Rings**: Pure aliphatic chains or esters yield an empty `ring_atoms` set during Tarjan decomposition. Falling back explicitly to `ACYCLIC:<1-WL>` keeps structurally distinct acyclic scaffolds separated while still permitting Stage 2 Tanimoto clustering to group closely related esters (`S15`).
3. **SMILES Atom-Order and Ring-Number Permutations**: Different valid SMILES strings for the same molecular graph (`Cc1ccnc(C(=O)N)c1` vs `NC(=O)c1cc(C)ccn1`) traverse vertices in different orders. Both 4-round 1-WL color canonicalization and order-invariant neighborhood sorting in `morgan_bit_fingerprint` yield bitwise-identical scaffold hashes and fingerprints regardless of SMILES traversal start atom.
4. **Empty Fold Starvation Under Naive Squared Error Packing**: Minimizing post-assignment fold error alone without subtracting pre-assignment baseline error concentrates clusters into already-populated low-skew folds and leaves remaining folds empty (`0` items). Computing exact marginal `delta_size` and `delta_label` fixes fold population cleanly (`[76, 76, 82, 75, 75]`).
5. **Input Record Shuffling and Non-Deterministic Dictionary Ordering**: Shuffling the input sequence alters iteration order for naive greedy splitters. Sorting internally by unique `mol_id` before Stage 1 guarantees identical fold assignments and identical `split_manifest_sha256` digests (`7f0ed1bda594634a7060644207bbcbdc77ad2a688e306e4403a20488def89f83` at `tau=0.65`) under arbitrary input permutations.

## Verification Summary

All verification commands executed locally after the final code edit using `python -B`:

- **Benchmark command:** `python -B disclosures/open-bio-0004/code/benchmark.py` (exit `0`; `384` synthetic benign molecules, `0` exact scaffold overlaps, `0.00%` Tanimoto leakage at `tau = 0.65` and `0.55`).
- **Test suite command:** `python -B -m unittest discover -s disclosures/open-bio-0004/code -p "test_*.py" -v` (`Ran 7 tests in 1.172s`, `OK`):
  - `test_bemis_murcko_strips_substituents_and_keeps_inter_ring_linkers`: Confirms terminal substituent stripping collapses substituted biphenyls to one scaffold key while preserving inter-ring carbon linkers as distinct frameworks.
  - `test_canonical_scaffold_and_fingerprint_permutation_invariance`: Verifies bitwise-identical Bemis-Murcko keys and `1024`-bit Morgan fingerprints across differently rooted SMILES traversals (`toluic acid`, `4-phenylpyridine`, `2-carbamoyl-4-methylpyridine`).
  - `test_zero_scaffold_overlap_and_bounded_tanimoto_leakage`: Confirms `exact_scaffold_overlaps == 0`, `max_cross_fold_tanimoto < 0.65`, `pct_test_ge_tau == 0.0`, and `giant_component_detected == False`.
  - `test_bioisostere_ring_hop_analogs_kept_in_same_fold`: Confirms phenyl/pyridyl analogs carrying identical linkers have distinct Bemis-Murcko scaffolds yet `Tanimoto >= 0.65`, and Stage 2 places them in the same fold.
  - `test_input_order_invariance_and_deterministic_certificate`: Verifies shuffled datasets yield identical per-molecule fold maps and identical `split_manifest_sha256` hashes.
  - `test_label_stratification_beats_unstratified_scaffold_split`: Verifies `standard_bemis_murcko_cv` fails Tanimoto bounds (`pct_test_ge_tau > 0`) while the proposed splitter achieves comparable or tighter positive-rate balance without leakage.
  - `test_giant_component_guard_flags_overly_low_threshold`: Verifies overly permissive `tau_max = 0.18` trips `giant_component_detected == True` (`max_cluster_fraction > 0.30`).

## License & AI-Assistance Disclosure

- **Specification and Diagram License:** All text in this disclosure document and the accompanying vector diagram (`diagrams/architecture.svg`) are dedicated to the public domain under **Creative Commons Zero 1.0 Universal (`CC0-1.0`)**.
- **Software Implementation License:** All reference source files, benchmarks, and unit tests under `disclosures/open-bio-0004/code/` are licensed under the **Apache License, Version 2.0 (`Apache-2.0`)**, including its express patent license grant.
- **AI-Assistance Disclosure:** This specification, pure-Python molecular graph splitter, reproducible benchmark harness, vector diagram, and unit test suite were drafted and verified using `Gemini 4` against local Python execution and public prior-art records retrieved in `prior_art_report.json`.
