# Batch-Effect-Aware Non-Negative Matrix Factorization Alignment with Orthogonal Reference Anchoring for Open Single-Cell Expression Atlases

**Disclosure ID:** `open-bio-0008`  
**Domain Track:** `open-bio`  
**CPC Classifications:** `G16B 25/10`, `G16B 40/10`

## Problem Statement & Closest Prior Art

Integrating multi-laboratory single-cell expression count matrices requires separating technical batch distortions from genuine cellular expression programs while preserving rare or batch-specific cell states. Conventional preprocessing pipelines break in opposite ways when applied to compositionally imbalanced datasets where library depths, gene capture gains, and ambient background programs differ sharply across batches:

1. **Unaligned Concatenated Factorization (`unaligned_nmf`):** Standard non-negative matrix factorization applied directly to stacked normalized counts allocates latent factors primarily to batch-specific ambient genes and sequencing-depth offsets. On our primary imbalanced synthetic atlas (`600` cells, `120` genes, `3` batches, `seed = 20261225`, where rare state `S4` represents `3%` of batches `B0` and `B1` but `15%` of batch `B2`), `unaligned_nmf` drops overall cosine silhouette to `0.1475`, rare-state silhouette to `0.4125`, and cross-batch state accuracy to `0.8907`, while leaving batch mixing error at `0.6480`.
2. **Global Z-Scoring and Per-Batch Mean-Centering (`global_zscore_svd`, `batch_center_svd`):** Global gene-wise z-scoring followed by truncated SVD retains strong batch separation (`bio_silhouette = 0.3572`, `rare_state_silhouette = 0.6453`, `batch_mixing_error = 0.6479`). Per-batch gene mean-centering lowers batch mixing error to `0.2404` on the primary atlas, yet forces negative expression loadings that destroy parts-based interpretability and attenuates rare or compositional state separation (`bio_silhouette = 0.8774`, `rare_state_silhouette = 0.9092` on the primary atlas; `bio_silhouette = 0.8655`, `rare_state_silhouette = 0.9047` when `S4` is exclusive to `B2`).

The automated multi-source prior-art scan (`prior_art_report.json`, scanned `2026-12-25T08:20:45Z`) screened `30` unique indexed references across arXiv and Europe PMC (`source_status.arxiv = "ok"`, `source_status.europepmc = "ok"`, `source_status.openalex = "error:HTTPError"`, `source_status.uspto_patentsview = "skipped_no_api_key"`). It returned `novelty_verdict = "NOVEL_DELTA_CONFIRMED"` with `max_overlap_score = 0.0931` against a duplicate threshold of `0.75`. None of the five closest retrieved references specifies deterministic NNDSVD-initialized non-negative factorization combining reciprocal cosine-gated mutual nearest neighbor (MNN) reference anchoring, orthogonal residual projection restricted to anchored cells for batch-nuisance basis initialization, weak-slot unanchored residual seeding for batch-unique states, and coupled cross-orthogonal multiplicative updates:

- *Confounder-Aware Feature Correction for Single-Cell Batch Integration* (arXiv, 2026, http://arxiv.org/abs/2608.28849v1, overlap `0.0931`) focuses on confounder-aware corrected gene-expression feature output rather than a deterministic parts-based NMF factorization with reciprocal cosine-gated reference anchoring and orthogonal nuisance dictionaries.
- *Stochastic gradient descent estimation of generalized matrix factorization models with application to single-cell RNA sequencing data* (Europe PMC, 2026, https://doi.org/10.1093/biostatistics/kxag010, overlap `0.0698`) estimates unconstrained generalized matrix factorization parameters via stochastic gradient descent without non-negative multiplicative updates, reciprocal MNN reference anchoring, or cross-subspace nuisance orthogonality penalties.
- *Joint representation of spliced and unspliced RNA expands information content in single-cell expression data* (Europe PMC, 2026, https://doi.org/10.1093/bioadv/vbag263, overlap `0.0588`) expands per-cell representations by splitting spliced and unspliced transcript counts rather than aligning multi-batch expression matrices through orthogonal reference-anchored NMF.
- *scMAGZ: Structure-Preserving Graph Autoencoder with Attention-Guided Fusion for Single-Cell Multi-Omics* (Europe PMC, 2026, https://doi.org/10.3390/biology15232199, overlap `0.0464`) uses neural graph autoencoders and attention-guided fusion across RNA and chromatin modalities rather than a zero-stochasticity matrix factorization pipeline relying solely on NumPy and the Python standard library.
- *Atlas-Level Single-Cell and Spatial Transcriptomics Data Integration via PRIME* (Europe PMC, 2026, https://doi.org/10.1002/advs.79097, overlap `0.0435`) integrates spatial and single-cell transcriptomics across nested batches rather than isolating technical nuisance subspaces via anchored orthogonal residual initialization and coupled non-negative updates.

This disclosure specifies, implements, and verifies `orba_nmf.py`, an Orthogonal Reference-Anchored Batch-Effect-Aware NMF (`ORBA-NMF`) aligner built strictly with NumPy and the Python standard library and validated exclusively on synthetic count matrices. On the primary imbalanced atlas, `orba_nmf` improves biological silhouette to `0.9671`, rare-state silhouette to `0.9527`, and cross-batch state accuracy to `1.0000`, while cutting batch mixing error by `53.06%` relative to `unaligned_nmf` (`0.3042` vs `0.6480`). On the batch-unique stress test where `S4` is absent from batches `B0` and `B1`, `orba_nmf` assigns `0.0000` false anchors to `S4` cells, preserves `rare_state_silhouette = 0.9926`, and achieves `bio_silhouette = 0.9023` with `cross_batch_state_accuracy = 1.0000`.

## Detailed Technical Architecture

![ORBA-NMF Orthogonal Reference-Anchored Multi-Batch Alignment Architecture](diagrams/architecture.svg)

`ORBANMFAligner.fit_transform` processes a sequence of non-negative synthetic count matrices across four deterministic stages while keeping every latent factor non-negative and unit-scaled:

1. **Library-Size Normalization and Reference Dictionary Fitting (`normalize_counts`, `nndsvd_init`, `_fit_single_nmf`):** Each batch count matrix is validated for shape, finiteness, and non-negativity, library-size normalized to `target_sum = 1000.0` (mapping zero-count droplets safely to zero rows), and transformed via `log1p`. On `ref_batch` (`r = 0`), a deterministic NNDSVDa warm start initializes `W_ref` and `H_bio` of rank `k_bio = 6`, followed by `40` multiplicative update iterations with soft biological row orthogonality (`lambda_bio_orth = 0.50`) and unit-L2 row normalization on `H_bio`. Because NNDSVDa derives every factor strictly from `np.linalg.svd` with deterministic sign orientation, two runs on identical inputs match within `1e-12`.
2. **Reciprocal Cosine-Gated MNN Reference Anchoring (`discover_mnn_anchors`):** For each query batch `b != r`, cell loadings `W_bio^{(b)}` are warm-started by `25` non-negative multiplicative projection iterations against fixed `H_bio`. Reciprocal mutual nearest neighbors between query batch `b` and reference batch `r` are computed from L2-normalized vectors using `mnn_k = 12` neighbors in both directions and gated by a hard cosine floor `min_anchor_cosine = 0.72`. Surviving reciprocal pairs receive smooth squared-excess weights scaled by `(sim - min_anchor_cosine) / (1 - min_anchor_cosine) + 0.1` and normalized per query row. Unmatched cells receive anchor weight `0.0`, preventing batch-unique biological clusters from being pulled onto unrelated reference states.
3. **Anchored Orthogonal Residual Initialization and Weak-Slot Novel-State Seeding:** Estimating nuisance programs from unanchored query residuals would risk absorbing genuine batch-unique cell states into technical factors. Instead, when at least `max(2 * k_batch, 6)` anchored query cells exist, the initial technical residual is computed strictly from anchored pairs: `R = max(0, X_anc^{(b)} - A_b X^{(r)})`. This residual is projected onto the orthogonal complement of `H_bio` by solving the regularized Gram system `(H_bio H_bio^T + 1e-4 I) C = H_bio R^T` and clamping `R_orth = max(0, R - C^T H_bio, 1e-4)`. Deterministic NNDSVDa on `R_orth` extracts `k_batch = 2` nuisance basis rows `H_batch^{(b)}`. Next, unanchored query cells whose full residual norm falls in or above quantile `novel_residual_quantile = 0.90` (and at least `0.5`) are stacked; if at least `5` such cells exist and the weakest column of `W_ref` carries less than `25%` of the median reference column norm, its corresponding `H_bio` row is seeded from the leading NNDSVDa component of those unanchored residuals.
4. **Coupled Alternating Multiplicative Updates with Mid-Run Anchor Refresh:** Over `max_iter = 80` iterations, the aligner optimizes reconstruction fidelity together with one-sided reference anchoring (`lambda_anchor = 6.0`, keeping `W_bio^{(r)}` unpulled by query drift), cross-subspace orthogonality between `H_batch^{(b)}` and `H_bio` (`lambda_cross_orth = 3.0`), biological self-orthogonality (`lambda_bio_orth = 0.50`), and mild batch-factor L2 regularization (`lambda_batch_reg = 0.05`). At `anchor_refresh_iter = 25`, reciprocal MNN anchors are recomputed inside the denoised `W_bio` factor space rather than raw gene space, filtering out residual technical distortion. After convergence, `W_batch^{(b)}` and `H_batch^{(b)}` are discarded and stacked `W_bio^{(b)}` rows are L2-normalized to produce batch-free embeddings.

## Algorithms, Data Structures & Operating Parameters

### Coupled Objective and Multiplicative Update Equations

For normalized batch matrices `X^{(b)}` (`b = 0 .. B - 1`) with reference index `r`, biological dictionary `H_bio`, biological loadings `W_bio^{(b)}`, and query nuisance factors `W_batch^{(b)}, H_batch^{(b)}` (`b != r`), `ORBA-NMF` minimizes:

```text
J = (1/2) * sum_b || X^(b) - W_bio^(b) H_bio - [b != r] W_bat^(b) H_bat^(b) ||_F^2
  + (lambda_anchor / 2) * sum_{b != r} sum_i d_i^(b) * || W_bio,i^(b) - (A_b W_bio^(r))_i ||_2^2
  + (lambda_cross_orth / 2) * sum_{b != r} || H_bat^(b) H_bio^T ||_F^2
  + (lambda_bio_orth / 2) * || H_bio H_bio^T - diag(H_bio H_bio^T) ||_F^2
  + (lambda_batch_reg / 2) * sum_{b != r} (|| W_bat^(b) ||_F^2 + || H_bat^(b) ||_F^2)
```

where `d_i^(b) = 1.0` if query cell `i` has at least one reciprocal cosine-gated anchor in `A_b` and `0.0` otherwise, and each active row of `A_b` sums to `1.0`. One-sided anchoring prevents compositional shifts or noise in query batches from distorting the reference coordinate frame `W_bio^{(r)}`. Every matrix update follows Lee-Seung multiplicative ratios with floor `1e-6` and denominator guard `EPS = 1e-10`, preserving strict non-negativity without projection clipping artifacts:

```text
# Query biological loadings (b != r), X_hat = W_bio^(b) H_bio + W_bat^(b) H_bat^(b)
W_bio^(b) <- W_bio^(b) * (X^(b) H_bio^T + lambda_anchor * A_b W_bio^(r) + EPS)
                       / (X_hat H_bio^T + lambda_anchor * d^(b) W_bio^(b) + EPS)

# Reference biological loadings (unpulled anchor frame)
W_bio^(r) <- W_bio^(r) * (X^(r) H_bio^T + EPS) / ((W_bio^(r) H_bio) H_bio^T + EPS)

# Query nuisance basis with cross-subspace orthogonality penalty
H_bat^(b) <- H_bat^(b) * (W_bat^(b)T X^(b) + EPS)
                       / (W_bat^(b)T X_hat + lambda_cross_orth * (H_bat^(b) H_bio^T) H_bio
                          + lambda_batch_reg * H_bat^(b) + EPS)

# Shared biological dictionary with cross- and self-orthogonality
G_off = H_bio H_bio^T - diag(H_bio H_bio^T)
H_bio <- H_bio * (sum_b W_bio^(b)T X^(b) + EPS)
               / (sum_b W_bio^(b)T X_hat_b
                  + lambda_cross_orth * sum_{b!=r} (H_bio H_bat^(b)T) H_bat^(b)
                  + lambda_bio_orth * G_off H_bio + EPS)
```

After updating `H_bat^(b)` and `H_bio`, each dictionary row is rescaled to unit L2 norm while multiplying the matching loading column by the same norm factor, leaving factor products invariant while eliminating scale degeneracy.

### Operating Parameters

| Parameter | Default Value | Constraint | Role |
| --- | --- | --- | --- |
| `k_bio` / `k_batch` | `6` / `2` | `k_bio >= 2`, `k_batch >= 1` | Shared biological and per-batch nuisance factor ranks |
| `max_iter` / `anchor_refresh_iter` | `80` / `25` | `max_iter >= 10`, `0 <= refresh < max_iter` | Alternating MU budget and denoised anchor refresh step |
| `mnn_k` / `min_anchor_cosine` | `12` / `0.72` | `mnn_k >= 1`, `[0, 1]` | Reciprocal kNN fan-out and false-anchor cosine gate |
| `lambda_anchor` | `6.0` | `>= 0.0` | Pull strength from anchored query cells to reference frame |
| `lambda_cross_orth` | `3.0` | `>= 0.0` | Penalty on `H_batch^(b) H_bio^T` subspace overlap |
| `lambda_bio_orth` | `0.50` | `>= 0.0` | Soft row orthogonality across biological programs |
| `lambda_batch_reg` | `0.05` | `>= 0.0` | Ridge shrinkage discouraging nuisance absorption of rare states |
| `novel_residual_quantile` | `0.90` | `[0.5, 1.0]` | High-residual unanchored cell quantile for weak-slot seeding |
| `target_sum` / `ref_batch` | `1000.0` / `0` | `> 0`, `0 <= r < B` | Library-size normalization target and reference batch index |

## Worked Example & Reproducible Benchmarks

`generate_synthetic_multibatch_atlas` constructs strictly synthetic `600`-cell by `120`-gene Poisson count atlases across `3` batches (`200` cells each) and `5` biological states (`S0`–`S4`) with `18`-gene marker modules (`2.6` mean over `0.35` background), `6`-gene neighboring lineage overlaps (`1.45`), shared housekeeping expression on genes `72..81` (`1.2`), and rare state `S4` sharing genes `0..7` (`1.65`) with `S0`. Batches `B1` and `B2` apply depth shifts (`0.60x` and `1.75x`), random per-gene capture multipliers (`[0.65, 1.45]` and `[0.60, 1.50]`), and two additive technical nuisance programs concentrated on ambient genes `90..119` with partial overlap onto housekeeping genes `72..81`. In the primary scenario (`seed = 20261225`), `S4` comprises `3%` of `B0` and `B1` (`6` cells each) and `15%` of `B2` (`30` cells). In the unique-rare stress test (`seed = 20261226`), `S4` has `0` cells in `B0` and `B1` and `30` cells (`15%`) in `B2`.

Executing `python -B disclosures/open-bio-0008/code/benchmark.py` produced:

### Primary Imbalanced Atlas (`seed = 20261225`, `600` cells, `120` genes)

| Method | Bio Sil. | Rare Sil. (`S4`) | Batch Mix Err. | Cross-Batch Acc. | Orth. Overlap | Runtime (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `unaligned_nmf` | `0.1475` | `0.4125` | `0.6480` | `0.8907` | N/A | `27.62` |
| `global_zscore_svd` | `0.3572` | `0.6453` | `0.6479` | `0.9980` | N/A | `16.45` |
| `batch_center_svd` | `0.8774` | `0.9092` | `0.2404` | `0.9998` | N/A | `16.06` |
| `orba_nmf` | `0.9671` | `0.9527` | `0.3042` | `1.0000` | `0.3464` | `88.48` |

`orba_nmf` achieved `recon_error = 0.4564`, `anchor_counts = {1: 1336, 2: 1068}`, `anchored_fraction = {0: 1.0, 1: 0.97, 2: 0.955}`, and `b2_rare_anchored_rate = 0.9000` (correctly anchoring shared rare `S4` cells present in all three batches). Compared with `unaligned_nmf`, biological silhouette rose by `+0.8196` (`6.56x`), rare-state silhouette rose by `+0.5402` (`2.31x`), and batch mixing error dropped by `53.06%`. Note the clear trade-off against `batch_center_svd`: per-batch mean-centering achieved lower batch mixing error (`0.2404` vs `0.3042`) because it removes batch-level gene means globally, yet it dropped overall biological silhouette by `0.0897` (`0.8774` vs `0.9671`) and rare-state silhouette by `0.0435` (`0.9092` vs `0.9527`) while sacrificing non-negativity.

### Batch-Unique Rare-State Stress Test (`seed = 20261226`, `S4` absent from `B0` and `B1`)

| Method | Bio Sil. | Rare Sil. (`S4`) | Batch Mix Err. | Cross-Batch Acc. | Orth. Overlap | Runtime (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `unaligned_nmf` | `0.0677` | `0.9774` | `0.6640` | `0.9581` | N/A | `25.80` |
| `global_zscore_svd` | `0.2836` | `0.9797` | `0.6640` | `0.9991` | N/A | `13.36` |
| `batch_center_svd` | `0.8655` | `0.9047` | `0.2521` | `1.0000` | N/A | `15.37` |
| `orba_nmf` | `0.9023` | `0.9926` | `0.3029` | `1.0000` | `0.4121` | `98.58` |

`orba_nmf` achieved `recon_error = 0.4509`, `anchor_counts = {1: 827, 2: 704}`, `anchored_fraction = {0: 1.0, 1: 0.775, 2: 0.57}`, and **`b2_rare_anchored_rate = 0.0000`** (`0` false anchors placed on any of the `30` batch-unique `S4` cells). It outperformed every baseline on biological silhouette (`0.9023`), rare-state silhouette (`0.9926`), and matched `1.0000` cross-batch state accuracy while cutting batch mixing error by `54.38%` versus `unaligned_nmf` and `global_zscore_svd` (`0.3029` vs `0.6640`).

## Edge Cases & Failure Modes

1. **Overlapping Nuisance and Housekeeping Genes (Orthogonality Floor):** In the synthetic atlas, batch nuisance programs deliberately load onto shared housekeeping genes `72..81`. In an ablation at `max_iter = 60`, `lambda_cross_orth = 3.0` lowered `orthogonality_overlap` modestly from `0.3363` (`lambda_cross_orth = 0.0`) to `0.3360` because Stage 3's anchored orthogonal residual projection already suppresses most cross-subspace overlap while the non-negativity and reconstruction terms retain residual coupling on shared genes.
2. **Cosine-Gate Sensitivity (`min_anchor_cosine`):** Setting `min_anchor_cosine` too low (e.g., `0.55`) admits false anchors between lineage-sharing unique states (`S4`) and abundant reference states (`S0`), pulling unique rare clusters halfway toward `S0`. Tightening to `0.72` yields `0.0000` false anchors on batch-unique `S4` while still anchoring `95.5%–97.0%` of cells in the primary balanced-support scenario.
3. **Single-Batch Inputs, Silent Genes, and Empty Droplets:** When passed a single batch, `ORBANMFAligner` falls back cleanly to deterministic single-matrix orthogonal NMF (`orthogonality_overlap = 0.0`). Columns of all zeros (silent genes) and rows of all zeros (empty synthetic droplets) normalize to zero without division-by-zero or `NaN` propagation.
4. **Invalid Dimensions and Parameter Bounds:** `ORBANMFConfig.__post_init__` raises `ValueError` for `k_bio < 2`, `k_batch < 1`, `max_iter < 10`, out-of-range `anchor_refresh_iter`, `min_anchor_cosine` outside `[0, 1]`, negative penalties, or non-positive `target_sum`. `fit_transform` rejects empty batch lists, out-of-range `ref_batch`, mismatched gene counts, negative counts, and non-finite inputs.
5. **Reference-Batch Selection Limitation:** Because `W_bio^{(r)}` defines the reference coordinate frame and `H_batch` models query-relative offsets, choosing a reference batch with zero technical coverage of a major modality reduces initial MNN anchor coverage. Selecting the highest-coverage batch as `ref_batch` mitigates this risk.

## Verification Summary

All tests and benchmarks executed locally on Python `3.14.3` using only NumPy and the Python standard library (zero external bioinformatics packages, strictly synthetic data):

- `python -B -m unittest discover -s disclosures/open-bio-0008/code -p "test_*.py" -v`: **`Ran 6 tests in 0.820s -- OK`**, verifying:
  - `test_determinism_and_strict_non_negativity` (repeatability within `1e-12`, finite non-negative factor outputs)
  - `test_outperforms_unaligned_nmf_and_global_zscore_on_all_metrics` (strict improvement on `bio_silhouette`, `rare_state_silhouette`, `batch_mixing_error`, and `cross_batch_state_accuracy`)
  - `test_preserves_batch_unique_rare_state_without_false_anchoring` (`false_anchor_rate == 0.0`, `rare_state_silhouette > 0.90`, beats `global_zscore_svd` on silhouette and mixing error)
  - `test_cross_orthogonality_penalty_reduces_subspace_overlap` (`lambda_cross_orth = 3.0` strictly below `0.0`: `0.3360 < 0.3363`)
  - `test_single_batch_and_silent_zero_genes` (single-batch fallback, all-zero genes, empty synthetic droplet row, finite outputs)
  - `test_parameter_and_input_validation` (`ValueError` guards across config and matrix inputs)
- `python -B disclosures/open-bio-0008/code/benchmark.py`: verified exact metrics tabulated above for both `primary_imbalanced_atlas` (`seed = 20261225`) and `unique_rare_state_stress` (`seed = 20261226`).
- `tools/verify_disclosure.py` (`Gate A`, `Gate B`, `Gate C`): confirms isolated `unittest` execution, `prior_art_report.json` (`NOVEL_DELTA_CONFIRMED`), SVG integrity, safety/exclusion scans, multi-page PDF integrity, RFC 3161 `.tsr` digest binding, and exact SHA-256 entries in `manifest.json`.

## License & AI-Assistance Disclosure

- **Technical Specification and Diagram (`disclosure.md`, `diagrams/architecture.svg`):** Dedicated to the public domain under **CC0 1.0 Universal (`CC0-1.0`)**.
- **Reference Implementation, Benchmark, and Unit Tests (`code/*.py`):** Licensed under the **Apache License, Version 2.0 (`Apache-2.0`)**, including its express patent grant.
- **AI-Assistance Disclosure:** Drafted, implemented, and verified with assistance from **Gemini 4** (`gemini-4-neon`). Every unit test, synthetic benchmark measurement, and cited reference URL was executed and verified locally against the committed bundle files before publication.
