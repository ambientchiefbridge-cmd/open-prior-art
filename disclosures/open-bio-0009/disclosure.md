# Isotope-Envelope-Aware Streaming LC-MS Peak Deconvolver with Retention-Time Drift Warping and Adduct Graph Disambiguation

**Disclosure ID:** `open-bio-0009`  
**Domain Track:** `open-bio`  
**CPC Classifications:** `G16B 40/10`, `G01N 27/62`, `G06F 17/14`

## Problem Statement & Closest Prior Art

Untargeted liquid chromatography-mass spectrometry (LC-MS) feature extraction pipelines fail silently when three coupled chromatographic artifacts occur together: nonlinear column retention-time (RT) drift across sequential injections, overlapping `13C` isotopic envelopes where a co-eluting species' monoisotopic peak sits within a few ppm of a heavier neighbor's `M+1` or `M+2` peak, and redundant adduct ionization families (`[M+H]+`, `[M+NH4]+`, `[M+Na]+`, `[M+2H]2+`) masquerading as distinct molecules. Standard heuristics break down in opposite ways:

1. **Fixed-Tolerance Nearest-Neighbor Alignment (`fixed_nn_alignment`):** Treating every extracted ion chromatogram (EIC) as an independent `[M+H]+` molecule without isotope stripping, nonlinear RT warping, or adduct collapsing floods downstream tables with isotopic satellites and adduct duplicates. On our primary synthetic 4-run benchmark (`45` neutral species, `12` co-eluting isotopic-collision pairs, `±14.0 s` nonlinear sinusoidal-plus-linear RT drift, `seed = 20261227`), `fixed_nn_alignment` emits `352` features for `45` true species (`chimeric_fdr = 0.8722`, `overall_feature_f1 = 0.2267`, `coeluting_feature_f1 = 0.2267`, `rt_alignment_rmse_s = 1.520 s`) in `1,822.40 ms`.
2. **Binary Isotope Deletion with Global Shift (`binary_iso_linear_rt`):** Greedily removing an entire matched `M+k` peak eliminates isotopic satellites yet erases genuine co-eluting monoisotopic ions whose `m/z` merges into `M+k` inside centroid scans, while a single global median RT shift fails across nonlinear column drift. On the same primary benchmark, `binary_iso_linear_rt` loses `10` true compounds (`35/45` TP), dropping `coeluting_feature_f1` to `0.4459` (`overall_feature_f1 = 0.4930`, `chimeric_fdr = 0.6392`, `rt_alignment_rmse_s = 1.922 s`). Under the high-collision stress benchmark (`54` species, `16` collision pairs, `±18.0 s` drift, `seed = 20261228`), it loses `17` true species (`37/54` TP, `coeluting_feature_f1 = 0.3634`).

The automated multi-source prior-art scan (`prior_art_report.json`, scanned `2026-12-27T08:27:31Z`) screened `7` unique indexed references across arXiv and Europe PMC (`source_status.arxiv = "ok"`, `source_status.europepmc = "ok"`, `source_status.openalex = "error:HTTPError"`, `source_status.uspto_patentsview = "skipped_no_api_key"`). It returned `novelty_verdict = "NOVEL_DELTA_CONFIRMED"` with `max_overlap_score = 0.0292` (duplicate threshold `0.75`). None of the five closest retrieved references specifies the combined streaming EIC extraction, partial-residual Poisson `13C` envelope subtraction without upper ratio rejection, MAD-filtered Pool-Adjacent-Violators (PAVA) piecewise-monotonic RT warping, charge-aware adduct-mass constraint graph decoding, and bipartite Hungarian consensus alignment implemented here:

- *Neural Spectral Prediction for Structure Elucidation with Tandem Mass Spectrometry* (Europe PMC, 2025, https://doi.org/10.1101/2025.05.28.656653, overlap `0.0292`) trains neural predictors on tandem MS/MS fragmentation spectra for molecular structure elucidation rather than deterministic MS1 isotopic residual deconvolution, monotonic RT warping, or adduct-graph alignment.
- *Accurate mass measurements in proteomics* (Europe PMC, 2007, https://doi.org/10.1021/cr068288j, overlap `0.0269`) reviews mass-accuracy instrumentation and calibration fundamentals in analytical mass spectrometry without disclosing a streaming partial-residual isotope-splitting and PAVA-warped adduct-graph algorithm.
- *New software tools, databases, and resources in metabolomics: updates from 2020* (Europe PMC, 2021, https://doi.org/10.1007/s11306-021-01796-1, overlap `0.0191`) catalogs metabolomics databases and community software packages broadly rather than specifying the deterministic three-stage deconvolution and warping pipeline verified here.
- *Image analysis tools and emerging algorithms for expression proteomics* (Europe PMC, 2010, https://doi.org/10.1002/pmic.200900635, overlap `0.0098`) covers 2-D gel image analysis and general signal-processing workflows rather than centroid MS1 partial-residual `13C` splitting, isotonic PAVA alignment, and bipartite neutral-mass consensus matching.
- *ISEV2025 Abstract Book* (Europe PMC, 2025, https://doi.org/10.1002/jev2.70157, overlap `0.0000`) is a conference abstract collection containing no streaming LC-MS deconvolution, retention-drift warping, or adduct-disambiguation algorithm.

This disclosure specifies, implements, and verifies `lcms_deconvolver.py`, a deterministic `numpy`, `scipy`, and Python standard-library pipeline validated strictly on synthetic chemical-mixture LC-MS peak tables (zero personal or non-public data). On the primary benchmark, `isowarp_adduct_deconvolver` recovers `45/45` true compounds (`overall_feature_f1 = 0.9375`, `coeluting_feature_f1 = 0.9375`), cuts `chimeric_fdr` by `86.52%` versus `fixed_nn_alignment` (`0.1176` vs `0.8722`), lowers RT alignment RMSE by `95.59%` (`0.067 s` vs `1.520 s`), lowers `m/z` RMSE to `0.691 ppm`, and runs `15.8x` faster (`115.36 ms` vs `1,822.40 ms`). On the high-collision stress benchmark, it recovers `54/54` true species (`overall_feature_f1 = 0.9076`, `rt_alignment_rmse_s = 0.142 s`, `115.26 ms` vs `2,900.25 ms`).

## Detailed Technical Architecture

![Isotope-Envelope-Aware Streaming LC-MS Deconvolver and PAVA RT Warper Architecture](diagrams/architecture.svg)

`IsoWarpDeconvolver.align_runs` processes chronologically ordered synthetic MS1 centroid scans across four deterministic stages while preserving sparse scan-indexed elution vectors throughout:

1. **Sequential Streaming EIC Extraction (`extract_eics`):** Scans arrive at `dt_scan_s = 0.5 s` as sorted `(mzs, intensities)` arrays. Active tracks associate incoming centroids within `mz_tol_ppm = 10.0 ppm` (maintaining intensity-weighted running `m/z` means) and close once unobserved for more than `eic_max_gap_scans = 2` scans. Tracks satisfying `len >= min_eic_scans = 3` and total area `>= min_peak_area = 180.0` are finalized as sorted `EICPeak` records storing exact `(scan_indices, intensities)` arrays for exact sparse cosine similarity without dense zero-padding.
2. **Partial-Residual Monoisotopic Envelope Subtraction (`deconvolve_isotopes`):** Iterating in strictly ascending `mz_apex` order ensures lighter monoisotopic ions (`M0`) are decoded before heavier isotopologues (`M+k`). For each surviving residual ion, the deconvolver scores charge hypotheses `z in {1, 2}` using averagine-scaled Poisson `13C` expectations (`lambda = max(5.0, (z * mz - z * 1.007276) / 16.5) * 0.0107`, mass step `1.0033548378 / z`). Crucially, candidate matches apply a lower intensity bound `(1 - iso_ratio_tol) * pred_area` and sparse profile cosine gate `>= 0.72` with **no upper intensity rejection cap**, allowing composite centroid peaks formed by colliding `A(M+k) + B(M0)` signals to match. Rather than zeroing the target EIC, `_subtract_profile_inplace` subtracts only `r_k * v_M0` scan-by-scan (clamped at zero). Whenever residual area stays `>= max(min_peak_area, residual_split_fraction * pred_area)`, the remaining profile stays active as an independent monoisotopic candidate whose intensity-weighted apex RT snaps back toward species `B`'s true elution time.
3. **MAD-Filtered PAVA Piecewise-Monotonic RT Warping (`fit_rt_warp`, `apply_rt_warp`):** Between reference run `0` and each query run `r > 0`, the warper extracts strictly reciprocal, unique `1-to-1` `m/z` anchor pairs inside `mz_tol_ppm = 10.0 ppm` and coarse drift window `±28.0 s`, weighting each pair by `log(1 + min(area_ref, area_qry))`. Median absolute deviation (MAD) filtering rejects shift outliers outside `3.0 * max(1.4826 * MAD, 3.0 s)`. Deterministic Pool-Adjacent-Violators isotonic regression (`_pava_isotonic`) then produces guaranteed non-decreasing reference knots across query RT, interpolating linearly inside knot bounds and extrapolating constant endpoint offsets outside them.
4. **Charge-Aware Adduct-Mass Constraint Graph & Bipartite Alignment (`disambiguate_adducts`, `_align_bipartite`):** Each deconvolved ion admits only adducts consistent with its detected isotope charge (`[M+H]+`, `[M+NH4]+`, `[M+Na]+` for `z = 1`; `[M+2H]2+` for `z = 2`; all four adducts when `charge is None`). Undirected graph edges connect co-eluting pairs (`|warped_dt| <= 1.4 s`, cosine `>= 0.78`) whose implied neutral masses agree within `10.0 ppm` across distinct adduct types. Inside each connected component, hypotheses are ranked deterministically by `(distinct_node_support, sum_iso_count, prefers_[M+H]+, total_area)`. Assigned ions emit a weighted-average `NeutralFeature`, while inconsistent residual nodes re-enter extraction so co-eluting isomers are never dropped silently. Cross-run consensus alignment solves optimal one-to-one bipartite assignment via `scipy.optimize.linear_sum_assignment` on normalized `(ppm_err, rt_err)` cost, keeping features observed in at least `min_run_support = 2` runs (`1` for single-run input).

## Algorithms, Data Structures & Operating Parameters

### Partial-Residual Subtraction, PAVA Warping, and Adduct-Graph Scoring

```text
# 1. Partial-residual isotopic envelope stripping (ascending mz_apex)
for i in range(len(eics)):
    if res_area[i] < min_peak_area: continue
    for z in (1, 2):
        r_k = (lambda_C(mz_i, z) ** k) / k!   for k = 1..3
        match EIC j > i within +/- mz_tol_ppm of (mz_i + k * 1.0033548 / z)
        require res_area[j] >= max(40.0, (1 - iso_ratio_tol) * r_k * res_area[i])
        require sparse_cosine(res_vec[i], res_vec[j]) >= min_eic_cosine
    select z maximizing (match_count, cosine_sum, z == 1)
    for each matched (j, r_k, pred_area):
        new_v = max(0.0, res_vec[j] - r_k * res_vec[i])  # aligned by scan_idx
        if sum(new_v) >= max(min_peak_area, residual_split_fraction * pred_area):
            res_vec[j], res_area[j], was_split[j] = new_v, sum(new_v), True
        else:
            res_vec[j], res_area[j] = 0, 0

# 2. PAVA monotonic warp curve
anchors = reciprocal unique m/z pairs within (mz_tol_ppm, +/- anchor_coarse_rt_s)
keep anchors where |dt - median(dt)| <= max(4.0, anchor_mad_scale * max(1.4826 * MAD, 3.0))
collapse duplicate query RTs with log-area weights; run PAVA non-decreasing regression

# 3. Adduct-mass constraint graph peeling per connected component
link (u, v) if |warp(t_u) - warp(t_v)| <= adduct_rt_tol_s and cos(u, v) >= adduct_min_cosine
             and exists distinct admissible (a_u, a_v) with ppm(M(u,a_u), M(v,a_v)) <= mz_tol_ppm
while component remaining != empty:
    choose (u, a_u) maximizing (unique_nodes, iso_count_sum, has_[M+H]+, total_area)
    emit NeutralFeature(weighted_mean(M), weighted_mean(warped_rt), assigned_adducts)
    remove assigned nodes from remaining
```

Note that leaving `was_split[j] = True` active in step 1 does not bias `m/z` extraction because centroid mass stays anchored near `eics[j].mz_apex`, while the subtracted intensity profile restores the uncontaminated elution apex of the overlapping monoisotopic species `B`.

### Operating Parameters

| Parameter | Default Value | Unit / Constraint | Role |
| --- | --- | --- | --- |
| `mz_tol_ppm` / `align_mz_tol_ppm` | `10.0` / `12.0` | `ppm` (`> 0`) | Streaming EIC, isotope/adduct, and alignment mass gates |
| `eic_max_gap_scans` / `min_eic_scans` | `2` / `3` | scans | Allowed dropout gap and minimum track length |
| `min_peak_area` | `180.0` | intensity sum | Minimum integrated area for valid EIC or residual |
| `min_eic_cosine` / `adduct_min_cosine` | `0.72` / `0.78` | `(0, 1]` | Sparse elution-profile similarity gates |
| `iso_ratio_tol` | `0.45` | `[0.05, 0.95]` | Lower-bound tolerance on Poisson `13C` ratio |
| `residual_split_fraction` | `0.25` | `[0, 1]` | Minimum excess fraction to preserve overlapped `M0` |
| `anchor_coarse_rt_s` / `anchor_mad_scale` | `28.0` / `3.0` | `s`, scale | Reciprocal warp anchor window and MAD outlier cap |
| `adduct_rt_tol_s` / `align_rt_tol_s` | `1.4` / `2.8` | `s` (`> 0`) | Co-elution adduct link window and warped match gate |
| `min_run_support` | `2` | runs (`>= 1`) | Minimum runs required for consensus emission |

## Worked Example & Reproducible Benchmarks

Running `python -B disclosures/open-bio-0009/code/benchmark.py` constructs two strictly synthetic 4-run MS1 centroid datasets (`600 s` chromatographic gradient, `dt_scan_s = 0.5 s`, `1,200` scans per run, `1.6 ppm` per-run mass drift plus `0.6 ppm` per-scan jitter, `±12%` run-level intensity CV, `32` sparse background chemical-noise spikes per run, and explicit `M+1`/`M+2` co-eluting collisions spaced `0.6–2.0 s` apart within `1.0–3.8 ppm`). Results measured verbatim:

### Primary Nonlinear Drift (`seed = 20261227`, `45` species, `12` collision pairs, `±14.0 s` drift)

| Method | Emitted | TP | Overall F1 | Co-eluting F1 | Chimeric FDR | RT RMSE (s) | m/z RMSE (ppm) | Runtime (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fixed_nn_alignment` | `352` | `45` | `0.2267` | `0.2267` | `0.8722` | `1.520` | `0.919` | `1,822.40` |
| `binary_iso_linear_rt` | `97` | `35` | `0.4930` | `0.4459` | `0.6392` | `1.922` | `0.975` | `351.74` |
| `isowarp_adduct_deconvolver` | `51` | `45` | `0.9375` | `0.9375` | `0.1176` | `0.067` | `0.691` | `115.36` |

### High-Collision Stress (`seed = 20261228`, `54` species, `16` collision pairs, `±18.0 s` drift)

| Method | Emitted | TP | Overall F1 | Co-eluting F1 | Chimeric FDR | RT RMSE (s) | m/z RMSE (ppm) | Runtime (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fixed_nn_alignment` | `389` | `50` | `0.2257` | `0.2261` | `0.8715` | `1.500` | `1.180` | `2,900.25` |
| `binary_iso_linear_rt` | `134` | `37` | `0.3936` | `0.3634` | `0.7239` | `1.540` | `0.992` | `497.09` |
| `isowarp_adduct_deconvolver` | `65` | `54` | `0.9076` | `0.9076` | `0.1692` | `0.142` | `0.800` | `115.26` |

Three quantitative outcomes follow directly. First, `isowarp_adduct_deconvolver` achieves `100%` true-compound recall in both regimes (`45/45` and `54/54`), whereas `binary_iso_linear_rt` deletes `10` and `17` genuine overlapping species respectively. Second, PAVA piecewise-monotonic warping cuts RT alignment RMSE from `1.520–1.922 s` down to `0.067 s` (`primary`) and `0.142 s` (`stress`), while also cutting `m/z` RMSE by `24.8%–32.2%` relative to `fixed_nn_alignment`. Third, collapsing isotopic envelopes and adduct families early shrinks the cross-run alignment problem, delivering a `15.8x` runtime speedup on the primary benchmark (`115.36 ms` vs `1,822.40 ms`) and `25.2x` on the stress benchmark (`115.26 ms` vs `2,900.25 ms`).

## Edge Cases & Failure Modes

1. **Residual Chimeric False Positives (`0.1176` primary, `0.1692` stress):** The `6` extra emitted features in the primary run (`51` vs `45`) and `11` extra in the stress run (`65` vs `54`) arise from occasional uncollapsed minor adducts (`[M+NH4]+` or `[M+2H]2+` whose intensity-jittered profiles fall slightly below `adduct_min_cosine = 0.78`) and rare split-residual `M+2` artifacts where Poisson averagine approximation deviates from the exact synthetic composition. Raising `min_run_support` or widening `adduct_min_cosine` only modestly reduces false positives at the risk of merging distinct isomers.
2. **Exact Centroid Coalescence of Overlapping Isotopologues:** When species `B`'s `[M+H]+` sits within `5.5 ppm` of species `A`'s `M+1` peak inside a single scan, centroiding merges both into one EIC. Partial-residual subtraction splits them back into `2` monoisotopic ions with `was_residual_split = True` on species `B`, whereas binary deletion destroys `B` (leaving `1` ion).
3. **Non-Monotonic Outlier Anchors and Sparse Anchor Runs:** If fewer than `3` reciprocal unique anchors survive coarse windowing, `fit_rt_warp` degrades cleanly to a single median shift (`0` shift if no anchors exist) rather than overfitting or inverting RT order.
4. **Empty Runs, Single-Run Inputs, and Parameter Validation:** Passing `[]` returns `([], [])`. Passing a single run adapts effective support to `1` and returns resolved neutral features cleanly. Invalid `DeconvolverConfig` bounds (non-positive tolerances, out-of-range cosines, `iso_ratio_tol` outside `[0.05, 0.95]`, or `min_run_support < 1`) raise `ValueError`.
5. **Averagine Approximation Limitation:** The Poisson `13C` ratio estimator assumes organic elemental ratios approximated by `neutral_mass / 16.5` carbons. Halogenated compounds (`Cl`, `Br`) or sulfur-rich species exhibit elevated `M+2` peaks requiring element-aware isotopic templates before subtracting `M+2` residuals.

## Verification Summary

All tests and benchmarks ran locally using `numpy`, `scipy`, and the Python `3.12+` standard library (tested on Python `3.14.3`, strictly synthetic peak tables, zero external mass-spectrometry libraries):

- `python -B -m unittest discover -s disclosures/open-bio-0009/code -p "test_*.py" -v`: **`Ran 6 tests in 3.013s -- OK`**, covering:
  - `test_determinism_and_reproducibility` (exact equality of aligned features and PAVA knot arrays across repeated runs)
  - `test_outperforms_fixed_nn_and_binary_baseline_on_all_metrics` (strictly higher `overall_feature_f1` and `coeluting_feature_f1`, strictly lower `chimeric_fdr` and `rt_alignment_rmse_s` vs both baselines)
  - `test_partial_residual_subtraction_resolves_overlapping_isotopologues` (centroid-merged `A(M+1)+B(M0)` yields `2` ions with `was_residual_split = True` under partial residual vs `1` ion under binary deletion)
  - `test_pava_monotonic_warping_corrects_nonlinear_rt_drift` (non-decreasing `ref_knots` and `< 0.25x` raw nonlinear drift RMSE)
  - `test_adduct_graph_disambiguates_multi_adduct_families` (`[M+H]+`, `[M+Na]+`, `[M+NH4]+` collapsed to `1` exact neutral mass `420.2500 Da`)
  - `test_parameter_validation_and_empty_or_single_run_handling` (`ValueError` guards, empty input, and single-run fallback)
- `python -B disclosures/open-bio-0009/code/benchmark.py`: verified exact metrics tabulated above across both `primary_nonlinear_drift` (`seed = 20261227`) and `high_collision_stress` (`seed = 20261228`).
- `tools/verify_disclosure.py` (`Gate A`, `Gate B`, `Gate C`): confirms isolated `unittest` execution, `prior_art_report.json` (`NOVEL_DELTA_CONFIRMED`), SVG integrity, safety/exclusion scans, multi-page PDF integrity, RFC 3161 `.tsr` digest binding, and exact SHA-256 entries in `manifest.json`.

## License & AI-Assistance Disclosure

- **Technical Specification and Diagram (`disclosure.md`, `diagrams/architecture.svg`):** Dedicated to the public domain under **CC0 1.0 Universal (`CC0-1.0`)**.
- **Reference Implementation, Benchmark, and Unit Tests (`code/*.py`):** Licensed under the **Apache License, Version 2.0 (`Apache-2.0`)**, including its express patent license grant.
- **AI-Assistance Disclosure:** Drafted, implemented, and verified with assistance from **Gemini 4** (`gemini-4-neon`). Every unit test, synthetic benchmark measurement, and cited reference URL was executed and verified locally against the committed bundle files before publication.
