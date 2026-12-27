# Copyright 2026 ambientchiefbridge-cmd (Open Prior Art Archive)
# SPDX-License-Identifier: Apache-2.0
"""Deterministic unit tests for open-bio-0009 LC-MS deconvolver and RT warper."""
from __future__ import annotations

import math
import unittest

import numpy as np

from lcms_deconvolver import (
    ADDUCT_TABLE,
    C13_DELTA_DA,
    DeconvolverConfig,
    IsoWarpDeconvolver,
    MS1Run,
    PROTON_DA,
    apply_rt_warp,
    deconvolve_isotopes,
    disambiguate_adducts,
    evaluate_alignment,
    extract_eics,
    fit_rt_warp,
    generate_synthetic_lcms_dataset,
    run_method_timed,
)


def _synth_single_run(peaks: list[tuple[float, float, float, float]], horizon_s: float = 120.0, dt: float = 0.5) -> MS1Run:
    rts = np.arange(0.0, horizon_s, dt, dtype=float)
    mz_lists: list[list[float]] = [[] for _ in range(rts.size)]
    int_lists: list[list[float]] = [[] for _ in range(rts.size)]
    for mz, rt_c, amp, sigma in peaks:
        for i, rt in enumerate(rts):
            val = amp * math.exp(-0.5 * ((rt - rt_c) / sigma) ** 2)
            if val >= 20.0:
                mz_lists[i].append(mz)
                int_lists[i].append(val)
    scans_list = []
    for m_list, v_list in zip(mz_lists, int_lists):
        if not m_list:
            scans_list.append((np.empty(0, dtype=float), np.empty(0, dtype=float)))
            continue
        order = np.argsort(m_list)
        ms = np.asarray(m_list, dtype=float)[order]
        vs = np.asarray(v_list, dtype=float)[order]
        mm: list[float] = []
        mv: list[float] = []
        cmw = ms[0] * vs[0]
        cv = vs[0]
        cm = ms[0]
        for j in range(1, int(ms.size)):
            if abs(ms[j] - cm) / cm * 1e6 <= 5.5:
                cmw += ms[j] * vs[j]
                cv += vs[j]
                cm = cmw / cv
            else:
                mm.append(cm)
                mv.append(cv)
                cmw = ms[j] * vs[j]
                cv = vs[j]
                cm = ms[j]
        mm.append(cm)
        mv.append(cv)
        scans_list.append((np.asarray(mm, dtype=float), np.asarray(mv, dtype=float)))
    return MS1Run(0, rts, tuple(scans_list))


class TestLCMSDeconvolver(unittest.TestCase):
    def test_determinism_and_reproducibility(self) -> None:
        runs, _ = generate_synthetic_lcms_dataset(seed=20261227, n_compounds=24, n_runs=3, n_collision_pairs=6)
        cfg = DeconvolverConfig()
        a1, w1 = IsoWarpDeconvolver(cfg).align_runs(runs)
        a2, w2 = IsoWarpDeconvolver(cfg).align_runs(runs)
        self.assertEqual(a1, a2)
        self.assertEqual(len(w1), len(w2))
        for m1, m2 in zip(w1, w2):
            np.testing.assert_allclose(m1.query_knots, m2.query_knots)
            np.testing.assert_allclose(m1.ref_knots, m2.ref_knots)

    def test_outperforms_fixed_nn_and_binary_baseline_on_all_metrics(self) -> None:
        runs, truth = generate_synthetic_lcms_dataset(seed=20261227, n_compounds=45, n_runs=4, n_collision_pairs=12)
        cfg = DeconvolverConfig()
        nn_res, nn_t = run_method_timed("fixed_nn_alignment", runs, cfg)
        bin_res, bin_t = run_method_timed("binary_iso_linear_rt", runs, cfg)
        iso_res, iso_t = run_method_timed("isowarp_adduct_deconvolver", runs, cfg)

        m_nn = evaluate_alignment("fixed_nn_alignment", nn_res, truth, nn_t)
        m_bin = evaluate_alignment("binary_iso_linear_rt", bin_res, truth, bin_t)
        m_iso = evaluate_alignment("isowarp_adduct_deconvolver", iso_res, truth, iso_t)

        self.assertGreater(m_iso.overall_feature_f1, m_nn.overall_feature_f1)
        self.assertGreater(m_iso.overall_feature_f1, m_bin.overall_feature_f1)
        self.assertGreater(m_iso.coeluting_feature_f1, m_nn.coeluting_feature_f1)
        self.assertGreater(m_iso.coeluting_feature_f1, m_bin.coeluting_feature_f1)
        self.assertLess(m_iso.chimeric_fdr, m_nn.chimeric_fdr)
        self.assertLess(m_iso.chimeric_fdr, m_bin.chimeric_fdr)
        self.assertLess(m_iso.rt_alignment_rmse_s, m_nn.rt_alignment_rmse_s)

    def test_partial_residual_subtraction_resolves_overlapping_isotopologues(self) -> None:
        # Species A (m/z 501.0, rt 50.0 s) has M+1 near 502.003355 (~25% ratio).
        # Species B (m/z 502.0042, rt 51.2 s) overlaps A's M+1 within 2 ppm.
        run = _synth_single_run([
            (501.0, 50.0, 10000.0, 3.0),
            (501.0 + C13_DELTA_DA, 50.0, 3150.0, 3.0),
            (501.0 + 2 * C13_DELTA_DA, 50.0, 480.0, 3.0),
            (501.0 + C13_DELTA_DA + 0.0005, 51.2, 5200.0, 3.0),
            (501.0 + 2 * C13_DELTA_DA + 0.0005, 51.2, 1650.0, 3.0),
        ])
        cfg = DeconvolverConfig()
        eics = extract_eics(run, cfg)
        ions_partial = deconvolve_isotopes(eics, run.scan_rts, cfg, partial_residual=True)
        ions_binary = deconvolve_isotopes(eics, run.scan_rts, cfg, partial_residual=False)

        self.assertEqual(len(ions_partial), 2)
        self.assertTrue(ions_partial[1].was_residual_split)
        self.assertEqual(len(ions_binary), 1)

    def test_pava_monotonic_warping_corrects_nonlinear_rt_drift(self) -> None:
        ref_rts = np.linspace(30.0, 550.0, 14)
        mzs = np.linspace(210.0, 740.0, 14)
        # Apply nonlinear monotonic + small non-monotonic outlier drift.
        qry_rts = ref_rts + 14.0 * np.sin(np.linspace(0.0, 1.5 * math.pi, 14))
        cfg = DeconvolverConfig()
        ref_run = _synth_single_run([(float(m), float(r), 5000.0, 3.0) for m, r in zip(mzs, ref_rts)], horizon_s=600.0)
        qry_run = _synth_single_run([(float(m), float(r), 5000.0, 3.0) for m, r in zip(mzs, qry_rts)], horizon_s=600.0)
        ref_ions = deconvolve_isotopes(extract_eics(ref_run, cfg), ref_run.scan_rts, cfg)
        qry_ions = deconvolve_isotopes(extract_eics(qry_run, cfg), qry_run.scan_rts, cfg)
        warp = fit_rt_warp(ref_ions, qry_ions, run_id=1, cfg=cfg, horizon_s=600.0)

        # Verify monotonicity across the entire query knot sequence.
        self.assertTrue(np.all(np.diff(warp.ref_knots) >= -1e-9))
        raw_rmse = math.sqrt(float(np.mean((qry_rts - ref_rts) ** 2)))
        corr_errs = [apply_rt_warp(warp, float(q)) - float(r) for q, r in zip(qry_rts, ref_rts)]
        corr_rmse = math.sqrt(float(np.mean(np.square(corr_errs))))
        self.assertLess(corr_rmse, 0.25 * raw_rmse)

    def test_adduct_graph_disambiguates_multi_adduct_families(self) -> None:
        m_neutral = 420.2500
        peaks = []
        for ad_name, amp in (("[M+H]+", 8000.0), ("[M+Na]+", 3400.0), ("[M+NH4]+", 2800.0)):
            z, delta = ADDUCT_TABLE[ad_name]
            peaks.append(((m_neutral + delta) / z, 60.0, amp, 3.0))
        run = _synth_single_run(peaks)
        cfg = DeconvolverConfig()
        ions = deconvolve_isotopes(extract_eics(run, cfg), run.scan_rts, cfg)
        feats = disambiguate_adducts(ions, run_id=0, cfg=cfg)
        self.assertEqual(len(feats), 1)
        self.assertAlmostEqual(feats[0].neutral_mass, m_neutral, places=2)
        self.assertEqual(set(feats[0].adducts), {"[M+H]+", "[M+Na]+", "[M+NH4]+"})

    def test_parameter_validation_and_empty_or_single_run_handling(self) -> None:
        with self.assertRaises(ValueError):
            DeconvolverConfig(mz_tol_ppm=-1.0)
        with self.assertRaises(ValueError):
            DeconvolverConfig(min_eic_cosine=1.5)
        with self.assertRaises(ValueError):
            DeconvolverConfig(min_run_support=0)
        deconv = IsoWarpDeconvolver()
        empty_aligned, empty_warps = deconv.align_runs([])
        self.assertEqual(empty_aligned, [])
        self.assertEqual(empty_warps, [])
        single_run = _synth_single_run([(300.0 + PROTON_DA, 45.0, 5000.0, 3.0)])
        single_aligned, single_warps = deconv.align_runs([single_run])
        self.assertEqual(len(single_aligned), 1)
        self.assertEqual(len(single_warps), 1)


if __name__ == "__main__":
    unittest.main()
