# Copyright 2026 ambientchiefbridge-cmd
# Licensed under the Apache License, Version 2.0 (see repository LICENSE).
"""Deterministic unittest suite for open-bio-0002 Motion-Artifact-Resistant PPG
Pulse-Rate Estimator Using Dual-Band Wavelet Thresholding and Accelerometer
Adaptive Cancellation.
"""
from __future__ import annotations

import math
import unittest

import numpy as np

from benchmark import run_benchmark
from ppg_estimator import (
    CardiacBandpass,
    DualBandSWT,
    MotionResistantPPGEstimator,
    SpectralCoherenceTracker,
    TriaxialNLMSCanceller,
)


class TestPPGEstimator(unittest.TestCase):
    def test_swt_exact_perfect_reconstruction_and_spike_suppression(self) -> None:
        swt = DualBandSWT(levels=4, pad_len=64)
        fs = 50.0
        t = np.arange(400, dtype=np.float64) / fs
        clean = np.sin(2.0 * math.pi * 1.6 * t) + 0.3 * np.sin(2.0 * math.pi * 3.2 * t)

        # 1. Exact perfect reconstruction without thresholding (odd and even lengths)
        for sig in (clean, clean[:-3]):
            approx, details = swt.decompose(sig)
            rec = swt.reconstruct(approx, details)
            max_err = float(np.max(np.abs(rec - sig)))
            self.assertLess(max_err, 1e-11)

        # 2. Spike suppression + waveform preservation
        spiky = clean.copy()
        spiky[150] += 12.0
        spiky[151] -= 7.0
        denoised = swt.denoise(spiky)
        self.assertLess(float(np.max(np.abs(denoised - clean))), 0.25 * 12.0)
        corr = float(np.corrcoef(denoised, clean)[0, 1])
        self.assertGreater(corr, 0.95)

    def test_nlms_cancels_fundamental_and_second_harmonic_motion(self) -> None:
        fs = 50.0
        t = np.arange(400, dtype=np.float64) / fs
        cardiac = np.sin(2.0 * math.pi * (115.0 / 60.0) * t)
        f_m = 152.0 / 60.0
        ax = 1.6 * np.sin(2.0 * math.pi * f_m * t)
        ay = 1.2 * np.cos(2.0 * math.pi * f_m * t + 0.3)
        az = 1.4 * np.sin(2.0 * math.pi * f_m * t - 0.5)
        accel = np.column_stack([ax, ay, az])
        artifact = 1.4 * ax - 1.1 * ay + 0.45 * (ax ** 2 + az ** 2)
        artifact -= float(np.mean(artifact))
        mixed = cardiac + artifact

        bp = CardiacBandpass(fs=fs)
        ppg_bp = bp.filter_1d(mixed)
        c_bp = bp.filter_1d(cardiac)
        refs = bp.build_motion_references(accel)

        nlms = TriaxialNLMSCanceller(n_channels=4, taps_per_axis=12, mu=0.14, passes=2)
        cleaned = nlms.cancel(ppg_bp, refs)

        snr_before = 10.0 * math.log10(float(np.sum(c_bp ** 2)) / max(1e-12, float(np.sum((ppg_bp - c_bp) ** 2))))
        snr_after = 10.0 * math.log10(float(np.sum(c_bp ** 2)) / max(1e-12, float(np.sum((cleaned - c_bp) ** 2))))
        self.assertGreater(snr_after - snr_before, 12.0)

    def test_coherence_gate_rejects_dominant_cadence_peak(self) -> None:
        fs = 50.0
        t = np.arange(400, dtype=np.float64) / fs
        cardiac = 1.0 * np.sin(2.0 * math.pi * (95.0 / 60.0) * t)
        # Accelerometer-coherent artifact at 150 BPM, 3x stronger than cardiac pulse
        motion = 3.0 * np.sin(2.0 * math.pi * (150.0 / 60.0) * t)
        rng = np.random.default_rng(77)
        accel_refs = np.column_stack(
            [
                motion + rng.normal(0.0, 0.02, size=len(t)),
                rng.normal(0.0, 0.02, size=len(t)),
                rng.normal(0.0, 0.02, size=len(t)),
                rng.normal(0.0, 0.02, size=len(t)),
            ]
        )
        tracker = SpectralCoherenceTracker(fs=fs, n_fft=2048)
        est = tracker.estimate_window(cardiac + motion, accel_refs)
        self.assertLess(abs(est.bpm - 95.0), 2.0)

    def test_zero_motion_clean_ppg_accuracy(self) -> None:
        fs = 50.0
        t = np.arange(400, dtype=np.float64) / fs
        zero_acc = np.zeros((400, 3), dtype=np.float64)
        errs = []
        for target_bpm in (60.0, 90.0, 120.0, 150.0, 180.0):
            est = MotionResistantPPGEstimator(fs=fs)
            f = target_bpm / 60.0
            sig = np.sin(2.0 * math.pi * f * t) + 0.3 * np.sin(4.0 * math.pi * f * t)
            res = est.process_window(sig, zero_acc)
            errs.append(abs(res.bpm - target_bpm))
        rmse = math.sqrt(sum(e ** 2 for e in errs) / len(errs))
        self.assertLess(rmse, 0.5)

    def test_edge_cases_flatline_dc_impulses_and_odd_length(self) -> None:
        est = MotionResistantPPGEstimator(fs=50.0)
        # 1. Zero flatline
        r0 = est.process_window(np.zeros(400), np.zeros((400, 3)))
        self.assertTrue(math.isfinite(r0.bpm) and 45.0 <= r0.bpm <= 205.0)

        # 2. Large DC offset + odd-length window (397 samples) + 50x spike
        t = np.arange(397, dtype=np.float64) / 50.0
        sig = 5000.0 + np.sin(2.0 * math.pi * (88.0 / 60.0) * t)
        sig[100] += 50.0
        r1 = est.process_window(sig, np.zeros((397, 3)))
        self.assertTrue(math.isfinite(r1.bpm))
        self.assertLess(abs(r1.bpm - 88.0), 3.0)

    def test_180s_benchmark_dominance_and_determinism(self) -> None:
        r1 = run_benchmark(seed=20261209)
        r2 = run_benchmark(seed=20261209)
        for m1, m2 in zip(r1["modes"], r2["modes"]):
            for field in (
                "n_windows",
                "overall_rmse_bpm",
                "overall_mae_bpm",
                "max_abs_err_bpm",
                "within_5bpm_pct",
                "crossover_rmse_bpm",
            ):
                self.assertEqual(m1[field], m2[field])

        by_mode = {m["mode"]: m for m in r1["modes"]}
        prop = by_mode["proposed_nlms_swt_coherence"]
        raw = by_mode["raw_bandpass_fft"]
        nlms = by_mode["nlms_only_fft"]
        notch = by_mode["bandpass_notch_tracker"]

        self.assertLess(prop["overall_rmse_bpm"], 4.0)
        self.assertLess(prop["overall_rmse_bpm"], 0.40 * raw["overall_rmse_bpm"])
        self.assertLess(prop["overall_rmse_bpm"], nlms["overall_rmse_bpm"])
        self.assertLess(prop["overall_rmse_bpm"], notch["overall_rmse_bpm"])
        self.assertLess(prop["mean_window_ms"], 10.0)


if __name__ == "__main__":
    unittest.main()
