# Copyright 2026 ambientchiefbridge-cmd
# Licensed under the Apache License, Version 2.0 (see repository LICENSE).
"""Deterministic 180-second synthetic PPG + triaxial motion-artifact benchmark
(seed=20261209). Uses 100% synthetic mathematical waveforms (zero PHI or human data).
"""
from __future__ import annotations

import json
import math
import time
from typing import Any

import numpy as np

from ppg_estimator import (
    BandpassNotchTracker,
    CardiacBandpass,
    MotionResistantPPGEstimator,
    estimate_nlms_only_fft,
    estimate_raw_bandpass_fft,
)


def generate_synthetic_ppg_motion_dataset(
    seed: int = 20261209,
    duration_s: float = 180.0,
    fs: float = 50.0,
) -> dict[str, Any]:
    """Generate 180 s synthetic PPG + triaxial motion across walking, crossover
    running (overlapping cadence & 2nd harmonic + step jolts), and cooldown.
    """
    rng = np.random.default_rng(seed)
    n = int(round(duration_s * fs))
    t = np.arange(n, dtype=np.float64) / fs

    # Instantaneous cardiac pulse BPM trajectory: 72 -> 162 -> 96 BPM
    hr_bpm = np.empty(n, dtype=np.float64)
    for i, ti in enumerate(t):
        if ti < 35.0:
            hr_bpm[i] = 72.0 + 0.5 * ti
        elif ti < 105.0:
            u = (ti - 35.0) / 70.0
            hr_bpm[i] = 89.5 + 72.5 * (0.5 - 0.5 * math.cos(math.pi * u))
        else:
            u = (ti - 105.0) / 75.0
            hr_bpm[i] = 162.0 - 66.0 * (0.5 - 0.5 * math.cos(math.pi * u))

    phi_c = 2.0 * math.pi * np.cumsum(hr_bpm / 60.0) / fs
    clean_ppg = 1.0 * np.sin(phi_c) + 0.35 * np.sin(2.0 * phi_c - 0.35)

    # Motion cadence trajectory: crosses cardiac frequency band in [45s, 110s]
    step_bpm = np.empty(n, dtype=np.float64)
    for i, ti in enumerate(t):
        if ti < 45.0:
            step_bpm[i] = 104.0 + 4.0 * math.sin(0.25 * ti)
        elif ti < 110.0:
            u = (ti - 45.0) / 65.0
            step_bpm[i] = 168.0 - 38.0 * u
        else:
            step_bpm[i] = 92.0 + 8.0 * math.sin(0.2 * ti)

    phi_m = 2.0 * math.pi * np.cumsum(step_bpm / 60.0) / fs
    ax = 1.4 * np.sin(phi_m) + 0.45 * np.sin(2.0 * phi_m + 0.2) + rng.normal(0.0, 0.08, size=n)
    ay = 1.1 * np.cos(phi_m - 0.4) + 0.30 * np.sin(2.0 * phi_m) + rng.normal(0.0, 0.08, size=n)
    az = 1.7 * np.sin(phi_m + 0.7) + 0.40 * np.cos(2.0 * phi_m - 0.1) + rng.normal(0.0, 0.08, size=n)
    accel_xyz = np.column_stack([ax, ay, az])

    # Motion artifact coupled linearly AND quadratically (nonlinear 2nd harmonic) into PPG
    # (~ -7 dB SNR across crossover running)
    ma_linear = 1.25 * ax - 0.95 * ay + 1.10 * az
    ma_quad = 0.42 * (ax ** 2 + 0.5 * az ** 2)
    ma_quad -= float(np.mean(ma_quad))

    # Inject periodic high-frequency step-jolt impulses during running [45s..110s]
    jolts = np.zeros(n, dtype=np.float64)
    jolt_indices = np.arange(int(48 * fs), int(108 * fs), int(2.7 * fs))
    for ji in jolt_indices:
        if ji + 2 < n:
            jolts[ji] += 7.5
            jolts[ji + 1] -= 4.0

    noisy_ppg = clean_ppg + ma_linear + ma_quad + jolts + rng.normal(0.0, 0.14, size=n)
    return {
        "fs": fs,
        "t": t,
        "hr_bpm": hr_bpm,
        "step_bpm": step_bpm,
        "clean_ppg": clean_ppg,
        "noisy_ppg": noisy_ppg,
        "accel_xyz": accel_xyz,
    }


def run_benchmark(seed: int = 20261209) -> dict[str, Any]:
    t0_all = time.perf_counter()
    data = generate_synthetic_ppg_motion_dataset(seed=seed, duration_s=180.0, fs=50.0)
    fs = data["fs"]
    ppg = data["noisy_ppg"]
    accel = data["accel_xyz"]
    hr_true = data["hr_bpm"]

    win_len = int(8.0 * fs)
    hop_len = int(2.0 * fs)
    starts = list(range(0, len(ppg) - win_len + 1, hop_len))
    true_win_bpm = np.array([float(np.mean(hr_true[s : s + win_len])) for s in starts], dtype=np.float64)
    center_times = np.array([(s + 0.5 * win_len) / fs for s in starts], dtype=np.float64)
    crossover_mask = (center_times >= 45.0) & (center_times <= 110.0)

    def summarize(name: str, preds: np.ndarray, elapsed_ms: float) -> dict[str, Any]:
        err = np.abs(preds - true_win_bpm)
        rmse = float(np.sqrt(np.mean(err ** 2)))
        cross_rmse = float(np.sqrt(np.mean(err[crossover_mask] ** 2)))
        per_win_ms = elapsed_ms / max(1, len(starts))
        return {
            "mode": name,
            "n_windows": len(starts),
            "overall_rmse_bpm": round(rmse, 3),
            "overall_mae_bpm": round(float(np.mean(err)), 3),
            "max_abs_err_bpm": round(float(np.max(err)), 3),
            "within_5bpm_pct": round(float(np.mean(err <= 5.0) * 100.0), 2),
            "crossover_rmse_bpm": round(cross_rmse, 3),
            "mean_window_ms": round(per_win_ms, 3),
            "realtime_speedup_vs_2s_hop": round(2000.0 / max(1e-6, per_win_ms), 1),
        }

    bp = CardiacBandpass(fs=fs)

    # 1. Raw bandpass FFT
    t0 = time.perf_counter()
    p_raw = np.array([estimate_raw_bandpass_fft(ppg[s : s + win_len], bp, fs=fs) for s in starts])
    raw_ms = (time.perf_counter() - t0) * 1000.0

    # 2. 3-axis NLMS only FFT
    t0 = time.perf_counter()
    p_nlms = np.array([estimate_nlms_only_fft(ppg[s : s + win_len], accel[s : s + win_len], bp, fs=fs) for s in starts])
    nlms_ms = (time.perf_counter() - t0) * 1000.0

    # 3. Bandpass + Accel Notch + Slew Tracker
    t0 = time.perf_counter()
    notch_trk = BandpassNotchTracker(fs=fs)
    p_notch = np.array([notch_trk.estimate_window(ppg[s : s + win_len], accel[s : s + win_len]) for s in starts])
    notch_ms = (time.perf_counter() - t0) * 1000.0

    # 4. Proposed NLMS + Dual-Band SWT + Spectral Coherence Tracker
    t0 = time.perf_counter()
    est = MotionResistantPPGEstimator(fs=fs, window_s=8.0, hop_s=2.0)
    stream_out = est.estimate_stream(ppg, accel)
    p_prop = np.array([row["bpm"] for row in stream_out])
    prop_ms = (time.perf_counter() - t0) * 1000.0

    modes = [
        summarize("raw_bandpass_fft", p_raw, raw_ms),
        summarize("nlms_only_fft", p_nlms, nlms_ms),
        summarize("bandpass_notch_tracker", p_notch, notch_ms),
        summarize("proposed_nlms_swt_coherence", p_prop, prop_ms),
    ]
    return {
        "seed": seed,
        "duration_s": 180.0,
        "fs_hz": fs,
        "window_s": 8.0,
        "hop_s": 2.0,
        "wall_clock_ms": round((time.perf_counter() - t0_all) * 1000.0, 2),
        "modes": modes,
    }


if __name__ == "__main__":
    print(json.dumps(run_benchmark(), indent=2))
