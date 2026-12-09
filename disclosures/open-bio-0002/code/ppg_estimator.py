# Copyright 2026 ambientchiefbridge-cmd
# Licensed under the Apache License, Version 2.0 (see repository LICENSE).
"""Motion-Artifact-Resistant Photoplethysmography (PPG) Pulse-Rate Estimator.

Combines:
1. CardiacBandpass: 4th-order zero-phase Butterworth SOS bandpass (0.5-4.0 Hz)
   for PPG and triaxial accelerometer channels plus quadratic harmonic channel.
2. TriaxialNLMSCanceller: 4-channel leaky NLMS adaptive motion canceller.
3. DualBandSWT: 4-level shift-invariant Daubechies-4 stationary wavelet transform
   with exact perfect reconstruction and dual-band MAD-scaled thresholding.
4. SpectralCoherenceTracker: Welch magnitude-squared coherence gating across
   triaxial + quadratic accelerometer axes with harmonic reinforcement and
   bounded-slew pulse-rate tracking.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
from scipy import signal

# Orthonormal Daubechies-4 (db4, 8-tap) scaling filter (sum = sqrt(2), norm = 1)
_DB4_H0 = np.array(
    [
        -0.010597401785069032,
        0.0328830116668852,
        0.030841381835560764,
        -0.18703481171909309,
        -0.027983769416859854,
        0.6308807679298589,
        0.7148465705529157,
        0.2303778133088965,
    ],
    dtype=np.float64,
)
_DB4_H1 = np.array(
    [((-1) ** m) * _DB4_H0[len(_DB4_H0) - 1 - m] for m in range(len(_DB4_H0))],
    dtype=np.float64,
)


def _mad_sigma(coeffs: np.ndarray) -> float:
    if len(coeffs) == 0:
        return 0.0
    med = float(np.median(coeffs))
    mad = float(np.median(np.abs(coeffs - med)))
    return mad / 0.6744897501960817


class CardiacBandpass:
    """Zero-phase 4th-order Butterworth SOS bandpass for PPG and motion signals."""

    def __init__(self, fs: float = 50.0, low_hz: float = 0.5, high_hz: float = 4.0, order: int = 4) -> None:
        self.fs = float(fs)
        self.low_hz = float(low_hz)
        self.high_hz = float(high_hz)
        self.order = int(order)
        self.sos = signal.butter(self.order, [self.low_hz, self.high_hz], btype="bandpass", fs=self.fs, output="sos")

    def filter_1d(self, x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64)
        if len(arr) < 4:
            return arr - float(np.mean(arr)) if len(arr) > 0 else arr
        arr_zm = arr - float(np.mean(arr))
        padlen = 3 * (2 * self.sos.shape[0] + 1)
        if len(arr_zm) > padlen:
            return signal.sosfiltfilt(self.sos, arr_zm)
        return signal.sosfilt(self.sos, arr_zm)

    def build_motion_references(self, accel_xyz: np.ndarray) -> np.ndarray:
        """Return normalized (N, 4) motion channels: [ax_bp, ay_bp, az_bp, a_quad_bp]."""
        acc = np.asarray(accel_xyz, dtype=np.float64)
        if acc.ndim != 2 or acc.shape[1] != 3:
            raise ValueError("accel_xyz must have shape (N, 3)")
        ax = self.filter_1d(acc[:, 0])
        ay = self.filter_1d(acc[:, 1])
        az = self.filter_1d(acc[:, 2])
        # Quadratic norm channel exposes 2nd harmonic of periodic footstrike motion
        raw_quad = acc[:, 0] ** 2 + acc[:, 1] ** 2 + acc[:, 2] ** 2
        aq = self.filter_1d(raw_quad)

        refs = np.column_stack([ax, ay, az, aq])
        for c in range(refs.shape[1]):
            rms = float(np.sqrt(np.mean(refs[:, c] ** 2)))
            if rms > 1e-8:
                refs[:, c] /= rms
        return refs


class TriaxialNLMSCanceller:
    """Multi-channel leaky Normalized LMS adaptive filter for motion cancellation."""

    def __init__(
        self,
        n_channels: int = 4,
        taps_per_axis: int = 12,
        mu: float = 0.14,
        leak: float = 1e-4,
        eps_reg: float = 1e-3,
        passes: int = 2,
    ) -> None:
        self.n_channels = n_channels
        self.taps_per_axis = taps_per_axis
        self.mu = float(mu)
        self.leak = float(leak)
        self.eps_reg = float(eps_reg)
        self.passes = max(1, int(passes))
        self.total_taps = n_channels * taps_per_axis

    def cancel(self, ppg: np.ndarray, refs: np.ndarray) -> np.ndarray:
        """Subtract adaptive linear + 2nd-harmonic motion projections from PPG."""
        d = np.asarray(ppg, dtype=np.float64)
        r = np.asarray(refs, dtype=np.float64)
        n = len(d)
        if n == 0:
            return d.copy()
        if r.shape[0] != n:
            raise ValueError("ppg and refs length mismatch")

        # Skip cancellation if reference motion energy is essentially zero
        if float(np.max(np.abs(r))) < 1e-8:
            return d.copy()

        m = self.taps_per_axis
        c = r.shape[1]
        w = np.zeros(m * c, dtype=np.float64)

        # Build tapped delay matrix X of shape (n, m * c) efficiently via numpy slices
        padded = np.vstack([np.zeros((m - 1, c), dtype=np.float64), r])
        x_mat = np.empty((n, m * c), dtype=np.float64)
        for ch in range(c):
            for tap in range(m):
                start = (m - 1) - tap
                x_mat[:, ch * m + tap] = padded[start : start + n, ch]

        err = np.empty(n, dtype=np.float64)
        mu = self.mu
        one_minus_leak = 1.0 - self.leak
        eps = self.eps_reg
        for _ in range(self.passes):
            for i in range(n):
                xi = x_mat[i]
                y_hat = float(np.dot(w, xi))
                e_i = d[i] - y_hat
                err[i] = e_i
                norm_sq = float(np.dot(xi, xi)) + eps
                w = one_minus_leak * w + (mu / norm_sq) * e_i * xi
        return err


class DualBandSWT:
    """4-level shift-invariant (a trous) db4 stationary wavelet denoiser."""

    def __init__(self, levels: int = 4, pad_len: int = 64) -> None:
        if levels < 2 or levels > 6:
            raise ValueError("levels must be in [2, 6]")
        self.levels = levels
        self.pad_len = pad_len
        self.h0 = _DB4_H0
        self.h1 = _DB4_H1

    def decompose(self, x: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
        """Compute undecimated circular db4 wavelet coefficients across self.levels."""
        n = len(x)
        approx = np.asarray(x, dtype=np.float64).copy()
        details: list[np.ndarray] = []
        idx_base = np.arange(n)
        taps = len(self.h0)
        for j in range(self.levels):
            step = 1 << j
            a_next = np.zeros(n, dtype=np.float64)
            d_next = np.zeros(n, dtype=np.float64)
            for m in range(taps):
                shifted = approx[(idx_base + m * step) % n]
                a_next += self.h0[m] * shifted
                d_next += self.h1[m] * shifted
            details.append(d_next)
            approx = a_next
        return approx, details

    def reconstruct(self, approx: np.ndarray, details: list[np.ndarray]) -> np.ndarray:
        """Exact dual-frame adjoint inverse SWT (exact reconstruction < 1e-12)."""
        cur = np.asarray(approx, dtype=np.float64).copy()
        n = len(cur)
        idx_base = np.arange(n)
        taps = len(self.h0)
        for j in range(len(details) - 1, -1, -1):
            step = 1 << j
            dj = details[j]
            acc = np.zeros(n, dtype=np.float64)
            for m in range(taps):
                shift_idx = (idx_base - m * step) % n
                acc += self.h0[m] * cur[shift_idx] + self.h1[m] * dj[shift_idx]
            cur = 0.5 * acc
        return cur

    def denoise(self, x: np.ndarray) -> np.ndarray:
        """Apply dual-band thresholding over reflect-padded SWT subbands."""
        arr = np.asarray(x, dtype=np.float64)
        n = len(arr)
        if n < 16:
            return arr.copy()
        pad = min(self.pad_len, n - 1)
        padded = np.pad(arr, pad_width=pad, mode="reflect")
        approx, details = self.decompose(padded)
        n_pad = len(padded)
        univ = math.sqrt(2.0 * math.log(max(2, n_pad)))

        # Band d1 (12.5-25 Hz): well above cardiac band -> hard suppress
        details[0] = np.zeros_like(details[0])

        # Band d2 (6.25-12.5 Hz): non-negative Garrote denoising + impulse clamp above 3.0*sigma
        s2 = _mad_sigma(details[1])
        t2 = 1.6 * s2 * univ
        if t2 > 0.0:
            mag = np.abs(details[1])
            shrunk = np.where(mag > t2, details[1] * (1.0 - (t2 / mag) ** 2), 0.0)
            cap2 = 3.0 * s2
            details[1] = np.clip(shrunk, -cap2, cap2)

        # Band d3 (3.125-6.25 Hz): soft thresholding + outlier clamp above 2.6*sigma
        s3 = _mad_sigma(details[2])
        t3 = 0.75 * s3 * univ
        if t3 > 0.0:
            mag = np.abs(details[2])
            shrunk3 = np.sign(details[2]) * np.maximum(0.0, mag - t3)
            cap3 = 2.6 * s3
            details[2] = np.clip(shrunk3, -cap3, cap3)

        # Band d4 (1.56-3.125 Hz): preserve normal cardiac waves, clamp >2.4*sigma step impulses
        if len(details) >= 4:
            s4 = _mad_sigma(details[3])
            t4 = 2.4 * s4
            if t4 > 0.0:
                mag = np.abs(details[3])
                details[3] = np.where(
                    mag > t4,
                    np.sign(details[3]) * (t4 + 0.08 * (mag - t4)),
                    details[3],
                )

        # Low-frequency cardiac band a4: gently clamp extreme >3.5*sigma macro-jolts without touching sinusoids
        sa = _mad_sigma(approx)
        ta = 3.5 * sa
        if ta > 0.0:
            mag_a = np.abs(approx)
            approx = np.where(
                mag_a > ta,
                np.sign(approx) * (ta + 0.15 * (mag_a - ta)),
                approx,
            )

        rec = self.reconstruct(approx, details)
        return rec[pad : pad + n]


@dataclass(frozen=True)
class WindowEstimate:
    bpm: float
    confidence: float
    coherence_at_peak: float
    used_slew_clamp: bool


class SpectralCoherenceTracker:
    """Welch coherence-gated spectral estimator with harmonic reinforcement and bounded slew."""

    def __init__(
        self,
        fs: float = 50.0,
        n_fft: int = 2048,
        min_bpm: float = 45.0,
        max_bpm: float = 205.0,
        coh_gamma: float = 2.0,
        max_slew_bpm: float = 14.0,
    ) -> None:
        self.fs = float(fs)
        self.n_fft = int(n_fft)
        self.min_bpm = float(min_bpm)
        self.max_bpm = float(max_bpm)
        self.coh_gamma = float(coh_gamma)
        self.max_slew_bpm = float(max_slew_bpm)
        self.prev_bpm: float | None = None
        self.prev_conf: float = 0.0

    def reset(self) -> None:
        self.prev_bpm = None
        self.prev_conf = 0.0

    def _welch_max_coherence_dual(
        self,
        y: np.ndarray,
        refs: np.ndarray,
        freqs_1f: np.ndarray,
        freqs_2f: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute max magnitude-squared coherence at f and 2f in a single Welch pass."""
        n = len(y)
        nperseg = min(128, max(32, n // 3))
        if nperseg % 2 == 1:
            nperseg -= 1
        noverlap = int(0.75 * nperseg)
        if float(np.max(np.abs(refs))) < 1e-8 or n < nperseg:
            return np.zeros(len(freqs_1f), dtype=np.float64), np.zeros(len(freqs_2f), dtype=np.float64)

        max_c1 = np.zeros(len(freqs_1f), dtype=np.float64)
        max_c2 = np.zeros(len(freqs_2f), dtype=np.float64)
        for ch in range(refs.shape[1]):
            ref_c = refs[:, ch]
            if float(np.std(ref_c)) < 1e-8:
                continue
            f_coh, cxy = signal.coherence(
                y,
                ref_c,
                fs=self.fs,
                nperseg=nperseg,
                noverlap=noverlap,
                nfft=self.n_fft,
            )
            c_clipped = np.clip(cxy, 0.0, 1.0)
            max_c1 = np.maximum(max_c1, np.interp(freqs_1f, f_coh, c_clipped))
            max_c2 = np.maximum(max_c2, np.interp(freqs_2f, f_coh, c_clipped))
        return max_c1, max_c2

    def estimate_window(self, denoised_ppg: np.ndarray, motion_refs: np.ndarray) -> WindowEstimate:
        y = np.asarray(denoised_ppg, dtype=np.float64)
        n = len(y)
        if n < 16 or float(np.std(y)) < 1e-9:
            fallback = self.prev_bpm if self.prev_bpm is not None else 75.0
            return WindowEstimate(bpm=fallback, confidence=0.0, coherence_at_peak=0.0, used_slew_clamp=False)

        y_zm = y - float(np.mean(y))
        win = np.hanning(n)
        spec = np.fft.rfft(y_zm * win, n=self.n_fft)
        psd = (np.abs(spec) ** 2) / max(1e-12, float(np.sum(win ** 2)))
        freqs = np.fft.rfftfreq(self.n_fft, d=1.0 / self.fs)

        f_lo = self.min_bpm / 60.0
        f_hi = self.max_bpm / 60.0
        band_mask = (freqs >= f_lo) & (freqs <= f_hi)
        band_idx = np.flatnonzero(band_mask)
        band_freqs = freqs[band_idx]
        band_bpm = band_freqs * 60.0

        coh, coh_2f = self._welch_max_coherence_dual(y_zm, motion_refs, band_freqs, 2.0 * band_freqs)
        gate = np.maximum(0.04, 1.0 - coh) ** self.coh_gamma
        gated_psd = gate * psd[band_idx]

        # Harmonic reinforcement gated only where fundamental has genuine energy
        f2_idx = np.clip(np.round((2.0 * band_freqs) / (self.fs / self.n_fft)).astype(int), 0, len(psd) - 1)
        gate_2f = np.maximum(0.04, 1.0 - coh_2f) ** self.coh_gamma
        fund_present = gated_psd >= (0.20 * float(np.max(gated_psd)))
        score = gated_psd + np.where(fund_present, 0.30 * gate_2f * psd[f2_idx], 0.0)

        # Normalize raw spectral score before applying bounded-slew temporal prior
        total_s = float(np.sum(score))
        if total_s > 1e-15:
            score_norm = score / total_s
        else:
            score_norm = np.ones_like(score) / len(score)

        raw_peak_i = int(np.argmax(score_norm))
        raw_conf = float(score_norm[raw_peak_i] * len(score_norm) / 25.0)
        raw_conf = min(1.0, max(0.0, raw_conf))

        used_slew = False
        if self.prev_bpm is not None and self.prev_conf >= 0.25:
            # Soft Gaussian prior centered at previous window BPM
            sigma_bpm = 13.0
            prior = np.exp(-0.5 * ((band_bpm - self.prev_bpm) / sigma_bpm) ** 2)
            # Restrict hard slew window when previous estimate had good confidence
            hard_mask = np.abs(band_bpm - self.prev_bpm) <= self.max_slew_bpm
            comb = score_norm * (0.25 + 0.75 * prior)
            if np.any(hard_mask):
                hard_peak = float(np.max(comb[hard_mask]))
                global_peak = float(np.max(comb))
                if hard_peak >= 0.22 * global_peak:
                    comb = np.where(hard_mask, comb, 0.0)
                    used_slew = True
            best_i = int(np.argmax(comb))
        else:
            comb = score_norm
            best_i = raw_peak_i

        # Parabolic sub-bin interpolation on score_norm around best_i
        bpm_est = float(band_bpm[best_i])
        if 0 < best_i < len(comb) - 1:
            y0, y1, y2 = float(comb[best_i - 1]), float(comb[best_i]), float(comb[best_i + 1])
            denom = y0 - 2.0 * y1 + y2
            if denom < -1e-18:
                delta = 0.5 * (y0 - y2) / denom
                delta = max(-0.5, min(0.5, delta))
                df_bpm = (self.fs / self.n_fft) * 60.0
                bpm_est += delta * df_bpm

        bpm_est = min(self.max_bpm, max(self.min_bpm, bpm_est))
        self.prev_bpm = bpm_est
        self.prev_conf = 0.5 * self.prev_conf + 0.5 * raw_conf if self.prev_conf > 0 else raw_conf
        return WindowEstimate(
            bpm=bpm_est,
            confidence=raw_conf,
            coherence_at_peak=float(coh[best_i]),
            used_slew_clamp=used_slew,
        )


class MotionResistantPPGEstimator:
    """End-to-end streaming PPG heart-rate estimator (NLMS + Dual-Band SWT + Coherence)."""

    def __init__(self, fs: float = 50.0, window_s: float = 8.0, hop_s: float = 2.0) -> None:
        self.fs = float(fs)
        self.window_samples = int(round(window_s * fs))
        self.hop_samples = int(round(hop_s * fs))
        self.bandpass = CardiacBandpass(fs=fs, low_hz=0.5, high_hz=4.0, order=4)
        self.nlms = TriaxialNLMSCanceller(n_channels=4, taps_per_axis=12, mu=0.14, leak=1e-4, passes=2)
        self.swt = DualBandSWT(levels=4, pad_len=64)
        self.tracker = SpectralCoherenceTracker(fs=fs, n_fft=2048)

    def process_window(self, ppg_win: np.ndarray, accel_win: np.ndarray) -> WindowEstimate:
        ppg_bp = self.bandpass.filter_1d(ppg_win)
        refs = self.bandpass.build_motion_references(accel_win)
        clean_nlms = self.nlms.cancel(ppg_bp, refs)
        clean_swt = self.swt.denoise(clean_nlms)
        return self.tracker.estimate_window(clean_swt, refs)

    def estimate_stream(self, ppg: np.ndarray, accel_xyz: np.ndarray) -> list[dict[str, Any]]:
        self.tracker.reset()
        n = len(ppg)
        results: list[dict[str, Any]] = []
        for start in range(0, n - self.window_samples + 1, self.hop_samples):
            end = start + self.window_samples
            est = self.process_window(ppg[start:end], accel_xyz[start:end])
            center_s = (start + 0.5 * self.window_samples) / self.fs
            results.append(
                {
                    "center_s": center_s,
                    "bpm": est.bpm,
                    "confidence": est.confidence,
                    "coherence_at_peak": est.coherence_at_peak,
                }
            )
        return results


def estimate_raw_bandpass_fft(ppg_win: np.ndarray, bp: CardiacBandpass, fs: float = 50.0, n_fft: int = 2048) -> float:
    """Baseline 1: Bandpass + raw FFT argmax in [45, 205] BPM."""
    y = bp.filter_1d(ppg_win)
    n = len(y)
    if float(np.std(y)) < 1e-9:
        return 75.0
    win = np.hanning(n)
    psd = np.abs(np.fft.rfft(y * win, n=n_fft)) ** 2
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / fs)
    mask = (freqs >= 45.0 / 60.0) & (freqs <= 205.0 / 60.0)
    idx = np.flatnonzero(mask)
    return float(freqs[idx[int(np.argmax(psd[idx]))]] * 60.0)


def estimate_nlms_only_fft(
    ppg_win: np.ndarray,
    accel_win: np.ndarray,
    bp: CardiacBandpass,
    fs: float = 50.0,
    n_fft: int = 2048,
) -> float:
    """Baseline 2: 3-axis NLMS cancellation without quadratic channel, SWT, or coherence gate."""
    y = bp.filter_1d(ppg_win)
    acc_3 = np.column_stack([bp.filter_1d(accel_win[:, c]) for c in range(3)])
    for c in range(3):
        rms = float(np.sqrt(np.mean(acc_3[:, c] ** 2)))
        if rms > 1e-8:
            acc_3[:, c] /= rms
    nlms3 = TriaxialNLMSCanceller(n_channels=3, taps_per_axis=12, mu=0.14, passes=2)
    res = nlms3.cancel(y, acc_3)
    win = np.hanning(len(res))
    psd = np.abs(np.fft.rfft(res * win, n=n_fft)) ** 2
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / fs)
    mask = (freqs >= 45.0 / 60.0) & (freqs <= 205.0 / 60.0)
    idx = np.flatnonzero(mask)
    return float(freqs[idx[int(np.argmax(psd[idx]))]] * 60.0)


class BandpassNotchTracker:
    """Baseline 3: Bandpass + dominant accelerometer FFT notch + bounded slew."""

    def __init__(self, fs: float = 50.0, n_fft: int = 2048, notch_hw_hz: float = 0.16) -> None:
        self.fs = float(fs)
        self.n_fft = int(n_fft)
        self.notch_hw_hz = float(notch_hw_hz)
        self.bp = CardiacBandpass(fs=fs)
        self.prev_bpm: float | None = None

    def estimate_window(self, ppg_win: np.ndarray, accel_win: np.ndarray) -> float:
        y = self.bp.filter_1d(ppg_win)
        win = np.hanning(len(y))
        freqs = np.fft.rfftfreq(self.n_fft, d=1.0 / self.fs)
        psd_y = np.abs(np.fft.rfft(y * win, n=self.n_fft)) ** 2
        psd_acc = np.zeros_like(psd_y)
        for c in range(3):
            ac = self.bp.filter_1d(accel_win[:, c])
            psd_acc += np.abs(np.fft.rfft(ac * win, n=self.n_fft)) ** 2

        mask = (freqs >= 45.0 / 60.0) & (freqs <= 205.0 / 60.0)
        idx = np.flatnonzero(mask)
        f_dom_acc = float(freqs[idx[int(np.argmax(psd_acc[idx]))]])

        notch = (np.abs(freqs[idx] - f_dom_acc) <= self.notch_hw_hz) | (
            np.abs(freqs[idx] - 2.0 * f_dom_acc) <= self.notch_hw_hz
        )
        scores = np.where(notch, 0.05 * psd_y[idx], psd_y[idx])
        bpms = freqs[idx] * 60.0
        if self.prev_bpm is not None:
            hard = np.abs(bpms - self.prev_bpm) <= 15.0
            if np.any(hard) and float(np.max(scores[hard])) > 0.25 * float(np.max(scores)):
                scores = np.where(hard, scores, 0.0)
        est = float(bpms[int(np.argmax(scores))])
        self.prev_bpm = est
        return est
