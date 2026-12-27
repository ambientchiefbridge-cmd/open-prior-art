# Copyright 2026 ambientchiefbridge-cmd (Open Prior Art Archive)
# SPDX-License-Identifier: Apache-2.0
"""Isotope-envelope-aware streaming LC-MS deconvolver with PAVA RT warping and adduct graph."""
from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Literal

import numpy as np
from scipy.optimize import linear_sum_assignment

C13_DELTA_DA = 1.0033548378
PROTON_DA = 1.0072764668
ADDUCT_TABLE: dict[str, tuple[int, float]] = {
    "[M+H]+": (1, 1.0072764668),
    "[M+NH4]+": (1, 18.03382555),
    "[M+Na]+": (1, 22.98922070),
    "[M+2H]2+": (2, 2.0145529336),
}
ADDUCT_PRIORITY: dict[str, int] = {
    "[M+H]+": 0,
    "[M+Na]+": 1,
    "[M+NH4]+": 2,
    "[M+2H]2+": 3,
}

MethodName = Literal[
    "fixed_nn_alignment",
    "binary_iso_linear_rt",
    "isowarp_adduct_deconvolver",
]


@dataclass(frozen=True)
class DeconvolverConfig:
    """Operating tolerances for streaming EIC assembly, deconvolution, warping, and alignment."""

    mz_tol_ppm: float = 10.0
    eic_max_gap_scans: int = 2
    min_eic_scans: int = 3
    min_peak_area: float = 180.0
    min_eic_cosine: float = 0.72
    iso_ratio_tol: float = 0.45
    residual_split_fraction: float = 0.25
    anchor_coarse_rt_s: float = 28.0
    anchor_mad_scale: float = 3.0
    adduct_rt_tol_s: float = 1.4
    adduct_min_cosine: float = 0.78
    align_rt_tol_s: float = 2.8
    align_mz_tol_ppm: float = 12.0
    min_run_support: int = 2

    def __post_init__(self) -> None:
        if self.mz_tol_ppm <= 0.0 or self.align_mz_tol_ppm <= 0.0:
            raise ValueError("mass tolerances must be positive")
        if self.eic_max_gap_scans < 0 or self.min_eic_scans < 2:
            raise ValueError("invalid EIC scan gap or minimum length")
        if self.min_peak_area <= 0.0:
            raise ValueError("min_peak_area must be positive")
        if not (0.0 < self.min_eic_cosine <= 1.0) or not (0.0 < self.adduct_min_cosine <= 1.0):
            raise ValueError("cosine thresholds must lie in (0, 1]")
        if not (0.05 <= self.iso_ratio_tol <= 0.95):
            raise ValueError("iso_ratio_tol must lie in [0.05, 0.95]")
        if not (0.0 <= self.residual_split_fraction <= 1.0):
            raise ValueError("residual_split_fraction must lie in [0, 1]")
        if self.anchor_coarse_rt_s <= 0.0 or self.anchor_mad_scale <= 0.0:
            raise ValueError("anchor warping tolerances must be positive")
        if self.adduct_rt_tol_s <= 0.0 or self.align_rt_tol_s <= 0.0:
            raise ValueError("RT tolerances must be positive")
        if self.min_run_support < 1:
            raise ValueError("min_run_support must be >= 1")


@dataclass(frozen=True)
class GroundTruthCompound:
    """Synthetic reference chemical species used solely for deterministic evaluation."""

    compound_id: int
    neutral_mass: float
    rt_s: float
    is_coeluting_collision: bool
    adducts: tuple[str, ...]


@dataclass(frozen=True)
class MS1Run:
    """Chronologically ordered streaming MS1 centroid scans."""

    run_id: int
    scan_rts: np.ndarray
    scans: tuple[tuple[np.ndarray, np.ndarray], ...]


@dataclass(frozen=True)
class EICPeak:
    """Extracted ion chromatogram assembled sequentially from MS1 scans."""

    peak_id: int
    mz_apex: float
    rt_apex_s: float
    area: float
    scan_indices: np.ndarray
    intensities: np.ndarray


@dataclass(frozen=True)
class DeconvolvedIon:
    """Monoisotopic ion remaining after isotopic envelope deconvolution."""

    ion_id: int
    mz: float
    rt_s: float
    area: float
    charge: int | None
    iso_count: int
    was_residual_split: bool
    scan_indices: np.ndarray
    intensities: np.ndarray


@dataclass(frozen=True)
class NeutralFeature:
    """Neutral-mass chemical feature emitted after adduct-graph disambiguation."""

    feature_id: int
    run_id: int
    neutral_mass: float
    rt_s: float
    total_area: float
    adducts: tuple[str, ...]
    iso_count: int


@dataclass(frozen=True)
class RunWarpModel:
    """Piecewise-monotonic PAVA anchor warping curve mapping query RT to reference RT."""

    run_id: int
    query_knots: np.ndarray
    ref_knots: np.ndarray
    n_anchors_raw: int
    n_anchors_kept: int


@dataclass(frozen=True)
class AlignedFeature:
    """Cross-run consensus neutral feature."""

    consensus_id: int
    neutral_mass: float
    rt_s: float
    support_runs: int
    total_area: float
    n_adducts_max: int


@dataclass(frozen=True)
class BenchmarkMetrics:
    """Evaluation metrics against synthetic mixture ground truth."""

    method: MethodName
    n_truth: int
    n_emitted: int
    n_matched_tp: int
    overall_feature_f1: float
    coeluting_feature_f1: float
    chimeric_fdr: float
    rt_alignment_rmse_s: float
    mz_alignment_rmse_ppm: float
    runtime_ms: float


def _ppm_err(a: float, b: float) -> float:
    denom = max(1e-9, 0.5 * (abs(a) + abs(b)))
    return abs(a - b) / denom * 1e6


def _profile_cosine(idx_a: np.ndarray, int_a: np.ndarray, idx_b: np.ndarray, int_b: np.ndarray) -> float:
    """Exact cosine similarity between two sparse scan-indexed EIC profiles."""
    na = float(np.linalg.norm(int_a))
    nb = float(np.linalg.norm(int_b))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    ia = ib = 0
    dot = 0.0
    la, lb = int(idx_a.size), int(idx_b.size)
    while ia < la and ib < lb:
        sa, sb = int(idx_a[ia]), int(idx_b[ib])
        if sa == sb:
            dot += float(int_a[ia]) * float(int_b[ib])
            ia += 1
            ib += 1
        elif sa < sb:
            ia += 1
        else:
            ib += 1
    return min(1.0, max(0.0, dot / (na * nb)))


def _weighted_rt(scan_rts: np.ndarray, scan_indices: np.ndarray, ints: np.ndarray) -> float:
    total = float(np.sum(ints))
    if total <= 1e-12:
        return float(scan_rts[int(scan_indices[0])])
    return float(np.dot(scan_rts[scan_indices], ints) / total)


def _poisson_c13_ratios(mz: float, z: int, max_k: int = 3) -> list[float]:
    """Averagine-scaled Poisson C13 isotope intensity ratios relative to M0."""
    neutral_est = max(50.0, z * mz - z * PROTON_DA)
    n_c_est = max(5.0, neutral_est / 16.5)
    lam = n_c_est * 0.0107
    return [(lam ** k) / math.factorial(k) for k in range(1, max_k + 1)]


def generate_synthetic_lcms_dataset(
    seed: int = 20261227,
    n_compounds: int = 45,
    n_runs: int = 4,
    n_collision_pairs: int = 12,
    drift_amp_s: float = 14.0,
    horizon_s: float = 600.0,
    dt_scan_s: float = 0.5,
) -> tuple[list[MS1Run], list[GroundTruthCompound]]:
    """Generate synthetic multi-run LC-MS MS1 scans with nonlinear RT drift and isotope overlaps."""
    rng = np.random.default_rng(seed)
    scan_rts = np.arange(0.0, horizon_s, dt_scan_s, dtype=float)
    n_scans = int(scan_rts.size)

    truth: list[GroundTruthCompound] = []
    intensities_base: list[float] = []
    sigmas: list[float] = []

    n_pairs = min(n_collision_pairs, n_compounds // 3)
    n_singles = n_compounds - 2 * n_pairs
    cid = 0

    # Independent reference compounds well separated in m/z and RT.
    single_rts = np.linspace(30.0, horizon_s - 35.0, n_singles)
    single_rts += rng.uniform(-5.0, 5.0, size=n_singles)
    for k in range(n_singles):
        mass = float(rng.uniform(180.0, 820.0))
        # Multi-adduct subset for ~70% of species.
        if k % 3 == 0:
            adducts = ("[M+H]+", "[M+Na]+", "[M+NH4]+")
        elif k % 3 == 1:
            adducts = ("[M+H]+", "[M+Na]+")
        else:
            adducts = ("[M+H]+",)
        if mass > 460.0 and k % 4 == 0:
            adducts = adducts + ("[M+2H]2+",)
        truth.append(GroundTruthCompound(cid, mass, float(np.clip(single_rts[k], 25.0, horizon_s - 25.0)), False, adducts))
        intensities_base.append(float(rng.uniform(4500.0, 12000.0)))
        sigmas.append(float(rng.uniform(2.6, 3.8)))
        cid += 1

    # Explicit co-eluting isotopic-collision pairs: B's [M+H]+ sits within 1-4 ppm of A's M+1 or M+2.
    pair_rts = np.linspace(55.0, horizon_s - 55.0, n_pairs)
    for p_idx in range(n_pairs):
        rt_a = float(pair_rts[p_idx] + rng.uniform(-4.0, 4.0))
        mass_a = float(rng.uniform(320.0, 780.0))
        adducts_a = ("[M+H]+", "[M+Na]+") if p_idx % 2 == 0 else ("[M+H]+",)
        iso_k = 1 if p_idx % 3 != 2 else 2
        mz_a0 = mass_a + PROTON_DA
        ppm_shift = float(rng.uniform(1.0, 3.8)) * (1.0 if p_idx % 2 == 0 else -1.0)
        mz_b0 = (mz_a0 + iso_k * C13_DELTA_DA) * (1.0 + ppm_shift * 1e-6)
        mass_b = mz_b0 - PROTON_DA
        dt_pair = float(rng.uniform(0.6, 2.0)) * (1.0 if p_idx % 2 == 0 else -1.0)
        rt_b = float(np.clip(rt_a + dt_pair, 25.0, horizon_s - 25.0))
        adducts_b = ("[M+H]+", "[M+NH4]+") if p_idx % 2 == 1 else ("[M+H]+",)

        # Ensure species A is strong enough that M+k is substantial while B exceeds partial residual.
        amp_a = float(rng.uniform(9000.0, 14500.0))
        amp_b = float(rng.uniform(2800.0, 6200.0))

        truth.append(GroundTruthCompound(cid, mass_a, rt_a, True, adducts_a))
        intensities_base.append(amp_a)
        sigmas.append(float(rng.uniform(2.8, 3.6)))
        cid += 1

        truth.append(GroundTruthCompound(cid, mass_b, rt_b, True, adducts_b))
        intensities_base.append(amp_b)
        sigmas.append(float(rng.uniform(2.6, 3.5)))
        cid += 1

    # Generate streaming MS1 centroid scans per run with nonlinear monotonic RT drift.
    runs: list[MS1Run] = []
    for r in range(n_runs):
        scan_mz_lists: list[list[float]] = [[] for _ in range(n_scans)]
        scan_int_lists: list[list[float]] = [[] for _ in range(n_scans)]

        def _drift_fn(rt_true: float, run_idx: int = r) -> float:
            if run_idx == 0:
                return rt_true
            u = rt_true / horizon_s
            phase = 1.6 * math.pi * u + 0.9 * run_idx
            scale = 0.65 + 0.25 * run_idx
            shift = drift_amp_s * scale * (0.62 * math.sin(phase) + 0.38 * (2.0 * u - 1.0))
            return rt_true + shift

        for idx, c in enumerate(truth):
            rt_shifted = _drift_fn(c.rt_s)
            sigma = sigmas[idx]
            i_lo = max(0, int(math.floor((rt_shifted - 3.2 * sigma) / dt_scan_s)))
            i_hi = min(n_scans - 1, int(math.ceil((rt_shifted + 3.2 * sigma) / dt_scan_s)))
            if i_hi < i_lo:
                continue
            rt_window = scan_rts[i_lo : i_hi + 1]
            env_gauss = np.exp(-0.5 * ((rt_window - rt_shifted) / sigma) ** 2)
            base_amp = intensities_base[idx] * float(rng.uniform(0.88, 1.12))
            for ad in c.adducts:
                z, delta = ADDUCT_TABLE[ad]
                ad_factor = {"[M+H]+": 1.0, "[M+Na]+": 0.42, "[M+NH4]+": 0.36, "[M+2H]2+": 0.34}[ad]
                mz0 = (c.neutral_mass + delta) / z
                mz_run = mz0 * (1.0 + float(rng.normal(0.0, 1.6)) * 1e-6)
                ratios = [1.0] + _poisson_c13_ratios(mz0, z, max_k=3)
                for k_iso, rk in enumerate(ratios):
                    peak_amp = base_amp * ad_factor * rk
                    if peak_amp * 2.5 < 55.0:
                        continue
                    mz_iso = mz_run + (k_iso * C13_DELTA_DA) / z
                    for j_off, s_idx in enumerate(range(i_lo, i_hi + 1)):
                        val = float(peak_amp * env_gauss[j_off] * (1.0 + rng.normal(0.0, 0.03)))
                        if val >= 25.0:
                            # Add tiny per-scan m/z jitter.
                            scan_mz_lists[s_idx].append(mz_iso * (1.0 + float(rng.normal(0.0, 0.6)) * 1e-6))
                            scan_int_lists[s_idx].append(val)

        # Inject sparse background chemical-noise spikes across each run.
        n_noise = 32
        for _ in range(n_noise):
            rt_n = float(rng.uniform(15.0, horizon_s - 15.0))
            mz_n = float(rng.uniform(170.0, 860.0))
            amp_n = float(rng.uniform(180.0, 620.0))
            s_c = int(round(rt_n / dt_scan_s))
            for d in range(-2, 3):
                s_idx = s_c + d
                if 0 <= s_idx < n_scans:
                    val = amp_n * math.exp(-0.5 * (d / 1.4) ** 2)
                    if val >= 30.0:
                        scan_mz_lists[s_idx].append(mz_n)
                        scan_int_lists[s_idx].append(val)

        # Centroid-merge nearly identical m/z observations within 5 ppm inside the same scan.
        final_scans: list[tuple[np.ndarray, np.ndarray]] = []
        for s_idx in range(n_scans):
            if not scan_mz_lists[s_idx]:
                final_scans.append((np.empty(0, dtype=float), np.empty(0, dtype=float)))
                continue
            order = np.argsort(scan_mz_lists[s_idx])
            mzs_s = np.asarray(scan_mz_lists[s_idx], dtype=float)[order]
            ints_s = np.asarray(scan_int_lists[s_idx], dtype=float)[order]
            merged_mz: list[float] = []
            merged_int: list[float] = []
            cur_mz_w = mzs_s[0] * ints_s[0]
            cur_int = ints_s[0]
            cur_mz = mzs_s[0]
            for j in range(1, int(mzs_s.size)):
                if _ppm_err(mzs_s[j], cur_mz) <= 5.5:
                    cur_mz_w += mzs_s[j] * ints_s[j]
                    cur_int += ints_s[j]
                    cur_mz = cur_mz_w / cur_int
                else:
                    merged_mz.append(cur_mz)
                    merged_int.append(cur_int)
                    cur_mz_w = mzs_s[j] * ints_s[j]
                    cur_int = ints_s[j]
                    cur_mz = mzs_s[j]
            merged_mz.append(cur_mz)
            merged_int.append(cur_int)
            final_scans.append((np.asarray(merged_mz, dtype=float), np.asarray(merged_int, dtype=float)))

        runs.append(MS1Run(run_id=r, scan_rts=scan_rts.copy(), scans=tuple(final_scans)))

    return runs, truth


def extract_eics(run: MS1Run, cfg: DeconvolverConfig) -> list[EICPeak]:
    """Stream MS1 scans sequentially to assemble centroid EIC peaks."""
    active: list[dict[str, object]] = []
    finished: list[dict[str, object]] = []

    for s_idx, (mzs, ints) in enumerate(run.scans):
        # Flush stale tracks that exceeded max gap.
        still_active: list[dict[str, object]] = []
        for tr in active:
            if s_idx - int(tr["last_scan"]) > cfg.eic_max_gap_scans:  # type: ignore[arg-type]
                finished.append(tr)
            else:
                still_active.append(tr)
        active = still_active

        if mzs.size == 0:
            continue

        used_tracks: set[int] = set()
        for j in range(int(mzs.size)):
            mz = float(mzs[j])
            inten = float(ints[j])
            best_ti = -1
            best_ppm = cfg.mz_tol_ppm
            for ti, tr in enumerate(active):
                if ti in used_tracks:
                    continue
                ppm = _ppm_err(mz, float(tr["mz_mean"]))  # type: ignore[arg-type]
                if ppm <= best_ppm:
                    best_ppm = ppm
                    best_ti = ti
            if best_ti >= 0:
                tr = active[best_ti]
                w_sum = float(tr["w_sum"]) + inten  # type: ignore[arg-type]
                mz_sum = float(tr["mz_sum"]) + mz * inten  # type: ignore[arg-type]
                tr["w_sum"] = w_sum
                tr["mz_sum"] = mz_sum
                tr["mz_mean"] = mz_sum / w_sum
                tr["last_scan"] = s_idx
                tr["scans"].append(s_idx)  # type: ignore[union-attr]
                tr["ints"].append(inten)  # type: ignore[union-attr]
                used_tracks.add(best_ti)
            else:
                active.append({
                    "w_sum": inten,
                    "mz_sum": mz * inten,
                    "mz_mean": mz,
                    "last_scan": s_idx,
                    "scans": [s_idx],
                    "ints": [inten],
                })

    finished.extend(active)
    eics: list[EICPeak] = []
    for tr in finished:
        sc = np.asarray(tr["scans"], dtype=int)
        vals = np.asarray(tr["ints"], dtype=float)
        area = float(np.sum(vals))
        if sc.size >= cfg.min_eic_scans and area >= cfg.min_peak_area:
            mz_apex = float(tr["mz_mean"])  # type: ignore[arg-type]
            rt_apex = _weighted_rt(run.scan_rts, sc, vals)
            eics.append(EICPeak(len(eics), mz_apex, rt_apex, area, sc, vals))
    eics.sort(key=lambda p: (p.mz_apex, p.rt_apex_s))
    return [EICPeak(i, p.mz_apex, p.rt_apex_s, p.area, p.scan_indices, p.intensities) for i, p in enumerate(eics)]


def _subtract_profile_inplace(
    target_idx: np.ndarray,
    target_int: np.ndarray,
    src_idx: np.ndarray,
    src_int: np.ndarray,
    scale_ratio: float,
) -> np.ndarray:
    """Subtract predicted isotopic intensity profile from residual EIC vector."""
    out = target_int.copy()
    ia = ib = 0
    la, lb = int(target_idx.size), int(src_idx.size)
    while ia < la and ib < lb:
        sa, sb = int(target_idx[ia]), int(src_idx[ib])
        if sa == sb:
            out[ia] = max(0.0, out[ia] - scale_ratio * float(src_int[ib]))
            ia += 1
            ib += 1
        elif sa < sb:
            ia += 1
        else:
            ib += 1
    return out


def deconvolve_isotopes(
    eics: list[EICPeak],
    scan_rts: np.ndarray,
    cfg: DeconvolverConfig,
    partial_residual: bool = True,
) -> list[DeconvolvedIon]:
    """Resolve isotopic envelopes via partial-residual subtraction (or binary deletion if False)."""
    n = len(eics)
    res_ints: list[np.ndarray] = [p.intensities.copy() for p in eics]
    res_areas: list[float] = [p.area for p in eics]
    was_split: list[bool] = [False] * n
    ions: list[DeconvolvedIon] = []

    for i in range(n):
        if res_areas[i] < cfg.min_peak_area:
            continue
        p0 = eics[i]
        v0 = res_ints[i]
        area0 = res_areas[i]

        # Score z=1 and z=2 isotope series; break ties in favor of z=1.
        best_z: int | None = None
        best_score = (-1, -1.0, 0)
        best_matches: list[tuple[int, float, float]] = []

        for z in (1, 2):
            ratios = _poisson_c13_ratios(p0.mz_apex, z, max_k=3)
            matches: list[tuple[int, float, float]] = []
            cos_sum = 0.0
            for k_idx, rk in enumerate(ratios, start=1):
                target_mz = p0.mz_apex + (k_idx * C13_DELTA_DA) / z
                pred_area = rk * area0
                if pred_area < 25.0:
                    continue
                cand_j = -1
                cand_cos = cfg.min_eic_cosine
                for j in range(i + 1, n):
                    if eics[j].mz_apex < target_mz * (1.0 - cfg.mz_tol_ppm * 1e-6):
                        continue
                    if eics[j].mz_apex > target_mz * (1.0 + cfg.mz_tol_ppm * 1e-6):
                        break
                    if res_areas[j] < max(40.0, (1.0 - cfg.iso_ratio_tol) * pred_area):
                        continue
                    # For binary mode, ignore candidates already heavily exceeded (>1+tol) only if huge?
                    # Classic binary greedy deletion still captures overlapping M+k peaks.
                    c_sim = _profile_cosine(p0.scan_indices, v0, eics[j].scan_indices, res_ints[j])
                    if c_sim >= cand_cos:
                        cand_cos = c_sim
                        cand_j = j
                if cand_j >= 0:
                    matches.append((cand_j, rk, pred_area))
                    cos_sum += cand_cos
                elif k_idx == 1:
                    break
            if matches:
                score = (len(matches), cos_sum, 1 if z == 1 else 0)
                if score > best_score:
                    best_score = score
                    best_z = z
                    best_matches = matches

        if best_matches:
            for j, rk, pred_area in best_matches:
                if partial_residual:
                    new_v = _subtract_profile_inplace(
                        eics[j].scan_indices, res_ints[j], p0.scan_indices, v0, rk
                    )
                    new_area = float(np.sum(new_v))
                    # Retain residual if excess exceeds both noise floor and split threshold.
                    if new_area >= max(cfg.min_peak_area, cfg.residual_split_fraction * pred_area):
                        res_ints[j] = new_v
                        res_areas[j] = new_area
                        was_split[j] = True
                    else:
                        res_ints[j] = np.zeros_like(new_v)
                        res_areas[j] = 0.0
                else:
                    res_ints[j] = np.zeros_like(res_ints[j])
                    res_areas[j] = 0.0

        rt_cur = _weighted_rt(scan_rts, p0.scan_indices, v0)
        ions.append(
            DeconvolvedIon(
                ion_id=len(ions),
                mz=p0.mz_apex,
                rt_s=rt_cur,
                area=area0,
                charge=best_z,
                iso_count=len(best_matches),
                was_residual_split=was_split[i],
                scan_indices=p0.scan_indices,
                intensities=v0,
            )
        )
    return ions


def _pava_isotonic(y: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Deterministic Pool-Adjacent-Violators non-decreasing regression."""
    n = int(y.size)
    if n <= 1:
        return y.copy()
    blocks_val: list[float] = []
    blocks_w: list[float] = []
    blocks_len: list[int] = []
    for i in range(n):
        blocks_val.append(float(y[i]))
        blocks_w.append(float(weights[i]))
        blocks_len.append(1)
        while len(blocks_val) >= 2 and blocks_val[-2] > blocks_val[-1]:
            w_new = blocks_w[-2] + blocks_w[-1]
            v_new = (blocks_w[-2] * blocks_val[-2] + blocks_w[-1] * blocks_val[-1]) / w_new
            l_new = blocks_len[-2] + blocks_len[-1]
            blocks_val[-2] = v_new
            blocks_w[-2] = w_new
            blocks_len[-2] = l_new
            blocks_val.pop()
            blocks_w.pop()
            blocks_len.pop()
    out = np.empty(n, dtype=float)
    pos = 0
    for v, length in zip(blocks_val, blocks_len):
        out[pos : pos + length] = v
        pos += length
    return out


def fit_rt_warp(
    ref_ions: list[DeconvolvedIon],
    qry_ions: list[DeconvolvedIon],
    run_id: int,
    cfg: DeconvolverConfig,
    horizon_s: float = 600.0,
) -> RunWarpModel:
    """Fit piecewise-monotonic PAVA anchor warping from query run RT to reference run RT."""
    if run_id == 0 or not ref_ions or not qry_ions:
        return RunWarpModel(run_id, np.array([0.0, horizon_s]), np.array([0.0, horizon_s]), 0, 0)

    # Reciprocal unique m/z anchor pairs inside coarse RT window.
    pairs: list[tuple[float, float, float]] = []
    for r_idx, ri in enumerate(ref_ions):
        q_cands = [
            (q_idx, qi)
            for q_idx, qi in enumerate(qry_ions)
            if _ppm_err(ri.mz, qi.mz) <= cfg.mz_tol_ppm
            and abs(ri.rt_s - qi.rt_s) <= cfg.anchor_coarse_rt_s
        ]
        if len(q_cands) != 1:
            continue
        q_idx, qi = q_cands[0]
        r_back = [
            idx
            for idx, rj in enumerate(ref_ions)
            if _ppm_err(qi.mz, rj.mz) <= cfg.mz_tol_ppm
            and abs(qi.rt_s - rj.rt_s) <= cfg.anchor_coarse_rt_s
        ]
        if len(r_back) == 1 and r_back[0] == r_idx:
            w = math.log1p(min(ri.area, qi.area))
            pairs.append((qi.rt_s, ri.rt_s, w))

    n_raw = len(pairs)
    if n_raw < 3:
        if n_raw == 0:
            return RunWarpModel(run_id, np.array([0.0, horizon_s]), np.array([0.0, horizon_s]), 0, 0)
        shift = float(np.median([r - q for q, r, _ in pairs]))
        return RunWarpModel(run_id, np.array([0.0, horizon_s]), np.array([shift, horizon_s + shift]), n_raw, n_raw)

    pairs.sort(key=lambda t: t[0])
    q_arr = np.asarray([p[0] for p in pairs], dtype=float)
    r_arr = np.asarray([p[1] for p in pairs], dtype=float)
    w_arr = np.asarray([p[2] for p in pairs], dtype=float)
    dt_arr = r_arr - q_arr

    # MAD outlier rejection around local residual median.
    med_dt = float(np.median(dt_arr))
    mad = float(np.median(np.abs(dt_arr - med_dt)))
    # Use a loose band when nonlinear drift spans > 8 s so smooth drift curves remain intact.
    band = max(4.0, cfg.anchor_mad_scale * max(1.4826 * mad, 3.0))
    keep = np.abs(dt_arr - med_dt) <= band
    if int(np.sum(keep)) < 3:
        keep = np.ones_like(dt_arr, dtype=bool)

    q_kept = q_arr[keep]
    r_kept = r_arr[keep]
    w_kept = w_arr[keep]

    # Collapse duplicate query RTs before isotonic regression.
    q_knots: list[float] = []
    r_knots: list[float] = []
    w_knots: list[float] = []
    for qv, rv, wv in zip(q_kept, r_kept, w_kept):
        if q_knots and abs(qv - q_knots[-1]) < 1e-3:
            w_tot = w_knots[-1] + wv
            r_knots[-1] = (w_knots[-1] * r_knots[-1] + wv * rv) / w_tot
            w_knots[-1] = w_tot
        else:
            q_knots.append(float(qv))
            r_knots.append(float(rv))
            w_knots.append(float(wv))

    q_u = np.asarray(q_knots, dtype=float)
    r_iso = _pava_isotonic(np.asarray(r_knots, dtype=float), np.asarray(w_knots, dtype=float))
    # Ensure strictly increasing query knots.
    return RunWarpModel(run_id, q_u, r_iso, n_raw, int(q_u.size))


def apply_rt_warp(model: RunWarpModel, rt_s: float) -> float:
    """Apply piecewise-linear warp with clamped boundary offset extrapolation."""
    qk = model.query_knots
    rk = model.ref_knots
    if qk.size == 0:
        return rt_s
    if qk.size == 1:
        return rt_s + float(rk[0] - qk[0])
    if rt_s <= float(qk[0]):
        return rt_s + float(rk[0] - qk[0])
    if rt_s >= float(qk[-1]):
        return rt_s + float(rk[-1] - qk[-1])
    return float(np.interp(rt_s, qk, rk))


def _admissible_adducts(ion: DeconvolvedIon) -> list[str]:
    if ion.charge in (1, 2):
        return [name for name, (z, _) in ADDUCT_TABLE.items() if z == ion.charge]
    return list(ADDUCT_TABLE.keys())


def disambiguate_adducts(
    ions: list[DeconvolvedIon],
    run_id: int,
    cfg: DeconvolverConfig,
    warp: RunWarpModel | None = None,
) -> list[NeutralFeature]:
    """Group co-eluting ions into neutral features via adduct-mass constraint graph."""
    n = len(ions)
    if n == 0:
        return []
    warped_rts = [apply_rt_warp(warp, ion.rt_s) if warp is not None else ion.rt_s for ion in ions]
    admissible = [_admissible_adducts(ion) for ion in ions]

    # Build undirected compatibility edges.
    adj: list[list[int]] = [[] for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            if abs(warped_rts[i] - warped_rts[j]) > cfg.adduct_rt_tol_s:
                continue
            c_sim = _profile_cosine(
                ions[i].scan_indices, ions[i].intensities, ions[j].scan_indices, ions[j].intensities
            )
            if c_sim < cfg.adduct_min_cosine:
                continue
            matched = False
            for ai in admissible[i]:
                zi, di = ADDUCT_TABLE[ai]
                mi = zi * ions[i].mz - di
                for aj in admissible[j]:
                    if ai == aj:
                        continue
                    zj, dj = ADDUCT_TABLE[aj]
                    mj = zj * ions[j].mz - dj
                    if _ppm_err(mi, mj) <= cfg.mz_tol_ppm:
                        matched = True
                        break
                if matched:
                    break
            if matched:
                adj[i].append(j)
                adj[j].append(i)

    # Extract connected components deterministically and select maximum-support neutral mass.
    visited = [False] * n
    features: list[NeutralFeature] = []
    for start in range(n):
        if visited[start]:
            continue
        comp: list[int] = []
        stack = [start]
        visited[start] = True
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in adj[u]:
                if not visited[v]:
                    visited[v] = True
                    stack.append(v)
        comp.sort()

        remaining = set(comp)
        while remaining:
            # Score every (node, adduct) mass hypothesis by unique-node adduct support.
            best_key = (-1, -1, -1, -1.0)
            best_assign: list[tuple[int, str, float]] = []
            for u in sorted(remaining):
                for au in admissible[u]:
                    zu, du = ADDUCT_TABLE[au]
                    m_hyp = zu * ions[u].mz - du
                    assign: list[tuple[int, str, float]] = [(u, au, m_hyp)]
                    used_adducts = {au}
                    for v in sorted(remaining):
                        if v == u:
                            continue
                        best_av: tuple[float, str, float] | None = None
                        for av in admissible[v]:
                            if av in used_adducts:
                                continue
                            zv, dv = ADDUCT_TABLE[av]
                            mv = zv * ions[v].mz - dv
                            err = _ppm_err(m_hyp, mv)
                            if err <= cfg.mz_tol_ppm:
                                if best_av is None or err < best_av[0]:
                                    best_av = (err, av, mv)
                        if best_av is not None:
                            assign.append((v, best_av[1], best_av[2]))
                            used_adducts.add(best_av[1])
                    iso_sum = sum(ions[idx].iso_count for idx, _, _ in assign)
                    has_mh = 1 if "[M+H]+" in used_adducts else 0
                    area_sum = sum(ions[idx].area for idx, _, _ in assign)
                    key = (len(assign), iso_sum, has_mh, area_sum)
                    if key > best_key:
                        best_key = key
                        best_assign = assign

            total_area = sum(ions[idx].area for idx, _, _ in best_assign)
            neutral_mass = sum(m * ions[idx].area for idx, _, m in best_assign) / max(1e-9, total_area)
            rt_w = sum(warped_rts[idx] * ions[idx].area for idx, _, _ in best_assign) / max(1e-9, total_area)
            ad_names = tuple(sorted((ad for _, ad, _ in best_assign), key=lambda a: ADDUCT_PRIORITY.get(a, 99)))
            max_iso = max(ions[idx].iso_count for idx, _, _ in best_assign)
            features.append(
                NeutralFeature(len(features), run_id, neutral_mass, rt_w, total_area, ad_names, max_iso)
            )
            for idx, _, _ in best_assign:
                remaining.discard(idx)

    features.sort(key=lambda f: (f.neutral_mass, f.rt_s))
    return features


def _align_bipartite(
    features_by_run: list[list[NeutralFeature]],
    cfg: DeconvolverConfig,
    rt_tol_s: float | None = None,
    min_support: int | None = None,
) -> list[AlignedFeature]:
    """Align per-run neutral features using optimal bipartite linear sum assignment."""
    if not features_by_run:
        return []
    eff_rt_tol = cfg.align_rt_tol_s if rt_tol_s is None else rt_tol_s
    eff_support = min(len(features_by_run), cfg.min_run_support if min_support is None else min_support)

    clusters: list[dict[str, object]] = []
    for run_feats in features_by_run:
        if not run_feats:
            continue
        if not clusters:
            for f in run_feats:
                clusters.append({
                    "masses": [f.neutral_mass],
                    "rts": [f.rt_s],
                    "areas": [f.total_area],
                    "max_adducts": len(f.adducts),
                })
            continue
        n_c = len(clusters)
        n_f = len(run_feats)
        big_cost = 1e6
        cost = np.full((n_c, n_f), big_cost, dtype=float)
        c_masses = [float(np.mean(c["masses"])) for c in clusters]  # type: ignore[arg-type]
        c_rts = [float(np.mean(c["rts"])) for c in clusters]  # type: ignore[arg-type]
        for ci in range(n_c):
            for fi, feat in enumerate(run_feats):
                ppm = _ppm_err(c_masses[ci], feat.neutral_mass)
                drt = abs(c_rts[ci] - feat.rt_s)
                if ppm <= cfg.align_mz_tol_ppm and drt <= eff_rt_tol:
                    cost[ci, fi] = 0.5 * (ppm / cfg.align_mz_tol_ppm) + 0.5 * (drt / eff_rt_tol)

        row_ind, col_ind = linear_sum_assignment(cost)
        matched_f: set[int] = set()
        for ci, fi in zip(row_ind, col_ind):
            if cost[ci, fi] < big_cost * 0.5:
                feat = run_feats[int(fi)]
                clusters[int(ci)]["masses"].append(feat.neutral_mass)  # type: ignore[union-attr]
                clusters[int(ci)]["rts"].append(feat.rt_s)  # type: ignore[union-attr]
                clusters[int(ci)]["areas"].append(feat.total_area)  # type: ignore[union-attr]
                clusters[int(ci)]["max_adducts"] = max(int(clusters[int(ci)]["max_adducts"]), len(feat.adducts))  # type: ignore[arg-type]
                matched_f.add(int(fi))
        for fi, feat in enumerate(run_feats):
            if fi not in matched_f:
                clusters.append({
                    "masses": [feat.neutral_mass],
                    "rts": [feat.rt_s],
                    "areas": [feat.total_area],
                    "max_adducts": len(feat.adducts),
                })

    aligned: list[AlignedFeature] = []
    for c in clusters:
        sup = len(c["masses"])  # type: ignore[arg-type]
        if sup >= eff_support:
            aligned.append(
                AlignedFeature(
                    consensus_id=len(aligned),
                    neutral_mass=float(np.mean(c["masses"])),  # type: ignore[arg-type]
                    rt_s=float(np.mean(c["rts"])),  # type: ignore[arg-type]
                    support_runs=sup,
                    total_area=float(np.sum(c["areas"])),  # type: ignore[arg-type]
                    n_adducts_max=int(c["max_adducts"]),  # type: ignore[arg-type]
                )
            )
    aligned.sort(key=lambda a: (a.neutral_mass, a.rt_s))
    return aligned


def _align_fixed_nn(
    features_by_run: list[list[NeutralFeature]],
    mz_tol_ppm: float = 12.0,
    rt_tol_s: float = 5.0,
    min_support: int = 2,
) -> list[AlignedFeature]:
    """Simple fixed-tolerance greedy nearest-neighbor feature alignment baseline."""
    if not features_by_run:
        return []
    eff_support = min(len(features_by_run), min_support)
    clusters: list[dict[str, object]] = []
    for run_feats in features_by_run:
        used_c: set[int] = set()
        for feat in sorted(run_feats, key=lambda f: -f.total_area):
            best_ci = -1
            best_dist = 1e9
            for ci, c in enumerate(clusters):
                if ci in used_c:
                    continue
                ppm = _ppm_err(float(np.mean(c["masses"])), feat.neutral_mass)  # type: ignore[arg-type]
                drt = abs(float(np.mean(c["rts"])) - feat.rt_s)  # type: ignore[arg-type]
                if ppm <= mz_tol_ppm and drt <= rt_tol_s:
                    dist = (ppm / mz_tol_ppm) ** 2 + (drt / rt_tol_s) ** 2
                    if dist < best_dist:
                        best_dist = dist
                        best_ci = ci
            if best_ci >= 0:
                clusters[best_ci]["masses"].append(feat.neutral_mass)  # type: ignore[union-attr]
                clusters[best_ci]["rts"].append(feat.rt_s)  # type: ignore[union-attr]
                clusters[best_ci]["areas"].append(feat.total_area)  # type: ignore[union-attr]
                used_c.add(best_ci)
            else:
                clusters.append({
                    "masses": [feat.neutral_mass],
                    "rts": [feat.rt_s],
                    "areas": [feat.total_area],
                })
    out: list[AlignedFeature] = []
    for c in clusters:
        sup = len(c["masses"])  # type: ignore[arg-type]
        if sup >= eff_support:
            out.append(
                AlignedFeature(
                    len(out),
                    float(np.mean(c["masses"])),  # type: ignore[arg-type]
                    float(np.mean(c["rts"])),  # type: ignore[arg-type]
                    sup,
                    float(np.sum(c["areas"])),  # type: ignore[arg-type]
                    1,
                )
            )
    out.sort(key=lambda a: (a.neutral_mass, a.rt_s))
    return out


class IsoWarpDeconvolver:
    """Three-stage LC-MS deconvolver: partial-residual isotopes, PAVA RT warp, adduct graph."""

    def __init__(self, cfg: DeconvolverConfig | None = None) -> None:
        self.cfg = cfg if cfg is not None else DeconvolverConfig()

    def align_runs(self, runs: list[MS1Run]) -> tuple[list[AlignedFeature], list[RunWarpModel]]:
        if not runs:
            return [], []
        eics_by_run = [extract_eics(run, self.cfg) for run in runs]
        ions_by_run = [
            deconvolve_isotopes(eics, run.scan_rts, self.cfg, partial_residual=True)
            for run, eics in zip(runs, eics_by_run)
        ]
        horizon_s = float(runs[0].scan_rts[-1]) if runs[0].scan_rts.size else 600.0
        ref_ions = ions_by_run[0]
        warps: list[RunWarpModel] = []
        feats_by_run: list[list[NeutralFeature]] = []
        for idx, (run, ions) in enumerate(zip(runs, ions_by_run)):
            warp = fit_rt_warp(ref_ions, ions, run.run_id, self.cfg, horizon_s=horizon_s)
            warps.append(warp)
            feats_by_run.append(disambiguate_adducts(ions, run.run_id, self.cfg, warp=warp))
        aligned = _align_bipartite(feats_by_run, self.cfg)
        return aligned, warps


def run_fixed_nn_baseline(runs: list[MS1Run], cfg: DeconvolverConfig | None = None) -> list[AlignedFeature]:
    """Baseline 1: no isotope subtraction, no RT drift warping, no adduct graph."""
    cfg = cfg if cfg is not None else DeconvolverConfig()
    feats_by_run: list[list[NeutralFeature]] = []
    for run in runs:
        eics = extract_eics(run, cfg)
        feats_by_run.append([
            NeutralFeature(i, run.run_id, p.mz_apex - PROTON_DA, p.rt_apex_s, p.area, ("[M+H]+",), 0)
            for i, p in enumerate(eics)
        ])
    return _align_fixed_nn(feats_by_run, mz_tol_ppm=cfg.align_mz_tol_ppm, rt_tol_s=5.0, min_support=cfg.min_run_support)


def run_binary_iso_linear_rt_baseline(
    runs: list[MS1Run], cfg: DeconvolverConfig | None = None
) -> list[AlignedFeature]:
    """Baseline 2: binary greedy isotope deletion, single global RT shift, no adduct graph."""
    cfg = cfg if cfg is not None else DeconvolverConfig()
    if not runs:
        return []
    ions_by_run = [
        deconvolve_isotopes(extract_eics(run, cfg), run.scan_rts, cfg, partial_residual=False)
        for run in runs
    ]
    ref_ions = ions_by_run[0]
    feats_by_run: list[list[NeutralFeature]] = []
    for r_idx, (run, ions) in enumerate(zip(runs, ions_by_run)):
        shift = 0.0
        if r_idx > 0 and ref_ions and ions:
            dts: list[float] = []
            for ri in ref_ions:
                cands = [qi for qi in ions if _ppm_err(ri.mz, qi.mz) <= cfg.mz_tol_ppm and abs(ri.rt_s - qi.rt_s) <= cfg.anchor_coarse_rt_s]
                if len(cands) == 1:
                    dts.append(ri.rt_s - cands[0].rt_s)
            if dts:
                shift = float(np.median(dts))
        feats_by_run.append([
            NeutralFeature(i, run.run_id, ion.mz - PROTON_DA, ion.rt_s + shift, ion.area, ("[M+H]+",), ion.iso_count)
            for i, ion in enumerate(ions)
        ])
    return _align_fixed_nn(feats_by_run, mz_tol_ppm=cfg.align_mz_tol_ppm, rt_tol_s=5.0, min_support=cfg.min_run_support)


def evaluate_alignment(
    method: MethodName,
    aligned: list[AlignedFeature],
    truth: list[GroundTruthCompound],
    runtime_ms: float,
    match_ppm: float = 15.0,
    match_rt_s: float = 4.5,
) -> BenchmarkMetrics:
    """Evaluate consensus neutral features against synthetic ground truth."""
    n_t = len(truth)
    n_e = len(aligned)
    if n_t == 0 or n_e == 0:
        return BenchmarkMetrics(method, n_t, n_e, 0, 0.0, 0.0, 1.0 if n_e > 0 else 0.0, 99.0, 99.0, round(runtime_ms, 2))

    big_cost = 1e6
    cost = np.full((n_t, n_e), big_cost, dtype=float)
    for ti, c in enumerate(truth):
        for ei, f in enumerate(aligned):
            ppm = _ppm_err(c.neutral_mass, f.neutral_mass)
            drt = abs(c.rt_s - f.rt_s)
            if ppm <= match_ppm and drt <= match_rt_s:
                cost[ti, ei] = 0.5 * (ppm / match_ppm) + 0.5 * (drt / match_rt_s)

    row_ind, col_ind = linear_sum_assignment(cost)
    matched_t: set[int] = set()
    rt_errs: list[float] = []
    ppm_errs: list[float] = []
    for ti, ei in zip(row_ind, col_ind):
        if cost[ti, ei] < big_cost * 0.5:
            matched_t.add(int(ti))
            rt_errs.append(abs(truth[int(ti)].rt_s - aligned[int(ei)].rt_s))
            ppm_errs.append(_ppm_err(truth[int(ti)].neutral_mass, aligned[int(ei)].neutral_mass))

    tp = len(matched_t)
    prec = tp / max(1, n_e)
    rec = tp / max(1, n_t)
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
    fdr = 1.0 - prec

    co_truth_idx = [i for i, c in enumerate(truth) if c.is_coeluting_collision]
    co_tp = sum(1 for i in co_truth_idx if i in matched_t)
    co_rec = co_tp / max(1, len(co_truth_idx))
    # Approximate co-eluting precision using overall precision against unmatched chimerics.
    co_f1 = (2.0 * prec * co_rec / (prec + co_rec)) if (prec + co_rec) > 0.0 else 0.0

    rt_rmse = math.sqrt(sum(e * e for e in rt_errs) / len(rt_errs)) if rt_errs else 99.0
    mz_rmse = math.sqrt(sum(e * e for e in ppm_errs) / len(ppm_errs)) if ppm_errs else 99.0
    return BenchmarkMetrics(
        method=method,
        n_truth=n_t,
        n_emitted=n_e,
        n_matched_tp=tp,
        overall_feature_f1=round(f1, 4),
        coeluting_feature_f1=round(co_f1, 4),
        chimeric_fdr=round(fdr, 4),
        rt_alignment_rmse_s=round(rt_rmse, 3),
        mz_alignment_rmse_ppm=round(mz_rmse, 3),
        runtime_ms=round(runtime_ms, 2),
    )


def run_method_timed(method: MethodName, runs: list[MS1Run], cfg: DeconvolverConfig | None = None) -> tuple[list[AlignedFeature], float]:
    """Execute one alignment method and return aligned features and wall-clock runtime (ms)."""
    cfg = cfg if cfg is not None else DeconvolverConfig()
    t0 = time.perf_counter()
    if method == "fixed_nn_alignment":
        res = run_fixed_nn_baseline(runs, cfg)
    elif method == "binary_iso_linear_rt":
        res = run_binary_iso_linear_rt_baseline(runs, cfg)
    elif method == "isowarp_adduct_deconvolver":
        res, _ = IsoWarpDeconvolver(cfg).align_runs(runs)
    else:
        raise ValueError(f"Unknown method: {method}")
    return res, (time.perf_counter() - t0) * 1000.0
