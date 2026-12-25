# Copyright 2026 ambientchiefbridge-cmd (Open Prior Art Archive)
# SPDX-License-Identifier: Apache-2.0
"""Orthogonal Reference-Anchored Batch-Effect-Aware NMF (ORBA-NMF).

Integrates strictly synthetic multi-batch single-cell expression count matrices
by decomposing each batch into a shared non-negative biological gene-program
dictionary H_bio (anchored across batches via reciprocal mutual nearest
neighbors) and low-rank batch-specific technical nuisance factors H_batch
constrained to be orthogonal to H_bio.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

import numpy as np

EPS = 1e-10


@dataclass(frozen=True)
class ORBANMFConfig:
    """Configuration for ORBA-NMF alignment."""

    k_bio: int = 6
    k_batch: int = 2
    max_iter: int = 80
    anchor_refresh_iter: int = 25
    mnn_k: int = 12
    min_anchor_cosine: float = 0.72
    lambda_anchor: float = 6.0
    lambda_cross_orth: float = 3.0
    lambda_bio_orth: float = 0.50
    lambda_batch_reg: float = 0.05
    novel_residual_quantile: float = 0.90
    target_sum: float = 1000.0
    ref_batch: int = 0

    def __post_init__(self) -> None:
        if self.k_bio < 2:
            raise ValueError(f"k_bio must be >= 2, got {self.k_bio}")
        if self.k_batch < 1:
            raise ValueError(f"k_batch must be >= 1, got {self.k_batch}")
        if self.max_iter < 10:
            raise ValueError(f"max_iter must be >= 10, got {self.max_iter}")
        if not (0 <= self.anchor_refresh_iter < self.max_iter):
            raise ValueError("anchor_refresh_iter must satisfy 0 <= iter < max_iter")
        if self.mnn_k < 1:
            raise ValueError(f"mnn_k must be >= 1, got {self.mnn_k}")
        if not (0.0 <= self.min_anchor_cosine <= 1.0):
            raise ValueError("min_anchor_cosine must lie in [0, 1]")
        if min(self.lambda_anchor, self.lambda_cross_orth, self.lambda_bio_orth, self.lambda_batch_reg) < 0.0:
            raise ValueError("regularization weights must be non-negative")
        if not (0.5 <= self.novel_residual_quantile <= 1.0):
            raise ValueError("novel_residual_quantile must lie in [0.5, 1.0]")
        if self.target_sum <= 0.0:
            raise ValueError("target_sum must be positive")
        if self.ref_batch < 0:
            raise ValueError("ref_batch must be non-negative")


@dataclass
class AlignmentResult:
    """Factorization and diagnostic outputs from multi-batch alignment."""

    w_bio_list: list[np.ndarray]
    w_batch_list: list[np.ndarray]
    h_bio: np.ndarray
    h_batch_list: list[np.ndarray]
    embeddings: np.ndarray
    anchor_counts: dict[int, int]
    anchored_fraction_by_batch: dict[int, float]
    anchor_masks: dict[int, np.ndarray]
    reconstruction_error: float
    orthogonality_overlap: float
    n_iterations: int


def _row_l2_normalize(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return mat / np.maximum(norms, EPS)


def normalize_counts(counts: np.ndarray, target_sum: float = 1000.0) -> np.ndarray:
    """Library-size normalize non-negative counts and apply log1p transform."""
    arr = np.asarray(counts, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"Expected non-empty 2D count matrix, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Count matrix contains non-finite values")
    if np.any(arr < 0.0):
        raise ValueError("Count matrix must be non-negative")
    row_sums = arr.sum(axis=1, keepdims=True)
    scale = np.where(row_sums > EPS, target_sum / np.maximum(row_sums, EPS), 0.0)
    return np.log1p(arr * scale)


def nndsvd_init(X: np.ndarray, k: int, floor: float = 1e-4) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic Non-Negative Double Singular Value Decomposition (NNDSVDa)."""
    n_rows, n_cols = X.shape
    rank = min(k, n_rows, n_cols)
    W = np.full((n_rows, k), floor, dtype=np.float64)
    H = np.full((k, n_cols), floor, dtype=np.float64)

    if float(np.linalg.norm(X)) <= EPS:
        return W, H

    U, S, Vt = np.linalg.svd(X, full_matrices=False)
    avg_val = max(float(np.mean(X)), floor)

    # Leading singular triplet (non-negative after sign orientation)
    u0 = U[:, 0]
    v0 = Vt[0, :]
    if np.sum(u0 < 0.0) > np.sum(u0 > 0.0):
        u0 = -u0
        v0 = -v0
    W[:, 0] = np.maximum(np.sqrt(S[0]) * np.maximum(u0, 0.0), floor)
    H[0, :] = np.maximum(np.sqrt(S[0]) * np.maximum(v0, 0.0), floor)

    for j in range(1, rank):
        x = U[:, j]
        y = Vt[j, :]
        xp, xn = np.maximum(x, 0.0), np.maximum(-x, 0.0)
        yp, yn = np.maximum(y, 0.0), np.maximum(-y, 0.0)
        mp = float(np.linalg.norm(xp) * np.linalg.norm(yp))
        mn = float(np.linalg.norm(xn) * np.linalg.norm(yn))
        if mp >= mn and mp > EPS:
            u = xp / max(float(np.linalg.norm(xp)), EPS)
            v = yp / max(float(np.linalg.norm(yp)), EPS)
            sigma = S[j] * mp
        elif mn > EPS:
            u = xn / max(float(np.linalg.norm(xn)), EPS)
            v = yn / max(float(np.linalg.norm(yn)), EPS)
            sigma = S[j] * mn
        else:
            continue
        W[:, j] = np.sqrt(max(sigma, 0.0)) * u
        H[j, :] = np.sqrt(max(sigma, 0.0)) * v

    # Deterministic fill for zero entries or surplus slots above matrix rank
    zero_w = W <= floor
    zero_h = H <= floor
    W[zero_w] = max(avg_val * 0.05, floor)
    H[zero_h] = max(avg_val * 0.05, floor)
    return W, H


def _project_nnls_mu(X: np.ndarray, H: np.ndarray, n_iter: int = 25) -> np.ndarray:
    """Project X onto fixed non-negative dictionary H via multiplicative updates."""
    Ht = H.T
    HHt = H @ Ht
    W = np.maximum(X @ Ht, 1e-4)
    row_scale = np.maximum(np.diag(HHt), EPS)
    W = W / row_scale[None, :]
    W = np.maximum(W, 1e-4)
    XHt = X @ Ht
    for _ in range(n_iter):
        den = W @ HHt + EPS
        W *= (XHt + EPS) / den
        np.maximum(W, 1e-6, out=W)
    return W


def discover_mnn_anchors(
    query_repr: np.ndarray,
    ref_repr: np.ndarray,
    k_neighbors: int = 12,
    min_cosine: float = 0.55,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Find reciprocal Mutual Nearest Neighbor anchors between query and reference cells.

    Returns (row_normalized_anchor_weights, has_anchor_mask, raw_pair_count).
    Unmatched cells (including batch-unique rare states below min_cosine) get
    zero weight so anchor alignment cannot pull them onto unrelated reference states.
    """
    n_q = query_repr.shape[0]
    n_r = ref_repr.shape[0]
    if n_q == 0 or n_r == 0:
        return np.zeros((n_q, n_r), dtype=np.float64), np.zeros(n_q, dtype=bool), 0

    qn = _row_l2_normalize(query_repr)
    rn = _row_l2_normalize(ref_repr)
    sim = qn @ rn.T  # (n_q, n_r)

    kq = min(k_neighbors, n_r)
    kr = min(k_neighbors, n_q)

    # Top-k reference neighbors for each query cell
    q_top = np.argpartition(-sim, kth=kq - 1, axis=1)[:, :kq]
    q_mask = np.zeros((n_q, n_r), dtype=bool)
    q_mask[np.arange(n_q)[:, None], q_top] = True

    # Top-k query neighbors for each reference cell
    r_top = np.argpartition(-sim, kth=kr - 1, axis=0)[:kr, :]
    r_mask = np.zeros((n_q, n_r), dtype=bool)
    r_mask[r_top, np.arange(n_r)[None, :]] = True

    mutual = q_mask & r_mask & (sim >= min_cosine)
    raw_pairs = int(mutual.sum())
    if raw_pairs == 0:
        return np.zeros((n_q, n_r), dtype=np.float64), np.zeros(n_q, dtype=bool), 0

    # Emphasize high-similarity mutual pairs smoothly
    weights = np.where(mutual, np.square(np.maximum(sim - min_cosine, 0.0) / max(1.0 - min_cosine, EPS) + 0.1), 0.0)
    row_sums = weights.sum(axis=1, keepdims=True)
    has_anchor = row_sums[:, 0] > EPS
    weights = np.where(row_sums > EPS, weights / np.maximum(row_sums, EPS), 0.0)
    return weights, has_anchor, raw_pairs


def _ortho_residual_init(
    X_q: np.ndarray,
    W_bio_q: np.ndarray,
    H_bio: np.ndarray,
    k_batch: int,
    floor: float = 1e-4,
) -> tuple[np.ndarray, np.ndarray]:
    """Initialize batch-specific nuisance factors orthogonal to H_bio."""
    residual = np.maximum(X_q - W_bio_q @ H_bio, 0.0)
    gram = H_bio @ H_bio.T + 1e-4 * np.eye(H_bio.shape[0])
    proj_coeff = np.linalg.solve(gram, H_bio @ residual.T)  # (k_bio, n_q)
    orth_resid = np.maximum(residual - proj_coeff.T @ H_bio, floor)
    return nndsvd_init(orth_resid, k_batch, floor=floor)


def _normalize_factors(W_list: list[np.ndarray], H: np.ndarray) -> None:
    """Unit-L2 normalize dictionary rows and absorb scales into cell loadings."""
    norms = np.linalg.norm(H, axis=1)
    safe = np.where(norms > EPS, norms, 1.0)
    H /= safe[:, None]
    for W in W_list:
        W *= safe[None, :]


def _fit_single_nmf(X: np.ndarray, k: int, n_iter: int = 50, lam_orth: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic single-matrix NMF with optional soft row orthogonality on H."""
    W, H = nndsvd_init(X, k)
    for _ in range(n_iter):
        # Update W
        XHt = X @ H.T
        HHt = H @ H.T
        W *= (XHt + EPS) / (W @ HHt + EPS)
        np.maximum(W, 1e-6, out=W)
        # Update H
        WtX = W.T @ X
        WtW = W.T @ W
        den_h = WtW @ H + EPS
        if lam_orth > 0.0:
            G = H @ H.T
            np.fill_diagonal(G, 0.0)
            den_h = den_h + lam_orth * (G @ H)
        H *= (WtX + EPS) / den_h
        np.maximum(H, 1e-6, out=H)
        _normalize_factors([W], H)
    return W, H


def subspace_orthogonality_overlap(h_batch_list: Sequence[np.ndarray], h_bio: np.ndarray) -> float:
    """Normalized Frobenius cross-inner-product between batch and bio dictionaries."""
    bio_norm = float(np.linalg.norm(h_bio))
    if bio_norm <= EPS or not h_batch_list:
        return 0.0
    vals: list[float] = []
    for Hb in h_batch_list:
        b_norm = float(np.linalg.norm(Hb))
        if b_norm <= EPS:
            continue
        vals.append(float(np.linalg.norm(Hb @ h_bio.T)) / (b_norm * bio_norm))
    return float(np.mean(vals)) if vals else 0.0


class ORBANMFAligner:
    """Orthogonal Reference-Anchored Batch-Effect-Aware NMF aligner."""

    def __init__(self, config: ORBANMFConfig | None = None) -> None:
        self.config = config or ORBANMFConfig()

    def fit_transform(self, batch_counts: Sequence[np.ndarray]) -> AlignmentResult:
        if not batch_counts:
            raise ValueError("batch_counts must contain at least one batch matrix")
        cfg = self.config
        if cfg.ref_batch >= len(batch_counts):
            raise ValueError(f"ref_batch={cfg.ref_batch} out of range for {len(batch_counts)} batches")

        X_list = [normalize_counts(B, target_sum=cfg.target_sum) for B in batch_counts]
        n_genes = X_list[0].shape[1]
        for idx, Xb in enumerate(X_list):
            if Xb.shape[1] != n_genes:
                raise ValueError(f"Batch {idx} has {Xb.shape[1]} genes, expected {n_genes}")

        n_batches = len(X_list)
        if n_batches == 1:
            W0, H0 = _fit_single_nmf(X_list[0], cfg.k_bio, n_iter=cfg.max_iter, lam_orth=cfg.lambda_bio_orth)
            recon = float(np.linalg.norm(X_list[0] - W0 @ H0) / max(float(np.linalg.norm(X_list[0])), EPS))
            return AlignmentResult(
                w_bio_list=[W0],
                w_batch_list=[np.zeros((W0.shape[0], cfg.k_batch), dtype=np.float64)],
                h_bio=H0,
                h_batch_list=[],
                embeddings=_row_l2_normalize(W0),
                anchor_counts={},
                anchored_fraction_by_batch={0: 1.0},
                anchor_masks={0: np.ones(W0.shape[0], dtype=bool)},
                reconstruction_error=recon,
                orthogonality_overlap=0.0,
                n_iterations=cfg.max_iter,
            )

        r = cfg.ref_batch
        # Stage 1: fit reference biological gene-program dictionary on ref_batch
        W_ref, H_bio = _fit_single_nmf(X_list[r], cfg.k_bio, n_iter=40, lam_orth=cfg.lambda_bio_orth)

        # Stage 2: warm-start query biological loadings & discover initial MNN anchors
        W_bio_list: list[np.ndarray] = [np.empty(0) for _ in range(n_batches)]
        W_bio_list[r] = W_ref.copy()
        W_batch_list: list[np.ndarray] = [np.zeros((X_list[b].shape[0], cfg.k_batch), dtype=np.float64) for b in range(n_batches)]
        H_batch_list: list[np.ndarray] = [np.zeros((cfg.k_batch, n_genes), dtype=np.float64) for b in range(n_batches)]

        anchors: dict[int, np.ndarray] = {}
        anchor_masks: dict[int, np.ndarray] = {}
        anchor_counts: dict[int, int] = {}

        # Stage 3: detect high-residual unanchored query cells (e.g., batch-unique rare states)
        # and initialize orthogonal residual nuisance factors H_batch^{(b)}.
        for b in range(n_batches):
            if b == r:
                continue
            Wb_proj = _project_nnls_mu(X_list[b], H_bio, n_iter=25)
            W_bio_list[b] = Wb_proj
            # Discover anchors directly in normalized gene-program expression space first
            A_b, has_anc, raw_cnt = discover_mnn_anchors(
                X_list[b], X_list[r], k_neighbors=cfg.mnn_k, min_cosine=cfg.min_anchor_cosine
            )
            anchors[b] = A_b
            anchor_masks[b] = has_anc
            anchor_counts[b] = raw_cnt

            # Orthogonalize residual against H_bio for nuisance factor initialization.
            # If anchored cells exist, estimate batch technical offset from anchored residuals
            # so rare unanchored biological programs are not absorbed into H_batch^{(b)}.
            anc_idx = np.where(has_anc)[0]
            if anc_idx.size >= max(cfg.k_batch * 2, 6):
                resid_src = np.maximum(X_list[b][anc_idx] - A_b[anc_idx] @ X_list[r], 0.0)
                gram = H_bio @ H_bio.T + 1e-4 * np.eye(cfg.k_bio)
                proj_c = np.linalg.solve(gram, H_bio @ resid_src.T)
                orth_src = np.maximum(resid_src - proj_c.T @ H_bio, 1e-4)
                _, Hb = nndsvd_init(orth_src, cfg.k_batch, floor=1e-4)
                Wb_nuis = _project_nnls_mu(np.maximum(X_list[b] - Wb_proj @ H_bio, 0.0), Hb, n_iter=15)
            else:
                Wb_nuis, Hb = _ortho_residual_init(X_list[b], Wb_proj, H_bio, cfg.k_batch)
            W_batch_list[b] = Wb_nuis
            H_batch_list[b] = Hb

        # Optionally seed the weakest unused H_bio slot with coherent unanchored high-residual
        # query cells (protects batch-unique states completely absent from ref_batch).
        unanchored_resids: list[np.ndarray] = []
        for b in range(n_batches):
            if b == r:
                continue
            recon_q = W_bio_list[b] @ H_bio + W_batch_list[b] @ H_batch_list[b]
            res_q = np.maximum(X_list[b] - recon_q, 0.0)
            res_norm = np.linalg.norm(res_q, axis=1)
            q_thresh = float(np.quantile(res_norm, cfg.novel_residual_quantile))
            pick = (~anchor_masks[b]) & (res_norm >= max(q_thresh, 0.5))
            if np.any(pick):
                unanchored_resids.append(res_q[pick])
        if unanchored_resids:
            stacked_res = np.vstack(unanchored_resids)
            if stacked_res.shape[0] >= 5:
                ref_energy = np.linalg.norm(W_bio_list[r], axis=0)
                weak_slot = int(np.argmin(ref_energy))
                if float(ref_energy[weak_slot]) < 0.25 * float(np.median(ref_energy) + EPS):
                    _, h_new = nndsvd_init(stacked_res, 1, floor=1e-4)
                    h_vec = h_new[0]
                    h_norm = float(np.linalg.norm(h_vec))
                    if h_norm > EPS:
                        H_bio[weak_slot] = h_vec / h_norm
                        for b in range(n_batches):
                            W_bio_list[b] = np.maximum(
                                W_bio_list[b],
                                np.maximum((X_list[b] @ H_bio.T)[:, weak_slot : weak_slot + 1], 1e-4),
                            ) if b != r else W_bio_list[b]

        # Normalize H_batch rows once before alternating updates
        for b in range(n_batches):
            if b != r:
                _normalize_factors([W_batch_list[b]], H_batch_list[b])

        # Stage 4: coupled alternating multiplicative updates with cross-orthogonality
        for it in range(cfg.max_iter):
            # Mid-run anchor refresh in denoised biological factor space
            if it == cfg.anchor_refresh_iter and it > 0:
                for b in range(n_batches):
                    if b == r:
                        continue
                    A_b, has_anc, raw_cnt = discover_mnn_anchors(
                        W_bio_list[b],
                        W_bio_list[r],
                        k_neighbors=cfg.mnn_k,
                        min_cosine=cfg.min_anchor_cosine,
                    )
                    anchors[b] = A_b
                    anchor_masks[b] = has_anc
                    anchor_counts[b] = raw_cnt

            # 4a. Update W_bio^{(b)} for query batches (anchor-regularized toward W_bio^{(r)})
            for b in range(n_batches):
                if b == r:
                    continue
                Xb = X_list[b]
                Wb_bio = W_bio_list[b]
                Wb_bat = W_batch_list[b]
                Hb_bat = H_batch_list[b]
                A_b = anchors[b]
                d_row = anchor_masks[b].astype(np.float64)[:, None]

                X_hat = Wb_bio @ H_bio + Wb_bat @ Hb_bat
                num = Xb @ H_bio.T + cfg.lambda_anchor * (A_b @ W_bio_list[r])
                den = X_hat @ H_bio.T + cfg.lambda_anchor * (d_row * Wb_bio) + EPS
                Wb_bio *= (num + EPS) / den
                np.maximum(Wb_bio, 1e-6, out=Wb_bio)

            # 4b. Update W_bio^{(r)} (reference batch stays un-shifted by query bias)
            Xr = X_list[r]
            Wr = W_bio_list[r]
            num_r = Xr @ H_bio.T
            den_r = (Wr @ H_bio) @ H_bio.T + EPS
            Wr *= (num_r + EPS) / den_r
            np.maximum(Wr, 1e-6, out=Wr)

            # 4c. Update W_batch^{(b)} and H_batch^{(b)} with orthogonality to H_bio
            for b in range(n_batches):
                if b == r:
                    continue
                Xb = X_list[b]
                Wb_bio = W_bio_list[b]
                Wb_bat = W_batch_list[b]
                Hb_bat = H_batch_list[b]

                # Update W_batch^{(b)}
                X_hat = Wb_bio @ H_bio + Wb_bat @ Hb_bat
                num_wb = Xb @ Hb_bat.T
                den_wb = X_hat @ Hb_bat.T + cfg.lambda_batch_reg * Wb_bat + EPS
                Wb_bat *= (num_wb + EPS) / den_wb
                np.maximum(Wb_bat, 1e-6, out=Wb_bat)

                # Update H_batch^{(b)} with cross-subspace orthogonality penalty
                X_hat = Wb_bio @ H_bio + Wb_bat @ Hb_bat
                num_hb = Wb_bat.T @ Xb
                cross_term = (Hb_bat @ H_bio.T) @ H_bio
                den_hb = Wb_bat.T @ X_hat + cfg.lambda_cross_orth * cross_term + cfg.lambda_batch_reg * Hb_bat + EPS
                Hb_bat *= (num_hb + EPS) / den_hb
                np.maximum(Hb_bat, 1e-6, out=Hb_bat)
                _normalize_factors([Wb_bat], Hb_bat)

            # 4d. Update shared H_bio with biological self-orthogonality and cross-orthogonality
            num_h = np.zeros_like(H_bio)
            den_h = np.zeros_like(H_bio)
            for b in range(n_batches):
                Xb = X_list[b]
                Wb_bio = W_bio_list[b]
                if b == r:
                    X_hat = Wb_bio @ H_bio
                else:
                    X_hat = Wb_bio @ H_bio + W_batch_list[b] @ H_batch_list[b]
                    cross_bio = (H_bio @ H_batch_list[b].T) @ H_batch_list[b]
                    den_h += cfg.lambda_cross_orth * cross_bio
                num_h += Wb_bio.T @ Xb
                den_h += Wb_bio.T @ X_hat

            if cfg.lambda_bio_orth > 0.0:
                G = H_bio @ H_bio.T
                np.fill_diagonal(G, 0.0)
                den_h += cfg.lambda_bio_orth * (G @ H_bio)

            H_bio *= (num_h + EPS) / (den_h + EPS)
            np.maximum(H_bio, 1e-6, out=H_bio)
            _normalize_factors(W_bio_list, H_bio)

        # Compute total relative reconstruction error and orthogonality overlap
        sq_err = 0.0
        sq_norm = 0.0
        for b in range(n_batches):
            X_hat = W_bio_list[b] @ H_bio
            if b != r:
                X_hat = X_hat + W_batch_list[b] @ H_batch_list[b]
            sq_err += float(np.sum(np.square(X_list[b] - X_hat)))
            sq_norm += float(np.sum(np.square(X_list[b])))
        recon = math.sqrt(sq_err / max(sq_norm, EPS))

        query_hb = [H_batch_list[b] for b in range(n_batches) if b != r]
        orth_overlap = subspace_orthogonality_overlap(query_hb, H_bio)
        anc_frac = {r: 1.0}
        for b in range(n_batches):
            if b != r:
                anc_frac[b] = float(np.mean(anchor_masks[b])) if anchor_masks[b].size else 0.0

        anchor_masks[r] = np.ones(X_list[r].shape[0], dtype=bool)
        embeddings = _row_l2_normalize(np.vstack(W_bio_list))
        return AlignmentResult(
            w_bio_list=W_bio_list,
            w_batch_list=W_batch_list,
            h_bio=H_bio,
            h_batch_list=query_hb,
            embeddings=embeddings,
            anchor_counts=anchor_counts,
            anchored_fraction_by_batch=anc_frac,
            anchor_masks=anchor_masks,
            reconstruction_error=recon,
            orthogonality_overlap=orth_overlap,
            n_iterations=cfg.max_iter,
        )


def run_unaligned_nmf(
    batch_counts: Sequence[np.ndarray],
    k_bio: int = 6,
    max_iter: int = 80,
    target_sum: float = 1000.0,
) -> np.ndarray:
    """Baseline: standard concatenated NMF without batch modeling or anchoring."""
    X_all = np.vstack([normalize_counts(B, target_sum=target_sum) for B in batch_counts])
    W, _ = _fit_single_nmf(X_all, k_bio, n_iter=max_iter, lam_orth=0.0)
    return _row_l2_normalize(W)


def run_global_zscore_svd(
    batch_counts: Sequence[np.ndarray],
    k_bio: int = 6,
    target_sum: float = 1000.0,
) -> np.ndarray:
    """Baseline: global gene-wise z-scoring followed by truncated SVD."""
    X_all = np.vstack([normalize_counts(B, target_sum=target_sum) for B in batch_counts])
    mean = X_all.mean(axis=0, keepdims=True)
    std = np.maximum(X_all.std(axis=0, keepdims=True), 1e-6)
    Z = (X_all - mean) / std
    U, S, _ = np.linalg.svd(Z, full_matrices=False)
    r = min(k_bio, U.shape[1])
    return _row_l2_normalize(U[:, :r] * S[:r])


def run_batch_center_svd(
    batch_counts: Sequence[np.ndarray],
    k_bio: int = 6,
    target_sum: float = 1000.0,
) -> np.ndarray:
    """Baseline: per-batch gene mean-centering followed by truncated SVD."""
    centered = []
    for B in batch_counts:
        Xb = normalize_counts(B, target_sum=target_sum)
        centered.append(Xb - Xb.mean(axis=0, keepdims=True))
    X_all = np.vstack(centered)
    U, S, _ = np.linalg.svd(X_all, full_matrices=False)
    r = min(k_bio, U.shape[1])
    return _row_l2_normalize(U[:, :r] * S[:r])


def silhouette_score_cosine(embeddings: np.ndarray, labels: np.ndarray) -> tuple[float, dict[int, float]]:
    """Compute overall and per-state cosine silhouette scores."""
    X = _row_l2_normalize(embeddings)
    sim = np.clip(X @ X.T, -1.0, 1.0)
    dist = 1.0 - sim
    np.fill_diagonal(dist, 0.0)
    n = X.shape[0]
    unique_labels = [int(c) for c in np.unique(labels)]
    scores = np.zeros(n, dtype=np.float64)
    label_masks = {c: (labels == c) for c in unique_labels}
    counts = {c: int(mask.sum()) for c, mask in label_masks.items()}

    for i in range(n):
        ci = int(labels[i])
        if counts[ci] <= 1:
            scores[i] = 0.0
            continue
        a_i = float(dist[i, label_masks[ci]].sum() / (counts[ci] - 1))
        b_i = min(
            float(dist[i, label_masks[c]].mean())
            for c in unique_labels
            if c != ci and counts[c] > 0
        )
        denom = max(a_i, b_i, EPS)
        scores[i] = (b_i - a_i) / denom

    per_state = {c: float(np.mean(scores[label_masks[c]])) for c in unique_labels}
    return float(np.mean(scores)), per_state


def batch_mixing_error(
    embeddings: np.ndarray,
    batch_ids: np.ndarray,
    state_ids: np.ndarray,
    k: int = 15,
) -> float:
    """Mean L1 total-variation error between kNN batch mix and true state batch mix.

    Evaluated over cells belonging to states shared across >= 2 batches; 0.0 is
    ideal mixing and 1.0 is complete batch segregation.
    """
    X = _row_l2_normalize(embeddings)
    sim = np.clip(X @ X.T, -1.0, 1.0)
    np.fill_diagonal(sim, -np.inf)
    n = X.shape[0]
    k_eff = min(k, n - 1)
    batches = np.unique(batch_ids)
    n_batches = len(batches)
    if n_batches <= 1:
        return 0.0

    # True per-state batch proportions
    state_props: dict[int, np.ndarray] = {}
    for s in np.unique(state_ids):
        mask = state_ids == s
        b_present = np.unique(batch_ids[mask])
        if len(b_present) < 2:
            continue
        props = np.array([float(np.mean(batch_ids[mask] == b)) for b in batches], dtype=np.float64)
        state_props[int(s)] = props

    if not state_props:
        return 0.0

    errs: list[float] = []
    for i in range(n):
        si = int(state_ids[i])
        if si not in state_props:
            continue
        nn = np.argpartition(-sim[i], kth=k_eff - 1)[:k_eff]
        obs = np.array([float(np.mean(batch_ids[nn] == b)) for b in batches], dtype=np.float64)
        errs.append(0.5 * float(np.sum(np.abs(obs - state_props[si]))))
    return float(np.mean(errs)) if errs else 0.0


def cross_batch_state_accuracy(
    embeddings: np.ndarray,
    batch_ids: np.ndarray,
    state_ids: np.ndarray,
    k: int = 10,
) -> float:
    """Fraction of cross-batch kNN neighbors sharing the same true cell state."""
    X = _row_l2_normalize(embeddings)
    sim = np.clip(X @ X.T, -1.0, 1.0)
    n = X.shape[0]
    accs: list[float] = []
    for i in range(n):
        si = state_ids[i]
        other_same_state = (batch_ids != batch_ids[i]) & (state_ids == si)
        if not np.any(other_same_state):
            continue
        other_mask = batch_ids != batch_ids[i]
        cand_idx = np.where(other_mask)[0]
        k_eff = min(k, cand_idx.size)
        cand_sim = sim[i, cand_idx]
        top_local = np.argpartition(-cand_sim, kth=k_eff - 1)[:k_eff]
        top_idx = cand_idx[top_local]
        accs.append(float(np.mean(state_ids[top_idx] == si)))
    return float(np.mean(accs)) if accs else 0.0


def evaluate_alignment(
    embeddings: np.ndarray,
    batch_ids: np.ndarray,
    state_ids: np.ndarray,
    rare_state_id: int = 4,
    k_mix: int = 15,
    k_acc: int = 10,
) -> dict[str, Any]:
    """Compute full suite of biological separation and batch-mixing metrics."""
    bio_sil, per_state = silhouette_score_cosine(embeddings, state_ids)
    rare_sil = per_state.get(rare_state_id, 0.0)
    mix_err = batch_mixing_error(embeddings, batch_ids, state_ids, k=k_mix)
    xbatch_acc = cross_batch_state_accuracy(embeddings, batch_ids, state_ids, k=k_acc)
    return {
        "bio_silhouette": round(bio_sil, 4),
        "rare_state_silhouette": round(rare_sil, 4),
        "batch_mixing_error": round(mix_err, 4),
        "cross_batch_state_accuracy": round(xbatch_acc, 4),
    }


def generate_synthetic_multibatch_atlas(
    seed: int = 20261225,
    n_genes: int = 120,
    batch_unique_rare: bool = False,
) -> tuple[list[np.ndarray], np.ndarray, np.ndarray, int]:
    """Generate a strictly synthetic 3-batch, 5-state single-cell count atlas.

    Includes 200 cells per batch (600 total), compositional imbalance with rare
    state S4 heavily enriched in batch 2 (or exclusive to batch 2 when
    batch_unique_rare=True), batch-specific additive ambient gene programs,
    multiplicative gene capture shifts, library-depth scaling, and Poisson noise.
    """
    rng = np.random.default_rng(seed)
    n_states = 5
    rare_state_id = 4

    # Genes 0..89: 5 biological marker modules (18 genes each) with realistic
    # overlapping co-expression and moderate signal-to-background ratio.
    # Genes 90..119: 30 technical/ambient genes.
    bio_programs = np.full((n_states, n_genes), 0.35, dtype=np.float64)
    for s in range(n_states):
        start = s * 18
        bio_programs[s, start : start + 18] = 2.6
        # Co-expressed lineage genes shared across neighboring states
        adj = ((s + 1) % n_states) * 18
        bio_programs[s, adj : adj + 6] = 1.45
        # Shared housekeeping expression across all states
        bio_programs[s, 72:82] = np.maximum(bio_programs[s, 72:82], 1.2)
    # Rare state S4 shares part of S0's lineage profile, making naive centering
    # and global z-scoring prone to blurring S4 into S0.
    bio_programs[4, 0:8] = 1.65

    # Batch-specific technical nuisance programs concentrated on ambient genes (90..119)
    # plus weak cross-talk onto 6 non-unique biological genes to stress separation.
    batch_nuisance = np.zeros((3, 2, n_genes), dtype=np.float64)
    batch_nuisance[1, 0, 90:106] = 9.5
    batch_nuisance[1, 1, 95:112] = 6.5
    batch_nuisance[1, 0, 72:78] = 2.2
    batch_nuisance[2, 0, 102:118] = 10.0
    batch_nuisance[2, 1, 90:104] = 7.0
    batch_nuisance[2, 1, 76:82] = 2.4

    # Per-batch gene capture multiplier (stronger technical distortion)
    gene_gains = [
        np.ones(n_genes, dtype=np.float64),
        rng.uniform(0.65, 1.45, size=n_genes),
        rng.uniform(0.60, 1.50, size=n_genes),
    ]
    gene_gains[1][90:106] *= 2.0
    gene_gains[2][102:118] *= 2.1

    # Compositional imbalance across batches (200 cells each)
    if batch_unique_rare:
        state_counts = [
            [56, 54, 46, 44, 0],   # B0_ref: S4 completely absent
            [54, 52, 48, 46, 0],   # B1_depth_shift: S4 completely absent
            [40, 44, 42, 44, 30],  # B2_rare_enriched: 15% batch-unique S4
        ]
    else:
        state_counts = [
            [56, 54, 44, 40, 6],   # B0_ref: rare S4 is 3%
            [52, 50, 46, 46, 6],   # B1_depth_shift: rare S4 is 3%
            [38, 42, 42, 48, 30],  # B2_rare_enriched: S4 enriched 5x (15%)
        ]

    depth_scales = [1.0, 0.60, 1.75]
    batch_counts: list[np.ndarray] = []
    batch_ids_list: list[np.ndarray] = []
    state_ids_list: list[np.ndarray] = []

    for b in range(3):
        labels_b = np.concatenate([np.full(cnt, s, dtype=np.int64) for s, cnt in enumerate(state_counts[b])])
        rng.shuffle(labels_b)
        n_b = labels_b.size
        rates = np.zeros((n_b, n_genes), dtype=np.float64)
        for i, s in enumerate(labels_b):
            cell_bio = bio_programs[s] * rng.lognormal(mean=0.0, sigma=0.22, size=n_genes)
            nuis = np.zeros(n_genes, dtype=np.float64)
            if b > 0:
                w0 = rng.uniform(0.75, 1.75)
                w1 = rng.uniform(0.45, 1.35)
                nuis = w0 * batch_nuisance[b, 0] + w1 * batch_nuisance[b, 1]
            cell_depth = depth_scales[b] * rng.lognormal(mean=0.0, sigma=0.24)
            rates[i] = np.maximum((cell_bio + nuis) * gene_gains[b] * cell_depth, 0.02)

        counts_b = rng.poisson(rates).astype(np.float64)
        batch_counts.append(counts_b)
        batch_ids_list.append(np.full(n_b, b, dtype=np.int64))
        state_ids_list.append(labels_b)

    return (
        batch_counts,
        np.concatenate(batch_ids_list),
        np.concatenate(state_ids_list),
        rare_state_id,
    )
