# Copyright 2026 ambientchiefbridge-cmd (Open Prior Art Archive)
# SPDX-License-Identifier: Apache-2.0
"""Reproducible benchmark comparing ORBA-NMF against standard alignment baselines."""
from __future__ import annotations

import json
import time

from orba_nmf import (
    ORBANMFAligner,
    ORBANMFConfig,
    evaluate_alignment,
    generate_synthetic_multibatch_atlas,
    run_batch_center_svd,
    run_global_zscore_svd,
    run_unaligned_nmf,
)


def run_suite(batch_unique_rare: bool, seed: int = 20261225) -> dict:
    batch_counts, batch_ids, state_ids, rare_id = generate_synthetic_multibatch_atlas(
        seed=seed,
        n_genes=120,
        batch_unique_rare=batch_unique_rare,
    )
    cfg = ORBANMFConfig(k_bio=6, k_batch=2, max_iter=80, anchor_refresh_iter=25)
    rows: list[dict] = []

    t0 = time.perf_counter()
    emb_unaligned = run_unaligned_nmf(batch_counts, k_bio=cfg.k_bio, max_iter=cfg.max_iter, target_sum=cfg.target_sum)
    t_unaligned = (time.perf_counter() - t0) * 1000.0
    m = evaluate_alignment(emb_unaligned, batch_ids, state_ids, rare_state_id=rare_id)
    rows.append({"method": "unaligned_nmf", **m, "orth_overlap": None, "runtime_ms": round(t_unaligned, 2)})

    t0 = time.perf_counter()
    emb_gz = run_global_zscore_svd(batch_counts, k_bio=cfg.k_bio, target_sum=cfg.target_sum)
    t_gz = (time.perf_counter() - t0) * 1000.0
    m = evaluate_alignment(emb_gz, batch_ids, state_ids, rare_state_id=rare_id)
    rows.append({"method": "global_zscore_svd", **m, "orth_overlap": None, "runtime_ms": round(t_gz, 2)})

    t0 = time.perf_counter()
    emb_bc = run_batch_center_svd(batch_counts, k_bio=cfg.k_bio, target_sum=cfg.target_sum)
    t_bc = (time.perf_counter() - t0) * 1000.0
    m = evaluate_alignment(emb_bc, batch_ids, state_ids, rare_state_id=rare_id)
    rows.append({"method": "batch_center_svd", **m, "orth_overlap": None, "runtime_ms": round(t_bc, 2)})

    t0 = time.perf_counter()
    res = ORBANMFAligner(cfg).fit_transform(batch_counts)
    t_orba = (time.perf_counter() - t0) * 1000.0
    m = evaluate_alignment(res.embeddings, batch_ids, state_ids, rare_state_id=rare_id)
    b2_mask = batch_ids == 2
    b2_rare = state_ids[b2_mask] == rare_id
    rare_anchor_rate_b2 = float(res.anchor_masks[2][b2_rare].mean()) if b2_rare.any() else 0.0
    rows.append({
        "method": "orba_nmf",
        **m,
        "orth_overlap": round(res.orthogonality_overlap, 4),
        "recon_error": round(res.reconstruction_error, 4),
        "anchor_counts": res.anchor_counts,
        "anchored_fraction": {k: round(v, 4) for k, v in res.anchored_fraction_by_batch.items()},
        "b2_rare_anchored_rate": round(rare_anchor_rate_b2, 4),
        "runtime_ms": round(t_orba, 2),
    })

    return {
        "seed": seed,
        "batch_unique_rare": batch_unique_rare,
        "n_cells": int(batch_ids.size),
        "n_genes": int(batch_counts[0].shape[1]),
        "results": rows,
    }


def main() -> None:
    payload = {
        "primary_imbalanced_atlas": run_suite(batch_unique_rare=False, seed=20261225),
        "unique_rare_state_stress": run_suite(batch_unique_rare=True, seed=20261226),
    }
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
