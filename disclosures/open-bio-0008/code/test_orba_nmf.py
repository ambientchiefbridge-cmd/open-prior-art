# Copyright 2026 ambientchiefbridge-cmd (Open Prior Art Archive)
# SPDX-License-Identifier: Apache-2.0
"""Deterministic unit tests for ORBA-NMF multi-batch expression alignment."""
from __future__ import annotations

import unittest

import numpy as np

from orba_nmf import (
    ORBANMFAligner,
    ORBANMFConfig,
    evaluate_alignment,
    generate_synthetic_multibatch_atlas,
    run_batch_center_svd,
    run_global_zscore_svd,
    run_unaligned_nmf,
)


class TestORBANMF(unittest.TestCase):
    def test_determinism_and_strict_non_negativity(self) -> None:
        batches, _, _, _ = generate_synthetic_multibatch_atlas(seed=20261225)
        cfg = ORBANMFConfig(k_bio=6, k_batch=2, max_iter=50, anchor_refresh_iter=15)
        r1 = ORBANMFAligner(cfg).fit_transform(batches)
        r2 = ORBANMFAligner(cfg).fit_transform(batches)

        self.assertTrue(np.allclose(r1.embeddings, r2.embeddings, atol=1e-12))
        self.assertTrue(np.allclose(r1.h_bio, r2.h_bio, atol=1e-12))
        self.assertTrue(np.all(np.isfinite(r1.h_bio)) and np.all(r1.h_bio >= 0.0))
        for wb in r1.w_bio_list:
            self.assertTrue(np.all(np.isfinite(wb)) and np.all(wb >= 0.0))
        for wn in r1.w_batch_list:
            self.assertTrue(np.all(np.isfinite(wn)) and np.all(wn >= 0.0))
        for hn in r1.h_batch_list:
            self.assertTrue(np.all(np.isfinite(hn)) and np.all(hn >= 0.0))

    def test_outperforms_unaligned_nmf_and_global_zscore_on_all_metrics(self) -> None:
        batches, batch_ids, state_ids, rare_id = generate_synthetic_multibatch_atlas(seed=20261225)
        cfg = ORBANMFConfig(k_bio=6, k_batch=2, max_iter=80, anchor_refresh_iter=25)

        emb_un = run_unaligned_nmf(batches, k_bio=cfg.k_bio, max_iter=cfg.max_iter, target_sum=cfg.target_sum)
        emb_gz = run_global_zscore_svd(batches, k_bio=cfg.k_bio, target_sum=cfg.target_sum)
        emb_bc = run_batch_center_svd(batches, k_bio=cfg.k_bio, target_sum=cfg.target_sum)
        res = ORBANMFAligner(cfg).fit_transform(batches)

        m_un = evaluate_alignment(emb_un, batch_ids, state_ids, rare_state_id=rare_id)
        m_gz = evaluate_alignment(emb_gz, batch_ids, state_ids, rare_state_id=rare_id)
        m_bc = evaluate_alignment(emb_bc, batch_ids, state_ids, rare_state_id=rare_id)
        m_orba = evaluate_alignment(res.embeddings, batch_ids, state_ids, rare_state_id=rare_id)

        self.assertGreater(m_orba["bio_silhouette"], m_un["bio_silhouette"])
        self.assertGreater(m_orba["bio_silhouette"], m_gz["bio_silhouette"])
        self.assertGreater(m_orba["rare_state_silhouette"], m_un["rare_state_silhouette"])
        self.assertGreater(m_orba["rare_state_silhouette"], m_gz["rare_state_silhouette"])
        self.assertGreater(m_orba["rare_state_silhouette"], m_bc["rare_state_silhouette"])
        self.assertLess(m_orba["batch_mixing_error"], m_un["batch_mixing_error"])
        self.assertLess(m_orba["batch_mixing_error"], m_gz["batch_mixing_error"])
        self.assertGreater(m_orba["cross_batch_state_accuracy"], m_un["cross_batch_state_accuracy"])
        self.assertGreater(m_orba["cross_batch_state_accuracy"], m_gz["cross_batch_state_accuracy"])

    def test_preserves_batch_unique_rare_state_without_false_anchoring(self) -> None:
        batches, batch_ids, state_ids, rare_id = generate_synthetic_multibatch_atlas(
            seed=20261226,
            batch_unique_rare=True,
        )
        cfg = ORBANMFConfig(k_bio=6, k_batch=2, max_iter=80, anchor_refresh_iter=25)
        res = ORBANMFAligner(cfg).fit_transform(batches)
        m_orba = evaluate_alignment(res.embeddings, batch_ids, state_ids, rare_state_id=rare_id)
        m_gz = evaluate_alignment(
            run_global_zscore_svd(batches, k_bio=cfg.k_bio, target_sum=cfg.target_sum),
            batch_ids,
            state_ids,
            rare_state_id=rare_id,
        )
        b2_rare = state_ids[batch_ids == 2] == rare_id
        false_anchor_rate = float(res.anchor_masks[2][b2_rare].mean())
        self.assertEqual(false_anchor_rate, 0.0)
        self.assertGreater(m_orba["bio_silhouette"], m_gz["bio_silhouette"])
        self.assertGreater(m_orba["rare_state_silhouette"], 0.90)
        self.assertGreater(m_orba["rare_state_silhouette"], m_gz["rare_state_silhouette"])
        self.assertLess(m_orba["batch_mixing_error"], m_gz["batch_mixing_error"])

    def test_cross_orthogonality_penalty_reduces_subspace_overlap(self) -> None:
        batches, _, _, _ = generate_synthetic_multibatch_atlas(seed=20261225)
        res_no_orth = ORBANMFAligner(
            ORBANMFConfig(k_bio=6, k_batch=2, max_iter=60, anchor_refresh_iter=20, lambda_cross_orth=0.0)
        ).fit_transform(batches)
        res_orth = ORBANMFAligner(
            ORBANMFConfig(k_bio=6, k_batch=2, max_iter=60, anchor_refresh_iter=20, lambda_cross_orth=3.0)
        ).fit_transform(batches)
        self.assertLess(res_orth.orthogonality_overlap, res_no_orth.orthogonality_overlap)

    def test_single_batch_and_silent_zero_genes(self) -> None:
        batches, _, _, _ = generate_synthetic_multibatch_atlas(seed=7)
        b0 = batches[0].copy()
        b0[:, 5] = 0.0
        b0[:, 17] = 0.0
        b0[0, :] = 0.0  # empty synthetic cell droplet edge case
        res = ORBANMFAligner(ORBANMFConfig(k_bio=5, k_batch=2, max_iter=25, anchor_refresh_iter=10)).fit_transform([b0])
        self.assertEqual(res.embeddings.shape, (b0.shape[0], 5))
        self.assertTrue(np.all(np.isfinite(res.embeddings)))
        self.assertEqual(res.orthogonality_overlap, 0.0)

    def test_parameter_and_input_validation(self) -> None:
        with self.assertRaises(ValueError):
            ORBANMFConfig(k_bio=1)
        with self.assertRaises(ValueError):
            ORBANMFConfig(min_anchor_cosine=1.5)
        with self.assertRaises(ValueError):
            ORBANMFConfig(lambda_cross_orth=-1.0)
        with self.assertRaises(ValueError):
            ORBANMFAligner().fit_transform([])
        with self.assertRaises(ValueError):
            ORBANMFAligner(ORBANMFConfig(ref_batch=2)).fit_transform([np.ones((4, 6)), np.ones((4, 6))])
        with self.assertRaises(ValueError):
            ORBANMFAligner().fit_transform([np.ones((4, 6)), np.ones((4, 8))])
        with self.assertRaises(ValueError):
            bad = np.ones((4, 6))
            bad[0, 0] = -1.0
            ORBANMFAligner().fit_transform([bad, np.ones((4, 6))])


if __name__ == "__main__":
    unittest.main()
