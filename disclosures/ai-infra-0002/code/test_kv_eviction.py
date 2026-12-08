# Copyright 2026 ambientchiefbridge-cmd
# Licensed under the Apache License, Version 2.0 (see repository LICENSE).
"""Deterministic unittest suite for ai-infra-0002 Salience-Stratified KV-Cache
Page Eviction with Lossless Pinning of Structural Delimiters and Entity Anchors.
"""
from __future__ import annotations

import unittest

import numpy as np

from benchmark import run_benchmark
from kv_eviction import SalienceStratifiedKVCache


class TestKVEviction(unittest.TestCase):
    def test_hard_page_budget_invariant(self) -> None:
        rng = np.random.default_rng(11)
        cache = SalienceStratifiedKVCache(max_pages=32, page_size=16, d_k=16, sink_tokens=16, recent_window=64)
        for pos in range(2048):
            k = rng.normal(0.0, 1.0, size=16).astype(np.float32)
            v = rng.normal(0.0, 1.0, size=16).astype(np.float32)
            q = rng.normal(0.0, 1.0, size=16).astype(np.float32)
            tok = "{" if pos % 47 == 0 else (f"ENT_{pos % 7}" if pos % 73 == 0 else "word")
            cache.append_step(pos=pos, k_vec=k, v_vec=v, token=tok, query_vec=q)
            self.assertLessEqual(cache.used_pages(), 32)
        self.assertEqual(cache.peak_pages, 32)

    def test_lossless_pinning_of_open_delimiters_and_entities(self) -> None:
        rng = np.random.default_rng(22)
        cache = SalienceStratifiedKVCache(max_pages=20, page_size=16, d_k=16, sink_tokens=16, recent_window=32)

        open_delims = {18, 22, 37}
        entity_slots = {52, 84, 116}
        for pos in range(1100):
            k = rng.normal(0.0, 1.0, size=16).astype(np.float32)
            v = rng.normal(0.0, 1.0, size=16).astype(np.float32)
            tok = "tok"
            ent = None
            is_schema = False
            if pos == 18:
                tok = "{"
            elif pos == 22:
                tok = "SCHEMA_KEY"
                is_schema = True
            elif pos == 37:
                tok = "["
            elif pos in entity_slots:
                tok = f"ENT_{pos}"
                ent = tok
            cache.append_step(pos=pos, k_vec=k, v_vec=v, token=tok, explicit_entity=ent, is_schema_marker=is_schema)

        res = cache.resident_positions()
        self.assertTrue(open_delims.issubset(res))
        self.assertTrue(entity_slots.issubset(res))
        self.assertTrue(set(range(16)).issubset(res))

    def test_sparse_anchor_compaction_reclaims_pages_losslessly(self) -> None:
        rng = np.random.default_rng(33)
        # 10 cold pages after sink each holding 2 anchors + 14 filler = 20 anchors across 10 pages.
        # Under max_pages=10 (1 sink + 10 sparse + 2 recent = 13 > 10), compaction packs all
        # 20 anchors into ceil(20/16) = 2 pages, reclaiming 8 physical pages losslessly.
        cache = SalienceStratifiedKVCache(
            max_pages=10,
            page_size=16,
            d_k=16,
            sink_tokens=16,
            recent_window=32,
            compact_threshold=4,
            body_reserve_ratio=0.25,
        )
        recorded_anchors: dict[int, tuple[np.ndarray, np.ndarray]] = {}

        for pos in range(288):
            k = rng.normal(0.0, 1.0, size=16).astype(np.float32)
            v = rng.normal(0.0, 1.0, size=16).astype(np.float32)
            tok = "filler"
            ent = None
            if 16 <= pos < 176 and (pos % 16 in (2, 9)):
                tok = f"ENT_{pos}"
                ent = tok
                recorded_anchors[pos] = (k.copy(), v.copy())
            cache.append_step(pos=pos, k_vec=k, v_vec=v, token=tok, explicit_entity=ent)

        self.assertLessEqual(cache.used_pages(), 10)
        self.assertGreaterEqual(cache.compactions, 1)

        found: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for page in cache.pages:
            k_mat = page.keys
            v_mat = page.values
            for ti, p_id in enumerate(page.pos_ids):
                if p_id in recorded_anchors:
                    found[p_id] = (k_mat[ti], v_mat[ti])
        self.assertEqual(set(found.keys()), set(recorded_anchors.keys()))
        for p_id, (orig_k, orig_v) in recorded_anchors.items():
            np.testing.assert_array_equal(found[p_id][0], orig_k)
            np.testing.assert_array_equal(found[p_id][1], orig_v)

    def test_pin_quota_overflow_graceful_demotion(self) -> None:
        rng = np.random.default_rng(44)
        cache = SalienceStratifiedKVCache(max_pages=8, page_size=16, d_k=16, sink_tokens=16, recent_window=16)

        for pos in range(320):
            k = rng.normal(0.0, 1.0, size=16).astype(np.float32)
            v = rng.normal(0.0, 1.0, size=16).astype(np.float32)
            ent = None
            if pos == 16:
                tok = "{"  # Unclosed root scope
            elif 17 <= pos < 160:
                tok = "{" if pos % 2 == 1 else "}"  # Closed scopes eligible for demotion
            else:
                tok = f"ENT_{pos}"
                ent = tok
            cache.append_step(pos=pos, k_vec=k, v_vec=v, token=tok, explicit_entity=ent)
            self.assertLessEqual(cache.used_pages(), 8)

        res = cache.resident_positions()
        self.assertGreater(cache.quota_demotions, 0)
        self.assertIn(16, res)
        self.assertTrue(set(range(16)).issubset(res))

    def test_decayed_attention_adapts_to_recency_shift(self) -> None:
        rng = np.random.default_rng(55)
        cache = SalienceStratifiedKVCache(
            max_pages=8,
            page_size=16,
            d_k=16,
            sink_tokens=16,
            recent_window=16,
            gamma=0.88,
        )
        early_dir = np.zeros(16, dtype=np.float32)
        early_dir[0] = 4.0
        late_dir = np.zeros(16, dtype=np.float32)
        late_dir[1] = 4.0

        for pos in range(200):
            v = rng.normal(0.0, 1.0, size=16).astype(np.float32)
            if 16 <= pos < 48:
                k = early_dir.copy()
            elif 64 <= pos < 96:
                k = late_dir.copy()
            else:
                k = rng.normal(0.0, 0.3, size=16).astype(np.float32)
            q = early_dir if pos < 60 else late_dir
            cache.append_step(pos=pos, k_vec=k, v_vec=v, token="body", query_vec=q)

        res = cache.resident_positions()
        late_retained = sum(1 for p in range(64, 96) if p in res)
        early_retained = sum(1 for p in range(16, 48) if p in res)
        self.assertGreater(late_retained, early_retained)

    def test_multi_turn_benchmark_dominance_and_determinism(self) -> None:
        res1 = run_benchmark(seed=20261207, n_sessions=12)
        res2 = run_benchmark(seed=20261207, n_sessions=12)

        for b_key in ("budget_32_pages", "budget_24_pages"):
            for r1, r2 in zip(res1["budgets"][b_key], res2["budgets"][b_key]):
                for field_name in (
                    "peak_pages",
                    "open_delimiter_retention_pct",
                    "entity_anchor_recall_pct",
                    "attn_cosine_sim",
                    "attn_l1_error",
                    "total_compactions",
                ):
                    self.assertEqual(r1[field_name], r2[field_name])

            by_mode = {r["mode"]: r for r in res1["budgets"][b_key]}
            prop = by_mode["salience_stratified_pinned"]
            max_p = prop["max_pages"]
            self.assertLessEqual(prop["peak_pages"], max_p)
            self.assertEqual(prop["open_delimiter_retention_pct"], 100.0)
            self.assertEqual(prop["entity_anchor_recall_pct"], 100.0)
            self.assertGreater(prop["total_compactions"], 0)
            for base_name in ("lru_page", "streaming_sink", "heavy_hitter_h2o"):
                base = by_mode[base_name]
                self.assertGreater(prop["attn_cosine_sim"], base["attn_cosine_sim"])
                self.assertLess(prop["attn_l1_error"], base["attn_l1_error"])


if __name__ == "__main__":
    unittest.main()
