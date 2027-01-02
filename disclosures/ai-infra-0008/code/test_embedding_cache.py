# Copyright 2027 Open Prior Art Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Deterministic unittest suite for ai-infra-0008."""
from __future__ import annotations

import unittest

from benchmark import run_benchmark
from embedding_cache import (
    CacheConfig,
    EpochRegistry,
    EpochSimHashEmbeddingCache,
    SyntheticDenseEncoder,
    canonicalize_text,
    dense_cosine,
)


class TestEmbeddingCache(unittest.TestCase):
    def test_canonical_normalization_and_exact_hits(self) -> None:
        cfg = CacheConfig(audit_rate=0.0)
        reg = EpochRegistry("embed-v1")
        cache = EpochSimHashEmbeddingCache(cfg, reg)
        enc = SyntheticDenseEncoder(dim=cfg.dim)

        variants = [
            "Distributed consensus quorum leader election",
            "  DISTRIBUTED   CONSENSUS QUORUM — LEADER ELECTION!  ",
            "\u201cdistributed\u201d consensus\u200b quorum\t\nleader-election?",
            "Ｄｉｓｔｒｉｂｕｔｅｄ consensus quorum leader election.",
        ]
        canon_set = {canonicalize_text(v) for v in variants}
        self.assertEqual(len(canon_set), 1)

        first = cache.query("tenant-a", variants[0], 0.0, enc.encode)
        self.assertEqual(first.hit_kind, "miss")
        for idx, text in enumerate(variants[1:], start=1):
            res = cache.query("tenant-a", text, float(idx), enc.encode)
            self.assertEqual(res.hit_kind, "exact")
            self.assertEqual(res.embedding, first.embedding)
        self.assertEqual(enc.call_count, 1)

    def test_simhash_bucketing_and_verified_cosine_error_bound(self) -> None:
        cfg = CacheConfig(max_cosine_error=0.14, min_feature_cosine=0.72, audit_rate=0.0)
        reg = EpochRegistry("embed-v1")
        cache = EpochSimHashEmbeddingCache(cfg, reg)
        enc = SyntheticDenseEncoder(dim=cfg.dim)

        base = "postgresql partial index vacuum bloat mitigation strategy"
        near_dup = "postgresql partial index vacuum bloat mitigation strategies"
        confuser = "postgresql partial index vacuum billing invoice export"

        r0 = cache.query("tenant-a", base, 0.0, enc.encode)
        r_near = cache.query("tenant-a", near_dup, 1.0, enc.encode)
        r_conf = cache.query("tenant-a", confuser, 2.0, enc.encode)

        self.assertEqual(r0.hit_kind, "miss")
        self.assertEqual(r_near.hit_kind, "semantic")
        true_near = enc.encode(canonicalize_text(near_dup), "embed-v1", 1, count_call=False)
        err = 1.0 - dense_cosine(true_near, r_near.embedding)
        self.assertLessEqual(err, cfg.max_cosine_error)
        self.assertEqual(r_conf.hit_kind, "miss")

    def test_epoch_rollover_immediate_and_grace_window_invalidation(self) -> None:
        cfg = CacheConfig(audit_rate=0.0)
        reg = EpochRegistry("embed-v1")
        cache = EpochSimHashEmbeddingCache(cfg, reg)
        enc = SyntheticDenseEncoder(dim=cfg.dim)

        q = "vector database hnsw recall latency tradeoff quantization"
        r1 = cache.query("tenant-a", q, 0.0, enc.encode)
        self.assertEqual(r1.served_epoch, 1)

        # Immediate invalidation (grace_window_s=0.0).
        reg.advance_epoch("tenant-a", "embed-v2", now_s=10.0, grace_window_s=0.0)
        r2 = cache.query("tenant-a", q, 10.0, enc.encode)
        self.assertEqual(r2.hit_kind, "miss")
        self.assertEqual(r2.served_epoch, 2)
        self.assertEqual(r2.served_model_id, "embed-v2")
        self.assertLess(abs(dense_cosine(r1.embedding, r2.embedding)), 0.35)
        swept = cache.sweep_stale_epochs(10.0)
        self.assertEqual(swept, 1)

        # Grace-bounded rolling migration (grace_window_s=30.0).
        reg.advance_epoch("tenant-a", "embed-v3", now_s=20.0, grace_window_s=30.0)
        r_grace = cache.query("tenant-a", q, 35.0, enc.encode, requested_epoch=2)
        self.assertEqual(r_grace.hit_kind, "exact")
        self.assertTrue(r_grace.grace_hit)
        self.assertEqual(r_grace.served_epoch, 2)
        self.assertEqual(cache.sweep_stale_epochs(35.0), 0)

        # After grace window expires, old epoch is rejected and swept.
        r_post = cache.query("tenant-a", q, 50.0, enc.encode, requested_epoch=2)
        self.assertEqual(r_post.hit_kind, "miss")
        self.assertFalse(r_post.grace_hit)
        self.assertEqual(r_post.served_epoch, 3)
        self.assertEqual(cache.sweep_stale_epochs(50.0), 1)

    def test_strict_multi_tenant_isolation_and_noisy_neighbor_quota(self) -> None:
        cfg = CacheConfig(max_entries_per_tenant=10, max_total_entries=24, audit_rate=0.0)
        reg = EpochRegistry("embed-v1")
        cache = EpochSimHashEmbeddingCache(cfg, reg)
        enc = SyntheticDenseEncoder(dim=cfg.dim)

        shared_q = "tls certificate rotation zero downtime mutual authentication"
        ra = cache.query("tenant-a", shared_q, 0.0, enc.encode)
        rb = cache.query("tenant-b", shared_q, 1.0, enc.encode)
        self.assertEqual(ra.hit_kind, "miss")
        self.assertEqual(rb.hit_kind, "miss")
        self.assertEqual(rb.served_tenant_id, "tenant-b")

        # Seed tenant-a with 4 distinct hot keys.
        for i in range(4):
            cache.query("tenant-a", f"alpha critical query key {i}", float(i + 2), enc.encode)
        self.assertEqual(cache.tenant_entry_count("tenant-a"), 5)

        # Flood noisy tenant-c with 60 unique queries; tenant-a and tenant-b keep entries.
        for i in range(60):
            cache.query("tenant-c", f"noisy burst payload {i} shard {i * 7}", float(i + 10), enc.encode)
        self.assertLessEqual(cache.tenant_entry_count("tenant-c"), cfg.max_entries_per_tenant)
        self.assertLessEqual(cache.total_entries(), cfg.max_total_entries)
        self.assertEqual(cache.tenant_entry_count("tenant-a"), 5)

        # Verify tenant-a's cached query still hits cleanly.
        ra_again = cache.query("tenant-a", shared_q, 100.0, enc.encode)
        self.assertEqual(ra_again.hit_kind, "exact")
        self.assertEqual(ra_again.served_tenant_id, "tenant-a")

    def test_online_lipschitz_calibration_tightens_admission_threshold(self) -> None:
        cfg = CacheConfig(lipschitz_init=1.0, safety_margin=1.1, max_cosine_error=0.14, min_feature_cosine=0.72)
        reg = EpochRegistry("embed-v1")
        cache = EpochSimHashEmbeddingCache(cfg, reg)
        enc = SyntheticDenseEncoder(dim=cfg.dim)

        q1 = "streaming windowed aggregation out of order watermark"
        r1 = cache.query("tenant-a", q1, 0.0, enc.encode)
        before_lip = cache.lipschitz_estimate("tenant-a", "embed-v1", 1)

        # Inject orthogonal observed vector mimicking sudden distribution drift.
        orth = tuple(-v for v in r1.embedding)
        after_lip = cache.observe_calibration("tenant-a", "embed-v1", 1, orth, r1.embedding, feat_cos=0.80)
        self.assertGreater(after_lip, before_lip)

        # Tightened threshold should reject a formerly borderline semantic match.
        near_q = "streaming windowed aggregation out of order watermarks"
        res_after = cache.query("tenant-a", near_q, 2.0, enc.encode)
        self.assertEqual(res_after.hit_kind, "miss")

    def test_benchmark_comparison_and_config_validation(self) -> None:
        summary = run_benchmark(num_queries=1_000, seed=20270102)
        by_pol = {r["policy"]: r for r in summary["results"]}
        ours = by_pol["epoch_simhash_cache"]
        scoped_exact = by_pol["scoped_exact_lru"]
        global_exact = by_pol["global_exact_lru"]
        naive = by_pol["naive_lsh_cache"]

        self.assertEqual(ours["stale_epoch_hits"], 0)
        self.assertEqual(ours["cross_tenant_leaks"], 0)
        self.assertEqual(scoped_exact["stale_epoch_hits"], 0)
        self.assertEqual(scoped_exact["cross_tenant_leaks"], 0)
        self.assertGreater(global_exact["stale_epoch_hits"], 0)
        self.assertGreater(global_exact["cross_tenant_leaks"], 0)
        self.assertGreater(naive["stale_epoch_hits"], 0)
        self.assertGreater(naive["cross_tenant_leaks"], 0)
        self.assertGreater(ours["hit_rate_pct"], scoped_exact["hit_rate_pct"])
        self.assertGreater(ours["speedup_vs_no_cache"], scoped_exact["speedup_vs_no_cache"])
        self.assertLessEqual(ours["max_cosine_error"], summary["max_cosine_error_bound"])
        self.assertLess(ours["max_cosine_error"], naive["max_cosine_error"])

        with self.assertRaises(ValueError):
            CacheConfig(dim=8)
        with self.assertRaises(ValueError):
            CacheConfig(num_bands=6)
        with self.assertRaises(ValueError):
            CacheConfig(max_cosine_error=1.2)
        with self.assertRaises(ValueError):
            CacheConfig(max_entries_per_tenant=100, max_total_entries=50)
        with self.assertRaises(ValueError):
            CacheConfig(safety_margin=0.9)


if __name__ == "__main__":
    unittest.main()
