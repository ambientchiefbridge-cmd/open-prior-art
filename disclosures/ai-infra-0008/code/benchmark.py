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
"""Reproducible multi-tenant embedding cache benchmark for ai-infra-0008."""
from __future__ import annotations

import json
import random
from dataclasses import dataclass

from embedding_cache import (
    CacheConfig,
    EpochRegistry,
    EpochSimHashEmbeddingCache,
    ExactLRUCache,
    NaiveLSHCache,
    SyntheticDenseEncoder,
    canonicalize_text,
    dense_cosine,
)

BASE_QUERIES: tuple[str, ...] = (
    "distributed consensus quorum leader election log replication",
    "postgresql partial index vacuum bloat mitigation strategy",
    "kubernetes pod autoscaler memory pressure eviction tuning",
    "vector database hnsw recall latency tradeoff quantization",
    "tls certificate rotation zero downtime mutual authentication",
    "streaming windowed aggregation out of order watermark slack",
    "python asyncio backpressure bounded queue worker cancellation",
    "columnar parquet predicate pushdown row group pruning statistics",
    "compiler loop tiling cache locality matrix multiplication",
    "redis cluster hash slot resharding pipeline failover",
    "graphql query depth limit rate budget execution guard",
    "object storage multipart upload checksum verification retry",
)

FORMAT_TRANSFORMS = (
    lambda s: s.upper(),
    lambda s: f"  {s.replace(' ', '  ')}!  ",
    lambda s: s.replace(" ", " \u2014 "),
    lambda s: f"\u201c{s}\u201d\u200b",
    lambda s: s.title() + "?",
)

# Subtle single-token edits that preserve core retrieval intent.
NEAR_DUP_SWAPS: dict[str, str] = {
    "strategy": "strategies",
    "tuning": "tune",
    "tradeoff": "tradeoffs",
    "retry": "retries",
    "statistics": "stats",
    "guard": "guards",
    "failover": "failovers",
    "mitigation": "mitigations",
    "cancellation": "cancel",
    "pruning": "prune",
    "quantization": "quantized",
    "replication": "replicate",
}

CONFUSER_TAILS: tuple[str, ...] = (
    "hardware fpga offload",
    "billing invoice export",
    "disaster backup snapshot",
    "compiler register spill",
    "mobile battery drain",
)


@dataclass(frozen=True)
class QueryEvent:
    idx: int
    now_s: float
    tenant_id: str
    text: str
    model_id: str
    model_epoch: int


def build_workload(num_queries: int = 4_000, seed: int = 20270102) -> list[QueryEvent]:
    """Generate deterministic multi-tenant query stream with rollover and noisy-neighbor burst."""
    rng = random.Random(seed)
    tenants = ("tenant-a", "tenant-b", "tenant-c", "tenant-d")
    rollover_idx = num_queries // 2
    events: list[QueryEvent] = []

    for idx in range(num_queries):
        now_s = float(idx)
        model_id = "embed-v1" if idx < rollover_idx else "embed-v2"
        epoch = 1 if idx < rollover_idx else 2

        # Inject a 1,000-query unique burst on tenant-d spanning 25% of the trace.
        if 900 <= idx < 1_900 and rng.random() < 0.72:
            tenant = "tenant-d"
            text = f"tenant burst ephemeral job id {idx} payload shard {idx % 97} checksum {idx * 17 % 997}"
            events.append(QueryEvent(idx, now_s, tenant, text, model_id, epoch))
            continue

        tenant = tenants[idx % 3] if rng.random() < 0.9 else "tenant-d"
        base = BASE_QUERIES[rng.randrange(len(BASE_QUERIES))]
        roll = rng.random()
        if roll < 0.30:
            text = base
        elif roll < 0.58:
            text = rng.choice(FORMAT_TRANSFORMS)(base)
        elif roll < 0.80:
            words = base.split()
            last = words[-1]
            words[-1] = NEAR_DUP_SWAPS.get(last, last)
            # Small deterministic token-level perturbation.
            if rng.random() < 0.35 and len(words) > 4:
                words.insert(0, "guide")
            text = " ".join(words)
        elif roll < 0.92:
            # Shared-prefix confuser with distinct semantic intent.
            words = base.split()[:4]
            text = " ".join(words) + " " + rng.choice(CONFUSER_TAILS)
        else:
            text = f"unique adhoc diagnostic query token {idx} region {(idx * 13) % 11}"
        events.append(QueryEvent(idx, now_s, tenant, text, model_id, epoch))
    return events


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return ordered[rank]


def _run_policy(name: str, events: list[QueryEvent], cfg: CacheConfig) -> dict:
    gt_encoder = SyntheticDenseEncoder(dim=cfg.dim)
    run_encoder = SyntheticDenseEncoder(dim=cfg.dim)
    rollover_idx = len(events) // 2

    registry = EpochRegistry(default_model_id="embed-v1")
    for tid in ("tenant-a", "tenant-b", "tenant-c", "tenant-d"):
        registry.get_or_init(tid, now_s=0.0)

    epoch_cache = EpochSimHashEmbeddingCache(cfg, registry)
    global_lru = ExactLRUCache(capacity=cfg.max_total_entries, scoped=False)
    scoped_lru = ExactLRUCache(capacity=cfg.max_total_entries, scoped=True)
    naive_lsh = NaiveLSHCache(capacity=cfg.max_total_entries, num_bands=cfg.num_bands, max_hamming_dist=16)

    exact_hits = 0
    semantic_hits = 0
    stale_hits = 0
    cross_tenant_leaks = 0
    cosine_errors: list[float] = []
    latency_ms = 0.0
    swept = 0
    rolled = False

    def encode_fn(canonical: str, model_id: str, epoch: int) -> tuple[float, ...]:
        return run_encoder.encode(canonical, model_id, epoch, count_call=True)

    for ev in events:
        if not rolled and ev.idx >= rollover_idx:
            rolled = True
            for tid in ("tenant-a", "tenant-b", "tenant-c", "tenant-d"):
                registry.advance_epoch(tid, "embed-v2", now_s=ev.now_s, grace_window_s=0.0)
            if name == "epoch_simhash_cache":
                swept += epoch_cache.sweep_stale_epochs(ev.now_s)

        if name == "no_cache":
            canonical = canonicalize_text(ev.text)
            vec = encode_fn(canonical, ev.model_id, ev.model_epoch)
            hit_kind = "miss"
            s_tenant, s_epoch = ev.tenant_id, ev.model_epoch
        elif name == "global_exact_lru":
            res = global_lru.query(ev.tenant_id, ev.text, ev.model_id, ev.model_epoch, encode_fn)
            vec, hit_kind, s_tenant, s_epoch = res.embedding, res.hit_kind, res.served_tenant_id, res.served_epoch
        elif name == "scoped_exact_lru":
            res = scoped_lru.query(ev.tenant_id, ev.text, ev.model_id, ev.model_epoch, encode_fn)
            vec, hit_kind, s_tenant, s_epoch = res.embedding, res.hit_kind, res.served_tenant_id, res.served_epoch
        elif name == "naive_lsh_cache":
            res = naive_lsh.query(ev.tenant_id, ev.text, ev.model_id, ev.model_epoch, encode_fn)
            vec, hit_kind, s_tenant, s_epoch = res.embedding, res.hit_kind, res.served_tenant_id, res.served_epoch
        elif name == "epoch_simhash_cache":
            res = epoch_cache.query(ev.tenant_id, ev.text, ev.now_s, encode_fn)
            vec, hit_kind, s_tenant, s_epoch = res.embedding, res.hit_kind, res.served_tenant_id, res.served_epoch
        else:
            raise ValueError(f"Unknown policy: {name}")

        if hit_kind == "exact":
            exact_hits += 1
            latency_ms += cfg.exact_hit_latency_ms
        elif hit_kind == "semantic":
            semantic_hits += 1
            latency_ms += cfg.semantic_hit_latency_ms
        else:
            latency_ms += cfg.encode_latency_ms

        if hit_kind != "miss":
            if s_epoch != ev.model_epoch:
                stale_hits += 1
            if s_tenant != ev.tenant_id:
                cross_tenant_leaks += 1
            truth = gt_encoder.encode(canonicalize_text(ev.text), ev.model_id, ev.model_epoch, count_call=False)
            cosine_errors.append(max(0.0, 1.0 - dense_cosine(truth, vec)))

    total = len(events)
    hits = exact_hits + semantic_hits
    base_latency = total * cfg.encode_latency_ms
    return {
        "policy": name,
        "total_queries": total,
        "hit_rate_pct": round((hits / total) * 100.0, 2),
        "exact_hits": exact_hits,
        "semantic_hits": semantic_hits,
        "encoder_calls": run_encoder.call_count,
        "mean_cosine_error": round(sum(cosine_errors) / len(cosine_errors), 4) if cosine_errors else 0.0,
        "p99_cosine_error": round(_percentile(cosine_errors, 99.0), 4),
        "max_cosine_error": round(max(cosine_errors), 4) if cosine_errors else 0.0,
        "stale_epoch_hits": stale_hits,
        "cross_tenant_leaks": cross_tenant_leaks,
        "simulated_latency_ms": round(latency_ms, 1),
        "speedup_vs_no_cache": round(base_latency / max(latency_ms, 1e-6), 3),
        "stale_entries_swept": swept,
        "audit_checks": epoch_cache.audit_checks if name == "epoch_simhash_cache" else 0,
        "calibration_updates": epoch_cache.calibration_updates if name == "epoch_simhash_cache" else 0,
    }


def run_benchmark(num_queries: int = 4_000, seed: int = 20270102) -> dict:
    cfg = CacheConfig()
    events = build_workload(num_queries=num_queries, seed=seed)
    policies = ("no_cache", "scoped_exact_lru", "global_exact_lru", "naive_lsh_cache", "epoch_simhash_cache")
    rows = [_run_policy(p, events, cfg) for p in policies]

    print(
        f"Workload: num_queries={num_queries}, seed={seed}, dim={cfg.dim}, "
        f"max_cosine_error_bound={cfg.max_cosine_error}"
    )
    print(
        f"{'Policy':<22} {'Hit(%)':>7} {'EncCall':>8} {'MeanErr':>8} {'P99Err':>7} "
        f"{'MaxErr':>7} {'Stale':>6} {'Leak':>5} {'Speedup':>8} {'Swept':>6}"
    )
    print("-" * 94)
    for r in rows:
        print(
            f"{r['policy']:<22} {r['hit_rate_pct']:>6.2f}% {r['encoder_calls']:>8} "
            f"{r['mean_cosine_error']:>8.4f} {r['p99_cosine_error']:>7.4f} "
            f"{r['max_cosine_error']:>7.4f} {r['stale_epoch_hits']:>6} "
            f"{r['cross_tenant_leaks']:>5} {r['speedup_vs_no_cache']:>7.3f}x {r['stale_entries_swept']:>6}"
        )

    summary = {
        "seed": seed,
        "num_queries": num_queries,
        "dim": cfg.dim,
        "max_cosine_error_bound": cfg.max_cosine_error,
        "results": rows,
    }
    print("\nJSON_SUMMARY=" + json.dumps(summary))
    return summary


if __name__ == "__main__":
    run_benchmark()
