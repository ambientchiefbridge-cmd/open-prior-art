# Copyright 2026 ambientchiefbridge-cmd
# Licensed under the Apache License, Version 2.0 (see repository LICENSE).
"""Deterministic multi-turn agent KV-cache eviction benchmark (seed=20261207).

Compares four paged KV-cache managers (LRUKVCache, StreamingSinkKVCache,
HeavyHitterKVCache, and SalienceStratifiedKVCache) across 12 multi-turn sessions
of 1,536 tokens (96 pages) under tight 32-page (33.3%) and 24-page (25.0%) budgets.
"""
from __future__ import annotations

import json
import math
import time
from typing import Any

import numpy as np

from kv_eviction import (
    HeavyHitterKVCache,
    LRUKVCache,
    SalienceStratifiedKVCache,
    StreamingSinkKVCache,
)


def _unit_vec(rng: np.random.Generator, d_k: int) -> np.ndarray:
    v = rng.normal(0.0, 1.0, size=d_k).astype(np.float32)
    n = float(np.linalg.norm(v))
    return v / max(1e-8, n)


def generate_session(
    rng: np.random.Generator,
    n_tokens: int = 1536,
    d_k: int = 32,
) -> dict[str, Any]:
    """Build a synthetic 1,536-token agent session with open schemas, 16 sparse
    entity anchors across distinct pages, noisy middle turns, and exact queries.
    """
    keys = np.zeros((n_tokens, d_k), dtype=np.float32)
    values = np.zeros((n_tokens, d_k), dtype=np.float32)
    step_queries = np.zeros((n_tokens, d_k), dtype=np.float32)
    tokens = ["tok"] * n_tokens
    explicit_entities: list[str | None] = [None] * n_tokens
    schema_markers = [False] * n_tokens

    schema_dir = _unit_vec(rng, d_k)
    n_entities = 14
    entity_dirs = [_unit_vec(rng, d_k) for _ in range(n_entities)]
    filler_hot_dir = _unit_vec(rng, d_k)

    # 1. System sink (0..15)
    for pos in range(16):
        tokens[pos] = f"SYS_{pos}"
        keys[pos] = 2.0 * _unit_vec(rng, d_k)
        values[pos] = _unit_vec(rng, d_k)

    # 2. Open outer JSON schema + nested closed sub-block (16..95)
    open_delim_positions: list[int] = []
    tokens[16] = "{"
    open_delim_positions.append(16)
    tokens[20] = "SCHEMA_KEY"
    schema_markers[20] = True
    open_delim_positions.append(20)
    tokens[34] = "["
    open_delim_positions.append(34)

    # Closed temporary sub-block (40..60)
    tokens[40] = "{"
    tokens[45] = "SCHEMA_KEY"
    schema_markers[45] = True
    tokens[60] = "}"

    tokens[72] = "{"
    open_delim_positions.append(72)
    tokens[80] = "SCHEMA_KEY"
    schema_markers[80] = True
    open_delim_positions.append(80)

    for pos in range(16, 96):
        if pos in open_delim_positions:
            keys[pos] = 8.5 * schema_dir + 0.15 * _unit_vec(rng, d_k)
            values[pos] = 1.6 * schema_dir + 0.05 * _unit_vec(rng, d_k)
        else:
            keys[pos] = 0.8 * _unit_vec(rng, d_k)
            values[pos] = 0.4 * _unit_vec(rng, d_k)

    # 3. 14 sparse entity anchors spaced across 14 distinct pages (100..516)
    entity_positions: list[int] = []
    for e_idx in range(n_entities):
        pos = 100 + e_idx * 32
        entity_positions.append(pos)
        tokens[pos] = f"ENT_{e_idx}"
        explicit_entities[pos] = f"ENT_{e_idx}"
        keys[pos] = 8.8 * entity_dirs[e_idx] + 0.15 * _unit_vec(rng, d_k)
        values[pos] = 1.8 * entity_dirs[e_idx] + 0.05 * _unit_vec(rng, d_k)

    # 4. Long noisy tool-output body (96..1535 except entity slots)
    occupied = set(range(16)) | set(open_delim_positions) | {40, 45, 60} | set(entity_positions)
    for pos in range(96, n_tokens):
        if pos in occupied:
            continue
        if 600 <= pos < 1400 and (pos % 7 == 0):
            keys[pos] = 4.2 * filler_hot_dir + 0.2 * _unit_vec(rng, d_k)
            values[pos] = 0.6 * filler_hot_dir + 0.3 * _unit_vec(rng, d_k)
        else:
            keys[pos] = 0.8 * _unit_vec(rng, d_k)
            values[pos] = 0.3 * _unit_vec(rng, d_k)

    # Step queries: middle turns focus on filler_hot_dir so decayed attention on early anchors decays
    for pos in range(n_tokens):
        if pos < 100:
            step_queries[pos] = 2.0 * schema_dir + _unit_vec(rng, d_k)
        elif pos < 560:
            e_idx = min(n_entities - 1, (pos - 100) // 32)
            step_queries[pos] = 2.5 * entity_dirs[e_idx] + 0.3 * _unit_vec(rng, d_k)
        elif pos < 1456:
            step_queries[pos] = 4.5 * filler_hot_dir + 0.25 * _unit_vec(rng, d_k)
        else:
            step_queries[pos] = 1.5 * _unit_vec(rng, d_k)

    eval_queries: list[np.ndarray] = []
    for _ in range(4):
        eval_queries.append((8.5 * schema_dir + 0.15 * _unit_vec(rng, d_k)).astype(np.float32))
    for e_idx in range(n_entities):
        eval_queries.append((8.8 * entity_dirs[e_idx] + 0.15 * _unit_vec(rng, d_k)).astype(np.float32))

    gt_outputs: list[np.ndarray] = []
    scale = math.sqrt(d_k)
    for q in eval_queries:
        logits = (keys @ q) / scale
        logits -= float(np.max(logits))
        probs = np.exp(logits)
        probs /= float(np.sum(probs))
        gt_outputs.append((probs @ values).astype(np.float32))

    return {
        "keys": keys,
        "values": values,
        "step_queries": step_queries,
        "tokens": tokens,
        "explicit_entities": explicit_entities,
        "schema_markers": schema_markers,
        "open_delim_positions": set(open_delim_positions),
        "entity_positions": set(entity_positions),
        "eval_queries": eval_queries,
        "gt_outputs": gt_outputs,
    }


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-9 or nb < 1e-9:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def run_benchmark(seed: int = 20261207, n_sessions: int = 12) -> dict[str, Any]:
    t0_all = time.perf_counter()
    rng = np.random.default_rng(seed)
    sessions = [generate_session(rng, n_tokens=1536, d_k=32) for _ in range(n_sessions)]

    configs = (
        ("lru_page", LRUKVCache, {}),
        ("streaming_sink", StreamingSinkKVCache, {}),
        ("heavy_hitter_h2o", HeavyHitterKVCache, {}),
        (
            "salience_stratified_pinned",
            SalienceStratifiedKVCache,
            {
                "compact_threshold": 4,
                "max_pinned_ratio": 0.75,
                "beta_recency": 0.05,
                "body_reserve_ratio": 0.25,
            },
        ),
    )

    budgets_out: dict[str, list[dict[str, Any]]] = {}
    for max_pages in (32, 24):
        rows: list[dict[str, Any]] = []
        for mode_name, cls, extra_kw in configs:
            delim_ret: list[float] = []
            entity_rec: list[float] = []
            cos_sims: list[float] = []
            l1_errs: list[float] = []
            peak_pages = 0
            total_compactions = 0
            total_evictions = 0
            total_steps = 0
            t0_mode = time.perf_counter()

            for sess in sessions:
                cache = cls(
                    max_pages=max_pages,
                    page_size=16,
                    d_k=32,
                    sink_tokens=16,
                    recent_window=64,
                    gamma=0.96,
                    **extra_kw,
                )
                keys = sess["keys"]
                values = sess["values"]
                queries = sess["step_queries"]
                tokens = sess["tokens"]
                ents = sess["explicit_entities"]
                smarks = sess["schema_markers"]

                for pos in range(len(tokens)):
                    cache.append_step(
                        pos=pos,
                        k_vec=keys[pos],
                        v_vec=values[pos],
                        token=tokens[pos],
                        query_vec=queries[pos],
                        explicit_entity=ents[pos],
                        is_schema_marker=smarks[pos],
                    )
                    total_steps += 1

                res_pos = cache.resident_positions()
                od = sess["open_delim_positions"]
                ep = sess["entity_positions"]
                delim_ret.append(100.0 * len(res_pos & od) / len(od))
                entity_rec.append(100.0 * len(res_pos & ep) / len(ep))

                for q, gt in zip(sess["eval_queries"], sess["gt_outputs"]):
                    pred = cache.attend(q)
                    cos_sims.append(_cosine_sim(pred, gt))
                    l1_errs.append(float(np.mean(np.abs(pred - gt))))

                peak_pages = max(peak_pages, cache.peak_pages)
                total_compactions += cache.compactions
                total_evictions += cache.evictions

            elapsed_ms = (time.perf_counter() - t0_mode) * 1000.0
            rows.append(
                {
                    "mode": mode_name,
                    "max_pages": max_pages,
                    "peak_pages": peak_pages,
                    "open_delimiter_retention_pct": round(float(np.mean(delim_ret)), 2),
                    "entity_anchor_recall_pct": round(float(np.mean(entity_rec)), 2),
                    "attn_cosine_sim": round(float(np.mean(cos_sims)), 4),
                    "attn_l1_error": round(float(np.mean(l1_errs)), 4),
                    "total_compactions": total_compactions,
                    "mean_evictions_per_session": round(total_evictions / n_sessions, 1),
                    "mean_step_ms": round(elapsed_ms / max(1, total_steps), 4),
                }
            )
        budgets_out[f"budget_{max_pages}_pages"] = rows

    return {
        "seed": seed,
        "n_sessions": n_sessions,
        "tokens_per_session": 1536,
        "page_size": 16,
        "full_pages_per_session": 96,
        "wall_clock_ms": round((time.perf_counter() - t0_all) * 1000.0, 2),
        "budgets": budgets_out,
    }


if __name__ == "__main__":
    print(json.dumps(run_benchmark(), indent=2))
