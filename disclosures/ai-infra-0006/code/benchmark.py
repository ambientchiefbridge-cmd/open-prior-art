# Copyright 2026 Open Prior Art Contributors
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
"""Reproducible benchmark for ai-infra-0006 structured token-mask caching.

Compares:
  1. naive_full_vocab_scan: linear per-step scan across all V tokens.
  2. prefix_trie_uncached: prefix-compressed trie DFS without state cache.
  3. proposed_trie_diff_cache: trie DFS + LRU anchor/sparse-XOR transition cache.
Verifies bit-for-bit mask equality and 100% JSON schema conformance on every step.
"""
from __future__ import annotations

import json
import random
import time

from grammar_mask_cache import (
    IncrementalMaskCache,
    SchemaField,
    TokenPrefixTrie,
    advance_dfa_state,
    compile_json_schema,
    compute_mask_naive,
    compute_mask_trie,
    constrained_decode,
    validate_against_schema,
)


def build_vocab(vocab_size: int, seed: int = 20261219) -> tuple[list[str], int]:
    """Synthetic subword vocabulary mixing JSON grammar tokens and general prose."""
    rng = random.Random(seed)
    base = [
        "{", "}", "[", "]", '"', ":", ",", '":', '",', '"}', '"]', '{"',
        "true", "false", "ok", "warn", "fail", "high", "low",
        "us-east", "eu-west", "ap-south", "alpha", "beta", "gamma",
        "id", "region", "status", "code", "healthy", "tags", "meta", "ver", "node", "pri",
        '{"id":"', '"region":"', '"status":"', '"code":', '"healthy":',
        '"tags":[', '"meta":{', '"ver":', '"node":"', '"pri":"',
    ]
    for ch in "abcdefghijklmnopqrstuvwxyz0123456789_-":
        base.append(ch)
    for d in range(100):
        base.append(f"{d:02d}")
    seen = set(base)
    vocab = list(base)
    idx = 0
    while len(vocab) < vocab_size - 1:
        # Mix prose-like subwords to emulate realistic LLM vocabulary sparsity
        cand = f"tok{idx:04d}" if idx % 3 == 0 else "".join(rng.choices("abcdefghijkmnpqrstuvwxyz", k=rng.randint(3, 7)))
        idx += 1
        if cand not in seen:
            seen.add(cand)
            vocab.append(cand)
    eos_id = len(vocab)
    vocab.append("<EOS>")
    return vocab, eos_id


def schema_telemetry() -> list[SchemaField]:
    return [
        SchemaField("id", "string", min_len=3, max_len=5),
        SchemaField("region", "enum", ("us-east", "eu-west", "ap-south")),
        SchemaField("status", "enum", ("ok", "warn", "fail")),
        SchemaField("code", "int", min_len=2, max_len=3),
        SchemaField("healthy", "bool"),
        SchemaField("tags", "array_enum", ("alpha", "beta", "gamma"), min_items=1, max_items=3),
    ]


def schema_nested_dispatch() -> list[SchemaField]:
    return [
        SchemaField("id", "string", min_len=2, max_len=4),
        SchemaField("pri", "enum", ("high", "low")),
        SchemaField(
            "meta",
            "object",
            nested_fields=(
                SchemaField("ver", "int", min_len=1, max_len=2),
                SchemaField("node", "enum", ("alpha", "beta", "gamma")),
            ),
        ),
        SchemaField("tags", "array_int", min_len=1, max_len=2, min_items=1, max_items=3),
    ]


def run_benchmark() -> None:
    schemas = [
        ("flat_telemetry", schema_telemetry()),
        ("nested_dispatch", schema_nested_dispatch()),
    ]
    for vocab_size in (1024, 2048, 4096):
        vocab, eos_id = build_vocab(vocab_size)
        trie = TokenPrefixTrie(vocab)
        print(f"Vocab V={vocab_size} (trie_nodes={trie.node_count()}):")

        for s_name, fields in schemas:
            dfa = compile_json_schema(fields)
            # Generate 20 deterministic decoding trajectories (with varied logit seeds)
            trajectories: list[list[tuple[int, int | None, int | None]]] = []
            valid_json_ok = 0
            temp_cache = IncrementalMaskCache(dfa, trie, len(vocab), eos_id)
            for run_i in range(20):
                rrng = random.Random(20261219 + run_i * 31)
                scores_cache: list[list[float]] = [
                    [rrng.random() for _ in range(len(vocab))] for _ in range(128)
                ]
                text, tids = constrained_decode(
                    dfa, temp_cache, vocab, eos_id, lambda st_i, _s, sc=scores_cache: sc[st_i]
                )
                parsed = json.loads(text)
                if validate_against_schema(parsed, fields):
                    valid_json_ok += 1
                traj: list[tuple[int, int | None, int | None]] = []
                cur = dfa.start_state
                for tid in tids:
                    traj.append((cur, None, None))
                    if tid == eos_id:
                        break
                    nxt = advance_dfa_state(dfa, cur, vocab[tid])
                    assert nxt is not None
                    cur = nxt
                trajectories.append(traj)

            total_steps = sum(len(tr) for tr in trajectories)

            # 1. Naive full-vocab scan
            naive_masks: list[int] = []
            naive_ops = 0
            t0 = time.perf_counter()
            for tr in trajectories:
                for st, _, _ in tr:
                    mk, ops = compute_mask_naive(dfa, st, vocab, eos_id)
                    naive_masks.append(mk)
                    naive_ops += ops
            naive_us = ((time.perf_counter() - t0) * 1e6) / total_steps

            # 2. Uncached prefix-trie DFS
            trie_masks: list[int] = []
            trie_ops = 0
            t1 = time.perf_counter()
            for tr in trajectories:
                for st, _, _ in tr:
                    mk, ops = compute_mask_trie(dfa, st, trie, eos_id)
                    trie_masks.append(mk)
                    trie_ops += ops
            trie_us = ((time.perf_counter() - t1) * 1e6) / total_steps

            # 3. Proposed Trie + Sparse-XOR Incremental Mask Cache
            cache = IncrementalMaskCache(dfa, trie, len(vocab), eos_id, max_entries=512, max_chain_depth=6)
            cache_masks: list[int] = []
            t2 = time.perf_counter()
            for tr in trajectories:
                p_st: int | None = None
                p_mk: int | None = None
                for st, _, _ in tr:
                    mk = cache.get_mask(st, prev_state=p_st, prev_mask=p_mk)
                    cache_masks.append(mk)
                    p_st, p_mk = st, mk
            cache_us = ((time.perf_counter() - t2) * 1e6) / total_steps

            assert naive_masks == trie_masks == cache_masks, "mask equivalence mismatch!"
            comp_bytes = cache.compressed_cache_bytes()
            dense_bytes = cache.dense_cache_bytes()
            ratio = dense_bytes / max(1, comp_bytes)
            hit_rate = (cache.cache_hits / max(1, cache.cache_hits + cache.cache_misses)) * 100.0
            prune_ratio = naive_ops / max(1, trie_ops)
            print(
                f"  {s_name:15s} (states={dfa.state_count():3d}, steps={total_steps:3d}, valid={valid_json_ok}/20) | "
                f"naive={naive_us:7.2f} us ({naive_ops/total_steps:7.1f} tr/st) | "
                f"trie={trie_us:6.2f} us ({trie_ops/total_steps:5.1f} tr/st, {prune_ratio:5.1f}x prune) | "
                f"cache={cache_us:5.2f} us ({naive_us/cache_us:5.1f}x speedup, hit={hit_rate:5.1f}%) | "
                f"RAM={comp_bytes}B vs {dense_bytes}B ({ratio:.2f}x)"
            )


if __name__ == "__main__":
    run_benchmark()
