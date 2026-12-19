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
"""Deterministic unit tests for ai-infra-0006 grammar-constrained token mask cache."""
from __future__ import annotations

import json
import random
import unittest

from benchmark import build_vocab, schema_nested_dispatch, schema_telemetry
from grammar_mask_cache import (
    IncrementalMaskCache,
    TokenPrefixTrie,
    advance_dfa_state,
    compile_json_schema,
    compute_mask_naive,
    compute_mask_trie,
    constrained_decode,
    validate_against_schema,
)


class TestGrammarMaskCache(unittest.TestCase):
    def setUp(self) -> None:
        self.vocab, self.eos_id = build_vocab(1024, seed=42)
        self.trie = TokenPrefixTrie(self.vocab)
        self.fields = schema_telemetry()
        self.dfa = compile_json_schema(self.fields)

    def test_prefix_trie_matches_naive_mask_bit_for_bit(self) -> None:
        for st in range(min(40, self.dfa.state_count())):
            m_naive, _ = compute_mask_naive(self.dfa, st, self.vocab, self.eos_id)
            m_trie, _ = compute_mask_trie(self.dfa, st, self.trie, self.eos_id)
            self.assertEqual(m_naive, m_trie, f"mismatch at state {st}")

    def test_incremental_xor_diff_cache_matches_naive_across_trajectory(self) -> None:
        cache = IncrementalMaskCache(self.dfa, self.trie, len(self.vocab), self.eos_id, max_entries=256)
        rng = random.Random(77)
        text, tids = constrained_decode(
            self.dfa, cache, self.vocab, self.eos_id,
            lambda _step, _st: [rng.random() for _ in range(len(self.vocab))],
        )
        self.assertTrue(validate_against_schema(json.loads(text), self.fields))

        cache2 = IncrementalMaskCache(self.dfa, self.trie, len(self.vocab), self.eos_id, max_entries=256)
        cur = self.dfa.start_state
        p_st, p_mk = None, None
        for tid in tids:
            m_cache = cache2.get_mask(cur, prev_state=p_st, prev_mask=p_mk)
            m_naive, _ = compute_mask_naive(self.dfa, cur, self.vocab, self.eos_id)
            self.assertEqual(m_cache, m_naive)
            if tid == self.eos_id:
                break
            nxt = advance_dfa_state(self.dfa, cur, self.vocab[tid])
            self.assertIsNotNone(nxt)
            p_st, p_mk, cur = cur, m_cache, nxt  # type: ignore[assignment]

    def test_constrained_decoding_enforces_schema_under_adversarial_logits(self) -> None:
        cache = IncrementalMaskCache(self.dfa, self.trie, len(self.vocab), self.eos_id)
        # Reward prose/garbage tokens at +1000.0 while valid JSON tokens score lower
        def adv_scores(_step: int, _st: int) -> list[float]:
            sc = [1000.0] * len(self.vocab)
            for idx, tok in enumerate(self.vocab):
                if any(c in tok for c in '{}"[:,]'):
                    sc[idx] = -5.0
            sc[self.eos_id] = 1000.0
            return sc

        text, _ = constrained_decode(self.dfa, cache, self.vocab, self.eos_id, adv_scores)
        parsed = json.loads(text)
        self.assertTrue(validate_against_schema(parsed, self.fields), f"invalid: {parsed}")

    def test_nested_object_and_array_schema_conformance(self) -> None:
        nfields = schema_nested_dispatch()
        ndfa = compile_json_schema(nfields)
        cache = IncrementalMaskCache(ndfa, self.trie, len(self.vocab), self.eos_id)
        rng = random.Random(101)
        for _ in range(5):
            text, _ = constrained_decode(
                ndfa, cache, self.vocab, self.eos_id,
                lambda _step, _st: [rng.random() for _ in range(len(self.vocab))],
            )
            parsed = json.loads(text)
            self.assertTrue(validate_against_schema(parsed, nfields), text)

    def test_sparse_xor_diff_compresses_cache_footprint(self) -> None:
        cache = IncrementalMaskCache(self.dfa, self.trie, len(self.vocab), self.eos_id, max_entries=512)
        rng = random.Random(55)
        for _ in range(8):
            constrained_decode(
                self.dfa, cache, self.vocab, self.eos_id,
                lambda _step, _st: [rng.random() for _ in range(len(self.vocab))],
            )
        self.assertGreater(cache.diff_entries_stored, 0)
        self.assertLess(cache.compressed_cache_bytes(), cache.dense_cache_bytes())

    def test_prefix_trie_prunes_transitions_vs_naive_scan(self) -> None:
        _, naive_ops = compute_mask_naive(self.dfa, self.dfa.start_state, self.vocab, self.eos_id)
        _, trie_ops = compute_mask_trie(self.dfa, self.dfa.start_state, self.trie, self.eos_id)
        self.assertLess(trie_ops * 10, naive_ops)

    def test_deterministic_masking_and_cache_reproducibility(self) -> None:
        c1 = IncrementalMaskCache(self.dfa, self.trie, len(self.vocab), self.eos_id)
        c2 = IncrementalMaskCache(self.dfa, self.trie, len(self.vocab), self.eos_id)
        rng1, rng2 = random.Random(1234), random.Random(1234)
        t1, ids1 = constrained_decode(
            self.dfa, c1, self.vocab, self.eos_id, lambda _s, _d: [rng1.random() for _ in range(len(self.vocab))]
        )
        t2, ids2 = constrained_decode(
            self.dfa, c2, self.vocab, self.eos_id, lambda _s, _d: [rng2.random() for _ in range(len(self.vocab))]
        )
        self.assertEqual(t1, t2)
        self.assertEqual(ids1, ids2)
        self.assertEqual(c1.compressed_cache_bytes(), c2.compressed_cache_bytes())


if __name__ == "__main__":
    unittest.main()
