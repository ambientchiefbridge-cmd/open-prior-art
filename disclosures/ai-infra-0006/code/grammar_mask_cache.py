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
"""Incremental grammar-constrained token mask cache with prefix trie compression.

Provides:
1. SchemaField & SchemaDFA: deterministic character-level finite-state compiler
   for canonical compact JSON Schemas supporting enums, bounded alphanumeric
   strings, bounded integers, booleans, homogeneous arrays, and nested objects.
2. TokenPrefixTrie: prefix-compressed vocabulary trie supporting subtree-pruned
   DFS mask generation matching brute-force vocabulary scans bit-for-bit.
3. IncrementalMaskCache: bounded-chain anchor plus sparse-XOR state-transition
   delta cache with LRU eviction and exact byte accounting.
4. constrained_decode & validate_against_schema: end-to-end logit-masking
   decoder and independent JSON schema conformance checker.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import json
import math
from typing import Callable, Sequence


@dataclass(frozen=True)
class SchemaField:
    """Typed JSON object field specification."""

    name: str
    kind: str  # "enum", "string", "int", "bool", "array_enum", "array_int", "object"
    enum_values: tuple[str, ...] = ()
    min_len: int = 1
    max_len: int = 6
    nested_fields: tuple["SchemaField", ...] = ()
    min_items: int = 1
    max_items: int = 3


class SchemaDFA:
    """Dead-state-free character-level DFA representing a strict JSON object schema."""

    def __init__(self) -> None:
        self.transitions: list[dict[str, int]] = [{}]
        self.start_state: int = 0
        self.accept_states: set[int] = set()

    def new_state(self) -> int:
        sid = len(self.transitions)
        self.transitions.append({})
        return sid

    def add_edge(self, src: int, ch: str, dst: int) -> None:
        existing = self.transitions[src].get(ch)
        if existing is not None and existing != dst:
            raise ValueError(f"non-deterministic edge at state {src} char {ch!r}: {existing} vs {dst}")
        self.transitions[src][ch] = dst

    def add_literal(self, src: int, text: str, end_state: int | None = None) -> int:
        cur = src
        for idx, ch in enumerate(text):
            nxt = self.transitions[cur].get(ch)
            is_last = idx == len(text) - 1
            if is_last and end_state is not None:
                self.add_edge(cur, ch, end_state)
                return end_state
            if nxt is None:
                nxt = self.new_state()
                self.transitions[cur][ch] = nxt
            cur = nxt
        return cur

    def add_enum_quoted(self, src: int, values: Sequence[str], end_state: int) -> None:
        q_open = self.transitions[src].get('"')
        if q_open is None:
            q_open = self.new_state()
            self.transitions[src]['"'] = q_open
        q_close = self.new_state()
        self.add_edge(q_close, '"', end_state)

        # Build deterministic trie of enum strings sharing common prefixes
        for val in sorted(set(values)):
            cur = q_open
            for idx, ch in enumerate(val):
                is_last = idx == len(val) - 1
                if is_last:
                    existing = self.transitions[cur].get(ch)
                    if existing is None:
                        self.add_edge(cur, ch, q_close)
                    else:
                        # Prefix overlap case: branch safely to preserve determinism
                        self.add_edge(existing, '"', end_state)
                else:
                    nxt = self.transitions[cur].get(ch)
                    if nxt is None or nxt == q_close:
                        nxt = self.new_state()
                        self.transitions[cur][ch] = nxt
                    cur = nxt

    def add_bounded_string(
        self,
        src: int,
        min_len: int,
        max_len: int,
        end_state: int,
        alphabet: str = "abcdefghijklmnopqrstuvwxyz0123456789_-",
    ) -> None:
        q_open = self.new_state()
        self.add_edge(src, '"', q_open)
        prev_states = [q_open]
        for pos in range(1, max_len + 1):
            nxt = self.new_state()
            for ch in alphabet:
                self.add_edge(prev_states[-1], ch, nxt)
            if pos >= min_len:
                self.add_edge(nxt, '"', end_state)
            prev_states.append(nxt)

    def add_bounded_int_with_next(
        self,
        src: int,
        min_digits: int,
        max_digits: int,
        next_char: str,
        after_next_state: int,
    ) -> None:
        """RFC 8259 non-negative integer without illegal leading zeros."""
        nonzero = "123456789"
        digits = "0123456789"
        if min_digits == 1:
            z_state = self.new_state()
            self.add_edge(src, "0", z_state)
            self.add_edge(z_state, next_char, after_next_state)
        cur = src
        for pos in range(1, max_digits + 1):
            nxt = self.new_state()
            allowed = nonzero if pos == 1 else digits
            for d in allowed:
                self.add_edge(cur, d, nxt)
            if pos >= min_digits:
                self.add_edge(nxt, next_char, after_next_state)
            cur = nxt

    def add_bool_with_next(self, src: int, next_char: str, after_next_state: int) -> None:
        t_end = self.add_literal(src, "true")
        self.add_edge(t_end, next_char, after_next_state)
        f_end = self.add_literal(src, "false")
        self.add_edge(f_end, next_char, after_next_state)

    def state_count(self) -> int:
        return len(self.transitions)


def _compile_object_into(
    dfa: SchemaDFA,
    start_state: int,
    fields: Sequence[SchemaField],
    end_state: int,
) -> None:
    cur = dfa.new_state()
    dfa.add_edge(start_state, "{", cur)
    for idx, fld in enumerate(fields):
        is_last_field = idx == len(fields) - 1
        term_ch = "}" if is_last_field else ","
        if is_last_field:
            after_term = end_state
        else:
            after_term = dfa.new_state()

        # Field prefix: `"name":`
        key_end = dfa.add_literal(cur, f'"{fld.name}":')

        if fld.kind == "enum":
            val_end = dfa.new_state()
            dfa.add_enum_quoted(key_end, fld.enum_values, val_end)
            dfa.add_edge(val_end, term_ch, after_term)
        elif fld.kind == "string":
            val_end = dfa.new_state()
            dfa.add_bounded_string(key_end, fld.min_len, fld.max_len, val_end)
            dfa.add_edge(val_end, term_ch, after_term)
        elif fld.kind == "int":
            dfa.add_bounded_int_with_next(key_end, fld.min_len, fld.max_len, term_ch, after_term)
        elif fld.kind == "bool":
            dfa.add_bool_with_next(key_end, term_ch, after_term)
        elif fld.kind == "array_enum":
            arr_open = dfa.new_state()
            dfa.add_edge(key_end, "[", arr_open)
            arr_close = dfa.new_state()
            dfa.add_edge(arr_close, term_ch, after_term)
            elem_in = arr_open
            for item_idx in range(1, fld.max_items + 1):
                elem_done = dfa.new_state()
                dfa.add_enum_quoted(elem_in, fld.enum_values, elem_done)
                if item_idx >= fld.min_items:
                    dfa.add_edge(elem_done, "]", arr_close)
                if item_idx < fld.max_items:
                    comma_st = dfa.new_state()
                    dfa.add_edge(elem_done, ",", comma_st)
                    elem_in = comma_st
        elif fld.kind == "array_int":
            arr_open = dfa.new_state()
            dfa.add_edge(key_end, "[", arr_open)
            arr_close = dfa.new_state()
            dfa.add_edge(arr_close, term_ch, after_term)
            elem_in = arr_open
            for item_idx in range(1, fld.max_items + 1):
                if item_idx == fld.max_items:
                    dfa.add_bounded_int_with_next(elem_in, fld.min_len, fld.max_len, "]", arr_close)
                else:
                    nonzero = "123456789"
                    digits = "0123456789"
                    comma_st = dfa.new_state()
                    if fld.min_len == 1:
                        z_st = dfa.new_state()
                        dfa.add_edge(elem_in, "0", z_st)
                        if item_idx >= fld.min_items:
                            dfa.add_edge(z_st, "]", arr_close)
                        dfa.add_edge(z_st, ",", comma_st)
                    dc = elem_in
                    for dpos in range(1, fld.max_len + 1):
                        dnxt = dfa.new_state()
                        allowed = nonzero if dpos == 1 else digits
                        for ch_d in allowed:
                            dfa.add_edge(dc, ch_d, dnxt)
                        if dpos >= fld.min_len:
                            if item_idx >= fld.min_items:
                                dfa.add_edge(dnxt, "]", arr_close)
                            dfa.add_edge(dnxt, ",", comma_st)
                        dc = dnxt
                    elem_in = comma_st
        elif fld.kind == "object":
            val_end = dfa.new_state()
            _compile_object_into(dfa, key_end, fld.nested_fields, val_end)
            dfa.add_edge(val_end, term_ch, after_term)
        else:
            raise ValueError(f"unsupported field kind {fld.kind!r}")
        cur = after_term


def compile_json_schema(fields: Sequence[SchemaField]) -> SchemaDFA:
    """Compile a typed JSON Schema object specification into a deterministic DFA."""
    dfa = SchemaDFA()
    accept = dfa.new_state()
    _compile_object_into(dfa, dfa.start_state, fields, accept)
    dfa.accept_states.add(accept)
    return dfa


def validate_against_schema(obj: object, fields: Sequence[SchemaField]) -> bool:
    """Independent validator verifying decoded JSON strictly satisfies SchemaField spec."""
    if not isinstance(obj, dict):
        return False
    expected_keys = [f.name for f in fields]
    if set(obj.keys()) != set(expected_keys):
        return False
    for fld in fields:
        val = obj[fld.name]
        if fld.kind == "enum":
            if not isinstance(val, str) or val not in fld.enum_values:
                return False
        elif fld.kind == "string":
            if not isinstance(val, str) or not (fld.min_len <= len(val) <= fld.max_len):
                return False
        elif fld.kind == "int":
            if isinstance(val, bool) or not isinstance(val, int):
                return False
            if not (fld.min_len <= len(str(val)) <= fld.max_len) or val < 0:
                return False
        elif fld.kind == "bool":
            if not isinstance(val, bool):
                return False
        elif fld.kind == "array_enum":
            if not isinstance(val, list) or not (fld.min_items <= len(val) <= fld.max_items):
                return False
            if not all(isinstance(x, str) and x in fld.enum_values for x in val):
                return False
        elif fld.kind == "array_int":
            if not isinstance(val, list) or not (fld.min_items <= len(val) <= fld.max_items):
                return False
            if not all((not isinstance(x, bool)) and isinstance(x, int) and x >= 0 for x in val):
                return False
        elif fld.kind == "object":
            if not validate_against_schema(val, fld.nested_fields):
                return False
    return True


class _TrieNode:
    __slots__ = ("children", "token_ids")

    def __init__(self) -> None:
        self.children: dict[str, int] = {}
        self.token_ids: list[int] = []


class TokenPrefixTrie:
    """Prefix-compressed subword vocabulary trie enabling early DFS pruning."""

    def __init__(self, vocab: Sequence[str]) -> None:
        self.nodes: list[_TrieNode] = [_TrieNode()]
        self.vocab_size = len(vocab)
        for tid, tok in enumerate(vocab):
            cur = 0
            for ch in tok:
                nxt = self.nodes[cur].children.get(ch)
                if nxt is None:
                    nxt = len(self.nodes)
                    self.nodes.append(_TrieNode())
                    self.nodes[cur].children[ch] = nxt
                cur = nxt
            self.nodes[cur].token_ids.append(tid)

    def node_count(self) -> int:
        return len(self.nodes)


def advance_dfa_state(dfa: SchemaDFA, state: int, text: str) -> int | None:
    cur = state
    transitions = dfa.transitions
    for ch in text:
        nxt = transitions[cur].get(ch)
        if nxt is None:
            return None
        cur = nxt
    return cur


def compute_mask_naive(
    dfa: SchemaDFA,
    state: int,
    vocab: Sequence[str],
    eos_token_id: int,
) -> tuple[int, int]:
    """Linearly simulate every vocabulary token against the DFA from state."""
    mask = 0
    steps = 0
    transitions = dfa.transitions
    for tid, tok in enumerate(vocab):
        if tid == eos_token_id:
            if state in dfa.accept_states:
                mask |= 1 << tid
            continue
        if not tok:
            continue
        cur = state
        ok = True
        for ch in tok:
            steps += 1
            nxt = transitions[cur].get(ch)
            if nxt is None:
                ok = False
                break
            cur = nxt
        if ok:
            mask |= 1 << tid
    return mask, steps


def compute_mask_trie(
    dfa: SchemaDFA,
    state: int,
    trie: TokenPrefixTrie,
    eos_token_id: int,
) -> tuple[int, int]:
    """Pruned DFS over prefix trie intersecting active DFA outgoing transitions."""
    mask = (1 << eos_token_id) if state in dfa.accept_states else 0
    steps = 0
    nodes = trie.nodes
    transitions = dfa.transitions

    # Stack holds (trie_node_idx, dfa_state_idx)
    stack: list[tuple[int, int]] = [(0, state)]
    while stack:
        tn_idx, ds = stack.pop()
        d_edges = transitions[ds]
        if not d_edges:
            continue
        t_children = nodes[tn_idx].children
        # Iterate over the smaller edge dictionary for faster intersection
        if len(d_edges) <= len(t_children):
            for ch, next_ds in d_edges.items():
                nxt_tn = t_children.get(ch)
                if nxt_tn is not None:
                    steps += 1
                    for tid in nodes[nxt_tn].token_ids:
                        mask |= 1 << tid
                    if nodes[nxt_tn].children:
                        stack.append((nxt_tn, next_ds))
        else:
            for ch, nxt_tn in t_children.items():
                next_ds = d_edges.get(ch)
                if next_ds is not None:
                    steps += 1
                    for tid in nodes[nxt_tn].token_ids:
                        mask |= 1 << tid
                    if nodes[nxt_tn].children:
                        stack.append((nxt_tn, next_ds))
    mask &= ~(0)  # keep int mask exact
    return mask, steps


@dataclass(frozen=True)
class _CacheEntry:
    kind: str  # "anchor" or "diff"
    parent_state: int
    depth: int
    raw_mask: int
    delta_indices: tuple[int, ...]


def _xor_bit_positions(diff_int: int) -> tuple[int, ...]:
    positions: list[int] = []
    x = diff_int
    while x:
        lsb = x & -x
        positions.append(lsb.bit_length() - 1)
        x ^= lsb
    return tuple(positions)


class IncrementalMaskCache:
    """LRU token-mask cache compressing state transitions with bounded-chain XOR diffs."""

    def __init__(
        self,
        dfa: SchemaDFA,
        trie: TokenPrefixTrie,
        vocab_size: int,
        eos_token_id: int,
        max_entries: int = 512,
        max_chain_depth: int = 6,
    ) -> None:
        self.dfa = dfa
        self.trie = trie
        self.vocab_size = vocab_size
        self.eos_token_id = eos_token_id
        self.max_entries = max_entries
        self.max_chain_depth = max_chain_depth
        self.raw_mask_bytes = math.ceil(max(vocab_size, eos_token_id + 1) / 8)
        self.index_bytes = 2 if vocab_size <= 65535 else 4
        self._entries: OrderedDict[int, _CacheEntry] = OrderedDict()

        self.cache_hits = 0
        self.cache_misses = 0
        self.transitions_evaluated = 0
        self.diff_entries_stored = 0
        self.anchor_entries_stored = 0

    def _reconstruct(self, state: int) -> int:
        # Walk sparse-XOR chain to anchor (bounded by max_chain_depth)
        deltas: list[tuple[int, ...]] = []
        cur = state
        while True:
            entry = self._entries[cur]
            if entry.kind == "anchor":
                mask = entry.raw_mask
                break
            deltas.append(entry.delta_indices)
            cur = entry.parent_state
        for pos_tuple in reversed(deltas):
            for bit_pos in pos_tuple:
                mask ^= 1 << bit_pos
        return mask

    def get_mask(
        self,
        state: int,
        prev_state: int | None = None,
        prev_mask: int | None = None,
    ) -> int:
        entry = self._entries.get(state)
        if entry is not None:
            self.cache_hits += 1
            self._entries.move_to_end(state)
            return self._reconstruct(state)

        self.cache_misses += 1
        mask, steps = compute_mask_trie(self.dfa, state, self.trie, self.eos_token_id)
        self.transitions_evaluated += steps

        use_diff = False
        delta_pos: tuple[int, ...] = ()
        depth = 0
        if (
            prev_state is not None
            and prev_mask is not None
            and prev_state in self._entries
            and self._entries[prev_state].depth < self.max_chain_depth
        ):
            delta_pos = _xor_bit_positions(mask ^ prev_mask)
            diff_bytes = 4 + len(delta_pos) * self.index_bytes
            if diff_bytes < self.raw_mask_bytes:
                use_diff = True
                depth = self._entries[prev_state].depth + 1

        if use_diff and prev_state is not None:
            self._entries[state] = _CacheEntry("diff", prev_state, depth, 0, delta_pos)
            self.diff_entries_stored += 1
        else:
            self._entries[state] = _CacheEntry("anchor", -1, 0, mask, ())
            self.anchor_entries_stored += 1

        # Evict oldest anchor/leaf cleanly (if evicting a parent referenced by another entry,
        # re-anchor children lazily so cache remains self-consistent)
        while len(self._entries) > self.max_entries:
            evicted_state, _ = self._entries.popitem(last=False)
            for k, ent in list(self._entries.items()):
                if ent.kind == "diff" and ent.parent_state == evicted_state:
                    rebuilt, _ = compute_mask_trie(self.dfa, k, self.trie, self.eos_token_id)
                    self._entries[k] = _CacheEntry("anchor", -1, 0, rebuilt, ())

        return mask

    def dense_cache_bytes(self) -> int:
        return len(self._entries) * self.raw_mask_bytes

    def compressed_cache_bytes(self) -> int:
        total = 0
        for ent in self._entries.values():
            if ent.kind == "anchor":
                total += self.raw_mask_bytes
            else:
                total += 4 + len(ent.delta_indices) * self.index_bytes
        return total


def constrained_decode(
    dfa: SchemaDFA,
    cache: IncrementalMaskCache,
    vocab: Sequence[str],
    eos_token_id: int,
    score_fn: Callable[[int, int], Sequence[float]],
    max_tokens: int = 128,
) -> tuple[str, list[int]]:
    """Decode a guaranteed schema-conformant JSON string via masked argmax selection."""
    state = dfa.start_state
    prev_state: int | None = None
    prev_mask: int | None = None
    pieces: list[str] = []
    token_ids: list[int] = []

    for step in range(max_tokens):
        mask = cache.get_mask(state, prev_state=prev_state, prev_mask=prev_mask)
        if mask == 0:
            raise RuntimeError(f"empty admissible mask at step {step}, state {state}")
        scores = score_fn(step, state)
        best_tid = -1
        best_score = -math.inf
        x = mask
        while x:
            lsb = x & -x
            tid = lsb.bit_length() - 1
            sc = scores[tid]
            if sc > best_score:
                best_score = sc
                best_tid = tid
            x ^= lsb
        token_ids.append(best_tid)
        if best_tid == eos_token_id:
            break
        tok = vocab[best_tid]
        nxt = advance_dfa_state(dfa, state, tok)
        assert nxt is not None
        pieces.append(tok)
        prev_state = state
        prev_mask = mask
        state = nxt

    return "".join(pieces), token_ids
