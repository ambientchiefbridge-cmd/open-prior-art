# Copyright 2026 ambientchiefbridge-cmd
# Licensed under the Apache License, Version 2.0 (see repository LICENSE).
"""Salience-Stratified Paged KV-Cache Manager with Lossless Structural Pinning.

Implements:
1. AnchorFlag 4-bit bitmask (SYSTEM_SINK, SCHEMA_DELIMITER, ENTITY_ANCHOR, RECENT_WINDOW).
2. StructuralAnchorTagger tracking open vs closed delimiter scopes and entity bindings.
3. SalienceStratifiedKVCache with:
   - Stratum 0: Hard-pinned pages (sinks, open scopes, entity anchors, recent window).
   - Stratum 1: Sparse-anchor cold page compaction coalescing anchors across fragmented
     pages while preserving exact original token pos_ids and (K, V) vectors.
   - Stratum 2: Decayed-attention salience page eviction.
   - Pin-Quota Overflow Guard guaranteeing strict physical page budget compliance.
4. Baselines (LRUKVCache, StreamingSinkKVCache, HeavyHitterKVCache) sharing exact
   attention readout semantics.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntFlag
import math

import numpy as np


class AnchorFlag(IntFlag):
    NONE = 0x00
    SYSTEM_SINK = 0x01
    SCHEMA_DELIMITER = 0x02
    ENTITY_ANCHOR = 0x04
    RECENT_WINDOW = 0x08


_OPEN_TO_CLOSE = {"{": "}", "[": "]", "(": ")"}
_CLOSE_TO_OPEN = {v: k for k, v in _OPEN_TO_CLOSE.items()}
_SCHEMA_KEYWORDS = frozenset({"SCHEMA_KEY", "TOOL_DEF", "JSON_KEY", "CODE_FENCE"})


class StructuralAnchorTagger:
    """Incremental delimiter scope stack and entity-binding tagger."""

    def __init__(self, sink_tokens: int = 16) -> None:
        self.sink_tokens = sink_tokens
        self._next_scope_id = 1
        self._open_stack: list[tuple[str, int]] = []
        self.closed_scopes: set[int] = set()
        self._entity_name_to_id: dict[str, int] = {}
        self._entity_ref_step: dict[int, int] = {}

    def open_scope_ids(self) -> set[int]:
        return {sid for _, sid in self._open_stack}

    def entity_last_step(self, entity_id: int) -> int:
        return self._entity_ref_step.get(entity_id, -1)

    def feed_token(
        self,
        pos: int,
        token: str,
        step: int,
        explicit_entity: str | None = None,
        is_schema_marker: bool = False,
    ) -> tuple[int, int, int]:
        """Classify token into (anchor_flags, scope_id, entity_id)."""
        flags = int(AnchorFlag.NONE)
        scope_id = -1
        entity_id = -1

        if pos < self.sink_tokens:
            flags |= int(AnchorFlag.SYSTEM_SINK)

        tok = token.strip()
        if tok in _OPEN_TO_CLOSE:
            scope_id = self._next_scope_id
            self._next_scope_id += 1
            self._open_stack.append((tok, scope_id))
            flags |= int(AnchorFlag.SCHEMA_DELIMITER)
        elif tok in _CLOSE_TO_OPEN:
            expected_open = _CLOSE_TO_OPEN[tok]
            for idx in range(len(self._open_stack) - 1, -1, -1):
                if self._open_stack[idx][0] == expected_open:
                    _, matched_id = self._open_stack.pop(idx)
                    self.closed_scopes.add(matched_id)
                    scope_id = matched_id
                    break
            flags |= int(AnchorFlag.SCHEMA_DELIMITER)
        elif is_schema_marker or tok in _SCHEMA_KEYWORDS:
            flags |= int(AnchorFlag.SCHEMA_DELIMITER)
            if self._open_stack:
                scope_id = self._open_stack[-1][1]

        ent_key = explicit_entity
        if ent_key is None and (tok.startswith("ENT_") or tok.startswith("ANCHOR_")):
            ent_key = tok
        if ent_key is not None:
            eid = self._entity_name_to_id.get(ent_key)
            if eid is None:
                eid = len(self._entity_name_to_id) + 1
                self._entity_name_to_id[ent_key] = eid
            self._entity_ref_step[eid] = step
            entity_id = eid
            flags |= int(AnchorFlag.ENTITY_ANCHOR)

        return flags, scope_id, entity_id


@dataclass
class KVPage:
    """Fixed-capacity physical KV cache page preserving exact token positions."""

    page_id: int
    capacity: int
    d_k: int
    last_access_step: int = 0
    is_compacted: bool = False
    pos_ids: list[int] = field(default_factory=list)
    anchor_flags: list[int] = field(default_factory=list)
    scope_ids: list[int] = field(default_factory=list)
    entity_ids: list[int] = field(default_factory=list)
    decayed_attn: list[float] = field(default_factory=list)
    _k_buf: np.ndarray = field(init=False, repr=False)
    _v_buf: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._k_buf = np.empty((self.capacity, self.d_k), dtype=np.float32)
        self._v_buf = np.empty((self.capacity, self.d_k), dtype=np.float32)

    def __len__(self) -> int:
        return len(self.pos_ids)

    def is_full(self) -> bool:
        return len(self.pos_ids) >= self.capacity

    @property
    def keys(self) -> np.ndarray:
        return self._k_buf[: len(self.pos_ids)]

    @property
    def values(self) -> np.ndarray:
        return self._v_buf[: len(self.pos_ids)]

    def append(
        self,
        pos: int,
        k_vec: np.ndarray,
        v_vec: np.ndarray,
        flags: int,
        scope_id: int,
        entity_id: int,
        init_attn: float,
        step: int,
    ) -> None:
        idx = len(self.pos_ids)
        self.pos_ids.append(int(pos))
        self._k_buf[idx] = k_vec
        self._v_buf[idx] = v_vec
        self.anchor_flags.append(int(flags))
        self.scope_ids.append(int(scope_id))
        self.entity_ids.append(int(entity_id))
        self.decayed_attn.append(float(init_attn))
        self.last_access_step = step


class _BasePagedKVCache:
    """Shared paged storage and exact scaled dot-product attention readout."""

    def __init__(
        self,
        max_pages: int = 32,
        page_size: int = 16,
        d_k: int = 32,
        sink_tokens: int = 16,
        recent_window: int = 64,
        gamma: float = 0.96,
    ) -> None:
        if max_pages < 4:
            raise ValueError("max_pages must be >= 4")
        if page_size < 4:
            raise ValueError("page_size must be >= 4")
        self.max_pages = max_pages
        self.page_size = page_size
        self.d_k = d_k
        self.sink_tokens = sink_tokens
        self.recent_window = recent_window
        self.gamma = gamma
        self._inv_sqrt_dk = np.float32(1.0 / math.sqrt(d_k))

        self.pages: list[KVPage] = []
        self._next_page_id = 1
        self.step_count = 0
        self.evictions = 0
        self.compactions = 0
        self.quota_demotions = 0
        self.peak_pages = 0
        self.tagger = StructuralAnchorTagger(sink_tokens=sink_tokens)

    def _new_page(self, is_compacted: bool = False) -> KVPage:
        p = KVPage(
            page_id=self._next_page_id,
            capacity=self.page_size,
            d_k=self.d_k,
            last_access_step=self.step_count,
            is_compacted=is_compacted,
        )
        self._next_page_id += 1
        return p

    def _append_token_to_tail(
        self,
        pos: int,
        k_vec: np.ndarray,
        v_vec: np.ndarray,
        flags: int,
        scope_id: int,
        entity_id: int,
        init_attn: float = 0.0,
    ) -> None:
        if not self.pages or self.pages[-1].is_full() or self.pages[-1].is_compacted:
            self.pages.append(self._new_page(is_compacted=False))
        self.pages[-1].append(
            pos=pos,
            k_vec=k_vec,
            v_vec=v_vec,
            flags=flags,
            scope_id=scope_id,
            entity_id=entity_id,
            init_attn=init_attn,
            step=self.step_count,
        )

    def _update_attention(self, query_vec: np.ndarray | None) -> None:
        """Update exponentially decayed attention mass over resident pages."""
        if not self.pages:
            return
        gamma = self.gamma
        if query_vec is None:
            for p in self.pages:
                p.decayed_attn = [a * gamma for a in p.decayed_attn]
            return

        q = np.asarray(query_vec, dtype=np.float32)
        inv_s = self._inv_sqrt_dk
        page_logits: list[np.ndarray] = []
        max_logit = -1e30
        for p in self.pages:
            n = len(p)
            if n == 0:
                continue
            lg = (p._k_buf[:n] @ q) * inv_s
            m = float(lg.max())
            if m > max_logit:
                max_logit = m
            page_logits.append(lg)

        page_exps = [np.exp(lg - max_logit) for lg in page_logits]
        denom = float(sum(float(e.sum()) for e in page_exps))
        inv_denom = 1.0 / max(1e-12, denom)

        e_idx = 0
        step = self.step_count
        for p in self.pages:
            n = len(p)
            if n == 0:
                continue
            probs = page_exps[e_idx] * inv_denom
            e_idx += 1
            p_list = probs.tolist()
            p.decayed_attn = [gamma * a + w for a, w in zip(p.decayed_attn, p_list)]
            if max(p_list) > 0.02:
                p.last_access_step = step

    def attend(self, query_vec: np.ndarray) -> np.ndarray:
        """Read-only scaled dot-product attention readout across currently cached KV pairs."""
        if not self.pages:
            return np.zeros(self.d_k, dtype=np.float32)
        q = np.asarray(query_vec, dtype=np.float32)
        all_k = np.concatenate([p._k_buf[: len(p)] for p in self.pages if len(p) > 0], axis=0)
        all_v = np.concatenate([p._v_buf[: len(p)] for p in self.pages if len(p) > 0], axis=0)
        scores = (all_k @ q) * self._inv_sqrt_dk
        scores -= float(scores.max())
        probs = np.exp(scores)
        probs /= float(probs.sum())
        return (probs @ all_v).astype(np.float32)

    def resident_positions(self) -> set[int]:
        out: set[int] = set()
        for p in self.pages:
            out.update(p.pos_ids)
        return out

    def used_pages(self) -> int:
        return len(self.pages)

    def _evict_to_budget(self, head_pos: int) -> None:
        raise NotImplementedError

    def append_step(
        self,
        pos: int,
        k_vec: np.ndarray,
        v_vec: np.ndarray,
        token: str = "tok",
        query_vec: np.ndarray | None = None,
        explicit_entity: str | None = None,
        is_schema_marker: bool = False,
    ) -> None:
        self.step_count += 1
        flags, scope_id, entity_id = self.tagger.feed_token(
            pos=pos,
            token=token,
            step=self.step_count,
            explicit_entity=explicit_entity,
            is_schema_marker=is_schema_marker,
        )
        self._append_token_to_tail(
            pos,
            k_vec,
            v_vec,
            flags,
            scope_id,
            entity_id,
            init_attn=0.0 if query_vec is not None else 0.1,
        )
        self._update_attention(query_vec)
        while len(self.pages) > self.max_pages:
            self._evict_to_budget(pos)
        self.peak_pages = max(self.peak_pages, len(self.pages))


class LRUKVCache(_BasePagedKVCache):
    """Baseline LRU/FIFO page-level eviction without sink or structural pinning."""

    def _evict_to_budget(self, head_pos: int) -> None:
        candidates = [(p.last_access_step, idx) for idx, p in enumerate(self.pages[:-1])]
        victim_idx = min(candidates)[1] if candidates else 0
        self.pages.pop(victim_idx)
        self.evictions += 1


class StreamingSinkKVCache(_BasePagedKVCache):
    """Baseline StreamingLLM-style sink + sliding recent-window eviction."""

    def _evict_to_budget(self, head_pos: int) -> None:
        recent_cutoff = head_pos - self.recent_window + 1
        candidates = []
        for idx, p in enumerate(self.pages[:-1]):
            if any(pos < self.sink_tokens for pos in p.pos_ids):
                continue
            if any(pos >= recent_cutoff for pos in p.pos_ids):
                continue
            candidates.append((min(p.pos_ids), idx))
        if not candidates:
            candidates = [
                (min(p.pos_ids), idx)
                for idx, p in enumerate(self.pages[:-1])
                if not any(pos < self.sink_tokens for pos in p.pos_ids)
            ]
        victim_idx = min(candidates)[1] if candidates else 0
        self.pages.pop(victim_idx)
        self.evictions += 1


class HeavyHitterKVCache(_BasePagedKVCache):
    """Baseline H2O-style decayed attention heavy-hitter page eviction (no anchor pinning)."""

    def _evict_to_budget(self, head_pos: int) -> None:
        recent_cutoff = head_pos - self.recent_window + 1
        candidates = []
        for idx, p in enumerate(self.pages[:-1]):
            if any(pos < self.sink_tokens for pos in p.pos_ids):
                continue
            if any(pos >= recent_cutoff for pos in p.pos_ids):
                continue
            salience = float(sum(p.decayed_attn) / max(1, len(p)))
            candidates.append((salience, p.last_access_step, idx))
        if not candidates:
            candidates = [
                (float(sum(p.decayed_attn) / max(1, len(p))), p.last_access_step, idx)
                for idx, p in enumerate(self.pages[:-1])
            ]
        victim_idx = min(candidates)[2] if candidates else 0
        self.pages.pop(victim_idx)
        self.evictions += 1


class SalienceStratifiedKVCache(_BasePagedKVCache):
    """Three-stratum salience-stratified KV-cache manager with lossless anchor
    pinning, sparse-anchor cold-page compaction, and pin-quota overflow protection.
    """

    def __init__(
        self,
        max_pages: int = 32,
        page_size: int = 16,
        d_k: int = 32,
        sink_tokens: int = 16,
        recent_window: int = 64,
        gamma: float = 0.96,
        compact_threshold: int = 4,
        max_pinned_ratio: float = 0.75,
        beta_recency: float = 0.05,
        body_reserve_ratio: float = 0.25,
    ) -> None:
        super().__init__(
            max_pages=max_pages,
            page_size=page_size,
            d_k=d_k,
            sink_tokens=sink_tokens,
            recent_window=recent_window,
            gamma=gamma,
        )
        self.compact_threshold = compact_threshold
        self.max_pinned_ratio = max_pinned_ratio
        self.beta_recency = beta_recency
        self.body_reserve_ratio = body_reserve_ratio

    def _is_token_pinned(self, p: KVPage, tok_idx: int, head_pos: int) -> bool:
        pos = p.pos_ids[tok_idx]
        if pos >= head_pos - self.recent_window + 1:
            return True
        flags = p.anchor_flags[tok_idx]
        return bool(
            flags
            & (
                int(AnchorFlag.SYSTEM_SINK)
                | int(AnchorFlag.SCHEMA_DELIMITER)
                | int(AnchorFlag.ENTITY_ANCHOR)
            )
        )

    def _is_page_recent(self, p: KVPage, head_pos: int) -> bool:
        cutoff = head_pos - self.recent_window + 1
        return any(pos >= cutoff for pos in p.pos_ids)

    def _is_page_sink(self, p: KVPage) -> bool:
        return any(f & int(AnchorFlag.SYSTEM_SINK) for f in p.anchor_flags)

    def _page_salience(self, p: KVPage) -> float:
        mean_attn = float(sum(p.decayed_attn) / max(1, len(p)))
        rec = self.beta_recency * math.exp(-0.05 * max(0, self.step_count - p.last_access_step))
        return mean_attn + rec

    def _pinned_indices(self, p: KVPage, head_pos: int) -> list[int]:
        return [i for i in range(len(p)) if self._is_token_pinned(p, i, head_pos)]

    def _compact_sparse_pages(self, head_pos: int) -> bool:
        """Coalesce cold Stratum-1 pages holding sparse pinned anchors into packed pages."""
        for threshold in (self.compact_threshold, self.page_size - 1):
            sparse_indices: list[int] = []
            for idx, p in enumerate(self.pages[:-1]):
                if self._is_page_recent(p, head_pos) or self._is_page_sink(p):
                    continue
                pin_idxs = self._pinned_indices(p, head_pos)
                if 1 <= len(pin_idxs) <= threshold or (p.is_compacted and len(p) < self.page_size):
                    sparse_indices.append(idx)

            if len(sparse_indices) < 2:
                continue

            extracted: list[tuple[int, np.ndarray, np.ndarray, int, int, int, float, int]] = []
            total_pinned = 0
            for idx in sparse_indices:
                p = self.pages[idx]
                for i in self._pinned_indices(p, head_pos):
                    total_pinned += 1
                    extracted.append(
                        (
                            p.pos_ids[i],
                            p._k_buf[i].copy(),
                            p._v_buf[i].copy(),
                            p.anchor_flags[i],
                            p.scope_ids[i],
                            p.entity_ids[i],
                            p.decayed_attn[i],
                            p.last_access_step,
                        )
                    )

            needed_pages = math.ceil(total_pinned / self.page_size)
            if needed_pages >= len(sparse_indices):
                continue

            extracted.sort(key=lambda item: item[0])
            packed_pages: list[KVPage] = []
            cur_page: KVPage | None = None
            for pos, k_v, v_v, fl, sc, en, da, lstep in extracted:
                if cur_page is None or cur_page.is_full():
                    cur_page = self._new_page(is_compacted=True)
                    packed_pages.append(cur_page)
                cur_page.append(pos, k_v, v_v, fl, sc, en, da, lstep)
                cur_page.last_access_step = max(cur_page.last_access_step, lstep)

            remove_set = set(sparse_indices)
            rebuilt: list[KVPage] = []
            inserted = False
            for idx, p in enumerate(self.pages):
                if idx in remove_set:
                    if not inserted:
                        rebuilt.extend(packed_pages)
                        inserted = True
                    continue
                rebuilt.append(p)
            if not inserted:
                rebuilt.extend(packed_pages)

            freed = len(self.pages) - len(rebuilt)
            self.pages = rebuilt
            self.compactions += 1
            self.evictions += freed
            return freed > 0
        return False

    def _demote_by_pin_quota(self, head_pos: int) -> bool:
        """Demote closed-scope delimiters first, then oldest low-salience entities."""
        open_scopes = self.tagger.open_scope_ids()

        closed_candidates: list[tuple[float, int, int, int]] = []
        for idx, p in enumerate(self.pages[:-1]):
            if self._is_page_recent(p, head_pos):
                continue
            for ti in range(len(p)):
                fl = p.anchor_flags[ti]
                sc = p.scope_ids[ti]
                if (fl & int(AnchorFlag.SCHEMA_DELIMITER)) and not (fl & int(AnchorFlag.SYSTEM_SINK)):
                    if sc == -1 or sc not in open_scopes:
                        closed_candidates.append((p.decayed_attn[ti], p.pos_ids[ti], idx, ti))

        if closed_candidates:
            _, _, p_idx, t_idx = min(closed_candidates)
            self.pages[p_idx].anchor_flags[t_idx] &= ~int(AnchorFlag.SCHEMA_DELIMITER)
            self.quota_demotions += 1
            return True

        entity_candidates: list[tuple[int, float, int, int]] = []
        for idx, p in enumerate(self.pages[:-1]):
            if self._is_page_recent(p, head_pos):
                continue
            for ti in range(len(p)):
                fl = p.anchor_flags[ti]
                if (fl & int(AnchorFlag.ENTITY_ANCHOR)) and not (fl & int(AnchorFlag.SYSTEM_SINK)):
                    eid = p.entity_ids[ti]
                    last_ref = self.tagger.entity_last_step(eid)
                    entity_candidates.append((last_ref, p.decayed_attn[ti], idx, ti))

        if entity_candidates:
            _, _, p_idx, t_idx = min(entity_candidates)
            self.pages[p_idx].anchor_flags[t_idx] &= ~int(AnchorFlag.ENTITY_ANCHOR)
            self.quota_demotions += 1
            return True

        return False

    def _evict_to_budget(self, head_pos: int) -> None:
        stratum2: list[tuple[float, int, int]] = []
        for idx, p in enumerate(self.pages[:-1]):
            if self._is_page_recent(p, head_pos):
                continue
            if len(self._pinned_indices(p, head_pos)) == 0:
                stratum2.append((self._page_salience(p), p.last_access_step, idx))

        # Compact fragmented Stratum-1 sparse anchor pages proactively when Stratum-2
        # body reserve shrinks below body_reserve_ratio * max_pages, freeing dead slots
        # without sacrificing active high-salience context pages.
        reserve_target = max(1, int(math.floor(self.body_reserve_ratio * self.max_pages)))
        if len(stratum2) <= reserve_target:
            if self._compact_sparse_pages(head_pos):
                return

        if stratum2:
            victim_idx = min(stratum2)[2]
            self.pages.pop(victim_idx)
            self.evictions += 1
            return

        if self._compact_sparse_pages(head_pos):
            return

        max_demote_steps = max(1, len(self.pages) * self.page_size)
        for _ in range(max_demote_steps):
            if not self._demote_by_pin_quota(head_pos):
                break
            stratum2_after = [
                (self._page_salience(p), p.last_access_step, idx)
                for idx, p in enumerate(self.pages[:-1])
                if not self._is_page_recent(p, head_pos) and len(self._pinned_indices(p, head_pos)) == 0
            ]
            if stratum2_after:
                victim_idx = min(stratum2_after)[2]
                self.pages.pop(victim_idx)
                self.evictions += 1
                return
            if self._compact_sparse_pages(head_pos):
                return

        fallback = [
            (self._page_salience(p), p.last_access_step, idx)
            for idx, p in enumerate(self.pages[:-1])
            if not self._is_page_sink(p) and not self._is_page_recent(p, head_pos)
        ]
        if fallback:
            self.pages.pop(min(fallback)[2])
        else:
            self.pages.pop(0)
        self.evictions += 1
