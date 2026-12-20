# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Open Prior Art Archive (ambientchiefbridge-cmd)
"""Workload-aware learned range filter with drift guard and zero-stall shadow rebuild.

Implements a monotone piecewise-linear CDF range filter over a compact 64-bit-word
bitset with cumulative popcounts (O(1) range check, zero false negatives), a decayed
empty-query false-positive heatmap, a sliding-window + Page-Hinkley drift monitor,
and an incremental non-blocking shadow rebuild controller with hysteresis gating.
"""
from __future__ import annotations

from array import array
from bisect import bisect_left, bisect_right
from collections import deque
from dataclasses import dataclass
import hashlib
import math
from typing import Iterable, Sequence

WORD_MASK = (1 << 64) - 1


def _popcount64(x: int) -> int:
    return x.bit_count()


def _hash_pair(val: int, seed: int = 0) -> tuple[int, int]:
    raw = hashlib.blake2b(val.to_bytes(16, "big", signed=False), digest_size=16, person=f"oparf{seed}".encode()).digest()
    h1 = int.from_bytes(raw[:8], "big")
    h2 = int.from_bytes(raw[8:], "big") | 1
    return h1, h2


class PiecewiseCDFRangeFilter:
    """Monotone piecewise-linear CDF range filter with exact empty-gap sentinel segments."""

    def __init__(
        self,
        knots: Sequence[int],
        bit_bounds: Sequence[int],
        num_bits: int,
        min_key: int,
        max_key: int,
        gap_flags: Sequence[bool] | None = None,
        empty: bool = False,
        words: array | None = None,
        prefix_ones: array | None = None,
    ) -> None:
        self.empty = empty
        self.num_bits = max(1, int(num_bits))
        self.min_key = int(min_key)
        self.max_key = int(max_key)
        self.knots = tuple(int(k) for k in knots)
        self.bit_bounds = tuple(int(b) for b in bit_bounds)
        self.num_segments = max(0, len(self.knots) - 1)
        if gap_flags is not None:
            self.gap_flags = tuple(bool(x) for x in gap_flags)
        else:
            self.gap_flags = (False,) * self.num_segments
        n_words = (self.num_bits + 63) >> 6
        self.words = words if words is not None else array("Q", [0]) * n_words
        if prefix_ones is not None:
            self.prefix_ones = prefix_ones
        else:
            self.prefix_ones = self._compute_prefix_ones(self.words)

    @staticmethod
    def _compute_prefix_ones(words: array) -> array:
        pref = array("I", [0]) * (len(words) + 1)
        running = 0
        for i, w in enumerate(words):
            running += _popcount64(w)
            pref[i + 1] = running
        return pref

    def memory_bytes(self) -> int:
        """Compact resident footprint estimate (bitset + word popcounts + segment metadata)."""
        flag_bytes = (len(self.gap_flags) + 7) >> 3
        return len(self.words) * 8 + len(self.prefix_ones) * 4 + len(self.knots) * 8 + len(self.bit_bounds) * 4 + flag_bytes

    def map_key(self, key: int) -> int:
        """Monotone non-decreasing projection from integer key to bit index [0, num_bits - 1]."""
        if self.empty or key <= self.min_key:
            return 0
        if key >= self.max_key:
            return self.num_bits - 1
        if self.num_segments == 0:
            return 0
        seg = bisect_right(self.knots, key) - 1
        if seg < 0:
            seg = 0
        elif seg >= self.num_segments:
            seg = self.num_segments - 1
        k_lo = self.knots[seg]
        k_hi = self.knots[seg + 1]
        b_lo = self.bit_bounds[seg]
        b_hi = self.bit_bounds[seg + 1]
        if k_hi <= k_lo or b_hi <= b_lo:
            return b_lo
        if self.gap_flags[seg] and (b_hi - b_lo) >= 2:
            if key <= k_lo:
                return b_lo
            if key >= k_hi:
                return b_hi
            return b_lo + 1
        offset = ((key - k_lo) * (b_hi - b_lo)) // (k_hi - k_lo)
        pos = b_lo + offset
        if pos < b_lo:
            return b_lo
        if pos > b_hi:
            return b_hi
        return pos

    def _range_has_one(self, b_lo: int, b_hi: int) -> bool:
        w_lo = b_lo >> 6
        o_lo = b_lo & 63
        w_hi = b_hi >> 6
        o_hi = b_hi & 63
        if w_lo == w_hi:
            width = o_hi - o_lo + 1
            mask = WORD_MASK if width >= 64 else (((1 << width) - 1) << o_lo)
            return (self.words[w_lo] & mask) != 0
        lo_mask = WORD_MASK ^ ((1 << o_lo) - 1)
        if (self.words[w_lo] & lo_mask) != 0:
            return True
        if w_hi - w_lo > 1 and (self.prefix_ones[w_hi] - self.prefix_ones[w_lo + 1]) > 0:
            return True
        hi_mask = WORD_MASK if o_hi == 63 else ((1 << (o_hi + 1)) - 1)
        return (self.words[w_hi] & hi_mask) != 0

    def may_contain_range(self, lo: int, hi: int) -> bool:
        """O(1) range query returning False only when [lo, hi] is provably empty."""
        if self.empty or lo > hi:
            return False
        if hi < self.min_key or lo > self.max_key:
            return False
        c_lo = lo if lo >= self.min_key else self.min_key
        c_hi = hi if hi <= self.max_key else self.max_key
        b_lo = self.map_key(c_lo)
        b_hi = self.map_key(c_hi)
        return self._range_has_one(b_lo, b_hi)


def _allocate_bit_bounds(weights: Sequence[float], num_bits: int, min_bits_per_seg: int) -> list[int]:
    """Allocate exact bit span num_bits - 1 across segments using largest-remainder rounding."""
    s = len(weights)
    if s == 0:
        return [0]
    total_span = max(s, num_bits - 1)
    min_b = min(min_bits_per_seg, max(1, total_span // s))
    remaining = total_span - min_b * s
    w_sum = sum(max(0.0, w) for w in weights)
    if w_sum <= 0.0:
        raw_shares = [remaining / s] * s
    else:
        raw_shares = [remaining * (max(0.0, w) / w_sum) for w in weights]
    alloc = [min_b + int(math.floor(x)) for x in raw_shares]
    leftover = total_span - sum(alloc)
    if leftover > 0:
        order = sorted(range(s), key=lambda i: (-(raw_shares[i] - math.floor(raw_shares[i])), i))
        for i in range(leftover):
            alloc[order[i % s]] += 1
    bounds = [0]
    acc = 0
    for width in alloc:
        acc += width
        bounds.append(acc)
    bounds[-1] = num_bits - 1
    return bounds


def _build_uniform_quantile_knots(sorted_keys: Sequence[int], num_segments: int) -> list[int]:
    n = len(sorted_keys)
    if n <= 1:
        return [sorted_keys[0], sorted_keys[0]]
    s = max(1, min(num_segments, n - 1))
    knots_set = {sorted_keys[0], sorted_keys[-1]}
    for i in range(1, s):
        idx = (i * (n - 1)) // s
        knots_set.add(sorted_keys[idx])
    return sorted(knots_set)


def build_static_cdf_filter(
    keys: Iterable[int],
    num_bits: int,
    num_segments: int = 64,
) -> PiecewiseCDFRangeFilter:
    """Build baseline uniform-quantile piecewise-linear CDF range filter."""
    sorted_keys = sorted(set(int(k) for k in keys))
    if not sorted_keys:
        return PiecewiseCDFRangeFilter(knots=(0,), bit_bounds=(0,), num_bits=num_bits, min_key=0, max_key=0, empty=True)
    if len(sorted_keys) == 1:
        k = sorted_keys[0]
        words = array("Q", [0]) * ((max(1, num_bits) + 63) >> 6)
        words[0] |= 1
        return PiecewiseCDFRangeFilter(knots=(k, k), bit_bounds=(0, 0), num_bits=num_bits, min_key=k, max_key=k, words=words)
    knots = _build_uniform_quantile_knots(sorted_keys, num_segments)
    weights = [1.0] * (len(knots) - 1)
    bounds = _allocate_bit_bounds(weights, num_bits, min_bits_per_seg=2)
    flt = PiecewiseCDFRangeFilter(
        knots=knots,
        bit_bounds=bounds,
        num_bits=num_bits,
        min_key=sorted_keys[0],
        max_key=sorted_keys[-1],
    )
    for k in sorted_keys:
        pos = flt.map_key(k)
        flt.words[pos >> 6] |= 1 << (pos & 63)
    flt.prefix_ones = PiecewiseCDFRangeFilter._compute_prefix_ones(flt.words)
    return flt


class WorkloadHeatmap:
    """Exponentially decayed key-rank heatmap and bounded gap tracker for empty-query FPs."""

    def __init__(self, sorted_keys: Sequence[int], num_buckets: int = 256, decay: float = 0.996, max_hot_gaps: int = 32) -> None:
        self.sorted_keys = sorted_keys
        self.num_keys = len(sorted_keys)
        self.num_buckets = max(8, int(num_buckets))
        self.decay = float(decay)
        self.max_hot_gaps = max(4, int(max_hot_gaps))
        self.fp_heat = [0.0] * self.num_buckets
        self.hot_gaps: dict[tuple[int, int], float] = {}
        self.updates = 0

    def _bucket(self, key: int) -> int:
        if self.num_keys <= 1:
            return 0
        rank = bisect_left(self.sorted_keys, key)
        if rank <= 0:
            return 0
        if rank >= self.num_keys:
            return self.num_buckets - 1
        return min(self.num_buckets - 1, (rank * self.num_buckets) // self.num_keys)

    def record_fp(self, lo: int, hi: int, weight: float = 1.0) -> None:
        self.updates += 1
        if self.updates % 16 == 0:
            factor = self.decay ** 16
            for i in range(self.num_buckets):
                self.fp_heat[i] *= factor
            for gk in list(self.hot_gaps.keys()):
                nv = self.hot_gaps[gk] * factor
                if nv < 1e-4:
                    del self.hot_gaps[gk]
                else:
                    self.hot_gaps[gk] = nv
        b_lo = self._bucket(lo)
        b_hi = self._bucket(hi)
        spread = weight / float(b_hi - b_lo + 1)
        for b in range(b_lo, b_hi + 1):
            self.fp_heat[b] += spread
        if self.num_keys >= 2:
            mid = (lo + hi) >> 1
            idx = bisect_left(self.sorted_keys, mid)
            if 0 < idx < self.num_keys:
                pair = (self.sorted_keys[idx - 1], self.sorted_keys[idx])
                self.hot_gaps[pair] = self.hot_gaps.get(pair, 0.0) + weight
                if len(self.hot_gaps) > self.max_hot_gaps:
                    coldest = min(self.hot_gaps.items(), key=lambda kv: kv[1])[0]
                    del self.hot_gaps[coldest]

    def segment_heat(self, k_lo: int, k_hi: int) -> float:
        b_lo = self._bucket(k_lo)
        b_hi = self._bucket(k_hi)
        base = sum(self.fp_heat[b] for b in range(b_lo, b_hi + 1))
        gap_bonus = sum(w for (g0, g1), w in self.hot_gaps.items() if g0 >= k_lo and g1 <= k_hi)
        return base + gap_bonus

    def hot_mid_knots(self, sorted_keys: Sequence[int], max_hot_pairs: int) -> list[int]:
        """Return exact bracketing key pairs around hottest empty-query gaps."""
        if not sorted_keys or max_hot_pairs <= 0:
            return []
        chosen: set[int] = set()
        for (g0, g1), score in sorted(self.hot_gaps.items(), key=lambda kv: (-kv[1], kv[0])):
            if score <= 1e-4 or len(chosen) >= max_hot_pairs * 2:
                break
            chosen.add(g0)
            chosen.add(g1)
        return sorted(chosen)


def _compute_workload_knots_and_weights(
    sorted_keys: Sequence[int],
    heatmap: WorkloadHeatmap,
    num_segments: int,
    fp_weight: float,
    num_bits: int,
    min_bits_per_seg: int,
) -> tuple[list[int], list[int], list[bool]]:
    n = len(sorted_keys)
    max_knots = max(2, min(num_segments + 1, n))
    hot_knots = heatmap.hot_mid_knots(sorted_keys, max_hot_pairs=max(1, max_knots // 4))
    knots_set = {sorted_keys[0], sorted_keys[-1], *hot_knots}
    if len(knots_set) < max_knots:
        need = max_knots - len(knots_set)
        for i in range(1, need + 1):
            idx = (i * (n - 1)) // (need + 1)
            knots_set.add(sorted_keys[idx])
    knots = sorted(knots_set)
    if len(knots) > max_knots:
        hot_keep = set(hot_knots) | {sorted_keys[0], sorted_keys[-1]}
        kept = sorted(hot_keep)
        if len(kept) > max_knots:
            kept = [knots[0]] + sorted(hot_knots)[: max_knots - 2] + [knots[-1]]
        knots = sorted(set(kept))

    # Measure key count, pure-gap flag, and empty-query FP heat per segment.
    s = len(knots) - 1
    seg_counts = [0] * s
    seg_heat = [0.0] * s
    gap_flags = [False] * s
    total_heat = 0.0
    for i in range(s):
        k_lo, k_hi = knots[i], knots[i + 1]
        c_lo = bisect_right(sorted_keys, k_lo)
        c_hi = bisect_left(sorted_keys, k_hi)
        interior = max(0, c_hi - c_lo)
        if interior == 0 and (k_hi - k_lo) > 1:
            gap_flags[i] = True
        seg_counts[i] = max(1, interior + 1)
        h = heatmap.segment_heat(k_lo, k_hi)
        seg_heat[i] = h
        total_heat += h

    norm_base = float(sum(seg_counts)) or 1.0
    norm_heat = total_heat if total_heat > 0.0 else 1.0
    weights: list[float] = []
    for i in range(s):
        if gap_flags[i]:
            # Exact sentinel gap segment needs only 2 bits (1 empty sentinel + boundary).
            weights.append(0.0)
        else:
            base_share = seg_counts[i] / norm_base
            heat_share = (seg_heat[i] / norm_heat) if total_heat > 0.0 else 0.0
            weights.append((1.0 - fp_weight) * base_share + fp_weight * heat_share + 1e-4)

    bounds = _allocate_bit_bounds(weights, num_bits, min_bits_per_seg=max(2, min_bits_per_seg))
    return knots, bounds, gap_flags


def build_workload_aware_cdf_filter(
    keys: Iterable[int],
    num_bits: int,
    heatmap: WorkloadHeatmap,
    num_segments: int = 64,
    fp_weight: float = 0.78,
    min_bits_per_seg: int = 2,
) -> PiecewiseCDFRangeFilter:
    """Build a workload-weighted piecewise-linear CDF range filter synchronously."""
    sorted_keys = sorted(set(int(k) for k in keys))
    if not sorted_keys:
        return PiecewiseCDFRangeFilter(knots=(0,), bit_bounds=(0,), num_bits=num_bits, min_key=0, max_key=0, empty=True)
    if len(sorted_keys) == 1:
        return build_static_cdf_filter(sorted_keys, num_bits, num_segments)
    knots, bounds, gap_flags = _compute_workload_knots_and_weights(
        sorted_keys, heatmap, num_segments, fp_weight, num_bits, min_bits_per_seg
    )
    flt = PiecewiseCDFRangeFilter(
        knots=knots,
        bit_bounds=bounds,
        num_bits=num_bits,
        min_key=sorted_keys[0],
        max_key=sorted_keys[-1],
        gap_flags=gap_flags,
    )
    for k in sorted_keys:
        pos = flt.map_key(k)
        flt.words[pos >> 6] |= 1 << (pos & 63)
    flt.prefix_ones = PiecewiseCDFRangeFilter._compute_prefix_ones(flt.words)
    return flt


class DriftMonitor:
    """Sliding-window FPR and Page-Hinkley excess detector with cooldown gating."""

    def __init__(
        self,
        target_fpr: float = 0.05,
        fpr_margin: float = 0.06,
        window_size: int = 256,
        min_samples: int = 64,
        ph_delta: float = 0.02,
        ph_threshold: float = 14.0,
        cooldown_queries: int = 320,
        max_rebuilds: int = 16,
    ) -> None:
        self.target_fpr = float(target_fpr)
        self.fpr_margin = float(fpr_margin)
        self.window_size = int(window_size)
        self.min_samples = int(min_samples)
        self.ph_delta = float(ph_delta)
        self.ph_threshold = float(ph_threshold)
        self.cooldown_queries = int(cooldown_queries)
        self.max_rebuilds = int(max_rebuilds)
        self.window: deque[int] = deque(maxlen=self.window_size)
        self.ph_sum = 0.0
        self.queries_since_swap = self.cooldown_queries
        self.rebuilds_done = 0

    def reset_after_swap(self, backoff_multiplier: float = 1.0) -> None:
        self.window.clear()
        self.ph_sum = 0.0
        self.queries_since_swap = 0
        if backoff_multiplier > 1.0:
            self.cooldown_queries = min(4096, int(self.cooldown_queries * backoff_multiplier))

    def observe_empty(self, is_false_positive: bool) -> bool:
        val = 1 if is_false_positive else 0
        self.window.append(val)
        self.queries_since_swap += 1
        excess = float(val) - (self.target_fpr + self.ph_delta)
        self.ph_sum = max(0.0, self.ph_sum + excess)
        if self.rebuilds_done >= self.max_rebuilds:
            return False
        if self.queries_since_swap < self.cooldown_queries:
            return False
        if len(self.window) < self.min_samples:
            return False
        emp_fpr = sum(self.window) / float(len(self.window))
        return emp_fpr > (self.target_fpr + self.fpr_margin) or self.ph_sum > self.ph_threshold


class ShadowBuildJob:
    """Incremental chunked builder for zero-stall shadow filter construction."""

    def __init__(
        self,
        sorted_keys: Sequence[int],
        num_bits: int,
        heatmap: WorkloadHeatmap,
        num_segments: int = 64,
        fp_weight: float = 0.78,
        min_bits_per_seg: int = 2,
    ) -> None:
        self.sorted_keys = sorted_keys
        self.num_bits = num_bits
        knots, bounds, gap_flags = _compute_workload_knots_and_weights(
            sorted_keys, heatmap, num_segments, fp_weight, num_bits, min_bits_per_seg
        )
        self.candidate = PiecewiseCDFRangeFilter(
            knots=knots,
            bit_bounds=bounds,
            num_bits=num_bits,
            min_key=sorted_keys[0],
            max_key=sorted_keys[-1],
            gap_flags=gap_flags,
        )
        self.cursor = 0
        self.done = False

    def step(self, keys_per_tick: int = 256) -> bool:
        """Insert one bounded batch of keys into the shadow filter without stalling reads."""
        if self.done:
            return True
        end = min(len(self.sorted_keys), self.cursor + max(1, keys_per_tick))
        words = self.candidate.words
        map_k = self.candidate.map_key
        for idx in range(self.cursor, end):
            pos = map_k(self.sorted_keys[idx])
            words[pos >> 6] |= 1 << (pos & 63)
        self.cursor = end
        if self.cursor >= len(self.sorted_keys):
            self.candidate.prefix_ones = PiecewiseCDFRangeFilter._compute_prefix_ones(words)
            self.done = True
        return self.done


@dataclass
class ControllerStats:
    generation: int = 0
    rebuilds_triggered: int = 0
    swaps_accepted: int = 0
    swaps_rejected: int = 0
    shadow_ticks: int = 0


class ShadowFilterController:
    """Serves O(1) reads while guarding FPR drift with non-blocking shadow swaps."""

    def __init__(
        self,
        keys: Iterable[int],
        num_bits: int,
        num_segments: int = 64,
        fp_weight: float = 0.78,
        target_fpr: float = 0.05,
        fpr_margin: float = 0.06,
        cooldown_queries: int = 320,
        keys_per_tick: int = 256,
        min_improvement_margin: float = 0.015,
        blocking_mode: bool = False,
    ) -> None:
        self.sorted_keys = tuple(sorted(set(int(k) for k in keys)))
        self.num_bits = int(num_bits)
        self.num_segments = int(num_segments)
        self.fp_weight = float(fp_weight)
        self.keys_per_tick = int(keys_per_tick)
        self.min_improvement_margin = float(min_improvement_margin)
        self.blocking_mode = bool(blocking_mode)
        self.active_filter = build_static_cdf_filter(self.sorted_keys, self.num_bits, self.num_segments)
        self.heatmap = WorkloadHeatmap(self.sorted_keys, num_buckets=256)
        self.monitor = DriftMonitor(target_fpr=target_fpr, fpr_margin=fpr_margin, cooldown_queries=cooldown_queries)
        self.recent_empty_queries: deque[tuple[int, int]] = deque(maxlen=256)
        self.shadow_job: ShadowBuildJob | None = None
        self.stats = ControllerStats()

    def may_contain_range(self, lo: int, hi: int) -> bool:
        """Foreground query path; always reads active_filter directly."""
        return self.active_filter.may_contain_range(lo, hi)

    def _validate_and_swap(self, candidate: PiecewiseCDFRangeFilter) -> bool:
        if not self.recent_empty_queries:
            self.active_filter = candidate
            self.stats.generation += 1
            self.stats.swaps_accepted += 1
            self.monitor.reset_after_swap()
            return True
        active_fp = sum(1 for lo, hi in self.recent_empty_queries if self.active_filter.may_contain_range(lo, hi))
        cand_fp = sum(1 for lo, hi in self.recent_empty_queries if candidate.may_contain_range(lo, hi))
        n = float(len(self.recent_empty_queries))
        if (cand_fp / n) <= (active_fp / n) - self.min_improvement_margin:
            self.active_filter = candidate
            self.stats.generation += 1
            self.stats.swaps_accepted += 1
            self.monitor.reset_after_swap(backoff_multiplier=1.0)
            return True
        self.stats.swaps_rejected += 1
        self.monitor.reset_after_swap(backoff_multiplier=1.4)
        return False

    def record_outcome(self, lo: int, hi: int, filter_said_yes: bool, actually_present: bool) -> bool:
        """Record true SSTable lookup outcome and advance drift guard / shadow builder."""
        if not actually_present:
            self.recent_empty_queries.append((lo, hi))
            if filter_said_yes:
                self.heatmap.record_fp(lo, hi, weight=1.0)
            if self.shadow_job is None and len(self.sorted_keys) >= 2:
                should_rebuild = self.monitor.observe_empty(filter_said_yes)
                if should_rebuild:
                    self.monitor.rebuilds_done += 1
                    self.stats.rebuilds_triggered += 1
                    if self.blocking_mode:
                        cand = build_workload_aware_cdf_filter(
                            self.sorted_keys,
                            self.num_bits,
                            self.heatmap,
                            num_segments=self.num_segments,
                            fp_weight=self.fp_weight,
                        )
                        return self._validate_and_swap(cand)
                    self.shadow_job = ShadowBuildJob(
                        self.sorted_keys,
                        self.num_bits,
                        self.heatmap,
                        num_segments=self.num_segments,
                        fp_weight=self.fp_weight,
                    )
        else:
            self.monitor.queries_since_swap += 1
        return False

    def advance_background(self, ticks: int = 1) -> bool:
        """Run bounded background build work outside the foreground read latency path."""
        if self.shadow_job is None:
            return False
        swapped = False
        for _ in range(max(1, ticks)):
            self.stats.shadow_ticks += 1
            if self.shadow_job.step(self.keys_per_tick):
                cand = self.shadow_job.candidate
                self.shadow_job = None
                swapped = self._validate_and_swap(cand)
                break
        return swapped


# --- Comparison Baselines (equal bit budget, zero false negatives) ---


class PointBloomBaseline:
    """Standard Bloom filter supporting range queries via conservative width-bounded enumeration."""

    def __init__(self, keys: Iterable[int], num_bits: int, max_enum_width: int = 64) -> None:
        key_list = sorted(set(int(k) for k in keys))
        self.num_bits = max(8, int(num_bits))
        self.max_enum_width = int(max_enum_width)
        n = max(1, len(key_list))
        self.num_hashes = max(1, min(12, int(round((self.num_bits / n) * math.log(2)))))
        self.words = array("Q", [0]) * ((self.num_bits + 63) >> 6)
        for k in key_list:
            h1, h2 = _hash_pair(k, seed=1)
            for i in range(self.num_hashes):
                pos = (h1 + i * h2) % self.num_bits
                self.words[pos >> 6] |= 1 << (pos & 63)

    def memory_bytes(self) -> int:
        return len(self.words) * 8

    def _has_point(self, k: int) -> bool:
        h1, h2 = _hash_pair(k, seed=1)
        for i in range(self.num_hashes):
            pos = (h1 + i * h2) % self.num_bits
            if not (self.words[pos >> 6] & (1 << (pos & 63))):
                return False
        return True

    def may_contain_range(self, lo: int, hi: int) -> bool:
        if lo > hi:
            return False
        if (hi - lo + 1) > self.max_enum_width:
            return True
        for k in range(lo, hi + 1):
            if self._has_point(k):
                return True
        return False


class PrefixBloomBaseline:
    """Fixed-shift prefix Bloom filter; falls back to True when range crosses prefix boundary."""

    def __init__(self, keys: Iterable[int], num_bits: int, prefix_shift: int = 12) -> None:
        prefixes = sorted(set(int(k) >> prefix_shift for k in keys))
        self.num_bits = max(8, int(num_bits))
        self.prefix_shift = int(prefix_shift)
        n = max(1, len(prefixes))
        self.num_hashes = max(1, min(12, int(round((self.num_bits / n) * math.log(2)))))
        self.words = array("Q", [0]) * ((self.num_bits + 63) >> 6)
        for p in prefixes:
            h1, h2 = _hash_pair(p, seed=2)
            for i in range(self.num_hashes):
                pos = (h1 + i * h2) % self.num_bits
                self.words[pos >> 6] |= 1 << (pos & 63)

    def memory_bytes(self) -> int:
        return len(self.words) * 8

    def may_contain_range(self, lo: int, hi: int) -> bool:
        if lo > hi:
            return False
        p_lo = lo >> self.prefix_shift
        p_hi = hi >> self.prefix_shift
        if p_lo != p_hi:
            return True
        h1, h2 = _hash_pair(p_lo, seed=2)
        for i in range(self.num_hashes):
            pos = (h1 + i * h2) % self.num_bits
            if not (self.words[pos >> 6] & (1 << (pos & 63))):
                return False
        return True
