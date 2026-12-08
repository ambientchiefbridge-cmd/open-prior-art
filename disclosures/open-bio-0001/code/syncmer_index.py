# Copyright 2026 ambientchiefbridge-cmd
# Licensed under the Apache License, Version 2.0 (see repository LICENSE).
"""Window-Rescue Open-Syncmer Indexer and Memory-Mapped Quotient Filter.

Implements:
1. Canonical 2-bit DNA k-mer/s-mer rolling hashing (strand-invariant).
2. Tier-1 centered open syncmers (k=19, s=9, t=5) with strict d_min >= 6 bp
   minimum inter-seed spacing.
3. Tier-2 stateless sliding-window rescue guard (w_guard=22) ensuring strict
   worst-case inter-seed gap <= w_guard and exact Pigeonhole hit survival
   guarantees under bounded substitution errors.
4. CompactBitvector with 256-bit superblock popcount rank1 directory.
5. MmapQuotientIndex storing remainders, packed metadata bitvectors, and LCA
   taxon IDs with read-only mmap querying and CRC32 header verification.
6. StreamingSyncmerClassifier operating in O(read_len) RAM.
"""
from __future__ import annotations

from array import array
from collections import Counter
from dataclasses import dataclass
import math
import mmap
import os
from pathlib import Path
import struct
import zlib
from typing import Iterable

import numpy as np

MAGIC = b"OSQF0001"
# magic(8) + version(H) + k(B) + s(B) + t(B) + w_guard(B) + q_bits(B) + r_bits(B)
# + n_slots(I) + n_items(I) + header_crc32(I)
HEADER_FMT = "<8sHBBBBBBIII"
HEADER_SIZE = struct.calcsize(HEADER_FMT)
assert HEADER_SIZE == 28

_BASE_LUT = np.full(256, -1, dtype=np.int8)
for _ch, _val in ((ord("A"), 0), (ord("a"), 0), (ord("C"), 1), (ord("c"), 1), (ord("G"), 2), (ord("g"), 2), (ord("T"), 3), (ord("t"), 3)):
    _BASE_LUT[_ch] = _val

_COMP_STR_TRANS = str.maketrans("ACGTacgt", "TGCAtgca")


def reverse_complement(seq: str) -> str:
    """Return DNA reverse complement, preserving ambiguity bases as 'N'."""
    out = []
    for ch in reversed(seq):
        if ch in "ACGTacgt":
            out.append(ch.translate(_COMP_STR_TRANS))
        else:
            out.append("N")
    return "".join(out)


def splitmix64(x: int) -> int:
    """Deterministic 64-bit SplitMix64 bijection."""
    x = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = x
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF


def _revcomp_2bit(code: int, length: int) -> int:
    """Reverse complement of a 2-bit encoded sequence of given length."""
    rc = 0
    c = code
    for _ in range(length):
        rc = (rc << 2) | ((c & 3) ^ 3)
        c >>= 2
    return rc


def _encode_seq_bytes(seq: str) -> np.ndarray:
    raw = np.frombuffer(seq.encode("ascii", errors="replace"), dtype=np.uint8)
    return _BASE_LUT[raw]


class OpenSyncmerExtractor:
    """Two-tier Window-Rescue Open-Syncmer extractor with strand invariance."""

    def __init__(self, k: int = 19, s: int = 9, t: int = 5, w_guard: int | None = 22) -> None:
        if k < 5 or k > 31:
            raise ValueError("k must be in [5, 31] for 64-bit 2-bit encoding")
        if s < 3 or s >= k:
            raise ValueError("s must satisfy 3 <= s < k")
        l_win = k - s + 1
        if t < 0 or t >= l_win:
            raise ValueError(f"t must be in [0, {l_win - 1}]")
        if w_guard is not None and w_guard < 1:
            raise ValueError("w_guard must be >= 1 when enabled")
        self.k = k
        self.s = s
        self.t = t
        self.l_win = l_win
        self.w_guard = w_guard
        self._k_mask = (1 << (2 * k)) - 1
        self._s_mask = (1 << (2 * s)) - 1
        self._s_shift = 2 * (s - 1)
        self._k_shift = 2 * (k - 1)

    def exact_min_gap(self) -> int:
        """Exact minimum spacing between adjacent Tier-1 open syncmers (without ties)."""
        return min(self.t, self.l_win - 1 - self.t) + 1

    def pigeonhole_max_guaranteed_errors(self, read_len: int) -> int:
        """Largest integer e such that any read_len-bp read with e substitutions
        is mathematically guaranteed at least one intact k-mer window of length w_guard.
        """
        if self.w_guard is None:
            return 0
        if read_len < self.k + self.w_guard - 1:
            return -1
        m_kmers = read_len - self.k + 1
        max_e = 0
        for e in range(0, read_len // self.k + 2):
            intact = m_kmers - e * self.k
            if intact <= 0:
                break
            longest_run = math.ceil(intact / (e + 1))
            if longest_run >= self.w_guard:
                max_e = e
            else:
                break
        return max_e

    def _process_acgt_run(self, bases: np.ndarray, offset: int) -> tuple[list[tuple[int, int]], list[int], list[int]]:
        """Process a contiguous ACGT run and return selected (pos, canon_khash) plus Tier-1/2 stats."""
        n = len(bases)
        k, s, t, l_win = self.k, self.s, self.t, self.l_win
        if n < k:
            return [], [], []

        k_mask = self._k_mask
        s_mask = self._s_mask
        k_shift = self._k_shift
        s_shift = self._s_shift

        # Compute all canonical s-mer ranks in the run
        n_smers = n - s + 1
        s_ranks = [0] * n_smers
        fwd_s = 0
        rc_s = 0
        for i in range(s - 1):
            b = int(bases[i])
            fwd_s = ((fwd_s << 2) | b) & s_mask
            rc_s = (rc_s >> 2) | ((b ^ 3) << s_shift)
        for i in range(n_smers):
            b = int(bases[i + s - 1])
            fwd_s = ((fwd_s << 2) | b) & s_mask
            rc_s = (rc_s >> 2) | ((b ^ 3) << s_shift)
            canon_s = fwd_s if fwd_s < rc_s else rc_s
            s_ranks[i] = splitmix64(canon_s ^ 0xA5A5A5A5A5A5A5A5)

        # Compute all canonical k-mer hashes and Tier-1 open syncmer flags
        n_kmers = n - k + 1
        k_hashes = [0] * n_kmers
        k_codes = [0] * n_kmers
        tier1 = [False] * n_kmers

        fwd_k = 0
        rc_k = 0
        for i in range(k - 1):
            b = int(bases[i])
            fwd_k = ((fwd_k << 2) | b) & k_mask
            rc_k = (rc_k >> 2) | ((b ^ 3) << k_shift)

        symmetric_t = (t * 2 == l_win - 1)
        for i in range(n_kmers):
            b = int(bases[i + k - 1])
            fwd_k = ((fwd_k << 2) | b) & k_mask
            rc_k = (rc_k >> 2) | ((b ^ 3) << k_shift)
            canon_k = fwd_k if fwd_k < rc_k else rc_k
            k_codes[i] = canon_k
            k_hashes[i] = splitmix64(canon_k ^ 0x5A5A5A5A5A5A5A5A)

            # Evaluate s-mer window in canonical orientation when symmetric_t holds
            # so ties (if any) are also 100% strand-invariant; check strict unique min at t.
            if symmetric_t and rc_k < fwd_k:
                # Reverse orientation: forward s-mer idx (i + l_win - 1 - j) corresponds to j
                base_idx = i + l_win - 1
                target_r = s_ranks[base_idx - t]
                is_unique_min = True
                for j in range(l_win):
                    if j == t:
                        continue
                    if s_ranks[base_idx - j] <= target_r:
                        is_unique_min = False
                        break
            else:
                target_r = s_ranks[i + t]
                is_unique_min = True
                for j in range(l_win):
                    if j == t:
                        continue
                    if s_ranks[i + j] <= target_r:
                        is_unique_min = False
                        break
            tier1[i] = is_unique_min

        selected = [False] * n_kmers
        for i in range(n_kmers):
            if tier1[i]:
                selected[i] = True

        # Tier-2: Stateless Sliding-Window Rescue Guard
        tier2_pos: list[int] = []
        tier1_pos = [offset + i for i in range(n_kmers) if tier1[i]]
        if self.w_guard is not None and n_kmers >= self.w_guard:
            wg = self.w_guard
            t1_count = sum(1 for idx in range(wg) if tier1[idx])
            rescued_set: set[int] = set()
            for start in range(n_kmers - wg + 1):
                if start > 0:
                    if tier1[start - 1]:
                        t1_count -= 1
                    if tier1[start + wg - 1]:
                        t1_count += 1
                if t1_count == 0:
                    # Pick minimum-hash canonical k-mer in [start, start + wg - 1].
                    # If canonical k-mers tie inside the window, select the minimum
                    # deterministic position in canonical window frame.
                    best_rank = (1 << 64)
                    best_j = start
                    tie = False
                    for j in range(start, start + wg):
                        rk = k_hashes[j]
                        if rk < best_rank:
                            best_rank = rk
                            best_j = j
                            tie = False
                        elif rk == best_rank:
                            tie = True
                    if tie:
                        # Symmetric tie-break across forward vs reverse window sequence
                        fwd_seq = [k_codes[j] for j in range(start, start + wg)]
                        rev_seq = fwd_seq[::-1]
                        if rev_seq < fwd_seq:
                            # Pick last occurrence so reverse complement picks mirrored index
                            for j in range(start + wg - 1, start - 1, -1):
                                if k_hashes[j] == best_rank:
                                    best_j = j
                                    break
                    if not selected[best_j]:
                        selected[best_j] = True
                        rescued_set.add(offset + best_j)
            tier2_pos = sorted(rescued_set)

        seeds = [(offset + i, k_hashes[i]) for i in range(n_kmers) if selected[i]]
        return seeds, tier1_pos, tier2_pos

    def extract_detailed(self, seq: str) -> dict[str, object]:
        """Extract canonical seed (pos, hash64) pairs plus Tier-1/Tier-2 breakdown."""
        arr = _encode_seq_bytes(seq)
        n = len(arr)
        all_seeds: list[tuple[int, int]] = []
        all_t1: list[int] = []
        all_t2: list[int] = []
        i = 0
        while i < n:
            if arr[i] < 0:
                i += 1
                continue
            j = i + 1
            while j < n and arr[j] >= 0:
                j += 1
            if j - i >= self.k:
                seeds, t1, t2 = self._process_acgt_run(arr[i:j], i)
                all_seeds.extend(seeds)
                all_t1.extend(t1)
                all_t2.extend(t2)
            i = j
        return {
            "seeds": all_seeds,
            "tier1_positions": all_t1,
            "tier2_positions": all_t2,
        }

    def extract(self, seq: str) -> list[tuple[int, int]]:
        """Extract canonical (position, 64-bit hash) pairs."""
        return self.extract_detailed(seq)["seeds"]  # type: ignore[return-value]

    def extract_hashes(self, seq: str) -> list[int]:
        """Extract ordered 64-bit canonical seed hashes for a sequence."""
        return [h for _, h in self.extract(seq)]


class MinimizerExtractor:
    """Canonical (w, k)-minimizer extractor for baseline comparison."""

    def __init__(self, k: int = 19, w: int = 21) -> None:
        self.k = k
        self.w = w
        self._k_mask = (1 << (2 * k)) - 1
        self._k_shift = 2 * (k - 1)

    def extract(self, seq: str) -> list[tuple[int, int]]:
        arr = _encode_seq_bytes(seq)
        n = len(arr)
        seeds: list[tuple[int, int]] = []
        i = 0
        while i < n:
            if arr[i] < 0:
                i += 1
                continue
            j = i + 1
            while j < n and arr[j] >= 0:
                j += 1
            if j - i >= self.k:
                sub = arr[i:j]
                n_kmers = len(sub) - self.k + 1
                k_hashes = [0] * n_kmers
                k_codes = [0] * n_kmers
                fwd_k = 0
                rc_k = 0
                for idx in range(self.k - 1):
                    b = int(sub[idx])
                    fwd_k = ((fwd_k << 2) | b) & self._k_mask
                    rc_k = (rc_k >> 2) | ((b ^ 3) << self._k_shift)
                for idx in range(n_kmers):
                    b = int(sub[idx + self.k - 1])
                    fwd_k = ((fwd_k << 2) | b) & self._k_mask
                    rc_k = (rc_k >> 2) | ((b ^ 3) << self._k_shift)
                    canon_k = fwd_k if fwd_k < rc_k else rc_k
                    k_codes[idx] = canon_k
                    k_hashes[idx] = splitmix64(canon_k ^ 0x5A5A5A5A5A5A5A5A)

                win = min(self.w, n_kmers)
                chosen: set[int] = set()
                for start in range(n_kmers - win + 1):
                    best_rk = (1 << 64)
                    best_p = start
                    tie = False
                    for p in range(start, start + win):
                        if k_hashes[p] < best_rk:
                            best_rk = k_hashes[p]
                            best_p = p
                            tie = False
                        elif k_hashes[p] == best_rk:
                            tie = True
                    if tie:
                        fwd_seq = [k_codes[p] for p in range(start, start + win)]
                        if fwd_seq[::-1] < fwd_seq:
                            for p in range(start + win - 1, start - 1, -1):
                                if k_hashes[p] == best_rk:
                                    best_p = p
                                    break
                    chosen.add(best_p)
                for p in sorted(chosen):
                    seeds.append((i + p, k_hashes[p]))
            i = j
        return seeds


def extract_dense_kmers(seq: str, k: int = 19) -> list[tuple[int, int]]:
    """Extract every canonical k-mer hash in a sequence (dense baseline)."""
    arr = _encode_seq_bytes(seq)
    n = len(arr)
    k_mask = (1 << (2 * k)) - 1
    k_shift = 2 * (k - 1)
    seeds: list[tuple[int, int]] = []
    i = 0
    while i < n:
        if arr[i] < 0:
            i += 1
            continue
        j = i + 1
        while j < n and arr[j] >= 0:
            j += 1
        if j - i >= k:
            sub = arr[i:j]
            fwd_k = 0
            rc_k = 0
            for idx in range(k - 1):
                b = int(sub[idx])
                fwd_k = ((fwd_k << 2) | b) & k_mask
                rc_k = (rc_k >> 2) | ((b ^ 3) << k_shift)
            for idx in range(len(sub) - k + 1):
                b = int(sub[idx + k - 1])
                fwd_k = ((fwd_k << 2) | b) & k_mask
                rc_k = (rc_k >> 2) | ((b ^ 3) << k_shift)
                canon_k = fwd_k if fwd_k < rc_k else rc_k
                seeds.append((i + idx, splitmix64(canon_k ^ 0x5A5A5A5A5A5A5A5A)))
        i = j
    return seeds


class CompactBitvector:
    """Packed bitvector with 256-bit rank1 superblock directory."""

    SUPERBLOCK_BITS = 256
    SUPERBLOCK_BYTES = 32

    def __init__(self, n_bits: int, raw: bytearray | bytes | None = None) -> None:
        self.n_bits = n_bits
        self.n_bytes = (n_bits + 7) // 8
        if raw is None:
            self._buf: bytearray | memoryview | bytes = bytearray(self.n_bytes)
        else:
            self._buf = raw
        self._superblocks: array[int] | None = None

    def get(self, idx: int) -> int:
        return (self._buf[idx >> 3] >> (idx & 7)) & 1

    def set(self, idx: int, val: int) -> None:
        if not isinstance(self._buf, bytearray):
            raise TypeError("Read-only CompactBitvector cannot be mutated")
        byte_i = idx >> 3
        bit_m = 1 << (idx & 7)
        if val:
            self._buf[byte_i] |= bit_m
        else:
            self._buf[byte_i] &= ~bit_m
        self._superblocks = None

    def build_rank_directory(self) -> array[int]:
        """Precompute cumulative popcount at every 256-bit superblock boundary."""
        n_sb = (self.n_bits + self.SUPERBLOCK_BITS - 1) // self.SUPERBLOCK_BITS + 1
        sb = array("I", [0]) * n_sb
        total = 0
        buf = self._buf
        sb_bytes = self.SUPERBLOCK_BYTES
        for b_idx in range(n_sb - 1):
            sb[b_idx] = total
            start = b_idx * sb_bytes
            end = min(self.n_bytes, start + sb_bytes)
            for j in range(start, end):
                total += buf[j].bit_count()
        sb[n_sb - 1] = total
        self._superblocks = sb
        return sb

    def rank1(self, pos: int) -> int:
        """Return number of 1-bits in [0, pos) in O(1) time."""
        if pos <= 0:
            return 0
        if pos > self.n_bits:
            pos = self.n_bits
        if self._superblocks is None:
            self.build_rank_directory()
        assert self._superblocks is not None
        sb_idx = pos >> 8
        count = self._superblocks[sb_idx]
        start_byte = sb_idx * self.SUPERBLOCK_BYTES
        full_bytes = pos >> 3
        buf = self._buf
        for j in range(start_byte, full_bytes):
            count += buf[j].bit_count()
        rem_bits = pos & 7
        if rem_bits:
            mask = (1 << rem_bits) - 1
            count += (buf[full_bytes] & mask).bit_count()
        return count

    def total_ones(self) -> int:
        return self.rank1(self.n_bits)

    def raw_bytes(self) -> bytes:
        if isinstance(self._buf, bytes):
            return self._buf
        return bytes(self._buf)


def compute_lca(tax_a: int, tax_b: int, parent_map: dict[int, int]) -> int:
    """Compute lowest common ancestor in a rooted integer taxonomy tree."""
    if tax_a == 0:
        return tax_b
    if tax_b == 0:
        return tax_a
    if tax_a == tax_b:
        return tax_a
    ancestors_a: set[int] = set()
    cur = tax_a
    while cur > 0:
        ancestors_a.add(cur)
        nxt = parent_map.get(cur, 0)
        if nxt == cur:
            break
        cur = nxt
    cur = tax_b
    while cur > 0:
        if cur in ancestors_a:
            return cur
        nxt = parent_map.get(cur, 0)
        if nxt == cur:
            break
        cur = nxt
    return 1  # Root node fallback


class MmapQuotientIndex:
    """Compact quotient filter index with packed bitvectors and read-only mmap support."""

    def __init__(
        self,
        q_bits: int,
        r_bits: int = 16,
        k: int = 19,
        s: int = 9,
        t: int = 5,
        w_guard: int = 22,
        taxonomy_parent: dict[int, int] | None = None,
    ) -> None:
        if r_bits != 16:
            raise ValueError("r_bits must be 16 for compact uint16 remainder layout")
        if q_bits < 4 or q_bits > 28:
            raise ValueError("q_bits must be in [4, 28]")
        self.q_bits = q_bits
        self.r_bits = r_bits
        self.k = k
        self.s = s
        self.t = t
        self.w_guard = w_guard
        self.n_slots = 1 << q_bits
        self._slot_mask = self.n_slots - 1
        self._rem_mask = (1 << r_bits) - 1
        self.n_items = 0
        self.taxonomy_parent: dict[int, int] = dict(taxonomy_parent or {})

        self.is_occupied = CompactBitvector(self.n_slots)
        self.is_continuation = CompactBitvector(self.n_slots)
        self.is_shifted = CompactBitvector(self.n_slots)
        self._remainders: bytearray | memoryview = bytearray(self.n_slots * 2)
        self._taxa: bytearray | memoryview = bytearray(self.n_slots * 2)
        self._rem_arr = memoryview(self._remainders).cast("H")
        self._tax_arr = memoryview(self._taxa).cast("H")
        self._file_obj = None
        self._mmap_obj: mmap.mmap | None = None
        self._mv_occ: memoryview | None = None
        self._mv_cont: memoryview | None = None
        self._mv_shift: memoryview | None = None
        self._read_only = False

    def __enter__(self) -> "MmapQuotientIndex":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def close(self) -> None:
        """Release all memoryviews, mmap handle, and file descriptor cleanly (Windows-safe)."""
        for bv_name in ("is_occupied", "is_continuation", "is_shifted"):
            bv = getattr(self, bv_name, None)
            if bv is not None:
                if isinstance(getattr(bv, "_buf", None), memoryview):
                    bv._buf = b""
        # Release cast views first, then slice views
        for attr in ("_rem_arr", "_tax_arr", "_remainders", "_taxa", "_mv_occ", "_mv_cont", "_mv_shift"):
            mv = getattr(self, attr, None)
            if isinstance(mv, memoryview):
                try:
                    mv.release()
                except Exception:
                    pass
            if hasattr(self, attr):
                setattr(self, attr, None)
        if self._mmap_obj is not None:
            self._mmap_obj.close()
            self._mmap_obj = None
        if self._file_obj is not None:
            self._file_obj.close()
            self._file_obj = None

    @classmethod
    def for_expected_items(
        cls,
        expected_items: int,
        max_load_factor: float = 0.65,
        taxonomy_parent: dict[int, int] | None = None,
        k: int = 19,
        s: int = 9,
        t: int = 5,
        w_guard: int = 22,
    ) -> "MmapQuotientIndex":
        needed = max(16, int(math.ceil(max(1, expected_items) / max_load_factor)))
        q_bits = max(4, (needed - 1).bit_length())
        return cls(
            q_bits=q_bits,
            r_bits=16,
            k=k,
            s=s,
            t=t,
            w_guard=w_guard,
            taxonomy_parent=taxonomy_parent,
        )

    def _split_hash(self, h: int) -> tuple[int, int]:
        rem = h & self._rem_mask
        quot = (h >> self.r_bits) & self._slot_mask
        return quot, rem

    def _is_empty_slot(self, idx: int) -> bool:
        return (
            self.is_occupied.get(idx) == 0
            and self.is_continuation.get(idx) == 0
            and self.is_shifted.get(idx) == 0
        )

    def _find_cluster_start(self, quot: int) -> int:
        b = quot
        steps = 0
        while self.is_shifted.get(b):
            b = (b - 1) & self._slot_mask
            steps += 1
            if steps >= self.n_slots:
                raise RuntimeError("Quotient filter completely full; cluster wraparound overflow")
        return b

    def _find_run_start(self, quot: int) -> int:
        b = self._find_cluster_start(quot)
        s = b
        q_cur = b
        mask = self._slot_mask
        while q_cur != quot:
            # Skip remainder of current run
            s = (s + 1) & mask
            while self.is_continuation.get(s):
                s = (s + 1) & mask
            # Advance canonical pointer to next occupied bucket
            q_cur = (q_cur + 1) & mask
            while not self.is_occupied.get(q_cur):
                q_cur = (q_cur + 1) & mask
        return s

    def lookup_hash(self, h: int) -> int:
        """Return stored taxon_id for 64-bit hash h, or 0 if absent."""
        quot, rem = self._split_hash(h)
        if not self.is_occupied.get(quot):
            return 0
        s = self._find_run_start(quot)
        mask = self._slot_mask
        rem_arr = self._rem_arr
        while True:
            cur_rem = rem_arr[s]
            if cur_rem == rem:
                return int(self._tax_arr[s])
            if cur_rem > rem:
                return 0
            s = (s + 1) & mask
            if not self.is_continuation.get(s):
                return 0

    def insert_hash(self, h: int, taxon_id: int) -> None:
        """Insert a 64-bit seed hash with taxonomic LCA merge on duplicates."""
        if self._read_only:
            raise TypeError("Cannot insert into read-only mmap index")
        if taxon_id <= 0 or taxon_id > 65535:
            raise ValueError("taxon_id must be in [1, 65535]")
        if self.n_items >= self.n_slots - 1:
            raise OverflowError("MmapQuotientIndex is at slot capacity")

        quot, rem = self._split_hash(h)
        mask = self._slot_mask

        # Case 1: canonical slot completely empty
        if self._is_empty_slot(quot):
            self.is_occupied.set(quot, 1)
            self.is_continuation.set(quot, 0)
            self.is_shifted.set(quot, 0)
            self._rem_arr[quot] = rem
            self._tax_arr[quot] = taxon_id
            self.n_items += 1
            return

        was_occupied = bool(self.is_occupied.get(quot))
        if not was_occupied:
            # Find cluster start before setting is_occupied[quot]
            b = self._find_cluster_start(quot)
            self.is_occupied.set(quot, 1)
            s = b
            q_cur = b
            while q_cur != quot:
                s = (s + 1) & mask
                while self.is_continuation.get(s):
                    s = (s + 1) & mask
                q_cur = (q_cur + 1) & mask
                while not self.is_occupied.get(q_cur):
                    q_cur = (q_cur + 1) & mask
            # Insert new run head at s (cannot duplicate existing item since was_occupied=False)
            self._shift_right_and_write(
                pos=s,
                quot=quot,
                rem=rem,
                taxon_id=taxon_id,
                is_run_head=True,
                was_occupied=False,
            )
            self.n_items += 1
            return

        # Existing run for quot: search sorted run for duplicate or insertion slot
        run_start = self._find_run_start(quot)
        s = run_start
        while True:
            cur_rem = self._rem_arr[s]
            if cur_rem == rem:
                self._tax_arr[s] = compute_lca(int(self._tax_arr[s]), taxon_id, self.taxonomy_parent)
                return
            if cur_rem > rem:
                self._shift_right_and_write(
                    pos=s,
                    quot=quot,
                    rem=rem,
                    taxon_id=taxon_id,
                    is_run_head=(s == run_start),
                    was_occupied=True,
                )
                self.n_items += 1
                return
            nxt = (s + 1) & mask
            if not self.is_continuation.get(nxt):
                self._shift_right_and_write(
                    pos=nxt,
                    quot=quot,
                    rem=rem,
                    taxon_id=taxon_id,
                    is_run_head=False,
                    was_occupied=True,
                )
                self.n_items += 1
                return
            s = nxt

    def _shift_right_and_write(
        self,
        pos: int,
        quot: int,
        rem: int,
        taxon_id: int,
        is_run_head: bool,
        was_occupied: bool,
    ) -> None:
        mask = self._slot_mask
        empty = pos
        while not self._is_empty_slot(empty):
            empty = (empty + 1) & mask
            if empty == pos:
                raise OverflowError("Quotient filter full during shift")

        cur = empty
        while cur != pos:
            prev = (cur - 1) & mask
            self._rem_arr[cur] = self._rem_arr[prev]
            self._tax_arr[cur] = self._tax_arr[prev]
            self.is_continuation.set(cur, self.is_continuation.get(prev))
            self.is_shifted.set(cur, 1)
            cur = prev

        if was_occupied and is_run_head:
            # Former run head moved to (pos + 1) and is now a continuation
            nxt = (pos + 1) & mask
            self.is_continuation.set(nxt, 1)
            self.is_shifted.set(nxt, 1)

        self._rem_arr[pos] = rem
        self._tax_arr[pos] = taxon_id
        self.is_continuation.set(pos, 0 if is_run_head else 1)
        self.is_shifted.set(pos, 1 if pos != quot else 0)

    def build_rank_directories(self) -> None:
        self.is_occupied.build_rank_directory()
        self.is_continuation.build_rank_directory()
        self.is_shifted.build_rank_directory()

    def load_factor(self) -> float:
        return self.n_items / self.n_slots

    def byte_footprint(self) -> int:
        bv_bytes = self.is_occupied.n_bytes * 3
        return HEADER_SIZE + bv_bytes + (self.n_slots * 4)

    def save(self, path: str | Path) -> int:
        """Serialize quotient filter into a contiguous binary layout ready for mmap."""
        self.build_rank_directories()
        out_path = Path(path)
        occ_b = self.is_occupied.raw_bytes()
        cont_b = self.is_continuation.raw_bytes()
        shift_b = self.is_shifted.raw_bytes()
        rem_b = bytes(self._remainders)
        tax_b = bytes(self._taxa)
        payload = occ_b + cont_b + shift_b + rem_b + tax_b
        body_crc = zlib.crc32(payload) & 0xFFFFFFFF

        header_wo_crc = struct.pack(
            HEADER_FMT[:-1],
            MAGIC,
            1,
            self.k,
            self.s,
            self.t,
            self.w_guard,
            self.q_bits,
            self.r_bits,
            self.n_slots,
            self.n_items,
        )
        full_crc = zlib.crc32(header_wo_crc + struct.pack("<I", body_crc)) & 0xFFFFFFFF
        header = struct.pack(
            HEADER_FMT,
            MAGIC,
            1,
            self.k,
            self.s,
            self.t,
            self.w_guard,
            self.q_bits,
            self.r_bits,
            self.n_slots,
            self.n_items,
            full_crc,
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(header + payload)
        return len(header) + len(payload)

    @classmethod
    def open_mmap(
        cls,
        path: str | Path,
        taxonomy_parent: dict[int, int] | None = None,
        verify_crc: bool = True,
    ) -> "MmapQuotientIndex":
        """Open serialized quotient filter read-only via zero-copy mmap."""
        fpath = Path(path)
        fobj = fpath.open("rb")
        mm: mmap.mmap | None = None
        try:
            fsize = os.fstat(fobj.fileno()).st_size
            if fsize < HEADER_SIZE:
                raise ValueError("Corrupted OSQF index: file shorter than header")
            mm = mmap.mmap(fobj.fileno(), 0, access=mmap.ACCESS_READ)
            magic, ver, k, s, t, w_guard, q_bits, r_bits, n_slots, n_items, stored_crc = struct.unpack(
                HEADER_FMT, mm[:HEADER_SIZE]
            )
            if magic != MAGIC or ver != 1:
                raise ValueError(f"Invalid OSQF magic/version: {magic!r}, v{ver}")
            if n_slots != (1 << q_bits) or r_bits != 16:
                raise ValueError("Corrupted OSQF dimensions")

            bv_len = (n_slots + 7) // 8
            expected_size = HEADER_SIZE + bv_len * 3 + n_slots * 4
            if fsize != expected_size:
                raise ValueError(f"OSQF size mismatch: expected {expected_size}, got {fsize}")

            if verify_crc:
                with memoryview(mm) as mv_all:
                    with mv_all[HEADER_SIZE:] as mv_body:
                        body_crc = zlib.crc32(mv_body) & 0xFFFFFFFF
                header_wo_crc = mm[: HEADER_SIZE - 4]
                calc_crc = zlib.crc32(header_wo_crc + struct.pack("<I", body_crc)) & 0xFFFFFFFF
                if calc_crc != stored_crc:
                    raise ValueError(f"OSQF CRC32 mismatch: expected {stored_crc:#x}, got {calc_crc:#x}")

            obj = cls.__new__(cls)
            obj.q_bits = q_bits
            obj.r_bits = r_bits
            obj.k = k
            obj.s = s
            obj.t = t
            obj.w_guard = w_guard
            obj.n_slots = n_slots
            obj._slot_mask = n_slots - 1
            obj._rem_mask = (1 << r_bits) - 1
            obj.n_items = n_items
            obj.taxonomy_parent = dict(taxonomy_parent or {})
            obj._file_obj = fobj
            obj._mmap_obj = mm
            obj._read_only = True

            off = HEADER_SIZE
            with memoryview(mm) as mv_root:
                obj._mv_occ = mv_root[off : off + bv_len]
                off += bv_len
                obj._mv_cont = mv_root[off : off + bv_len]
                off += bv_len
                obj._mv_shift = mv_root[off : off + bv_len]
                off += bv_len
                obj._remainders = mv_root[off : off + n_slots * 2]
                off += n_slots * 2
                obj._taxa = mv_root[off : off + n_slots * 2]

            obj.is_occupied = CompactBitvector(n_slots, obj._mv_occ)
            obj.is_continuation = CompactBitvector(n_slots, obj._mv_cont)
            obj.is_shifted = CompactBitvector(n_slots, obj._mv_shift)
            obj._rem_arr = obj._remainders.cast("H")
            obj._tax_arr = obj._taxa.cast("H")
            return obj
        except Exception:
            if mm is not None:
                mm.close()
            fobj.close()
            raise


@dataclass(frozen=True)
class ClassificationResult:
    taxon_id: int
    total_seeds: int
    matched_seeds: int
    winning_score: float
    second_score: float


class StreamingSyncmerClassifier:
    """Streaming O(read_len)-memory taxonomic read classifier with LCA scoring."""

    def __init__(
        self,
        index: MmapQuotientIndex,
        extractor: OpenSyncmerExtractor,
        min_hits: int = 2,
        min_margin_ratio: float = 0.55,
    ) -> None:
        self.index = index
        self.extractor = extractor
        self.min_hits = min_hits
        self.min_margin_ratio = min_margin_ratio

        # Precompute depth for each taxon node for specificity weighting
        self._depth: dict[int, int] = {0: 0}
        for tid in set(index.taxonomy_parent.keys()) | set(index.taxonomy_parent.values()):
            d = 0
            cur = tid
            seen: set[int] = set()
            while cur > 0 and cur not in seen:
                seen.add(cur)
                d += 1
                nxt = index.taxonomy_parent.get(cur, 0)
                if nxt == cur or nxt == 0:
                    break
                cur = nxt
            self._depth[tid] = d

    def _root_to_node_path(self, tid: int) -> list[int]:
        path: list[int] = []
        cur = tid
        seen: set[int] = set()
        while cur > 0 and cur not in seen:
            seen.add(cur)
            path.append(cur)
            nxt = self.index.taxonomy_parent.get(cur, 0)
            if nxt == cur or nxt == 0:
                break
            cur = nxt
        return path

    def classify_read(self, read_seq: str) -> ClassificationResult:
        hashes = self.extractor.extract_hashes(read_seq)
        total_seeds = len(hashes)
        if total_seeds == 0:
            return ClassificationResult(0, 0, 0, 0.0, 0.0)

        leaf_or_node_hits: Counter[int] = Counter()
        matched = 0
        lookup = self.index.lookup_hash
        for h in hashes:
            tid = lookup(h)
            if tid > 0:
                matched += 1
                leaf_or_node_hits[tid] += 1

        if matched < self.min_hits:
            return ClassificationResult(0, total_seeds, matched, 0.0, 0.0)

        # Standard Kraken-style root-to-taxon path scoring over hit nodes:
        # every hit on an ancestor along path(tid) supports tid, while deeper
        # specificity breaks ties when no competing non-ancestor branch exists.
        path_scores: dict[int, float] = {}
        for tid in leaf_or_node_hits:
            path = self._root_to_node_path(tid)
            path_scores[tid] = float(sum(leaf_or_node_hits[anc] for anc in path))

        ranked = sorted(
            ((path_scores[tid], self._depth.get(tid, 1), leaf_or_node_hits[tid], tid) for tid in leaf_or_node_hits),
            reverse=True,
        )
        best_score, _, _, best_tid = ranked[0]
        best_path = set(self._root_to_node_path(best_tid))

        # Strongest competing candidate that is NOT already an ancestor of best_tid
        non_ancestor_competitors = [
            row for row in ranked[1:] if row[3] not in best_path
        ]
        second_score = non_ancestor_competitors[0][0] if non_ancestor_competitors else 0.0

        # If a competing branch carries substantial exclusive evidence, step up to LCA
        if non_ancestor_competitors:
            comp_tid = non_ancestor_competitors[0][3]
            lca_tid = compute_lca(best_tid, comp_tid, self.index.taxonomy_parent)
            lca_path = set(self._root_to_node_path(lca_tid))
            # Count hits strictly below LCA on each side
            best_below = sum(
                leaf_or_node_hits[n] for n in best_path if n not in lca_path
            )
            comp_below = sum(
                leaf_or_node_hits[n]
                for n in self._root_to_node_path(comp_tid)
                if n not in lca_path
            )
            denom = best_below + comp_below
            if denom > 0 and (best_below / denom) < self.min_margin_ratio:
                return ClassificationResult(lca_tid, total_seeds, matched, best_score, second_score)

        return ClassificationResult(best_tid, total_seeds, matched, best_score, second_score)

    def classify_stream(self, reads: Iterable[str]) -> list[ClassificationResult]:
        return [self.classify_read(r) for r in reads]
