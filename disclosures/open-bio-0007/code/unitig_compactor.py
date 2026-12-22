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
"""Streaming De Bruijn graph unitig compactor with Bloom false-edge pruning.

Implements a pure Python 3.12+ standard-library four-pass bounded-memory unitig
compactor for reference-free DNA assembly:

1. Pass 1 (Counting Bloom pre-filter): streams reads through an O(1) rolling
   2-bit canonical k-mer encoder into a packed 4-bit saturating counting Bloom
   filter using conservative updates (zero false negatives for solid k-mers).
2. Pass 2 (Partitioned solid extraction): partitions candidate k-mers into
   deterministic hash buckets, counting only CBF-passing k-mers one bucket at
   a time and inserting exact solid k-mers (count >= min_abundance) into a
   packed 1-bit solid Bloom filter (SBF).
3. Pass 3 (Partitioned deterministic false-edge pruning): per partition p,
   recovers exact solid set S_p while marking SBF-positive read false positives
   (< min_abundance), inspects all 8 directed 1-step neighbors of every u in S_p
   in O(1) via paired (fwd, rev) shifts, and counts any cross-partition
   SBF-positive candidates across reads with zero neighbor expansion. Any
   candidate with exact count < min_abundance enters the critical false-positive
   set cFP, making membership queries exact on all read k-mers and all 1-step
   neighbors of solid k-mers.
4. Pass 4 (Partitioned deduplicated branching-node and window-minimum cycle
   compaction): visits each solid canonical k-mer once per strand via bounded
   per-partition seen sets, uses zero-allocation degree probes and alternating
   bidirectional local-minimum checks to collect start seeds and isolated
   cycles, then compacts canonical unitigs deterministically.

Also provides ExactHashDBGCompactor (exact dict baseline),
UnprunedBloomDBGCompactor (ablation without Pass 3 cFP pruning), and a
deterministic synthetic DNA read generator (zero real biological or clinical
data).
"""
from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
import random
import time

_BASE_TO_BIT = {"A": 0, "C": 1, "G": 2, "T": 3, "a": 0, "c": 1, "g": 2, "t": 3}
_BIT_TO_BASE = ("A", "C", "G", "T")
_COMP_TABLE = str.maketrans("ACGTacgt", "TGCAtgca")
_MASK64 = (1 << 64) - 1


@dataclass(frozen=True)
class CompactorParams:
    """Operating parameters for streaming Bloom-pruned unitig compaction."""

    k: int = 21
    min_abundance: int = 3
    cbf_counters: int = 262_144
    cbf_hashes: int = 4
    sbf_bits: int = 131_072
    sbf_hashes: int = 5
    num_partitions: int = 8
    cycle_window_radius: int = 32

    def __post_init__(self) -> None:
        if self.k < 3 or self.k > 31 or self.k % 2 == 0:
            raise ValueError("k must be an odd integer in [3, 31]")
        if self.min_abundance < 1 or self.min_abundance > 15:
            raise ValueError("min_abundance must lie in [1, 15] for 4-bit CBF counters")
        if self.cbf_counters < 16 or self.cbf_counters % 2 != 0:
            raise ValueError("cbf_counters must be an even integer >= 16")
        if self.cbf_hashes < 1 or self.cbf_hashes > 12:
            raise ValueError("cbf_hashes must lie in [1, 12]")
        if self.sbf_bits < 64 or self.sbf_bits % 8 != 0:
            raise ValueError("sbf_bits must be a multiple of 8 and >= 64")
        if self.sbf_hashes < 1 or self.sbf_hashes > 12:
            raise ValueError("sbf_hashes must lie in [1, 12]")
        if self.num_partitions < 1 or self.num_partitions > 256:
            raise ValueError("num_partitions must lie in [1, 256]")
        if self.cycle_window_radius < 1 or self.cycle_window_radius > 512:
            raise ValueError("cycle_window_radius must lie in [1, 512]")


@dataclass(frozen=True)
class CompactionResult:
    """Unitig output and instrumentation counters for one compaction run."""

    method: str
    unitigs: tuple[str, ...]
    solid_kmers: int
    cbf_pass_unique: int
    cfp_pruned: int
    start_seeds: int
    isolated_cycles: int
    cbf_bytes: int
    sbf_bytes: int
    total_bp: int
    n50: int
    runtime_s: float


def hash64(x: int) -> int:
    """SplitMix64 deterministic 64-bit mixing hash."""
    z = (x + 0x9E3779B97F4A7C15) & _MASK64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
    return (z ^ (z >> 31)) & _MASK64


def _hash_pair(x: int) -> tuple[int, int]:
    h1 = ((x ^ 0x9E3779B97F4A7C15) * 0xBF58476D1CE4E5B9) & _MASK64
    h1 ^= h1 >> 30
    h2 = (((x ^ 0xD6E8FEB86659FD93) * 0x94D049BB133111EB) & _MASK64)
    h2 = (h2 ^ (h2 >> 29)) | 1
    return h1, h2


def partition_of(canon_kmer: int, num_partitions: int) -> int:
    """Deterministic partition index in [0, num_partitions)."""
    if num_partitions == 1:
        return 0
    return ((((canon_kmer ^ 0xA5A5A5A55A5A5A5A) * 0x9E3779B97F4A7C15) & _MASK64) >> 32) % num_partitions


def revcomp_seq(seq: str) -> str:
    """Return reverse complement of an ACGT DNA string."""
    return seq.translate(_COMP_TABLE)[::-1]


def canonical_seq(seq: str) -> str:
    """Return lexicographically smaller of seq and its reverse complement."""
    rc = revcomp_seq(seq)
    return seq if seq <= rc else rc


def encode_kmer(seq: str) -> int:
    """Encode an ACGT k-mer into a 2-bit MSB-first integer."""
    val = 0
    for ch in seq:
        b = _BASE_TO_BIT.get(ch)
        if b is None:
            raise ValueError(f"Non-ACGT base encountered: {ch!r}")
        val = (val << 2) | b
    return val


def decode_kmer(code: int, k: int) -> str:
    """Decode a 2-bit MSB-first integer back into an ACGT k-mer string."""
    chars = ["A"] * k
    v = code
    for i in range(k - 1, -1, -1):
        chars[i] = _BIT_TO_BASE[v & 3]
        v >>= 2
    return "".join(chars)


def revcomp_kmer(code: int, k: int) -> int:
    """Compute the 2-bit reverse complement of an encoded k-mer."""
    rc = 0
    v = code
    for _ in range(k):
        rc = (rc << 2) | ((v & 3) ^ 3)
        v >>= 2
    return rc


def canonical_kmer(code: int, k: int) -> int:
    """Return min(code, revcomp_kmer(code, k))."""
    rc = revcomp_kmer(code, k)
    return code if code < rc else rc


def iter_oriented_kmers(read: str, k: int) -> Iterator[tuple[int, int]]:
    """Yield (forward, revcomp) 2-bit k-mers in O(1) per base; reset on non-ACGT."""
    mask = (1 << (2 * k)) - 1
    shift = 2 * (k - 1)
    fwd = 0
    rev = 0
    run = 0
    base_map = _BASE_TO_BIT
    for ch in read:
        b = base_map.get(ch)
        if b is None:
            fwd = 0
            rev = 0
            run = 0
            continue
        fwd = ((fwd << 2) | b) & mask
        rev = (rev >> 2) | ((3 ^ b) << shift)
        run += 1
        if run >= k:
            yield fwd, rev


def iter_canonical_kmers(read: str, k: int) -> Iterator[int]:
    """Yield canonical 2-bit k-mers from read in O(1) per base."""
    for fwd, rev in iter_oriented_kmers(read, k):
        yield fwd if fwd < rev else rev


class CountingBloomFilter4Bit:
    """Packed 4-bit saturating counting Bloom filter with conservative update."""

    def __init__(self, num_counters: int, num_hashes: int) -> None:
        if num_counters < 2 or num_counters % 2 != 0:
            raise ValueError("num_counters must be an even integer >= 2")
        if num_hashes < 1:
            raise ValueError("num_hashes must be >= 1")
        self.num_counters = num_counters
        self.num_hashes = num_hashes
        self._buf = bytearray(num_counters // 2)

    @property
    def nbytes(self) -> int:
        return len(self._buf)

    def add(self, key: int, conservative: bool = True) -> int:
        """Increment counters using conservative update (or standard) and return new min."""
        h1, h2 = _hash_pair(key)
        m = self.num_counters
        nh = self.num_hashes
        buf = self._buf
        idxs: list[int] = []
        vals: list[int] = []
        min_val = 15
        for i in range(nh):
            idx = (h1 + i * h2) % m
            bv = buf[idx >> 1]
            v = (bv >> 4) & 0x0F if (idx & 1) else (bv & 0x0F)
            idxs.append(idx)
            vals.append(v)
            if v < min_val:
                min_val = v
        if min_val >= 15:
            return 15
        for idx, v in zip(idxs, vals):
            if v >= 15:
                continue
            if conservative and v != min_val:
                continue
            bi = idx >> 1
            bv = buf[bi]
            if idx & 1:
                buf[bi] = (bv & 0x0F) | ((v + 1) << 4)
            else:
                buf[bi] = (bv & 0xF0) | (v + 1)
        return min_val + 1

    def estimate(self, key: int) -> int:
        """Return minimum saturating counter across probe slots (never undercounts)."""
        h1, h2 = _hash_pair(key)
        m = self.num_counters
        nh = self.num_hashes
        buf = self._buf
        min_val = 15
        for i in range(nh):
            idx = (h1 + i * h2) % m
            bv = buf[idx >> 1]
            v = (bv >> 4) & 0x0F if (idx & 1) else (bv & 0x0F)
            if v < min_val:
                min_val = v
                if min_val == 0:
                    return 0
        return min_val


class SolidBloomFilter:
    """Packed 1-bit Bloom filter for exact solid k-mers."""

    def __init__(self, num_bits: int, num_hashes: int) -> None:
        if num_bits < 8 or num_bits % 8 != 0:
            raise ValueError("num_bits must be a multiple of 8 and >= 8")
        if num_hashes < 1:
            raise ValueError("num_hashes must be >= 1")
        self.num_bits = num_bits
        self.num_hashes = num_hashes
        self._buf = bytearray(num_bits // 8)

    @property
    def nbytes(self) -> int:
        return len(self._buf)

    def add(self, key: int) -> None:
        h1, h2 = _hash_pair(key)
        m = self.num_bits
        buf = self._buf
        for i in range(self.num_hashes):
            idx = (h1 + i * h2) % m
            buf[idx >> 3] |= 1 << (idx & 7)

    def contains(self, key: int) -> bool:
        h1, h2 = _hash_pair(key)
        m = self.num_bits
        buf = self._buf
        for i in range(self.num_hashes):
            idx = (h1 + i * h2) % m
            if not (buf[idx >> 3] & (1 << (idx & 7))):
                return False
        return True


def _compute_n50(unitigs: Sequence[str]) -> tuple[int, int]:
    if not unitigs:
        return 0, 0
    lengths = sorted((len(u) for u in unitigs), reverse=True)
    total = sum(lengths)
    half = (total + 1) // 2
    acc = 0
    for length in lengths:
        acc += length
        if acc >= half:
            return total, length
    return total, lengths[-1]


def _compact_paired(
    seed_pairs: Iterable[tuple[int, int]],
    k: int,
    is_solid_canon,
    cycle_window_radius: int,
) -> tuple[tuple[str, ...], int, int]:
    """Extract maximal non-branching unitigs and isolated cycles in O(1)/step.

    Uses paired (fwd, rev) 2-bit codes so every incoming/outgoing neighbor and
    its canonical representation are computed in two bit-shifts with zero
    per-neighbor reverse-complement loops.
    """
    mask = (1 << (2 * k)) - 1
    shift = 2 * (k - 1)
    r = cycle_window_radius

    def unique_out(u: int, rc: int) -> tuple[int, int, int]:
        deg = 0
        of = 0
        orv = 0
        base_f = (u << 2) & mask
        base_r = rc >> 2
        for b in range(4):
            nf = base_f | b
            nr = ((3 ^ b) << shift) | base_r
            if is_solid_canon(nf if nf < nr else nr):
                deg += 1
                of = nf
                orv = nr
                if deg > 1:
                    return deg, 0, 0
        return deg, of, orv

    def unique_in(u: int, rc: int) -> tuple[int, int, int]:
        deg = 0
        inf = 0
        inr = 0
        base_f = u >> 2
        base_r = (rc << 2) & mask
        for b in range(4):
            nf = (b << shift) | base_f
            nr = base_r | (3 ^ b)
            if is_solid_canon(nf if nf < nr else nr):
                deg += 1
                inf = nf
                inr = nr
                if deg > 1:
                    return deg, 0, 0
        return deg, inf, inr

    def canonicalize_cycle_start(nodes: list[tuple[int, int]]) -> tuple[int, int]:
        best_f, best_r = nodes[0]
        for f, rv in nodes:
            if f < best_f:
                best_f, best_r = f, rv
            if rv < best_f:
                best_f, best_r = rv, f
        return best_f, best_r

    start_seeds: dict[int, int] = {}
    cycle_starts: dict[int, int] = {}
    checked_local_min: set[int] = set()

    def record_cycle_from(u: int, rc: int) -> None:
        nodes = [(u, rc)]
        cf, cr = u, rc
        while True:
            odeg, nf, nr = unique_out(cf, cr)
            if odeg != 1:
                return
            if nf == u:
                break
            nodes.append((nf, nr))
            cf, cr = nf, nr
        bf, br = canonicalize_cycle_start(nodes)
        cycle_starts[bf] = br

    for u, rc in seed_pairs:
        if not is_solid_canon(u if u < rc else rc):
            continue
        ideg, inf, inr = unique_in(u, rc)
        if ideg != 1 or unique_out(inf, inr)[0] != 1:
            start_seeds[u] = rc
            continue
        odeg, outf, _ = unique_out(u, rc)
        if odeg != 1:
            continue
        if outf == u:
            # Length-1 homopolymer self-loop (isolated because in_deg == out_deg == 1).
            if u < rc:
                cycle_starts[u] = rc
            else:
                cycle_starts[rc] = u
            continue

        # Alternating bidirectional local-minimum check rejects non-minima in O(1) expected steps.
        ukey = (hash64(u), u)
        is_local_min = True
        short_cycle = False
        ff, fr = u, rc
        bf, br = u, rc

        for _ in range(r):
            c_odeg, nf, nr = unique_out(ff, fr)
            if c_odeg != 1:
                is_local_min = False
                break
            if nf == u:
                short_cycle = True
                break
            if unique_in(nf, nr)[0] != 1 or (hash64(nf), nf) < ukey:
                is_local_min = False
                break
            ff, fr = nf, nr

            c_ideg, pf, pr = unique_in(bf, br)
            if c_ideg != 1:
                is_local_min = False
                break
            if pf == u:
                short_cycle = True
                break
            if unique_out(pf, pr)[0] != 1 or (hash64(pf), pf) < ukey:
                is_local_min = False
                break
            bf, br = pf, pr

        if short_cycle:
            record_cycle_from(u, rc)
            continue
        if not is_local_min or u in checked_local_min:
            continue

        checked_local_min.add(u)
        cf, cr = inf, inr
        while True:
            if cf == u:
                record_cycle_from(u, rc)
                break
            c_ideg, pf, pr = unique_in(cf, cr)
            if c_ideg != 1 or unique_out(pf, pr)[0] != 1:
                break
            cf, cr = pf, pr

    unitig_set: set[str] = set()
    for start in sorted(start_seeds):
        chars = [decode_kmer(start, k)]
        cf, cr = start, start_seeds[start]
        while True:
            odeg, nf, nr = unique_out(cf, cr)
            if odeg != 1 or nf == start or unique_in(nf, nr)[0] != 1:
                break
            chars.append(_BIT_TO_BASE[nf & 3])
            cf, cr = nf, nr
        unitig_set.add(canonical_seq("".join(chars)))

    # Isolated cycles of L unique k-mers emit L + k - 1 bases starting at the
    # globally minimum canonical k-mer across both strands.
    for cstart in sorted(cycle_starts):
        chars = [decode_kmer(cstart, k)]
        cf, cr = cstart, cycle_starts[cstart]
        while True:
            odeg, nf, nr = unique_out(cf, cr)
            if odeg != 1 or nf == cstart:
                break
            chars.append(_BIT_TO_BASE[nf & 3])
            cf, cr = nf, nr
        unitig_set.add("".join(chars))

    unitigs = tuple(sorted(unitig_set))
    return unitigs, len(start_seeds), len(cycle_starts)


class ExactHashDBGCompactor:
    """Exact baseline storing every observed canonical k-mer in a Python dict."""

    def __init__(self, params: CompactorParams) -> None:
        self.params = params

    def compact(self, reads: Sequence[str]) -> CompactionResult:
        t0 = time.perf_counter()
        k = self.params.k
        min_ab = self.params.min_abundance

        counts: dict[int, int] = {}
        for read in reads:
            for canon in iter_canonical_kmers(read, k):
                counts[canon] = counts.get(canon, 0) + 1

        solid = {x for x, c in counts.items() if c >= min_ab}
        del counts

        def seed_pairs() -> Iterator[tuple[int, int]]:
            for x in solid:
                rc = revcomp_kmer(x, k)
                yield x, rc
                yield rc, x

        unitigs, n_seeds, n_cycles = _compact_paired(
            seed_pairs(),
            k,
            solid.__contains__,
            self.params.cycle_window_radius,
        )
        total_bp, n50 = _compute_n50(unitigs)
        return CompactionResult(
            method="exact_hash_dbg",
            unitigs=unitigs,
            solid_kmers=len(solid),
            cbf_pass_unique=len(solid),
            cfp_pruned=0,
            start_seeds=n_seeds,
            isolated_cycles=n_cycles,
            cbf_bytes=0,
            sbf_bytes=0,
            total_bp=total_bp,
            n50=n50,
            runtime_s=time.perf_counter() - t0,
        )


def _build_cbf_and_sbf(
    reads: Sequence[str],
    params: CompactorParams,
) -> tuple[CountingBloomFilter4Bit, SolidBloomFilter, int, int]:
    k = params.k
    min_ab = params.min_abundance
    num_p = params.num_partitions

    # Pass 1: streaming 4-bit CBF with conservative updates.
    cbf = CountingBloomFilter4Bit(params.cbf_counters, params.cbf_hashes)
    for read in reads:
        for canon in iter_canonical_kmers(read, k):
            cbf.add(canon, conservative=True)

    # Pass 2: partitioned exact count verification of CBF-passing k-mers into SBF.
    sbf = SolidBloomFilter(params.sbf_bits, params.sbf_hashes)
    solid_count = 0
    cbf_pass_unique = 0
    for p in range(num_p):
        bucket: dict[int, int] = {}
        for read in reads:
            for canon in iter_canonical_kmers(read, k):
                if partition_of(canon, num_p) != p:
                    continue
                if cbf.estimate(canon) >= min_ab:
                    bucket[canon] = bucket.get(canon, 0) + 1
        cbf_pass_unique += len(bucket)
        for canon, cnt in bucket.items():
            if cnt >= min_ab:
                sbf.add(canon)
                solid_count += 1
        del bucket

    return cbf, sbf, solid_count, cbf_pass_unique


class UnprunedBloomDBGCompactor:
    """Ablation baseline: CBF + SBF without deterministic Pass 3 false-edge pruning."""

    def __init__(self, params: CompactorParams) -> None:
        self.params = params

    def compact(self, reads: Sequence[str]) -> CompactionResult:
        t0 = time.perf_counter()
        p = self.params
        k = p.k
        cbf, sbf, solid_count, cbf_pass_unique = _build_cbf_and_sbf(reads, p)
        cbf_bytes = cbf.nbytes
        sbf_bytes = sbf.nbytes
        del cbf

        def seed_pairs() -> Iterator[tuple[int, int]]:
            for part in range(p.num_partitions):
                seen_p: set[int] = set()
                for read in reads:
                    for fwd, rev in iter_oriented_kmers(read, k):
                        canon = fwd if fwd < rev else rev
                        if (
                            partition_of(canon, p.num_partitions) == part
                            and canon not in seen_p
                            and sbf.contains(canon)
                        ):
                            seen_p.add(canon)
                            yield fwd, rev
                            yield rev, fwd
                del seen_p

        unitigs, n_seeds, n_cycles = _compact_paired(
            seed_pairs(),
            k,
            sbf.contains,
            p.cycle_window_radius,
        )
        total_bp, n50 = _compute_n50(unitigs)
        return CompactionResult(
            method="unpruned_bloom_dbg",
            unitigs=unitigs,
            solid_kmers=solid_count,
            cbf_pass_unique=cbf_pass_unique,
            cfp_pruned=0,
            start_seeds=n_seeds,
            isolated_cycles=n_cycles,
            cbf_bytes=cbf_bytes,
            sbf_bytes=sbf_bytes,
            total_bp=total_bp,
            n50=n50,
            runtime_s=time.perf_counter() - t0,
        )


class StreamingBloomDBGCompactor:
    """Disclosed 4-pass streaming dBG unitig compactor with cFP false-edge pruning."""

    def __init__(self, params: CompactorParams) -> None:
        self.params = params

    def compact(self, reads: Sequence[str]) -> CompactionResult:
        t0 = time.perf_counter()
        p = self.params
        k = p.k
        min_ab = p.min_abundance
        num_p = p.num_partitions
        mask = (1 << (2 * k)) - 1
        shift = 2 * (k - 1)

        # Passes 1 & 2: CBF pre-filter and partitioned solid extraction into SBF.
        cbf, sbf, solid_count, cbf_pass_unique = _build_cbf_and_sbf(reads, p)
        cbf_bytes = cbf.nbytes
        sbf_bytes = sbf.nbytes
        del cbf

        # Pass 3: Partitioned deterministic critical false-positive (cFP) pruning.
        # For each partition p:
        #   (a) Count SBF-positive canonical read k-mers in partition p to obtain
        #       exact solid set S_p and immediately mark read FPs (< min_abundance).
        #   (b) Inspect all 8 directed 1-step neighbors of every u in S_p (computed
        #       in O(1) via paired shifts); any SBF-positive neighbor outside S_p
        #       and cfp_set enters cand_p.
        #   (c) Count cand_p across reads with zero neighbor expansion; any member
        #       with exact count < min_abundance is added to cfp_set.
        # This guarantees exact membership on every read k-mer and every 1-step
        # neighbor of every solid k-mer while holding only ~1/num_partitions of
        # solid k-mers in memory at once.
        cfp_set: set[int] = set()
        sbf_contains = sbf.contains
        for part in range(num_p):
            counts_p: dict[int, int] = {}
            for read in reads:
                for canon in iter_canonical_kmers(read, k):
                    if partition_of(canon, num_p) == part and sbf_contains(canon):
                        counts_p[canon] = counts_p.get(canon, 0) + 1
            solid_p: set[int] = set()
            for x, c in counts_p.items():
                if c >= min_ab:
                    solid_p.add(x)
                else:
                    cfp_set.add(x)
            del counts_p

            cand_p: dict[int, int] = {}
            for u in solid_p:
                rc = revcomp_kmer(u, k)
                base_fo = (u << 2) & mask
                base_ro = rc >> 2
                base_fi = u >> 2
                base_ri = (rc << 2) & mask
                for b in range(4):
                    cb = 3 ^ b
                    nf = base_fo | b
                    nr = (cb << shift) | base_ro
                    nc = nf if nf < nr else nr
                    if nc not in solid_p and nc not in cfp_set and sbf_contains(nc):
                        cand_p[nc] = 0
                    pf = (b << shift) | base_fi
                    pr = base_ri | cb
                    pc = pf if pf < pr else pr
                    if pc not in solid_p and pc not in cfp_set and sbf_contains(pc):
                        cand_p[pc] = 0
            del solid_p

            if cand_p:
                for read in reads:
                    for canon in iter_canonical_kmers(read, k):
                        if canon in cand_p:
                            cand_p[canon] += 1
                for nc, c in cand_p.items():
                    if c < min_ab:
                        cfp_set.add(nc)
            del cand_p

        def is_exact_solid(canon: int) -> bool:
            return sbf_contains(canon) and (canon not in cfp_set)

        # Pass 4: Partitioned deduplicated seed generation so each solid k-mer
        # orientation is inspected exactly once instead of once per read copy.
        def seed_pairs() -> Iterator[tuple[int, int]]:
            for part in range(num_p):
                seen_p: set[int] = set()
                for read in reads:
                    for fwd, rev in iter_oriented_kmers(read, k):
                        canon = fwd if fwd < rev else rev
                        if (
                            partition_of(canon, num_p) == part
                            and canon not in seen_p
                            and is_exact_solid(canon)
                        ):
                            seen_p.add(canon)
                            yield fwd, rev
                            yield rev, fwd
                del seen_p

        unitigs, n_seeds, n_cycles = _compact_paired(
            seed_pairs(),
            k,
            is_exact_solid,
            p.cycle_window_radius,
        )
        total_bp, n50 = _compute_n50(unitigs)
        return CompactionResult(
            method="streaming_bloom_pruned_dbg",
            unitigs=unitigs,
            solid_kmers=solid_count,
            cbf_pass_unique=cbf_pass_unique,
            cfp_pruned=len(cfp_set),
            start_seeds=n_seeds,
            isolated_cycles=n_cycles,
            cbf_bytes=cbf_bytes,
            sbf_bytes=sbf_bytes,
            total_bp=total_bp,
            n50=n50,
            runtime_s=time.perf_counter() - t0,
        )


def _rand_dna(rng: random.Random, length: int) -> str:
    return "".join(rng.choices("ACGT", k=length))


def _mutate_base(rng: random.Random, base: str) -> str:
    alts = [b for b in "ACGT" if b != base]
    return rng.choice(alts)


def generate_synthetic_dataset(
    seed: int = 20261222,
    chrom_len: int = 4_500,
    repeat_len: int = 120,
    plasmid_len: int = 1_200,
    read_len: int = 100,
    coverage: int = 26,
    error_rate: float = 0.018,
    snp_alt_copy: bool = True,
) -> tuple[list[str], dict[str, int]]:
    """Generate 100% synthetic DNA reads with repeats, a SNP bubble, and a circular plasmid."""
    rng = random.Random(seed)
    shared_repeat = _rand_dna(rng, repeat_len)

    # Two linear synthetic chromosomes sharing an exact interspersed repeat.
    c1_left = _rand_dna(rng, chrom_len // 2)
    c1_right = _rand_dna(rng, chrom_len // 2)
    chrom1 = c1_left + shared_repeat + c1_right

    c2_left = _rand_dna(rng, chrom_len // 2)
    c2_right = _rand_dna(rng, chrom_len // 2)
    chrom2 = c2_left + shared_repeat + c2_right

    # Isolated repeat-free circular plasmid to test cycle detection.
    plasmid = _rand_dna(rng, plasmid_len)

    # Optional SNP haplotype segment inducing a deterministic bubble.
    alt_locus = ""
    if snp_alt_copy:
        mid = len(c1_left) // 2
        flank = 120
        seg = list(chrom1[mid - flank : mid + flank + 1])
        seg[flank] = _mutate_base(rng, seg[flank])
        alt_locus = "".join(seg)

    reads: list[str] = []

    def sample_linear(seq: str, cov: int) -> None:
        max_start = len(seq) - read_len
        if max_start <= 0:
            return
        n_reads = max(1, (len(seq) * cov) // read_len)
        for _ in range(n_reads):
            st = rng.randint(0, max_start)
            frag = seq[st : st + read_len]
            if rng.random() < 0.5:
                frag = revcomp_seq(frag)
            if error_rate > 0.0:
                chars = list(frag)
                for idx, ch in enumerate(chars):
                    if rng.random() < error_rate:
                        chars[idx] = _mutate_base(rng, ch)
                frag = "".join(chars)
            reads.append(frag)

    def sample_circular(seq: str, cov: int) -> None:
        doubled = seq + seq[:read_len]
        # Deterministic staggered coverage guarantees an unbroken plasmid ring.
        step = max(1, read_len // max(1, cov // 2))
        for _ in range(2):
            for st in range(0, len(seq), step):
                frag = doubled[st : st + read_len]
                if rng.random() < 0.5:
                    frag = revcomp_seq(frag)
                if error_rate > 0.0:
                    chars = list(frag)
                    for idx, ch in enumerate(chars):
                        if rng.random() < error_rate:
                            chars[idx] = _mutate_base(rng, ch)
                    frag = "".join(chars)
                reads.append(frag)

    sample_linear(chrom1, coverage)
    sample_linear(chrom2, coverage)
    sample_circular(plasmid, coverage)
    if alt_locus:
        sample_linear(alt_locus, coverage)

    rng.shuffle(reads)
    meta = {
        "seed": seed,
        "num_reads": len(reads),
        "total_read_bp": sum(len(r) for r in reads),
        "chrom1_len": len(chrom1),
        "chrom2_len": len(chrom2),
        "plasmid_len": len(plasmid),
        "repeat_len": repeat_len,
    }
    return reads, meta
