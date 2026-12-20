# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Open Prior Art Archive (ambientchiefbridge-cmd)
"""Prefix-preserving Merkle-Radix SSTable compaction with bounded proof stitching.

Implements canonical crit-bit Merkle-Radix trees over order-preserving, prefix-free
encoded byte keys, incremental SSTable compaction that reuses untouched subtree
digests verbatim, deduplicated frontier compaction-equivalence proofs, and
completeness-preserving pruned-subtree range proofs.
"""
from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass
import hashlib
import struct
from typing import Iterable, Sequence

EMPTY_HASH = hashlib.sha256(b"OPA-LSM-MR-EMPTY-V1").digest()
LEAF_DOMAIN = b"OPA-LSM-MR-LEAF-V1\x00"
NODE_DOMAIN = b"OPA-LSM-MR-NODE-V1\x00"


def encode_order_preserving_key(raw: bytes) -> bytes:
    """Encode arbitrary bytes into a prefix-free, lexicographically order-preserving form.

    Escapes 0x00 as 0x00 0x01 and appends terminator 0x00 0x00.
    For all raw byte strings a, b: a < b <=> encode(a) < encode(b), and encode(a)
    is never a bit-prefix of encode(b) when a != b.
    """
    if not isinstance(raw, (bytes, bytearray)):
        raise TypeError("Key must be bytes")
    if b"\x00" not in raw:
        return bytes(raw) + b"\x00\x00"
    return bytes(raw).replace(b"\x00", b"\x00\x01") + b"\x00\x00"


def decode_order_preserving_key(encoded: bytes) -> bytes:
    """Inverse of encode_order_preserving_key."""
    out = bytearray()
    i = 0
    n = len(encoded)
    while i < n:
        b = encoded[i]
        if b != 0:
            out.append(b)
            i += 1
            continue
        if i + 1 >= n:
            raise ValueError("Truncated escape sequence in encoded key")
        nxt = encoded[i + 1]
        if nxt == 1:
            out.append(0)
            i += 2
        elif nxt == 0:
            if i + 2 != n:
                raise ValueError("Trailing bytes after encoded key terminator")
            return bytes(out)
        else:
            raise ValueError(f"Invalid escape byte 0x{nxt:02x}")
    raise ValueError("Missing terminator in encoded key")


def bit_at(data: bytes, bit_idx: int) -> int:
    """Return MSB-first bit at bit_idx (0-based)."""
    return (data[bit_idx >> 3] >> (7 - (bit_idx & 7))) & 1


def first_diff_bit(a: bytes, b: bytes) -> int:
    """Return the lowest bit index where prefix-free encoded keys a and b differ."""
    min_len = min(len(a), len(b))
    for i in range(min_len):
        diff = a[i] ^ b[i]
        if diff:
            return (i << 3) + (8 - diff.bit_length())
    raise ValueError("Encoded keys are identical or violate prefix-free invariant")


def prefix_equals(a: bytes, b: bytes, prefix_bits: int) -> bool:
    """Return True if a and b agree on their first prefix_bits MSB-first bits."""
    if prefix_bits <= 0:
        return True
    full_bytes = prefix_bits >> 3
    rem_bits = prefix_bits & 7
    need = full_bytes + (1 if rem_bits else 0)
    if len(a) < need or len(b) < need:
        return False
    if full_bytes and a[:full_bytes] != b[:full_bytes]:
        return False
    if rem_bits:
        mask = (0xFF << (8 - rem_bits)) & 0xFF
        if (a[full_bytes] & mask) != (b[full_bytes] & mask):
            return False
    return True


def prefix_lower_bound(enc: bytes, prefix_bits: int) -> bytes:
    """Return shortest byte string representing the minimum of bit prefix enc[:prefix_bits]."""
    if prefix_bits <= 0:
        return b""
    full_bytes = prefix_bits >> 3
    rem_bits = prefix_bits & 7
    if not rem_bits:
        return enc[:full_bytes]
    mask = (0xFF << (8 - rem_bits)) & 0xFF
    return enc[:full_bytes] + bytes([enc[full_bytes] & mask])


def _has_key_with_prefix(sorted_enc: Sequence[bytes], enc_ref: bytes, prefix_bits: int) -> bool:
    """Return True if any key in sorted_enc shares enc_ref's first prefix_bits bits."""
    if not sorted_enc:
        return False
    if prefix_bits <= 0:
        return True
    lo = prefix_lower_bound(enc_ref, prefix_bits)
    idx = bisect_left(sorted_enc, lo)
    return idx < len(sorted_enc) and prefix_equals(sorted_enc[idx], enc_ref, prefix_bits)


@dataclass(frozen=True)
class KVEntry:
    key: bytes
    seq: int
    value: bytes = b""
    is_tombstone: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.key, bytes):
            raise TypeError("KVEntry.key must be bytes")
        if not isinstance(self.value, bytes):
            raise TypeError("KVEntry.value must be bytes")
        if self.seq < 0:
            raise ValueError("KVEntry.seq must be non-negative")
        if self.is_tombstone and self.value:
            raise ValueError("Tombstone entry must have empty value")

    def serialized_bytes(self) -> bytes:
        return (
            struct.pack(">IQI", len(self.key), self.seq, len(self.value))
            + bytes([1 if self.is_tombstone else 0])
            + self.key
            + self.value
        )


def hash_leaf(entry: KVEntry) -> bytes:
    """Domain-separated SHA-256 commitment for one KVEntry leaf."""
    h = hashlib.sha256()
    h.update(LEAF_DOMAIN)
    h.update(struct.pack(">I", len(entry.key)))
    h.update(entry.key)
    h.update(struct.pack(">QBI", entry.seq, 1 if entry.is_tombstone else 0, len(entry.value)))
    h.update(entry.value)
    return h.digest()


def hash_internal(
    split_bit: int,
    count: int,
    tombstone_count: int,
    min_key: bytes,
    max_key: bytes,
    left_digest: bytes,
    right_digest: bytes,
) -> bytes:
    """Domain-separated SHA-256 commitment for one canonical crit-bit internal node."""
    h = hashlib.sha256()
    h.update(NODE_DOMAIN)
    h.update(struct.pack(">III", split_bit, count, tombstone_count))
    h.update(struct.pack(">I", len(min_key)))
    h.update(min_key)
    h.update(struct.pack(">I", len(max_key)))
    h.update(max_key)
    h.update(left_digest)
    h.update(right_digest)
    return h.digest()


@dataclass(frozen=True)
class MRNode:
    digest: bytes
    split_bit: int  # -1 for leaf; >= 0 for internal node
    count: int
    tombstone_count: int
    min_key: bytes
    max_key: bytes
    enc_min: bytes
    enc_max: bytes
    entry: KVEntry | None = None
    left: MRNode | None = None
    right: MRNode | None = None

    @property
    def is_leaf(self) -> bool:
        return self.split_bit == -1

    @property
    def prefix_len(self) -> int:
        if self.is_leaf:
            return len(self.enc_min) << 3
        return self.split_bit


@dataclass(frozen=True)
class MerkleRadixTree:
    root: MRNode | None
    hashes_computed: int
    reused_subtrees: int = 0
    reused_leaves: int = 0

    @property
    def root_hash(self) -> bytes:
        return self.root.digest if self.root is not None else EMPTY_HASH

    @property
    def count(self) -> int:
        return self.root.count if self.root is not None else 0

    @property
    def tombstone_count(self) -> int:
        return self.root.tombstone_count if self.root is not None else 0

    def to_entries(self) -> list[KVEntry]:
        out: list[KVEntry] = []

        def _walk(node: MRNode | None) -> None:
            if node is None:
                return
            if node.is_leaf:
                assert node.entry is not None
                out.append(node.entry)
            else:
                _walk(node.left)
                _walk(node.right)

        _walk(self.root)
        return out

    def get(self, key: bytes) -> KVEntry | None:
        if self.root is None:
            return None
        enc = encode_order_preserving_key(key)
        cur = self.root
        while cur is not None:
            if cur.is_leaf:
                assert cur.entry is not None
                return cur.entry if cur.entry.key == key else None
            if not prefix_equals(enc, cur.enc_min, cur.split_bit):
                return None
            cur = cur.right if bit_at(enc, cur.split_bit) else cur.left
        return None


def _dedup_and_sort_entries(entries: Iterable[KVEntry]) -> list[tuple[bytes, KVEntry]]:
    """Deduplicate by key (keeping highest seq) and sort by prefix-free encoded key."""
    best: dict[bytes, KVEntry] = {}
    for e in entries:
        prev = best.get(e.key)
        if prev is None or e.seq >= prev.seq:
            best[e.key] = e
    items = [(encode_order_preserving_key(e.key), e) for e in best.values()]
    items.sort(key=lambda pair: pair[0])
    return items


def build_merkle_radix_tree(entries: Iterable[KVEntry]) -> MerkleRadixTree:
    """Build a canonical, insertion-order-independent crit-bit Merkle-Radix tree."""
    items = _dedup_and_sort_entries(entries)
    if not items:
        return MerkleRadixTree(root=None, hashes_computed=0)

    hashes = 0

    def _build(lo: int, hi: int) -> MRNode:
        nonlocal hashes
        if hi - lo == 1:
            enc, entry = items[lo]
            hashes += 1
            return MRNode(
                digest=hash_leaf(entry),
                split_bit=-1,
                count=1,
                tombstone_count=1 if entry.is_tombstone else 0,
                min_key=entry.key,
                max_key=entry.key,
                enc_min=enc,
                enc_max=enc,
                entry=entry,
            )
        sb = first_diff_bit(items[lo][0], items[hi - 1][0])
        l_idx, r_idx = lo, hi
        while l_idx < r_idx:
            mid = (l_idx + r_idx) >> 1
            if bit_at(items[mid][0], sb) == 0:
                l_idx = mid + 1
            else:
                r_idx = mid
        left = _build(lo, l_idx)
        right = _build(l_idx, hi)
        cnt = left.count + right.count
        tomb = left.tombstone_count + right.tombstone_count
        hashes += 1
        digest = hash_internal(sb, cnt, tomb, left.min_key, right.max_key, left.digest, right.digest)
        return MRNode(
            digest=digest,
            split_bit=sb,
            count=cnt,
            tombstone_count=tomb,
            min_key=left.min_key,
            max_key=right.max_key,
            enc_min=left.enc_min,
            enc_max=right.enc_max,
            left=left,
            right=right,
        )

    root = _build(0, len(items))
    return MerkleRadixTree(root=root, hashes_computed=hashes)


@dataclass(frozen=True)
class FrontierNode:
    """Deduplicated Merkle-Radix frontier node for stitch and range proofs."""

    kind: str  # "empty", "stitched", "leaf", "internal"
    split_bit: int = -1
    digest: bytes = b""
    count: int = 0
    tombstone_count: int = 0
    min_key: bytes = b""
    max_key: bytes = b""
    entry: KVEntry | None = None
    left: FrontierNode | None = None
    right: FrontierNode | None = None

    def to_bytes(self) -> bytes:
        if self.kind == "empty":
            return b"E"
        if self.kind == "stitched":
            return (
                b"S"
                + self.digest
                + struct.pack(
                    ">iIIII",
                    self.split_bit,
                    self.count,
                    self.tombstone_count,
                    len(self.min_key),
                    len(self.max_key),
                )
                + self.min_key
                + self.max_key
            )
        if self.kind == "leaf":
            assert self.entry is not None
            return b"L" + self.entry.serialized_bytes()
        assert self.left is not None and self.right is not None
        return b"I" + struct.pack(">I", self.split_bit) + self.left.to_bytes() + self.right.to_bytes()


@dataclass(frozen=True)
class DirtyResolution:
    key: bytes
    out_entry: KVEntry | None  # None when tombstone dropped

    def to_bytes(self) -> bytes:
        if self.out_entry is None:
            return struct.pack(">I", len(self.key)) + self.key + b"\x00"
        return struct.pack(">I", len(self.key)) + self.key + b"\x01" + self.out_entry.serialized_bytes()


@dataclass(frozen=True)
class CompactionStitchProof:
    """Deduplicated frontier-stitched proof binding (base_root, delta_root) -> out_root."""

    compaction_epoch: int
    drop_tombstones: bool
    base_root: bytes
    delta_root: bytes
    out_root: bytes
    out_count: int
    out_tombstone_count: int
    base_frontier: FrontierNode
    delta_frontier: FrontierNode
    dirty_resolutions: tuple[DirtyResolution, ...]

    def to_bytes(self) -> bytes:
        hdr = (
            b"OPAS"
            + struct.pack(">QB", self.compaction_epoch, 1 if self.drop_tombstones else 0)
            + self.base_root
            + self.delta_root
            + self.out_root
            + struct.pack(">III", self.out_count, self.out_tombstone_count, len(self.dirty_resolutions))
        )
        return (
            hdr
            + self.base_frontier.to_bytes()
            + self.delta_frontier.to_bytes()
            + b"".join(r.to_bytes() for r in self.dirty_resolutions)
        )


@dataclass(frozen=True)
class VerificationResult:
    ok: bool
    reason: str
    verified_stitched_subtrees: int = 0
    verified_stitched_leaves: int = 0
    verified_dirty_keys: int = 0


def _build_frontier(
    node: MRNode | None,
    other_sorted_enc: Sequence[bytes],
    drop_tombstones: bool,
    stitched_nodes: list[MRNode],
    dirty_entries: dict[bytes, KVEntry],
) -> FrontierNode:
    """Partition tree into a deduplicated frontier of stitched subtrees and dirty leaves."""
    if node is None:
        return FrontierNode(kind="empty")
    if not _has_key_with_prefix(other_sorted_enc, node.enc_min, node.prefix_len):
        if not (drop_tombstones and node.tombstone_count > 0):
            stitched_nodes.append(node)
            return FrontierNode(
                kind="stitched",
                split_bit=node.split_bit,
                digest=node.digest,
                count=node.count,
                tombstone_count=node.tombstone_count,
                min_key=node.min_key,
                max_key=node.max_key,
            )
    if node.is_leaf:
        assert node.entry is not None
        dirty_entries[node.entry.key] = node.entry
        return FrontierNode(kind="leaf", entry=node.entry)
    return FrontierNode(
        kind="internal",
        split_bit=node.split_bit,
        left=_build_frontier(node.left, other_sorted_enc, drop_tombstones, stitched_nodes, dirty_entries),
        right=_build_frontier(node.right, other_sorted_enc, drop_tombstones, stitched_nodes, dirty_entries),
    )


def _assemble_units(units: Sequence[MRNode]) -> tuple[MRNode | None, int]:
    """Assemble pre-hashed disjoint opaque units into canonical crit-bit Merkle-Radix tree."""
    if not units:
        return None, 0
    ordered = sorted(units, key=lambda n: n.enc_min)
    hashes = 0

    def _build(lo: int, hi: int) -> MRNode:
        nonlocal hashes
        if hi - lo == 1:
            return ordered[lo]
        sb = first_diff_bit(ordered[lo].enc_min, ordered[hi - 1].enc_max)
        l_idx, r_idx = lo, hi
        while l_idx < r_idx:
            mid = (l_idx + r_idx) >> 1
            if bit_at(ordered[mid].enc_min, sb) == 0:
                l_idx = mid + 1
            else:
                r_idx = mid
        left = _build(lo, l_idx)
        right = _build(l_idx, hi)
        cnt = left.count + right.count
        tomb = left.tombstone_count + right.tombstone_count
        hashes += 1
        digest = hash_internal(sb, cnt, tomb, left.min_key, right.max_key, left.digest, right.digest)
        return MRNode(
            digest=digest,
            split_bit=sb,
            count=cnt,
            tombstone_count=tomb,
            min_key=left.min_key,
            max_key=right.max_key,
            enc_min=left.enc_min,
            enc_max=right.enc_max,
            left=left,
            right=right,
        )

    return _build(0, len(ordered)), hashes


def compact_full_rebuild(
    base_tree: MerkleRadixTree,
    delta_tree: MerkleRadixTree,
    drop_tombstones: bool = False,
) -> MerkleRadixTree:
    """Baseline full-rebuild compaction hashing every surviving leaf and internal node."""
    merged: dict[bytes, KVEntry] = {}
    for e in base_tree.to_entries():
        merged[e.key] = e
    for e in delta_tree.to_entries():
        prev = merged.get(e.key)
        if prev is None or e.seq >= prev.seq:
            merged[e.key] = e
    kept = [e for e in merged.values() if not (drop_tombstones and e.is_tombstone)]
    return build_merkle_radix_tree(kept)


def compact_with_stitch_proof(
    base_tree: MerkleRadixTree,
    delta_tree: MerkleRadixTree,
    drop_tombstones: bool = False,
    compaction_epoch: int = 1,
) -> tuple[MerkleRadixTree, CompactionStitchProof]:
    """Compact base_tree and delta_tree while stitching untouched subtrees verbatim."""
    base_enc = [encode_order_preserving_key(e.key) for e in base_tree.to_entries()]
    delta_enc = [encode_order_preserving_key(e.key) for e in delta_tree.to_entries()]

    stitched_nodes: list[MRNode] = []
    dirty_base: dict[bytes, KVEntry] = {}
    dirty_delta: dict[bytes, KVEntry] = {}

    base_frontier = _build_frontier(base_tree.root, delta_enc, drop_tombstones, stitched_nodes, dirty_base)
    delta_frontier = _build_frontier(delta_tree.root, base_enc, drop_tombstones, stitched_nodes, dirty_delta)

    all_dirty_keys = sorted(set(dirty_base.keys()) | set(dirty_delta.keys()), key=encode_order_preserving_key)
    hashes_computed = 0
    out_units: list[MRNode] = list(stitched_nodes)
    dirty_resolutions: list[DirtyResolution] = []

    for k in all_dirty_keys:
        b_ent = dirty_base.get(k)
        d_ent = dirty_delta.get(k)
        if b_ent is not None and d_ent is not None:
            winner = d_ent if d_ent.seq >= b_ent.seq else b_ent
        else:
            winner = d_ent if d_ent is not None else b_ent
        assert winner is not None
        if drop_tombstones and winner.is_tombstone:
            out_ent: KVEntry | None = None
        else:
            out_ent = winner
            enc = encode_order_preserving_key(out_ent.key)
            hashes_computed += 1
            out_units.append(
                MRNode(
                    digest=hash_leaf(out_ent),
                    split_bit=-1,
                    count=1,
                    tombstone_count=1 if out_ent.is_tombstone else 0,
                    min_key=out_ent.key,
                    max_key=out_ent.key,
                    enc_min=enc,
                    enc_max=enc,
                    entry=out_ent,
                )
            )
        dirty_resolutions.append(DirtyResolution(key=k, out_entry=out_ent))

    out_root, inner_hashes = _assemble_units(out_units)
    hashes_computed += inner_hashes
    reused_subtrees = len(stitched_nodes)
    reused_leaves = sum(node.count for node in stitched_nodes)

    out_tree = MerkleRadixTree(
        root=out_root,
        hashes_computed=hashes_computed,
        reused_subtrees=reused_subtrees,
        reused_leaves=reused_leaves,
    )
    proof = CompactionStitchProof(
        compaction_epoch=compaction_epoch,
        drop_tombstones=drop_tombstones,
        base_root=base_tree.root_hash,
        delta_root=delta_tree.root_hash,
        out_root=out_tree.root_hash,
        out_count=out_tree.count,
        out_tombstone_count=out_tree.tombstone_count,
        base_frontier=base_frontier,
        delta_frontier=delta_frontier,
        dirty_resolutions=tuple(dirty_resolutions),
    )
    return out_tree, proof


def _eval_frontier(
    frontier: FrontierNode,
    drop_tombstones: bool,
    stitched_out: list[MRNode],
    dirty_out: dict[bytes, KVEntry],
) -> tuple[bool, str, bytes, int, int, bytes, bytes, bytes, bytes, int]:
    """Verify frontier structure bottom-up and extract stitched units and dirty entries."""
    if frontier.kind == "empty":
        return True, "ok", EMPTY_HASH, 0, 0, b"", b"", b"", b"", 0
    if frontier.kind == "stitched":
        if frontier.count <= 0 or frontier.tombstone_count < 0 or frontier.tombstone_count > frontier.count:
            return False, "invalid_stitched_counts", b"", 0, 0, b"", b"", b"", b"", 0
        if frontier.min_key > frontier.max_key:
            return False, "invalid_stitched_bounds", b"", 0, 0, b"", b"", b"", b"", 0
        if drop_tombstones and frontier.tombstone_count != 0:
            return False, "undropped_tombstone_in_stitched_subtree", b"", 0, 0, b"", b"", b"", b"", 0
        enc_lo = encode_order_preserving_key(frontier.min_key)
        enc_hi = encode_order_preserving_key(frontier.max_key)
        if frontier.split_bit == -1:
            if frontier.count != 1 or frontier.min_key != frontier.max_key:
                return False, "invalid_leaf_stitch_metadata", b"", 0, 0, b"", b"", b"", b"", 0
            pref_len = len(enc_lo) << 3
        else:
            if frontier.split_bit < 0 or frontier.count < 2 or frontier.min_key == frontier.max_key:
                return False, "invalid_internal_stitch_metadata", b"", 0, 0, b"", b"", b"", b"", 0
            if first_diff_bit(enc_lo, enc_hi) != frontier.split_bit:
                return False, "stitched_split_bit_mismatch", b"", 0, 0, b"", b"", b"", b"", 0
            pref_len = frontier.split_bit
        stitched_out.append(
            MRNode(
                digest=frontier.digest,
                split_bit=frontier.split_bit,
                count=frontier.count,
                tombstone_count=frontier.tombstone_count,
                min_key=frontier.min_key,
                max_key=frontier.max_key,
                enc_min=enc_lo,
                enc_max=enc_hi,
            )
        )
        return True, "ok", frontier.digest, frontier.count, frontier.tombstone_count, frontier.min_key, frontier.max_key, enc_lo, enc_hi, pref_len
    if frontier.kind == "leaf":
        if frontier.entry is None:
            return False, "missing_leaf_entry", b"", 0, 0, b"", b"", b"", b"", 0
        if frontier.entry.key in dirty_out:
            return False, "duplicate_dirty_leaf", b"", 0, 0, b"", b"", b"", b"", 0
        dirty_out[frontier.entry.key] = frontier.entry
        enc = encode_order_preserving_key(frontier.entry.key)
        tomb = 1 if frontier.entry.is_tombstone else 0
        return True, "ok", hash_leaf(frontier.entry), 1, tomb, frontier.entry.key, frontier.entry.key, enc, enc, len(enc) << 3
    if frontier.kind == "internal":
        if frontier.left is None or frontier.right is None or frontier.split_bit < 0:
            return False, "malformed_internal_node", b"", 0, 0, b"", b"", b"", b"", 0
        ok_l, msg_l, d_l, c_l, t_l, min_l, max_l, elo_l, ehi_l, p_l = _eval_frontier(
            frontier.left, drop_tombstones, stitched_out, dirty_out
        )
        if not ok_l:
            return False, msg_l, b"", 0, 0, b"", b"", b"", b"", 0
        ok_r, msg_r, d_r, c_r, t_r, min_r, max_r, elo_r, ehi_r, p_r = _eval_frontier(
            frontier.right, drop_tombstones, stitched_out, dirty_out
        )
        if not ok_r:
            return False, msg_r, b"", 0, 0, b"", b"", b"", b"", 0
        if c_l == 0 or c_r == 0 or ehi_l >= elo_r:
            return False, "invalid_child_order", b"", 0, 0, b"", b"", b"", b"", 0
        if first_diff_bit(ehi_l, elo_r) != frontier.split_bit:
            return False, "split_bit_mismatch", b"", 0, 0, b"", b"", b"", b"", 0
        if frontier.split_bit >= p_l or frontier.split_bit >= p_r:
            return False, "child_prefix_overlap", b"", 0, 0, b"", b"", b"", b"", 0
        cnt = c_l + c_r
        tomb = t_l + t_r
        dig = hash_internal(frontier.split_bit, cnt, tomb, min_l, max_r, d_l, d_r)
        return True, "ok", dig, cnt, tomb, min_l, max_r, elo_l, ehi_r, frontier.split_bit
    return False, "unknown_frontier_kind", b"", 0, 0, b"", b"", b"", b"", 0


def _check_disjoint_units(units: Sequence[MRNode]) -> tuple[bool, str]:
    """Check strict key order and bit-prefix disjointness between adjacent opaque units."""
    ordered = sorted(units, key=lambda n: n.enc_min)
    for i in range(len(ordered) - 1):
        a = ordered[i]
        b = ordered[i + 1]
        if a.enc_max >= b.enc_min:
            return False, "overlapping_key_interval"
        d = first_diff_bit(a.enc_max, b.enc_min)
        if d >= a.prefix_len or d >= b.prefix_len:
            return False, "bit_prefix_collision"
    return True, "ok"


def verify_compaction_stitch_proof(
    proof: CompactionStitchProof,
    expected_base_root: bytes,
    expected_delta_root: bytes,
    expected_out_root: bytes,
) -> VerificationResult:
    """Independently verify compaction equivalence, seq dominance, and completeness."""
    if proof.base_root != expected_base_root:
        return VerificationResult(False, "base_root_mismatch")
    if proof.delta_root != expected_delta_root:
        return VerificationResult(False, "delta_root_mismatch")
    if proof.out_root != expected_out_root:
        return VerificationResult(False, "out_root_mismatch")

    stitched_units: list[MRNode] = []
    dirty_base: dict[bytes, KVEntry] = {}
    dirty_delta: dict[bytes, KVEntry] = {}

    ok_b, msg_b, root_b, *_ = _eval_frontier(proof.base_frontier, proof.drop_tombstones, stitched_units, dirty_base)
    if not ok_b:
        return VerificationResult(False, f"base_{msg_b}")
    if root_b != expected_base_root:
        return VerificationResult(False, "reconstructed_base_root_mismatch")

    ok_d, msg_d, root_d, *_ = _eval_frontier(proof.delta_frontier, proof.drop_tombstones, stitched_units, dirty_delta)
    if not ok_d:
        return VerificationResult(False, f"delta_{msg_d}")
    if root_d != expected_delta_root:
        return VerificationResult(False, "reconstructed_delta_root_mismatch")

    expected_dirty_keys = set(dirty_base.keys()) | set(dirty_delta.keys())
    claimed_dirty_map: dict[bytes, KVEntry | None] = {}
    for res in proof.dirty_resolutions:
        if res.key in claimed_dirty_map:
            return VerificationResult(False, "duplicate_dirty_key")
        claimed_dirty_map[res.key] = res.out_entry

    if set(claimed_dirty_map.keys()) != expected_dirty_keys:
        return VerificationResult(False, "dirty_key_set_mismatch")

    out_units: list[MRNode] = list(stitched_units)
    for k in sorted(expected_dirty_keys, key=encode_order_preserving_key):
        b_ent = dirty_base.get(k)
        d_ent = dirty_delta.get(k)
        if b_ent is not None and d_ent is not None:
            winner = d_ent if d_ent.seq >= b_ent.seq else b_ent
        else:
            winner = d_ent if d_ent is not None else b_ent
        assert winner is not None
        claimed_out = claimed_dirty_map[k]
        if proof.drop_tombstones and winner.is_tombstone:
            if claimed_out is not None:
                return VerificationResult(False, "tombstone_not_dropped")
        else:
            if claimed_out != winner:
                return VerificationResult(False, "seq_or_value_resolution_mismatch")
            enc_k = encode_order_preserving_key(k)
            out_units.append(
                MRNode(
                    digest=hash_leaf(claimed_out),
                    split_bit=-1,
                    count=1,
                    tombstone_count=1 if claimed_out.is_tombstone else 0,
                    min_key=k,
                    max_key=k,
                    enc_min=enc_k,
                    enc_max=enc_k,
                    entry=claimed_out,
                )
            )

    ok_dis, reason_dis = _check_disjoint_units(out_units)
    if not ok_dis:
        return VerificationResult(False, f"out_{reason_dis}")

    rebuilt_out, _ = _assemble_units(out_units)
    rebuilt_hash = rebuilt_out.digest if rebuilt_out is not None else EMPTY_HASH
    rebuilt_count = rebuilt_out.count if rebuilt_out is not None else 0
    rebuilt_tomb = rebuilt_out.tombstone_count if rebuilt_out is not None else 0

    if rebuilt_hash != expected_out_root:
        return VerificationResult(False, "reconstructed_out_root_mismatch")
    if rebuilt_count != proof.out_count:
        return VerificationResult(False, "reconstructed_out_count_mismatch")
    if rebuilt_tomb != proof.out_tombstone_count:
        return VerificationResult(False, "reconstructed_out_tombstone_mismatch")

    return VerificationResult(
        True,
        "ok",
        verified_stitched_subtrees=len(stitched_units),
        verified_stitched_leaves=sum(u.count for u in stitched_units),
        verified_dirty_keys=len(expected_dirty_keys),
    )


def generate_range_proof(tree: MerkleRadixTree, start_key: bytes, end_key: bytes) -> FrontierNode:
    """Generate a completeness-preserving pruned-subtree range proof for [start_key, end_key]."""
    if start_key > end_key:
        raise ValueError("start_key must be <= end_key")

    def _build(node: MRNode | None) -> FrontierNode:
        if node is None:
            return FrontierNode(kind="empty")
        if node.max_key < start_key or node.min_key > end_key:
            return FrontierNode(
                kind="stitched",
                split_bit=node.split_bit,
                digest=node.digest,
                count=node.count,
                tombstone_count=node.tombstone_count,
                min_key=node.min_key,
                max_key=node.max_key,
            )
        if node.is_leaf:
            assert node.entry is not None
            return FrontierNode(kind="leaf", entry=node.entry)
        return FrontierNode(
            kind="internal",
            split_bit=node.split_bit,
            left=_build(node.left),
            right=_build(node.right),
        )

    return _build(tree.root)


def verify_range_proof(
    proof: FrontierNode,
    expected_root_hash: bytes,
    start_key: bytes,
    end_key: bytes,
) -> tuple[bool, str, list[KVEntry]]:
    """Verify a pruned-subtree range proof and return entries in [start_key, end_key]."""
    if start_key > end_key:
        return False, "inverted_range", []
    stitched: list[MRNode] = []
    leaves: dict[bytes, KVEntry] = {}
    ok, msg, root_d, *_ = _eval_frontier(proof, drop_tombstones=False, stitched_out=stitched, dirty_out=leaves)
    if not ok:
        return False, msg, []
    for unit in stitched:
        if not (unit.max_key < start_key or unit.min_key > end_key):
            return False, "pruned_node_overlaps_query_range", []
    for k in leaves:
        if not (start_key <= k <= end_key):
            return False, "leaf_outside_query_range", []
    if root_d != expected_root_hash:
        return False, "range_root_mismatch", []
    ordered_entries = [leaves[k] for k in sorted(leaves.keys(), key=encode_order_preserving_key)]
    return True, "ok", ordered_entries
