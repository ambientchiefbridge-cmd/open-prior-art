# Copyright 2026 ambientchiefbridge-cmd (Open Prior Art Archive)
# SPDX-License-Identifier: Apache-2.0
"""Deterministic Verifiable Audit-Log Retention Compactor.

Separates salted payload commitments and per-epoch encryption keys from an
RFC 6962-style structural Merkle commitment tree. Expired entries are erased
via cryptographic key shredding and payload/salt deletion, replaced by signed
erasure tombstones (partial subtrees) or epoch-boundary-constrained power-of-2
folded subtree anchors (fully expired aligned ranges). Every historical and
current Merkle root remains bit-for-bit invariant across compaction.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import hmac
import json
import random
import struct
from typing import Any


EMPTY_ROOT = hashlib.sha256(b"").digest()
ZERO_HASH = b"\x00" * 32


def _sha256(data: bytes) -> bytes:
    return hashlib.sha256(data).digest()


def _hmac_sha256(key: bytes, data: bytes) -> bytes:
    return hmac.new(key, data, hashlib.sha256).digest()


def _hkdf_sha256(ikm: bytes, info: bytes, salt: bytes = b"opa-retention-log-v1", length: int = 32) -> bytes:
    prk = _hmac_sha256(salt, ikm)
    okm = b""
    t = b""
    counter = 1
    while len(okm) < length:
        t = _hmac_sha256(prk, t + info + bytes([counter]))
        okm += t
        counter += 1
    return okm[:length]


def _canonical_json(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")


def largest_pow2_lt(n: int) -> int:
    """Return the largest power of two strictly smaller than n (for n >= 2)."""
    if n < 2:
        raise ValueError(f"Expected n >= 2, got {n}")
    return 1 << ((n - 1).bit_length() - 1)


def is_pow2(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def leaf_meta_hash(
    index: int,
    epoch: int,
    expires_at_epoch: int,
    record_type: str,
    payload_len: int,
) -> bytes:
    """Domain-separated metadata commitment (0x10 prefix)."""
    body = _canonical_json(
        {
            "e": epoch,
            "exp": expires_at_epoch,
            "i": index,
            "len": payload_len,
            "t": record_type,
        }
    )
    return _sha256(b"\x10" + body)


def salted_payload_commit(salt: bytes, payload: bytes) -> bytes:
    """Domain-separated salted payload commitment (0x11 prefix)."""
    if len(salt) != 32:
        raise ValueError(f"Expected 32-byte salt, got {len(salt)}")
    return _sha256(b"\x11" + salt + payload)


def leaf_digest(meta_hash: bytes, payload_commit: bytes) -> bytes:
    """Domain-separated Merkle leaf digest (0x00 prefix)."""
    return _sha256(b"\x00" + meta_hash + payload_commit)


def node_digest(left: bytes, right: bytes) -> bytes:
    """Domain-separated internal Merkle node digest (0x01 prefix)."""
    return _sha256(b"\x01" + left + right)


def _keystream(key: bytes, nonce: bytes, length: int) -> bytes:
    out = bytearray()
    ctr = 0
    while len(out) < length:
        out.extend(_hmac_sha256(key, nonce + struct.pack(">Q", ctr)))
        ctr += 1
    return bytes(out[:length])


def encrypt_payload(enc_key: bytes, index: int, aad: bytes, plaintext: bytes) -> tuple[bytes, bytes]:
    """Pure-stdlib Encrypt-then-MAC (HMAC-SHA256-CTR + HMAC-SHA256 tag)."""
    nonce = struct.pack(">Q", index)
    ks = _keystream(enc_key, nonce, len(plaintext))
    ct = bytes(a ^ b for a, b in zip(plaintext, ks))
    mac_key = _hkdf_sha256(enc_key, b"etm-mac-v1")
    tag = _hmac_sha256(mac_key, b"\x20" + nonce + aad + struct.pack(">Q", len(ct)) + ct)
    return ct, tag


def decrypt_payload(enc_key: bytes, index: int, aad: bytes, ciphertext: bytes, tag: bytes) -> bytes:
    """Verify HMAC tag and decrypt payload."""
    nonce = struct.pack(">Q", index)
    mac_key = _hkdf_sha256(enc_key, b"etm-mac-v1")
    expected_tag = _hmac_sha256(mac_key, b"\x20" + nonce + aad + struct.pack(">Q", len(ciphertext)) + ciphertext)
    if not hmac.compare_digest(tag, expected_tag):
        raise ValueError(f"Ciphertext authentication failed for leaf {index}")
    ks = _keystream(enc_key, nonce, len(ciphertext))
    return bytes(a ^ b for a, b in zip(ciphertext, ks))


def key_fingerprint(enc_key: bytes) -> str:
    return _sha256(b"key-fp-v1:" + enc_key).hex()


@dataclass(frozen=True)
class LiveRecord:
    """Active encrypted audit entry prior to expiration."""

    index: int
    epoch: int
    expires_at_epoch: int
    record_type: str
    payload_len: int
    meta_hash: bytes
    salt: bytes
    payload_commit: bytes
    leaf_hash: bytes
    ciphertext: bytes
    auth_tag: bytes

    def serialized_bytes(self) -> int:
        # 5 ints (28B) + record_type + 4x32B hashes/salt/tag + ciphertext
        return 28 + len(self.record_type.encode("utf-8")) + 128 + len(self.ciphertext)


@dataclass(frozen=True)
class ErasureTombstone:
    """Fixed-size signed tombstone for an individually erased un-folded leaf."""

    index: int
    epoch: int
    expires_at_epoch: int
    erased_at_epoch: int
    meta_hash: bytes
    payload_commit: bytes
    leaf_hash: bytes
    receipt_hash: str
    tombstone_mac: str

    def serialized_bytes(self) -> int:
        # 4 ints (16B) + 3x32B hashes + 2x32B receipt/mac
        return 16 + 96 + 64


@dataclass(frozen=True)
class PrunedSubtreeAnchor:
    """Folded RFC 6962 aligned power-of-2 range where every leaf is erased."""

    start: int
    end: int
    subtree_root: bytes
    max_expires_at_epoch: int
    erased_at_epoch: int
    receipt_hash: str

    def serialized_bytes(self) -> int:
        # start, end, max_exp, erased_at (16B) + subtree_root (32B) + receipt_hash (32B)
        return 16 + 32 + 32


@dataclass(frozen=True)
class EpochErasureReceipt:
    """Chained signed receipt summarizing one compaction epoch batch."""

    erased_at_epoch: int
    prev_receipt_hash: str
    shredded_epochs: tuple[int, ...]
    shredded_key_fingerprints: tuple[str, ...]
    erased_leaf_indices: tuple[int, ...]
    folded_ranges: tuple[tuple[int, int], ...]
    receipt_hash: str
    receipt_mac: str

    def canonical_body(self) -> bytes:
        return _canonical_json(
            {
                "erased_at_epoch": self.erased_at_epoch,
                "erased_leaf_indices": list(self.erased_leaf_indices),
                "folded_ranges": [list(r) for r in self.folded_ranges],
                "prev_receipt_hash": self.prev_receipt_hash,
                "shredded_epochs": list(self.shredded_epochs),
                "shredded_key_fingerprints": list(self.shredded_key_fingerprints),
            }
        )

    def serialized_bytes(self) -> int:
        return len(self.canonical_body()) + 64


@dataclass(frozen=True)
class EpochCheckpoint:
    """Chained signed checkpoint binding tree root, erasure chain, and live keys."""

    epoch: int
    tree_size: int
    merkle_root: str
    prev_checkpoint_hash: str
    erasure_chain_head: str
    active_key_fingerprints: tuple[str, ...]
    checkpoint_hash: str
    checkpoint_mac: str

    def canonical_body(self) -> bytes:
        return _canonical_json(
            {
                "active_key_fingerprints": list(self.active_key_fingerprints),
                "epoch": self.epoch,
                "erasure_chain_head": self.erasure_chain_head,
                "merkle_root": self.merkle_root,
                "prev_checkpoint_hash": self.prev_checkpoint_hash,
                "tree_size": self.tree_size,
            }
        )

    def serialized_bytes(self) -> int:
        return len(self.canonical_body()) + 64


@dataclass(frozen=True)
class InclusionProof:
    """O(log N) RFC 6962 inclusion proof for a surviving leaf."""

    index: int
    tree_size: int
    leaf_hash: str
    # List of (side, sibling_hex) from leaf upward to root; side is "L" or "R"
    steps: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class SubtreeRangeProof:
    """RFC 6962 path proving a folded aligned subtree hash equals part of a root."""

    start: int
    end: int
    tree_size: int
    subtree_root: str
    steps: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class ErasureProof:
    """Verifiable proof-of-erasure for either an individual leaf or folded subtree."""

    mode: str  # "tombstone" or "folded_subtree"
    index: int
    epoch: int | None
    expires_at_epoch: int
    erased_at_epoch: int
    receipt: EpochErasureReceipt
    receipt_chain_tail: tuple[EpochErasureReceipt, ...]
    checkpoint_epoch: int
    epoch_key_fingerprint: str | None
    epoch_key_shredded: bool
    inclusion_proof: InclusionProof | None = None
    tombstone: ErasureTombstone | None = None
    subtree_anchor: PrunedSubtreeAnchor | None = None
    subtree_proof: SubtreeRangeProof | None = None


def verify_inclusion_proof(proof: InclusionProof, expected_root_hex: str) -> bool:
    """Verify an O(log N) RFC 6962 inclusion proof against an expected root."""
    if proof.tree_size <= 0 or not (0 <= proof.index < proof.tree_size):
        return False
    cur = bytes.fromhex(proof.leaf_hash)
    for side, sib_hex in proof.steps:
        sib = bytes.fromhex(sib_hex)
        if side == "L":
            cur = node_digest(sib, cur)
        elif side == "R":
            cur = node_digest(cur, sib)
        else:
            return False
    return hmac.compare_digest(cur.hex(), expected_root_hex)


def verify_subtree_range_proof(proof: SubtreeRangeProof, expected_root_hex: str) -> bool:
    """Verify a folded power-of-2 subtree anchor against an expected Merkle root."""
    if proof.tree_size <= 0 or not (0 <= proof.start < proof.end <= proof.tree_size):
        return False
    if not is_pow2(proof.end - proof.start) or proof.start % (proof.end - proof.start) != 0:
        return False
    cur = bytes.fromhex(proof.subtree_root)
    for side, sib_hex in proof.steps:
        sib = bytes.fromhex(sib_hex)
        if side == "L":
            cur = node_digest(sib, cur)
        elif side == "R":
            cur = node_digest(cur, sib)
        else:
            return False
    return hmac.compare_digest(cur.hex(), expected_root_hex)


def verify_erasure_proof(
    proof: ErasureProof,
    checkpoint: EpochCheckpoint,
    verify_mac_key: bytes,
) -> tuple[bool, str]:
    """Validate proof-of-erasure, expiry policy, receipt chain, and key absence."""
    # 1. Verify checkpoint authenticity
    cp_body = checkpoint.canonical_body()
    if _sha256(b"cp:" + cp_body).hex() != checkpoint.checkpoint_hash:
        return False, "checkpoint hash mismatch"
    expected_cp_mac = _hmac_sha256(verify_mac_key, b"cp-mac:" + cp_body).hex()
    if not hmac.compare_digest(checkpoint.checkpoint_mac, expected_cp_mac):
        return False, "checkpoint MAC invalid"

    # 2. Verify receipt chain links to checkpoint.erasure_chain_head
    if not proof.receipt_chain_tail:
        return False, "missing receipt chain tail"
    if proof.receipt_chain_tail[-1].receipt_hash != checkpoint.erasure_chain_head:
        return False, "receipt chain tail does not terminate at checkpoint head"
    prev_h = ZERO_HASH.hex()
    saw_target = False
    for idx_r, r in enumerate(proof.receipt_chain_tail):
        rbody = r.canonical_body()
        if idx_r > 0 and r.prev_receipt_hash != prev_h:
            return False, "broken erasure receipt chain link"
        rh = _sha256(b"er:" + rbody).hex()
        if rh != r.receipt_hash:
            return False, "erasure receipt hash mismatch"
        rmac = _hmac_sha256(verify_mac_key, b"er-mac:" + rbody).hex()
        if not hmac.compare_digest(r.receipt_mac, rmac):
            return False, "erasure receipt MAC invalid"
        if r.receipt_hash == proof.receipt.receipt_hash:
            saw_target = True
        prev_h = rh
    if not saw_target:
        return False, "target erasure receipt not found in checkpoint chain"

    # 3. Verify no premature erasure
    if proof.erased_at_epoch < proof.expires_at_epoch:
        return False, "premature erasure rejected (erased_at < expires_at)"

    # 4. Verify key shredding if claimed
    if proof.epoch_key_shredded:
        if not proof.epoch_key_fingerprint:
            return False, "missing shredded epoch key fingerprint"
        if proof.epoch_key_fingerprint in checkpoint.active_key_fingerprints:
            return False, "epoch key fingerprint is still active in checkpoint"
        if proof.epoch_key_fingerprint not in proof.receipt.shredded_key_fingerprints:
            return False, "epoch key fingerprint missing from erasure receipt"

    # 5. Mode-specific structural verification
    if proof.mode == "tombstone":
        ts = proof.tombstone
        inc = proof.inclusion_proof
        if ts is None or inc is None:
            return False, "missing tombstone or inclusion proof"
        if ts.index != proof.index or ts.receipt_hash != proof.receipt.receipt_hash:
            return False, "tombstone binding mismatch"
        if ts.erased_at_epoch < ts.expires_at_epoch:
            return False, "tombstone premature erasure"
        expected_leaf = leaf_digest(ts.meta_hash, ts.payload_commit)
        if expected_leaf != ts.leaf_hash or ts.leaf_hash.hex() != inc.leaf_hash:
            return False, "tombstone leaf digest mismatch"
        ts_mac = _hmac_sha256(
            verify_mac_key,
            b"ts-mac:" + struct.pack(">IIII", ts.index, ts.epoch, ts.expires_at_epoch, ts.erased_at_epoch)
            + ts.leaf_hash + bytes.fromhex(ts.receipt_hash),
        ).hex()
        if not hmac.compare_digest(ts.tombstone_mac, ts_mac):
            return False, "tombstone MAC invalid"
        if proof.index not in proof.receipt.erased_leaf_indices:
            return False, "leaf index missing from signed erasure receipt"
        if not verify_inclusion_proof(inc, checkpoint.merkle_root):
            return False, "tombstone inclusion proof failed against checkpoint root"
        return True, "tombstone_erasure_verified"

    if proof.mode == "folded_subtree":
        anc = proof.subtree_anchor
        sp = proof.subtree_proof
        if anc is None or sp is None:
            return False, "missing subtree anchor or range proof"
        if not (anc.start <= proof.index < anc.end):
            return False, "leaf index outside folded subtree anchor range"
        if anc.receipt_hash != proof.receipt.receipt_hash:
            return False, "anchor receipt binding mismatch"
        if anc.erased_at_epoch < anc.max_expires_at_epoch:
            return False, "folded subtree premature erasure"
        if (anc.start, anc.end) not in proof.receipt.folded_ranges:
            return False, "folded range missing from signed erasure receipt"
        if anc.subtree_root.hex() != sp.subtree_root:
            return False, "subtree root mismatch"
        if not verify_subtree_range_proof(sp, checkpoint.merkle_root):
            return False, "folded subtree proof failed against checkpoint root"
        return True, "folded_subtree_erasure_verified"

    return False, f"unknown erasure proof mode: {proof.mode!r}"


class RetentionAuditLog:
    """Append-only verifiable log with cryptographic erasure and subtree folding."""

    def __init__(self, master_secret: bytes, signing_key: bytes, start_epoch: int = 0) -> None:
        if len(master_secret) < 16 or len(signing_key) < 16:
            raise ValueError("master_secret and signing_key must be >= 16 bytes")
        if start_epoch < 0:
            raise ValueError("start_epoch must be non-negative")
        self._master_secret = master_secret
        self._signing_key = signing_key
        self._current_epoch = start_epoch
        self._tree_size = 0

        self._live: dict[int, LiveRecord] = {}
        self._tombstones: dict[int, ErasureTombstone] = {}
        self._anchors: dict[tuple[int, int], PrunedSubtreeAnchor] = {}
        self._epoch_indices: dict[int, list[int]] = {}
        self._epoch_max_exp: dict[int, int] = {}
        self._epoch_keys: dict[int, tuple[bytes, bytes]] = {}
        self._epoch_fps: dict[int, str] = {}
        self._shredded_fps: dict[int, str] = {}

        self._receipts: list[EpochErasureReceipt] = []
        self._receipt_by_hash: dict[str, EpochErasureReceipt] = {}
        self._checkpoints: list[EpochCheckpoint] = []
        self._checkpoint_boundaries: set[int] = set()
        self._root_cache: dict[tuple[int, int], bytes] = {}
        self._current_root: bytes = EMPTY_ROOT

    def _ensure_epoch_keys(self, epoch: int) -> tuple[bytes, bytes]:
        if epoch not in self._epoch_keys:
            if epoch in self._shredded_fps:
                raise ValueError(f"Epoch {epoch} keys have already been shredded")
            k_enc = _hkdf_sha256(self._master_secret, b"epoch-enc-v1:" + struct.pack(">I", epoch))
            k_salt = _hkdf_sha256(self._master_secret, b"epoch-salt-v1:" + struct.pack(">I", epoch))
            self._epoch_keys[epoch] = (k_enc, k_salt)
            self._epoch_fps[epoch] = key_fingerprint(k_enc)
        return self._epoch_keys[epoch]

    @property
    def tree_size(self) -> int:
        return self._tree_size

    @property
    def current_epoch(self) -> int:
        return self._current_epoch

    @property
    def checkpoints(self) -> tuple[EpochCheckpoint, ...]:
        return tuple(self._checkpoints)

    @property
    def receipts(self) -> tuple[EpochErasureReceipt, ...]:
        return tuple(self._receipts)

    def append(self, payload: bytes, record_type: str = "audit_event", ttl_epochs: int = 4) -> LiveRecord:
        if not isinstance(payload, (bytes, bytearray)):
            raise ValueError("payload must be bytes")
        if not record_type:
            raise ValueError("record_type must be non-empty")
        if ttl_epochs < 1:
            raise ValueError("ttl_epochs must be >= 1")
        payload_b = bytes(payload)
        idx = self._tree_size
        ep = self._current_epoch
        expires = ep + ttl_epochs
        k_enc, k_salt = self._ensure_epoch_keys(ep)
        salt = _hmac_sha256(k_salt, b"salt:" + struct.pack(">Q", idx))
        p_commit = salted_payload_commit(salt, payload_b)
        m_hash = leaf_meta_hash(idx, ep, expires, record_type, len(payload_b))
        l_hash = leaf_digest(m_hash, p_commit)
        ct, tag = encrypt_payload(k_enc, idx, m_hash, payload_b)

        rec = LiveRecord(
            index=idx,
            epoch=ep,
            expires_at_epoch=expires,
            record_type=record_type,
            payload_len=len(payload_b),
            meta_hash=m_hash,
            salt=salt,
            payload_commit=p_commit,
            leaf_hash=l_hash,
            ciphertext=ct,
            auth_tag=tag,
        )
        self._live[idx] = rec
        self._epoch_indices.setdefault(ep, []).append(idx)
        self._epoch_max_exp[ep] = max(self._epoch_max_exp.get(ep, expires), expires)
        self._tree_size += 1
        self._invalidate_path_cache(idx)
        self._current_root = self._subtree_hash(0, self._tree_size)
        return rec

    def read_payload(self, index: int) -> bytes:
        """Decrypt a surviving live record; fails after cryptographic erasure."""
        rec = self._live.get(index)
        if rec is None:
            raise KeyError(f"Record {index} has been erased or does not exist")
        if rec.epoch not in self._epoch_keys:
            raise KeyError(f"Epoch {rec.epoch} key has been shredded")
        k_enc, _ = self._epoch_keys[rec.epoch]
        return decrypt_payload(k_enc, rec.index, rec.meta_hash, rec.ciphertext, rec.auth_tag)

    def _invalidate_path_cache(self, index: int) -> None:
        # Remove cached internal nodes whose span could change with new leaves
        stale = [rng for rng in self._root_cache if rng[1] == self._tree_size - 1 or rng[0] <= index < rng[1]]
        for rng in stale:
            self._root_cache.pop(rng, None)

    def _find_enclosing_anchor(self, index: int) -> PrunedSubtreeAnchor | None:
        for (start, end), anc in self._anchors.items():
            if start <= index < end:
                return anc
        return None

    def _subtree_hash(self, start: int, end: int) -> bytes:
        if start >= end:
            return EMPTY_ROOT
        anc = self._anchors.get((start, end))
        if anc is not None:
            return anc.subtree_root
        cached = self._root_cache.get((start, end))
        if cached is not None:
            return cached
        span = end - start
        if span == 1:
            if start in self._live:
                h = self._live[start].leaf_hash
            elif start in self._tombstones:
                h = self._tombstones[start].leaf_hash
            else:
                raise RuntimeError(f"Missing leaf or enclosing anchor for index {start}")
            self._root_cache[(start, end)] = h
            return h
        k = largest_pow2_lt(span)
        h = node_digest(self._subtree_hash(start, start + k), self._subtree_hash(start + k, end))
        self._root_cache[(start, end)] = h
        return h

    def merkle_root(self, at_tree_size: int | None = None) -> bytes:
        ts = self._tree_size if at_tree_size is None else at_tree_size
        if ts < 0 or ts > self._tree_size:
            raise ValueError(f"Invalid tree_size {ts}")
        if ts == 0:
            return EMPTY_ROOT
        if ts == self._tree_size:
            return self._current_root
        return self._subtree_hash(0, ts)

    def seal_epoch(self) -> EpochCheckpoint:
        """Emit a chained signed checkpoint and advance to the next epoch."""
        ep = self._current_epoch
        prev_hash = self._checkpoints[-1].checkpoint_hash if self._checkpoints else ZERO_HASH.hex()
        erasure_head = self._receipts[-1].receipt_hash if self._receipts else ZERO_HASH.hex()
        active_fps = tuple(sorted(self._epoch_fps[e] for e in self._epoch_keys))
        root_hex = self._current_root.hex()

        cp_stub = EpochCheckpoint(
            epoch=ep,
            tree_size=self._tree_size,
            merkle_root=root_hex,
            prev_checkpoint_hash=prev_hash,
            erasure_chain_head=erasure_head,
            active_key_fingerprints=active_fps,
            checkpoint_hash="",
            checkpoint_mac="",
        )
        body = cp_stub.canonical_body()
        cp = EpochCheckpoint(
            epoch=ep,
            tree_size=self._tree_size,
            merkle_root=root_hex,
            prev_checkpoint_hash=prev_hash,
            erasure_chain_head=erasure_head,
            active_key_fingerprints=active_fps,
            checkpoint_hash=_sha256(b"cp:" + body).hex(),
            checkpoint_mac=_hmac_sha256(self._signing_key, b"cp-mac:" + body).hex(),
        )
        self._checkpoints.append(cp)
        self._checkpoint_boundaries.add(self._tree_size)
        self._current_epoch += 1
        return cp

    def _is_range_fully_erased(self, start: int, end: int) -> tuple[bool, int]:
        """Return (all_erased, max_expires_at_epoch) for an aligned range [start, end)."""
        if (start, end) in self._anchors:
            return True, self._anchors[(start, end)].max_expires_at_epoch
        span = end - start
        if span == 1:
            ts = self._tombstones.get(start)
            if ts is None:
                return False, 0
            return True, ts.expires_at_epoch
        # Check if exact child halves are already erased anchors/tombstones
        mid = start + span // 2
        ok_l, exp_l = self._is_range_fully_erased(start, mid)
        if not ok_l:
            return False, 0
        ok_r, exp_r = self._is_range_fully_erased(mid, end)
        if not ok_r:
            return False, 0
        return True, max(exp_l, exp_r)

    def _collect_maximal_fold_ranges(self) -> list[tuple[int, int, int, bytes]]:
        """Find maximal aligned power-of-2 ranges eligible for folding.

        Never folds across a sealed checkpoint tree_size boundary so every
        historical EpochCheckpoint root remains independently provable.
        """
        candidates: list[tuple[int, int, int, bytes]] = []

        def walk(start: int, end: int) -> None:
            span = end - start
            if span <= 1:
                return
            straddles_boundary = any(start < b < end for b in self._checkpoint_boundaries)
            if not straddles_boundary and is_pow2(span) and start % span == 0:
                if (start, end) not in self._anchors:
                    ok, max_exp = self._is_range_fully_erased(start, end)
                    if ok:
                        sroot = self._subtree_hash(start, end)
                        candidates.append((start, end, max_exp, sroot))
                        return
                else:
                    return
            k = largest_pow2_lt(span)
            walk(start, start + k)
            walk(start + k, end)

        if self._tree_size > 1:
            walk(0, self._tree_size)
        return candidates

    def compact_expired(self, as_of_epoch: int | None = None) -> EpochErasureReceipt | None:
        """Erase expired records, shred expired epoch keys, and fold erased subtrees."""
        eff_epoch = self._current_epoch if as_of_epoch is None else as_of_epoch
        if eff_epoch < self._current_epoch:
            raise ValueError("as_of_epoch cannot precede current_epoch")

        expired_indices = sorted(
            idx for idx, rec in self._live.items() if rec.expires_at_epoch <= eff_epoch
        )
        shredded_epochs: list[int] = []
        shredded_fps: list[str] = []

        # Shred keys for any active epoch where ALL entries have expired
        for ep in sorted(list(self._epoch_keys.keys())):
            max_exp = self._epoch_max_exp.get(ep)
            if max_exp is not None and max_exp <= eff_epoch:
                fp = self._epoch_fps.pop(ep)
                self._epoch_keys.pop(ep, None)
                self._shredded_fps[ep] = fp
                shredded_epochs.append(ep)
                shredded_fps.append(fp)

        if not expired_indices and not shredded_epochs:
            return None

        # First erase individual records into tombstones so folding can see them
        prev_r_hash = self._receipts[-1].receipt_hash if self._receipts else ZERO_HASH.hex()
        erased_records: list[LiveRecord] = []
        for idx in expired_indices:
            erased_records.append(self._live.pop(idx))

        # Temporarily insert tombstones with placeholder receipt hash, discover maximal folds
        temp_tombstones: dict[int, ErasureTombstone] = {}
        for rec in erased_records:
            temp_tombstones[rec.index] = ErasureTombstone(
                index=rec.index,
                epoch=rec.epoch,
                expires_at_epoch=rec.expires_at_epoch,
                erased_at_epoch=eff_epoch,
                meta_hash=rec.meta_hash,
                payload_commit=rec.payload_commit,
                leaf_hash=rec.leaf_hash,
                receipt_hash="",
                tombstone_mac="",
            )
            self._tombstones[rec.index] = temp_tombstones[rec.index]

        fold_candidates = self._collect_maximal_fold_ranges()
        folded_ranges = tuple((s, e) for s, e, _, _ in fold_candidates)
        folded_set: set[int] = set()
        for s, e, _, _ in fold_candidates:
            for i in range(s, e):
                folded_set.add(i)

        # Build canonical receipt binding shredded epochs, un-folded leaf indices, and folded ranges
        unfolded_indices = tuple(idx for idx in expired_indices if idx not in folded_set)
        stub = EpochErasureReceipt(
            erased_at_epoch=eff_epoch,
            prev_receipt_hash=prev_r_hash,
            shredded_epochs=tuple(shredded_epochs),
            shredded_key_fingerprints=tuple(shredded_fps),
            erased_leaf_indices=unfolded_indices,
            folded_ranges=folded_ranges,
            receipt_hash="",
            receipt_mac="",
        )
        rbody = stub.canonical_body()
        r_hash = _sha256(b"er:" + rbody).hex()
        r_mac = _hmac_sha256(self._signing_key, b"er-mac:" + rbody).hex()
        receipt = EpochErasureReceipt(
            erased_at_epoch=eff_epoch,
            prev_receipt_hash=prev_r_hash,
            shredded_epochs=tuple(shredded_epochs),
            shredded_key_fingerprints=tuple(shredded_fps),
            erased_leaf_indices=unfolded_indices,
            folded_ranges=folded_ranges,
            receipt_hash=r_hash,
            receipt_mac=r_mac,
        )

        # Finalize un-folded tombstones with signed MAC bound to receipt_hash
        for rec in erased_records:
            if rec.index in folded_set:
                self._tombstones.pop(rec.index, None)
                continue
            t_mac = _hmac_sha256(
                self._signing_key,
                b"ts-mac:" + struct.pack(">IIII", rec.index, rec.epoch, rec.expires_at_epoch, eff_epoch)
                + rec.leaf_hash + bytes.fromhex(r_hash),
            ).hex()
            self._tombstones[rec.index] = ErasureTombstone(
                index=rec.index,
                epoch=rec.epoch,
                expires_at_epoch=rec.expires_at_epoch,
                erased_at_epoch=eff_epoch,
                meta_hash=rec.meta_hash,
                payload_commit=rec.payload_commit,
                leaf_hash=rec.leaf_hash,
                receipt_hash=r_hash,
                tombstone_mac=t_mac,
            )

        # Commit folded subtree anchors and prune subsumed tombstones, child anchors, and cache entries
        for s, e, max_exp, sroot in fold_candidates:
            subsumed = [rng for rng in self._anchors if rng[0] >= s and rng[1] <= e]
            for rng in subsumed:
                self._anchors.pop(rng, None)
            for i in range(s, e):
                self._tombstones.pop(i, None)
            subsumed_cache = [rng for rng in self._root_cache if rng[0] >= s and rng[1] <= e and rng != (s, e)]
            for rng in subsumed_cache:
                self._root_cache.pop(rng, None)
            self._anchors[(s, e)] = PrunedSubtreeAnchor(
                start=s,
                end=e,
                subtree_root=sroot,
                max_expires_at_epoch=max_exp,
                erased_at_epoch=eff_epoch,
                receipt_hash=r_hash,
            )
            self._root_cache[(s, e)] = sroot

        self._receipts.append(receipt)
        self._receipt_by_hash[r_hash] = receipt
        # Invariant check: Merkle root must remain bit-for-bit identical
        assert self._subtree_hash(0, self._tree_size) == self._current_root
        return receipt

    def prove_inclusion(self, index: int, at_tree_size: int | None = None) -> InclusionProof:
        """Generate an O(log N) inclusion proof for a surviving leaf (or un-folded tombstone)."""
        ts = self._tree_size if at_tree_size is None else at_tree_size
        if not (0 <= index < ts <= self._tree_size):
            raise ValueError(f"index={index} out of bounds for tree_size={ts}")
        if self._find_enclosing_anchor(index) is not None:
            raise KeyError(f"Leaf {index} was folded into a pruned subtree anchor")
        if index in self._live:
            lh = self._live[index].leaf_hash
        elif index in self._tombstones:
            lh = self._tombstones[index].leaf_hash
        else:
            raise KeyError(f"Leaf {index} missing")

        steps: list[tuple[str, str]] = []

        def descend(start: int, end: int) -> None:
            span = end - start
            if span == 1:
                return
            k = largest_pow2_lt(span)
            mid = start + k
            if index < mid:
                sib = self._subtree_hash(mid, end)
                descend(start, mid)
                steps.append(("R", sib.hex()))
            else:
                sib = self._subtree_hash(start, mid)
                descend(mid, end)
                steps.append(("L", sib.hex()))

        descend(0, ts)
        return InclusionProof(index=index, tree_size=ts, leaf_hash=lh.hex(), steps=tuple(steps))

    def prove_subtree_range(self, start: int, end: int, at_tree_size: int | None = None) -> SubtreeRangeProof:
        """Generate an RFC 6962 path from a folded aligned subtree anchor to the root."""
        ts = self._tree_size if at_tree_size is None else at_tree_size
        if (start, end) not in self._anchors:
            raise KeyError(f"No folded subtree anchor for [{start}, {end})")
        if not (0 <= start < end <= ts <= self._tree_size):
            raise ValueError(f"Anchor [{start}, {end}) out of bounds for tree_size={ts}")
        sroot = self._anchors[(start, end)].subtree_root
        steps: list[tuple[str, str]] = []

        def descend(lo: int, hi: int) -> None:
            if lo == start and hi == end:
                return
            k = largest_pow2_lt(hi - lo)
            mid = lo + k
            if end <= mid:
                sib = self._subtree_hash(mid, hi)
                descend(lo, mid)
                steps.append(("R", sib.hex()))
            elif start >= mid:
                sib = self._subtree_hash(lo, mid)
                descend(mid, hi)
                steps.append(("L", sib.hex()))
            else:
                raise RuntimeError(f"Anchor [{start}, {end}) straddles RFC 6962 split {mid}")

        descend(0, ts)
        return SubtreeRangeProof(
            start=start,
            end=end,
            tree_size=ts,
            subtree_root=sroot.hex(),
            steps=tuple(steps),
        )

    def _receipt_chain_for_checkpoint(self, checkpoint: EpochCheckpoint) -> tuple[EpochErasureReceipt, ...]:
        out: list[EpochErasureReceipt] = []
        for r in self._receipts:
            out.append(r)
            if r.receipt_hash == checkpoint.erasure_chain_head:
                return tuple(out)
        return ()

    def prove_erasure(self, index: int, checkpoint: EpochCheckpoint | None = None) -> ErasureProof:
        """Produce a standalone proof-of-erasure anchored to a sealed checkpoint."""
        cp = checkpoint if checkpoint is not None else self._checkpoints[-1]
        tail = self._receipt_chain_for_checkpoint(cp)
        if not tail:
            raise ValueError("Checkpoint erasure chain head does not match log receipts")

        if index in self._tombstones:
            ts = self._tombstones[index]
            receipt = self._receipt_by_hash[ts.receipt_hash]
            inc = self.prove_inclusion(index, at_tree_size=cp.tree_size)
            shredded_fp = self._shredded_fps.get(ts.epoch)
            return ErasureProof(
                mode="tombstone",
                index=index,
                epoch=ts.epoch,
                expires_at_epoch=ts.expires_at_epoch,
                erased_at_epoch=ts.erased_at_epoch,
                receipt=receipt,
                receipt_chain_tail=tail,
                checkpoint_epoch=cp.epoch,
                epoch_key_fingerprint=shredded_fp,
                epoch_key_shredded=shredded_fp is not None,
                inclusion_proof=inc,
                tombstone=ts,
            )

        anc = self._find_enclosing_anchor(index)
        if anc is not None:
            receipt = self._receipt_by_hash[anc.receipt_hash]
            sp = self.prove_subtree_range(anc.start, anc.end, at_tree_size=cp.tree_size)
            # Determine if a unique shredded epoch owns this range (optional bonus proof)
            ep_match: int | None = None
            for ep in receipt.shredded_epochs:
                idxs = self._epoch_indices.get(ep) or []
                if idxs and idxs[0] <= index <= idxs[-1]:
                    ep_match = ep
                    break
            shredded_fp = self._shredded_fps.get(ep_match) if ep_match is not None else None
            return ErasureProof(
                mode="folded_subtree",
                index=index,
                epoch=ep_match,
                expires_at_epoch=anc.max_expires_at_epoch,
                erased_at_epoch=anc.erased_at_epoch,
                receipt=receipt,
                receipt_chain_tail=tail,
                checkpoint_epoch=cp.epoch,
                epoch_key_fingerprint=shredded_fp,
                epoch_key_shredded=shredded_fp is not None,
                subtree_anchor=anc,
                subtree_proof=sp,
            )

        raise KeyError(f"Record {index} has not been erased")

    def storage_breakdown(self) -> dict[str, int]:
        """Compute deterministic serialized storage footprint in bytes."""
        live_bytes = sum(r.serialized_bytes() for r in self._live.values())
        tombstone_bytes = sum(t.serialized_bytes() for t in self._tombstones.values())
        anchor_bytes = sum(a.serialized_bytes() for a in self._anchors.values())
        receipt_bytes = sum(r.serialized_bytes() for r in self._receipts)
        checkpoint_bytes = sum(c.serialized_bytes() for c in self._checkpoints)
        key_bytes = len(self._epoch_keys) * 64
        total_bytes = live_bytes + tombstone_bytes + anchor_bytes + receipt_bytes + checkpoint_bytes + key_bytes
        return {
            "live_record_bytes": live_bytes,
            "tombstone_bytes": tombstone_bytes,
            "anchor_bytes": anchor_bytes,
            "receipt_bytes": receipt_bytes,
            "checkpoint_bytes": checkpoint_bytes,
            "active_key_bytes": key_bytes,
            "total_bytes": total_bytes,
            "live_count": len(self._live),
            "tombstone_count": len(self._tombstones),
            "anchor_count": len(self._anchors),
            "active_epoch_keys": len(self._epoch_keys),
        }


def compute_rfc6962_root(leaves: list[bytes]) -> bytes:
    """Compute RFC 6962 Merkle root over a list of 32-byte leaf hashes."""
    n = len(leaves)
    if n == 0:
        return EMPTY_ROOT
    if n == 1:
        return leaves[0]
    k = largest_pow2_lt(n)
    return node_digest(compute_rfc6962_root(leaves[:k]), compute_rfc6962_root(leaves[k:]))


def generate_synthetic_workload(
    seed: int = 20261225,
    n_epochs: int = 16,
    records_per_epoch: int = 256,
    mixed_ttl: bool = False,
) -> list[tuple[int, bytes, str, int]]:
    """Generate synthetic audit events (epoch, payload, record_type, ttl_epochs)."""
    rng = random.Random(seed)
    record_types = ("config_update", "artifact_release", "job_dispatch", "telemetry_flush")
    events: list[tuple[int, bytes, str, int]] = []
    for ep in range(n_epochs):
        for j in range(records_per_epoch):
            size = rng.randint(512, 1024)
            rtype = record_types[(ep + j) % len(record_types)]
            payload = f"ep={ep};seq={j};type={rtype};pad=".encode("ascii")
            payload = payload + rng.randbytes(max(1, size - len(payload)))
            if mixed_ttl:
                # 75% expire before final epoch 16; 25% survive with long TTL
                ttl = 1 if (j % 4 != 0) else 20
            else:
                # Epochs 0..11 expire by epoch 16; epochs 12..15 survive
                ttl = (12 - ep) if ep < 12 else 10
                ttl = max(1, ttl)
            events.append((ep, payload, rtype, ttl))
    return events
