# Copyright 2026 ambientchiefbridge-cmd
# Licensed under the Apache License, Version 2.0 (see repository LICENSE).
"""Dual-Anchor Append-Only Transparency Log with MMR Proofs & Detached RFC 3161 Checkpoints."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import hmac
import json
import struct
from typing import Any

SHA256_OID_DER = bytes.fromhex("0609608648016503040201")
SIGNED_DATA_OID_DER = bytes.fromhex("06092a864886f70d010702")
TST_INFO_OID_DER = bytes.fromhex("060b2a864886f70d0109100104")
TSA_POLICY_OID_DER = bytes.fromhex("060a2b0601040183b21b0101")
EMPTY_MMR_SENTINEL = hashlib.sha256(b"OPA_MMR_EMPTY_V1").digest()


def _sha256(data: bytes) -> bytes:
    return hashlib.sha256(data).digest()


def _canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def mmr_node_count(leaf_count: int) -> int:
    """Exact post-order MMR node count for leaf_count leaves: 2*N - popcount(N)."""
    if leaf_count < 0:
        raise ValueError("leaf_count must be non-negative")
    return 2 * leaf_count - leaf_count.bit_count()


def hash_mmr_leaf(leaf_index: int, payload: bytes) -> bytes:
    """Domain-separated leaf digest committing to leaf index and raw payload."""
    if leaf_index < 0:
        raise ValueError("leaf_index must be non-negative")
    return _sha256(b"\x00" + struct.pack(">Q", leaf_index) + payload)


def hash_mmr_internal(height: int, left: bytes, right: bytes) -> bytes:
    """Domain-separated internal node digest committing to tree height."""
    if height < 1 or height > 255:
        raise ValueError(f"invalid MMR node height: {height}")
    return _sha256(b"\x01" + struct.pack(">B", height) + left + right)


def bag_mmr_peaks(peaks: list[bytes], tree_size: int) -> bytes:
    """Bind ordered mountain peaks and exact tree_size into a single root digest."""
    if tree_size == 0:
        if peaks:
            raise ValueError("empty tree must have zero peaks")
        return EMPTY_MMR_SENTINEL
    if not peaks:
        raise ValueError("non-empty tree must have at least one peak")
    acc = peaks[-1]
    for peak in reversed(peaks[:-1]):
        acc = _sha256(b"\x02" + peak + acc)
    return _sha256(b"\x03" + struct.pack(">Q", tree_size) + acc)


def expected_peak_specs(tree_size: int) -> list[tuple[int, int]]:
    """Return ordered (first_leaf, height) pairs for all peaks in [0, tree_size)."""
    if tree_size < 0:
        raise ValueError("tree_size must be non-negative")
    specs: list[tuple[int, int]] = []
    cursor = 0
    for bit in range(tree_size.bit_length() - 1, -1, -1):
        if (tree_size >> bit) & 1:
            specs.append((cursor, bit))
            cursor += 1 << bit
    return specs


def dyadic_extension_specs(old_size: int, new_size: int) -> list[tuple[int, int]]:
    """Return canonical minimal aligned dyadic blocks (pos, height) partitioning [old_size, new_size)."""
    if old_size < 1 or new_size < old_size:
        raise ValueError("require 1 <= old_size <= new_size")
    blocks: list[tuple[int, int]] = []
    pos = old_size
    while pos < new_size:
        tz = (pos & -pos).bit_length() - 1
        rem = new_size - pos
        max_fit = rem.bit_length() - 1
        h = min(tz, max_fit)
        blocks.append((pos, h))
        pos += 1 << h
    return blocks


@dataclass(frozen=True)
class MMRNode:
    node_index: int
    height: int
    first_leaf: int
    leaf_count: int
    left_child: int | None
    right_child: int | None
    digest: bytes


@dataclass(frozen=True)
class InclusionProof:
    leaf_index: int
    tree_size: int
    leaf_digest_hex: str
    siblings_hex: tuple[str, ...]
    peaks_left_hex: tuple[str, ...]
    peaks_right_hex: tuple[str, ...]

    @property
    def proof_hash_count(self) -> int:
        return len(self.siblings_hex) + len(self.peaks_left_hex) + len(self.peaks_right_hex)


@dataclass(frozen=True)
class ConsistencyProof:
    old_size: int
    new_size: int
    old_peaks_hex: tuple[str, ...]
    extension_nodes_hex: tuple[str, ...]

    @property
    def proof_hash_count(self) -> int:
        return len(self.old_peaks_hex) + len(self.extension_nodes_hex)


class MerkleMountainRange:
    """Append-only post-order Merkle Mountain Range supporting historical inclusion & consistency proofs."""

    def __init__(self) -> None:
        self._nodes: list[MMRNode] = []
        self._stack: list[MMRNode] = []
        self._leaf_count: int = 0
        self._payloads: list[bytes] = []

    @property
    def leaf_count(self) -> int:
        return self._leaf_count

    @property
    def node_count(self) -> int:
        return len(self._nodes)

    @property
    def nodes(self) -> tuple[MMRNode, ...]:
        return tuple(self._nodes)

    def append(self, payload: bytes) -> int:
        """Append payload as leaf N and merge equal-height trailing mountain peaks."""
        leaf_idx = self._leaf_count
        digest = hash_mmr_leaf(leaf_idx, payload)
        node = MMRNode(
            node_index=len(self._nodes),
            height=0,
            first_leaf=leaf_idx,
            leaf_count=1,
            left_child=None,
            right_child=None,
            digest=digest,
        )
        self._nodes.append(node)
        self._stack.append(node)
        self._payloads.append(bytes(payload))
        self._leaf_count += 1

        while len(self._stack) >= 2 and self._stack[-1].height == self._stack[-2].height:
            right = self._stack.pop()
            left = self._stack.pop()
            parent_h = left.height + 1
            parent = MMRNode(
                node_index=len(self._nodes),
                height=parent_h,
                first_leaf=left.first_leaf,
                leaf_count=left.leaf_count + right.leaf_count,
                left_child=left.node_index,
                right_child=right.node_index,
                digest=hash_mmr_internal(parent_h, left.digest, right.digest),
            )
            self._nodes.append(parent)
            self._stack.append(parent)

        return leaf_idx

    def _peaks_at(self, tree_size: int) -> list[MMRNode]:
        if tree_size < 0 or tree_size > self._leaf_count:
            raise ValueError(f"tree_size {tree_size} out of bounds [0, {self._leaf_count}]")
        if tree_size == self._leaf_count:
            return list(self._stack)
        peaks: list[MMRNode] = []
        for cursor, bit in expected_peak_specs(tree_size):
            end_count = cursor + (1 << bit)
            peak_idx = mmr_node_count(end_count) - 1
            peak = self._nodes[peak_idx]
            if peak.first_leaf != cursor or peak.height != bit:
                raise RuntimeError("internal MMR post-order invariant mismatch")
            peaks.append(peak)
        return peaks

    def _subtree_at(self, pos: int, height: int, tree_size: int) -> MMRNode:
        """Locate aligned dyadic subtree [pos, pos + 2^height) inside [0, tree_size)."""
        span = 1 << height
        if pos < 0 or pos % span != 0 or pos + span > tree_size:
            raise ValueError(f"invalid aligned subtree ({pos}, {height}) within {tree_size}")
        cur: MMRNode | None = None
        for peak in self._peaks_at(tree_size):
            if peak.first_leaf <= pos < peak.first_leaf + peak.leaf_count:
                cur = peak
                break
        if cur is None:
            raise RuntimeError(f"no peak covers {pos}")
        while cur.height > height:
            assert cur.left_child is not None and cur.right_child is not None
            left_node = self._nodes[cur.left_child]
            if pos < left_node.first_leaf + left_node.leaf_count:
                cur = left_node
            else:
                cur = self._nodes[cur.right_child]
        if cur.first_leaf != pos or cur.height != height:
            raise RuntimeError("failed to reach aligned dyadic node")
        return cur

    def root(self, tree_size: int | None = None) -> bytes:
        size = self._leaf_count if tree_size is None else tree_size
        peaks = [p.digest for p in self._peaks_at(size)]
        return bag_mmr_peaks(peaks, size)

    def root_hex(self, tree_size: int | None = None) -> str:
        return self.root(tree_size).hex()

    def inclusion_proof(self, leaf_index: int, tree_size: int | None = None) -> InclusionProof:
        size = self._leaf_count if tree_size is None else tree_size
        if leaf_index < 0 or leaf_index >= size:
            raise ValueError(f"leaf_index {leaf_index} out of bounds for tree_size {size}")
        peaks = self._peaks_at(size)
        target_pos = -1
        for idx, p in enumerate(peaks):
            if p.first_leaf <= leaf_index < p.first_leaf + p.leaf_count:
                target_pos = idx
                break
        assert target_pos >= 0
        peaks_left = tuple(p.digest.hex() for p in peaks[:target_pos])
        peaks_right = tuple(p.digest.hex() for p in peaks[target_pos + 1 :])

        siblings: list[str] = []
        cur = peaks[target_pos]
        while cur.height > 0:
            assert cur.left_child is not None and cur.right_child is not None
            left_node = self._nodes[cur.left_child]
            right_node = self._nodes[cur.right_child]
            if leaf_index < left_node.first_leaf + left_node.leaf_count:
                siblings.append(right_node.digest.hex())
                cur = left_node
            else:
                siblings.append(left_node.digest.hex())
                cur = right_node
        siblings.reverse()  # bottom-up order from height 0 to peak_height - 1

        return InclusionProof(
            leaf_index=leaf_index,
            tree_size=size,
            leaf_digest_hex=cur.digest.hex(),
            siblings_hex=tuple(siblings),
            peaks_left_hex=peaks_left,
            peaks_right_hex=peaks_right,
        )

    @staticmethod
    def verify_inclusion(payload: bytes, proof: InclusionProof, expected_root_hex: str) -> bool:
        if proof.leaf_index < 0 or proof.leaf_index >= proof.tree_size:
            return False
        leaf_digest = hash_mmr_leaf(proof.leaf_index, payload)
        if not hmac.compare_digest(leaf_digest.hex(), proof.leaf_digest_hex):
            return False

        specs = expected_peak_specs(proof.tree_size)
        target_peak_idx = -1
        target_first = 0
        target_height = 0
        for idx, (first_leaf, h) in enumerate(specs):
            if first_leaf <= proof.leaf_index < first_leaf + (1 << h):
                target_peak_idx = idx
                target_first = first_leaf
                target_height = h
                break
        if target_peak_idx < 0:
            return False
        if len(proof.peaks_left_hex) != target_peak_idx:
            return False
        if len(proof.peaks_right_hex) != (len(specs) - target_peak_idx - 1):
            return False
        if len(proof.siblings_hex) != target_height:
            return False

        try:
            acc = leaf_digest
            local_pos = proof.leaf_index - target_first
            for level, sib_hex in enumerate(proof.siblings_hex):
                sib = bytes.fromhex(sib_hex)
                if len(sib) != 32:
                    return False
                if (local_pos >> level) & 1:
                    acc = hash_mmr_internal(level + 1, sib, acc)
                else:
                    acc = hash_mmr_internal(level + 1, acc, sib)
            peaks = [bytes.fromhex(h) for h in proof.peaks_left_hex] + [acc] + [bytes.fromhex(h) for h in proof.peaks_right_hex]
            if any(len(p) != 32 for p in peaks):
                return False
            recomputed_root = bag_mmr_peaks(peaks, proof.tree_size).hex()
        except ValueError:
            return False
        return hmac.compare_digest(recomputed_root, expected_root_hex)

    def consistency_proof(self, old_size: int, new_size: int | None = None) -> ConsistencyProof:
        nsize = self._leaf_count if new_size is None else new_size
        if old_size < 1 or old_size > nsize or nsize > self._leaf_count:
            raise ValueError(f"invalid consistency range old_size={old_size}, new_size={nsize}")
        old_peaks = tuple(p.digest.hex() for p in self._peaks_at(old_size))
        ext_specs = dyadic_extension_specs(old_size, nsize)
        ext_nodes = tuple(self._subtree_at(pos, h, nsize).digest.hex() for pos, h in ext_specs)
        return ConsistencyProof(
            old_size=old_size,
            new_size=nsize,
            old_peaks_hex=old_peaks,
            extension_nodes_hex=ext_nodes,
        )

    @staticmethod
    def verify_consistency(
        old_size: int,
        new_size: int,
        old_root_hex: str,
        new_root_hex: str,
        proof: ConsistencyProof,
    ) -> bool:
        if old_size < 1 or new_size < old_size:
            return False
        if proof.old_size != old_size or proof.new_size != new_size:
            return False
        old_specs = expected_peak_specs(old_size)
        ext_specs = dyadic_extension_specs(old_size, new_size)
        if len(proof.old_peaks_hex) != len(old_specs):
            return False
        if len(proof.extension_nodes_hex) != len(ext_specs):
            return False

        try:
            old_peaks = [bytes.fromhex(h) for h in proof.old_peaks_hex]
            ext_nodes = [bytes.fromhex(h) for h in proof.extension_nodes_hex]
            if any(len(p) != 32 for p in old_peaks) or any(len(e) != 32 for e in ext_nodes):
                return False
        except ValueError:
            return False

        recomputed_old = bag_mmr_peaks(old_peaks, old_size).hex()
        if not hmac.compare_digest(recomputed_old, old_root_hex):
            return False

        stack: list[tuple[int, bytes]] = [(h, digest) for (_, h), digest in zip(old_specs, old_peaks)]
        for (_, ext_h), ext_digest in zip(ext_specs, ext_nodes):
            stack.append((ext_h, ext_digest))
            while len(stack) >= 2 and stack[-1][0] == stack[-2][0]:
                h_r, right_d = stack.pop()
                _, left_d = stack.pop()
                stack.append((h_r + 1, hash_mmr_internal(h_r + 1, left_d, right_d)))

        expected_new_heights = [h for _, h in expected_peak_specs(new_size)]
        if [h for h, _ in stack] != expected_new_heights:
            return False
        recomputed_new = bag_mmr_peaks([d for _, d in stack], new_size).hex()
        return hmac.compare_digest(recomputed_new, new_root_hex)


# --- ASN.1 DER RFC 3161 TimeStampResp Codec & Verifier ---


def _der_len(n: int) -> bytes:
    if n < 0x80:
        return bytes([n])
    raw = n.to_bytes((n.bit_length() + 7) // 8, "big")
    return bytes([0x80 | len(raw)]) + raw


def _der_tlv(tag: int, body: bytes) -> bytes:
    return bytes([tag]) + _der_len(len(body)) + body


def _der_int(val: int) -> bytes:
    if val < 0:
        raise ValueError("negative integer unsupported")
    if val == 0:
        raw = b"\x00"
    else:
        raw = val.to_bytes((val.bit_length() + 7) // 8, "big")
        if raw[0] & 0x80:
            raw = b"\x00" + raw
    return _der_tlv(0x02, raw)


def _read_der_tlv(data: bytes, offset: int) -> tuple[int, bytes, int]:
    if offset >= len(data):
        raise ValueError("unexpected EOF in DER")
    tag = data[offset]
    offset += 1
    if offset >= len(data):
        raise ValueError("missing DER length byte")
    first = data[offset]
    offset += 1
    if first < 0x80:
        length = first
    else:
        nbytes = first & 0x7F
        if nbytes == 0 or offset + nbytes > len(data):
            raise ValueError("invalid long-form DER length")
        length = int.from_bytes(data[offset : offset + nbytes], "big")
        offset += nbytes
    if offset + length > len(data):
        raise ValueError("DER value truncated")
    return tag, data[offset : offset + length], offset + length


def _read_der_children(body: bytes) -> list[tuple[int, bytes]]:
    items: list[tuple[int, bytes]] = []
    pos = 0
    while pos < len(body):
        tag, val, pos = _read_der_tlv(body, pos)
        items.append((tag, val))
    return items


@dataclass(frozen=True)
class Checkpoint:
    log_id: str
    epoch: int
    tree_size: int
    mmr_root_hex: str
    issued_at_utc: str
    operator_sig_hex: str

    def body_dict(self) -> dict[str, Any]:
        return {
            "log_id": self.log_id,
            "epoch": self.epoch,
            "tree_size": self.tree_size,
            "mmr_root_hex": self.mmr_root_hex,
            "issued_at_utc": self.issued_at_utc,
        }

    def checkpoint_digest(self) -> bytes:
        """Canonical 32-byte commitment handed to the RFC 3161 TSA."""
        envelope = dict(self.body_dict())
        envelope["operator_sig_hex"] = self.operator_sig_hex
        return _sha256(b"OPA_CKPT_TSA_V1|" + _canonical_json_bytes(envelope))


@dataclass(frozen=True)
class AnchoredCheckpoint:
    checkpoint: Checkpoint
    tsa_url: str
    nonce_hex: str
    tsr_der: bytes


class DeterministicTSA:
    """Deterministic RFC 3161 DER Time-Stamp Authority for offline verifiable anchors."""

    def __init__(self, tsa_url: str, tsa_secret: bytes) -> None:
        self.tsa_url = tsa_url
        self._secret = bytes(tsa_secret)
        self._serial = 1000

    def stamp(
        self,
        digest_bytes: bytes,
        nonce: int,
        gen_time_utc: datetime,
        pki_status: int = 0,
    ) -> bytes:
        if len(digest_bytes) != 32:
            raise ValueError("digest_bytes must be 32 bytes")
        self._serial += 1
        gen_str = gen_time_utc.astimezone(timezone.utc).strftime("%Y%m%d%H%M%SZ").encode("ascii")

        alg_id = _der_tlv(0x30, SHA256_OID_DER + b"\x05\x00")
        msg_imprint = _der_tlv(0x30, alg_id + _der_tlv(0x04, digest_bytes))
        tsa_name = _der_tlv(0xA0, _der_tlv(0x0C, self.tsa_url.encode("utf-8")))
        tst_info_body = (
            _der_int(1)
            + TSA_POLICY_OID_DER
            + msg_imprint
            + _der_int(self._serial)
            + _der_tlv(0x18, gen_str)
            + _der_int(nonce)
            + tsa_name
        )
        tst_info_der = _der_tlv(0x30, tst_info_body)

        tsa_mac = hmac.new(self._secret, b"OPA_TSA_V1|" + tst_info_der, hashlib.sha256).digest()
        tsa_key_fp = _sha256(b"OPA_TSA_KEY|" + self._secret)
        signer_info = _der_tlv(
            0x30,
            _der_int(1)
            + _der_tlv(0x04, tsa_key_fp)
            + alg_id
            + _der_tlv(0x04, tsa_mac + _sha256(tsa_mac + tst_info_der)),
        )
        encap_ci = _der_tlv(0x30, TST_INFO_OID_DER + _der_tlv(0xA0, _der_tlv(0x04, tst_info_der)))
        signed_data = _der_tlv(
            0x30,
            _der_int(3)
            + _der_tlv(0x31, alg_id)
            + encap_ci
            + _der_tlv(0x31, signer_info),
        )
        content_info = _der_tlv(0x30, SIGNED_DATA_OID_DER + _der_tlv(0xA0, signed_data))
        status_info = _der_tlv(0x30, _der_int(pki_status))
        return _der_tlv(0x30, status_info + content_info)


@dataclass(frozen=True)
class TSRInspection:
    valid: bool
    reason: str
    pki_status: int = -1
    serial: int = -1
    gen_time_epoch_s: int = -1


def inspect_detached_tsr(
    tsr_der: bytes,
    expected_digest: bytes,
    expected_nonce: int,
    tsa_secret: bytes | None = None,
) -> TSRInspection:
    """Strictly parse ASN.1 DER TimeStampResp, check PKIStatus, SHA-256 imprint, nonce, and TSA MAC."""
    if len(tsr_der) < 256:
        return TSRInspection(False, f"TSR too small ({len(tsr_der)} bytes)")
    if len(expected_digest) != 32:
        return TSRInspection(False, "expected_digest must be 32 bytes")

    try:
        outer_tag, outer_body, end_off = _read_der_tlv(tsr_der, 0)
        if outer_tag != 0x30 or end_off != len(tsr_der):
            return TSRInspection(False, "malformed outer TimeStampResp SEQUENCE")
        resp_items = _read_der_children(outer_body)
        if len(resp_items) < 2 or resp_items[0][0] != 0x30 or resp_items[1][0] != 0x30:
            return TSRInspection(False, "missing PKIStatusInfo or ContentInfo")

        st_items = _read_der_children(resp_items[0][1])
        if not st_items or st_items[0][0] != 0x02:
            return TSRInspection(False, "missing PKIStatus INTEGER")
        pki_status = int.from_bytes(st_items[0][1], "big")
        if pki_status not in (0, 1):
            return TSRInspection(False, f"rejected PKIStatus={pki_status}", pki_status=pki_status)

        ci_items = _read_der_children(resp_items[1][1])
        if len(ci_items) != 2 or ci_items[0][0] != 0x06 or ci_items[1][0] != 0xA0:
            return TSRInspection(False, "invalid ContentInfo structure", pki_status=pki_status)
        if _der_tlv(0x06, ci_items[0][1]) != SIGNED_DATA_OID_DER:
            return TSRInspection(False, "ContentInfo OID is not SignedData", pki_status=pki_status)

        sd_tag, sd_body, sd_end = _read_der_tlv(ci_items[1][1], 0)
        if sd_tag != 0x30 or sd_end != len(ci_items[1][1]):
            return TSRInspection(False, "invalid SignedData SEQUENCE", pki_status=pki_status)
        sd_items = _read_der_children(sd_body)
        if len(sd_items) < 4:
            return TSRInspection(False, "incomplete SignedData fields", pki_status=pki_status)

        encap_items = _read_der_children(sd_items[2][1])
        if len(encap_items) != 2 or _der_tlv(0x06, encap_items[0][1]) != TST_INFO_OID_DER:
            return TSRInspection(False, "encapContentInfo is not TSTInfo", pki_status=pki_status)
        oct_tag, oct_body, oct_end = _read_der_tlv(encap_items[1][1], 0)
        if oct_tag != 0x04 or oct_end != len(encap_items[1][1]):
            return TSRInspection(False, "missing TSTInfo OCTET STRING", pki_status=pki_status)
        tst_info_der = oct_body

        tst_tag, tst_body, tst_end = _read_der_tlv(tst_info_der, 0)
        if tst_tag != 0x30 or tst_end != len(tst_info_der):
            return TSRInspection(False, "invalid TSTInfo SEQUENCE", pki_status=pki_status)
        tst_items = _read_der_children(tst_body)
        if len(tst_items) < 6:
            return TSRInspection(False, "incomplete TSTInfo fields", pki_status=pki_status)

        mi_items = _read_der_children(tst_items[2][1])
        if len(mi_items) != 2 or mi_items[0][0] != 0x30 or mi_items[1][0] != 0x04:
            return TSRInspection(False, "invalid MessageImprint", pki_status=pki_status)
        alg_items = _read_der_children(mi_items[0][1])
        if not alg_items or _der_tlv(0x06, alg_items[0][1]) != SHA256_OID_DER:
            return TSRInspection(False, "MessageImprint is not SHA-256", pki_status=pki_status)
        if not hmac.compare_digest(mi_items[1][1], expected_digest):
            return TSRInspection(False, "MessageImprint digest mismatch", pki_status=pki_status)

        serial = int.from_bytes(tst_items[3][1], "big")
        gen_bytes = tst_items[4][1].decode("ascii")
        gen_dt = datetime.strptime(gen_bytes, "%Y%m%d%H%M%SZ").replace(tzinfo=timezone.utc)
        gen_epoch_s = int(gen_dt.timestamp())

        nonce_tag, nonce_raw = tst_items[5]
        if nonce_tag != 0x02 or int.from_bytes(nonce_raw, "big") != expected_nonce:
            return TSRInspection(False, "TSTInfo nonce mismatch", pki_status=pki_status)

        if tsa_secret is not None:
            si_set_items = _read_der_children(sd_items[3][1])
            if not si_set_items or si_set_items[0][0] != 0x30:
                return TSRInspection(False, "missing SignerInfo", pki_status=pki_status)
            si_fields = _read_der_children(si_set_items[0][1])
            if len(si_fields) < 4 or si_fields[3][0] != 0x04 or len(si_fields[3][1]) < 32:
                return TSRInspection(False, "malformed TSA signature field", pki_status=pki_status)
            expected_mac = hmac.new(tsa_secret, b"OPA_TSA_V1|" + tst_info_der, hashlib.sha256).digest()
            expected_sig = expected_mac + _sha256(expected_mac + tst_info_der)
            if len(si_fields[3][1]) != 64 or not hmac.compare_digest(si_fields[3][1], expected_sig):
                return TSRInspection(False, "forged TSA signature", pki_status=pki_status)
    except (ValueError, UnicodeDecodeError) as exc:
        return TSRInspection(False, f"DER parse error: {exc}")

    return TSRInspection(True, "ok", pki_status=pki_status, serial=serial, gen_time_epoch_s=gen_epoch_s)


# --- Log Operator & Split-View Equivocation Monitor ---


class TransparencyLogOperator:
    """Append-only transparency log issuing dual-anchored (Operator + RFC 3161) checkpoints."""

    def __init__(self, log_id: str, operator_secret: bytes, tsa: DeterministicTSA) -> None:
        self.log_id = log_id
        self._op_secret = bytes(operator_secret)
        self._tsa = tsa
        self.mmr = MerkleMountainRange()
        self.epoch = 0

    def append(self, payload: bytes) -> int:
        return self.mmr.append(payload)

    def sign_checkpoint(self, issued_at_utc: datetime) -> Checkpoint:
        self.epoch += 1
        body = {
            "log_id": self.log_id,
            "epoch": self.epoch,
            "tree_size": self.mmr.leaf_count,
            "mmr_root_hex": self.mmr.root_hex(),
            "issued_at_utc": issued_at_utc.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        sig = hmac.new(self._op_secret, b"OPA_CKPT_OP_V1|" + _canonical_json_bytes(body), hashlib.sha256).hexdigest()
        return Checkpoint(
            log_id=body["log_id"],
            epoch=body["epoch"],
            tree_size=body["tree_size"],
            mmr_root_hex=body["mmr_root_hex"],
            issued_at_utc=body["issued_at_utc"],
            operator_sig_hex=sig,
        )

    def issue_anchored_checkpoint(self, issued_at_utc: datetime, nonce: int) -> AnchoredCheckpoint:
        ckpt = self.sign_checkpoint(issued_at_utc)
        tsr = self._tsa.stamp(ckpt.checkpoint_digest(), nonce=nonce, gen_time_utc=issued_at_utc)
        return AnchoredCheckpoint(
            checkpoint=ckpt,
            tsa_url=self._tsa.tsa_url,
            nonce_hex=f"{nonce:x}",
            tsr_der=tsr,
        )


def verify_operator_sig(ckpt: Checkpoint, operator_secret: bytes) -> bool:
    expected = hmac.new(
        operator_secret,
        b"OPA_CKPT_OP_V1|" + _canonical_json_bytes(ckpt.body_dict()),
        hashlib.sha256,
    ).hexdigest()
    return hmac.compare_digest(ckpt.operator_sig_hex, expected)


@dataclass(frozen=True)
class EquivocationProof:
    kind: str
    detail: str
    conflicting_tree_sizes: tuple[int, int]
    conflicting_roots: tuple[str, str]


@dataclass(frozen=True)
class MonitorResult:
    accepted: bool
    violation: EquivocationProof | None


class SplitViewMonitor:
    """Client/witness monitor detecting split-view forks, rewrites, rollbacks, and forged TSAs."""

    def __init__(self, log_id: str, operator_secret: bytes, tsa_secret: bytes) -> None:
        self.log_id = log_id
        self._op_secret = bytes(operator_secret)
        self._tsa_secret = bytes(tsa_secret)
        self.accepted: list[tuple[AnchoredCheckpoint, int, int]] = []
        self.equivocations: list[EquivocationProof] = []

    def observe(
        self,
        anchored: AnchoredCheckpoint,
        consistency_proof: ConsistencyProof | None = None,
    ) -> MonitorResult:
        ckpt = anchored.checkpoint
        if ckpt.log_id != self.log_id or not verify_operator_sig(ckpt, self._op_secret):
            proof = EquivocationProof(
                kind="INVALID_OPERATOR_SIG",
                detail="checkpoint log_id or operator signature verification failed",
                conflicting_tree_sizes=(ckpt.tree_size, ckpt.tree_size),
                conflicting_roots=(ckpt.mmr_root_hex, ""),
            )
            self.equivocations.append(proof)
            return MonitorResult(False, proof)

        try:
            nonce = int(anchored.nonce_hex, 16)
        except ValueError:
            nonce = -1
        tsr_info = inspect_detached_tsr(
            anchored.tsr_der,
            ckpt.checkpoint_digest(),
            expected_nonce=nonce,
            tsa_secret=self._tsa_secret,
        )
        if not tsr_info.valid:
            proof = EquivocationProof(
                kind="INVALID_TSA_ANCHOR",
                detail=tsr_info.reason,
                conflicting_tree_sizes=(ckpt.tree_size, ckpt.tree_size),
                conflicting_roots=(ckpt.mmr_root_hex, ""),
            )
            self.equivocations.append(proof)
            return MonitorResult(False, proof)

        for prev_anchored, prev_gen_s, _ in self.accepted:
            prev = prev_anchored.checkpoint
            if ckpt.tree_size == prev.tree_size and not hmac.compare_digest(ckpt.mmr_root_hex, prev.mmr_root_hex):
                proof = EquivocationProof(
                    kind="SAME_SIZE_FORK",
                    detail=f"equivocating roots at tree_size={ckpt.tree_size}",
                    conflicting_tree_sizes=(prev.tree_size, ckpt.tree_size),
                    conflicting_roots=(prev.mmr_root_hex, ckpt.mmr_root_hex),
                )
                self.equivocations.append(proof)
                return MonitorResult(False, proof)

        if self.accepted:
            latest_anchored, latest_gen_s, _ = self.accepted[-1]
            latest = latest_anchored.checkpoint
            if ckpt.tree_size == latest.tree_size and ckpt.epoch == latest.epoch and ckpt.mmr_root_hex == latest.mmr_root_hex:
                return MonitorResult(True, None)
            if ckpt.epoch <= latest.epoch or ckpt.tree_size < latest.tree_size:
                proof = EquivocationProof(
                    kind="MONOTONICITY_VIOLATION",
                    detail=f"epoch/size regression: prev=({latest.epoch},{latest.tree_size}) cur=({ckpt.epoch},{ckpt.tree_size})",
                    conflicting_tree_sizes=(latest.tree_size, ckpt.tree_size),
                    conflicting_roots=(latest.mmr_root_hex, ckpt.mmr_root_hex),
                )
                self.equivocations.append(proof)
                return MonitorResult(False, proof)
            if tsr_info.gen_time_epoch_s < latest_gen_s:
                proof = EquivocationProof(
                    kind="MONOTONICITY_VIOLATION",
                    detail=f"TSA timestamp regression: prev={latest_gen_s}s cur={tsr_info.gen_time_epoch_s}s",
                    conflicting_tree_sizes=(latest.tree_size, ckpt.tree_size),
                    conflicting_roots=(latest.mmr_root_hex, ckpt.mmr_root_hex),
                )
                self.equivocations.append(proof)
                return MonitorResult(False, proof)
            if ckpt.tree_size > latest.tree_size:
                if latest.tree_size > 0:
                    if consistency_proof is None or not MerkleMountainRange.verify_consistency(
                        latest.tree_size,
                        ckpt.tree_size,
                        latest.mmr_root_hex,
                        ckpt.mmr_root_hex,
                        consistency_proof,
                    ):
                        proof = EquivocationProof(
                            kind="INCONSISTENT_EXTENSION",
                            detail=f"MMR consistency check failed for {latest.tree_size}->{ckpt.tree_size}",
                            conflicting_tree_sizes=(latest.tree_size, ckpt.tree_size),
                            conflicting_roots=(latest.mmr_root_hex, ckpt.mmr_root_hex),
                        )
                        self.equivocations.append(proof)
                        return MonitorResult(False, proof)

        self.accepted.append((anchored, tsr_info.gen_time_epoch_s, tsr_info.serial))
        return MonitorResult(True, None)
