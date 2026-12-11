# Copyright 2026 Ambient Chief Bridge / Open Prior Art Archive
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Policy-pinned hybrid classical (NIST P-256 Schnorr) and post-quantum
(SHA-256 Merkle-WOTS+) canonical envelope format with domain-separated
transcript binding to defeat algorithm downgrade, key substitution,
context replay, and wire malleability attacks.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import hmac
import struct
from typing import Optional


MAGIC = b"OPAH"
FORMAT_VERSION = 1

ALG_CLASSICAL_P256_SCHNORR = 0x01
ALG_PQ_MERKLE_WOTS_SHA256 = 0x02
POLICY_HYBRID_BOTH = ALG_CLASSICAL_P256_SCHNORR | ALG_PQ_MERKLE_WOTS_SHA256

CLASSICAL_SUITE_P256 = 1
PQ_SUITE_MERKLE_WOTS_H4 = 1

# Exact FIPS 186-4 NIST P-256 (secp256r1) parameters
P256_P = 0xFFFFFFFF00000001000000000000000000000000FFFFFFFFFFFFFFFFFFFFFFFF
P256_A = P256_P - 3
P256_B = 0x5AC635D8AA3A93E7B3EBBD55769886BC651D06B0CC53B0F63BCE3C3E27D2604B
P256_N = 0xFFFFFFFF00000000FFFFFFFFFFFFFFFFBCE6FAADA7179E84F3B9CAC2FC632551
P256_GX = 0x6B17D1F2E12C4247F8BCE6E563A440F277037D812DEB33A0F4A13945D898C296
P256_GY = 0x4FE342E2FE1A7F9B8EE7EB4A7C0F9E162BCE33576B315ECECBB6406837BF51F5

PointAffine = Optional[tuple[int, int]]
PointJac = tuple[int, int, int]

WOTS_W = 16
WOTS_MAX_STEP = 15
WOTS_L1 = 64  # 32-byte digest = 64 4-bit nibbles
WOTS_L2 = 3   # max checksum = 64 * 15 = 960 < 16^3
WOTS_LEN = WOTS_L1 + WOTS_L2  # 67 chains
MERKLE_HEIGHT = 4             # 16 OTS leaves per keypair
MERKLE_LEAVES = 1 << MERKLE_HEIGHT
PQ_SIG_BYTES = 2 + WOTS_LEN * 32 + MERKLE_HEIGHT * 32  # 2274 bytes


def _sha256(data: bytes) -> bytes:
    return hashlib.sha256(data).digest()


# ---------------------------------------------------------------------------
# NIST P-256 Jacobian projective elliptic-curve arithmetic + Schnorr sigs
# ---------------------------------------------------------------------------

def is_on_p256(pt: PointAffine) -> bool:
    if pt is None:
        return False
    x, y = pt
    if not (0 <= x < P256_P and 0 <= y < P256_P):
        return False
    return (y * y - (x * x * x + P256_A * x + P256_B)) % P256_P == 0


def _jac_double(pt: PointJac) -> PointJac:
    x1, y1, z1 = pt
    if z1 == 0 or y1 == 0:
        return (1, 1, 0)
    zz = (z1 * z1) % P256_P
    s = (4 * x1 * y1 * y1) % P256_P
    # A = -3 mod p shortcut: 3 * (x1 - z1^2) * (x1 + z1^2)
    m = (3 * ((x1 - zz) * (x1 + zz))) % P256_P
    x3 = (m * m - 2 * s) % P256_P
    y2 = (y1 * y1) % P256_P
    y3 = (m * (s - x3) - 8 * y2 * y2) % P256_P
    z3 = (2 * y1 * z1) % P256_P
    return (x3, y3, z3)


def _jac_add(p1: PointJac, p2: PointJac) -> PointJac:
    x1, y1, z1 = p1
    x2, y2, z2 = p2
    if z1 == 0:
        return p2
    if z2 == 0:
        return p1
    z1z1 = (z1 * z1) % P256_P
    z2z2 = (z2 * z2) % P256_P
    u1 = (x1 * z2z2) % P256_P
    u2 = (x2 * z1z1) % P256_P
    s1 = (y1 * z2 * z2z2) % P256_P
    s2 = (y2 * z1 * z1z1) % P256_P
    h = (u2 - u1) % P256_P
    r = (s2 - s1) % P256_P
    if h == 0:
        if r == 0:
            return _jac_double(p1)
        return (1, 1, 0)
    hh = (h * h) % P256_P
    hhh = (h * hh) % P256_P
    v = (u1 * hh) % P256_P
    x3 = (r * r - hhh - 2 * v) % P256_P
    y3 = (r * (v - x3) - s1 * hhh) % P256_P
    z3 = (h * z1 * z2) % P256_P
    return (x3, y3, z3)


def _jac_to_affine(pt: PointJac) -> PointAffine:
    x, y, z = pt
    if z == 0:
        return None
    z_inv = pow(z, P256_P - 2, P256_P)
    z2 = (z_inv * z_inv) % P256_P
    z3 = (z2 * z_inv) % P256_P
    return ((x * z2) % P256_P, (y * z3) % P256_P)


def p256_scalar_mul(scalar: int, base: tuple[int, int] = (P256_GX, P256_GY)) -> PointAffine:
    k = scalar % P256_N
    if k == 0:
        return None
    acc: PointJac = (1, 1, 0)
    cur: PointJac = (base[0], base[1], 1)
    while k > 0:
        if k & 1:
            acc = _jac_add(acc, cur)
        cur = _jac_double(cur)
        k >>= 1
    return _jac_to_affine(acc)


def encode_p256_compressed(pt: tuple[int, int]) -> bytes:
    x, y = pt
    prefix = 0x02 | (y & 1)
    return bytes([prefix]) + x.to_bytes(32, "big")


def decode_p256_compressed(pub_bytes: bytes) -> PointAffine:
    if len(pub_bytes) != 33 or pub_bytes[0] not in (0x02, 0x03):
        return None
    x = int.from_bytes(pub_bytes[1:], "big")
    if x >= P256_P:
        return None
    rhs = (x * x * x + P256_A * x + P256_B) % P256_P
    # P256_P % 4 == 3 allows direct modular sqrt via pow(rhs, (P+1)//4, P)
    y = pow(rhs, (P256_P + 1) // 4, P256_P)
    if (y * y) % P256_P != rhs:
        return None
    if (y & 1) != (pub_bytes[0] & 1):
        y = P256_P - y
    pt = (x, y)
    return pt if is_on_p256(pt) else None


def p256_keygen(seed: bytes) -> tuple[int, bytes]:
    raw_int = int.from_bytes(_sha256(b"opa-p256-keygen-v1|" + seed), "big")
    priv_scalar = (raw_int % (P256_N - 1)) + 1
    pub_pt = p256_scalar_mul(priv_scalar)
    assert pub_pt is not None
    return priv_scalar, encode_p256_compressed(pub_pt)


def p256_schnorr_sign(priv_scalar: int, pub_bytes: bytes, msg_digest: bytes) -> bytes:
    k_raw = int.from_bytes(
        _sha256(b"opa-p256-nonce-v1|" + priv_scalar.to_bytes(32, "big") + pub_bytes + msg_digest),
        "big",
    )
    k = (k_raw % (P256_N - 1)) + 1
    r_pt = p256_scalar_mul(k)
    assert r_pt is not None
    r_bytes = encode_p256_compressed(r_pt)
    e = int.from_bytes(_sha256(b"opa-p256-chal-v1|" + r_bytes + pub_bytes + msg_digest), "big") % P256_N
    s = (k + e * priv_scalar) % P256_N
    if s == 0:
        s = 1
    return r_bytes + s.to_bytes(32, "big")  # 65 bytes canonical


def p256_schnorr_verify(pub_bytes: bytes, msg_digest: bytes, sig_bytes: bytes) -> bool:
    if len(sig_bytes) != 65:
        return False
    pub_pt = decode_p256_compressed(pub_bytes)
    r_pt = decode_p256_compressed(sig_bytes[:33])
    if pub_pt is None or r_pt is None:
        return False
    s = int.from_bytes(sig_bytes[33:], "big")
    if not (1 <= s < P256_N):
        return False
    e = int.from_bytes(_sha256(b"opa-p256-chal-v1|" + sig_bytes[:33] + pub_bytes + msg_digest), "big") % P256_N
    lhs = p256_scalar_mul(s)
    e_pub = p256_scalar_mul(e, pub_pt)
    if lhs is None or e_pub is None:
        return False
    rhs_jac = _jac_add((r_pt[0], r_pt[1], 1), (e_pub[0], e_pub[1], 1))
    rhs = _jac_to_affine(rhs_jac)
    return rhs is not None and lhs == rhs


# ---------------------------------------------------------------------------
# Stateful RFC-8391-style SHA-256 Merkle-WOTS+ post-quantum signatures
# ---------------------------------------------------------------------------

def _wots_chain_hash(pub_seed16: bytes, leaf_idx: int, chain_idx: int, start: int, steps: int, node: bytes) -> bytes:
    cur = node
    hdr_prefix = b"opa-wots-v1|" + pub_seed16 + struct.pack(">HB", leaf_idx, chain_idx)
    for step in range(start, start + steps):
        cur = _sha256(hdr_prefix + bytes([step]) + cur)
    return cur


def _wots_digest_digits(msg_digest: bytes) -> list[int]:
    if len(msg_digest) != 32:
        raise ValueError("Expected 32-byte digest for WOTS")
    digits: list[int] = []
    for byte in msg_digest:
        digits.append((byte >> 4) & 0x0F)
        digits.append(byte & 0x0F)
    csum = sum(WOTS_MAX_STEP - d for d in digits)
    # Encode 3-nibble base-16 checksum big-endian
    digits.append((csum >> 8) & 0x0F)
    digits.append((csum >> 4) & 0x0F)
    digits.append(csum & 0x0F)
    return digits


def _wots_leaf_secret(pq_secret_seed: bytes, pub_seed16: bytes, leaf_idx: int, chain_idx: int) -> bytes:
    return _sha256(b"opa-wots-elem-v1|" + pq_secret_seed + pub_seed16 + struct.pack(">HB", leaf_idx, chain_idx))


def _wots_leaf_pk(pq_secret_seed: bytes, pub_seed16: bytes, leaf_idx: int) -> bytes:
    tops = bytearray()
    for c_idx in range(WOTS_LEN):
        elem = _wots_leaf_secret(pq_secret_seed, pub_seed16, leaf_idx, c_idx)
        tops.extend(_wots_chain_hash(pub_seed16, leaf_idx, c_idx, 0, WOTS_MAX_STEP, elem))
    return _sha256(b"opa-wots-lpk-v1|" + pub_seed16 + struct.pack(">H", leaf_idx) + bytes(tops))


class MerkleWOTSSigner:
    """Deterministic SHA-256 Merkle-WOTS+ signer (16 OTS leaves per root key)."""

    def __init__(self, master_seed: bytes) -> None:
        self.pq_secret_seed = _sha256(b"opa-pq-seed-v1|" + master_seed)
        self.pub_seed16 = _sha256(b"opa-pq-pubseed-v1|" + master_seed)[:16]
        self._next_leaf = 0
        self._levels: list[list[bytes]] = []
        leaves = [_wots_leaf_pk(self.pq_secret_seed, self.pub_seed16, i) for i in range(MERKLE_LEAVES)]
        self._levels.append(leaves)
        cur = leaves
        for lvl in range(MERKLE_HEIGHT):
            nxt: list[bytes] = []
            for j in range(0, len(cur), 2):
                nxt.append(_sha256(b"opa-merkle-v1|" + self.pub_seed16 + bytes([lvl]) + cur[j] + cur[j + 1]))
            self._levels.append(nxt)
            cur = nxt
        self.root = self._levels[-1][0]
        self.pk_pq = self.pub_seed16 + self.root  # 48 bytes

    def sign(self, msg_digest: bytes, leaf_idx: int | None = None) -> bytes:
        idx = self._next_leaf if leaf_idx is None else leaf_idx
        if idx >= MERKLE_LEAVES:
            raise ValueError("Merkle-WOTS+ OTS leaf budget exhausted")
        if leaf_idx is None:
            self._next_leaf += 1

        digits = _wots_digest_digits(msg_digest)
        sig_parts = bytearray(struct.pack(">H", idx))
        for c_idx, d in enumerate(digits):
            elem = _wots_leaf_secret(self.pq_secret_seed, self.pub_seed16, idx, c_idx)
            sig_parts.extend(_wots_chain_hash(self.pub_seed16, idx, c_idx, 0, d, elem))
        node_idx = idx
        for lvl in range(MERKLE_HEIGHT):
            sib = node_idx ^ 1
            sig_parts.extend(self._levels[lvl][sib])
            node_idx >>= 1
        return bytes(sig_parts)


def merkle_wots_verify(pk_pq: bytes, msg_digest: bytes, sig_bytes: bytes) -> bool:
    if len(pk_pq) != 48 or len(sig_bytes) != PQ_SIG_BYTES:
        return False
    pub_seed16, expected_root = pk_pq[:16], pk_pq[16:]
    leaf_idx = struct.unpack(">H", sig_bytes[:2])[0]
    if leaf_idx >= MERKLE_LEAVES:
        return False
    digits = _wots_digest_digits(msg_digest)
    tops = bytearray()
    pos = 2
    for c_idx, d in enumerate(digits):
        chain_val = sig_bytes[pos : pos + 32]
        pos += 32
        rem = WOTS_MAX_STEP - d
        tops.extend(_wots_chain_hash(pub_seed16, leaf_idx, c_idx, d, rem, chain_val))
    cur = _sha256(b"opa-wots-lpk-v1|" + pub_seed16 + struct.pack(">H", leaf_idx) + bytes(tops))
    node_idx = leaf_idx
    for lvl in range(MERKLE_HEIGHT):
        auth = sig_bytes[pos : pos + 32]
        pos += 32
        if node_idx & 1:
            cur = _sha256(b"opa-merkle-v1|" + pub_seed16 + bytes([lvl]) + auth + cur)
        else:
            cur = _sha256(b"opa-merkle-v1|" + pub_seed16 + bytes([lvl]) + cur + auth)
        node_idx >>= 1
    return hmac.compare_digest(cur, expected_root)


# ---------------------------------------------------------------------------
# Policy-pinned canonical hybrid envelope + downgrade-proof transcript
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class HybridKeyPair:
    classical_priv: int
    pk_classical: bytes
    pq_signer: MerkleWOTSSigner

    @property
    def pk_pq(self) -> bytes:
        return self.pq_signer.pk_pq

    @property
    def key_bundle_digest(self) -> bytes:
        return _sha256(b"opa-keybundle-v1|" + self.pk_classical + self.pk_pq)


@dataclass(frozen=True)
class VerifierPolicy:
    required_policy_mask: int = POLICY_HYBRID_BOTH
    expected_context: bytes | None = None
    pinned_key_bundle_digest: bytes | None = None


@dataclass(frozen=True)
class HybridEnvelope:
    version: int
    policy_mask: int
    classical_suite: int
    pq_suite: int
    context: bytes
    pk_classical: bytes
    pk_pq: bytes
    sig_classical: bytes
    sig_pq: bytes
    payload: bytes


@dataclass(frozen=True)
class VerifyReport:
    ok: bool
    status: str
    policy_mask: int = 0
    context: bytes = b""
    payload: bytes = b""


def generate_hybrid_keypair(seed: bytes) -> HybridKeyPair:
    priv_c, pk_c = p256_keygen(seed + b"|c")
    pq_signer = MerkleWOTSSigner(seed + b"|pq")
    return HybridKeyPair(classical_priv=priv_c, pk_classical=pk_c, pq_signer=pq_signer)


def compute_envelope_transcripts(
    version: int,
    policy_mask: int,
    classical_suite: int,
    pq_suite: int,
    context: bytes,
    pk_classical: bytes,
    pk_pq: bytes,
    payload: bytes,
) -> tuple[bytes, bytes, bytes]:
    """Compute domain-separated transcript binding header, policy bitmask, BOTH public keys, context, and payload."""
    payload_hash = _sha256(payload)
    t_root = _sha256(
        b"opa-hybrid-envelope-v1|"
        + struct.pack(">BBBB", version, policy_mask, classical_suite, pq_suite)
        + struct.pack(">H", len(context)) + context
        + struct.pack(">H", len(pk_classical)) + pk_classical
        + struct.pack(">H", len(pk_pq)) + pk_pq
        + payload_hash
    )
    t_classical = _sha256(b"opa-sig-classical-v1|" + t_root)
    t_pq = _sha256(b"opa-sig-pq-v1|" + t_root)
    return t_root, t_classical, t_pq


def encode_envelope(env: HybridEnvelope) -> bytes:
    header = struct.pack(
        ">4sBBBBHHHHHI",
        MAGIC,
        env.version,
        env.policy_mask,
        env.classical_suite,
        env.pq_suite,
        len(env.context),
        len(env.pk_classical),
        len(env.pk_pq),
        len(env.sig_classical),
        len(env.sig_pq),
        len(env.payload),
    )
    return (
        header
        + env.context
        + env.pk_classical
        + env.pk_pq
        + env.sig_classical
        + env.sig_pq
        + env.payload
    )


def decode_envelope(wire_bytes: bytes) -> tuple[str, HybridEnvelope | None]:
    hdr_fmt = ">4sBBBBHHHHHI"
    hdr_len = struct.calcsize(hdr_fmt)
    if len(wire_bytes) < hdr_len:
        return "ERR_WIRE_FORMAT", None
    magic, ver, pmask, c_suite, pq_suite, l_ctx, l_pkc, l_pkq, l_sc, l_spq, l_pay = struct.unpack(
        hdr_fmt, wire_bytes[:hdr_len]
    )
    if magic != MAGIC or ver != FORMAT_VERSION:
        return "ERR_WIRE_FORMAT", None
    expected_total = hdr_len + l_ctx + l_pkc + l_pkq + l_sc + l_spq + l_pay
    if len(wire_bytes) < expected_total:
        return "ERR_WIRE_FORMAT", None
    if len(wire_bytes) > expected_total:
        return "ERR_TRAILING_BYTES", None

    pos = hdr_len
    context = wire_bytes[pos : pos + l_ctx]; pos += l_ctx
    pk_classical = wire_bytes[pos : pos + l_pkc]; pos += l_pkc
    pk_pq = wire_bytes[pos : pos + l_pkq]; pos += l_pkq
    sig_classical = wire_bytes[pos : pos + l_sc]; pos += l_sc
    sig_pq = wire_bytes[pos : pos + l_spq]; pos += l_spq
    payload = wire_bytes[pos : pos + l_pay]
    return "OK_PARSED", HybridEnvelope(
        version=ver,
        policy_mask=pmask,
        classical_suite=c_suite,
        pq_suite=pq_suite,
        context=context,
        pk_classical=pk_classical,
        pk_pq=pk_pq,
        sig_classical=sig_classical,
        sig_pq=sig_pq,
        payload=payload,
    )


def sign_hybrid_envelope(
    keypair: HybridKeyPair,
    payload: bytes,
    context: bytes = b"artifact-release-v1",
    policy_mask: int = POLICY_HYBRID_BOTH,
    pq_leaf_idx: int | None = None,
) -> bytes:
    _, t_c, t_pq = compute_envelope_transcripts(
        FORMAT_VERSION,
        policy_mask,
        CLASSICAL_SUITE_P256,
        PQ_SUITE_MERKLE_WOTS_H4,
        context,
        keypair.pk_classical,
        keypair.pk_pq,
        payload,
    )
    sig_c = p256_schnorr_sign(keypair.classical_priv, keypair.pk_classical, t_c) if (policy_mask & ALG_CLASSICAL_P256_SCHNORR) else b""
    sig_pq = keypair.pq_signer.sign(t_pq, leaf_idx=pq_leaf_idx) if (policy_mask & ALG_PQ_MERKLE_WOTS_SHA256) else b""
    env = HybridEnvelope(
        version=FORMAT_VERSION,
        policy_mask=policy_mask,
        classical_suite=CLASSICAL_SUITE_P256,
        pq_suite=PQ_SUITE_MERKLE_WOTS_H4,
        context=context,
        pk_classical=keypair.pk_classical,
        pk_pq=keypair.pk_pq,
        sig_classical=sig_c,
        sig_pq=sig_pq,
        payload=payload,
    )
    return encode_envelope(env)


def verify_hybrid_envelope(wire_bytes: bytes, policy: VerifierPolicy | None = None) -> VerifyReport:
    pol = policy or VerifierPolicy()
    st, env = decode_envelope(wire_bytes)
    if st != "OK_PARSED" or env is None:
        return VerifyReport(ok=False, status=st)

    if (env.policy_mask & pol.required_policy_mask) != pol.required_policy_mask:
        return VerifyReport(ok=False, status="ERR_POLICY_DOWNGRADE", policy_mask=env.policy_mask)
    if env.classical_suite != CLASSICAL_SUITE_P256 or env.pq_suite != PQ_SUITE_MERKLE_WOTS_H4:
        return VerifyReport(ok=False, status="ERR_POLICY_DOWNGRADE", policy_mask=env.policy_mask)
    if pol.expected_context is not None and not hmac.compare_digest(env.context, pol.expected_context):
        return VerifyReport(ok=False, status="ERR_CONTEXT_MISMATCH", policy_mask=env.policy_mask)
    if pol.pinned_key_bundle_digest is not None:
        bundle_d = _sha256(b"opa-keybundle-v1|" + env.pk_classical + env.pk_pq)
        if not hmac.compare_digest(bundle_d, pol.pinned_key_bundle_digest):
            return VerifyReport(ok=False, status="ERR_KEY_BUNDLE_MISMATCH", policy_mask=env.policy_mask)

    _, t_c, t_pq = compute_envelope_transcripts(
        env.version,
        env.policy_mask,
        env.classical_suite,
        env.pq_suite,
        env.context,
        env.pk_classical,
        env.pk_pq,
        env.payload,
    )
    if env.policy_mask & ALG_CLASSICAL_P256_SCHNORR:
        if not p256_schnorr_verify(env.pk_classical, t_c, env.sig_classical):
            return VerifyReport(ok=False, status="ERR_CLASSICAL_SIG_INVALID", policy_mask=env.policy_mask)
    if env.policy_mask & ALG_PQ_MERKLE_WOTS_SHA256:
        if not merkle_wots_verify(env.pk_pq, t_pq, env.sig_pq):
            return VerifyReport(ok=False, status="ERR_PQ_SIG_INVALID", policy_mask=env.policy_mask)

    return VerifyReport(
        ok=True,
        status="OK_HYBRID_VERIFIED",
        policy_mask=env.policy_mask,
        context=env.context,
        payload=env.payload,
    )
