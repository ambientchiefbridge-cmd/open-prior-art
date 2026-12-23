# SPDX-License-Identifier: Apache-2.0
"""Threshold quorum attestation aggregator with stake-cap quotas and equivocation receipts.

Pure Python 3.12+ standard-library implementation combining:
1. BIP-340-style secp256k1 even-Y Schnorr signatures with Jacobian w=4 Straus
   simultaneous multi-scalar batch verification.
2. Canonical SHA-256 Merkle-committed validator roster enabling offline inclusion checks.
3. Exact integer active-set water-filling per-domain stake-cap projection with
   deterministic Hamilton apportionment.
4. Dual-root equivocation detection, immediate weight quarantine/slashing, and
   self-contained offline-verifiable equivocation receipts.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
from typing import Any

# secp256k1 curve parameters (y^2 = x^3 + 7 mod P)
P = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEFFFFFC2F
N = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141
GX = 0x79BE667EF9DCBBAC55A06295CE870B07029BFCDB2DCE28D959F2815B16F81798
GY = 0x483ADA7726A3C4655DA4FBFC0E1108A8FD17B448A68554199C47D08FFB10D4B8
_SQRT_EXP = (P + 1) // 4

JacPoint = tuple[int, int, int]
JAC_INF: JacPoint = (0, 1, 0)
JAC_G: JacPoint = (GX, GY, 1)

_LEAF_PREFIX = b"OPA-CV08-LEAF\x00"
_NODE_PREFIX = b"OPA-CV08-NODE\x00"
_NONCE_PREFIX = b"OPA-CV08-NONCE\x00"
_CHAL_PREFIX = b"OPA-CV08-CHAL\x00"
_BATCH_PREFIX = b"OPA-CV08-BATCH\x00"
_ATT_PREFIX = b"OPA-CV08-ATT\x00"
_EQUIV_PREFIX = b"OPA-CV08-EQUIV\x00"
_POLICY_PREFIX = b"OPA-CV08-POLICY\x00"


def canonical_json_bytes(obj: Any) -> bytes:
    """Serialize obj deterministically as UTF-8 canonical JSON bytes."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def _sha256(data: bytes) -> bytes:
    return hashlib.sha256(data).digest()


def _jac_double(pt: JacPoint) -> JacPoint:
    x1, y1, z1 = pt
    if z1 == 0 or y1 == 0:
        return JAC_INF
    y1_sq = (y1 * y1) % P
    s = (4 * x1 * y1_sq) % P
    m = (3 * x1 * x1) % P
    x3 = (m * m - 2 * s) % P
    y3 = (m * (s - x3) - 8 * y1_sq * y1_sq) % P
    z3 = (2 * y1 * z1) % P
    return (x3, y3, z3)


def _jac_add(p1: JacPoint, p2: JacPoint) -> JacPoint:
    x1, y1, z1 = p1
    x2, y2, z2 = p2
    if z1 == 0:
        return p2
    if z2 == 0:
        return p1
    z1_sq = (z1 * z1) % P
    z2_sq = (z2 * z2) % P
    u1 = (x1 * z2_sq) % P
    u2 = (x2 * z1_sq) % P
    s1 = (y1 * z2_sq * z2) % P
    s2 = (y2 * z1_sq * z1) % P
    if u1 == u2:
        if s1 != s2:
            return JAC_INF
        return _jac_double(p1)
    h = (u2 - u1) % P
    r = (s2 - s1) % P
    h_sq = (h * h) % P
    h_cu = (h_sq * h) % P
    v = (u1 * h_sq) % P
    x3 = (r * r - h_cu - 2 * v) % P
    y3 = (r * (v - x3) - s1 * h_cu) % P
    z3 = (h * z1 * z2) % P
    return (x3, y3, z3)


def _jac_to_affine(pt: JacPoint) -> tuple[int, int] | None:
    x, y, z = pt
    if z == 0:
        return None
    z_inv = pow(z, P - 2, P)
    z_inv2 = (z_inv * z_inv) % P
    z_inv3 = (z_inv2 * z_inv) % P
    return ((x * z_inv2) % P, (y * z_inv3) % P)


def _build_w4_table(pt: JacPoint) -> list[JacPoint]:
    table: list[JacPoint] = [JAC_INF, pt]
    p2 = _jac_double(pt)
    table.append(p2)
    cur = p2
    for _ in range(3, 16):
        cur = _jac_add(cur, pt)
        table.append(cur)
    return table


def _straus_msm_w4(scalars: list[int], points: list[JacPoint]) -> JacPoint:
    """Compute sum_i (scalars[i] * points[i]) via w=4 Straus simultaneous multiplication."""
    terms: list[tuple[int, list[JacPoint]]] = []
    for k, pt in zip(scalars, points):
        km = k % N
        if km == 0 or pt[2] == 0:
            continue
        terms.append((km, _build_w4_table(pt)))
    if not terms:
        return JAC_INF
    acc = JAC_INF
    for shift in range(252, -1, -4):
        if acc[2] != 0:
            acc = _jac_double(acc)
            acc = _jac_double(acc)
            acc = _jac_double(acc)
            acc = _jac_double(acc)
        for km, tbl in terms:
            nib = (km >> shift) & 0xF
            if nib:
                acc = _jac_add(acc, tbl[nib])
    return acc


def _jac_mul(k: int, pt: JacPoint) -> JacPoint:
    return _straus_msm_w4([k], [pt])


def point_compress(aff: tuple[int, int]) -> bytes:
    x, y = aff
    prefix = b"\x02" if (y & 1) == 0 else b"\x03"
    return prefix + x.to_bytes(32, "big")


def point_decompress(pub_bytes: bytes) -> tuple[int, int] | None:
    if len(pub_bytes) != 33 or pub_bytes[0] not in (2, 3):
        return None
    x = int.from_bytes(pub_bytes[1:], "big")
    if x >= P:
        return None
    y_sq = (pow(x, 3, P) + 7) % P
    y = pow(y_sq, _SQRT_EXP, P)
    if (y * y) % P != y_sq:
        return None
    if (y & 1) != (pub_bytes[0] & 1):
        y = P - y
    return (x, y)


def lift_x_even(x: int) -> tuple[int, int] | None:
    """Return curve point (x, y) with even y, or None if x is not an on-curve abscissa."""
    if not (0 <= x < P):
        return None
    y_sq = (pow(x, 3, P) + 7) % P
    y = pow(y_sq, _SQRT_EXP, P)
    if (y * y) % P != y_sq:
        return None
    if y & 1:
        y = P - y
    return (x, y)


def derive_keypair(seed_label: str) -> tuple[int, str]:
    """Deterministically derive a synthetic secp256k1 keypair from a string label."""
    digest = _sha256(b"OPA-CV08-KEY\x00" + seed_label.encode("utf-8"))
    priv = (int.from_bytes(digest, "big") % (N - 1)) + 1
    aff = _jac_to_affine(_jac_mul(priv, JAC_G))
    assert aff is not None
    return priv, point_compress(aff).hex()


def _challenge_scalar(r_x_bytes: bytes, pub_compressed: bytes, msg_digest: bytes) -> int:
    return int.from_bytes(_sha256(_CHAL_PREFIX + r_x_bytes + pub_compressed + msg_digest), "big") % N


def sign_schnorr(priv_int: int, pub_compressed: bytes, msg_digest: bytes) -> tuple[str, str]:
    """Produce a deterministic even-Y secp256k1 Schnorr signature (r_x_hex, s_hex)."""
    if not (1 <= priv_int < N):
        raise ValueError("private scalar out of range")
    if len(msg_digest) != 32:
        raise ValueError("msg_digest must be 32 bytes")
    priv_bytes = priv_int.to_bytes(32, "big")
    ctr = 0
    while True:
        k_hash = _sha256(_NONCE_PREFIX + priv_bytes + msg_digest + ctr.to_bytes(4, "big"))
        k = int.from_bytes(k_hash, "big") % N
        ctr += 1
        if k == 0:
            continue
        r_aff = _jac_to_affine(_jac_mul(k, JAC_G))
        if r_aff is None:
            continue
        r_x, r_y = r_aff
        if r_y & 1:
            k = N - k
        r_x_bytes = r_x.to_bytes(32, "big")
        e = _challenge_scalar(r_x_bytes, pub_compressed, msg_digest)
        s = (k + e * priv_int) % N
        if s != 0:
            return r_x_bytes.hex(), s.to_bytes(32, "big").hex()


def _parse_sig_and_point(
    pub_hex: str,
    msg_digest: bytes,
    r_x_hex: str,
    s_hex: str,
) -> tuple[JacPoint, JacPoint, int, int] | None:
    if len(msg_digest) != 32:
        return None
    try:
        pub_bytes = bytes.fromhex(pub_hex)
        r_bytes = bytes.fromhex(r_x_hex)
        s_bytes = bytes.fromhex(s_hex)
    except ValueError:
        return None
    if len(pub_bytes) != 33 or len(r_bytes) != 32 or len(s_bytes) != 32:
        return None
    p_aff = point_decompress(pub_bytes)
    if p_aff is None:
        return None
    r_x = int.from_bytes(r_bytes, "big")
    s = int.from_bytes(s_bytes, "big")
    if not (0 < s < N):
        return None
    r_aff = lift_x_even(r_x)
    if r_aff is None:
        return None
    e = _challenge_scalar(r_bytes, pub_bytes, msg_digest)
    return (p_aff[0], p_aff[1], 1), (r_aff[0], r_aff[1], 1), e, s


def verify_schnorr(pub_hex: str, msg_digest: bytes, r_x_hex: str, s_hex: str) -> bool:
    """Verify one even-Y Schnorr signature via w=4 Straus check: s*G + (-e)*P + (-R) == O."""
    parsed = _parse_sig_and_point(pub_hex, msg_digest, r_x_hex, s_hex)
    if parsed is None:
        return False
    p_pt, r_pt, e, s = parsed
    neg_r = (r_pt[0], (P - r_pt[1]) % P, 1)
    acc = _straus_msm_w4([s, (N - e) % N, 1], [JAC_G, p_pt, neg_r])
    return acc[2] == 0


def batch_verify_schnorr(
    items: list[tuple[str, bytes, str, str]],
    batch_context: bytes,
    batch_seed: bytes | None = None,
) -> bool:
    """Batch-verify Schnorr signatures with a single shared 256-bit doubling loop.

    For reproducible benchmarks, batch_seed may be omitted to derive Fiat-Shamir
    128-bit weights deterministically from batch_context. Online verifiers facing
    adversarial signers should pass a fresh 16-32 byte CSPRNG batch_seed.
    """
    if not items:
        return False
    seed_bytes = batch_seed if batch_seed is not None else batch_context
    scalars: list[int] = []
    points: list[JacPoint] = []
    sum_neg_s = 0
    for idx, (pub_hex, msg_digest, r_x_hex, s_hex) in enumerate(items):
        parsed = _parse_sig_and_point(pub_hex, msg_digest, r_x_hex, s_hex)
        if parsed is None:
            return False
        p_pt, r_pt, e, s = parsed
        z_raw = _sha256(_BATCH_PREFIX + seed_bytes + idx.to_bytes(4, "big"))[:16]
        z = int.from_bytes(z_raw, "big") or 1
        sum_neg_s = (sum_neg_s - z * s) % N
        scalars.append(z)
        points.append(r_pt)
        scalars.append((z * e) % N)
        points.append(p_pt)
    if sum_neg_s:
        scalars.append(sum_neg_s)
        points.append(JAC_G)
    return _straus_msm_w4(scalars, points)[2] == 0


def identify_invalid_signatures(
    items: list[tuple[str, str, bytes, str, str]],
) -> list[str]:
    """Identify validator_ids whose Schnorr signatures fail individual verification."""
    bad: list[str] = []
    for validator_id, pub_hex, msg_digest, r_x_hex, s_hex in items:
        if not verify_schnorr(pub_hex, msg_digest, r_x_hex, s_hex):
            bad.append(validator_id)
    return bad


@dataclass(frozen=True)
class ValidatorRecord:
    validator_id: str
    domain_id: str
    raw_weight: int
    pubkey_hex: str

    def __post_init__(self) -> None:
        if not self.validator_id or not self.domain_id:
            raise ValueError("validator_id and domain_id must be non-empty")
        if self.raw_weight <= 0:
            raise ValueError(f"raw_weight must be positive for {self.validator_id}")
        try:
            pb = bytes.fromhex(self.pubkey_hex)
        except ValueError as exc:
            raise ValueError(f"invalid hex pubkey for {self.validator_id}") from exc
        if point_decompress(pb) is None:
            raise ValueError(f"pubkey is not a valid compressed secp256k1 point for {self.validator_id}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "validator_id": self.validator_id,
            "domain_id": self.domain_id,
            "raw_weight": self.raw_weight,
            "pubkey_hex": self.pubkey_hex.lower(),
        }

    def leaf_hash(self) -> bytes:
        return _sha256(_LEAF_PREFIX + canonical_json_bytes(self.to_dict()))


def _merkle_parent(left: bytes, right: bytes) -> bytes:
    return _sha256(_NODE_PREFIX + left + right)


class ValidatorRoster:
    """Canonical sorted validator roster committed to a binary SHA-256 Merkle root."""

    def __init__(self, records: list[ValidatorRecord]) -> None:
        if not records:
            raise ValueError("roster must contain at least one validator")
        seen: set[str] = set()
        for r in records:
            if r.validator_id in seen:
                raise ValueError(f"duplicate validator_id: {r.validator_id}")
            seen.add(r.validator_id)
        self.records: tuple[ValidatorRecord, ...] = tuple(sorted(records, key=lambda r: r.validator_id))
        self.index_by_id: dict[str, int] = {r.validator_id: i for i, r in enumerate(self.records)}
        self.by_id: dict[str, ValidatorRecord] = {r.validator_id: r for r in self.records}
        self._levels: list[list[bytes]] = self._build_tree([r.leaf_hash() for r in self.records])
        self.roster_root: str = self._levels[-1][0].hex()

    @staticmethod
    def _build_tree(leaves: list[bytes]) -> list[list[bytes]]:
        levels: list[list[bytes]] = [list(leaves)]
        cur = leaves
        while len(cur) > 1:
            nxt: list[bytes] = []
            for i in range(0, len(cur), 2):
                left = cur[i]
                right = cur[i + 1] if (i + 1) < len(cur) else cur[i]
                nxt.append(_merkle_parent(left, right))
            levels.append(nxt)
            cur = nxt
        return levels

    def merkle_proof(self, validator_id: str) -> list[dict[str, str]]:
        idx = self.index_by_id[validator_id]
        proof: list[dict[str, str]] = []
        for level in self._levels[:-1]:
            if idx % 2 == 0:
                sib_idx = idx + 1 if (idx + 1) < len(level) else idx
                proof.append({"side": "right", "hash": level[sib_idx].hex()})
            else:
                proof.append({"side": "left", "hash": level[idx - 1].hex()})
            idx //= 2
        return proof


def verify_roster_inclusion(
    record: ValidatorRecord,
    proof: list[dict[str, str]],
    expected_roster_root: str,
) -> bool:
    """Verify a validator record's Merkle inclusion proof against expected_roster_root alone."""
    try:
        cur = record.leaf_hash()
        for step in proof:
            side = step["side"]
            sib = bytes.fromhex(step["hash"])
            if len(sib) != 32:
                return False
            if side == "left":
                cur = _merkle_parent(sib, cur)
            elif side == "right":
                cur = _merkle_parent(cur, sib)
            else:
                return False
        return cur.hex() == expected_roster_root.lower()
    except (KeyError, ValueError, TypeError):
        return False


@dataclass(frozen=True)
class QuorumPolicy:
    domain_cap_bps: int = 2500
    threshold_bps: int = 6667
    min_distinct_domains: int = 3

    def __post_init__(self) -> None:
        if not (1 <= self.domain_cap_bps <= 10000):
            raise ValueError("domain_cap_bps must be in [1, 10000]")
        if not (1 <= self.threshold_bps <= 10000):
            raise ValueError("threshold_bps must be in [1, 10000]")
        if self.min_distinct_domains < 1:
            raise ValueError("min_distinct_domains must be >= 1")

    def to_dict(self) -> dict[str, Any]:
        return {
            "domain_cap_bps": self.domain_cap_bps,
            "threshold_bps": self.threshold_bps,
            "min_distinct_domains": self.min_distinct_domains,
        }

    def policy_hash(self) -> str:
        return _sha256(_POLICY_PREFIX + canonical_json_bytes(self.to_dict())).hex()


@dataclass(frozen=True)
class EffectiveWeightTable:
    effective_by_validator: dict[str, int]
    effective_by_domain: dict[str, int]
    total_effective_weight: int
    cap_limit: int
    capped_domains: tuple[str, ...]


def _apportion_domain_hamilton(
    members: list[ValidatorRecord],
    domain_total_raw: int,
    target_total: int,
) -> dict[str, int]:
    rows: list[tuple[int, str, int]] = []
    assigned = 0
    out: dict[str, int] = {}
    for m in members:
        num = m.raw_weight * target_total
        base = num // domain_total_raw
        rem = num % domain_total_raw
        out[m.validator_id] = base
        assigned += base
        rows.append((rem, m.validator_id, base))
    shortfall = target_total - assigned
    rows.sort(key=lambda item: (-item[0], item[1]))
    for i in range(shortfall):
        vid = rows[i][1]
        out[vid] += 1
    return out


def compute_effective_weights(roster: ValidatorRoster, domain_cap_bps: int) -> EffectiveWeightTable:
    """Project raw weights onto exact per-domain share caps via iterative integer water-filling."""
    if not (1 <= domain_cap_bps <= 10000):
        raise ValueError("domain_cap_bps must be in [1, 10000]")
    by_domain: dict[str, list[ValidatorRecord]] = defaultdict(list)
    for r in roster.records:
        by_domain[r.domain_id].append(r)
    domains = sorted(by_domain.keys())
    if len(domains) * domain_cap_bps < 10000:
        raise ValueError(
            f"infeasible domain_cap_bps={domain_cap_bps} for {len(domains)} domain(s); "
            f"need >= {(10000 + len(domains) - 1) // len(domains)}"
        )

    raw_domain_totals = {d: sum(r.raw_weight for r in by_domain[d]) for d in domains}
    uncapped = set(domains)
    capped: set[str] = set()
    cap_limit = 0

    while True:
        s_uncapped = sum(raw_domain_totals[d] for d in uncapped)
        denom = 10000 - len(capped) * domain_cap_bps
        if denom <= 0:
            if len(capped) * domain_cap_bps > 10000:
                raise ValueError("water-filling denominator became negative")
            cap_limit = min(raw_domain_totals[d] for d in capped)
            break
        cap_limit = (domain_cap_bps * s_uncapped) // denom
        newly_capped = [d for d in sorted(uncapped) if raw_domain_totals[d] > cap_limit]
        if not newly_capped:
            break
        for d in newly_capped:
            uncapped.remove(d)
            capped.add(d)

    # Guard integer-floor rounding so every domain satisfies w_d * 10000 <= cap_bps * W_eff.
    while cap_limit > 0:
        w_eff_check = sum(min(raw_domain_totals[d], cap_limit) for d in domains)
        if cap_limit * 10000 <= domain_cap_bps * w_eff_check:
            break
        cap_limit -= 1

    if cap_limit <= 0:
        raise ValueError("raw weights too small for integer cap enforcement")

    eff_by_dom: dict[str, int] = {}
    eff_by_val: dict[str, int] = {}
    actual_capped: list[str] = []
    for d in domains:
        if raw_domain_totals[d] > cap_limit:
            eff_by_dom[d] = cap_limit
            actual_capped.append(d)
            eff_by_val.update(_apportion_domain_hamilton(by_domain[d], raw_domain_totals[d], cap_limit))
        else:
            eff_by_dom[d] = raw_domain_totals[d]
            for m in by_domain[d]:
                eff_by_val[m.validator_id] = m.raw_weight

    total_eff = sum(eff_by_dom.values())
    return EffectiveWeightTable(
        effective_by_validator=eff_by_val,
        effective_by_domain=eff_by_dom,
        total_effective_weight=total_eff,
        cap_limit=cap_limit,
        capped_domains=tuple(actual_capped),
    )


def compute_uncapped_weights(roster: ValidatorRoster) -> EffectiveWeightTable:
    """Baseline: raw validator weights with zero domain stake caps."""
    eff_by_dom: dict[str, int] = defaultdict(int)
    eff_by_val: dict[str, int] = {}
    for r in roster.records:
        eff_by_val[r.validator_id] = r.raw_weight
        eff_by_dom[r.domain_id] += r.raw_weight
    total_eff = sum(eff_by_dom.values())
    return EffectiveWeightTable(
        effective_by_validator=eff_by_val,
        effective_by_domain=dict(sorted(eff_by_dom.items())),
        total_effective_weight=total_eff,
        cap_limit=total_eff,
        capped_domains=(),
    )


def compute_naive_onetime_clamped_weights(roster: ValidatorRoster, domain_cap_bps: int) -> EffectiveWeightTable:
    """Baseline: single-pass clamp at cap_bps * W_raw without iterative redistribution."""
    by_domain: dict[str, list[ValidatorRecord]] = defaultdict(list)
    for r in roster.records:
        by_domain[r.domain_id].append(r)
    domains = sorted(by_domain.keys())
    raw_dom = {d: sum(r.raw_weight for r in by_domain[d]) for d in domains}
    w_raw = sum(raw_dom.values())
    one_time_cap = (domain_cap_bps * w_raw) // 10000
    eff_by_dom: dict[str, int] = {}
    eff_by_val: dict[str, int] = {}
    capped_doms: list[str] = []
    for d in domains:
        if raw_dom[d] > one_time_cap:
            eff_by_dom[d] = one_time_cap
            capped_doms.append(d)
            eff_by_val.update(_apportion_domain_hamilton(by_domain[d], raw_dom[d], one_time_cap))
        else:
            eff_by_dom[d] = raw_dom[d]
            for m in by_domain[d]:
                eff_by_val[m.validator_id] = m.raw_weight
    total_eff = sum(eff_by_dom.values())
    return EffectiveWeightTable(
        effective_by_validator=eff_by_val,
        effective_by_domain=eff_by_dom,
        total_effective_weight=total_eff,
        cap_limit=one_time_cap,
        capped_domains=tuple(capped_doms),
    )


def attestation_message_digest(
    roster_root: str,
    epoch: int,
    slot: int,
    root_hash: str,
    validator_id: str,
) -> bytes:
    """Domain-separated SHA-256 digest bound to roster, epoch, slot, root, and signer."""
    payload = {
        "epoch": epoch,
        "root_hash": root_hash.lower(),
        "roster_root": roster_root.lower(),
        "slot": slot,
        "validator_id": validator_id,
    }
    return _sha256(_ATT_PREFIX + canonical_json_bytes(payload))


@dataclass(frozen=True)
class Attestation:
    roster_root: str
    epoch: int
    slot: int
    root_hash: str
    validator_id: str
    r_x_hex: str
    s_hex: str


def sign_attestation(
    priv_int: int,
    record: ValidatorRecord,
    roster_root: str,
    epoch: int,
    slot: int,
    root_hash: str,
) -> Attestation:
    digest = attestation_message_digest(roster_root, epoch, slot, root_hash, record.validator_id)
    r_x_hex, s_hex = sign_schnorr(priv_int, bytes.fromhex(record.pubkey_hex), digest)
    return Attestation(
        roster_root=roster_root.lower(),
        epoch=epoch,
        slot=slot,
        root_hash=root_hash.lower(),
        validator_id=record.validator_id,
        r_x_hex=r_x_hex,
        s_hex=s_hex,
    )


def _compute_equiv_receipt_id(body: dict[str, Any]) -> str:
    return _sha256(_EQUIV_PREFIX + canonical_json_bytes(body)).hex()


@dataclass(frozen=True)
class EquivocationReceipt:
    roster_root: str
    epoch: int
    slot: int
    validator_record: ValidatorRecord
    roster_inclusion_proof: list[dict[str, str]]
    root_a: str
    sig_a_rx: str
    sig_a_s: str
    root_b: str
    sig_b_rx: str
    sig_b_s: str
    receipt_id: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "epoch": self.epoch,
            "receipt_id": self.receipt_id,
            "root_a": self.root_a,
            "root_b": self.root_b,
            "roster_inclusion_proof": self.roster_inclusion_proof,
            "roster_root": self.roster_root,
            "sig_a_rx": self.sig_a_rx,
            "sig_a_s": self.sig_a_s,
            "sig_b_rx": self.sig_b_rx,
            "sig_b_s": self.sig_b_s,
            "slot": self.slot,
            "validator_record": self.validator_record.to_dict(),
        }

    def canonical_size_bytes(self) -> int:
        return len(canonical_json_bytes(self.to_dict()))


def build_equivocation_receipt(
    roster: ValidatorRoster,
    att1: Attestation,
    att2: Attestation,
) -> EquivocationReceipt:
    if att1.validator_id != att2.validator_id:
        raise ValueError("attestations must belong to the same validator")
    if att1.epoch != att2.epoch or att1.slot != att2.slot or att1.roster_root != att2.roster_root:
        raise ValueError("attestations must match roster_root, epoch, and slot")
    if att1.root_hash == att2.root_hash:
        raise ValueError("equivocation requires two distinct root hashes")
    first, second = (att1, att2) if att1.root_hash < att2.root_hash else (att2, att1)
    rec = roster.by_id[first.validator_id]
    proof = roster.merkle_proof(first.validator_id)
    body = {
        "epoch": first.epoch,
        "root_a": first.root_hash,
        "root_b": second.root_hash,
        "roster_inclusion_proof": proof,
        "roster_root": first.roster_root,
        "sig_a_rx": first.r_x_hex,
        "sig_a_s": first.s_hex,
        "sig_b_rx": second.r_x_hex,
        "sig_b_s": second.s_hex,
        "slot": first.slot,
        "validator_record": rec.to_dict(),
    }
    return EquivocationReceipt(
        roster_root=first.roster_root,
        epoch=first.epoch,
        slot=first.slot,
        validator_record=rec,
        roster_inclusion_proof=proof,
        root_a=first.root_hash,
        sig_a_rx=first.r_x_hex,
        sig_a_s=first.s_hex,
        root_b=second.root_hash,
        sig_b_rx=second.r_x_hex,
        sig_b_s=second.s_hex,
        receipt_id=_compute_equiv_receipt_id(body),
    )


def verify_equivocation_receipt(
    receipt: EquivocationReceipt,
    expected_roster_root: str,
) -> tuple[bool, str]:
    """Verify a dual-root equivocation receipt offline using only expected_roster_root."""
    exp_root = expected_roster_root.lower()
    if receipt.roster_root != exp_root:
        return False, "roster_root mismatch"
    if not receipt.root_a or not receipt.root_b or receipt.root_a >= receipt.root_b:
        return False, "roots must be distinct and strictly ordered (root_a < root_b)"
    body = {
        "epoch": receipt.epoch,
        "root_a": receipt.root_a,
        "root_b": receipt.root_b,
        "roster_inclusion_proof": receipt.roster_inclusion_proof,
        "roster_root": receipt.roster_root,
        "sig_a_rx": receipt.sig_a_rx,
        "sig_a_s": receipt.sig_a_s,
        "sig_b_rx": receipt.sig_b_rx,
        "sig_b_s": receipt.sig_b_s,
        "slot": receipt.slot,
        "validator_record": receipt.validator_record.to_dict(),
    }
    if _compute_equiv_receipt_id(body) != receipt.receipt_id:
        return False, "receipt_id digest mismatch"
    if not verify_roster_inclusion(receipt.validator_record, receipt.roster_inclusion_proof, exp_root):
        return False, "validator Merkle inclusion proof invalid"
    vid = receipt.validator_record.validator_id
    pub_hex = receipt.validator_record.pubkey_hex
    digest_a = attestation_message_digest(exp_root, receipt.epoch, receipt.slot, receipt.root_a, vid)
    digest_b = attestation_message_digest(exp_root, receipt.epoch, receipt.slot, receipt.root_b, vid)
    if not verify_schnorr(pub_hex, digest_a, receipt.sig_a_rx, receipt.sig_a_s):
        return False, "signature A invalid"
    if not verify_schnorr(pub_hex, digest_b, receipt.sig_b_rx, receipt.sig_b_s):
        return False, "signature B invalid"
    return True, "valid_equivocation_receipt"


@dataclass(frozen=True)
class QuorumCertificate:
    roster_root: str
    policy_hash: str
    epoch: int
    slot: int
    root_hash: str
    signer_bitmap_hex: str
    signer_ids: tuple[str, ...]
    signatures: tuple[tuple[str, str], ...]
    signed_effective_weight: int
    total_effective_weight: int
    distinct_domains: int
    cert_digest: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "cert_digest": self.cert_digest,
            "distinct_domains": self.distinct_domains,
            "epoch": self.epoch,
            "policy_hash": self.policy_hash,
            "root_hash": self.root_hash,
            "roster_root": self.roster_root,
            "signatures": [[rx, s] for rx, s in self.signatures],
            "signed_effective_weight": self.signed_effective_weight,
            "signer_bitmap_hex": self.signer_bitmap_hex,
            "signer_ids": list(self.signer_ids),
            "slot": self.slot,
            "total_effective_weight": self.total_effective_weight,
        }

    def canonical_size_bytes(self) -> int:
        return len(canonical_json_bytes(self.to_dict()))


def _bitmap_hex(indices: list[int], total_validators: int) -> str:
    val = 0
    for i in indices:
        val |= 1 << i
    nbytes = max(1, (total_validators + 7) // 8)
    return val.to_bytes(nbytes, "big").hex()


def _cert_digest_from_fields(
    roster_root: str,
    policy_hash: str,
    epoch: int,
    slot: int,
    root_hash: str,
    bitmap_hex: str,
    signatures: tuple[tuple[str, str], ...],
) -> str:
    payload = {
        "epoch": epoch,
        "policy_hash": policy_hash,
        "root_hash": root_hash,
        "roster_root": roster_root,
        "signatures": [[rx, s] for rx, s in signatures],
        "signer_bitmap_hex": bitmap_hex,
        "slot": slot,
    }
    return _sha256(_POLICY_PREFIX + b"CERT\x00" + canonical_json_bytes(payload)).hex()


class QuorumAggregator:
    """Deterministic quorum aggregator with domain stake caps and equivocation slashing."""

    def __init__(self, roster: ValidatorRoster, policy: QuorumPolicy, epoch: int, slot: int) -> None:
        self.roster = roster
        self.policy = policy
        self.epoch = epoch
        self.slot = slot
        self.weights = compute_effective_weights(roster, policy.domain_cap_bps)
        self.policy_hash = policy.policy_hash()
        self.slashed_validators: set[str] = set()
        self.equivocation_receipts: dict[str, EquivocationReceipt] = {}
        self._first_att: dict[str, Attestation] = {}
        self._att_by_root: dict[str, dict[str, Attestation]] = defaultdict(dict)

    def ingest(self, att: Attestation) -> tuple[str, EquivocationReceipt | None]:
        """Ingest one attestation, quarantining double-signers and emitting receipts."""
        if att.roster_root != self.roster.roster_root:
            return "rejected:roster_root_mismatch", None
        if att.epoch != self.epoch or att.slot != self.slot:
            return "rejected:epoch_or_slot_mismatch", None
        rec = self.roster.by_id.get(att.validator_id)
        if rec is None:
            return "rejected:unknown_validator", None
        digest = attestation_message_digest(
            self.roster.roster_root,
            self.epoch,
            self.slot,
            att.root_hash,
            att.validator_id,
        )
        if not verify_schnorr(rec.pubkey_hex, digest, att.r_x_hex, att.s_hex):
            return "rejected:invalid_signature", None

        prev = self._first_att.get(att.validator_id)
        if prev is not None:
            if prev.root_hash == att.root_hash:
                if prev.r_x_hex == att.r_x_hex and prev.s_hex == att.s_hex:
                    return "ignored:duplicate", None
                return "ignored:same_root_resigned", None
            if att.validator_id in self.slashed_validators:
                return "quarantined:already_slashed", self.equivocation_receipts[att.validator_id]
            receipt = build_equivocation_receipt(self.roster, prev, att)
            self.slashed_validators.add(att.validator_id)
            self.equivocation_receipts[att.validator_id] = receipt
            for bucket in self._att_by_root.values():
                bucket.pop(att.validator_id, None)
            return "slashed:equivocation", receipt

        self._first_att[att.validator_id] = att
        self._att_by_root[att.root_hash][att.validator_id] = att
        return "accepted", None

    def root_status(self, root_hash: str) -> dict[str, Any]:
        rh = root_hash.lower()
        bucket = self._att_by_root.get(rh, {})
        dom_weights: dict[str, int] = defaultdict(int)
        total_w = 0
        for vid in bucket:
            if vid in self.slashed_validators:
                continue
            w = self.weights.effective_by_validator[vid]
            total_w += w
            dom_weights[self.roster.by_id[vid].domain_id] += w
        w_eff = self.weights.total_effective_weight
        meets_weight = (total_w * 10000) >= (self.policy.threshold_bps * w_eff)
        meets_domains = len(dom_weights) >= self.policy.min_distinct_domains
        caps_ok = all(dw <= self.weights.cap_limit for dw in dom_weights.values())
        return {
            "signed_effective_weight": total_w,
            "total_effective_weight": w_eff,
            "distinct_domains": len(dom_weights),
            "domain_weights": dict(sorted(dom_weights.items())),
            "meets_weight": meets_weight,
            "meets_domains": meets_domains,
            "caps_ok": caps_ok,
            "quorum_reached": meets_weight and meets_domains and caps_ok,
        }

    def finalize_quorum(self, root_hash: str) -> QuorumCertificate | None:
        rh = root_hash.lower()
        status = self.root_status(rh)
        if not status["quorum_reached"]:
            return None
        bucket = self._att_by_root[rh]
        ordered = sorted(
            (vid for vid in bucket if vid not in self.slashed_validators),
            key=lambda v: self.roster.index_by_id[v],
        )
        indices = [self.roster.index_by_id[v] for v in ordered]
        bmap = _bitmap_hex(indices, len(self.roster.records))
        sigs = tuple((bucket[v].r_x_hex, bucket[v].s_hex) for v in ordered)
        digest = _cert_digest_from_fields(
            self.roster.roster_root,
            self.policy_hash,
            self.epoch,
            self.slot,
            rh,
            bmap,
            sigs,
        )
        return QuorumCertificate(
            roster_root=self.roster.roster_root,
            policy_hash=self.policy_hash,
            epoch=self.epoch,
            slot=self.slot,
            root_hash=rh,
            signer_bitmap_hex=bmap,
            signer_ids=tuple(ordered),
            signatures=sigs,
            signed_effective_weight=status["signed_effective_weight"],
            total_effective_weight=status["total_effective_weight"],
            distinct_domains=status["distinct_domains"],
            cert_digest=digest,
        )


def verify_quorum_certificate(
    cert: QuorumCertificate,
    roster: ValidatorRoster,
    policy: QuorumPolicy,
    use_batch: bool = True,
    batch_seed: bytes | None = None,
) -> tuple[bool, str]:
    """Verify a QuorumCertificate against roster, domain caps, diversity, and Schnorr signatures."""
    if cert.roster_root != roster.roster_root:
        return False, "roster_root mismatch"
    expected_ph = policy.policy_hash()
    if cert.policy_hash != expected_ph:
        return False, "policy_hash mismatch"
    if len(cert.signer_ids) != len(cert.signatures) or not cert.signer_ids:
        return False, "signer and signature count mismatch"
    if len(set(cert.signer_ids)) != len(cert.signer_ids):
        return False, "duplicate signer_ids"

    try:
        indices = [roster.index_by_id[v] for v in cert.signer_ids]
    except KeyError:
        return False, "unknown validator in signer_ids"
    if indices != sorted(indices):
        return False, "signer_ids not canonically ordered by roster index"
    expected_bmap = _bitmap_hex(indices, len(roster.records))
    if cert.signer_bitmap_hex != expected_bmap:
        return False, "signer_bitmap_hex mismatch"

    weights = compute_effective_weights(roster, policy.domain_cap_bps)
    if cert.total_effective_weight != weights.total_effective_weight:
        return False, "total_effective_weight mismatch"

    dom_totals: dict[str, int] = defaultdict(int)
    signed_w = 0
    for vid in cert.signer_ids:
        w = weights.effective_by_validator[vid]
        signed_w += w
        dom_totals[roster.by_id[vid].domain_id] += w

    if cert.signed_effective_weight != signed_w:
        return False, "signed_effective_weight mismatch"
    if cert.distinct_domains != len(dom_totals):
        return False, "distinct_domains mismatch"
    if any(dw > weights.cap_limit for dw in dom_totals.values()):
        return False, "per-domain stake cap exceeded"
    if len(dom_totals) < policy.min_distinct_domains:
        return False, "insufficient distinct domains"
    if (signed_w * 10000) < (policy.threshold_bps * weights.total_effective_weight):
        return False, "effective weight below threshold"

    recomputed_digest = _cert_digest_from_fields(
        cert.roster_root,
        cert.policy_hash,
        cert.epoch,
        cert.slot,
        cert.root_hash,
        cert.signer_bitmap_hex,
        cert.signatures,
    )
    if cert.cert_digest != recomputed_digest:
        return False, "cert_digest mismatch"

    sig_items: list[tuple[str, bytes, str, str]] = []
    for vid, (rx, s) in zip(cert.signer_ids, cert.signatures):
        rec = roster.by_id[vid]
        msg_digest = attestation_message_digest(
            cert.roster_root,
            cert.epoch,
            cert.slot,
            cert.root_hash,
            vid,
        )
        sig_items.append((rec.pubkey_hex, msg_digest, rx, s))

    if use_batch:
        ctx = bytes.fromhex(cert.cert_digest)
        if not batch_verify_schnorr(sig_items, batch_context=ctx, batch_seed=batch_seed):
            return False, "batch signature verification failed"
    else:
        for pub_hex, msg_digest, rx, s in sig_items:
            if not verify_schnorr(pub_hex, msg_digest, rx, s):
                return False, "individual signature verification failed"
    return True, "valid_quorum_certificate"
