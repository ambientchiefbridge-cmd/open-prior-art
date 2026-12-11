# Copyright 2026 Ambient Chief Bridge / Open Prior Art Archive
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Deterministic benchmark comparing an unpinned header-trusting dual signature
format against the proposed policy-pinned canonical hybrid envelope across
48 valid envelopes and 72 forged attack envelopes spanning 6 exploit classes.
"""
from __future__ import annotations

import hashlib
import json
import random
import struct
import time

from hybrid_envelope import (
    ALG_CLASSICAL_P256_SCHNORR,
    ALG_PQ_MERKLE_WOTS_SHA256,
    HybridEnvelope,
    HybridKeyPair,
    POLICY_HYBRID_BOTH,
    VerifierPolicy,
    compute_envelope_transcripts,
    decode_envelope,
    encode_envelope,
    generate_hybrid_keypair,
    merkle_wots_verify,
    p256_schnorr_sign,
    p256_schnorr_verify,
    sign_hybrid_envelope,
    verify_hybrid_envelope,
)


def _baseline_sign(kp: HybridKeyPair, payload: bytes, context: bytes, leaf_idx: int) -> bytes:
    """Insecure migration baseline: signs raw SHA-256(payload) without binding policy_mask, peer PKs, or context."""
    d = hashlib.sha256(payload).digest()
    sig_c = p256_schnorr_sign(kp.classical_priv, kp.pk_classical, d)
    sig_pq = kp.pq_signer.sign(d, leaf_idx=leaf_idx)
    env = HybridEnvelope(1, POLICY_HYBRID_BOTH, 1, 1, context, kp.pk_classical, kp.pk_pq, sig_c, sig_pq, payload)
    return encode_envelope(env)


def _baseline_verify(wire_bytes: bytes) -> tuple[bool, str]:
    """Insecure migration baseline: accepts whichever policy_mask appears in the unauthenticated header."""
    st, env = decode_envelope(wire_bytes)
    if env is None and st != "ERR_TRAILING_BYTES":
        return False, st
    # Legacy decoders that tolerate trailing bytes or trust stripped policy_mask headers
    if env is None:
        return True, "OK_IGNORED_TRAILING"
    d = hashlib.sha256(env.payload).digest()
    if env.policy_mask & ALG_CLASSICAL_P256_SCHNORR:
        if not p256_schnorr_verify(env.pk_classical, d, env.sig_classical):
            return False, "ERR_CLASSICAL"
    if env.policy_mask & ALG_PQ_MERKLE_WOTS_SHA256:
        if not merkle_wots_verify(env.pk_pq, d, env.sig_pq):
            return False, "ERR_PQ"
    if env.policy_mask == 0:
        return False, "ERR_EMPTY_MASK"
    return True, "OK_ACCEPTED"


def _mutate_wire_pq_downgrade(wire: bytes) -> bytes:
    _, env = decode_envelope(wire)
    assert env is not None
    mutated = HybridEnvelope(
        env.version,
        ALG_CLASSICAL_P256_SCHNORR,
        env.classical_suite,
        env.pq_suite,
        env.context,
        env.pk_classical,
        b"",
        env.sig_classical,
        b"",
        env.payload,
    )
    return encode_envelope(mutated)


def _mutate_wire_classical_downgrade(wire: bytes) -> bytes:
    _, env = decode_envelope(wire)
    assert env is not None
    mutated = HybridEnvelope(
        env.version,
        ALG_PQ_MERKLE_WOTS_SHA256,
        env.classical_suite,
        env.pq_suite,
        env.context,
        b"",
        env.pk_pq,
        b"",
        env.sig_pq,
        env.payload,
    )
    return encode_envelope(mutated)


def _mutate_wire_key_substitution(wire: bytes, rogue_kp: HybridKeyPair, leaf_idx: int, transcript_bound: bool) -> bytes:
    """Attacker keeps honest classical signature + replaces peer PQ key & valid PQ signature with rogue PQ keypair."""
    _, env = decode_envelope(wire)
    assert env is not None
    if transcript_bound:
        _, _, t_pq_new = compute_envelope_transcripts(
            env.version,
            env.policy_mask,
            env.classical_suite,
            env.pq_suite,
            env.context,
            env.pk_classical,
            rogue_kp.pk_pq,
            env.payload,
        )
    else:
        t_pq_new = hashlib.sha256(env.payload).digest()
    rogue_sig_pq = rogue_kp.pq_signer.sign(t_pq_new, leaf_idx=leaf_idx)
    mutated = HybridEnvelope(
        env.version,
        env.policy_mask,
        env.classical_suite,
        env.pq_suite,
        env.context,
        env.pk_classical,
        rogue_kp.pk_pq,
        env.sig_classical,
        rogue_sig_pq,
        env.payload,
    )
    return encode_envelope(mutated)


def _mutate_wire_context_transplant(wire: bytes) -> bytes:
    _, env = decode_envelope(wire)
    assert env is not None
    mutated = HybridEnvelope(
        env.version,
        env.policy_mask,
        env.classical_suite,
        env.pq_suite,
        b"rogue-staging-context",
        env.pk_classical,
        env.pk_pq,
        env.sig_classical,
        env.sig_pq,
        env.payload,
    )
    return encode_envelope(mutated)


def _mutate_wire_payload_bitflip(wire: bytes) -> bytes:
    arr = bytearray(wire)
    arr[-1] ^= 0x01
    return bytes(arr)


def run_benchmark(seed: int = 20261211) -> dict[str, object]:
    t0 = time.perf_counter()
    rng = random.Random(seed)
    signers = [generate_hybrid_keypair(f"signer-root-{i}".encode()) for i in range(3)]
    base_signers = [generate_hybrid_keypair(f"base-root-{i}".encode()) for i in range(3)]
    rogue_kp = generate_hybrid_keypair(b"rogue-substituted-key")

    ctx = b"release-artifact-v1"
    valid_prop: list[bytes] = []
    valid_base: list[bytes] = []
    sign_ms_prop = 0.0
    sign_ms_base = 0.0

    for idx in range(48):
        s_idx = idx // 16
        leaf = idx % 16
        payload = f"artifact={idx:03d};nonce={rng.getrandbits(64):016x}".encode("utf-8")

        ts = time.perf_counter()
        w_prop = sign_hybrid_envelope(signers[s_idx], payload, context=ctx, pq_leaf_idx=leaf)
        sign_ms_prop += (time.perf_counter() - ts) * 1000.0
        valid_prop.append(w_prop)

        tb = time.perf_counter()
        w_base = _baseline_sign(base_signers[s_idx], payload, context=ctx, leaf_idx=leaf)
        sign_ms_base += (time.perf_counter() - tb) * 1000.0
        valid_base.append(w_base)

    # Golden vector commitment on envelope 0
    golden_digest = hashlib.sha256(valid_prop[0]).hexdigest()
    _, env0 = decode_envelope(valid_prop[0])
    assert env0 is not None
    overhead_bytes = len(valid_prop[0]) - len(env0.payload)

    attack_names = (
        "pq_strip_downgrade",
        "classical_strip_downgrade",
        "peer_key_substitution",
        "cross_context_transplant",
        "payload_bit_flip",
        "trailing_byte_malleability",
    )

    def make_attacks(pool: list[bytes], transcript_bound: bool) -> list[tuple[str, bytes]]:
        out: list[tuple[str, bytes]] = []
        for k in range(12):
            src = pool[k * 4]
            out.append(("pq_strip_downgrade", _mutate_wire_pq_downgrade(src)))
            out.append(("classical_strip_downgrade", _mutate_wire_classical_downgrade(src)))
            out.append(("peer_key_substitution", _mutate_wire_key_substitution(src, rogue_kp, k % 16, transcript_bound)))
            out.append(("cross_context_transplant", _mutate_wire_context_transplant(src)))
            out.append(("payload_bit_flip", _mutate_wire_payload_bitflip(src)))
            out.append(("trailing_byte_malleability", src + b"\x00\xFF"))
        return out

    base_attacks = make_attacks(valid_base, False)
    prop_attacks = make_attacks(valid_prop, True)

    # Evaluate Baseline
    tb0 = time.perf_counter()
    base_valid_ok = sum(1 for w in valid_base if _baseline_verify(w)[0])
    base_blocked: dict[str, int] = {a: 0 for a in attack_names}
    for aname, w in base_attacks:
        if not _baseline_verify(w)[0]:
            base_blocked[aname] += 1
    base_verify_ms = ((time.perf_counter() - tb0) * 1000.0) / (len(valid_base) + len(base_attacks))

    # Evaluate Proposed (even including relaxed policy downgrade test check inside strict verification)
    pol = VerifierPolicy(required_policy_mask=POLICY_HYBRID_BOTH, expected_context=ctx)
    tp0 = time.perf_counter()
    prop_valid_ok = sum(1 for w in valid_prop if verify_hybrid_envelope(w, pol).ok)
    prop_blocked: dict[str, int] = {a: 0 for a in attack_names}
    for aname, w in prop_attacks:
        # Also verify cryptographic transcript stops PQ strip even if policy downgraded
        r_strict = verify_hybrid_envelope(w, pol)
        r_relaxed = verify_hybrid_envelope(w, VerifierPolicy(required_policy_mask=ALG_CLASSICAL_P256_SCHNORR)) if aname == "pq_strip_downgrade" else None
        if not r_strict.ok and (r_relaxed is None or not r_relaxed.ok):
            prop_blocked[aname] += 1
    prop_verify_ms = ((time.perf_counter() - tp0) * 1000.0) / (len(valid_prop) + len(prop_attacks))

    def fmt_row(name: str, valid_ok: int, blocked: dict[str, int], s_ms: float, v_ms: float) -> dict[str, object]:
        total_blk = sum(blocked.values())
        return {
            "scheme": name,
            "valid_accepted_pct": round(100.0 * valid_ok / 48.0, 2),
            "overall_attacks_blocked_pct": round(100.0 * total_blk / 72.0, 2),
            "pq_downgrade_blocked_pct": round(100.0 * blocked["pq_strip_downgrade"] / 12.0, 2),
            "classical_downgrade_blocked_pct": round(100.0 * blocked["classical_strip_downgrade"] / 12.0, 2),
            "key_substitution_blocked_pct": round(100.0 * blocked["peer_key_substitution"] / 12.0, 2),
            "context_replay_blocked_pct": round(100.0 * blocked["cross_context_transplant"] / 12.0, 2),
            "trailing_malleability_blocked_pct": round(100.0 * blocked["trailing_byte_malleability"] / 12.0, 2),
            "envelope_overhead_bytes": overhead_bytes,
            "mean_sign_ms": round(s_ms / 48.0, 3),
            "mean_verify_ms": round(v_ms, 3),
        }

    return {
        "seed": seed,
        "valid_envelopes": 48,
        "attack_envelopes": 72,
        "golden_vector_0_sha256": golden_digest,
        "wall_clock_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "results": [
            fmt_row("independent_unsigned_header", base_valid_ok, base_blocked, sign_ms_base, base_verify_ms),
            fmt_row("proposed_policy_pinned_hybrid", prop_valid_ok, prop_blocked, sign_ms_prop, prop_verify_ms),
        ],
    }


if __name__ == "__main__":
    print(json.dumps(run_benchmark(), indent=2))
