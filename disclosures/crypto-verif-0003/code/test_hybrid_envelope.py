# Copyright 2026 Ambient Chief Bridge / Open Prior Art Archive
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Deterministic unittest verification suite for Policy-Pinned Hybrid Classical/PQ Envelopes."""
from __future__ import annotations

import hashlib
import unittest

from benchmark import _mutate_wire_pq_downgrade, run_benchmark
from hybrid_envelope import (
    ALG_CLASSICAL_P256_SCHNORR,
    ALG_PQ_MERKLE_WOTS_SHA256,
    HybridEnvelope,
    P256_GX,
    P256_GY,
    POLICY_HYBRID_BOTH,
    VerifierPolicy,
    decode_envelope,
    encode_envelope,
    generate_hybrid_keypair,
    is_on_p256,
    merkle_wots_verify,
    p256_keygen,
    p256_schnorr_sign,
    p256_schnorr_verify,
    sign_hybrid_envelope,
    verify_hybrid_envelope,
)


class TestHybridEnvelope(unittest.TestCase):
    def test_p256_generator_and_merkle_wots_primitives(self) -> None:
        self.assertTrue(is_on_p256((P256_GX, P256_GY)))
        priv, pk_c = p256_keygen(b"prim-seed-1")
        digest = hashlib.sha256(b"test-digest").digest()
        sig_c = p256_schnorr_sign(priv, pk_c, digest)
        self.assertTrue(p256_schnorr_verify(pk_c, digest, sig_c))
        self.assertFalse(p256_schnorr_verify(pk_c, hashlib.sha256(b"tampered").digest(), sig_c))

        kp = generate_hybrid_keypair(b"wots-seed-1")
        sig_pq = kp.pq_signer.sign(digest, leaf_idx=0)
        self.assertTrue(merkle_wots_verify(kp.pk_pq, digest, sig_pq))
        bad_sig = bytes([sig_pq[0]]) + bytes([sig_pq[1]]) + bytes([sig_pq[2] ^ 0xFF]) + sig_pq[3:]
        self.assertFalse(merkle_wots_verify(kp.pk_pq, digest, bad_sig))

    def test_golden_vector_roundtrip_and_key_bundle_pinning(self) -> None:
        kp = generate_hybrid_keypair(b"golden-vector-key")
        payload = b'{"release":"v2.4.0","sha":"abcd1234"}'
        wire = sign_hybrid_envelope(kp, payload, context=b"firmware-release-v2", pq_leaf_idx=0)
        pol = VerifierPolicy(
            required_policy_mask=POLICY_HYBRID_BOTH,
            expected_context=b"firmware-release-v2",
            pinned_key_bundle_digest=kp.key_bundle_digest,
        )
        rep = verify_hybrid_envelope(wire, pol)
        self.assertTrue(rep.ok)
        self.assertEqual(rep.status, "OK_HYBRID_VERIFIED")
        self.assertEqual(rep.payload, payload)

        # Determinism check on canonical wire encoding
        kp2 = generate_hybrid_keypair(b"golden-vector-key")
        wire2 = sign_hybrid_envelope(kp2, payload, context=b"firmware-release-v2", pq_leaf_idx=0)
        self.assertEqual(wire, wire2)

    def test_downgrade_proof_blocks_stripping_even_under_relaxed_policy(self) -> None:
        kp = generate_hybrid_keypair(b"downgrade-test-key")
        wire = sign_hybrid_envelope(kp, b"critical-payload", context=b"prod", pq_leaf_idx=0)
        downgraded_pq = _mutate_wire_pq_downgrade(wire)

        # 1. Blocked by policy pin
        rep_strict = verify_hybrid_envelope(downgraded_pq, VerifierPolicy(required_policy_mask=POLICY_HYBRID_BOTH))
        self.assertFalse(rep_strict.ok)
        self.assertEqual(rep_strict.status, "ERR_POLICY_DOWNGRADE")

        # 2. Even if verifier allows classical-only fallback, T_root breaks classical verification
        rep_relaxed = verify_hybrid_envelope(downgraded_pq, VerifierPolicy(required_policy_mask=ALG_CLASSICAL_P256_SCHNORR))
        self.assertFalse(rep_relaxed.ok)
        self.assertEqual(rep_relaxed.status, "ERR_CLASSICAL_SIG_INVALID")

    def test_peer_key_substitution_and_context_replay_rejected(self) -> None:
        kp = generate_hybrid_keypair(b"honest-key")
        rogue = generate_hybrid_keypair(b"rogue-key")
        wire = sign_hybrid_envelope(kp, b"signed-manifest", context=b"mainnet-epoch-9", pq_leaf_idx=0)
        _, env = decode_envelope(wire)
        assert env is not None

        swapped = encode_envelope(
            HybridEnvelope(
                env.version,
                env.policy_mask,
                env.classical_suite,
                env.pq_suite,
                env.context,
                env.pk_classical,
                rogue.pk_pq,
                env.sig_classical,
                env.sig_pq,
                env.payload,
            )
        )
        rep_swap = verify_hybrid_envelope(swapped, VerifierPolicy(expected_context=b"mainnet-epoch-9"))
        self.assertFalse(rep_swap.ok)
        self.assertEqual(rep_swap.status, "ERR_CLASSICAL_SIG_INVALID")

        rep_ctx = verify_hybrid_envelope(wire, VerifierPolicy(expected_context=b"testnet-epoch-9"))
        self.assertFalse(rep_ctx.ok)
        self.assertEqual(rep_ctx.status, "ERR_CONTEXT_MISMATCH")

        rep_pin = verify_hybrid_envelope(wire, VerifierPolicy(pinned_key_bundle_digest=rogue.key_bundle_digest))
        self.assertFalse(rep_pin.ok)
        self.assertEqual(rep_pin.status, "ERR_KEY_BUNDLE_MISMATCH")

    def test_canonical_wire_rejects_trailing_bytes_truncation_and_bad_magic(self) -> None:
        kp = generate_hybrid_keypair(b"wire-test-key")
        wire = sign_hybrid_envelope(kp, b"bytes-check", context=b"ctx", pq_leaf_idx=0)
        self.assertEqual(verify_hybrid_envelope(wire + b"\x00").status, "ERR_TRAILING_BYTES")
        self.assertEqual(verify_hybrid_envelope(wire[:-5]).status, "ERR_WIRE_FORMAT")
        self.assertEqual(verify_hybrid_envelope(b"BAD!" + wire[4:]).status, "ERR_WIRE_FORMAT")

    def test_benchmark_determinism_and_complete_attack_blocking(self) -> None:
        r1 = run_benchmark(seed=20261211)
        r2 = run_benchmark(seed=20261211)
        self.assertEqual(r1["golden_vector_0_sha256"], r2["golden_vector_0_sha256"])
        strip = lambda rows: [{k: v for k, v in row.items() if k not in ("mean_sign_ms", "mean_verify_ms")} for row in rows]
        c1, c2 = strip(r1["results"]), strip(r2["results"])  # type: ignore[arg-type]
        self.assertEqual(c1, c2)

        base, prop = c1
        self.assertEqual(prop["valid_accepted_pct"], 100.0)
        self.assertEqual(prop["overall_attacks_blocked_pct"], 100.0)
        self.assertEqual(prop["pq_downgrade_blocked_pct"], 100.0)
        self.assertEqual(base["pq_downgrade_blocked_pct"], 0.0)
        self.assertEqual(base["context_replay_blocked_pct"], 0.0)


if __name__ == "__main__":
    unittest.main()
