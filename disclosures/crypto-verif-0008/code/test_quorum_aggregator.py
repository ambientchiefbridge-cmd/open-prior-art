# SPDX-License-Identifier: Apache-2.0
"""Deterministic unittest suite for crypto-verif-0008 quorum aggregator."""
from __future__ import annotations

import hashlib
import unittest

from quorum_aggregator import (
    Attestation,
    QuorumAggregator,
    QuorumPolicy,
    ValidatorRecord,
    ValidatorRoster,
    attestation_message_digest,
    batch_verify_schnorr,
    build_equivocation_receipt,
    compute_effective_weights,
    derive_keypair,
    identify_invalid_signatures,
    sign_attestation,
    sign_schnorr,
    verify_equivocation_receipt,
    verify_roster_inclusion,
    verify_schnorr,
    verify_quorum_certificate,
)


def _build_fixture() -> tuple[ValidatorRoster, dict[str, int]]:
    specs = [
        ("v-d0-0", "dom-0", 900),
        ("v-d0-1", "dom-0", 900),
        ("v-d0-2", "dom-0", 900),
        ("v-d0-3", "dom-0", 900),
        ("v-d1-0", "dom-1", 1000),
        ("v-d1-1", "dom-1", 1000),
        ("v-d2-0", "dom-2", 900),
        ("v-d3-0", "dom-3", 800),
        ("v-d4-0", "dom-4", 700),
        ("v-d5-0", "dom-5", 600),
    ]
    records: list[ValidatorRecord] = []
    keys: dict[str, int] = {}
    for vid, dom, w in specs:
        priv, pub = derive_keypair(f"unit-{vid}")
        keys[vid] = priv
        records.append(ValidatorRecord(validator_id=vid, domain_id=dom, raw_weight=w, pubkey_hex=pub))
    return ValidatorRoster(records), keys


class TestQuorumAggregator(unittest.TestCase):
    def test_secp256k1_schnorr_sign_verify_and_tamper_rejection(self) -> None:
        priv, pub_hex = derive_keypair("schnorr-vector-1")
        pub_bytes = bytes.fromhex(pub_hex)
        msg = hashlib.sha256(b"release-artifact-root-v1").digest()
        rx, s = sign_schnorr(priv, pub_bytes, msg)
        self.assertTrue(verify_schnorr(pub_hex, msg, rx, s))
        # Flip message byte
        bad_msg = hashlib.sha256(b"release-artifact-root-v2").digest()
        self.assertFalse(verify_schnorr(pub_hex, bad_msg, rx, s))
        # Mutate s by 1
        s_bad = ((int(s, 16) + 1) % 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141).to_bytes(32, "big").hex()
        self.assertFalse(verify_schnorr(pub_hex, msg, rx, s_bad))
        # Wrong public key
        _, other_pub = derive_keypair("schnorr-vector-2")
        self.assertFalse(verify_schnorr(other_pub, msg, rx, s))
        # Batch check and invalid-signature localization
        priv2, pub2_hex = derive_keypair("schnorr-vector-2")
        rx2, s2 = sign_schnorr(priv2, bytes.fromhex(pub2_hex), msg)
        self.assertTrue(batch_verify_schnorr([(pub_hex, msg, rx, s), (pub2_hex, msg, rx2, s2)], b"ctx"))
        self.assertFalse(batch_verify_schnorr([(pub_hex, msg, rx, s_bad), (pub2_hex, msg, rx2, s2)], b"ctx"))
        bad_ids = identify_invalid_signatures([("v1", pub_hex, msg, rx, s_bad), ("v2", pub2_hex, msg, rx2, s2)])
        self.assertEqual(bad_ids, ["v1"])

    def test_waterfill_domain_cap_enforces_exact_quota_under_sybil_split(self) -> None:
        roster, _ = _build_fixture()
        wt = compute_effective_weights(roster, domain_cap_bps=2500)
        self.assertIn("dom-0", wt.capped_domains)
        self.assertIn("dom-1", wt.capped_domains)
        # Every domain must strictly obey w_d * 10000 <= 2500 * W_eff
        for dom, dw in wt.effective_by_domain.items():
            self.assertLessEqual(dw * 10000, 2500 * wt.total_effective_weight, msg=f"domain {dom} exceeded cap")
        # Validator effective weights inside each domain sum exactly to domain effective weight
        for dom in wt.effective_by_domain:
            dom_sum = sum(wt.effective_by_validator[r.validator_id] for r in roster.records if r.domain_id == dom)
            self.assertEqual(dom_sum, wt.effective_by_domain[dom])
        # Sybil keys in dom-0 split dom-0's capped weight evenly (4 identical raw weights)
        d0_vals = [wt.effective_by_validator[f"v-d0-{i}"] for i in range(4)]
        self.assertEqual(sum(d0_vals), wt.effective_by_domain["dom-0"])
        self.assertLessEqual(max(d0_vals) - min(d0_vals), 1)
        # Exact 4-domain boundary case (denom hits exact balance)
        recs = [
            ValidatorRecord(f"b-{i}", f"d-{i}", w, derive_keypair(f"eq-{i}")[1])
            for i, w in enumerate((999, 1000, 1000, 1001))
        ]
        wt_eq = compute_effective_weights(ValidatorRoster(recs), domain_cap_bps=2500)
        self.assertEqual(set(wt_eq.effective_by_domain.values()), {999})
        self.assertEqual(wt_eq.total_effective_weight, 3996)

    def test_quorum_certificate_batch_and_individual_verification_and_forgery_detection(self) -> None:
        roster, keys = _build_fixture()
        policy = QuorumPolicy(domain_cap_bps=2500, threshold_bps=6667, min_distinct_domains=3)
        agg = QuorumAggregator(roster, policy, epoch=3, slot=19)
        root_h = hashlib.sha256(b"quorum-target-root").hexdigest()
        for rec in roster.records:
            if rec.domain_id in ("dom-0", "dom-1", "dom-2", "dom-3", "dom-4"):
                status, recpt = agg.ingest(sign_attestation(keys[rec.validator_id], rec, roster.roster_root, 3, 19, root_h))
                self.assertEqual(status, "accepted")
                self.assertIsNone(recpt)
        cert = agg.finalize_quorum(root_h)
        self.assertIsNotNone(cert)
        assert cert is not None
        ok_b, msg_b = verify_quorum_certificate(cert, roster, policy, use_batch=True)
        ok_i, msg_i = verify_quorum_certificate(cert, roster, policy, use_batch=False)
        self.assertTrue(ok_b, msg_b)
        self.assertTrue(ok_i, msg_i)

        # Forged signature fails both batch and individual checks
        bad_sigs = list(cert.signatures)
        rx0, s0 = bad_sigs[0]
        bad_sigs[0] = (rx0, ((int(s0, 16) + 7) % 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141).to_bytes(32, "big").hex())
        from quorum_aggregator import QuorumCertificate, _cert_digest_from_fields

        forged = QuorumCertificate(
            roster_root=cert.roster_root,
            policy_hash=cert.policy_hash,
            epoch=cert.epoch,
            slot=cert.slot,
            root_hash=cert.root_hash,
            signer_bitmap_hex=cert.signer_bitmap_hex,
            signer_ids=cert.signer_ids,
            signatures=tuple(bad_sigs),
            signed_effective_weight=cert.signed_effective_weight,
            total_effective_weight=cert.total_effective_weight,
            distinct_domains=cert.distinct_domains,
            cert_digest=_cert_digest_from_fields(
                cert.roster_root,
                cert.policy_hash,
                cert.epoch,
                cert.slot,
                cert.root_hash,
                cert.signer_bitmap_hex,
                tuple(bad_sigs),
            ),
        )
        self.assertFalse(verify_quorum_certificate(forged, roster, policy, use_batch=True)[0])
        self.assertFalse(verify_quorum_certificate(forged, roster, policy, use_batch=False)[0])

    def test_min_distinct_domains_blocks_concentrated_collusion(self) -> None:
        roster, keys = _build_fixture()
        policy = QuorumPolicy(domain_cap_bps=2500, threshold_bps=4500, min_distinct_domains=3)
        agg = QuorumAggregator(roster, policy, epoch=1, slot=1)
        root_h = hashlib.sha256(b"two-domain-root").hexdigest()
        # Sign with 100% of dom-0 and dom-1 (~50% effective weight > 45% threshold, but only 2 domains)
        for rec in roster.records:
            if rec.domain_id in ("dom-0", "dom-1"):
                agg.ingest(sign_attestation(keys[rec.validator_id], rec, roster.roster_root, 1, 1, root_h))
        st = agg.root_status(root_h)
        self.assertTrue(st["meets_weight"])
        self.assertFalse(st["meets_domains"])
        self.assertIsNone(agg.finalize_quorum(root_h))

    def test_equivocation_detection_slashing_quarantine_and_offline_receipt_verification(self) -> None:
        roster, keys = _build_fixture()
        policy = QuorumPolicy(domain_cap_bps=2500, threshold_bps=6667, min_distinct_domains=3)
        agg = QuorumAggregator(roster, policy, epoch=5, slot=88)
        root_a = hashlib.sha256(b"root-alpha").hexdigest()
        root_b = hashlib.sha256(b"root-beta").hexdigest()
        for rec in roster.records:
            if rec.domain_id in ("dom-0", "dom-1", "dom-2", "dom-3"):
                agg.ingest(sign_attestation(keys[rec.validator_id], rec, roster.roster_root, 5, 88, root_a))
        self.assertTrue(agg.root_status(root_a)["quorum_reached"])

        # v-d2-0 double-signs conflicting root_b
        victim = roster.by_id["v-d2-0"]
        outcome, receipt = agg.ingest(sign_attestation(keys[victim.validator_id], victim, roster.roster_root, 5, 88, root_b))
        self.assertEqual(outcome, "slashed:equivocation")
        self.assertIsNotNone(receipt)
        assert receipt is not None
        self.assertIn(victim.validator_id, agg.slashed_validators)
        # Weight removed from BOTH roots
        self.assertFalse(agg.root_status(root_a)["quorum_reached"])
        self.assertEqual(agg.root_status(root_b)["signed_effective_weight"], 0)

        # Offline verification needs ONLY expected roster_root
        ok, msg = verify_equivocation_receipt(receipt, roster.roster_root)
        self.assertTrue(ok, msg)
        self.assertTrue(verify_roster_inclusion(receipt.validator_record, receipt.roster_inclusion_proof, roster.roster_root))
        # Wrong roster root fails offline verification
        self.assertFalse(verify_equivocation_receipt(receipt, "00" * 32)[0])
        # Direct builder rejects identical roots
        att_dup = sign_attestation(keys[victim.validator_id], victim, roster.roster_root, 5, 88, root_a)
        with self.assertRaises(ValueError):
            build_equivocation_receipt(roster, att_dup, att_dup)

    def test_edge_cases_duplicates_wrong_slot_infeasible_cap_and_validation(self) -> None:
        roster, keys = _build_fixture()
        policy = QuorumPolicy(domain_cap_bps=2500, threshold_bps=6667, min_distinct_domains=3)
        agg = QuorumAggregator(roster, policy, epoch=2, slot=10)
        rec = roster.records[0]
        root_h = hashlib.sha256(b"edge-root").hexdigest()
        att = sign_attestation(keys[rec.validator_id], rec, roster.roster_root, 2, 10, root_h)
        self.assertEqual(agg.ingest(att)[0], "accepted")
        self.assertEqual(agg.ingest(att)[0], "ignored:duplicate")

        wrong_slot = sign_attestation(keys[rec.validator_id], rec, roster.roster_root, 2, 11, root_h)
        self.assertEqual(agg.ingest(wrong_slot)[0], "rejected:epoch_or_slot_mismatch")

        bad_sig = Attestation(
            roster_root=roster.roster_root,
            epoch=2,
            slot=10,
            root_hash=root_h,
            validator_id=rec.validator_id,
            r_x_hex="00" * 32,
            s_hex="01" * 32,
        )
        self.assertEqual(agg.ingest(bad_sig)[0], "rejected:invalid_signature")

        # Infeasible cap: 6 domains cannot each be capped at 1000 bps (6 * 1000 < 10000)
        with self.assertRaises(ValueError):
            compute_effective_weights(roster, domain_cap_bps=1000)
        # Invalid policy & record bounds
        with self.assertRaises(ValueError):
            QuorumPolicy(domain_cap_bps=0)
        with self.assertRaises(ValueError):
            ValidatorRecord("bad", "dom-0", 0, rec.pubkey_hex)
        # Non-empty digest determinism
        d1 = attestation_message_digest(roster.roster_root, 2, 10, root_h, rec.validator_id)
        d2 = attestation_message_digest(roster.roster_root, 2, 10, root_h, rec.validator_id)
        self.assertEqual(d1, d2)


if __name__ == "__main__":
    unittest.main()
