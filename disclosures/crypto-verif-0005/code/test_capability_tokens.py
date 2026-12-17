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
"""Deterministic unit tests for epoch-rotated capability tokens and delta Blooms."""
from __future__ import annotations

import random
import unittest

from capability_tokens import (
    CapabilityIssuer,
    CapabilityToken,
    DeltaBloomFilter,
    EpochCapabilityVerifier,
    EpochKeySchedule,
    RevocationWindowStore,
)


class TestCapabilityTokens(unittest.TestCase):
    def setUp(self) -> None:
        self.epoch_len_s = 300
        self.skew_grace_s = 15
        self.root = b"opa-unit-test-epoch-root-seed-01"
        self.schedule = EpochKeySchedule(self.root, mode="ratchet", base_epoch=10)
        self.issuer = CapabilityIssuer(self.schedule, epoch_len_s=self.epoch_len_s)
        self.store = RevocationWindowStore()
        self.window = self.schedule.export_verifier_window(12, back=2, forward=1)
        self.verifier = EpochCapabilityVerifier(
            self.window,
            self.store,
            epoch_len_s=self.epoch_len_s,
            skew_grace_s=self.skew_grace_s,
        )

    def test_valid_token_and_tamper_rejection(self) -> None:
        issued_at = 12 * self.epoch_len_s + 50
        tok = self.issuer.issue(
            token_id="0011223344556677",
            subject_id="worker-alpha",
            scopes=("read:state", "write:log"),
            issued_at_s=issued_at,
            ttl_s=120,
        )
        ok_res = self.verifier.verify(tok.encode(), issued_at + 10, "read:state")
        self.assertTrue(ok_res.ok)
        self.assertEqual(ok_res.reason, "ok")
        self.assertEqual(ok_res.epoch_relation, "current")

        tampered_subject = CapabilityToken(
            tok.version,
            tok.epoch_id,
            tok.token_id,
            "worker-bravo",
            tok.scopes,
            tok.issued_at_s,
            tok.expires_at_s,
            tok.mac_hex,
        )
        res_subj = self.verifier.verify(tampered_subject, issued_at + 10, "read:state")
        self.assertFalse(res_subj.ok)
        self.assertEqual(res_subj.reason, "invalid_mac")

        tampered_mac = CapabilityToken(
            tok.version,
            tok.epoch_id,
            tok.token_id,
            tok.subject_id,
            tok.scopes,
            tok.issued_at_s,
            tok.expires_at_s,
            ("f" if tok.mac_hex[0] != "f" else "0") + tok.mac_hex[1:],
        )
        res_mac = self.verifier.verify(tampered_mac, issued_at + 10, "read:state")
        self.assertFalse(res_mac.ok)
        self.assertEqual(res_mac.reason, "invalid_mac")

    def test_bounded_clock_skew_grace_window(self) -> None:
        # Epoch 11 ends at t = 3600; epoch 12 begins at t = 3600 and ends at 3900
        tok_e11 = self.issuer.issue(
            token_id="aaaabbbbccccdddd",
            subject_id="edge-sensor-1",
            scopes=("ingest:frames",),
            issued_at_s=11 * self.epoch_len_s + 280,
            ttl_s=60,
        )
        # Exactly at offset == skew_grace_s into epoch 12 -> accepted via prev_grace
        res_in = self.verifier.verify(tok_e11, 12 * self.epoch_len_s + self.skew_grace_s, "ingest:frames")
        self.assertTrue(res_in.ok)
        self.assertEqual(res_in.epoch_relation, "prev_grace")

        # At offset == skew_grace_s + 1 -> rejected unconditionally
        res_out = self.verifier.verify(tok_e11, 12 * self.epoch_len_s + self.skew_grace_s + 1, "ingest:frames")
        self.assertFalse(res_out.ok)
        self.assertEqual(res_out.reason, "epoch_outside_grace")

        # Token from epoch 13 seen slightly early near end of epoch 12 -> next_grace
        tok_e13 = self.issuer.issue(
            token_id="1111222233334444",
            subject_id="edge-sensor-2",
            scopes=("ingest:frames",),
            issued_at_s=13 * self.epoch_len_s,
            ttl_s=60,
        )
        res_next_in = self.verifier.verify(tok_e13, 13 * self.epoch_len_s - self.skew_grace_s, "ingest:frames")
        self.assertTrue(res_next_in.ok)
        self.assertEqual(res_next_in.epoch_relation, "next_grace")

        res_next_out = self.verifier.verify(tok_e13, 13 * self.epoch_len_s - self.skew_grace_s - 1, "ingest:frames")
        self.assertFalse(res_next_out.ok)
        self.assertEqual(res_next_out.reason, "epoch_outside_grace")

    def test_revocation_zero_false_negatives(self) -> None:
        rng = random.Random(101)
        ep = 12
        t_start = ep * self.epoch_len_s
        delta = DeltaBloomFilter.for_capacity(epoch_id=ep, expected_revocations=500, target_fp=0.01)
        tokens = []
        for idx in range(500):
            tid = f"{rng.getrandbits(64):016x}"
            tok = self.issuer.issue(
                token_id=tid,
                subject_id=f"job-{idx}",
                scopes=("run:task",),
                issued_at_s=t_start + 10,
                ttl_s=200,
            )
            delta.add(tid)
            tokens.append(tok)
        self.store.ingest_delta(delta)
        for tok in tokens:
            res = self.verifier.verify(tok, t_start + 20, "run:task")
            self.assertFalse(res.ok)
            self.assertEqual(res.reason, "revoked_in_bloom")

    def test_bloom_false_positive_rate_within_bound(self) -> None:
        rng = random.Random(202)
        ep = 12
        flt = DeltaBloomFilter.for_capacity(epoch_id=ep, expected_revocations=500, target_fp=0.01)
        revoked: set[str] = set()
        for _ in range(500):
            tid = f"{rng.getrandbits(64):016x}"
            while tid in revoked:
                tid = f"{rng.getrandbits(64):016x}"
            revoked.add(tid)
            flt.add(tid)
        self.store.ingest_delta(flt)
        t_start = ep * self.epoch_len_s
        false_pos = 0
        trials = 5000
        for _ in range(trials):
            tid = f"{rng.getrandbits(64):016x}"
            while tid in revoked:
                tid = f"{rng.getrandbits(64):016x}"
            if self.store.is_revoked(ep, tid):
                false_pos += 1
        empirical_fp = false_pos / trials
        self.assertLess(empirical_fp, 0.025)
        self.assertLess(abs(empirical_fp - flt.theoretical_fp_rate()), 0.015)

    def test_delta_merge_commutativity_and_epoch_gc(self) -> None:
        d1 = DeltaBloomFilter.for_capacity(epoch_id=11, expected_revocations=100, target_fp=0.01)
        d2 = DeltaBloomFilter.for_capacity(epoch_id=11, expected_revocations=100, target_fp=0.01)
        d1.add("0000000000000001")
        d2.add("0000000000000002")
        m_ab = d1.merge(d2)
        m_ba = d2.merge(d1)
        self.assertEqual(m_ab.bits, m_ba.bits)
        roundtrip = DeltaBloomFilter.from_bytes(m_ab.to_bytes())
        self.assertTrue(roundtrip.contains("0000000000000001"))
        self.assertTrue(roundtrip.contains("0000000000000002"))

        d_cur = DeltaBloomFilter.for_capacity(epoch_id=13, expected_revocations=100, target_fp=0.01)
        d_cur.add("0000000000000003")
        self.store.ingest_delta(m_ab)
        self.store.ingest_delta(d_cur)
        removed = self.store.gc_expired(current_epoch=13, max_retained_back=1)
        self.assertEqual(removed, 1)
        self.assertEqual(self.store.retained_epochs, (13,))
        self.assertFalse(self.store.is_revoked(11, "0000000000000001"))

    def test_scope_and_ttl_enforcement(self) -> None:
        issued_at = 12 * self.epoch_len_s + 20
        tok = self.issuer.issue(
            token_id="abcdef0123456789",
            subject_id="reader-node",
            scopes=("read:catalog",),
            issued_at_s=issued_at,
            ttl_s=30,
        )
        res_scope = self.verifier.verify(tok, issued_at + 5, "admin:write")
        self.assertFalse(res_scope.ok)
        self.assertEqual(res_scope.reason, "missing_scope")

        # Expired beyond skew_grace_s (expires_at = issued_at + 30; test at expires + 16)
        res_exp = self.verifier.verify(tok, issued_at + 30 + self.skew_grace_s + 1, "read:catalog")
        self.assertFalse(res_exp.ok)
        self.assertEqual(res_exp.reason, "expired")

    def test_deterministic_serialization_and_epoch_isolation(self) -> None:
        shared_tid = "deadbeefcafebabe"
        tok_e12 = self.issuer.issue(
            token_id=shared_tid,
            subject_id="svc-a",
            scopes=("call:rpc",),
            issued_at_s=12 * self.epoch_len_s + 40,
            ttl_s=100,
        )
        tok_e13 = self.issuer.issue(
            token_id=shared_tid,
            subject_id="svc-a",
            scopes=("call:rpc",),
            issued_at_s=13 * self.epoch_len_s + 40,
            ttl_s=100,
        )
        d_e12 = DeltaBloomFilter.for_capacity(epoch_id=12, expected_revocations=50, target_fp=0.01)
        d_e12.add(shared_tid)
        self.store.ingest_delta(d_e12)

        decoded = CapabilityToken.decode(tok_e12.encode())
        self.assertEqual(decoded, tok_e12)
        self.assertEqual(self.verifier.verify(decoded, 12 * self.epoch_len_s + 50, "call:rpc").reason, "revoked_in_bloom")
        self.assertTrue(self.verifier.verify(tok_e13, 13 * self.epoch_len_s + 50, "call:rpc").ok)


if __name__ == "__main__":
    unittest.main()
