# Copyright 2026 ambientchiefbridge-cmd
# Licensed under the Apache License, Version 2.0 (see repository LICENSE).
"""Deterministic unit tests for Dual-Anchor Append-Only MMR Transparency Log."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import hmac
import unittest

import benchmark
from mmr_log import (
    AnchoredCheckpoint,
    Checkpoint,
    DeterministicTSA,
    MerkleMountainRange,
    SplitViewMonitor,
    TransparencyLogOperator,
    _canonical_json_bytes,
    inspect_detached_tsr,
    mmr_node_count,
)


class TestDualAnchorMMRLog(unittest.TestCase):
    def setUp(self) -> None:
        self.op_secret = b"unit-test-operator-secret-v1"
        self.tsa_secret = b"unit-test-tsa-secret-v1"
        self.tsa = DeterministicTSA("https://tsa.example.invalid/tsr", self.tsa_secret)
        self.base_time = datetime(2026, 12, 6, 8, 0, 0, tzinfo=timezone.utc)

    def _build_mmr(self, count: int) -> tuple[MerkleMountainRange, list[bytes]]:
        mmr = MerkleMountainRange()
        payloads = [f"entry-{i:04d}".encode("utf-8") for i in range(count)]
        for p in payloads:
            mmr.append(p)
        return mmr, payloads

    def test_node_count_identity_and_deterministic_roots(self) -> None:
        observed_roots: dict[int, str] = {}
        mmr = MerkleMountainRange()
        self.assertEqual(mmr.node_count, 0)
        observed_roots[0] = mmr.root_hex()
        for n in range(1, 33):
            mmr.append(f"item-{n - 1}".encode("utf-8"))
            self.assertEqual(mmr.node_count, mmr_node_count(n))
            observed_roots[n] = mmr.root_hex()
        # Historical root queries match incremental roots exactly
        for n in (0, 1, 2, 3, 5, 7, 8, 15, 16, 31, 32):
            self.assertEqual(mmr.root_hex(n), observed_roots[n])
        self.assertEqual(
            observed_roots[0],
            hashlib.sha256(b"OPA_MMR_EMPTY_V1").hexdigest(),
        )

    def test_inclusion_proof_exhaustive_and_tamper_rejection(self) -> None:
        for size in (1, 2, 3, 5, 7, 8, 13, 32):
            mmr, payloads = self._build_mmr(size)
            root_hex = mmr.root_hex()
            for idx in range(size):
                proof = mmr.inclusion_proof(idx)
                self.assertTrue(MerkleMountainRange.verify_inclusion(payloads[idx], proof, root_hex))
                # Tamper payload by 1 byte
                bad_payload = payloads[idx] + b"!"
                self.assertFalse(MerkleMountainRange.verify_inclusion(bad_payload, proof, root_hex))
                # Tamper sibling or peak if present
                if proof.siblings_hex:
                    tampered_sibs = (
                        f"{int(proof.siblings_hex[0], 16) ^ 1:064x}",
                        *proof.siblings_hex[1:],
                    )
                    bad_proof = type(proof)(
                        leaf_index=proof.leaf_index,
                        tree_size=proof.tree_size,
                        leaf_digest_hex=proof.leaf_digest_hex,
                        siblings_hex=tampered_sibs,
                        peaks_left_hex=proof.peaks_left_hex,
                        peaks_right_hex=proof.peaks_right_hex,
                    )
                    self.assertFalse(MerkleMountainRange.verify_inclusion(payloads[idx], bad_proof, root_hex))

    def test_consistency_proof_exhaustive_and_rewrite_rejection(self) -> None:
        mmr, payloads = self._build_mmr(32)
        for old_size in range(1, 33):
            old_root = mmr.root_hex(old_size)
            for new_size in range(old_size, 33):
                new_root = mmr.root_hex(new_size)
                cproof = mmr.consistency_proof(old_size, new_size)
                self.assertTrue(
                    MerkleMountainRange.verify_consistency(old_size, new_size, old_root, new_root, cproof)
                )
        # Rewriting historical leaf 2 invalidates consistency proof from 10 -> 20
        rewritten = MerkleMountainRange()
        for idx, p in enumerate(payloads[:20]):
            rewritten.append(b"rewritten" if idx == 2 else p)
        bad_proof = rewritten.consistency_proof(10, 20)
        self.assertFalse(
            MerkleMountainRange.verify_consistency(
                10, 20, mmr.root_hex(10), rewritten.root_hex(20), bad_proof
            )
        )

    def test_rfc3161_der_roundtrip_and_negative_checks(self) -> None:
        digest = hashlib.sha256(b"checkpoint-commitment-v1").digest()
        nonce = 0x123456789ABCDEF
        tsr = self.tsa.stamp(digest, nonce=nonce, gen_time_utc=self.base_time)
        self.assertGreaterEqual(len(tsr), 256)
        ok_res = inspect_detached_tsr(tsr, digest, nonce, tsa_secret=self.tsa_secret)
        self.assertTrue(ok_res.valid)
        self.assertEqual(ok_res.pki_status, 0)
        self.assertEqual(ok_res.gen_time_epoch_s, int(self.base_time.timestamp()))

        # Wrong digest, wrong nonce, rejected PKIStatus=2, forged TSA key
        wrong_digest = hashlib.sha256(b"other").digest()
        self.assertFalse(inspect_detached_tsr(tsr, wrong_digest, nonce, self.tsa_secret).valid)
        self.assertFalse(inspect_detached_tsr(tsr, digest, nonce + 1, self.tsa_secret).valid)
        self.assertFalse(inspect_detached_tsr(tsr, digest, nonce, b"wrong-tsa-key").valid)
        rejected_tsr = self.tsa.stamp(digest, nonce=nonce, gen_time_utc=self.base_time, pki_status=2)
        rej_res = inspect_detached_tsr(rejected_tsr, digest, nonce, self.tsa_secret)
        self.assertFalse(rej_res.valid)
        self.assertEqual(rej_res.pki_status, 2)

    def test_split_view_monitor_catches_same_size_fork_with_stolen_operator_key(self) -> None:
        op = TransparencyLogOperator("test-log", self.op_secret, self.tsa)
        mon = SplitViewMonitor("test-log", self.op_secret, self.tsa_secret)
        for i in range(16):
            op.append(f"real-{i}".encode("utf-8"))
        a1 = op.issue_anchored_checkpoint(self.base_time, nonce=0xAA01)
        self.assertTrue(mon.observe(a1).accepted)

        # Attacker uses stolen op_secret to sign an alternate 16-leaf tree and stamps it
        evil = TransparencyLogOperator("test-log", self.op_secret, self.tsa)
        for i in range(16):
            evil.append(f"evil-{i}".encode("utf-8"))
        a_fork = evil.issue_anchored_checkpoint(self.base_time + timedelta(seconds=10), nonce=0xAA02)
        res = mon.observe(a_fork)
        self.assertFalse(res.accepted)
        self.assertIsNotNone(res.violation)
        assert res.violation is not None
        self.assertEqual(res.violation.kind, "SAME_SIZE_FORK")
        self.assertEqual(res.violation.conflicting_tree_sizes, (16, 16))

    def test_split_view_monitor_catches_inconsistent_extension_and_monotonicity(self) -> None:
        op = TransparencyLogOperator("test-log", self.op_secret, self.tsa)
        mon = SplitViewMonitor("test-log", self.op_secret, self.tsa_secret)
        for i in range(8):
            op.append(f"rec-{i}".encode("utf-8"))
        a1 = op.issue_anchored_checkpoint(self.base_time + timedelta(minutes=5), nonce=0xBB01)
        self.assertTrue(mon.observe(a1).accepted)

        # Timestamp regression even with larger size
        for i in range(8, 12):
            op.append(f"rec-{i}".encode("utf-8"))
        a_backdate = op.issue_anchored_checkpoint(self.base_time, nonce=0xBB02)
        cons = op.mmr.consistency_proof(8, 12)
        res_back = mon.observe(a_backdate, consistency_proof=cons)
        self.assertFalse(res_back.accepted)
        assert res_back.violation is not None
        self.assertEqual(res_back.violation.kind, "MONOTONICITY_VIOLATION")

        # Rewrite earlier leaf in an extension from 8 -> 12
        evil = TransparencyLogOperator("test-log", self.op_secret, self.tsa)
        evil.epoch = op.epoch + 1
        for i in range(12):
            evil.append(b"tampered-leaf-0" if i == 0 else f"rec-{i}".encode("utf-8"))
        ts = self.base_time + timedelta(minutes=10)
        body = {
            "log_id": "test-log",
            "epoch": 10,
            "tree_size": 12,
            "mmr_root_hex": evil.mmr.root_hex(),
            "issued_at_utc": ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        sig = hmac.new(self.op_secret, b"OPA_CKPT_OP_V1|" + _canonical_json_bytes(body), hashlib.sha256).hexdigest()
        ckpt = Checkpoint(**body, operator_sig_hex=sig)
        tsr = self.tsa.stamp(ckpt.checkpoint_digest(), nonce=0xBB03, gen_time_utc=ts)
        res_ext = mon.observe(
            AnchoredCheckpoint(ckpt, self.tsa.tsa_url, "bb03", tsr),
            consistency_proof=evil.mmr.consistency_proof(8, 12),
        )
        self.assertFalse(res_ext.accepted)
        assert res_ext.violation is not None
        self.assertEqual(res_ext.violation.kind, "INCONSISTENT_EXTENSION")

    def test_deterministic_benchmark_reproducibility(self) -> None:
        r1 = benchmark.run_benchmark(num_entries=512)
        r2 = benchmark.run_benchmark(num_entries=512)
        self.assertEqual(r1["final_mmr_root_sha256"], r2["final_mmr_root_sha256"])
        self.assertEqual(r1["final_checkpoint_digest_sha256"], r2["final_checkpoint_digest_sha256"])
        self.assertEqual(r1["sampled_inclusion_verified"], "256/256")
        self.assertEqual(r1["adversarial_attacks_detected"], "4/4")


if __name__ == "__main__":
    unittest.main()
