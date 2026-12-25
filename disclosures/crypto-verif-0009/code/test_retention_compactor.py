# Copyright 2026 ambientchiefbridge-cmd (Open Prior Art Archive)
# SPDX-License-Identifier: Apache-2.0
"""Deterministic unit tests for verifiable audit-log retention compaction."""
from __future__ import annotations

from dataclasses import replace
import unittest

from retention_compactor import (
    RetentionAuditLog,
    compute_rfc6962_root,
    verify_erasure_proof,
    verify_inclusion_proof,
)


MASTER = bytes.fromhex("aa" * 32)
SIGNING = bytes.fromhex("bb" * 32)


class TestRetentionCompactor(unittest.TestCase):
    def test_append_decrypt_checkpoint_and_inclusion_roundtrip(self) -> None:
        log = RetentionAuditLog(MASTER, SIGNING)
        leaves = []
        for i in range(19):
            rec = log.append(f"event-{i}".encode("ascii"), record_type="config_update", ttl_epochs=4)
            leaves.append(rec.leaf_hash)
            self.assertEqual(log.read_payload(rec.index), f"event-{i}".encode("ascii"))
        cp = log.seal_epoch()
        self.assertEqual(cp.merkle_root, compute_rfc6962_root(leaves).hex())
        for i in range(19):
            p = log.prove_inclusion(i, at_tree_size=cp.tree_size)
            self.assertTrue(verify_inclusion_proof(p, cp.merkle_root))
            self.assertLessEqual(len(p.steps), 5)

    def test_epoch_erasure_preserves_roots_and_shreds_keys(self) -> None:
        log = RetentionAuditLog(MASTER, SIGNING)
        historical = []
        for ep in range(4):
            for j in range(16):
                ttl = 2 if ep < 2 else 6
                log.append(f"ep={ep};j={j}".encode("ascii"), ttl_epochs=ttl)
            historical.append(log.seal_epoch())

        root_before = historical[-1].merkle_root
        receipt = log.compact_expired(as_of_epoch=4)
        self.assertIsNotNone(receipt)
        assert receipt is not None
        self.assertEqual(receipt.shredded_epochs, (0, 1))
        self.assertEqual(len(receipt.folded_ranges), 2)
        cp_after = log.seal_epoch()

        # Root invariance (current and all historical checkpoints)
        self.assertEqual(cp_after.merkle_root, root_before)
        for cp in historical:
            self.assertEqual(log.merkle_root(at_tree_size=cp.tree_size).hex(), cp.merkle_root)

        # Erased entries cannot be decrypted
        with self.assertRaises(KeyError):
            log.read_payload(0)
        self.assertEqual(log.read_payload(32), b"ep=2;j=0")

        # Surviving entries verify against both current and historical roots
        for idx in range(32, 64):
            p = log.prove_inclusion(idx, at_tree_size=cp_after.tree_size)
            self.assertTrue(verify_inclusion_proof(p, cp_after.merkle_root))

        # Folded subtree erasure proofs verify cleanly
        for idx in (0, 15, 16, 31):
            ep_proof = log.prove_erasure(idx, checkpoint=cp_after)
            self.assertEqual(ep_proof.mode, "folded_subtree")
            self.assertTrue(ep_proof.epoch_key_shredded)
            ok, msg = verify_erasure_proof(ep_proof, cp_after, SIGNING)
            self.assertTrue(ok, msg)

    def test_mixed_ttl_tombstones_fold_once_remaining_entries_expire(self) -> None:
        log = RetentionAuditLog(MASTER, SIGNING)
        for j in range(8):
            ttl = 1 if j < 5 else 3
            log.append(f"mixed-{j}".encode("ascii"), ttl_epochs=ttl)
        log.seal_epoch()  # epoch 0 -> 1
        r1 = log.compact_expired(as_of_epoch=1)
        assert r1 is not None
        cp1 = log.seal_epoch()  # epoch 1 -> 2
        # Indices 0..3 fold to [0, 4); index 4 stays an individual tombstone because 5 is live
        self.assertEqual(r1.folded_ranges, ((0, 4),))
        self.assertEqual(r1.erased_leaf_indices, (4,))

        ep_p4 = log.prove_erasure(4, checkpoint=cp1)
        self.assertEqual(ep_p4.mode, "tombstone")
        ok, msg = verify_erasure_proof(ep_p4, cp1, SIGNING)
        self.assertTrue(ok, msg)

        # Advance to epoch 3 so 5,6,7 expire; entire [0, 8) folds into one anchor inside boundary 8
        log.seal_epoch()  # epoch 2 -> 3
        r2 = log.compact_expired(as_of_epoch=3)
        assert r2 is not None
        cp2 = log.seal_epoch()
        self.assertEqual(r2.folded_ranges, ((0, 8),))
        self.assertEqual(cp2.merkle_root, cp1.merkle_root)
        ep_p6 = log.prove_erasure(6, checkpoint=cp2)
        self.assertEqual(ep_p6.mode, "folded_subtree")
        ok, msg = verify_erasure_proof(ep_p6, cp2, SIGNING)
        self.assertTrue(ok, msg)

    def test_tamper_premature_erasure_and_salted_commit_uniqueness(self) -> None:
        log = RetentionAuditLog(MASTER, SIGNING)
        r_a = log.append(b"identical-event-payload", ttl_epochs=1)
        r_b = log.append(b"identical-event-payload", ttl_epochs=3)
        self.assertNotEqual(r_a.salt, r_b.salt)
        self.assertNotEqual(r_a.payload_commit, r_b.payload_commit)
        self.assertNotEqual(r_a.leaf_hash, r_b.leaf_hash)

        log.seal_epoch()
        log.compact_expired(as_of_epoch=1)
        cp = log.seal_epoch()

        # Tampered sibling hash in inclusion proof rejected
        inc = log.prove_inclusion(1, at_tree_size=cp.tree_size)
        bad_side, bad_hex = inc.steps[0]
        flipped = ("00" if bad_hex[:2] != "00" else "ff") + bad_hex[2:]
        bad_inc = replace(inc, steps=((bad_side, flipped),) + inc.steps[1:])
        self.assertFalse(verify_inclusion_proof(bad_inc, cp.merkle_root))

        # Tampered erasure proof (premature erasure claim) rejected
        ep_p = log.prove_erasure(0, checkpoint=cp)
        ok, _ = verify_erasure_proof(ep_p, cp, SIGNING)
        self.assertTrue(ok)
        premature = replace(ep_p, erased_at_epoch=0)
        ok_bad, _ = verify_erasure_proof(premature, cp, SIGNING)
        self.assertFalse(ok_bad)

        # Wrong verification MAC key rejected
        ok_key, _ = verify_erasure_proof(ep_p, cp, bytes.fromhex("cc" * 32))
        self.assertFalse(ok_key)

    def test_storage_reduction_exceeds_sixty_percent(self) -> None:
        log = RetentionAuditLog(MASTER, SIGNING)
        for ep in range(8):
            for j in range(64):
                ttl = (6 - ep) if ep < 6 else 10
                log.append(b"x" * 768, ttl_epochs=max(1, ttl))
            log.seal_epoch()
        pre = log.storage_breakdown()["total_bytes"]
        log.compact_expired(as_of_epoch=8)
        post = log.storage_breakdown()
        self.assertLess(post["total_bytes"], pre * 0.35)
        self.assertEqual(post["tombstone_count"], 0)
        self.assertEqual(post["anchor_count"], 6)
        self.assertEqual(post["active_epoch_keys"], 2)

    def test_single_entry_edge_case_and_input_validation(self) -> None:
        with self.assertRaises(ValueError):
            RetentionAuditLog(b"short", SIGNING)
        with self.assertRaises(ValueError):
            RetentionAuditLog(MASTER, b"short")
        with self.assertRaises(ValueError):
            RetentionAuditLog(MASTER, SIGNING, start_epoch=-1)

        log = RetentionAuditLog(MASTER, SIGNING)
        with self.assertRaises(ValueError):
            log.append(b"abc", ttl_epochs=0)
        rec = log.append(b"solo", ttl_epochs=1)
        cp = log.seal_epoch()
        p = log.prove_inclusion(0, at_tree_size=cp.tree_size)
        self.assertEqual(p.steps, ())
        self.assertTrue(verify_inclusion_proof(p, cp.merkle_root))
        log.compact_expired(as_of_epoch=1)
        cp2 = log.seal_epoch()
        ep_p = log.prove_erasure(rec.index, checkpoint=cp2)
        self.assertEqual(ep_p.mode, "tombstone")
        ok, msg = verify_erasure_proof(ep_p, cp2, SIGNING)
        self.assertTrue(ok, msg)
        with self.assertRaises(ValueError):
            log.compact_expired(as_of_epoch=0)


if __name__ == "__main__":
    unittest.main()
