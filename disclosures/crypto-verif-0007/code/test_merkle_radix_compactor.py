# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Open Prior Art Archive (ambientchiefbridge-cmd)
"""Deterministic unit tests for prefix-preserving Merkle-Radix compaction."""
from __future__ import annotations

from dataclasses import replace
import random
import unittest

from merkle_radix_compactor import (
    EMPTY_HASH,
    DirtyResolution,
    FrontierNode,
    KVEntry,
    build_merkle_radix_tree,
    compact_full_rebuild,
    compact_with_stitch_proof,
    decode_order_preserving_key,
    encode_order_preserving_key,
    generate_range_proof,
    verify_compaction_stitch_proof,
    verify_range_proof,
)


def _tamper_first_stitched(node: FrontierNode) -> tuple[FrontierNode, bool]:
    if node.kind == "stitched":
        return replace(node, digest=b"\xAA" * 32), True
    if node.kind == "internal" and node.left is not None and node.right is not None:
        nl, done = _tamper_first_stitched(node.left)
        if done:
            return replace(node, left=nl), True
        nr, done = _tamper_first_stitched(node.right)
        if done:
            return replace(node, right=nr), True
    return node, False


def _drop_first_leaf_in_frontier(node: FrontierNode) -> tuple[FrontierNode, bool]:
    if node.kind == "internal" and node.left is not None and node.right is not None:
        if node.left.kind == "leaf":
            return node.right, True
        nl, done = _drop_first_leaf_in_frontier(node.left)
        if done:
            return replace(node, left=nl), True
        nr, done = _drop_first_leaf_in_frontier(node.right)
        if done:
            return replace(node, right=nr), True
    return node, False


class TestMerkleRadixCompactor(unittest.TestCase):
    def test_order_preserving_encoding_and_canonical_determinism(self) -> None:
        raw_keys = [b"", b"\x00", b"\x00\x00", b"\x00\x01", b"a", b"a\x00", b"a\x00b", b"ab", b"b"]
        encoded = [encode_order_preserving_key(k) for k in raw_keys]
        self.assertEqual(encoded, sorted(encoded))
        for raw, enc in zip(raw_keys, encoded):
            self.assertEqual(decode_order_preserving_key(enc), raw)
        for i in range(len(encoded)):
            for j in range(len(encoded)):
                if i != j:
                    self.assertFalse(encoded[i].startswith(encoded[j]))

        entries = [KVEntry(key=k, seq=1, value=f"v{idx}".encode()) for idx, k in enumerate(raw_keys)]
        t1 = build_merkle_radix_tree(entries)
        rng = random.Random(42)
        shuffled = list(entries)
        rng.shuffle(shuffled)
        t2 = build_merkle_radix_tree(shuffled)
        self.assertEqual(t1.root_hash, t2.root_hash)
        self.assertEqual(t1.count, len(raw_keys))

    def test_compaction_seq_resolution_and_tombstone_policy(self) -> None:
        base = build_merkle_radix_tree([
            KVEntry(b"k1", 10, b"old1"),
            KVEntry(b"k2", 10, b"old2"),
            KVEntry(b"k3", 10, b"", is_tombstone=True),
            KVEntry(b"k4", 30, b"newer_in_base"),
        ])
        delta = build_merkle_radix_tree([
            KVEntry(b"k1", 20, b"new1"),
            KVEntry(b"k2", 20, b"", is_tombstone=True),
            KVEntry(b"k4", 15, b"stale_in_delta"),
            KVEntry(b"k5", 20, b"added5"),
        ])

        keep_tree, keep_proof = compact_with_stitch_proof(base, delta, drop_tombstones=False, compaction_epoch=1)
        keep_full = compact_full_rebuild(base, delta, drop_tombstones=False)
        self.assertEqual(keep_tree.root_hash, keep_full.root_hash)
        self.assertEqual(keep_tree.count, 5)
        self.assertEqual(keep_tree.tombstone_count, 2)
        self.assertEqual(keep_tree.get(b"k1").value, b"new1")
        self.assertTrue(keep_tree.get(b"k2").is_tombstone)
        self.assertEqual(keep_tree.get(b"k4").value, b"newer_in_base")
        self.assertTrue(
            verify_compaction_stitch_proof(keep_proof, base.root_hash, delta.root_hash, keep_tree.root_hash).ok
        )

        drop_tree, drop_proof = compact_with_stitch_proof(base, delta, drop_tombstones=True, compaction_epoch=2)
        drop_full = compact_full_rebuild(base, delta, drop_tombstones=True)
        self.assertEqual(drop_tree.root_hash, drop_full.root_hash)
        self.assertEqual(drop_tree.count, 3)
        self.assertEqual(drop_tree.tombstone_count, 0)
        self.assertIsNone(drop_tree.get(b"k2"))
        self.assertIsNone(drop_tree.get(b"k3"))
        self.assertTrue(
            verify_compaction_stitch_proof(drop_proof, base.root_hash, delta.root_hash, drop_tree.root_hash).ok
        )

    def test_bounded_stitch_proof_verification_and_subtree_reuse(self) -> None:
        base_entries = [KVEntry(f"key/{i:05d}".encode(), 1, f"val-{i}".encode()) for i in range(512)]
        delta_entries = [KVEntry(f"key/{200 + i:05d}".encode(), 2, f"upd-{i}".encode()) for i in range(8)]
        base = build_merkle_radix_tree(base_entries)
        delta = build_merkle_radix_tree(delta_entries)
        full_out = compact_full_rebuild(base, delta)
        stitch_out, proof = compact_with_stitch_proof(base, delta, compaction_epoch=7)

        self.assertEqual(stitch_out.root_hash, full_out.root_hash)
        self.assertGreater(stitch_out.reused_subtrees, 0)
        self.assertGreater(stitch_out.reused_leaves, 480)
        self.assertLess(stitch_out.hashes_computed, full_out.hashes_computed // 5)

        res = verify_compaction_stitch_proof(proof, base.root_hash, delta.root_hash, stitch_out.root_hash)
        self.assertTrue(res.ok)
        self.assertEqual(res.verified_dirty_keys, 8)
        self.assertGreater(res.verified_stitched_leaves, 480)

    def test_tamper_detection_drops_mutations_and_seq_rollback(self) -> None:
        base = build_merkle_radix_tree([KVEntry(f"row/{i:03d}".encode(), 10, f"b{i}".encode()) for i in range(64)])
        delta = build_merkle_radix_tree([KVEntry(b"row/020", 20, b"d20"), KVEntry(b"row/021", 5, b"stale21")])
        out_tree, proof = compact_with_stitch_proof(base, delta, drop_tombstones=False)

        # 1. Drop one dirty key resolution.
        dropped = replace(proof, dirty_resolutions=proof.dirty_resolutions[:-1])
        self.assertFalse(verify_compaction_stitch_proof(dropped, base.root_hash, delta.root_hash, out_tree.root_hash).ok)

        # 2. Roll back row/020 to stale base entry despite higher delta seq.
        bad_dirty = [
            DirtyResolution(d.key, base.get(d.key)) if d.key == b"row/020" else d
            for d in proof.dirty_resolutions
        ]
        rolled_back = replace(proof, dirty_resolutions=tuple(bad_dirty))
        res_rb = verify_compaction_stitch_proof(rolled_back, base.root_hash, delta.root_hash, out_tree.root_hash)
        self.assertFalse(res_rb.ok)
        self.assertEqual(res_rb.reason, "seq_or_value_resolution_mismatch")

        # 3. Mutate output value.
        mutated_dirty = list(proof.dirty_resolutions)
        first_out = mutated_dirty[0].out_entry
        assert first_out is not None
        mutated_dirty[0] = DirtyResolution(mutated_dirty[0].key, replace(first_out, value=b"forged"))
        mutated = replace(proof, dirty_resolutions=tuple(mutated_dirty))
        self.assertFalse(verify_compaction_stitch_proof(mutated, base.root_hash, delta.root_hash, out_tree.root_hash).ok)

        # 4. Forge stitched subtree hash inside base frontier.
        bad_front, did_tamper = _tamper_first_stitched(proof.base_frontier)
        self.assertTrue(did_tamper)
        forged_st = replace(proof, base_frontier=bad_front)
        self.assertFalse(verify_compaction_stitch_proof(forged_st, base.root_hash, delta.root_hash, out_tree.root_hash).ok)

        # 5. Drop a leaf directly from delta frontier.
        bad_delta_f, did_drop = _drop_first_leaf_in_frontier(proof.delta_frontier)
        self.assertTrue(did_drop)
        dropped_df = replace(proof, delta_frontier=bad_delta_f)
        self.assertFalse(verify_compaction_stitch_proof(dropped_df, base.root_hash, delta.root_hash, out_tree.root_hash).ok)

        # 6. Claim drop_tombstones=True while keeping a stitched tombstone.
        base_t = build_merkle_radix_tree([
            KVEntry(f"row/{i:03d}".encode(), 1, b"" if i == 5 else b"ok", is_tombstone=(i == 5))
            for i in range(64)
        ])
        delta_t = build_merkle_radix_tree([KVEntry(b"row/050", 2, b"new")])
        out_t, proof_t = compact_with_stitch_proof(base_t, delta_t, drop_tombstones=False)
        lied_drop = replace(proof_t, drop_tombstones=True)
        res_lie = verify_compaction_stitch_proof(lied_drop, base_t.root_hash, delta_t.root_hash, out_t.root_hash)
        self.assertFalse(res_lie.ok)

    def test_range_proof_completeness_and_omission_rejection(self) -> None:
        tree = build_merkle_radix_tree([KVEntry(f"item/{i * 2:04d}".encode(), 1, f"v{i}".encode()) for i in range(100)])

        rp = generate_range_proof(tree, b"item/0020", b"item/0040")
        ok, msg, got = verify_range_proof(rp, tree.root_hash, b"item/0020", b"item/0040")
        self.assertTrue(ok, msg)
        self.assertEqual([e.key for e in got], [f"item/{i:04d}".encode() for i in range(20, 42, 2)])

        rp_empty = generate_range_proof(tree, b"item/0021", b"item/0021")
        ok_e, msg_e, got_e = verify_range_proof(rp_empty, tree.root_hash, b"item/0021", b"item/0021")
        self.assertTrue(ok_e, msg_e)
        self.assertEqual(got_e, [])

        bad_rp = FrontierNode(kind="stitched", split_bit=-1, digest=b"\x01" * 32, count=1, min_key=b"item/0020", max_key=b"item/0020")
        ok_bad, _, _ = verify_range_proof(bad_rp, tree.root_hash, b"item/0020", b"item/0040")
        self.assertFalse(ok_bad)

        ok_wrong, _, _ = verify_range_proof(rp, b"\x00" * 32, b"item/0020", b"item/0040")
        self.assertFalse(ok_wrong)

    def test_chained_multilevel_compaction_equivalence(self) -> None:
        l2 = build_merkle_radix_tree([KVEntry(f"k/{i:04d}".encode(), 1, b"l2") for i in range(128)])
        l1 = build_merkle_radix_tree([KVEntry(f"k/{i:04d}".encode(), 2, b"l1") for i in range(20, 36)])
        l0 = build_merkle_radix_tree([KVEntry(f"k/{i:04d}".encode(), 3, b"l0") for i in range(28, 44)])

        m1, p1 = compact_with_stitch_proof(l2, l1, drop_tombstones=False, compaction_epoch=1)
        m2, p2 = compact_with_stitch_proof(m1, l0, drop_tombstones=True, compaction_epoch=2)
        self.assertTrue(verify_compaction_stitch_proof(p1, l2.root_hash, l1.root_hash, m1.root_hash).ok)
        self.assertTrue(verify_compaction_stitch_proof(p2, m1.root_hash, l0.root_hash, m2.root_hash).ok)

        ref = compact_full_rebuild(compact_full_rebuild(l2, l1, False), l0, True)
        self.assertEqual(m2.root_hash, ref.root_hash)
        rp = generate_range_proof(m2, b"k/0015", b"k/0050")
        ok_rp, _, entries = verify_range_proof(rp, m2.root_hash, b"k/0015", b"k/0050")
        self.assertTrue(ok_rp)
        self.assertEqual(entries, [e for e in ref.to_entries() if b"k/0015" <= e.key <= b"k/0050"])

    def test_edge_cases_empty_and_full_overlap(self) -> None:
        empty = build_merkle_radix_tree([])
        self.assertEqual(empty.root_hash, EMPTY_HASH)

        out_ee, p_ee = compact_with_stitch_proof(empty, empty, drop_tombstones=True)
        self.assertEqual(out_ee.root_hash, EMPTY_HASH)
        self.assertTrue(verify_compaction_stitch_proof(p_ee, EMPTY_HASH, EMPTY_HASH, EMPTY_HASH).ok)

        one = build_merkle_radix_tree([KVEntry(b"solo", 1, b"val")])
        out_oe, p_oe = compact_with_stitch_proof(one, empty)
        self.assertEqual(out_oe.root_hash, one.root_hash)
        self.assertTrue(verify_compaction_stitch_proof(p_oe, one.root_hash, EMPTY_HASH, out_oe.root_hash).ok)

        all_live = build_merkle_radix_tree([KVEntry(f"x{i}".encode(), 1, b"a") for i in range(16)])
        all_del = build_merkle_radix_tree([KVEntry(f"x{i}".encode(), 2, b"", is_tombstone=True) for i in range(16)])
        out_fd, p_fd = compact_with_stitch_proof(all_live, all_del, drop_tombstones=True)
        self.assertEqual(out_fd.root_hash, EMPTY_HASH)
        self.assertEqual(out_fd.count, 0)
        self.assertTrue(verify_compaction_stitch_proof(p_fd, all_live.root_hash, all_del.root_hash, EMPTY_HASH).ok)


if __name__ == "__main__":
    unittest.main()
