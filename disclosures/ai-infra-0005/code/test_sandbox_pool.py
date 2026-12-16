# Copyright 2026 Open Prior Art Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""Deterministic unit tests for the CAS CoW sandbox snapshot pool."""

from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile
import unittest

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from sandbox_pool import (
    ContentAddressedStore,
    SideEffectPolicy,
    SnapshotSandboxPool,
    _safe_chmod_rw,
    _safe_rmtree,
    build_manifest_from_files,
    run_benchmark_comparison,
)


class TestSandboxPool(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="test_cas_cow_"))
        self.cas = ContentAddressedStore(self.tmp_dir / "cas")
        self.pool = SnapshotSandboxPool(self.tmp_dir / "pool", cas=self.cas, max_warm_slots=4)

    def tearDown(self) -> None:
        self.pool.cleanup_all()
        _safe_rmtree(self.tmp_dir)

    def test_cas_deduplication_and_order_invariant_tree_digest(self) -> None:
        shared_body = b"SHARED = 42\n" * 100
        files_a = {
            "src/alpha.py": shared_body,
            "src/beta.py": shared_body,
            "tests/test_alpha.py": b"assert True\n",
        }
        files_b = {
            "tests/test_alpha.py": b"assert True\n",
            "src/beta.py": shared_body,
            "src/alpha.py": shared_body,
        }
        mf_a, copied_a = build_manifest_from_files(files_a, self.cas)
        mf_b, copied_b = build_manifest_from_files(files_b, self.cas)
        # alpha.py and beta.py share identical content -> stored only once on first ingest
        self.assertEqual(copied_a, len(shared_body) + len(b"assert True\n"))
        self.assertEqual(copied_b, 0)
        self.assertEqual(mf_a.tree_digest, mf_b.tree_digest)

    def test_cow_write_isolates_sibling_sandboxes_and_cas_blobs(self) -> None:
        orig = b"x = 1\n"
        mf, _ = build_manifest_from_files({"src/app.py": orig, "config/env.cfg": b"safe=1\n"}, self.cas)
        lease_1 = self.pool.acquire(mf, patch_bytes=b"p1")
        lease_2 = self.pool.acquire(mf, patch_bytes=b"p2")

        lease_1.cow_write_file("src/app.py", b"x = 999\n")
        self.assertEqual((lease_1.workspace / "src/app.py").read_bytes(), b"x = 999\n")
        # Sibling sandbox and immutable CAS blob must remain unchanged
        self.assertEqual((lease_2.workspace / "src/app.py").read_bytes(), orig)
        self.assertEqual(self.cas.verify_integrity(), [])

        self.pool.audit_and_release(lease_1)
        self.pool.audit_and_release(lease_2)

    def test_undeclared_side_effect_detection_and_tainted_slot_quarantine(self) -> None:
        mf, _ = build_manifest_from_files(
            {"src/app.py": b"x = 1\n", "config/prod.cfg": b"mode=locked\n"},
            self.cas,
        )
        policy = SideEffectPolicy(
            allowed_write_globs=("src/*.py",),
            forbidden_globs=("config/*",),
        )
        lease = self.pool.acquire(mf, patch_bytes=b"rogue")
        ws_path = lease.workspace
        lease.cow_write_file("src/app.py", b"x = 2\n")
        lease.cow_write_file("config/prod.cfg", b"mode=tamper\n")
        receipt = self.pool.audit_and_release(lease, policy=policy)

        self.assertFalse(receipt.audit.policy_passed)
        self.assertIn("config/prod.cfg", receipt.audit.undeclared_writes)
        self.assertEqual(self.pool.slots_quarantined, 1)
        self.assertEqual(self.pool.slots_recycled, 0)
        self.assertFalse(ws_path.exists())

    def test_same_size_byte_mutation_and_cas_integrity_verification(self) -> None:
        # Same-length byte flip + tampered CAS hardlink check
        mf, _ = build_manifest_from_files(
            {"src/app.py": b"VAL = 100\n", "config/lock.txt": b"PASS=001\n"},
            self.cas,
        )
        policy = SideEffectPolicy(allowed_write_globs=("src/*.py",))
        lease = self.pool.acquire(mf, patch_bytes=b"samesize")
        # Same byte length (9 bytes -> 9 bytes) must still be flagged by SHA-256 content diff
        lease.cow_write_file("src/app.py", b"VAL = 101\n"[:10])
        lease.cow_write_file("config/lock.txt", b"PASS=002\n")
        receipt = self.pool.audit_and_release(lease, policy=policy, force_full_rehash=True)
        self.assertIn("src/app.py", receipt.audit.modified_files)
        self.assertIn("config/lock.txt", receipt.audit.undeclared_writes)

        # Now simulate hardlink bypass tampering directly inside CAS blob
        lease2 = self.pool.acquire(mf, patch_bytes=b"bypass")
        cfg_file = lease2.workspace / "config/lock.txt"
        _safe_chmod_rw(cfg_file)
        cfg_file.write_bytes(b"PASS=999\n")  # Directly mutates shared hardlinked inode if nlink > 1
        receipt2 = self.pool.audit_and_release(lease2, policy=policy, verify_cas=True, force_full_rehash=True)
        # Whether link was shared or copied, integrity/policy gates reject unsafe state
        self.assertFalse(receipt2.audit.policy_passed and receipt2.audit.cas_integrity_ok)

    def test_warm_pool_surgical_reset_prevents_cross_run_leakage(self) -> None:
        mf, _ = build_manifest_from_files(
            {"src/app.py": b"x = 1\n", "tests/test_app.py": b"ok = True\n"},
            self.cas,
        )
        lease1 = self.pool.acquire(mf, patch_bytes=b"run1")
        lease1.cow_write_file("src/app.py", b"x = 55\n")
        lease1.cow_write_file("tests/extra_tmp.py", b"tmp = 1\n")
        rec1 = self.pool.audit_and_release(lease1)
        self.assertTrue(rec1.audit.policy_passed)
        self.assertEqual(self.pool.slots_recycled, 1)

        lease2 = self.pool.acquire(mf, patch_bytes=b"run2")
        self.assertTrue(lease2.warm_hit)
        self.assertEqual((lease2.workspace / "src/app.py").read_bytes(), b"x = 1\n")
        self.assertFalse((lease2.workspace / "tests/extra_tmp.py").exists())
        self.pool.audit_and_release(lease2)

    def test_deterministic_replay_produces_identical_receipt_sha256(self) -> None:
        mf, _ = build_manifest_from_files({"src/calc.py": b"y = 3\n", "tests/t.py": b"t = 1\n"}, self.cas)
        lease_a = self.pool.acquire(mf, patch_bytes=b"patch_xyz")
        lease_a.cow_write_file("src/calc.py", b"y = 9\n")
        rec_a = self.pool.audit_and_release(lease_a)

        lease_b = self.pool.acquire(mf, patch_bytes=b"patch_xyz")
        lease_b.cow_write_file("src/calc.py", b"y = 9\n")
        rec_b = self.pool.audit_and_release(lease_b)

        self.assertEqual(rec_a.snapshot_key, rec_b.snapshot_key)
        self.assertEqual(rec_a.post_tree_digest, rec_b.post_tree_digest)
        self.assertEqual(rec_a.receipt_sha256, rec_b.receipt_sha256)

    def test_cow_pool_reduces_copied_bytes_vs_cold_full_copy(self) -> None:
        bench_dir = self.tmp_dir / "bench"
        bench_dir.mkdir(parents=True, exist_ok=True)
        stats = run_benchmark_comparison(bench_dir, n_runs=24)
        cold, shared, proposed = stats
        self.assertEqual(proposed.leaked_state_runs, 0)
        self.assertEqual(proposed.undeclared_detected, proposed.undeclared_injected)
        self.assertTrue(proposed.cas_integrity_ok)
        self.assertGreater(proposed.io_reduction_pct, 75.0)
        self.assertGreater(proposed.speedup_vs_cold, 1.0)
        self.assertLess(proposed.bytes_copied_kb, cold.bytes_copied_kb)
        self.assertGreater(shared.leaked_state_runs, 0)


if __name__ == "__main__":
    unittest.main()
