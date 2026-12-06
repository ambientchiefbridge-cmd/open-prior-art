# Copyright 2026 ambientchiefbridge-cmd
# Licensed under the Apache License, Version 2.0 (see repository LICENSE).
import unittest

from benchmark import run_benchmark
from router import (
    CapabilityGrant,
    CapabilityPinnedRouter,
    EffectClass,
    MerkleReceiptLog,
    PolicyViolationError,
    ToolSpec,
)


class TestCapabilityPinnedRouter(unittest.TestCase):
    def _build_router(self, budget: float = 5.0) -> tuple[CapabilityPinnedRouter, dict[str, str], dict[str, int]]:
        state = {"repo/a.py": "v1", "repo/b.py": "v1"}
        counts = {"read": 0, "write": 0, "ext": 0}

        def read_fn(args: dict[str, str]) -> str:
            counts["read"] += 1
            return state[args["path"]]

        def write_fn(args: dict[str, str]) -> str:
            counts["write"] += 1
            state[args["path"]] = args["data"]
            return "written"

        def ext_fn(args: dict[str, str]) -> str:
            counts["ext"] += 1
            return f"remote:{args['q']}"

        grants = [
            CapabilityGrant("read_file", frozenset({EffectClass.PURE_LOCAL_READ}), frozenset({"repo"}), max_calls=20, allow_speculative_prefetch=True),
            CapabilityGrant("write_file", frozenset({EffectClass.SIDE_EFFECT}), frozenset({"repo"}), max_calls=10, allow_speculative_prefetch=False),
            CapabilityGrant("web_fetch", frozenset({EffectClass.EXTERNAL_READ}), frozenset({"web"}), max_calls=10, allow_speculative_prefetch=True),
        ]
        router = CapabilityPinnedRouter(grants=grants, prefetch_budget=budget)
        router.register_tool(ToolSpec("read_file", EffectClass.PURE_LOCAL_READ, read_fn, estimated_cost=1.0, ttl_epochs=2))
        router.register_tool(ToolSpec("write_file", EffectClass.SIDE_EFFECT, write_fn, estimated_cost=2.0))
        router.register_tool(ToolSpec("web_fetch", EffectClass.EXTERNAL_READ, ext_fn, estimated_cost=1.0))
        return router, state, counts

    def test_speculative_prefetch_hits_on_commit_without_double_execution(self) -> None:
        router, _, counts = self._build_router()
        self.assertTrue(router.speculative_prefetch("read_file", "repo/a.py", {"path": "repo/a.py"}))
        self.assertEqual(counts["read"], 1)
        val, receipt = router.execute_committed("read_file", "repo/a.py", {"path": "repo/a.py"})
        self.assertEqual(val, "v1")
        self.assertTrue(receipt.served_from_prefetch)
        self.assertEqual(counts["read"], 1)

    def test_blocks_external_egress_during_speculation_even_if_grant_flag_true(self) -> None:
        router, _, counts = self._build_router()
        allowed = router.speculative_prefetch("web_fetch", "web/docs", {"q": "secret"})
        self.assertFalse(allowed)
        self.assertEqual(counts["ext"], 0)
        self.assertEqual(router.metrics.prefetch_blocked_egress, 1)

    def test_side_effect_commit_advances_epoch_and_invalidates_stale_prefetch(self) -> None:
        router, _, counts = self._build_router()
        self.assertTrue(router.speculative_prefetch("read_file", "repo/a.py", {"path": "repo/a.py"}))
        self.assertEqual(counts["read"], 1)
        _, write_rcpt = router.execute_committed("write_file", "repo/a.py", {"path": "repo/a.py", "data": "v2"})
        self.assertEqual(write_rcpt.epoch_before, 0)
        self.assertEqual(write_rcpt.epoch_after, 1)
        self.assertEqual(router.metrics.prefetch_invalidations, 1)
        val, read_rcpt = router.execute_committed("read_file", "repo/a.py", {"path": "repo/a.py"})
        self.assertEqual(val, "v2")
        self.assertFalse(read_rcpt.served_from_prefetch)
        self.assertEqual(counts["read"], 2)

    def test_prefetch_budget_caps_speculative_spending(self) -> None:
        router, _, counts = self._build_router(budget=1.5)
        self.assertTrue(router.speculative_prefetch("read_file", "repo/a.py", {"path": "repo/a.py"}))
        self.assertFalse(router.speculative_prefetch("read_file", "repo/b.py", {"path": "repo/b.py"}))
        self.assertEqual(router.metrics.prefetch_blocked_budget, 1)
        self.assertEqual(counts["read"], 1)

    def test_capability_namespace_and_effect_enforcement(self) -> None:
        router, _, _ = self._build_router()
        with self.assertRaises(PolicyViolationError):
            router.execute_committed("read_file", "etc/passwd", {"path": "etc/passwd"})

    def test_merkle_inclusion_proof_verifies_and_detects_tampering(self) -> None:
        router, _, _ = self._build_router()
        _, r0 = router.execute_committed("read_file", "repo/a.py", {"path": "repo/a.py"})
        _, r1 = router.execute_committed("write_file", "repo/a.py", {"path": "repo/a.py", "data": "v2"})
        _, r2 = router.execute_committed("read_file", "repo/b.py", {"path": "repo/b.py"})
        root_hex = router.log.root().hex()
        for r in (r0, r1, r2):
            proof = router.log.inclusion_proof(r.index)
            self.assertTrue(MerkleReceiptLog.verify_inclusion(r.leaf_sha256, proof, root_hex))
        tampered = "ff" + r1.leaf_sha256[2:]
        self.assertFalse(MerkleReceiptLog.verify_inclusion(tampered, router.log.inclusion_proof(1), root_hex))

    def test_deterministic_benchmark_zero_leaks_and_full_proof_verification(self) -> None:
        res1 = run_benchmark(num_steps=100)
        res2 = run_benchmark(num_steps=100)
        self.assertEqual(res1["merkle_root_sha256"], res2["merkle_root_sha256"])
        self.assertEqual(res1["external_calls_leaked"], 0)
        self.assertEqual(res1["verified_inclusion_proofs"], 100)
        self.assertGreater(res1["prefetch_hits"], 50)


if __name__ == "__main__":
    unittest.main()
