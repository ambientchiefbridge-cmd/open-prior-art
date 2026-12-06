# Copyright 2026 ambientchiefbridge-cmd
# Licensed under the Apache License, Version 2.0 (see repository LICENSE).
"""Reproducible synthetic workload benchmark for CapabilityPinnedRouter."""
from __future__ import annotations

import json
import time

from router import (
    CapabilityGrant,
    CapabilityPinnedRouter,
    EffectClass,
    MerkleReceiptLog,
    ToolSpec,
)


def run_benchmark(num_steps: int = 200) -> dict[str, object]:
    store = {f"doc/{i}": f"content_v0_{i}" for i in range(40)}
    external_calls = 0

    def local_read(args: dict[str, object]) -> str:
        return store[str(args["key"])]

    def local_write(args: dict[str, object]) -> str:
        k = str(args["key"])
        v = str(args["val"])
        store[k] = v
        return f"ok:{k}"

    def external_search(args: dict[str, object]) -> str:
        nonlocal external_calls
        external_calls += 1
        return f"ext:{args['q']}"

    grants = [
        CapabilityGrant("local_read", frozenset({EffectClass.PURE_LOCAL_READ}), frozenset({"doc"}), max_calls=500, allow_speculative_prefetch=True),
        CapabilityGrant("local_write", frozenset({EffectClass.SIDE_EFFECT}), frozenset({"doc"}), max_calls=500, allow_speculative_prefetch=False),
        CapabilityGrant("external_search", frozenset({EffectClass.EXTERNAL_READ}), frozenset({"web"}), max_calls=500, allow_speculative_prefetch=False),
    ]
    router = CapabilityPinnedRouter(grants=grants, prefetch_budget=120.0, max_prefetch_entries=32)
    router.register_tool(ToolSpec("local_read", EffectClass.PURE_LOCAL_READ, local_read, estimated_cost=1.0, ttl_epochs=2))
    router.register_tool(ToolSpec("local_write", EffectClass.SIDE_EFFECT, local_write, estimated_cost=2.0))
    router.register_tool(ToolSpec("external_search", EffectClass.EXTERNAL_READ, external_search, estimated_cost=3.0))

    t0 = time.perf_counter()
    for step in range(num_steps):
        doc_key = f"doc/{step % 20}"
        # Speculatively prefetch next local doc and attempt (blocked) external speculation
        router.speculative_prefetch("local_read", doc_key, {"key": doc_key})
        if step % 5 == 0:
            router.speculative_prefetch("external_search", "web/query", {"q": f"term_{step}"})

        if step % 10 == 3:
            router.execute_committed("local_write", doc_key, {"key": doc_key, "val": f"v{step}"})
        else:
            router.execute_committed("local_read", doc_key, {"key": doc_key})
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    root_hex = router.log.root().hex()
    verified_proofs = 0
    for r in router.log.receipts:
        proof = router.log.inclusion_proof(r.index)
        if MerkleReceiptLog.verify_inclusion(r.leaf_sha256, proof, root_hex):
            verified_proofs += 1

    return {
        "num_steps": num_steps,
        "elapsed_ms": round(elapsed_ms, 3),
        "committed_calls": router.metrics.committed_calls,
        "prefetch_attempts": router.metrics.prefetch_attempts,
        "prefetch_hits": router.metrics.prefetch_hits,
        "prefetch_blocked_egress": router.metrics.prefetch_blocked_egress,
        "prefetch_blocked_budget": router.metrics.prefetch_blocked_budget,
        "prefetch_invalidations": router.metrics.prefetch_invalidations,
        "external_calls_leaked": external_calls,
        "final_epoch": router.epoch,
        "merkle_root_sha256": root_hex,
        "verified_inclusion_proofs": verified_proofs,
        "proof_depth_bits": len(router.log.inclusion_proof(0)),
    }


if __name__ == "__main__":
    print(json.dumps(run_benchmark(), indent=2))
