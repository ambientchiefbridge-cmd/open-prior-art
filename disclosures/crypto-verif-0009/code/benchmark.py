# Copyright 2026 ambientchiefbridge-cmd (Open Prior Art Archive)
# SPDX-License-Identifier: Apache-2.0
"""Reproducible storage, proof-size, and latency benchmark for retention compaction."""
from __future__ import annotations

import json
import time

from retention_compactor import (
    RetentionAuditLog,
    compute_rfc6962_root,
    generate_synthetic_workload,
    verify_erasure_proof,
    verify_inclusion_proof,
)


def run_scenario(name: str, seed: int, mixed_ttl: bool) -> dict:
    events = generate_synthetic_workload(seed=seed, n_epochs=16, records_per_epoch=256, mixed_ttl=mixed_ttl)
    master = bytes.fromhex("11" * 32)
    signing = bytes.fromhex("22" * 32)
    log = RetentionAuditLog(master_secret=master, signing_key=signing, start_epoch=0)

    naive_payload_bytes = 0
    naive_leaves = []
    cur_ep = 0
    epoch_roots: list[bytes] = []

    for ep, payload, rtype, ttl in events:
        while ep > cur_ep:
            cp = log.seal_epoch()
            epoch_roots.append(bytes.fromhex(cp.merkle_root))
            cur_ep += 1
        rec = log.append(payload, record_type=rtype, ttl_epochs=ttl)
        naive_payload_bytes += len(payload) + 32 + 28 + len(rtype)
        naive_leaves.append(rec.leaf_hash)

    cp_before = log.seal_epoch()
    epoch_roots.append(bytes.fromhex(cp_before.merkle_root))
    pre_storage = log.storage_breakdown()

    # Baseline 1: Naive immutable log (retains all raw payloads + full leaf set)
    naive_immutable_bytes = naive_payload_bytes + len(naive_leaves) * 32 + len(epoch_roots) * 96

    # Baseline 2: Naive rebuild log (deletes expired records, rebuilds Merkle tree from scratch)
    t0 = time.perf_counter()
    surviving_leaves = [
        log._live[i].leaf_hash
        for i in range(log.tree_size)
        if log._live[i].expires_at_epoch > log.current_epoch
    ]
    rebuilt_root = compute_rfc6962_root(surviving_leaves)
    naive_rebuild_ms = (time.perf_counter() - t0) * 1000.0
    naive_rebuild_bytes = sum(
        log._live[i].serialized_bytes()
        for i in range(log.tree_size)
        if log._live[i].expires_at_epoch > log.current_epoch
    ) + len(surviving_leaves) * 32

    # Compactor: cryptographic erasure + epoch-boundary-constrained subtree folding
    t0 = time.perf_counter()
    receipt = log.compact_expired(as_of_epoch=log.current_epoch)
    compact_ms = (time.perf_counter() - t0) * 1000.0
    cp_after = log.seal_epoch()
    post_storage = log.storage_breakdown()

    root_preserved = (cp_before.merkle_root == cp_after.merkle_root)
    historical_roots_preserved = all(
        log.merkle_root(at_tree_size=cp.tree_size).hex() == cp.merkle_root
        for cp in log.checkpoints[:-1]
    )

    # Sample surviving inclusion verification latency
    surviving_idx = sorted(log._live.keys())
    sample_surv = surviving_idx[:: max(1, len(surviving_idx) // 100)][:100]
    t0 = time.perf_counter()
    proof_lens = []
    for idx in sample_surv:
        p = log.prove_inclusion(idx, at_tree_size=cp_after.tree_size)
        assert verify_inclusion_proof(p, cp_after.merkle_root)
        proof_lens.append(len(p.steps))
    inc_verify_us = ((time.perf_counter() - t0) * 1_000_000.0) / max(1, len(sample_surv))

    # Sample erasure proof verification latency
    erased_idx = [i for i in range(log.tree_size) if i not in log._live]
    sample_er = erased_idx[:: max(1, len(erased_idx) // 100)][:100]
    t0 = time.perf_counter()
    modes: dict[str, int] = {}
    for idx in sample_er:
        ep_proof = log.prove_erasure(idx, checkpoint=cp_after)
        ok, msg = verify_erasure_proof(ep_proof, cp_after, signing)
        assert ok, msg
        modes[ep_proof.mode] = modes.get(ep_proof.mode, 0) + 1
    erasure_verify_us = ((time.perf_counter() - t0) * 1_000_000.0) / max(1, len(sample_er))

    reduction_vs_immutable_pct = 100.0 * (1.0 - post_storage["total_bytes"] / naive_immutable_bytes)
    reduction_vs_pre_pct = 100.0 * (1.0 - post_storage["total_bytes"] / pre_storage["total_bytes"])
    overhead_vs_rebuild_pct = 100.0 * (post_storage["total_bytes"] / naive_rebuild_bytes - 1.0)

    return {
        "scenario": name,
        "seed": seed,
        "total_records": log.tree_size,
        "expired_records": len(erased_idx),
        "surviving_records": len(surviving_idx),
        "pre_compact_bytes": pre_storage["total_bytes"],
        "post_compact_bytes": post_storage["total_bytes"],
        "naive_immutable_bytes": naive_immutable_bytes,
        "naive_rebuild_bytes": naive_rebuild_bytes,
        "reduction_vs_immutable_pct": round(reduction_vs_immutable_pct, 2),
        "reduction_vs_pre_pct": round(reduction_vs_pre_pct, 2),
        "overhead_vs_rebuild_pct": round(overhead_vs_rebuild_pct, 2),
        "naive_rebuild_preserves_root": (rebuilt_root.hex() == cp_before.merkle_root),
        "compactor_preserves_root": root_preserved,
        "compactor_preserves_all_historical_roots": historical_roots_preserved,
        "compact_ms": round(compact_ms, 2),
        "naive_rebuild_ms": round(naive_rebuild_ms, 2),
        "avg_inclusion_proof_hashes": round(sum(proof_lens) / max(1, len(proof_lens)), 2),
        "avg_inclusion_verify_us": round(inc_verify_us, 2),
        "avg_erasure_verify_us": round(erasure_verify_us, 2),
        "erasure_proof_modes_sampled": modes,
        "storage_breakdown": post_storage,
        "folded_ranges_count": len(receipt.folded_ranges) if receipt else 0,
    }


def main() -> None:
    payload = {
        "epoch_aligned_75pct_expired": run_scenario("epoch_aligned_75pct_expired", seed=20261225, mixed_ttl=False),
        "mixed_ttl_partial_subtrees": run_scenario("mixed_ttl_partial_subtrees", seed=20261226, mixed_ttl=True),
    }
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
