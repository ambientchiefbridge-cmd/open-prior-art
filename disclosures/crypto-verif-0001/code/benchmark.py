# Copyright 2026 ambientchiefbridge-cmd
# Licensed under the Apache License, Version 2.0 (see repository LICENSE).
"""Deterministic benchmark for Dual-Anchor MMR Transparency Log & Split-View Detection."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import hmac
import json
import time
from typing import Any

from mmr_log import (
    AnchoredCheckpoint,
    Checkpoint,
    DeterministicTSA,
    MerkleMountainRange,
    SplitViewMonitor,
    TransparencyLogOperator,
    _canonical_json_bytes,
    mmr_node_count,
)


def run_benchmark(num_entries: int = 4096) -> dict[str, Any]:
    t0 = time.perf_counter()
    op_secret = b"open-prior-art-demo-operator-key-v1"
    tsa_secret = b"open-prior-art-demo-tsa-secret-v1"
    tsa = DeterministicTSA("https://tsa.example.invalid/rfc3161", tsa_secret)
    operator = TransparencyLogOperator("opa-transparency-log-v1", op_secret, tsa)
    monitor = SplitViewMonitor("opa-transparency-log-v1", op_secret, tsa_secret)

    base_time = datetime(2026, 12, 6, 8, 0, 0, tzinfo=timezone.utc)
    checkpoint_sizes = sorted({s for s in (100, 500, 1500, 3000) if s < num_entries} | {num_entries})

    payloads: list[bytes] = []
    append_start = time.perf_counter()
    anchored_checkpoints: list[AnchoredCheckpoint] = []
    next_ckpt_idx = 0
    nonce = 0x50000001

    for i in range(num_entries):
        rec = f'{{"seq":{i},"event":"artifact_commit","digest":"{i:08x}"}}'.encode("utf-8")
        payloads.append(rec)
        operator.append(rec)
        if next_ckpt_idx < len(checkpoint_sizes) and operator.mmr.leaf_count == checkpoint_sizes[next_ckpt_idx]:
            ts = base_time + timedelta(minutes=10 * (next_ckpt_idx + 1))
            anchored = operator.issue_anchored_checkpoint(ts, nonce=nonce)
            nonce += 1
            cons = None
            if anchored_checkpoints:
                prev_size = anchored_checkpoints[-1].checkpoint.tree_size
                cons = operator.mmr.consistency_proof(prev_size, anchored.checkpoint.tree_size)
            res = monitor.observe(anchored, consistency_proof=cons)
            assert res.accepted, f"unexpected rejection: {res.violation}"
            anchored_checkpoints.append(anchored)
            next_ckpt_idx += 1
    append_elapsed_s = time.perf_counter() - append_start

    # Verify sampled inclusion proofs across the final committed state
    sample_stride = max(1, num_entries // 256)
    sampled_indices = list(range(0, num_entries, sample_stride))[:256]
    final_root = operator.mmr.root_hex()
    inc_sizes: list[int] = []
    inc_verified = 0
    inc_start = time.perf_counter()
    for idx in sampled_indices:
        proof = operator.mmr.inclusion_proof(idx)
        inc_sizes.append(proof.proof_hash_count)
        if MerkleMountainRange.verify_inclusion(payloads[idx], proof, final_root):
            inc_verified += 1
    inc_elapsed_s = time.perf_counter() - inc_start

    # Verify all pairwise consistency proofs across issued checkpoints
    cons_sizes: list[int] = []
    cons_verified = 0
    cons_total = 0
    cons_start = time.perf_counter()
    for a in range(len(anchored_checkpoints)):
        for b in range(a + 1, len(anchored_checkpoints)):
            ca = anchored_checkpoints[a].checkpoint
            cb = anchored_checkpoints[b].checkpoint
            cproof = operator.mmr.consistency_proof(ca.tree_size, cb.tree_size)
            cons_sizes.append(cproof.proof_hash_count)
            cons_total += 1
            if MerkleMountainRange.verify_consistency(
                ca.tree_size, cb.tree_size, ca.mmr_root_hex, cb.mmr_root_hex, cproof
            ):
                cons_verified += 1
    cons_elapsed_s = time.perf_counter() - cons_start

    # Adversarial fault-injection tests (4 attack classes)
    attacks_detected = 0

    # Attack 1: Same-size stolen-key split-view fork at second checkpoint (or first if small)
    fork_target = anchored_checkpoints[1].checkpoint if len(anchored_checkpoints) > 1 else anchored_checkpoints[0].checkpoint
    fork_size = fork_target.tree_size
    fork_idx = fork_size // 2
    fork_mmr = MerkleMountainRange()
    for i in range(fork_size):
        if i == fork_idx:
            fork_mmr.append(f'{{"seq":{fork_idx},"event":"tampered_entry"}}'.encode("utf-8"))
        else:
            fork_mmr.append(payloads[i])
    fork_ts = base_time + timedelta(minutes=35)
    fork_body = {
        "log_id": "opa-transparency-log-v1",
        "epoch": 99,
        "tree_size": fork_size,
        "mmr_root_hex": fork_mmr.root_hex(),
        "issued_at_utc": fork_ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    fork_sig = hmac.new(op_secret, b"OPA_CKPT_OP_V1|" + _canonical_json_bytes(fork_body), hashlib.sha256).hexdigest()
    fork_ckpt = Checkpoint(**fork_body, operator_sig_hex=fork_sig)
    fork_tsr = tsa.stamp(fork_ckpt.checkpoint_digest(), nonce=0x60000001, gen_time_utc=fork_ts)
    r1 = monitor.observe(AnchoredCheckpoint(fork_ckpt, tsa.tsa_url, "60000001", fork_tsr))
    if not r1.accepted and r1.violation and r1.violation.kind == "SAME_SIZE_FORK":
        attacks_detected += 1

    # Attack 2: Inconsistent history extension (4096 -> 4100 with rewritten past leaf)
    bad_ext_mmr = MerkleMountainRange()
    for i in range(num_entries):
        bad_ext_mmr.append(b'{"tampered":true}' if i == 10 else payloads[i])
    for j in range(4):
        bad_ext_mmr.append(f'{{"seq":{num_entries + j}}}'.encode("utf-8"))
    ext_ts = base_time + timedelta(minutes=90)
    ext_body = {
        "log_id": "opa-transparency-log-v1",
        "epoch": operator.epoch + 1,
        "tree_size": num_entries + 4,
        "mmr_root_hex": bad_ext_mmr.root_hex(),
        "issued_at_utc": ext_ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    ext_sig = hmac.new(op_secret, b"OPA_CKPT_OP_V1|" + _canonical_json_bytes(ext_body), hashlib.sha256).hexdigest()
    ext_ckpt = Checkpoint(**ext_body, operator_sig_hex=ext_sig)
    ext_tsr = tsa.stamp(ext_ckpt.checkpoint_digest(), nonce=0x60000002, gen_time_utc=ext_ts)
    bogus_cons = bad_ext_mmr.consistency_proof(num_entries, num_entries + 4)
    r2 = monitor.observe(AnchoredCheckpoint(ext_ckpt, tsa.tsa_url, "60000002", ext_tsr), consistency_proof=bogus_cons)
    if not r2.accepted and r2.violation and r2.violation.kind == "INCONSISTENT_EXTENSION":
        attacks_detected += 1

    # Attack 3: Monotonicity regression (tree_size rollback)
    rb_ts = base_time + timedelta(minutes=100)
    rb_body = {
        "log_id": "opa-transparency-log-v1",
        "epoch": operator.epoch + 2,
        "tree_size": num_entries - 128,
        "mmr_root_hex": operator.mmr.root_hex(num_entries - 128),
        "issued_at_utc": rb_ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    rb_sig = hmac.new(op_secret, b"OPA_CKPT_OP_V1|" + _canonical_json_bytes(rb_body), hashlib.sha256).hexdigest()
    rb_ckpt = Checkpoint(**rb_body, operator_sig_hex=rb_sig)
    rb_tsr = tsa.stamp(rb_ckpt.checkpoint_digest(), nonce=0x60000003, gen_time_utc=rb_ts)
    r3 = monitor.observe(AnchoredCheckpoint(rb_ckpt, tsa.tsa_url, "60000003", rb_tsr))
    if not r3.accepted and r3.violation and r3.violation.kind == "MONOTONICITY_VIOLATION":
        attacks_detected += 1

    # Attack 4: Forged TSA anchor (single-byte bit flip in TSA signature)
    f_ts = base_time + timedelta(minutes=110)
    f_body = {
        "log_id": "opa-transparency-log-v1",
        "epoch": operator.epoch + 3,
        "tree_size": num_entries,
        "mmr_root_hex": final_root,
        "issued_at_utc": f_ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    f_sig = hmac.new(op_secret, b"OPA_CKPT_OP_V1|" + _canonical_json_bytes(f_body), hashlib.sha256).hexdigest()
    f_ckpt = Checkpoint(**f_body, operator_sig_hex=f_sig)
    forged_tsr = bytearray(tsa.stamp(f_ckpt.checkpoint_digest(), nonce=0x60000004, gen_time_utc=f_ts))
    forged_tsr[-10] ^= 0xFF
    r4 = monitor.observe(AnchoredCheckpoint(f_ckpt, tsa.tsa_url, "60000004", bytes(forged_tsr)))
    if not r4.accepted and r4.violation and r4.violation.kind == "INVALID_TSA_ANCHOR":
        attacks_detected += 1

    total_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return {
        "num_entries": num_entries,
        "total_mmr_nodes": operator.mmr.node_count,
        "expected_mmr_nodes": mmr_node_count(num_entries),
        "checkpoints_issued": len(anchored_checkpoints),
        "final_mmr_root_sha256": final_root,
        "final_checkpoint_digest_sha256": anchored_checkpoints[-1].checkpoint.checkpoint_digest().hex(),
        "final_tsr_bytes": len(anchored_checkpoints[-1].tsr_der),
        "sampled_inclusion_verified": f"{inc_verified}/{len(sampled_indices)}",
        "inclusion_proof_hashes_mean": round(sum(inc_sizes) / len(inc_sizes), 2),
        "inclusion_proof_hashes_max": max(inc_sizes),
        "pairwise_consistency_verified": f"{cons_verified}/{cons_total}",
        "consistency_proof_hashes_mean": round(sum(cons_sizes) / len(cons_sizes), 2),
        "consistency_proof_hashes_max": max(cons_sizes),
        "adversarial_attacks_detected": f"{attacks_detected}/4",
        "append_us_per_entry": round((append_elapsed_s * 1e6) / num_entries, 2),
        "inclusion_verify_us": round((inc_elapsed_s * 1e6) / len(sampled_indices), 2),
        "consistency_verify_us": round((cons_elapsed_s * 1e6) / cons_total, 2),
        "total_elapsed_ms": total_ms,
    }


if __name__ == "__main__":
    print(json.dumps(run_benchmark(), indent=2))
