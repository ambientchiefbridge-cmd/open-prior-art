# SPDX-License-Identifier: Apache-2.0
"""Reproducible benchmark for crypto-verif-0008 quorum aggregator and equivocation receipts."""
from __future__ import annotations

import hashlib
import json
import math
import random
import time
from typing import Any

from quorum_aggregator import (
    QuorumAggregator,
    QuorumPolicy,
    ValidatorRecord,
    ValidatorRoster,
    compute_effective_weights,
    compute_naive_onetime_clamped_weights,
    compute_uncapped_weights,
    derive_keypair,
    sign_attestation,
    verify_equivocation_receipt,
    verify_quorum_certificate,
)


def _make_sybil_roster(seed: int = 20261223) -> tuple[ValidatorRoster, dict[str, int]]:
    """32 validators across 6 domains where dom-0 splits 45.0% raw stake across 10 Sybil keys."""
    _ = random.Random(seed)
    records: list[ValidatorRecord] = []
    keys: dict[str, int] = {}

    # dom-0: 10 Sybil keys summing to 4,500 raw weight (45.0% of 10,000 total)
    for i in range(10):
        vid = f"v-d0-{i:02d}"
        priv, pub = derive_keypair(f"sybil-{seed}-{vid}")
        keys[vid] = priv
        records.append(ValidatorRecord(validator_id=vid, domain_id="dom-0", raw_weight=450, pubkey_hex=pub))

    # dom-1: 2,200 (22.0%); dom-2..dom-5: 1,000, 900, 800, 600 (sum = 5,500)
    other_specs = [
        ("dom-1", 5, 440),
        ("dom-2", 5, 200),
        ("dom-3", 4, 225),
        ("dom-4", 4, 200),
        ("dom-5", 4, 150),
    ]
    for dom, count, per_val in other_specs:
        for i in range(count):
            vid = f"v-{dom.replace('dom-', 'd')}-{i:02d}"
            priv, pub = derive_keypair(f"sybil-{seed}-{vid}")
            keys[vid] = priv
            records.append(ValidatorRecord(validator_id=vid, domain_id=dom, raw_weight=per_val, pubkey_hex=pub))

    return ValidatorRoster(records), keys


def _run_capture_resistance_benchmark(seed: int = 20261223) -> dict[str, Any]:
    roster, keys = _make_sybil_roster(seed)
    policy = QuorumPolicy(domain_cap_bps=2500, threshold_bps=6667, min_distinct_domains=3)
    modes = {
        "uncapped_weighted_quorum": compute_uncapped_weights(roster),
        "naive_onetime_clamp": compute_naive_onetime_clamped_weights(roster, policy.domain_cap_bps),
        "waterfill_capped_quorum": compute_effective_weights(roster, policy.domain_cap_bps),
    }
    mode_results: list[dict[str, Any]] = []
    for name, wt in modes.items():
        max_dom = max(wt.effective_by_domain, key=lambda d: wt.effective_by_domain[d])
        max_dom_w = wt.effective_by_domain[max_dom]
        max_share_bps = round((max_dom_w * 10000) / wt.total_effective_weight, 2)
        sybil_plus_d1 = wt.effective_by_domain["dom-0"] + wt.effective_by_domain["dom-1"]
        sybil_ally_bps = round((sybil_plus_d1 * 10000) / wt.total_effective_weight, 2)
        cap_violated = (max_dom_w * 10000) > (policy.domain_cap_bps * wt.total_effective_weight)
        two_domain_capture = (sybil_plus_d1 * 10000) >= (policy.threshold_bps * wt.total_effective_weight)
        mode_results.append({
            "mode": name,
            "total_effective_weight": wt.total_effective_weight,
            "dom0_effective_weight": wt.effective_by_domain["dom-0"],
            "dom1_effective_weight": wt.effective_by_domain["dom-1"],
            "max_domain_id": max_dom,
            "max_domain_share_bps": max_share_bps,
            "cap_limit_weight": wt.cap_limit,
            "cap_violated": cap_violated,
            "sybil_plus_ally_share_bps": sybil_ally_bps,
            "two_domain_capture": two_domain_capture,
        })

    # Borderline equivocation quarantine test under water-filling
    agg = QuorumAggregator(roster, policy, epoch=7, slot=42)
    root_a = hashlib.sha256(b"release-root-a").hexdigest()
    root_b = hashlib.sha256(b"release-root-b").hexdigest()
    # Select domains dom-0, dom-1, dom-2, dom-3 (capped sum = 4 * dom_eff; dom-0 & dom-1 at cap ~25%)
    signers_root_a = [
        r for r in roster.records if r.domain_id in ("dom-0", "dom-1", "dom-2", "dom-3")
    ]
    # Remove three validators from dom-3 so pre-slash barely clears 66.67% (4525/6600) and slashing drops it below (4325/6600)
    trimmed_a = [r for r in signers_root_a if r.validator_id not in ("v-d3-01", "v-d3-02", "v-d3-03")]
    for rec in trimmed_a:
        agg.ingest(sign_attestation(keys[rec.validator_id], rec, roster.roster_root, 7, 42, root_a))
    pre_status = agg.root_status(root_a)

    # Double-sign by one dom-2 validator on conflicting root_b
    equiv_rec = roster.by_id["v-d2-00"]
    ev_status, receipt = agg.ingest(
        sign_attestation(keys[equiv_rec.validator_id], equiv_rec, roster.roster_root, 7, 42, root_b)
    )
    assert receipt is not None
    post_status = agg.root_status(root_a)
    ok_receipt, receipt_msg = verify_equivocation_receipt(receipt, roster.roster_root)
    return {
        "policy": policy.to_dict(),
        "raw_total_weight": sum(r.raw_weight for r in roster.records),
        "raw_dom0_share_bps": 4500.0,
        "modes": mode_results,
        "equivocation_quarantine": {
            "validator_id": equiv_rec.validator_id,
            "ingest_outcome": ev_status,
            "pre_slash_quorum": pre_status["quorum_reached"],
            "pre_slash_weight": pre_status["signed_effective_weight"],
            "post_slash_quorum": post_status["quorum_reached"],
            "post_slash_weight": post_status["signed_effective_weight"],
            "receipt_verified_offline": ok_receipt,
            "receipt_verify_msg": receipt_msg,
            "receipt_bytes": receipt.canonical_size_bytes(),
        },
    }


def _make_scaling_roster(num_validators: int, num_domains: int = 8, seed: int = 20261223) -> tuple[ValidatorRoster, dict[str, int]]:
    rng = random.Random(seed + num_validators)
    records: list[ValidatorRecord] = []
    keys: dict[str, int] = {}
    for i in range(num_validators):
        vid = f"val-{i:03d}"
        dom = f"dom-{i % num_domains}"
        raw_w = rng.randint(200, 600)
        priv, pub = derive_keypair(f"scale-{seed}-{num_validators}-{vid}")
        keys[vid] = priv
        records.append(ValidatorRecord(validator_id=vid, domain_id=dom, raw_weight=raw_w, pubkey_hex=pub))
    return ValidatorRoster(records), keys


def _run_scaling_benchmark(seed: int = 20261223) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    policy = QuorumPolicy(domain_cap_bps=2500, threshold_bps=6667, min_distinct_domains=4)
    root_a = hashlib.sha256(b"checkpoint-root-alpha").hexdigest()
    root_b = hashlib.sha256(b"checkpoint-root-beta").hexdigest()

    for n_val in (16, 32, 64, 128):
        roster, keys = _make_scaling_roster(n_val, num_domains=8, seed=seed)
        t0 = time.perf_counter()
        _ = compute_effective_weights(roster, policy.domain_cap_bps)
        wf_ms = (time.perf_counter() - t0) * 1000.0

        agg = QuorumAggregator(roster, policy, epoch=12, slot=100 + n_val)
        # Take ~75% of validators across all 8 domains deterministically
        target_k = math.ceil(n_val * 0.75)
        for rec in roster.records[:target_k]:
            att = sign_attestation(keys[rec.validator_id], rec, roster.roster_root, 12, 100 + n_val, root_a)
            agg.ingest(att)
        cert = agg.finalize_quorum(root_a)
        assert cert is not None, f"Failed to reach quorum for N={n_val}"

        t1 = time.perf_counter()
        ok_ind, msg_ind = verify_quorum_certificate(cert, roster, policy, use_batch=False)
        ind_ms = (time.perf_counter() - t1) * 1000.0
        assert ok_ind, msg_ind

        t2 = time.perf_counter()
        ok_bat, msg_bat = verify_quorum_certificate(cert, roster, policy, use_batch=True)
        bat_ms = (time.perf_counter() - t2) * 1000.0
        assert ok_bat, msg_bat

        # Offline equivocation receipt benchmark on validator 0
        victim = roster.records[0]
        att_a = sign_attestation(keys[victim.validator_id], victim, roster.roster_root, 12, 100 + n_val, root_a)
        att_b = sign_attestation(keys[victim.validator_id], victim, roster.roster_root, 12, 100 + n_val, root_b)
        from quorum_aggregator import build_equivocation_receipt

        receipt = build_equivocation_receipt(roster, att_a, att_b)
        t3 = time.perf_counter()
        ok_eq, msg_eq = verify_equivocation_receipt(receipt, roster.roster_root)
        eq_ms = (time.perf_counter() - t3) * 1000.0
        assert ok_eq, msg_eq

        rows.append({
            "num_validators": n_val,
            "quorum_signers": len(cert.signer_ids),
            "waterfill_ms": round(wf_ms, 3),
            "individual_verify_ms": round(ind_ms, 2),
            "batch_verify_ms": round(bat_ms, 2),
            "batch_speedup_x": round(ind_ms / max(bat_ms, 1e-6), 2),
            "cert_bytes": cert.canonical_size_bytes(),
            "receipt_bytes": receipt.canonical_size_bytes(),
            "merkle_proof_depth": len(receipt.roster_inclusion_proof),
            "receipt_verify_ms": round(eq_ms, 2),
        })
    return rows


def main() -> None:
    report = {
        "benchmark": "crypto-verif-0008-quorum-aggregator",
        "seed": 20261223,
        "capture_resistance": _run_capture_resistance_benchmark(seed=20261223),
        "scaling": _run_scaling_benchmark(seed=20261223),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
