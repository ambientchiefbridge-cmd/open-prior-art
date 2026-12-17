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
"""Reproducible benchmark for crypto-verif-0005.

Compares three token-verification architectures across 10 simulated epochs
(10,000 authentication verifications + Bloom wire/FP parameter sweeps):
  1. central_lookup_baseline: stateless MAC + simulated central revocation RPC (2.5 ms RTT).
  2. unrevoked_stateless_bearer: stateless MAC without revocation filter (0% catch rate).
  3. proposed_epoch_bloom_cap: epoch-rotated HMAC capability token + bounded skew grace
     + epoch-scoped DeltaBloomFilter with retired-epoch GC.
"""
from __future__ import annotations

import hashlib
import hmac
import random
import time

from capability_tokens import (
    CapabilityIssuer,
    CapabilityToken,
    DeltaBloomFilter,
    EpochCapabilityVerifier,
    EpochKeySchedule,
    RevocationWindowStore,
)


def _make_token_id(rng: random.Random) -> str:
    return f"{rng.getrandbits(64):016x}"


def run_architecture_comparison(seed: int = 20261217) -> dict[str, object]:
    rng = random.Random(seed)
    epoch_len_s = 300
    skew_grace_s = 15
    num_epochs = 10
    revoked_per_epoch = 1000
    target_fp = 0.005
    central_rpc_rtt_ms = 2.5

    root_material = b"opa-bench-epoch-root-material-v1"
    schedule = EpochKeySchedule(root_material, mode="ratchet", base_epoch=0)
    issuer = CapabilityIssuer(schedule, epoch_len_s=epoch_len_s)

    # Pre-generate 10 epochs of active/revoked capability tokens and revocation deltas
    valid_tokens: list[tuple[CapabilityToken, int]] = []
    revoked_tokens: list[tuple[CapabilityToken, int]] = []
    revoked_sets: dict[int, set[str]] = {}
    deltas: dict[int, DeltaBloomFilter] = {}
    raw_list_bytes_per_epoch = revoked_per_epoch * 16  # 16 ASCII hex chars (or 128-bit UUID wire size)
    raw_uint64_bytes_per_epoch = revoked_per_epoch * 8

    for ep in range(num_epochs):
        t_base = ep * epoch_len_s + 20
        flt = DeltaBloomFilter.for_capacity(
            epoch_id=ep, expected_revocations=revoked_per_epoch, target_fp=target_fp
        )
        rset: set[str] = set()
        for r_idx in range(revoked_per_epoch):
            tid = _make_token_id(rng)
            rset.add(tid)
            flt.add(tid)
            if r_idx < 100:
                tok = issuer.issue(
                    token_id=tid,
                    subject_id=f"svc-node-{r_idx % 20}",
                    scopes=("read:metrics", "write:events"),
                    issued_at_s=t_base + (r_idx % 100),
                    ttl_s=240,
                )
                revoked_tokens.append((tok, t_base + (r_idx % 100) + 5))
        for v_idx in range(900):
            tid = _make_token_id(rng)
            while tid in rset:
                tid = _make_token_id(rng)
            if v_idx % 20 == 0 and ep + 1 < num_epochs:
                issued_s = ep * epoch_len_s + 285
                verify_t = (ep + 1) * epoch_len_s + 10
                ttl_s = 120
            else:
                issued_s = t_base + (v_idx % 240)
                verify_t = issued_s + 5
                ttl_s = 260
            tok = issuer.issue(
                token_id=tid,
                subject_id=f"svc-node-{v_idx % 40}",
                scopes=("read:metrics", "write:events"),
                issued_at_s=issued_s,
                ttl_s=ttl_s,
            )
            valid_tokens.append((tok, verify_t))
        revoked_sets[ep] = rset
        deltas[ep] = flt

    total_reqs = len(valid_tokens) + len(revoked_tokens)  # 9,000 + 1,000 = 10,000

    # 1. Proposed scheme evaluation (per-epoch rotating window + GC)
    rev_store = RevocationWindowStore()
    active_window = schedule.export_verifier_window(0, back=1, forward=1)
    verifier = EpochCapabilityVerifier(
        active_window, rev_store, epoch_len_s=epoch_len_s, skew_grace_s=skew_grace_s
    )

    valid_by_epoch: dict[int, list[tuple[CapabilityToken, int]]] = {e: [] for e in range(num_epochs)}
    revoked_by_epoch: dict[int, list[tuple[CapabilityToken, int]]] = {e: [] for e in range(num_epochs)}
    for item in valid_tokens:
        valid_by_epoch[item[0].epoch_id].append(item)
    for item in revoked_tokens:
        revoked_by_epoch[item[0].epoch_id].append(item)

    false_positives = 0
    revoked_caught = 0
    max_store_bytes = 0
    bloom_wire_bytes_total = 0

    t0 = time.perf_counter()
    for ep in range(num_epochs):
        # Rotate verifier key window and delta store as epoch advances
        win = schedule.export_verifier_window(ep + 1 if ep + 1 < num_epochs else ep, back=2, forward=1)
        verifier.key_window = win
        wire = deltas[ep].to_bytes()
        bloom_wire_bytes_total += len(wire)
        rev_store.ingest_delta(DeltaBloomFilter.from_bytes(wire))
        rev_store.gc_expired(ep, max_retained_back=1)
        max_store_bytes = max(max_store_bytes, rev_store.total_bytes())

        for tok, now_s in valid_by_epoch[ep]:
            res = verifier.verify(tok, now_s, "read:metrics")
            if not res.ok:
                if res.reason == "revoked_in_bloom":
                    false_positives += 1
                else:
                    raise AssertionError(f"unexpected rejection on valid probe: {res}")
        for tok, now_s in revoked_by_epoch[ep]:
            res = verifier.verify(tok, now_s, "read:metrics")
            if not res.ok and res.reason == "revoked_in_bloom":
                revoked_caught += 1
    proposed_elapsed_s = time.perf_counter() - t0

    # 2. Central lookup baseline (local MAC verify + dict check + simulated 2.5 ms RPC latency)
    central_false_positives = 0
    central_revoked_caught = 0
    t1 = time.perf_counter()
    for ep in range(num_epochs):
        k_ep = schedule.key_for_epoch(ep)
        rset = revoked_sets[ep]
        for tok, _now_s in valid_by_epoch[ep]:
            expected = hmac.new(k_ep, tok.preimage(), hashlib.sha256).hexdigest()[:32]
            _ = hmac.compare_digest(expected, tok.mac_hex)
            if tok.token_id in rset:
                central_false_positives += 1
        for tok, _now_s in revoked_by_epoch[ep]:
            expected = hmac.new(k_ep, tok.preimage(), hashlib.sha256).hexdigest()[:32]
            _ = hmac.compare_digest(expected, tok.mac_hex)
            if tok.token_id in rset:
                central_revoked_caught += 1
    central_cpu_s = time.perf_counter() - t1
    central_effective_us = (central_cpu_s * 1e6) / total_reqs + (central_rpc_rtt_ms * 1000.0)

    # 3. Unrevoked stateless bearer baseline (no Bloom lookup)
    unrevoked_caught = 0
    t2 = time.perf_counter()
    for ep in range(num_epochs):
        k_ep = schedule.key_for_epoch(ep)
        for tok, _now_s in valid_by_epoch[ep] + revoked_by_epoch[ep]:
            expected = hmac.new(k_ep, tok.preimage(), hashlib.sha256).hexdigest()[:32]
            _ = hmac.compare_digest(expected, tok.mac_hex)
    unrevoked_elapsed_s = time.perf_counter() - t2

    # Bloom delta parameter sweep
    sweep_rows = []
    probe_rng = random.Random(seed + 99)
    for fp_target in (0.02, 0.01, 0.005, 0.001):
        flt = DeltaBloomFilter.for_capacity(
            epoch_id=42, expected_revocations=1000, target_fp=fp_target
        )
        added: set[str] = set()
        for _ in range(1000):
            tid = _make_token_id(probe_rng)
            while tid in added:
                tid = _make_token_id(probe_rng)
            added.add(tid)
            flt.add(tid)
        fp_hits = 0
        trials = 10000
        for _ in range(trials):
            tid = _make_token_id(probe_rng)
            while tid in added:
                tid = _make_token_id(probe_rng)
            if flt.contains(tid):
                fp_hits += 1
        sweep_rows.append(
            {
                "target_fp": fp_target,
                "m_bits": flt.num_bits,
                "k_hashes": flt.num_hashes,
                "wire_bytes": len(flt.to_bytes()),
                "vs_16b_raw_ratio": round(16000 / len(flt.to_bytes()), 2),
                "theoretical_fp": flt.theoretical_fp_rate(),
                "empirical_fp": fp_hits / trials,
            }
        )

    return {
        "total_requests": total_reqs,
        "valid_probes": len(valid_tokens),
        "revoked_probes": len(revoked_tokens),
        "epoch_len_s": epoch_len_s,
        "skew_grace_s": skew_grace_s,
        "revoked_per_epoch": revoked_per_epoch,
        "proposed": {
            "revoked_catch_rate": revoked_caught / len(revoked_tokens),
            "false_positive_rate": false_positives / len(valid_tokens),
            "false_positives": false_positives,
            "theoretical_fp": deltas[0].theoretical_fp_rate(),
            "mean_us_per_verify": (proposed_elapsed_s * 1e6) / total_reqs,
            "throughput_ops_s": total_reqs / proposed_elapsed_s,
            "wire_bytes_per_epoch": bloom_wire_bytes_total / num_epochs,
            "max_gc_ram_bytes": max_store_bytes,
            "unbounded_ram_bytes": sum(len(d.bits) for d in deltas.values()),
            "compression_vs_hex16": raw_list_bytes_per_epoch / (bloom_wire_bytes_total / num_epochs),
            "compression_vs_u64": raw_uint64_bytes_per_epoch / (bloom_wire_bytes_total / num_epochs),
        },
        "central_lookup": {
            "revoked_catch_rate": central_revoked_caught / len(revoked_tokens),
            "false_positive_rate": central_false_positives / len(valid_tokens),
            "cpu_us_per_verify": (central_cpu_s * 1e6) / total_reqs,
            "effective_us_with_rtt": central_effective_us,
            "throughput_ops_s": 1e6 / central_effective_us,
            "raw_list_bytes_per_epoch": raw_list_bytes_per_epoch,
        },
        "unrevoked_bearer": {
            "revoked_catch_rate": unrevoked_caught / len(revoked_tokens),
            "mean_us_per_verify": (unrevoked_elapsed_s * 1e6) / total_reqs,
            "throughput_ops_s": total_reqs / unrevoked_elapsed_s,
        },
        "sweep": sweep_rows,
    }


def main() -> None:
    res = run_architecture_comparison()
    prop = res["proposed"]
    cent = res["central_lookup"]
    unrv = res["unrevoked_bearer"]
    print(f"Benchmark total requests: {res['total_requests']} across 10 epochs (n={res['revoked_per_epoch']}/epoch)")
    print(
        f"Proposed Epoch+Bloom: catch={prop['revoked_catch_rate']*100:.2f}% "
        f"FPR={prop['false_positive_rate']*100:.4f}% ({prop['false_positives']}/{res['valid_probes']}), "
        f"theory={prop['theoretical_fp']*100:.4f}%, "
        f"latency={prop['mean_us_per_verify']:.2f} us/op ({prop['throughput_ops_s']:.0f} ops/s), "
        f"wire={prop['wire_bytes_per_epoch']:.0f} B/epoch "
        f"({prop['compression_vs_hex16']:.2f}x vs 16B IDs, {prop['compression_vs_u64']:.2f}x vs u64 IDs), "
        f"GC_RAM={prop['max_gc_ram_bytes']} B vs {prop['unbounded_ram_bytes']} B uncollected"
    )
    print(
        f"Central Lookup (2.5ms RTT): catch={cent['revoked_catch_rate']*100:.2f}% "
        f"CPU={cent['cpu_us_per_verify']:.2f} us/op, total={cent['effective_us_with_rtt']:.2f} us/op "
        f"({cent['throughput_ops_s']:.0f} ops/s), raw_list={cent['raw_list_bytes_per_epoch']} B/epoch"
    )
    print(
        f"Unrevoked Stateless Bearer: catch={unrv['revoked_catch_rate']*100:.2f}%, "
        f"latency={unrv['mean_us_per_verify']:.2f} us/op ({unrv['throughput_ops_s']:.0f} ops/s)"
    )
    print("Bloom Sweep (n=1000 revocations, 10,000 non-revoked probes):")
    for row in res["sweep"]:
        print(
            f"  target={row['target_fp']:.3f} m={row['m_bits']}b k={row['k_hashes']} "
            f"wire={row['wire_bytes']}B ratio={row['vs_16b_raw_ratio']}x "
            f"theory={row['theoretical_fp']*100:.4f}% empirical={row['empirical_fp']*100:.4f}%"
        )


if __name__ == "__main__":
    main()
