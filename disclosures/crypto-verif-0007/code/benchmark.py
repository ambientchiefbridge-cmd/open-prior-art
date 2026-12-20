# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Open Prior Art Archive (ambientchiefbridge-cmd)
"""Reproducible benchmark comparing frontier-stitched compaction vs full-rebuild hashing."""
from __future__ import annotations

import random
import time

from merkle_radix_compactor import (
    KVEntry,
    build_merkle_radix_tree,
    compact_full_rebuild,
    compact_with_stitch_proof,
    generate_range_proof,
    verify_compaction_stitch_proof,
    verify_range_proof,
)

SEED = 20261220


def _make_key(idx: int) -> bytes:
    return f"acct/{idx:08d}".encode("ascii")


def _make_value(rng: random.Random, tag: str, idx: int) -> bytes:
    return f"{tag}:{idx}:{rng.randrange(100000, 999999)}".encode("ascii")


def _run_scenario(
    n_base: int,
    delta_count: int,
    pattern: str,
    drop_tombstones: bool = False,
) -> dict[str, object]:
    rng = random.Random(SEED + n_base * 13 + delta_count * 7 + len(pattern))
    base_entries = [
        KVEntry(key=_make_key(i * 2), seq=10, value=_make_value(rng, "b", i))
        for i in range(n_base)
    ]
    base_tree = build_merkle_radix_tree(base_entries)

    delta_entries: list[KVEntry] = []
    if pattern == "contig":
        # Contiguous L0 range flush with updates and deletes inside one key slice.
        start_idx = n_base // 3
        for j in range(delta_count):
            pos = start_idx + j
            is_del = (j % 10 == 0)
            delta_entries.append(
                KVEntry(
                    key=_make_key(pos * 2),
                    seq=20,
                    value=b"" if is_del else _make_value(rng, "d", pos),
                    is_tombstone=is_del,
                )
            )
    elif pattern == "disjoint":
        # Pure new range appended in an unoccupied prefix region.
        base_off = n_base * 2 + 1024
        for j in range(delta_count):
            delta_entries.append(
                KVEntry(
                    key=_make_key(base_off + j),
                    seq=20,
                    value=_make_value(rng, "n", j),
                )
            )
    else:
        chosen = rng.sample(range(n_base), delta_count)
        for j, pos in enumerate(chosen):
            is_del = (j % 10 == 0)
            delta_entries.append(
                KVEntry(
                    key=_make_key(pos * 2),
                    seq=20,
                    value=b"" if is_del else _make_value(rng, "s", pos),
                    is_tombstone=is_del,
                )
            )
    delta_tree = build_merkle_radix_tree(delta_entries)

    t0 = time.perf_counter()
    full_out = compact_full_rebuild(base_tree, delta_tree, drop_tombstones=drop_tombstones)
    full_compact_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    stitch_out, proof = compact_with_stitch_proof(
        base_tree, delta_tree, drop_tombstones=drop_tombstones, compaction_epoch=2
    )
    stitch_compact_ms = (time.perf_counter() - t1) * 1000.0

    assert stitch_out.root_hash == full_out.root_hash

    t2 = time.perf_counter()
    res = verify_compaction_stitch_proof(proof, base_tree.root_hash, delta_tree.root_hash, stitch_out.root_hash)
    stitch_verify_ms = (time.perf_counter() - t2) * 1000.0
    assert res.ok, f"Verification failed: {res.reason}"

    t3 = time.perf_counter()
    rebuilt_verify = compact_full_rebuild(base_tree, delta_tree, drop_tombstones=drop_tombstones)
    full_verify_ms = (time.perf_counter() - t3) * 1000.0
    assert rebuilt_verify.root_hash == stitch_out.root_hash

    full_snapshot_bytes = sum(len(e.serialized_bytes()) for e in full_out.to_entries())
    proof_bytes = len(proof.to_bytes())

    lo_k = _make_key((n_base // 3) * 2)
    hi_k = _make_key((n_base // 3 + 24) * 2)
    rp = generate_range_proof(stitch_out, lo_k, hi_k)
    t4 = time.perf_counter()
    rp_ok, rp_msg, rp_entries = verify_range_proof(rp, stitch_out.root_hash, lo_k, hi_k)
    rp_ms = (time.perf_counter() - t4) * 1000.0
    assert rp_ok, f"Range proof failed: {rp_msg}"
    expected_range = [e for e in full_out.to_entries() if lo_k <= e.key <= hi_k]
    assert rp_entries == expected_range

    hash_saved_pct = 100.0 * (1.0 - (stitch_out.hashes_computed / max(1, full_out.hashes_computed)))
    compression = full_snapshot_bytes / max(1, proof_bytes)
    verify_speedup = full_verify_ms / max(1e-6, stitch_verify_ms)

    return {
        "n_base": n_base,
        "delta": delta_count,
        "pattern": pattern,
        "full_hashes": full_out.hashes_computed,
        "stitch_hashes": stitch_out.hashes_computed,
        "hash_saved_pct": hash_saved_pct,
        "reused_subtrees": stitch_out.reused_subtrees,
        "reused_leaves": stitch_out.reused_leaves,
        "full_compact_ms": full_compact_ms,
        "stitch_compact_ms": stitch_compact_ms,
        "full_verify_ms": full_verify_ms,
        "stitch_verify_ms": stitch_verify_ms,
        "verify_speedup": verify_speedup,
        "full_snapshot_bytes": full_snapshot_bytes,
        "proof_bytes": proof_bytes,
        "compression": compression,
        "range_entries": len(rp_entries),
        "range_proof_bytes": len(rp.to_bytes()),
        "range_verify_ms": rp_ms,
    }


def main() -> None:
    print(f"Benchmark seed: {SEED}")
    configs = [
        (512, 8, "contig"),
        (2048, 20, "contig"),
        (8192, 82, "contig"),
        (8192, 410, "contig"),
        (8192, 819, "contig"),
        (8192, 82, "disjoint"),
        (8192, 410, "disjoint"),
        (8192, 164, "scattered"),
    ]
    print(
        "n_base | delta | pattern   | full_h | stitch_h | saved% | reused_sub | "
        "proof_B | snap_B  | ratio  | ver_full_ms | ver_st_ms | speedup | rp_B  | rp_ms"
    )
    print("-" * 140)
    for n_base, d_cnt, pat in configs:
        r = _run_scenario(n_base, d_cnt, pat, drop_tombstones=False)
        print(
            f"{r['n_base']:6d} | {r['delta']:5d} | {r['pattern']:9s} | "
            f"{r['full_hashes']:6d} | {r['stitch_hashes']:8d} | {r['hash_saved_pct']:6.2f} | "
            f"{r['reused_subtrees']:10d} | {r['proof_bytes']:7d} | {r['full_snapshot_bytes']:7d} | "
            f"{r['compression']:5.2f}x | {r['full_verify_ms']:11.3f} | {r['stitch_verify_ms']:9.3f} | "
            f"{r['verify_speedup']:6.2f}x | {r['range_proof_bytes']:5d} | {r['range_verify_ms']:5.3f}"
        )


if __name__ == "__main__":
    main()
