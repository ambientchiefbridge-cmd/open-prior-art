# Copyright 2026 Ambient Chief Bridge / Open Prior Art Archive
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Reproducible selective-disclosure proof size, speed, and tamper-resistance benchmark."""
from __future__ import annotations

from dataclasses import replace
import hashlib
import json
import random
import time
from typing import Any

from json_merkle_commitment import (
    DisclosedLeaf,
    JSONMerkleCommitter,
    SelectiveDisclosureProof,
    TAG_INT,
    TAG_STR,
    verify_proof,
)


def build_synthetic_manifest_json(n_services: int = 32, seed: int = 20261214) -> dict[str, Any]:
    """Generate a synthetic multi-service deployment attestation JSON (non-PHI)."""
    rng = random.Random(seed)
    services = []
    for idx in range(n_services):
        services.append(
            {
                "service_id": f"svc-{idx:04d}",
                "tier": rng.choice(["compute", "storage", "gateway", "indexer"]),
                "replicas": rng.randint(1, 16),
                "cpu_quota": round(rng.uniform(0.5, 8.0), 3),
                "tls_pinned": (idx % 3 != 0),
                "labels": {
                    "region/zone": rng.choice(["us-central/a", "us-east/b", "eu-west/c"]),
                    "release~tag": f"v2.{idx % 7}.{rng.randint(0, 9)}",
                },
                "ports": [8000 + idx, 9000 + idx],
                "rollback_target": None if idx % 5 == 0 else f"rev-{100 + idx}",
            }
        )
    return {
        "schema_version": "attestation-v2",
        "cluster_epoch": 48291,
        "services": services,
        "audit_digest": hashlib.sha256(f"epoch-{seed}-{n_services}".encode("utf-8")).hexdigest(),
    }


def run_tamper_suite(committer: JSONMerkleCommitter, pointers: list[str]) -> dict[str, object]:
    """Verify 8 structural and cryptographic tampering vectors are strictly rejected."""
    valid_proof = committer.prove_paths(pointers, include_container_meta=True)
    root_hex = committer.doc_root_hex
    ok_clean, _ = verify_proof(valid_proof, root_hex)
    assert ok_clean

    d0 = valid_proof.disclosed[0]
    vectors: dict[str, tuple[SelectiveDisclosureProof, str]] = {}

    # 1. Value mutation
    vectors["mutated_value"] = (
        replace(
            valid_proof,
            disclosed=(replace(d0, value_hex=b"tampered".hex()), *valid_proof.disclosed[1:]),
        ),
        root_hex,
    )
    # 2. Type confusion (string vs int)
    alt_tag = TAG_STR if d0.type_tag == TAG_INT else TAG_INT
    vectors["type_tag_confusion"] = (
        replace(valid_proof, disclosed=(replace(d0, type_tag=alt_tag), *valid_proof.disclosed[1:])),
        root_hex,
    )
    # 3. Pointer path tampering
    vectors["pointer_path_swap"] = (
        replace(valid_proof, disclosed=(replace(d0, pointer="/services/0/service_id_x"), *valid_proof.disclosed[1:])),
        root_hex,
    )
    # 4. Salt manipulation
    bad_salt = bytes([int(d0.salt_hex[:2], 16) ^ 0xFF]) + bytes.fromhex(d0.salt_hex[2:])
    vectors["salt_bit_flip"] = (
        replace(valid_proof, disclosed=(replace(d0, salt_hex=bad_salt.hex()), *valid_proof.disclosed[1:])),
        root_hex,
    )
    # 5. Leaf index swap / duplicate index
    vectors["duplicate_leaf_index"] = (
        replace(
            valid_proof,
            disclosed=(
                d0,
                replace(valid_proof.disclosed[1], index=d0.index),
                *valid_proof.disclosed[2:],
            ),
        ),
        root_hex,
    )
    # 6. Leaf count inflation
    vectors["forged_leaf_count"] = (replace(valid_proof, leaf_count=valid_proof.leaf_count + 1), root_hex)
    # 7. Trailing unconsumed co-path hash injection
    vectors["extra_copath_hash"] = (
        replace(valid_proof, co_path_hashes=(*valid_proof.co_path_hashes, "00" * 32)),
        root_hex,
    )
    # 8. Wrong expected document root
    bad_root = ("ff" if not root_hex.startswith("ff") else "00") + root_hex[2:]
    vectors["wrong_document_root"] = (valid_proof, bad_root)

    blocked = 0
    results: dict[str, bool] = {}
    for name, (bad_p, tgt_root) in vectors.items():
        accepted, _ = verify_proof(bad_p, tgt_root)
        results[name] = not accepted
        if not accepted:
            blocked += 1
    return {"total_vectors": len(vectors), "blocked_count": blocked, "vectors_blocked": results}


def run_benchmark(seed: int = 20261214) -> dict[str, object]:
    t0 = time.perf_counter()
    doc_seed = hashlib.sha256(f"opa-crypto-verif-0004-{seed}".encode("utf-8")).digest()
    rows = []

    for n_services, k_list in ((4, (1, 4)), (16, (1, 4, 16)), (48, (1, 8, 32, 64))):
        doc = build_synthetic_manifest_json(n_services=n_services, seed=seed)
        full_bytes = len(json.dumps(doc, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))

        tc0 = time.perf_counter()
        committer = JSONMerkleCommitter(doc, doc_seed)
        commit_ms = round((time.perf_counter() - tc0) * 1000.0, 3)

        scalar_ptrs = [
            lf.pointer
            for lf in committer.leaves
            if lf.type_tag in (0, 1, 2, 3, 4) and lf.pointer != ""
        ]
        rng = random.Random(seed + n_services)
        shuffled_ptrs = list(scalar_ptrs)
        rng.shuffle(shuffled_ptrs)

        for k in k_list:
            chosen = shuffled_ptrs[: min(k, len(shuffled_ptrs))]

            tp0 = time.perf_counter()
            mproof = committer.prove_paths(chosen, include_container_meta=False)
            prove_ms = round((time.perf_counter() - tp0) * 1000.0, 3)

            tv0 = time.perf_counter()
            ok, rec = verify_proof(mproof, committer.doc_root_hex)
            verify_ms = round((time.perf_counter() - tv0) * 1000.0, 3)
            assert ok and len(rec) == len(chosen)

            naive_proofs = committer.prove_paths_naive_per_leaf(chosen)
            naive_hashes = sum(len(np_.co_path_hashes) for np_ in naive_proofs)
            naive_bytes = sum(np_.byte_size() for np_ in naive_proofs)

            multi_hashes = len(mproof.co_path_hashes)
            multi_bytes = mproof.byte_size()
            hash_red_pct = round(100.0 * (naive_hashes - multi_hashes) / max(1, naive_hashes), 2)
            byte_red_pct = round(100.0 * (naive_bytes - multi_bytes) / max(1, naive_bytes), 2)

            rows.append(
                {
                    "n_services": n_services,
                    "total_leaves": len(committer.leaves),
                    "full_json_bytes": full_bytes,
                    "disclosed_paths": len(chosen),
                    "commit_ms": commit_ms,
                    "prove_ms": prove_ms,
                    "verify_ms": verify_ms,
                    "naive_hash_count": naive_hashes,
                    "multipath_hash_count": multi_hashes,
                    "hash_reduction_pct": hash_red_pct,
                    "naive_proof_bytes": naive_bytes,
                    "multipath_proof_bytes": multi_bytes,
                    "proof_byte_reduction_pct": byte_red_pct,
                }
            )

    # Run 8-vector tamper test suite on the largest document
    large_doc = build_synthetic_manifest_json(n_services=48, seed=seed)
    large_c = JSONMerkleCommitter(large_doc, doc_seed)
    tamper_summary = run_tamper_suite(
        large_c,
        ["/services/0/service_id", "/services/0/replicas", "/services/0/ports/0", "/cluster_epoch"],
    )
    wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "seed": seed,
        "wall_clock_ms": wall_ms,
        "tamper_suite": tamper_summary,
        "results": rows,
    }


if __name__ == "__main__":
    print(json.dumps(run_benchmark(), indent=2))
