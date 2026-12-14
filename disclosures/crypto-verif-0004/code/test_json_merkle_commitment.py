# Copyright 2026 Ambient Chief Bridge / Open Prior Art Archive
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Deterministic verification suite for redactable JSON Merkle commitments."""
from __future__ import annotations

import hashlib
import unittest

from benchmark import run_benchmark
from json_merkle_commitment import (
    JSONMerkleCommitter,
    TAG_ARR_META,
    TAG_OBJ_META,
    verify_proof,
)


class TestJSONMerkleCommitment(unittest.TestCase):
    def test_key_order_invariance_and_rfc6901_pointer_escaping(self) -> None:
        seed = hashlib.sha256(b"seed-order-test").digest()
        doc_a = {
            "z": 1,
            "a/b": "slash-key",
            "a": {"b": "nested-key", "tilde~k": True},
        }
        doc_b = {
            "a": {"tilde~k": True, "b": "nested-key"},
            "a/b": "slash-key",
            "z": 1,
        }
        c_a = JSONMerkleCommitter(doc_a, seed)
        c_b = JSONMerkleCommitter(doc_b, seed)
        self.assertEqual(c_a.doc_root_hex, c_b.doc_root_hex)
        proof = c_a.prove_paths(["/a~1b", "/a/b", "/a/tilde~0k"])
        ok, vals = verify_proof(proof, c_a.doc_root_hex)
        self.assertTrue(ok)
        self.assertEqual(vals["/a~1b"], "slash-key")
        self.assertEqual(vals["/a/b"], "nested-key")
        self.assertEqual(vals["/a/tilde~0k"], True)

    def test_type_confusion_and_empty_container_separation(self) -> None:
        seed = hashlib.sha256(b"seed-types").digest()
        docs = [
            {"x": 1},
            {"x": True},
            {"x": "1"},
            {"x": 1.0},
            {"x": []},
            {"x": {}},
        ]
        roots = [JSONMerkleCommitter(d, seed).doc_root_hex for d in docs]
        self.assertEqual(len(set(roots)), len(docs))

        arr_c = JSONMerkleCommitter({"items": [10, 20, 30]}, seed)
        p_meta = arr_c.prove_paths(["/items", "/items/1"])
        ok, vals = verify_proof(p_meta, arr_c.doc_root_hex)
        self.assertTrue(ok)
        self.assertEqual(vals["/items"], 3)
        self.assertEqual(vals["/items/1"], 20)
        self.assertEqual(arr_c.leaves[arr_c.ptr_to_idx["/items"]].type_tag, TAG_ARR_META)
        self.assertEqual(arr_c.leaves[arr_c.ptr_to_idx[""]].type_tag, TAG_OBJ_META)

    def test_selective_disclosure_roundtrip_and_multipath_deduplication(self) -> None:
        seed = hashlib.sha256(b"seed-dedup").digest()
        doc = {f"k{i:02d}": {"v": i, "tag": f"t-{i}"} for i in range(40)}
        c = JSONMerkleCommitter(doc, seed)
        targets = [f"/k{i:02d}/v" for i in range(16)]
        mp = c.prove_paths(targets)
        ok, vals = verify_proof(mp, c.doc_root_hex)
        self.assertTrue(ok)
        for i in range(16):
            self.assertEqual(vals[f"/k{i:02d}/v"], i)
        naive = c.prove_paths_naive_per_leaf(targets)
        self.assertLess(len(mp.co_path_hashes), sum(len(x.co_path_hashes) for x in naive))

    def test_salted_hiding_prevents_dictionary_preimage_matching(self) -> None:
        seed1 = hashlib.sha256(b"doc-seed-one").digest()
        seed2 = hashlib.sha256(b"doc-seed-two").digest()
        doc1 = {"secret_flag": True, "public_id": "node-1"}
        doc2 = {"secret_flag": True, "public_id": "node-1"}
        c1 = JSONMerkleCommitter(doc1, seed1)
        c2 = JSONMerkleCommitter(doc2, seed2)
        self.assertNotEqual(c1.doc_root_hex, c2.doc_root_hex)
        # Even within the same document, identical scalar values at different paths yield distinct leaf hashes
        doc_dup = {"a": "same", "b": "same"}
        cd = JSONMerkleCommitter(doc_dup, seed1)
        h_a = cd.levels[0][cd.ptr_to_idx["/a"]]
        h_b = cd.levels[0][cd.ptr_to_idx["/b"]]
        self.assertNotEqual(h_a, h_b)

    def test_odd_leaf_count_no_duplication_second_preimage(self) -> None:
        seed = hashlib.sha256(b"seed-odd").digest()
        for n_fields in (1, 2, 3, 5, 7, 11, 13):
            doc = {f"f{i}": i for i in range(n_fields)}
            c = JSONMerkleCommitter(doc, seed)
            ptrs = [f"/f{i}" for i in range(0, n_fields, 2)]
            proof = c.prove_paths(ptrs, include_container_meta=True)
            ok, vals = verify_proof(proof, c.doc_root_hex)
            self.assertTrue(ok)
            for p in ptrs:
                self.assertEqual(vals[p], doc[p[1:]])

    def test_structural_and_cryptographic_tampering_rejected(self) -> None:
        b = run_benchmark(seed=20261214)
        tamper = b["tamper_suite"]
        self.assertEqual(tamper["blocked_count"], tamper["total_vectors"])  # type: ignore[index]
        self.assertEqual(tamper["total_vectors"], 8)  # type: ignore[index]

    def test_benchmark_determinism_and_multipath_savings(self) -> None:
        b1 = run_benchmark(seed=20261214)
        b2 = run_benchmark(seed=20261214)
        strip_times = lambda rows: [
            {k: v for k, v in r.items() if not k.endswith("_ms")} for r in rows
        ]
        self.assertEqual(strip_times(b1["results"]), strip_times(b2["results"]))  # type: ignore[arg-type]
        self.assertEqual(b1["tamper_suite"], b2["tamper_suite"])
        rows = b1["results"]  # type: ignore[assignment]
        largest_k64 = rows[-1]  # type: ignore[index]
        self.assertGreater(float(largest_k64["hash_reduction_pct"]), 40.0)
        self.assertGreater(float(largest_k64["proof_byte_reduction_pct"]), 30.0)


if __name__ == "__main__":
    unittest.main()
