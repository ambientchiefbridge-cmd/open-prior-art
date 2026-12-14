# Selective-Disclosure Redactable JSON Document Commitments Using Canonical Path-Keyed Salted Merkle Leaves

**Disclosure ID:** `crypto-verif-0004`  
**Domain Track:** `crypto-verif`  
**CPC Classifications:** `G06F 21/60`, `H04L 9/32`

## Problem Statement & Closest Prior Art

Signed JSON payloads are ubiquitous in software supply-chain attestations, service manifests, audit logs, and telemetry envelopes. When a verifier or downstream auditor only requires three fields out of a nested sixty-field JSON manifest, conventional signature schemes (`JWS` or canonical JSON hashing) force an all-or-nothing trade-off: transmitting the entire plaintext document exposes unrelated operational topology, internal routing metadata, and confidential configuration settings, whereas redacting fields naively invalidates the cryptographic signature over the payload.

Attempts to add field-level Merkle redaction to arbitrary JSON documents fail in practice when four subtle vulnerabilities are overlooked:

1. **Key-Order and Pointer-Escaping Ambiguity:** JSON objects have unordered member keys, so serializing keys in insertion order breaks verification across parsers. Worse, joining keys with raw `/` characters makes `{"a/b": "x"}` indistinguishable from `{"a": {"b": "x"}}`, allowing path-confusion attacks unless strict RFC 6901 `~0`/`~1` escaping is enforced before sorting.
2. **Type-Confusion and Empty-Container Collisions:** Hashing raw stringified scalars without explicit type tags collapses `1`, `true`, `"1"`, and `1.0`—and in Python, `isinstance(True, int)` is `True`—while flattening only scalar leaves leaves `{}` and `[]` invisible and unprovable without container anchors.
3. **Dictionary Preimage Attacks on Low-Entropy Fields:** Unsalted leaf hashes over booleans (`true`/`false`), small integers, or bounded region strings let an eavesdropper brute-force every redacted sibling hash in microseconds directly from a leaked co-path digest.
4. **Duplicate-Tail Second-Preimage Flaws and Multi-Path Bloat:** Binary Merkle implementations that duplicate an odd trailing node violate structural uniqueness (`N` vs `N+1` leaves share identical roots unless `leaf_count` is bound and odd nodes are promoted directly), while issuing separate single-path proofs for `k` disclosed leaves transmits redundant internal sibling hashes (`O(k log N)` instead of deduplicated multi-proof co-paths).

Published literature investigates zero-knowledge digital credential disclosure, lattice-based decentralized identifiers, supply-chain provenance proofs, recursive state-evolution ZKPs, and federated intrusion auditability without uniting strict RFC 6901 canonical leaf flattening with typed container anchors, domain-separated per-path HMAC leaf salts, odd-node promotion without tail duplication, and deduplicated multi-path proof verification in pure standard-library cryptography. *BLS-MT-ZKP: A novel approach to selective disclosure of claims from digital credentials* (2024, http://arxiv.org/abs/2402.15447v3) combines BLS signatures with flat claim Merkle trees and zero-knowledge proofs rather than hierarchical RFC 6901 JSON container-anchor commitments with multi-path sibling elision. *Quantum-Safe Aadhaar: A Decentralized Multi-Chain KYC System Using Ring-LWE DIDs using did:pqie* (2026, https://doi.org/10.21203/rs.3.rs-9980589/v1) focuses on Ring-LWE decentralized identity keys across blockchains rather than redactable structured JSON documents. *OreProof: Verifiable Provenance with Limited Disclosure for Critical-Minerals Supply Chains Using Zero-Knowledge Proofs* (2026, http://arxiv.org/abs/2609.00340v1) builds custom SNARK provenance circuits rather than schema-agnostic JSON pointer Merkle redaction. *HeRZ: Hierarchical Recursive Zero-Knowledge Verification for Canonical and Auditable Asset-State Evolution in Blockchain-Cyber-Physical Systems* (2026, https://doi.org/10.3390/s26196226) proves temporal ledger trajectory validity via recursive ZKPs rather than lightweight SHA-256 selective-disclosure JSON trees. *FL-BC-IDS: Evidence-Native Privacy-Aware Hierarchical Federated Intrusion Detection for the Internet of Vehicles* (2026, https://doi.org/10.3390/s26175400) logs federated model evidence on-chain rather than verifying arbitrary subsets of redacted JSON trees with structural array-bounds checking.

This disclosure specifies and enables **`JSONMerkleCommitter`**, **`canonicalize_json_leaves`**, and **`verify_proof`**, combining four deterministic security mechanisms: (1) strict RFC 6901 escaped pointer canonicalization with `7` explicit binary type tags (`0x00..0x04` scalars plus `0x05` object child-count and `0x06` array length structural anchors) sorted by `(pointer_utf8, type_tag)`; (2) independent 16-byte per-leaf salts derived via `HMAC-SHA256(doc_seed, "OPA-JSON-SALT-V1|" || idx || pointer)` bound inside domain-separated `SHA-256` leaf (`\x00`), node (`\x01`), and leaf-count-bound root (`\x02`) hashes; (3) lone odd-node direct promotion without tail duplication; and (4) a minimal deduplicated multi-path prover and strict verifier checking monotonic index order, array index bounds against disclosed container anchors, zero unconsumed co-path hashes, and constant-time root comparison.

## Detailed Technical Architecture

![Selective-Disclosure Redactable JSON Merkle Commitment Architecture](diagrams/architecture.svg)

Document commitment and selective verification operate across four deterministic stages:

1. **RFC 6901 Canonicalization & Typed Structural Anchors (`canonicalize_json_leaves`):** Recursive traversal assigns every node its exact RFC 6901 JSON Pointer (`""` for document root, escaping `~` as `~0` and `/` as `~1`). Dictionaries emit a `TAG_OBJ_META` (`0x05`) anchor storing big-endian `uint32(len(obj))` and iterate keys in sorted UTF-8 order; lists emit a `TAG_ARR_META` (`0x06`) anchor storing `uint32(len(arr))` and iterate elements sequentially. Scalars enforce `bool` before `int`, reject non-finite floats (`NaN`, `Inf`), normalize `-0.0` to `0.0` via big-endian IEEE-754 `struct.pack(">d")`, and tag `None` (`0x00`), `bool` (`0x01`), `int` (`0x02`), `float` (`0x03`), and UTF-8 `str` (`0x04`). Sorting all collected `CanonicalLeaf` records by `(pointer.encode("utf-8"), type_tag)` guarantees complete invariance to object key ordering.
2. **Independent Salted Leaf Commitments & No-Duplication Tree (`JSONMerkleCommitter`):** Each leaf at canonical index `idx` receives a `16`-byte cryptographic salt derived deterministically from a `>= 16`-byte secret `doc_seed` via `HMAC-SHA256`. The leaf commitment hashes `b"\x00JSON-LEAF-V1" || uint32(idx) || uint32(len(ptr)) || ptr || type_tag || uint32(len(val)) || val || uint32(len(salt)) || salt`. Because both `idx`, `ptr`, and `salt` bind inside the leaf preimage, moving a value between pointers or documents fails immediately, and low-entropy booleans or enums remain hidden from dictionary searches. Internal pairs combine via `SHA256(b"\x01JSON-NODE-V1" || left || right)`, while an odd node at the end of any tree level promotes directly to the next level without hashing against a duplicate copy of itself. Finally, `doc_root = SHA256(b"\x02JSON-ROOT-V1" || uint32(leaf_count) || merkle_root)`, preventing tree-truncation and extension ambiguities.
3. **Deduplicated Multi-Path Selective-Disclosure Prover (`prove_paths`):** Given an arbitrary list of disclosed JSON Pointers (optionally auto-including parent `TAG_OBJ_META` / `TAG_ARR_META` anchors via `include_container_meta=True`), the prover tracks active known node indices bottom-up across every level of `self.levels`. Whenever both left and right children of an internal pair are already reconstructible from disclosed leaves or previously solved subtrees, **zero sibling hashes** are emitted to `co_path_hashes`; only missing opposite-side sibling hashes enter `co_path_hashes`.
4. **Strict Structural & Cryptographic Verifier (`verify_proof`):** Receiving `(leaf_count, disclosed, co_path_hashes)` and `expected_doc_root_hex`, the verifier validates: (a) non-empty `disclosed` list with strictly increasing `index` values in `[0, leaf_count)`; (b) valid RFC 6901 pointer syntax, `16`-byte salts, and well-formed typed `value_hex` payloads; (c) container consistency whenever parent `TAG_ARR_META` or `TAG_OBJ_META` anchors accompany disclosed children (`0 <= elem_idx < arr_len`, canonical decimal index formatting, and non-scalar parent type); (d) bottom-up hash reconstruction over active parent groups `grp = k // 2` ensuring exact consumption of `co_path_hashes` with zero trailing or missing hashes; and (e) constant-time `hmac.compare_digest` verification against `expected_doc_root`.

## Algorithms, Data Structures & Operating Parameters

### Canonical Leaf Encoding & Deduplicated Multi-Proof Verification

```text
Canonical Commitment Construction:
  leaves = sort_by((ptr.encode('utf-8'), type_tag), traverse_rfc6901(doc))
  for idx, (ptr, tag, val_b) in enumerate(leaves):
      salt[idx] = HMAC_SHA256(doc_seed, "OPA-JSON-SALT-V1|" || u32(idx) || ptr)[:16]
      H_0[idx]  = SHA256(0x00 || "JSON-LEAF-V1" || u32(idx) || u32(|ptr|) || ptr || tag || u32(|val_b|) || val_b || 16B salt)
  level = H_0
  while len(level) > 1:
      next_level = [SHA256(0x01 || "JSON-NODE-V1" || level[p] || level[p+1]) if p+1 < len(level) else level[p]
                    for p in range(0, len(level), 2)]
      level = next_level
  doc_root = SHA256(0x02 || "JSON-ROOT-V1" || u32(len(leaves)) || level[0])

Deduplicated Multi-Path Verification (known_map = {idx: H_leaf}, level_len = leaf_count):
  while level_len > 1:
      next_map = {}
      for grp in sorted({k // 2 for k in known_map}):
          p = 2 * grp
          if p + 1 == level_len: next_map[grp] = known_map[p]
          elif p in known_map and (p + 1) in known_map: next_map[grp] = hash_node(known_map[p], known_map[p+1])
          elif p in known_map: next_map[grp] = hash_node(known_map[p], pop_next(co_path))
          else:                next_map[grp] = hash_node(pop_next(co_path), known_map[p+1])
      known_map = next_map; level_len = (level_len + 1) // 2
  require co_path_fully_consumed and constant_time_eq(hash_root(leaf_count, known_map[0]), expected_doc_root)
```

### Operating Parameters & Encoding Layout

| Parameter / Constant | Reference Value | Cryptographic / Structural Role | Constraint |
| --- | --- | --- | --- |
| `DOMAIN_SALT` | `b"OPA-JSON-SALT-V1\|"` | HMAC-SHA256 context separating per-leaf blinding salt derivation | Fixed domain string |
| `DOMAIN_LEAF` / `NODE` / `ROOT` | `\x00JSON-LEAF-V1`, `\x01...`, `\x02...` | Strict 1-byte + tag domain separation blocking cross-level preimages | Disjoint prefixes |
| `Salt Length` | `16` bytes (`128` bits) | Prevents dictionary guessing over low-entropy redacted scalars | Enforced `len == 16` |
| `Scalar Type Tags` | `0x00..0x04` (`null,bool,int,f64,str`) | Prevents type confusion (`1` vs `true` vs `"1"` vs `1.0`) | Exact tag decoding |
| `Container Meta Tags` | `0x05` (`OBJ_META`), `0x06` (`ARR_META`) | Commits object key count and array length (`uint32`) | Bounds checked |
| `Odd-Node Rule` | Direct promotion (zero duplication) | Eliminates trailing-leaf duplication second-preimage ambiguity | `leaf_count` bound in root |

## Worked Example & Reproducible Benchmarks

The benchmark `code/benchmark.py` constructs deterministic (`seed = 20261214`) synthetic multi-service deployment attestation JSON documents (`4`, `16`, and `48` nested service records, yielding `57`, `213`, and `629` canonical leaves across nested dicts, booleans, IEEE-754 floats, `None` nulls, RFC 6901 escaped keys `"region/zone"` and `"release~tag"`, and integer arrays). For each document size, the benchmark measures commitment construction time, proof generation time, verification time, co-path hash counts, and serialized proof byte sizes against independent single-path baseline proofs (`prove_paths_naive_per_leaf`).

Executing `python -B benchmark.py` locally completes in `wall_clock_ms = 15.76 ms` with the following measured results:

| Services (`N`) | Total Leaves | Full JSON (`B`) | Disclosed Paths (`k`) | Commit / Prove / Verify (`ms`) | Naive Hashes | Multi-Proof Hashes | Hash Reduction (`%`) | Naive Proof (`B`) | Multi-Proof (`B`) | Proof Size Reduction (`%`) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `4` | `57` | `957` | `1` | `0.321 / 0.022 / 0.033` | `6` | `6` | `0.00%` | `531` | `531` | `0.00%` |
| `4` | `57` | `957` | `4` | `0.321 / 0.016 / 0.055` | `24` | `15` | `37.50%` | `2,146` | `1,429` | `33.41%` |
| `16` | `213` | `3,351` | `1` | `1.661 / 0.026 / 0.030` | `8` | `8` | `0.00%` | `668` | `668` | `0.00%` |
| `16` | `213` | `3,351` | `4` | `1.661 / 0.023 / 0.051` | `32` | `22` | `31.25%` | `2,678` | `1,891` | `29.39%` |
| `16` | `213` | `3,351` | `16` | `1.661 / 0.038 / 0.125` | `128` | `45` | `64.84%` | `10,873` | `4,727` | `56.53%` |
| `48` | `629` | `9,771` | `1` | `2.739 / 0.049 / 0.031` | `10` | `10` | `0.00%` | `816` | `816` | `0.00%` |
| `48` | `629` | `9,771` | `8` | `2.739 / 0.057 / 0.094` | `76` | `46` | `39.47%` | `6,241` | `3,958` | `36.58%` |
| `48` | `629` | `9,771` | `32` | `2.739 / 0.091 / 0.256` | `306` | `111` | `63.73%` | `25,104` | `10,830` | `56.86%` |
| `48` | `629` | `9,771` | `64` | `2.739 / 0.146 / 0.444` | `614` | `168` | `72.64%` | `50,336` | `17,997` | `64.25%` |

On the `629`-leaf manifest (`9,771` bytes), verifying `1` field transmits `816` bytes (`91.6%` smaller than transmitting the full document) in `0.031 ms`. As multiple paths are disclosed together (`k = 8`, `32`, `64`), deduplicating shared internal nodes cuts co-path hashes from `614` down to `168` (**`72.64%` hash reduction**) and serialized proof size from `50,336` bytes down to `17,997` bytes (**`64.25%` byte reduction**), verifying all `64` claims in `0.444 ms`. In parallel, the 8-vector structural and cryptographic tamper suite blocks **`8/8`** (`100%`) attack mutations (`mutated_value`, `type_tag_confusion`, `pointer_path_swap`, `salt_bit_flip`, `duplicate_leaf_index`, `forged_leaf_count`, `extra_copath_hash`, and `wrong_document_root`).

## Edge Cases & Failure Modes

1. **Slash- and Tilde-Containing Object Keys (`/a/b` vs `/a~1b`):** Keys like `"region/zone"` and `"release~tag"` collide with nested object paths under naive `/` joins. Enforcing RFC 6901 `~` -> `~0` and `/` -> `~1` escaping keeps `"a/b"` at `/a~1b` strictly separated from `{"a": {"b": ...}}` at `/a/b`.
2. **Type-Confusion Attacks Across Scalars and Empty Containers:** Because `bool` subclasses `int` in Python and JSON omits distinct runtime tags inside untyped leaf strings, `{"x": 1}`, `{"x": true}`, `{"x": "1"}`, `{"x": 1.0}`, `{"x": []}`, and `{"x": {}}` are assigned explicit 1-byte tags `0x00..0x06`, producing `6` distinct document roots and failing cross-type replay in `verify_proof`.
3. **Odd Leaf Counts & Trailing-Hash Duplication Preimages:** Classic naive trees that clone the rightmost node on odd levels allow equivalent proofs for `N` vs `N+1` leaves when the last pair duplicates. Promoting lone odd nodes directly and committing `uint32(leaf_count)` inside `doc_root` eliminates this ambiguity across all odd leaf counts (`1, 3, 5, 7, 11, 13`, and `57, 213, 629`).
4. **Co-Path Stream Smuggling (`extra_copath_hash` or Forged `leaf_count`):** If a verifier stopped reading `co_path_hashes` once reaching root or ignored `leaf_count`, an attacker could pad unverified bytes or alter array boundaries. `verify_proof` requires `co_idx == len(co_bytes)` upon loop exit and hashes `leaf_count` inside `doc_root`, rejecting both attacks cleanly.
5. **Non-Finite IEEE-754 Floats & Signed Zero (`-0.0`):** `NaN`, `+Inf`, and `-Inf` are invalid JSON and serialize non-portably; `encode_value` rejects non-finite floats upfront and normalizes `-0.0` to `0.0` before big-endian packing so signed zeros never break cross-platform digests.

## Verification Summary

All seven deterministic unit tests in `code/test_json_merkle_commitment.py` passed locally via `python -B -m unittest discover -s . -p "test_*.py" -v` (`Ran 7 tests in 0.053s`, exit code `0`, `OK`):

- `test_key_order_invariance_and_rfc6901_pointer_escaping`: verifies identical document roots across reordered dictionary keys and lossless selective disclosure of keys containing `/` and `~` (`/a~1b`, `/a/b`, `/a/tilde~0k`).
- `test_type_confusion_and_empty_container_separation`: verifies `6` distinct roots across `1`, `True`, `"1"`, `1.0`, `[]`, and `{}` alongside valid array-length `TAG_ARR_META` disclosure.
- `test_selective_disclosure_roundtrip_and_multipath_deduplication`: verifies `16`-path selective disclosure on a `40`-record document passes verification and uses strictly fewer co-path hashes than `16` independent single-path proofs.
- `test_salted_hiding_prevents_dictionary_preimage_matching`: confirms independent `doc_seed` values and distinct leaf paths (`"/a"` vs `"/b"` holding identical strings) produce unlinkable roots and leaf hashes.
- `test_odd_leaf_count_no_duplication_second_preimage`: tests exact selective disclosure across odd and prime leaf counts (`1, 2, 3, 5, 7, 11, 13` fields) using lone-node direct promotion.
- `test_structural_and_cryptographic_tampering_rejected`: confirms `8/8` structural and cryptographic tamper attacks are rejected by `verify_proof`.
- `test_benchmark_determinism_and_multipath_savings`: confirms deterministic counts and `> 40%` hash reduction (`72.64%`) plus `> 30%` proof byte reduction (`64.25%`) at `k = 64` on a `629`-leaf manifest.

## License & AI-Assistance Disclosure

- **Disclosure Specification and Diagrams (`disclosure.md`, `disclosure.pdf`, `diagrams/*.svg`):** Dedicated to the public domain under **CC0-1.0** (Creative Commons Zero 1.0 Universal; see repository `LICENSE-DISCLOSURES`).
- **Reference Implementation, Benchmark, and Unit Tests (`code/*.py`):** Licensed under **Apache-2.0** (Apache License, Version 2.0, including Section 3 explicit patent license grant; see repository `LICENSE`).
- **AI-Assistance Disclosure:** This defensive prior-art specification, SVG architecture diagram, pure-stdlib RFC 6901 canonical leaf flattener, salted Merkle committer, multi-path selective-disclosure prover/verifier, reproducible benchmark, and deterministic unit test suite were drafted and machine-verified with AI assistance (`Gemini 4`) under the Open Prior Art Archive (`ambientchiefbridge-cmd`). All synthetic benchmarks and unit tests executed locally prior to publication, and the disclosure bundle is bound to an independent RFC 3161 timestamp (`timestamp.tsr`).
