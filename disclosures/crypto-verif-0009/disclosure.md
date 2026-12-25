# Deterministic Verifiable Audit-Log Retention Compactor with Cryptographic Erasure Tombstones and Epoch-Chained Merkle Inclusion Preservation

**Disclosure ID:** `crypto-verif-0009`  
**Domain Track:** `crypto-verif`  
**CPC Classifications:** `H04L 9/32`, `G06F 21/64`, `G06F 21/62`

## Problem Statement & Closest Prior Art

Append-only audit and transparency logs must satisfy two conflicting operational rules: historical Merkle roots must stay verifiable indefinitely so auditors can prove that surviving events were never rewritten, while expired payloads must be deleted after their retention period expires. Simple designs fail on one requirement or the other:

1. **Naive Immutable Retention (`naive_immutable_log`):** Retaining every raw payload, salt, and leaf record keeps all Merkle roots valid, yet violates retention ceilings and bloats storage linearly forever. Over a `4,096`-record, `16`-epoch benchmark (`512–1,024 B` synthetic system-audit payloads, `75%` expired, `seed = 20261225`), `naive_immutable_log` consumes `3,568,822 B` after `75%` of records have expired.
2. **Destructive Tree Rebuild (`naive_rebuild_log`):** Deleting expired records and rebuilding a fresh Merkle tree over surviving leaves cuts storage to `990,229 B` (`0.83 ms`), yet invalidates every previously published Merkle root (`naive_rebuild_preserves_root = False`), breaking all prior inclusion proofs and preventing independent verification that un-expired records were not silently modified during compaction.

The automated multi-source prior-art scan (`prior_art_report.json`, scanned `2026-12-25T08:25:52Z`) screened `13` unique indexed references across OpenAlex and arXiv (`source_status.openalex = "ok"`, `source_status.arxiv = "ok"`, `source_status.uspto_patentsview = "skipped_no_api_key"`). It returned `novelty_verdict = "NOVEL_DELTA_CONFIRMED"` with `max_overlap_score = 0.0561` against a duplicate threshold of `0.75`. None of the five closest retrieved references combines salted payload leaf separation, per-epoch Encrypt-then-MAC key shredding, epoch-boundary-constrained RFC 6962 power-of-2 subtree folding into constant-size anchors, and chained signed erasure receipts that keep both current and historical Merkle roots intact:

- *Chameleon Signatures for Patient Privacy: Balancing Immutable Audit Trails with the Right to Erasure in Medical Data Provenance* (OpenAlex, 2023, https://doi.org/10.5281/zenodo.19202245, overlap `0.0561`) relies on chameleon hash trapdoor rewriting rather than standard SHA-256 RFC 6962 trees with immutable roots, salted commitments, key shredding, and folded range-erasure anchors.
- *On Immutable Memory Systems for Artificial Agents: A Blockchain-Indexed Automata-Theoretic Framework Using ECDH-Keyed Merkle Chains* (arXiv, 2025, http://arxiv.org/abs/2506.13246v1, overlap `0.0392`) addresses immutable ECDH-keyed memory chains for software agents without retention-driven payload deletion, erasure tombstones, or subtree folding.
- *Aegon: Auditable AI Content Access with Ledger-Bound Tokens and Hardware-Attested Mobile Receipts* (arXiv, 2026, http://arxiv.org/abs/2604.06693v1, overlap `0.0387`) records tamper-evident licensing transactions using ledger-bound tokens and hardware receipts rather than verifiable post-expiration compaction of Merkle audit trees.
- *The Muted Self: Communal Social Erasure as Real-Time Baseline Erosion* (OpenAlex, 2026, https://doi.org/10.17605/osf.io/eg8t4, overlap `0.0245`) is a non-computational OSF conceptual registration unrelated to cryptographic log compaction or hash-tree proofs.
- *Retrieval Lost to Time: A Typology of Structural Erasure in Intellectual and Political Memory* (OpenAlex, 2025, https://doi.org/10.33774/apsa-2025-79cd6, overlap `0.0239`) is a humanities typology paper unrelated to verifiable storage engines or cryptographic erasure proofs.

This disclosure specifies, implements, and benchmarks `retention_compactor.py`, a pure Python standard-library log compactor that uses only SHA-256, HMAC-SHA256, and HKDF-SHA256. On the epoch-aligned `4,096`-record benchmark (`seed = 20261225`), it cuts storage from `3,845,633 B` (pre-compaction) and `3,568,822 B` (`naive_immutable_log`) to **`975,735 B`** (`-74.63%` vs pre-compaction, `-72.66%` vs `naive_immutable_log`, and `-1.46%` smaller than `naive_rebuild_log`) while preserving `100%` of current and historical Merkle roots, verifying surviving inclusion proofs in `12.0` hashes (`16.31 us`), and verifying folded-subtree erasure proofs in `22.87 us`.

## Detailed Technical Architecture

![Verifiable Audit-Log Retention Compactor Architecture](diagrams/architecture.svg)

`RetentionAuditLog` separates cryptographic payload confidentiality from structural tree integrity using three coordinated components implemented strictly with the Python standard library:

1. **Per-Epoch HKDF Key Schedule and Salted Commitment Separation (`_ensure_epoch_keys`, `append`):** Each epoch `e` derives two independent 32-byte keys from `master_secret` using HKDF-SHA256 (`K_enc[e]` for payload encryption and `K_salt[e]` for deterministic per-entry salt derivation). Each appended event computes a unique 32-byte salt `salt_i = HMAC-SHA256(K_salt[e], "salt:" || uint64(i))`, a salted payload commitment `pcom_i = SHA-256(0x11 || salt_i || payload)`, a canonical metadata digest `meta_i = SHA-256(0x10 || canon_json(i, e, exp, type, len))`, and a domain-separated leaf digest `leaf_i = SHA-256(0x00 || meta_i || pcom_i)`. Payloads are stored encrypted via SHA-256-CTR with an Encrypt-then-MAC `HMAC-SHA256` authentication tag bound to `meta_i`. Deleting `salt_i` and `K_salt[e]` blocks offline dictionary guessing against `pcom_i` even for identical repeated payloads.
2. **Epoch-Boundary-Constrained Power-of-2 Subtree Folding (`compact_expired`, `_collect_maximal_fold_ranges`):** On compaction as of `eff_epoch`, expired live records (`expires_at_epoch <= eff_epoch`) are removed and their ciphertexts, tags, and salts discarded. For any epoch whose maximum expiry is at or before `eff_epoch`, `K_enc[e]` and `K_salt[e]` are popped from `_epoch_keys`, and the one-way fingerprint `key_fp[e] = SHA-256("key-fp-v1:" || K_enc[e])` is recorded in `_shredded_fps` so subsequent checkpoints prove key absence. The compactor then walks the RFC 6962 binary tree decomposition over `[0, tree_size)` and collapses every maximal aligned power-of-2 span `[start, end)` (`end - start = 2^h`, `start % 2^h == 0`) whose leaves are all erased **and** that does not strictly straddle any sealed checkpoint boundary `b` (`start < b < end`). Each collapsed block becomes one `80 B` `PrunedSubtreeAnchor`, replacing all subsumed tombstones and child anchors. Un-folded individually expired leaves remain `176 B` signed `ErasureTombstone` records until their siblings expire, at which point the next compaction coalesces the full aligned range automatically.
3. **Chained Signed Receipts, Checkpoints, and Dual-Mode Proof Verification (`seal_epoch`, `prove_inclusion`, `prove_erasure`, `verify_erasure_proof`):** Every compaction emits an `EpochErasureReceipt` chaining `prev_receipt_hash`, shredded epoch fingerprints, un-folded erased leaf indices, and folded `[start, end)` ranges under `HMAC-SHA256`. Every `seal_epoch()` call emits an `EpochCheckpoint` chaining `prev_checkpoint_hash`, `tree_size`, `merkle_root`, `erasure_chain_head`, and `active_key_fingerprints`. Because no folded anchor ever crosses a checkpoint boundary or contains a surviving leaf, both current and historical Merkle roots stay bit-for-bit identical and provable in `O(log N)` hashes.

## Algorithms, Data Structures & Operating Parameters

### Domain-Separated Hashing and RFC 6962 Decomposition

Every hash primitive carries an explicit single-byte domain tag to prevent second-preimage ambiguity across metadata, payloads, leaves, and internal nodes:

```text
meta_i     = SHA256(0x10 || canonical_json({"e": e, "exp": exp, "i": i, "len": L, "t": type}))
pcom_i     = SHA256(0x11 || salt_i || payload_i)          # 32-byte unique salt_i per entry
leaf_i     = SHA256(0x00 || meta_i || pcom_i)
node(A, B) = SHA256(0x01 || A || B)

# RFC 6962 split for [start, end) with span = end - start >= 2:
k          = 1 << ((span - 1).bit_length() - 1)           # largest power of 2 < span
root(s, e) = node(root(s, s + k), root(s + k, e))
```

When a compaction collapses an aligned power-of-2 block `[s, e)` with no straddling checkpoint boundary `b in (s, e)`, its stored `PrunedSubtreeAnchor` caches `subtree_root = root(s, e)`. Every subsequent call to `prove_inclusion(x)` for a surviving leaf `x` outside `[s, e)` reads `subtree_root` directly in `O(1)` time as its sibling hash without touching any deleted leaf inside `[s, e)`.

### Standalone Proof-of-Erasure Validation

`verify_erasure_proof(proof, checkpoint, verify_mac_key)` runs five deterministic checks offline with zero access to the live log:

1. Recomputes `checkpoint_hash` and validates `checkpoint_mac` under `verify_mac_key`.
2. Walks `proof.receipt_chain_tail` validating every `prev_receipt_hash` link, receipt hash, and `receipt_mac`, confirming the chain terminates at `checkpoint.erasure_chain_head` and contains `proof.receipt`.
3. Rejects premature erasure (`proof.erased_at_epoch < proof.expires_at_epoch`).
4. When `epoch_key_shredded` is `True`, asserts `epoch_key_fingerprint` is present in `proof.receipt.shredded_key_fingerprints` and absent from `checkpoint.active_key_fingerprints`.
5. In `tombstone` mode, checks the tombstone MAC, leaf digest equality, membership in `receipt.erased_leaf_indices`, and RFC 6962 inclusion proof against `checkpoint.merkle_root`. In `folded_subtree` mode, checks `anc.start <= proof.index < anc.end`, `anc.erased_at_epoch >= anc.max_expires_at_epoch`, range membership in `receipt.folded_ranges`, and RFC 6962 subtree range path against `checkpoint.merkle_root`.

### Serialized Record Structures and Defaults

| Artifact / Parameter | Size / Default | Role |
| --- | --- | --- |
| `LiveRecord` | `156 B + len(type) + len(ct)` | Encrypted payload, tag, salt, hashes, TTL metadata |
| `ErasureTombstone` | `176 B` fixed | Individual erased un-folded leaf proof record |
| `PrunedSubtreeAnchor` | `80 B` fixed | Folded aligned `[start, end)` range replacing `2^h` leaves |
| `EpochErasureReceipt` | `len(body) + 64 B` | Chained signed record of one compaction batch |
| `EpochCheckpoint` | `len(body) + 64 B` | Chained signed root, erasure head, active key list |
| `master_secret` / `signing_key` | `>= 16 B` (`32 B` used) | HKDF root secret and HMAC signing key |
| `ttl_epochs` | `>= 1` | Retention horizon (`expires_at_epoch = epoch + ttl`) |

## Worked Example & Reproducible Benchmarks

`generate_synthetic_workload` generates `4,096` synthetic audit events across `16` epochs (`256` events per epoch) with random payload sizes in `[512, 1024]` bytes across four generic event types (`config_update`, `artifact_release`, `job_dispatch`, `telemetry_flush`). In `epoch_aligned_75pct_expired` (`seed = 20261225`), epochs `0..11` (`3,072` records, `75%`) expire by epoch `16` while epochs `12..15` (`1,024` records) survive. In `mixed_ttl_partial_subtrees` (`seed = 20261226`), `75%` of entries inside every epoch expire immediately (`ttl = 1`) while `25%` (`j % 4 == 0`) survive (`ttl = 20`), preventing full-epoch key shredding and stressing partial-subtree tombstones.

Running `python -B disclosures/crypto-verif-0009/code/benchmark.py` produced:

| Scenario / Metric | `epoch_aligned_75pct_expired` | `mixed_ttl_partial_subtrees` |
| --- | ---: | ---: |
| Total / Expired / Surviving Records | `4,096` / `3,072` / `1,024` | `4,096` / `3,072` / `1,024` |
| Pre-Compaction Bytes | `3,845,633 B` | `3,853,484 B` |
| `naive_immutable_log` Bytes | `3,568,822 B` | `3,576,673 B` |
| `naive_rebuild_log` Bytes (Breaks Roots) | `990,229 B` | `992,394 B` |
| Compactor Post-Compact Bytes | `975,735 B` | `1,256,270 B` |
| Reduction vs Pre-Compact / Immutable | `-74.63%` / `-72.66%` | `-67.40%` / `-64.88%` |
| Overhead vs `naive_rebuild_log` | `-1.46%` (smaller) | `+26.59%` |
| Root & Historical Roots Preserved | `True` / `True` | `True` / `True` |
| `naive_rebuild_log` Root Preserved | `False` | `False` |
| Compaction Time / Naive Rebuild Time | `8.07 ms` / `0.83 ms` | `183.87 ms` / `1.26 ms` |
| Avg Inclusion Proof Hashes / Verify | `12.0` / `16.31 us` | `12.0` / `34.59 us` |
| Avg Erasure Proof Verify (`100` sampled) | `22.87 us` (`folded_subtree`) | `231.68 us` (`tombstone`) |
| Post-Compact Live / Tomb. / Anchors / Keys | `1,024` / `0` / `12` / `4` | `1,024` / `1,024` / `1,024` / `16` |

Two structural behaviors explain the contrast between scenarios. In `epoch_aligned_75pct_expired`, folding eliminates all `3,072` expired leaves into just `12` anchors (`960 B`), `0` tombstones, `1` receipt (`1,231 B`), and `4` active epoch keys (`256 B`), yielding a total footprint `1.46%` smaller than `naive_rebuild_log` (which stores a flat `32 B` leaf array alongside live records) while preserving every historical root. In `mixed_ttl_partial_subtrees`, every `4`-leaf stride contains `1` surviving record (`j % 4 == 0`), so folding stops at `1,024` aligned size-2 pair anchors `[4k+2, 4k+4)` plus `1,024` individual tombstones at `4k+1` (`180,224 B`), holding `26.59%` overhead relative to root-breaking rebuilds while still cutting `64.88%` versus immutable retention and maintaining `12.0`-hash proofs.

## Edge Cases & Failure Modes

1. **Coalescing Across Partial Epochs Once Peers Expire:** If leaves `0..4` expire while `5..7` remain live inside a sealed boundary at `8`, compaction folds `[0, 4)` and keeps `4` as a signed tombstone. Once `5..7` expire later, the next compaction automatically coalesces `[0, 4)`, tombstone `4`, and `5..7` into a single `[0, 8)` anchor while keeping prior checkpoints unchanged.
2. **Boundary-Straddling Fold Prevention:** Because `_collect_maximal_fold_ranges` forbids folding any `[start, end)` containing a sealed `checkpoint.tree_size` strictly between `start` and `end`, proofs generated against historical checkpoints never lose required internal split nodes.
3. **Identical Payload Dictionary Attacks:** Two appends carrying the exact byte payload `b"identical-event-payload"` produce distinct `salt`, `payload_commit`, and `leaf_hash` values, preventing correlation across records or brute-force dictionary probes after salt deletion.
4. **Tamper, Premature Erasure, and Key-Mismatch Detection:** Modifying one hex byte in an inclusion sibling hash fails `verify_inclusion_proof`; backdating `erased_at_epoch` below `expires_at_epoch` fails `verify_erasure_proof`; supplying a different verification key rejects checkpoint, receipt, and tombstone MACs.
5. **Symmetric MAC Key Scope Limitation:** The reference implementation uses `HMAC-SHA256` with a shared `signing_key` to stay strictly within the Python standard library. Production deployments requiring third-party non-repudiation should substitute an asymmetric signature scheme (such as Ed25519) for `checkpoint_mac`, `receipt_mac`, and `tombstone_mac`, keeping all tree, salt, and anchor logic unchanged.
6. **Single-Entry and Validation Guards:** Single-leaf logs emit empty `steps = ()` inclusion proofs and verify cleanly before and after tombstone erasure. Constructors reject secrets shorter than `16 B`, negative `start_epoch`, non-positive `ttl_epochs`, and backward `as_of_epoch` calls via `ValueError`.

## Verification Summary

All tests and benchmarks executed locally on Python `3.14.3` using strictly the Python standard library (zero third-party dependencies):

- `python -B -m unittest discover -s disclosures/crypto-verif-0009/code -p "test_*.py" -v`: **`Ran 6 tests in 0.051s -- OK`**, verifying:
  - `test_append_decrypt_checkpoint_and_inclusion_roundtrip` (`19`-leaf non-power-of-2 RFC 6962 parity, `<= 5`-hash proofs)
  - `test_epoch_erasure_preserves_roots_and_shreds_keys` (root invariance across all historical checkpoints, `KeyError` on erased read, shredded keys, folded-subtree erasure proofs)
  - `test_mixed_ttl_tombstones_fold_once_remaining_entries_expire` (`[0, 4)` folded + tombstone `4` initially, automatic coalescing to `[0, 8)` once peers expire)
  - `test_tamper_premature_erasure_and_salted_commit_uniqueness` (distinct salted digests for identical payloads, rejected flipped sibling hash, rejected premature erasure, rejected wrong MAC key)
  - `test_storage_reduction_exceeds_sixty_percent` (`> 65%` reduction with `0` tombstones, `6` anchors, `2` active epoch keys)
  - `test_single_entry_edge_case_and_input_validation` (1-leaf proof, tombstone erasure, `ValueError` guards)
- `python -B disclosures/crypto-verif-0009/code/benchmark.py`: verified exact metrics tabulated above for both `epoch_aligned_75pct_expired` (`seed = 20261225`) and `mixed_ttl_partial_subtrees` (`seed = 20261226`).
- `tools/verify_disclosure.py` (`Gate A`, `Gate B`, `Gate C`): confirms isolated `unittest` execution, `prior_art_report.json` (`NOVEL_DELTA_CONFIRMED`), SVG integrity, safety/exclusion scans, multi-page PDF integrity, RFC 3161 `.tsr` digest binding, and exact SHA-256 entries in `manifest.json`.

## License & AI-Assistance Disclosure

- **Technical Specification and Diagram (`disclosure.md`, `diagrams/architecture.svg`):** Dedicated to the public domain under **CC0 1.0 Universal (`CC0-1.0`)**.
- **Reference Implementation, Benchmark, and Unit Tests (`code/*.py`):** Licensed under the **Apache License, Version 2.0 (`Apache-2.0`)**, including its express patent grant.
- **AI-Assistance Disclosure:** Drafted, implemented, and verified with assistance from **Gemini 4** (`gemini-4-neon`). Every unit test, cryptographic benchmark measurement, and cited reference URL was executed and verified locally against the committed bundle files before publication.
