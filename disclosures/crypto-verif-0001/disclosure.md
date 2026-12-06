# Dual-Anchor Append-Only Transparency Log Combining Consistency-Proof Merkle Mountain Ranges with Detached RFC 3161 Checkpoints

**Disclosure ID:** `crypto-verif-0001`  
**Domain Track:** `crypto-verif`  
**CPC Classifications:** `H04L 9/32`, `G06F 21/64`

## Problem Statement & Closest Prior Art

Software supply chains, build pipelines, certificate authorities, and audit subsystems rely on append-only transparency logs to detect retroactive entry deletion or silent trace modification. Single-operator logs break down under two practical failure modes. First, if an attacker compromises the operator signing key, the attacker can sign two conflicting trees at the same size (a split-view attack) or rewrite historical entries and present a freshly signed root to isolated clients. Second, grounding checkpoints on public blockchains introduces fee volatility, block-confirmation delays, and ledger governance friction that many enterprise and scientific archives cannot accept.

Recent literature addresses adjacent auditability gaps without resolving this exact combination. *Hallucination-Aware Audit Gate (HAAG): Observable-Only Action Gating for AI Agents* (2026, https://doi.org/10.5281/zenodo.18153169) gates agent actions using cryptographic logs, while *The Log is the Agent: Event-Sourced Reactive Graphs for Auditable, Forkable Agentic Systems* (2026, http://arxiv.org/abs/2605.21997v1) treats an append-only log as the canonical state store, yet neither pairs Merkle Mountain Range (MMR) append-only consistency proofs with independent RFC 3161 checkpoints to catch split-view forks under a leaked operator key. *Bridge Contract for Agent Session Governance* (2026, https://doi.org/10.5281/zenodo.24409592) and *Auditability Is Not One Property: Rule Overlap, Behavioural Agreement, and Composition in Reinforcement Learning* (2026, http://arxiv.org/abs/2609.28581v1) formalize governance contracts and trace predicates without specifying compact post-order dyadic extension proofs. *Cryptographically auditable quantum entropy for cloud HSMs and KMS* (2026, https://doi.org/10.1007/s10791-026-09994-y) audits hardware randomness sources rather than log consistency across third-party timestamps.

This disclosure specifies and enables a dual-anchor transparency architecture that combines four deterministic guarantees in one lightweight runtime: (1) a post-order MMR with domain-separated leaf-index and node-height commitments supporting `O(1)` amortized appends and historical root queries; (2) canonical `O(log N)` inclusion and dyadic consistency proofs whose tree structure and branch directions are derived solely from integer indices `(leaf_idx, tree_size)` and `(old_size, new_size)`, eliminating caller-supplied orientation hints; (3) dual-anchor checkpointing that binds each operator-signed `Checkpoint` into a detached ASN.1 DER RFC 3161 `TimeStampResp` carrying a SHA-256 `MessageImprint`, monotonic `serialNumber`, `genTime`, and `nonce`; and (4) a stateful `SplitViewMonitor` that detects stolen-key same-size forks, historical leaf rewrites, epoch or size rollbacks, timestamp regressions, and forged timestamp tokens.

## Detailed Technical Architecture

![Dual-Anchor Append-Only MMR Transparency Log and Split-View Detection Architecture](diagrams/architecture.svg)

The system separates log maintenance, independent timestamp anchoring, client proof checking, and split-view witnessing into four decoupled components:

1. **Append-Only MMR Engine (`MerkleMountainRange`):** Entries enter sequentially through `append(payload)`. Each entry receives a zero-based index `i` and a leaf digest committing to both `i` and `payload`. The engine stores nodes in append-only post-order (`nodes: list[MMRNode]`) and maintains an active mountain stack `_stack`. Whenever the top two mountains share the same height `h`, the engine pops both nodes, constructs a parent node at height `h + 1`, appends it to `_nodes`, and pushes the parent onto `_stack`. Because every merge strictly pairs two equal-height mountains, the post-order array preserves all historical subtrees permanently without mutating prior nodes, satisfying `len(nodes) == 2 * N - popcount(N)` after `N` appends.
2. **Dual-Anchor Checkpoint Pipeline (`TransparencyLogOperator` and `DeterministicTSA`):** Periodically, the operator calls `sign_checkpoint(issued_at_utc)` to increment a monotonic `epoch`, sample `tree_size` and `mmr_root_hex`, serialize the checkpoint body using canonical sorted-key UTF-8 JSON, and compute the operator authenticator over the domain tag `OPA_CKPT_OP_V1|`. Next, `issue_anchored_checkpoint` hashes the operator-signed checkpoint under `OPA_CKPT_TSA_V1|` to form a 32-byte commitment and requests an ASN.1 DER RFC 3161 `TimeStampResp` from an external or local TSA. The checkpoint plus detached `.tsr` forms an `AnchoredCheckpoint` that any verifier can audit offline without contacting the operator again.
3. **Zero-Hint Inclusion and Consistency Verifiers:** `MerkleMountainRange.inclusion_proof(leaf_index, tree_size)` extracts the sibling hashes inside the leaf's enclosing mountain plus the left and right mountain peaks at `tree_size`. `verify_inclusion` independently computes all expected peak spans `(first_leaf, height)` from `tree_size` bits, confirms exact lengths of left peaks, siblings, and right peaks, walks `(local_pos >> level) & 1` to order left and right children, and compares the bagged root using constant-time `hmac.compare_digest`. Similarly, `consistency_proof(old_size, new_size)` returns the `popcount(old_size)` peak digests of `old_size` and the minimal aligned dyadic blocks covering `[old_size, new_size)`. `verify_consistency` verifies the old root from `old_peaks`, simulates mountain merges over `[old_size, new_size)`, checks that final peak heights match `expected_peak_specs(new_size)`, and checks the new root.
4. **Split-View Equivocation Monitor (`SplitViewMonitor`):** Client monitors or third-party witnesses ingest `(AnchoredCheckpoint, ConsistencyProof)` pairs via `observe()`. Before accepting any checkpoint, the monitor checks the operator authenticator and runs `inspect_detached_tsr()` to strictly parse DER `TimeStampResp -> PKIStatusInfo -> SignedData -> TSTInfo` and validate `PKIStatus`, SHA-256 `MessageImprint`, `nonce`, `genTime`, and TSA authenticity. It then enforces cross-checkpoint invariants against previously accepted state, recording structured `EquivocationProof` records whenever an operator attempts a same-size fork, a history rewrite, a size/epoch/time rollback, or a malformed timestamp token.

## Algorithms, Data Structures & Operating Parameters

### Domain-Separated Hash Framing

Every digest in the MMR and checkpoint pipeline uses SHA-256 with unambiguous binary prefixes to prevent second-preimage confusion between leaves, internal nodes, peak-bagging steps, and checkpoints:

```text
leaf_digest(idx, payload)     = SHA256(0x00 || uint64_be(idx) || payload)
internal_digest(h, L, R)      = SHA256(0x01 || uint8(h) || L || R)
bag_step(peak, acc)           = SHA256(0x02 || peak || acc)
mmr_root(peaks, N)            = SHA256(0x03 || uint64_be(N) || fold_right(bag_step, peaks))
empty_mmr_root()              = SHA256("OPA_MMR_EMPTY_V1")
checkpoint_tsa_digest(ckpt)   = SHA256("OPA_CKPT_TSA_V1|" || canonical_json(ckpt_with_op_sig))
```

Including `uint64_be(idx)` in every leaf hash prevents an adversary from moving an identical payload to another log position without invalidating its Merkle path. Including `uint8(h)` in internal nodes prevents subtree splicing across different heights. Finalizing peak bagging with `uint64_be(N)` binds the exact leaf count into `mmr_root` so truncating or extending trailing empty peaks fails verification.

### Canonical Dyadic Extension Partition

To prove that log size `old_size >= 1` is an immutable prefix of `new_size >= old_size`, `dyadic_extension_specs(old_size, new_size)` partitions `[old_size, new_size)` greedily from cursor `pos = old_size` while `pos < new_size`:

```text
while pos < new_size:
    tz      = count_trailing_zeros(pos)
    max_fit = floor(log2(new_size - pos))
    h       = min(tz, max_fit)
    emit aligned block (pos, height = h) spanning [pos, pos + 2^h)
    pos += 2^h
```

Because `pos` always ends with `tz` zero bits in binary, every emitted block `[pos, pos + 2^h)` corresponds to a single pre-existing internal node inside the MMR at `new_size`. At every step `pos -> pos + 2^h`, the set bits of `pos` match the exact mountain heights on the verifier's merge stack. Both prover and verifier compute identical height sequences deterministically without encoding structural metadata in the proof payload, keeping proof size bounded by `popcount(old_size) + 2 * ceil(log2(new_size))` 32-byte digests.

### RFC 3161 DER Strict Verification Sequence

`inspect_detached_tsr` parses the full ASN.1 DER `TimeStampResp` tree without substring scanning and rejects trailing garbage bytes outside the top-level `SEQUENCE`. It checks: (1) minimum length `>= 256` bytes; (2) `PKIStatus` integer in `{0, 1}`; (3) `ContentInfo` OID `1.2.840.113549.1.7.2` (`SignedData`) and encapsulated `id-ct-TSTInfo` OID `1.2.840.113549.1.9.16.1.4`; (4) `TSTInfo.messageImprint` SHA-256 OID `2.16.840.1.101.3.4.2.1` and constant-time equality with `checkpoint_digest()`; (5) `TSTInfo.nonce` equality; (6) `GeneralizedTime` parsing to UTC epoch seconds for causal ordering checks; and (7) TSA `SignerInfo` signature authenticity over the exact DER `TSTInfo` bytes.

### Operating Parameters

| Parameter | Reference Value | Operational Role | Recommended Production Range |
| --- | --- | --- | --- |
| Hash Function | `SHA-256` (32 bytes) | Domain-separated MMR, checkpoint, and RFC 3161 imprint digest | SHA-256 or SHA-512/256 |
| Operator Key Scheme | `HMAC-SHA256` (`OPA_CKPT_OP_V1\|`) | Reference checkpoint authenticator (swap with Ed25519 / hybrid PQC) | Ed25519 + ML-DSA-65 |
| Checkpoint Interval | Multi-scale (`100` to `4096` leaves) | Bounds consistency proof frequency vs anchoring latency | 1 minute to 15 minutes |
| Minimum DER Token Size | `256` bytes (`331` bytes emitted) | Guards against truncated ASN.1 stubs | Standard X.509 CMS token |
| RFC 3161 Time Source | UTC `YYYYMMDDHHMMSSZ` | Independent causal anchor against operator clock rollback | Redundant multi-TSA rotation |

## Worked Example & Reproducible Benchmarks

The script `code/benchmark.py` executes a deterministic 4,096-entry log pipeline (`num_entries = 4096`), issuing dual-anchored checkpoints at irregular non-power-of-two boundaries `[100, 500, 1500, 3000, 4096]` to exercise multi-mountain peak bagging and dyadic extension merges. After building the log, it verifies 256 uniformly sampled inclusion proofs across the 4,096 entries, verifies all 10 pairwise consistency proofs across the 5 checkpoints, and injects 4 adversarial scenarios against `SplitViewMonitor`.

Running `python code/benchmark.py` locally on Python 3.14 produced these exact deterministic measurements:

| Metric | Measured Value | Significance |
| --- | --- | --- |
| `num_entries` / `total_mmr_nodes` | `4096` / `8191` | Exact match to `2*N - popcount(N) = 8191` |
| `checkpoints_issued` | `5` | Multi-mountain checkpoints at `100, 500, 1500, 3000, 4096` |
| `final_mmr_root_sha256` | `dad420753b80acc3fa71cafdffb7311cf2f56871dcd025581ce5c6e32ca99c72` | Bit-identical across repeated executions |
| `final_checkpoint_digest_sha256` | `af873be17976a853cde8c39a306907da974079075d5cab3d9b0becce81d97008` | Deterministic checkpoint commitment to TSA |
| `final_tsr_bytes` | `331` bytes | Valid ASN.1 DER `TimeStampResp` with `SignedData` + `TSTInfo` |
| `sampled_inclusion_verified` | `256/256` | `12.0` hashes mean, `12` max (`log2(4096)`) |
| `pairwise_consistency_verified` | `10/10` | `13.3` hashes mean, `16` max across all checkpoint pairs |
| `adversarial_attacks_detected` | `4/4` | Catches same-size fork, leaf rewrite, size rollback, and forged TSA |
| `append_us_per_entry` | `5.82 us` | Pure-Python MMR append + post-order merge throughput |
| `inclusion_verify_us` / `consistency_verify_us` | `20.21 us` / `51.39 us` | Sub-60 microsecond verification latency per proof |
| `total_elapsed_ms` | `47.995 ms` | Full end-to-end 4,096-entry run + 4 attack simulations |

## Edge Cases & Failure Modes

1. **Compromised Operator Signing Key:** If an adversary steals the operator secret and issues two divergent roots at `tree_size = 1024`, both checkpoints pass operator signature checks. When any witness observes both checkpoints (or compares a cached local checkpoint against a newly served tree of the same size), `SplitViewMonitor` flags `SAME_SIZE_FORK` with the two conflicting roots and both independent RFC 3161 timestamp tokens, preserving public non-repudiation even when the operator key is compromised.
2. **Stale Cache or Out-of-Order Checkpoint Arrival:** If two clients observe checkpoints `1500` and `500` out of order, an unsynchronized monitor might initially mistake the delayed arrival of `500` for a `MONOTONICITY_VIOLATION`. Production gossip layers should fetch the consistency proof `(500 -> 1500)` from the log before flagging rollback when an older epoch carries an earlier TSA `genTime` and consistent MMR extension.
3. **TSA Clock Skew and Multi-TSA Failover:** Public RFC 3161 servers occasionally exhibit 1-second to 2-second NTP drift across distinct operators. If a log rotates between independent TSAs on tight checkpoint cadences (under 5 seconds), `SplitViewMonitor` should apply a bounded inter-TSA skew tolerance (for example 5 seconds) when comparing timestamps from different TSA identities while enforcing strict zero-regression within a single TSA serial sequence.
4. **Shortened or Non-Canonical Consistency Arrays:** An attacker might try to omit or pad nodes in `extension_nodes_hex` to confuse stack merges. Because `verify_consistency` independently computes `expected_peak_specs(old_size)`, `dyadic_extension_specs(old_size, new_size)`, and `expected_peak_specs(new_size)`, any length mismatch or final stack-height mismatch aborts verification before root comparison.
5. **Empty Log Transition (`tree_size = 0`):** Consistency proofs require `old_size >= 1` because an empty log (`0` leaves) has zero mountain peaks and commits to `EMPTY_MMR_SENTINEL`. Checkpoints emitted at `tree_size = 0` establish the log genesis timestamp and transition trivially to any `new_size > 0` without a consistency extension proof.

## Verification Summary

All verification checks in `code/test_mmr_log.py` ran cleanly via `python -m unittest discover -s . -p "test_*.py" -v` (`Ran 7 tests in 0.041s, OK`):

- `test_node_count_identity_and_deterministic_roots`: confirms `node_count == 2*N - popcount(N)` across `0..32`, historical root equivalence, and the domain-tagged empty sentinel.
- `test_inclusion_proof_exhaustive_and_tamper_rejection`: verifies every leaf inclusion proof across sizes `1, 2, 3, 5, 7, 8, 13, 32` and confirms rejection of 1-byte payload tampering and sibling bit-flips.
- `test_consistency_proof_exhaustive_and_rewrite_rejection`: verifies all 528 reflexive and forward pairs `1 <= old_size <= new_size <= 32` and confirms rejection when leaf `2` is rewritten prior to extension.
- `test_rfc3161_der_roundtrip_and_negative_checks`: validates ASN.1 DER `TimeStampResp` generation (`>= 256` bytes) and confirms rejection of mismatched digests, wrong nonces, wrong TSA keys, and `PKIStatus=2`.
- `test_split_view_monitor_catches_same_size_fork_with_stolen_operator_key`: confirms `SplitViewMonitor` flags `SAME_SIZE_FORK` even when both conflicting checkpoints carry valid operator and TSA signatures.
- `test_split_view_monitor_catches_inconsistent_extension_and_monotonicity`: confirms detection of both backdated TSA timestamps (`MONOTONICITY_VIOLATION`) and historical leaf rewrites (`INCONSISTENT_EXTENSION`).
- `test_deterministic_benchmark_reproducibility`: confirms two independent 512-entry benchmark runs emit bit-identical roots and checkpoint commitments, verify `256/256` inclusion proofs, and detect `4/4` adversarial attacks.

## License & AI-Assistance Disclosure

- **Disclosure Text and Diagrams (`disclosure.md`, `disclosure.pdf`, `diagrams/*.svg`):** Dedicated to the public domain under **CC0-1.0** (Creative Commons Zero 1.0 Universal, see repository `LICENSE-DISCLOSURES`).
- **Reference Implementation and Tests (`code/*.py`):** Licensed under **Apache-2.0** (Apache License, Version 2.0, including its Section 3 explicit patent license grant, see repository `LICENSE`).
- **AI-Assistance Disclosure:** This defensive prior-art specification, vector architecture diagram, reference implementation, and verification suite were drafted and machine-verified with AI assistance (`Gemini 4`) under the Open Prior Art Archive (`ambientchiefbridge-cmd`). All code, benchmarks, and unit tests were executed locally prior to publication, and the final disclosure bundle is bound to an independent RFC 3161 cryptographic timestamp (`timestamp.tsr`).
