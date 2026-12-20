# Verifiable Log-Structured Key-Value Snapshot Compaction Using Prefix-Preserving Merkle-Radix Commitments and Bounded Proof Stitching

**Disclosure ID:** `crypto-verif-0007`  
**Domain Track:** `crypto-verif`  
**CPC Classifications:** `H04L 9/32`, `G06F 21/64`

## Problem Statement & Closest Prior Art

Log-structured merge-tree (LSM) storage engines batch incoming writes into small level-0 sorted string tables (SSTables) and periodically compact them into larger level-1 and level-2 SSTables. When an LSM store must serve untrusted readers, replication auditors, or light verifiers, every compaction creates an integrity gap. If the store commits to its state with a flat sorted binary Merkle tree indexed by array position, inserting or deleting even a single key shifts every subsequent leaf index, invalidating every sibling hash across the entire tree and forcing a full linear re-hash of all surviving records just to prove the new root matches the old one. Conversely, issuing independent per-key Merkle opening proofs across an entire compaction duplicates shared ancestor hashes repeatedly and inflates proof bytes beyond the size of the SSTable snapshot itself.

Production verifiable LSM compaction must solve three coupled correctness and efficiency problems simultaneously:

1. **Structural Stability Across Key Insertions and Deletions:** Deleting tombstones or inserting new keys in one key slice must leave untouched subtrees outside that key prefix bit-for-bit identical in both hash digest and internal shape, enabling verbatim subtree reuse without reading leaf payloads.
2. **Tombstone and Sequence-Number Equivalence:** During compaction, conflicting keys resolve by sequence number (`seq`) dominance, while tombstones may either stay (`drop_tombstones=False`) or be garbage-collected (`drop_tombstones=True`). A verifier inspecting only roots and a compact proof must catch silent key drops, stale sequence rollbacks, and hidden tombstones concealed inside opaque reused subtrees.
3. **Deduplicated Proof Size and Range-Proof Continuity:** Proofs verifying compaction transitions and post-compaction range queries (`[start_key, end_key]`) must avoid repeating shared interior spine nodes and must prove completeness of empty gaps with no interior omissions.

Existing literature addresses authenticated trees, vector commitments, and distributed storage verification separately without combining order-preserving prefix-free crit-bit Merkle-Radix trees, tombstone-counted opaque subtree stitching, deduplicated dual-frontier compaction proofs, and shared pruned-subtree range-proof verification. *Verification of a Merkle Patricia Tree Library Using F** (OpenAlex, 2021, https://doi.org/10.48550/arxiv.2106.04826) formally verifies single-state Merkle Patricia tree operations in F* rather than defining cross-generation SSTable compaction proofs with tombstone-count commitments and prefix-disjoint frontier stitching. *Vector Commitments with Efficient Updates* (OpenAlex, 2023, https://doi.org/10.4230/lipics.aft.2023.29) updates individual opening proofs in algebraic vector commitments rather than proving sequence-preserving LSM compaction equivalence over hash-only crit-bit radix trees with ordered range completeness. *Analyzing the Rationality of using Different Merkle Tree Constructions in Blockchain-based Accounting Systems* (OpenAlex, 2025, https://doi.org/10.55056/ceur-ws.org/vol-4029/paper6.pdf) surveys static k-ary and extended Merkle constructions for accounting rather than incremental LSM compaction proof stitching or tombstone garbage-collection auditing. *CIDER: Boosting Memory-Disaggregated Key-Value Stores with Pessimistic Synchronization* (arXiv, 2026, http://arxiv.org/abs/2604.03007v1) optimizes RDMA synchronization in memory-disaggregated key-value stores without cryptographic compaction proofs or range-completeness verification. *Inferring Formal Properties of Production Key-Value Stores* (arXiv, 2017, http://arxiv.org/abs/1712.10056v1) models eventual-consistency protocols in Riak and Cassandra rather than authenticated compaction transitions over immutable snapshots.

This disclosure specifies, implements, and benchmarks a pure Python standard-library engine (`merkle_radix_compactor.py`) using SHA-256 only, achieving up to `98.91%` fewer hash evaluations and `41.30x` faster verification on 1% contiguous updates (and `99.98%` fewer hashes and `1,029.59x` faster verification on disjoint appends) while producing a root hash bit-identical to full reconstruction.

## Detailed Technical Architecture

![Prefix-Preserving Merkle-Radix SSTable Compaction and Frontier Proof Stitching Architecture](diagrams/architecture.svg)

The design organizes verifiable snapshot compaction and querying into four deterministic components sharing one canonical tree invariant:

1. **Order-Preserving Prefix-Free Key Layer (`encode_order_preserving_key`, `decode_order_preserving_key`):** Arbitrary raw byte keys (`b""`, embedded NULs, prefix pairs such as `b"a"` and `b"ab"`) are mapped bijectively into prefix-free encoded byte strings by escaping `0x00` as `0x00 0x01` and appending terminator `0x00 0x00`. Strict lexicographic order is preserved (`a < b` if and only if `enc(a) < enc(b)`), and no encoded key can be a bit-prefix of another. Every pair of distinct encoded keys therefore has a well-defined lowest differing bit index (`first_diff_bit`).
2. **Canonical Crit-Bit Merkle-Radix Tree (`MRNode`, `MerkleRadixTree`):** Internal nodes split sorted entries at the exact first differing bit `split_bit` between `enc_min` and `enc_max`, forming a unique, insertion-order-independent binary tree. Every leaf commits domain tag `OPA-LSM-MR-LEAF-V1\x00`, key length, key, 64-bit `seq`, tombstone flag, value length, and value. Every internal node commits domain tag `OPA-LSM-MR-NODE-V1\x00`, `split_bit`, total leaf `count`, total `tombstone_count`, `min_key`, `max_key`, and both child digests. Including `tombstone_count` inside every internal digest binds tombstone absence directly to the Merkle hash so a prover cannot hide a live tombstone inside an opaque stitched node during tombstone-dropping compaction.
3. **Bit-Prefix Disjointness Partitioner and Incremental Compactor (`_build_frontier`, `compact_with_stitch_proof`):** During compaction of `base_tree` and `delta_tree`, the partitioner checks whether any encoded key from the opposite tree shares the node's bit prefix of length `prefix_len` (`split_bit` for internal nodes, full bit length for leaves) via binary search (`bisect_left` over `prefix_lower_bound`). Whenever zero opposite-tree keys share that prefix and either `drop_tombstones` is `False` or `node.tombstone_count == 0`, traversal stops and emits the entire node as an opaque `FrontierNode(kind="stitched")` without visiting its children. Remaining boundary nodes recurse to `FrontierNode(kind="leaf")` dirty entries. Overlapping and dirty keys resolve by sequence dominance (`delta` wins when `delta.seq >= base.seq`, otherwise `base` wins), dropping winning tombstones when `drop_tombstones=True`. The compactor then hashes only surviving dirty leaves and calls `_assemble_units` to build the canonical spine above the opaque stitched subtrees.
4. **Deduplicated Proof Format and Shared Verifier (`CompactionStitchProof`, `verify_compaction_stitch_proof`, `verify_range_proof`):** Rather than repeating `log N` ancestor path steps per stitched subtree or dirty leaf, the proof serializes `base_frontier` and `delta_frontier` directly so every shared interior spine node appears once in the `OPAS` wire format. The standalone verifier evaluates both frontiers bottom-up (`_eval_frontier`), checks `split_bit` and prefix invariants at every internal node, asserts zero tombstones in any stitched node when `drop_tombstones=True`, validates exact `dirty_key_set` equality and sequence-number resolution, enforces strict bit-prefix disjointness across all surviving output units (`_check_disjoint_units`), and rebuilds `out_root`, `out_count`, and `out_tombstone_count`. Range proofs (`generate_range_proof`, `verify_range_proof`) reuse the identical `FrontierNode` evaluator directly, treating out-of-range subtrees as `stitched` nodes whose bounds lie strictly outside `[start_key, end_key]`.

## Algorithms, Data Structures & Operating Parameters

### Canonical Invariant and Prefix-Disjoint Assembly

Every internal node `u` represents a non-empty subtree whose keys all agree on MSB-first bits `0 .. u.split_bit - 1` and contain at least one key with bit `u.split_bit == 0` (left child) and at least one key with bit `u.split_bit == 1` (right child). Let `prefix_len(u) = u.split_bit` for internal nodes and `prefix_len(l) = 8 * len(enc(l.key))` for leaves. Given a sorted list of opaque units `u_0, u_1, ..., u_{m-1}` drawn from untouched `base` subtrees, untouched `delta` subtrees, and newly hashed dirty output leaves, `_check_disjoint_units` enforces for every adjacent pair `(u_i, u_{i+1})`:

```text
1. u_i.enc_max < u_{i+1}.enc_min
2. d = first_diff_bit(u_i.enc_max, u_{i+1}.enc_min)
3. d < u_i.prefix_len  AND  d < u_{i+1}.prefix_len
```

Condition 3 guarantees that no key inside `u_i` shares the full distinguishing prefix of `u_{i+1}` and no key inside `u_{i+1}` shares the full distinguishing prefix of `u_i`. Therefore every internal split bit `sb = first_diff_bit(units[lo].enc_min, units[hi-1].enc_max)` computed by `_assemble_units` partitions whole opaque units cleanly without ever needing to split inside a stitched subtree. Consequently, the root hash produced by `_assemble_units` is mathematically identical to hashing every individual leaf from scratch.

### Wire Framing and Domain Parameters

| Structure / Field | Encoding | Purpose / Constraint |
| --- | --- | --- |
| `EMPTY_HASH` | `SHA256("OPA-LSM-MR-EMPTY-V1")` | Canonical commitment for empty trees (`count = 0`) |
| `LEAF_DOMAIN` | `"OPA-LSM-MR-LEAF-V1\x00"` | Separates leaf hashes from internal node hashes |
| `NODE_DOMAIN` | `"OPA-LSM-MR-NODE-V1\x00"` | Separates internal nodes; commits `split_bit`, `count`, `tombstone_count`, `min_key`, `max_key` |
| `encode_order_preserving_key` | `0x00 -> 0x00 0x01`, end `0x00 0x00` | Bijective, prefix-free, order-preserving over arbitrary bytes |
| `CompactionStitchProof` header | `OPAS` + `u64(epoch)` + `u8(drop)` + 3x32B roots + 3x`u32` counts | Fixed `121`-byte header ahead of both frontiers and dirty list |
| `FrontierNode` tags | `E` (1B), `S` (53B+keys), `L` (14B+kv), `I` (5B+children) | Each spine node serialized once (zero per-leaf path duplication) |
| `DirtyResolution` | `u32(len(key))` + `key` + `0x00` or `0x01`+`KVEntry` | Explicitly commits dropped tombstones or resolved winner records |

## Worked Example & Reproducible Benchmarks

### Multi-Level Compaction Trace

Consider an L1 base SSTable containing keys `k1` (`seq=10`, `"old1"`), `k2` (`seq=10`, `"old2"`), `k3` (`seq=10`, tombstone), and `k4` (`seq=30`, `"newer_in_base"`), compacted with an L0 delta SSTable containing `k1` (`seq=20`, `"new1"`), `k2` (`seq=20`, tombstone), `k4` (`seq=15`, `"stale_in_delta"`), and `k5` (`seq=20`, `"added5"`). When `drop_tombstones=False`, all five keys survive: `k1` updates to `"new1"`, `k2` becomes a tombstone, `k3` remains a tombstone, `k4` retains `"newer_in_base"` despite appearing in `delta` because `30 > 15`, and `k5` inserts (`out_count=5`, `out_tombstone_count=2`). When `drop_tombstones=True`, the partitioner refuses to stitch any subtree whose committed `tombstone_count > 0`, exposes `k2` and `k3` as dirty leaves, drops both winning tombstones, and commits `out_count=3` and `out_tombstone_count=0` matching full-rebuild hashing byte for byte.

### Measured Benchmark Results (`benchmark.py`, Seed `20261220`)

Running `python -B disclosures/crypto-verif-0007/code/benchmark.py` compares `compact_with_stitch_proof` (frontier-stitched incremental compaction) against `compact_full_rebuild` (full re-hash baseline) across contiguous L0 range flushes (`contig`, 10% tombstones), disjoint prefix appends (`disjoint`), and uniformly random updates (`scattered`, 10% tombstones). Every scenario verified `stitch_out.root_hash == full_out.root_hash`, `verify_compaction_stitch_proof(...).ok == True`, and range-proof equality across a 25-key window crossing the compaction boundary.

| `n_base` | `delta` | Pattern | Full Hashes | Stitch Hashes | Hashes Saved | Reused Subtrees | Proof Bytes | Snapshot Bytes | Size Ratio | Full Verify (ms) | Stitch Verify (ms) | Verify Speedup | Range Proof (B / ms) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `512` | `8` | `contig` | `1,023` | `25` | `97.56%` | `10` | `2,175` | `21,382` | `9.83x` | `3.686` | `0.171` | `21.57x` | `1,771` / `0.105` |
| `2,048` | `20` | `contig` | `4,095` | `56` | `98.63%` | `17` | `4,611` | `86,930` | `18.85x` | `8.521` | `0.315` | `27.08x` | `2,515` / `0.132` |
| `8,192` | `82` | `contig` | `16,383` | `178` | `98.91%` | `15` | `14,175` | `351,029` | `24.76x` | `37.602` | `0.910` | `41.30x` | `2,357` / `0.141` |
| `8,192` | `410` | `contig` | `16,383` | `831` | `94.93%` | `12` | `65,243` | `350,613` | `5.37x` | `36.634` | `4.059` | `9.03x` | `2,357` / `0.130` |
| `8,192` | `819` | `contig` | `16,383` | `1,649` | `89.93%` | `12` | `129,208` | `350,080` | `2.71x` | `35.382` | `8.130` | `4.35x` | `2,357` / `0.134` |
| `8,192` | `82` | `disjoint` | `16,547` | `4` | `99.98%` | `5` | `531` | `354,498` | `667.60x` | `44.787` | `0.043` | `1,029.59x` | `2,396` / `0.183` |
| `8,192` | `410` | `disjoint` | `17,203` | `4` | `99.98%` | `5` | `531` | `368,256` | `693.51x` | `47.987` | `0.055` | `880.49x` | `2,396` / `0.133` |
| `8,192` | `164` | `scattered` | `16,383` | `1,199` | `92.68%` | `872` | `98,954` | `350,925` | `3.55x` | `42.496` | `6.847` | `6.21x` | `2,396` / `0.130` |

Replacing duplicated per-key ancestor path arrays (which required `284,331 B` on an earlier prototype at `n_base=8,192, delta=82`) with deduplicated `FrontierNode` serialization cuts proof wire size by more than `20x` to `14,175 B` (`24.76x` smaller than the `351,029 B` snapshot). Even under uniformly scattered 2% mutations, subtree stitching still avoids `92.68%` of hash computations, compresses the proof `3.55x`, and verifies `6.21x` faster than full rebuild.

## Edge Cases & Failure Modes

1. **Prefix-Collision and Embedded-NUL Keys:** Raw keys containing `0x00` bytes or where one key is a prefix of another (such as `b""`, `b"a"`, `b"a\x00"`, `b"ab"`) break naive bitwise tries. Escaping `0x00` as `0x00 0x01` and terminating with `0x00 0x00` guarantees prefix-freeness so `first_diff_bit` always terminates strictly within the shorter encoded key.
2. **Stale Sequence Rollback or Value Forgery:** Any prover attempt to substitute an older `base` entry despite a higher `delta.seq`, mutate an output value, or omit a dirty key from `dirty_resolutions` fails immediately with `seq_or_value_resolution_mismatch` or `dirty_key_set_mismatch` during `verify_compaction_stitch_proof`.
3. **Concealed Tombstones Under `drop_tombstones=True`:** If a compaction marks `drop_tombstones=True` while leaving an untouched subtree containing a tombstone stitched verbatim, `_eval_frontier` rejects the proof with `undropped_tombstone_in_stitched_subtree` because `tombstone_count` is bound directly into every internal node SHA-256 digest.
4. **Heavy Tombstone Dispersion:** When `drop_tombstones=True` is combined with uniformly scattered historical tombstones across most subtrees, the partitioner correctly opens every subtree containing `tombstone_count > 0`, gracefully degrading toward full rebuild rather than losing soundness. Operators should reserve `drop_tombstones=True` for bottom-level major compactions while keeping minor compactions tombstone-preserving (`drop_tombstones=False`).
5. **Range-Proof Omissions and Empty Intervals:** Attempts to replace an in-range leaf with a `stitched` pruned node fail with `pruned_node_overlaps_query_range`. Empty ranges between consecutive existing keys verify cleanly with zero returned entries because the flanking pruned subtrees reconstruct the committed `expected_root_hash` with `split_bit` disjointness intact.

## Verification Summary

All cryptographic invariants, canonical determinism properties, tamper rejections, multi-level compaction chains, and range-proof completeness checks were verified locally on Python (`3.14.3`, written strictly for Python `3.12+` standard library compatibility with zero third-party dependencies):

- `python -B -m unittest discover -s disclosures/crypto-verif-0007/code -v`: **`Ran 7 tests in 0.010s — OK`**, covering order-preserving encoding round-trip + insertion-order independence, `seq` dominance + tombstone keep/drop policies, subtree reuse and `> 80%` hash savings, 6 distinct tamper attacks (dropped dirty key, stale `seq` rollback, value mutation, forged stitched digest, dropped frontier leaf, and dishonest `drop_tombstones=True`), range-proof completeness + empty-range proof + forged-pruned rejection, chained `L0 -> L1 -> L2` compaction equivalence, and empty/single-key/full-overlap edge cases.
- `python -B disclosures/crypto-verif-0007/code/benchmark.py`: verified exact root-hash equivalence and range-proof equality across all 8 benchmark rows reported in Section 4.
- `tools/safety_and_redact.py`: checked for zero confidentiality, credential, or dual-use pattern hits.
- `tools/desk.py render`, `tools/desk.py timestamp` (RFC 3161 TSA), `tools/desk.py manifest`, and `tools/desk.py check` validate multi-page PDF structure, timestamp binding, and SHA-256 checksums before PR merge.

## License & AI-Assistance Disclosure

- **Technical Specification and Diagram (`disclosure.md`, `diagrams/architecture.svg`):** Dedicated to the public domain under **CC0 1.0 Universal (`CC0-1.0`)**.
- **Reference Implementation, Benchmark, and Unit Tests (`code/*.py`):** Licensed under the **Apache License, Version 2.0 (`Apache-2.0`)**, including its express patent grant.
- **AI-Assistance Disclosure:** Drafted, implemented, and verified with assistance from **Gemini 4** (`gemini-4-neon`), with all unit tests, benchmark timings, prior-art citations, and cryptographic checks executed and measured deterministically against the committed files.
