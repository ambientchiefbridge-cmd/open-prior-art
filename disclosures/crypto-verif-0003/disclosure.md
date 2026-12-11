# Policy-Pinned Hybrid Classical/Post-Quantum Envelope Format with Downgrade-Proof Transcript Binding

**Disclosure ID:** `crypto-verif-0003`  
**Domain Track:** `crypto-verif`  
**CPC Classifications:** `H04L 9/30`, `H04L 9/32`

## Problem Statement & Closest Prior Art

Software supply chains, container registries, firmware update managers, and ledger attestations migrating from classical elliptic-curve signatures (ECDSA/Schnorr over P-256) to post-quantum cryptography (hash-based or lattice signatures) frequently ship dual signatures inside a transitional container format. When implementations sign raw payload digests independently per algorithm without binding algorithm policies, peer keys, and domain context into a shared transcript, four structural vulnerabilities undermine the entire transition:

1. **Silent Post-Quantum Downgrade (Algorithm Stripping):** An active intermediary deletes the post-quantum public key and signature block, flips the container header's `policy_mask` field from dual-mandatory (`0x03`) to classical-only (`0x01`), and forwards a payload whose surviving classical signature verifies cleanly under an unpinned decoder (`0.00%` blocked by the naive header-trusting baseline in our benchmark).
2. **Symmetric Classical Downgrade:** Stripping the classical signature block (`0x03 -> 0x02`) while leaving the hash-based signature intact succeeds against unpinned hybrid consumers whenever either branch signs raw `SHA-256(payload)` independently.
3. **Rogue Peer Public-Key Substitution:** Because the classical signature validates `SHA-256(payload)` without committing to the post-quantum signer's public key `pk_pq`, an attacker can generate a rogue post-quantum keypair, sign `SHA-256(payload)` under the rogue key, and transplant `(rogue.pk_pq, rogue_sig_pq)` next to an authentic `(victim.pk_classical, victim_sig_classical)` (`0.00%` blocked by unpinned verification).
4. **Cross-Context Transplant and Wire Malleability:** Signing raw payload digests permits transplanting a valid test-environment release into production without context rejection (`ERR_CONTEXT_MISMATCH`), and non-strict parsers ignore trailing wire bytes (`ERR_TRAILING_BYTES`).

Prior literature explores post-quantum signature placement, ledger storage size trade-offs, and hybrid QKD/PQC compositions without defining a self-contained canonical binary wire envelope combining dual-domain separation, shared key-plus-policy transcript binding (`T_root`), zero-trailing-byte wire parsing, and concrete pure-Python NIST P-256 Schnorr + stateful Merkle-WOTS+ validation. *Domain Specific Post Quantum Signatures for Blockchains* (2026, http://arxiv.org/abs/2609.24689v2) surveys consensus-profiled transaction formats and desirable downgrade properties at an architectural level rather than specifying a domain-separated `OPAH` binary header transcript binding exact `policy_mask`, length-prefixed context, and both `pk_classical` and `pk_pq` bytes into distinct signature sub-digests (`T_classical`, `T_pq`). *Evaluating Post-Quantum and Hybrid Signatures for Blockchains: Performance, Storage and Ledger Growth* (2026, http://arxiv.org/abs/2611.34229v1) benchmarks empirical byte overhead across 13 schemes rather than constructing a downgrade-proof, key-substitution-resistant wire transcript format. *Signature Placement in Post-Quantum TLS Certificate Hierarchies: An Experimental Study of ML-DSA and SLH-DSA in TLS 1.3 Authentication* (2026, http://arxiv.org/abs/2604.06100v3) evaluates handshake placement of ML-DSA and SLH-DSA inside X.509 TLS chains rather than standalone detached/embedded hybrid envelopes immune to peer public-key transplantation. *Hybrid Schemes of NIST Post-Quantum Cryptography Standard Algorithms and Quantum Key Distribution for Key Exchange and Digital Signature* (2025, http://arxiv.org/abs/2510.02379v1) pairs PQC algorithms with physical QKD channels rather than transcript-bound software wire formats. *Post Quantum Cryptography (PQC) Signatures Without Trapdoors* (2025, http://arxiv.org/abs/2504.14016v1) analyzes trapdoor-free signatures independently rather than policy-pinned hybrid classical/PQ composition.

This disclosure specifies and enables **`HybridEnvelope`**, **`VerifierPolicy`**, **`P256Schnorr`**, and **`MerkleWOTSSigner`**, binding every envelope version byte, mandatory `policy_mask` bitmask, algorithm suite IDs, length-prefixed application `context`, classical NIST P-256 public key (`33` bytes), post-quantum Merkle-WOTS+ public root (`48` bytes), and `SHA-256(payload)` inside a domain-separated root transcript `T_root` before deriving independent classical (`T_classical`) and PQ (`T_pq`) challenge digests.

## Detailed Technical Architecture

![Policy-Pinned Hybrid Classical/Post-Quantum Envelope Architecture](diagrams/architecture.svg)

Signing and verification follow a deterministic three-stage cryptographic architecture using zero third-party dependencies:

1. **Canonical Wire Header & Zero-Trailing-Byte Codec (`encode_envelope`, `decode_envelope`):** Envelopes use a fixed big-endian binary header prefixed by 4-byte magic `b"OPAH"` (`version = 1`, `policy_mask`, `classical_suite = 1`, `pq_suite = 1`, plus exact field byte lengths `>HHHHHI` for `context`, `pk_classical`, `pk_pq`, `sig_classical`, `sig_pq`, and `payload`). `decode_envelope()` rejects truncated headers, unsupported version bytes, mismatched suites, or any single extra byte beyond the declared total frame size (`ERR_TRAILING_BYTES`).
2. **Domain-Separated Shared Transcript Binding (`compute_envelope_transcripts`):** Before either signer operates, header fields, length-prefixed `context`, length-prefixed `pk_classical`, length-prefixed `pk_pq`, and `SHA-256(payload)` feed into `T_root = SHA-256(b"opa-hybrid-envelope-v1|" + ...)`. Two distinct sub-digests then prevent cross-branch transcript reuse: `T_classical = SHA-256(b"opa-sig-classical-v1|" + T_root)` and `T_pq = SHA-256(b"opa-sig-pq-v1|" + T_root)`. Because `policy_mask` and both public keys sit inside `T_root`, stripping one signature and altering `policy_mask` or swapping `pk_pq` immediately breaks the surviving signature cryptographically.
3. **Dual Independent Primitives + Policy-Pinned Verification (`verify_hybrid_envelope`):**
   - **Classical Signer (`P256Schnorr`):** Implements NIST FIPS 186-4 curve `secp256r1` arithmetic in Jacobian projective coordinates (`_jac_double`, `_jac_add`, `_jac_to_affine`), generating deterministic RFC-6979-style nonces (`b"opa-p256-nonce-v1|"`) and verifying compressed `33`-byte public keys (`0x02`/`0x03`) with strict curve membership checks.
   - **Post-Quantum Signer (`MerkleWOTSSigner`):** Implements RFC-8391-style hash-based Winternitz One-Time Signatures (`W = 16`, `64` message nibbles plus `3` big-endian checksum nibbles = `67` hash chains) parameterized by a `16`-byte `pub_seed16` inside a `16`-leaf height-`4` Merkle authentication tree (`48`-byte public root key, `2,274`-byte deterministic signature).
   - **Verification Gate (`VerifierPolicy`):** Confirms `(env.policy_mask & required_policy_mask) == required_policy_mask`, matching suites, optional constant-time `expected_context` and `pinned_key_bundle_digest` (`SHA-256("opa-keybundle-v1|" || pk_classical || pk_pq)`), and finally verifies both signatures over `T_classical` and `T_pq`.

## Algorithms, Data Structures & Operating Parameters

### Downgrade-Proof Transcript Construction & Verification Gate

```text
Domain-Separated Transcript & Sub-Digest Derivation:
  T_root = SHA256(
      b"opa-hybrid-envelope-v1|"
      || uint8(ver) || uint8(policy_mask) || uint8(c_suite) || uint8(pq_suite)
      || uint16(len(ctx))  || ctx
      || uint16(len(pk_C)) || pk_C
      || uint16(len(pk_PQ))|| pk_PQ
      || SHA256(payload)
  )
  T_classical = SHA256(b"opa-sig-classical-v1|" || T_root)
  T_pq        = SHA256(b"opa-sig-pq-v1|"        || T_root)

Dual-Defense Verification Order:
  1. Strict length & magic check -> ERR_WIRE_FORMAT / ERR_TRAILING_BYTES
  2. Header policy check (mask & required_mask == required_mask) -> ERR_POLICY_DOWNGRADE
  3. Context & optional key_bundle_digest check -> ERR_CONTEXT_MISMATCH / ERR_KEY_BUNDLE_MISMATCH
  4. Verify P-256 Schnorr(pk_C, T_classical, sig_C) -> ERR_CLASSICAL_SIG_INVALID
  5. Verify Merkle-WOTS+(pk_PQ, T_pq, sig_PQ)      -> ERR_PQ_SIG_INVALID
```

### Operating Parameters (`hybrid_envelope.py`)

| Parameter / Constant | Reference Value | Cryptographic / Framing Role | Bounds & Format |
| --- | --- | --- | --- |
| `MAGIC` / `FORMAT_VERSION` | `b"OPAH"` / `1` | Canonical wire identifier and parser version byte | Fixed 4-byte + 1-byte header |
| `POLICY_HYBRID_BOTH` | `0x03` (`0x01 \| 0x02`) | Mandatory classical + post-quantum policy bitmask | Bit `0`: P-256, Bit `1`: Merkle-WOTS+ |
| `pk_classical` / `sig_classical` | `33 B` / `65 B` | Compressed P-256 SEC1 key and `(R_compressed \|\| s)` Schnorr sig | On-curve `secp256r1` invariant |
| `WOTS_W` / `WOTS_LEN` | `16` / `67` chains | `64` digest nibbles + `3` checksum nibbles (`15` hash steps max) | SHA-256 per step |
| `MERKLE_HEIGHT` / `pk_pq` / `sig_pq` | `4` (`16` leaves) / `48 B` / `2,274 B` | Height-4 OTS Merkle tree root (`pub_seed16 \|\| root32`) | Configurable height `h >= 4` |
| Total Fixed Metadata Overhead | `2,461 B` (at `19 B` context) | `22 B` header + `19 B` context + `81 B` keys + `2,339 B` sigs | Linear in `context` length |

## Worked Example & Reproducible Benchmarks

The benchmark in `code/benchmark.py` (`seed = 20261211`, executed locally in `wall_clock_ms = 713.85`) signs `48` distinct payloads across three hybrid keypairs (`16` Merkle leaves per keypair; golden envelope `0` canonical SHA-256 = `f1460763b5976931f64c382d1574089bbbcc707f4ffb572de804aa2409429a2f`) and constructs `72` adversarial attack envelopes (`12` per exploit class):

1. `pq_strip_downgrade`: strips `pk_pq` and `sig_pq` and alters header `policy_mask` from `0x03` to `0x01`.
2. `classical_strip_downgrade`: strips `pk_classical` and `sig_classical` and alters `policy_mask` from `0x03` to `0x02`.
3. `peer_key_substitution`: preserves honest `(pk_classical, sig_classical)` while transplanting a valid `(rogue.pk_pq, rogue_sig_pq)` signed freshly with the rogue post-quantum key.
4. `cross_context_transplant`: transplants a signed payload into `b"rogue-staging-context"`.
5. `payload_bit_flip`: flips one trailing payload bit (`byte ^= 0x01`).
6. `trailing_byte_malleability`: appends `b"\x00\xFF"` after the end of a valid envelope.

Running `python -B benchmark.py` locally produces the following measured profile:

| Verification Scheme | Valid Accepted (%) | Overall Attacks Blocked (%) | PQ Downgrade Blocked (%) | Classical Downgrade Blocked (%) | Peer Key Swap Blocked (%) | Context Replay Blocked (%) | Trailing Malleability Blocked (%) | Envelope Overhead (B) | Sign Latency (`ms`) | Verify Latency (`ms`) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `independent_unsigned_header` | `100.00%` (`48/48`) | `16.67%` (`12/72`) | `0.00%` | `0.00%` | `0.00%` | `0.00%` | `0.00%` | `2,461` | `1.509` | `2.248` |
| `proposed_policy_pinned_hybrid` | `100.00%` (`48/48`) | `100.00%` (`72/72`) | `100.00%` | `100.00%` | `100.00%` | `100.00%` | `100.00%` | `2,461` | `1.500` | `1.950` |

Whereas `independent_unsigned_header` accepts valid envelopes at `100.00%`, it fails against five of the six attack classes (`16.67%` overall block rate, failing on every PQ/classical downgrade, valid-rogue-key swap, context shift, and trailing byte append). By contrast, `proposed_policy_pinned_hybrid` stops all `72/72` attack frames (`100.00%` across all six categories), even catching PQ strip downgrades cryptographically inside `T_classical` when tested against a relaxed classical-only policy (`ERR_CLASSICAL_SIG_INVALID`), at zero overhead increase (`2,461` bytes), `1.500 ms` mean signing time, and `1.950 ms` mean verify time in pure stdlib Python.

## Edge Cases & Failure Modes

1. **Legacy Decoder Configured with Relaxed Policy Mask (`0x01`):** Even if an operator temporarily configures `VerifierPolicy(required_policy_mask=0x01)` during staged rollout, stripping PQ bytes and lowering `policy_mask` on the wire alters `T_root` and rejects the surviving P-256 signature cleanly (`ERR_CLASSICAL_SIG_INVALID`).
2. **Invalid Curve Point or Non-Canonical Scalar Injection:** Submitting `x >= P256_P`, infinity encodings, uncompressed points, or `s == 0` / `s >= P256_N` inside `sig_classical` fails explicit `decode_p256_compressed` / scalar range checks prior to Jacobian group operations.
3. **One-Time-Signature (OTS) Leaf Budget Exhaustion:** Attempting to sign a 17th message under a `height = 4` (`16`-leaf) tree without explicit leaf override raises `ValueError("Merkle-WOTS+ OTS leaf budget exhausted")` inside `MerkleWOTSSigner.sign()`, preventing two-time OTS secret chain exposure.
4. **Length-Field Extension & Context Collision Attacks:** Variable-length `context`, `pk_classical`, and `pk_pq` fields are length-prefixed (`uint16`) inside `T_root`, making split shifts (`context || pk_classical`) cryptographically non-equivalent even when concatenations are byte-identical.
5. **Truncated or Unrecognized Headers:** Frames shorter than `26` bytes, missing `b"OPAH"` magic, or bearing unsupported `version != 1` return `ERR_WIRE_FORMAT` immediately before parsing sub-fields.

## Verification Summary

All six deterministic unit tests in `code/test_hybrid_envelope.py` passed locally via `python -B -m unittest discover -s . -p "test_*.py" -v` (`Ran 6 tests in 1.498s`, exit code `0`, `OK`):

- `test_p256_generator_and_merkle_wots_primitives`: verifies P-256 generator on-curve equation, sign/verify roundtrip and digest tamper rejection, plus Merkle-WOTS+ roundtrip and 1-bit signature rejection.
- `test_golden_vector_roundtrip_and_key_bundle_pinning`: confirms full hybrid verification (`OK_HYBRID_VERIFIED`), pinned key-bundle digest acceptance, and bit-identical canonical wire encoding.
- `test_downgrade_proof_blocks_stripping_even_under_relaxed_policy`: verifies PQ stripping fails strict policy with `ERR_POLICY_DOWNGRADE` AND fails relaxed classical policy with `ERR_CLASSICAL_SIG_INVALID` via `T_root` transcript mismatch.
- `test_peer_key_substitution_and_context_replay_rejected`: confirms rogue PQ key swaps fail with `ERR_CLASSICAL_SIG_INVALID`, mismatched contexts return `ERR_CONTEXT_MISMATCH`, and rogue key-bundle pins return `ERR_KEY_BUNDLE_MISMATCH`.
- `test_canonical_wire_rejects_trailing_bytes_truncation_and_bad_magic`: validates `ERR_TRAILING_BYTES` on trailing octets and `ERR_WIRE_FORMAT` on truncated or altered-magic headers.
- `test_benchmark_determinism_and_complete_attack_blocking`: confirms identical golden vector SHA-256 and exact metric repeatability across `run_benchmark(seed=20261211)` calls alongside `100.0%` attack blocking vs `0.0%` baseline downgrade/context protection.

## License & AI-Assistance Disclosure

- **Disclosure Text and Diagrams (`disclosure.md`, `disclosure.pdf`, `diagrams/*.svg`):** Dedicated to the public domain under **CC0-1.0** (Creative Commons Zero 1.0 Universal; see repository `LICENSE-DISCLOSURES`).
- **Reference Implementation and Tests (`code/*.py`):** Licensed under **Apache-2.0** (Apache License, Version 2.0, including Section 3 explicit patent license grant; see repository `LICENSE`).
- **AI-Assistance Disclosure:** This defensive prior-art specification, SVG architecture diagram, pure-Python FIPS 186-4 P-256 Schnorr engine, SHA-256 Merkle-WOTS+ post-quantum signer, policy-pinned canonical envelope format, adversarial attack benchmark, and deterministic unit test suite were drafted and verified with AI assistance (`Gemini 4`) under the Open Prior Art Archive (`ambientchiefbridge-cmd`). All code, benchmarks, and unit tests ran locally prior to publication, and the disclosure bundle is bound to an independent RFC 3161 cryptographic timestamp (`timestamp.tsr`).
