# Stateless Epoch-Rotated Capability Tokens with Bloom-Filter Revocation Deltas and Bounded Clock-Skew Grace

**Disclosure ID:** `crypto-verif-0005`  
**Domain Track:** `crypto-verif`  
**CPC Classifications:** `H04L 9/32`, `G06F 21/31`

## Problem Statement & Closest Prior Art

Distributed service meshes, edge gateways, and microservice control planes rely on bearer capability tokens to authorize requests locally without contacting an identity database on every call. That design forces an architectural dilemma between operational latency and revocation exposure. Very short-lived bearer tokens (for example, 10 to 30 seconds) limit the window during which a revoked token stays valid, yet require frequent token-refresh round trips against the central issuer and break under transient edge-to-control-plane partitions. Longer-lived stateless tokens eliminate refresh traffic, yet leave compromised callers authorized until scheduled expiration unless verifiers invoke a synchronous central revocation lookup or replicate an unbounded raw list of revoked token identifiers across every node.

Naive hybrid combinations introduce three concrete failure modes when deployed across distributed verifiers whose clocks drift relative to one another:

1. **Epoch-Boundary Rejection Storms and Overlapping Skew Windows:** If tokens are signed with discrete epoch keys without a formal transition grace window, legitimate callers whose requests cross an epoch boundary by even one second fail authentication abruptly. Conversely, accepting adjacent epoch keys unconditionally throughout an entire epoch doubles revocation retention memory and weakens key isolation.
2. **Unbounded Revocation State Growth:** Flat Bloom filters covering all unexpired or multi-day tokens accumulate entries steadily across epochs, forcing either excessive bitset sizes to stay below a target false-positive rate or complete filter resets that silently resurrect recently revoked tokens.
3. **Framing Ambiguity and Non-Associative Delta Distribution:** Pushing unframed delimiter-joined tokens permits field-injection tampering when identifiers contain delimiters, and transmitting raw identifier lists wastes control-plane fanout bandwidth across hundreds of edge verifiers compared to bitwise-mergeable Bloom revocation deltas.

Existing published approaches address fragments of this problem without uniting epoch-ratcheted HMAC key windows, disjoint bounded clock-skew grace rules, associative per-epoch Bloom revocation deltas with automatic expired-epoch garbage collection, and canonical length-prefixed HMAC capability framing. *Lightweight HMAC-Based Anti-Linkability Authentication Scheme with Bloom Filter Token Revocation for V2I Network* (OpenAlex, 2025, https://doi.org/10.31449/inf.v49i20.11302) designs a four-phase V2I session protocol for unlinkable roadside vehicle authentication with Bloom-filter revocation rather than epoch-ratcheted stateless microservice capability tokens governed by disjoint `cur_epoch ± 1` skew-grace boundaries and epoch-scoped garbage collection. *Bounding Revocation Latency in Redelegation Chains* (OpenAlex, 2026, https://doi.org/10.5281/zenodo.20575117) targets smart-contract ERC-7710 multi-hop agent delegation chains rather than off-chain pure-HMAC stateless capability verification with compressed Bloom deltas. *Heartbeat-Bound Hierarchical Credentials: Cryptographic Revocation for AI Agent Swarms* (OpenAlex, 2026, https://doi.org/10.48550/arxiv.2605.20704) couples agent validity to continuous signed heartbeat assertions rather than compact asynchronous Bloom revocation bitsets tolerating bounded backward/forward clock skew across epoch rollovers. *OAuth 2.0 Authorization using Blockchain-based Tokens* (OpenAlex, 2020, https://doi.org/10.14722/diss.2020.23002) externalizes token status to distributed ledger state with consensus latency rather than sub-10-microsecond local bitset probes. *Security and Privacy Challenges in Content-Centric Networks* (OpenAlex, 2017, https://escholarship.org/uc/item/3741h60n) analyzes named-data content signing and forwarding privacy rather than revocable epoch-bound API capability verification.

This disclosure provides and benchmarks `EpochKeySchedule`, `CapabilityIssuer`, `CapabilityToken`, `DeltaBloomFilter`, `RevocationWindowStore`, and `EpochCapabilityVerifier` in pure Python standard library (`hmac`, `hashlib`, `struct`), bounding revocation memory and fanout traffic while achieving zero central RPC round trips during normal request verification.

## Detailed Technical Architecture

![Epoch-Rotated Capability Token and Delta Bloom Revocation Architecture](diagrams/architecture.svg)

The system separates token minting, compact revocation delta fanout, and stateless edge verification across four coordinated planes:

1. **Issuer Key Ratchet and Sliding Verifier Key Window (`EpochKeySchedule`, `VerifierKeyWindow`):** Wall-clock Unix seconds partition into discrete epochs of fixed length `L = epoch_len_s` (`epoch_id = t // L`). In `"ratchet"` mode, the central issuer derives an initial anchor key `K_{base} = HMAC-SHA256(root_material, "OPA-CAP-RATCHET-INIT-V1|" || u64(base))` and steps forward monotonically through one-way compression `K_e = HMAC-SHA256(K_{e-1}, "OPA-CAP-RATCHET-STEP-V1|" || u64(e))` (an optional `"direct_kdf"` mode derives epochs independently from root material when random access is needed). Instead of distributing the root seed to edge verifiers, the control plane exports `VerifierKeyWindow` holding only the active three-epoch window `{K_{e-1}, K_e, K_{e+1}}` and calls `prune_before` / `gc_before` as closed epochs age past the grace boundary. Even complete memory disclosure of an edge verifier exposes keys only for the active window, preventing retroactive forgery of archived epochs.
2. **Length-Prefixed Canonical Capability Tokens (`CapabilityToken`, `CapabilityIssuer`):** Tokens carry version `1`, `epoch_id`, 16-hex-char `token_id`, validated `subject_id`, canonically sorted unique `scopes`, integer timestamps `(issued_at_s, expires_at_s)` anchored so `issued_at_s // L == epoch_id`, and a 128-bit truncated tag (`32` hex characters) computed over a binary length-prefixed preimage (`OPA-CAP-TOKEN-V1\x00 || u8(version) || u64(epoch_id) || len32+bytes(...)`). Using explicit 32-bit length prefixes inside the HMAC input closes any separator-shifting ambiguity across variable-length subjects and scope sets.
3. **Associative Epoch-Scoped Delta Bloom Plane (`DeltaBloomFilter`, `RevocationWindowStore`):** Each epoch `e` owns an independent Bloom filter parameterized for `expected_revocations = n` and target false-positive bound `p_fp`, keyed with domain-separated SHA-256 double hashing bound to `(epoch_id, token_id)`. Because the hash domain includes `epoch_id`, revoking `token_id` in epoch `e` never causes cross-epoch false positives if an identifier collides or repeats in epoch `e + 1`. Multiple control-plane shards emit independent partial deltas for the same epoch that merge associatively and commutatively via bitwise `OR` (`delta_A.merge(delta_B)`). Every edge node stores incoming deltas inside `RevocationWindowStore` and calls `gc_expired(cur_epoch, max_retained_back=1)` on rollover so resident RAM stays bounded to at most two epoch filters regardless of total uptime.
4. **Stateless Edge Verification Gate (`EpochCapabilityVerifier`):** Each incoming request passes five deterministic local stages: (a) disjoint epoch + clock-skew grace classification, (b) epoch-to-issuance alignment (`issued_at_s // L == epoch_id`), (c) skew-adjusted validity bounds (`issued_at_s - G <= now_s <= expires_at_s + G`) and required scope membership, (d) constant-time HMAC tag verification (`hmac.compare_digest`), and (e) `DeltaBloomFilter.contains(token_id)` lookup returning structured `VerificationResult(ok, reason, epoch_relation)`.

## Algorithms, Data Structures & Operating Parameters

### Disjoint Skew-Grace Invariant and Key Lifecycle

To tolerate clock offset up to `±G` (`skew_grace_s`) across issuers and verifiers without allowing a stale epoch key to remain active throughout epoch `cur`, the verifier enforces `0 <= G < L // 2`. Strict inequality guarantees that the trailing backward grace interval `[0, G]` and leading forward grace interval `[L - G, L - 1]` inside every epoch `cur` are mathematically disjoint:

```text
Given wall clock now_s, epoch length L > 0, skew grace 0 <= G < L // 2:
  cur_epoch = now_s // L
  offset    = now_s % L

  classify_epoch(token_epoch, now_s):
    if token_epoch == cur_epoch:
        return (ACCEPT, "current")
    if token_epoch == cur_epoch - 1 and offset <= G:
        return (ACCEPT, "prev_grace")
    if token_epoch == cur_epoch + 1 and (L - offset) <= G:
        return (ACCEPT, "next_grace")
    return (REJECT, "epoch_outside_grace")
```

Because `token_epoch == cur_epoch - 1` is accepted only for `offset <= G`, every token minted during epoch `e` becomes unconditionally unverifiable at wall-clock time `(e + 1) * L + G + 1` even if its nominal `expires_at_s` was longer, capping worst-case uncollected exposure and enabling deterministic deletion of `K_e` and epoch `e`'s `DeltaBloomFilter` immediately once `cur_epoch >= e + 2` (or right after `offset > G` in epoch `e + 1`).

### Bloom Sizing, Kirsch-Mitzenmacher Double Hashing, and Wire Header

Given design revocation capacity `n` per epoch and target false-positive probability `p in (0, 1)`, filter bit count `m` (rounded up to whole octets) and hash count `k` follow classic optimal sizing:

```text
m_bits = ceil( -n * ln(p) / (ln(2)^2) ) rounded up to a multiple of 8
k      = max(1, round((m_bits / n) * ln(2)))
```

For each probe index `i in 0 .. k - 1`, `DeltaBloomFilter` computes one SHA-256 digest `d = SHA256("OPA-CAP-BLOOM-V1|" || u64(epoch_id) || "|" || token_id)`, unpacks two 64-bit unsigned words `(h1, h2) = unpack(">QQ", d[:16])`, forces `h2 |= 1` whenever `h2 % m_bits == 0` to prevent zero stride, and probes `pos_i = (h1 + i * h2 + i * i) % m_bits`. Adding quadratic term `i * i` avoids secondary clustering when `m_bits` shares small factors with `h2`. Theoretical false-positive probability after `n` insertions is `(1 - exp(-k * n / m_bits)) ** k`. Wire frames prepend a fixed 20-byte big-endian header `OBLF (4B) || epoch_id (8B) || num_bits (4B) || num_hashes (4B) || inserted_count (4B)` (note: total 24-byte header `>4sQIII`: 4 + 8 + 4 + 4 + 4 = 24 bytes) before `m_bits // 8` raw bitset bytes.

| Operating Parameter | Reference Default | Constraint / Rationale |
| --- | --- | --- |
| `epoch_len_s` (`L`) | `300` s (5 min) | Balances epoch key rotation frequency vs revocation window size |
| `skew_grace_s` (`G`) | `15` s | Strictly `< L // 2`; tolerates NTP/chrony drift across edge boundary |
| `target_fp` (`p`) | `0.005` (0.5%) | `11,032` bits (`k = 8`, `1,403` B wire) at `n = 1,000` revocations |
| `mac_hex` truncation | `128` bits (`32` hex) | Truncated HMAC-SHA256 over canonical length-prefixed binary preimage |
| `max_retained_back` | `1` previous epoch | Bounds `RevocationWindowStore` memory to `<= 2` active epoch filters |

## Worked Example & Reproducible Benchmarks

### Epoch Rollover Trace (`L = 300`, `G = 15`)

Suppose the cluster operates at epoch `11` (`t = 3300..3599`) followed by epoch `12` (`t = 3600..3899`). At `t = 3580`, `CapabilityIssuer` mints token `aaaabbbbccccdddd` for `edge-sensor-1` (`ttl_s = 60`, expiring at `t = 3640`) tagged with `epoch_id = 3580 // 300 = 11` and authenticated under `K_11`. At `t = 3615`, clock `now_s` sits at `cur_epoch = 12` and `offset = 15 <= G`: the verifier classifies epoch `11` as `prev_grace`, validates `K_11` inside `VerifierKeyWindow`, verifies absence in epoch `11`'s `DeltaBloomFilter`, and accepts. One second later at `t = 3616` (`offset = 16 > G`), the verifier immediately rejects the exact same token with `epoch_outside_grace`, enabling deterministic retirement of `K_11` and epoch `11` revocation state. Conversely, a sibling issuer whose clock runs 10 seconds fast mints a `token_id` in epoch `13` (`t_issued = 3900`); when received at `t_now = 3885` (`L - offset = 15 <= G`), the verifier accepts via `next_grace` once `K_13` is pre-staged in `VerifierKeyWindow`, rejecting earlier than `t = 3884` (`epoch_outside_grace`).

### Measured Benchmark Comparison (`benchmark.py`, Seed `20261217`)

Running `python -B disclosures/crypto-verif-0005/code/benchmark.py` executes `10,000` token verifications (`9,000` valid including 5% cross-epoch boundary probes and `1,000` revoked probes) across `10` epochs (`n = 1,000` revocations per epoch, `target_fp = 0.005`, `16,000` B raw 16-char ID list vs `1,403` B Bloom wire frame, `2.5 ms` modeled central revocation RPC round trip):

| Architecture | Revoked Catch Rate | Empirical FPR | Effective Latency (us/op) | Throughput (ops/s) | Revocation Wire Size (B/epoch) | Peak Edge Store RAM (B) |
| --- | --- | --- | --- | --- | --- | --- |
| Proposed Epoch + Delta Bloom | `100.00%` (`1000/1000`) | `0.6111%` (`55/9000`) | `4.72` | `211,797` | `1,403` (`11.40x` smaller) | `2,758` (GC bounded) |
| Central Lookup (`2.5 ms` RTT) | `100.00%` (`1000/1000`) | `0.0000%` | `2,502.60` (`2.60` CPU) | `400` | `16,000` (`1.00x`) | `N/A` (central DB) |
| Unrevoked Stateless Bearer | `0.00%` (`0/1000`) | `0.0000%` | `2.57` | `389,783` | `0` | `0` |

Relative to the central revocation lookup baseline, the proposed scheme lowers per-request verification latency by **`530x`** (`2,502.60 us` to `4.72 us`) and compresses per-epoch revocation fanout by **`11.40x`** against 16-byte IDs (`5.70x` against 64-bit integer IDs, `8,000 B`), while retaining **`5.0x` lower peak edge RAM** (`2,758 B` vs `13,790 B`) via epoch garbage collection.

### Delta Bloom Capacity/False-Positive Sweep (`n = 1,000`, `10,000` Clean Probes)

| Target `p_fp` | Allocated Bits (`m`) | Hash Count (`k`) | Wire Frame Bytes | Compression vs `16,000` B Raw | Theoretical FPR | Measured Empirical FPR |
| --- | --- | --- | --- | --- | --- | --- |
| `0.020` | `8,144` | `6` | `1,042` | `15.36x` | `2.0075%` | `2.2400%` |
| `0.010` | `9,592` | `7` | `1,223` | `13.08x` | `1.0005%` | `1.0400%` |
| `0.005` | `11,032` | `8` | `1,403` | `11.40x` | `0.5007%` | `0.5800%` |
| `0.001` | `14,384` | `10` | `1,822` | `8.78x` | `0.0997%` | `0.0700%` |

## Edge Cases & Failure Modes

1. **Issuer or Verifier Clock Drift Exceeding `skew_grace_s`:** If a host clock jumps backward or forward past `G` seconds due to broken time sync, legitimate boundary tokens fail cleanly with `epoch_outside_grace` rather than expanding the active key window. Callers recover deterministically by re-minting under the active epoch (`now_s // L`), preventing unbounded replay windows. Raising `G` past `L // 2 - 1` is explicitly forbidden in `EpochCapabilityVerifier.__init__` so two adjacent epochs can never claim the same instant simultaneously.
2. **Bloom Filter Saturation During Mass-Revocation Spikes:** If revocations inside a single epoch spike unexpectedly above design capacity `n`, `DeltaBloomFilter.estimated_unique_count()` detects bitset saturation (`fill_ratio` approaching `50%+`) and rising `theoretical_fp_rate()`. Callers or gateways receiving `"revoked_in_bloom"` on an urgent request (false positive at ~0.5%) may either fall back to central introspection as a rare slow path (`< 1%` traffic, preserving `> 99%` central load offload) or rotate immediately into a forced sub-epoch via key re-generation.
3. **Control-Plane Fanout Lag Across Epoch Boundaries:** If an edge verifier misses `VerifierKeyWindow` pre-staging for `cur_epoch + 1` while an aggressive issuer clock jumps into `next_grace`, verification fails deterministically with `missing_epoch_key` (never degrading into signature bypass). Pre-pushing `{cur_epoch, cur_epoch + 1}` ahead of boundary rollover eliminates transition misses.
4. **Partial Sharded Delta Delivery Ordering:** Different control-plane issuers or revocation collectors may publish partial deltas out of order for the same `epoch_id`. Because `DeltaBloomFilter.merge` performs bitwise `OR` over fixed `(epoch_id, m, k)` filters, delivery order never changes the final bitset, eliminating vector-clock reconciliation.
5. **Delimiter Injection or Token Preimage Tampering:** Attempts to pass empty fields, `|` or `,` characters inside `subject_id` or `scopes`, mismatched `epoch_id != issued_at_s // L`, or truncated/modified hex tags fail validation before MAC comparison or during `hmac.compare_digest` with distinct failure codes (`malformed_token`, `epoch_mismatch`, `invalid_mac`).

## Verification Summary

All functional invariants, boundary transitions, Bloom false-positive bounds, and associative merge/GC behaviors were verified locally in pure Python (`3.12`) with zero external dependencies:

- `python -B -m unittest discover -s disclosures/crypto-verif-0005/code -v`: **`Ran 7 tests in 0.016s — OK`** covering tamper rejection (`invalid_mac`), exact boundary transitions at `skew_grace_s` and `skew_grace_s + 1` for both `prev_grace` and `next_grace`, zero false negatives across `500` revoked tokens, empirical FPR bound verification (`< 2.5%` on `target_fp = 0.01` over `5,000` trials), bitwise-OR merge commutativity + `from_bytes` round-trip + `gc_expired` memory release, scope/TTL enforcement, and cross-epoch isolation of shared `token_id` values.
- `python -B disclosures/crypto-verif-0005/code/benchmark.py`: produced exact measured throughput, effective latency, wire compression, GC memory ceiling, and `target_fp` sweep metrics reported in Section 4.
- `tools/safety_and_redact.py`: confirmed zero confidentiality, credential, or dual-use findings (`[]`).
- `tools/desk.py render`, `tools/desk.py timestamp` (RFC 3161 TSA at `https://freetsa.org/tsr`), `tools/desk.py manifest`, and `tools/desk.py check` validate multi-page PDF structure, canonical payload SHA-256 digest binding, and full bundle integrity prior to merge.

## License & AI-Assistance Disclosure

- **Technical Specification and Diagram (`disclosure.md`, `diagrams/architecture.svg`):** Dedicated to the public domain under **CC0 1.0 Universal (`CC0-1.0`)**.
- **Reference Implementation, Benchmark, and Unit Tests (`code/*.py`):** Licensed under the **Apache License, Version 2.0 (`Apache-2.0`)**, including its express patent grant.
- **AI-Assistance Disclosure:** Drafted, implemented, and verified with assistance from **Gemini 4** (`gemini-4-neon`), with all executable assertions, prior-art citations, benchmark timings, and cryptographic integrity checks verified deterministically against the committed files.
