# Threshold Quorum Attestation Aggregator with Weighted Stake-Cap Quotas and Equivocation-Slashing Evidence Receipts

**Disclosure ID:** `crypto-verif-0008`  
**Domain Track:** `crypto-verif`  
**CPC Classifications:** `H04L 9/08`, `H04L 9/32`

## Problem Statement & Closest Prior Art

Software release pipelines, transparent binary registries, cross-domain oracle feeds, and checkpoint signers rely on multi-signer threshold quorums so that no single compromised key can certify a forged state root. Two operational failures weaken conventional weighted threshold multisignatures:

1. **Silent Sybil Concentration and Naive-Clamp Overshoot:** An operator controlling 45.0% of raw stake across ten distinct keys can satisfy a 66.67% threshold by colluding with just one 22.0% ally domain (67.0% combined). A naive single-pass clamp at `0.25 * W_raw` (`2,500` out of `10,000`) appears to cap that domain, yet reducing total denominator weight from `10,000` to `8,000` immediately inflates the clamped domain's actual share to `2,500 / 8,000 = 31.25%`, violating the policy cap by `625 bps`.
2. **Unprovable Partition Double-Signing:** When a validator signs conflicting roots `root_a` and `root_b` for the same `(epoch, slot)` across separated network views, stateful log inspection alone cannot prove misconduct to an offline auditor that holds only a compact roster root.

The automated multi-source prior-art scan (`prior_art_report.json`, scanned `2026-12-23T08:22:09Z`) screened `15` unique indexed references across OpenAlex, arXiv, and Europe PMC (`source_status.openalex = "ok"`, `source_status.arxiv = "ok"`, `source_status.europepmc = "ok"`, `source_status.uspto_patentsview = "skipped_no_api_key"`). It returned `novelty_verdict = "NOVEL_DELTA_CONFIRMED"` with `max_overlap_score = 0.0345` (duplicate threshold `0.75`). None of the five closest retrieved references combines exact integer iterative water-filling domain stake-cap projection with Hamilton intra-domain apportionment, a minimum distinct-domain quorum rule, `w = 4` Straus multi-scalar batch verification of even-Y secp256k1 Schnorr signatures, and self-contained offline-verifiable Merkle-rooted dual-root equivocation receipts:

- *The Asymmetric Attack Surface of Fiat Substitutes: A Measurement Framework and Owner-Bound Offline Custody Architecture* (OpenAlex, 2026, https://doi.org/10.5281/zenodo.23888253, overlap `0.0345`) defines loss-intensity measurement and custody threat modeling rather than a stake-capped quorum aggregator with cryptographic double-sign evidence receipts.
- *SoK: Design Choices in Tendermint BFT Consensus* (OpenAlex, 2026, https://doi.org/10.48550/arxiv.2611.15847, overlap `0.0286`) surveys consensus engine architecture and ABCI separation without specifying exact integer active-set water-filling domain caps, Hamilton apportionment, or stateless dual-root Schnorr equivocation receipts verified solely against a Merkle roster root.
- *Release-Bound Withdrawal Authorization for Bitcoin Custody* (OpenAlex, 2026, https://doi.org/10.48550/arxiv.2611.25231, overlap `0.0284`) orders withdrawal permits against a pause journal during chain reorganizations rather than capping operator-domain quorum weight or batch-verifying multi-domain attestation certificates.
- *Evidence-Carrying Cognitive Mesh on DePIN* (OpenAlex, 2026, https://doi.org/10.5281/zenodo.18478742, overlap `0.028`) describes policy-bounded decentralized inference nodes without threshold quorum stake-cap enforcement or cryptographic equivocation slashing proofs.
- *FlowNet: A Verifiable, Population-Scale Liquid-Democracy Tally over an $O(n)$ Byzantine-Fault-Tolerant Core* (OpenAlex, 2026, https://doi.org/10.48550/arxiv.2612.04690, overlap `0.0269`) addresses transitive delegation tallying on a BFT core rather than offline release-quorum aggregation with hard per-domain share caps (`w_d * 10000 <= cap_bps * W_eff`) and Merkle-backed double-sign receipts.

This disclosure specifies, implements, and benchmarks a pure Python standard-library aggregator (`quorum_aggregator.py`). Under a 32-validator Sybil test where `dom-0` holds `45.0%` raw weight across ten keys and `domain_cap_bps = 2500`, exact integer water-filling caps both `dom-0` and `dom-1` strictly at `1,650 / 6,600 = 25.00%` (`0` cap violations, preventing two-domain capture at `50.00%`), while double-sign quarantine immediately drops a borderline conflicting root from `4,525` (quorum reached) to `4,325` (rejected) and emits a `1,287`-byte receipt verified offline in `2.83 ms` using only `roster_root`.

## Detailed Technical Architecture

![Threshold Quorum Attestation Aggregator Architecture](diagrams/architecture.svg)

The system comprises four cooperating modules inside `quorum_aggregator.py`, all operating deterministically with zero external dependencies:

1. **Canonical Validator Roster and Merkle Commitment (`ValidatorRecord`, `ValidatorRoster`):** Each validator entry carries `(validator_id, domain_id, raw_weight, pubkey_hex)`, validated on construction for positive integer weight and an on-curve compressed 33-byte secp256k1 public key. Records sort canonically by `validator_id` and form a binary SHA-256 Merkle tree using distinct domain-separation prefixes (`OPA-CV08-LEAF\x00` for canonical JSON leaves and `OPA-CV08-NODE\x00` for internal nodes; odd-level leaves duplicate the trailing node). The 32-byte `roster_root` commits the entire set so any verifier can authenticate a validator record via an `O(log N)` inclusion proof.
2. **Exact Integer Water-Filling Stake-Cap Engine (`compute_effective_weights`):** Groups validators by `domain_id` and computes the exact fixed-point ceiling `cap_limit` over all domains so that every domain's post-redistribution effective weight satisfies `w_d * 10000 <= domain_cap_bps * W_eff`. Within each capped domain, `cap_limit` is divided among individual member keys using deterministic largest-remainder (Hamilton) apportionment with lexicographic `validator_id` tie-breaking, guaranteeing that intra-domain effective weights sum exactly to `cap_limit`.
3. **Attestation Ingest and Double-Sign Quarantine Gate (`QuorumAggregator`):** Accepts `Attestation` messages whose domain-separated SHA-256 digest (`OPA-CV08-ATT\x00`) binds `(roster_root, epoch, slot, root_hash, validator_id)`. Invalid signatures, mismatched `roster_root`, wrong `epoch`/`slot`, and unknown validators are rejected before state mutation. Exact duplicate attestations return `ignored:duplicate` idempotently. Whenever a validator submits a valid signature for a second distinct `root_hash` in the same `(epoch, slot)`, the aggregator moves `validator_id` into `slashed_validators`, removes its weight from every root bucket in that slot, and emits a canonical `EquivocationReceipt` containing the validator record, its Merkle inclusion proof, and both canonically ordered `(root_hash, signature)` pairs.
4. **Certificate Finalizer and Straus Batch Verifier (`QuorumCertificate`, `verify_quorum_certificate`, `verify_equivocation_receipt`):** Finalization requires three joint invariants among non-slashed signers: effective weight meets `threshold_bps * W_eff`, participating distinct domains meet `min_distinct_domains`, and every contributing domain stays at or below `cap_limit`. Verification checks canonical roster index ordering, signer bitmap equality, policy hash, domain-cap compliance, and either individual Schnorr checks or a `w = 4` Straus simultaneous multi-scalar check sharing one 256-bit doubling loop.

## Algorithms, Data Structures & Operating Parameters

### Exact Integer Active-Set Water-Filling Projection

Let `D[g]` denote the sum of `raw_weight` for domain `g`, `c = domain_cap_bps` in `[1, 10000]`, and check feasibility `|G| * c >= 10000`. Partition domains into uncapped set `U` (initially all domains) and capped set `C` (initially empty). In each iteration:

```text
S_U = sum(D[g] for g in U)
denom = 10000 - |C| * c
cap_limit = floor(c * S_U / denom)
newly_capped = [g in U where D[g] > cap_limit]
if newly_capped is empty: stop
move newly_capped from U into C
```

Because `|C|` increases strictly whenever the loop continues and `|G| * c >= 10000`, the loop terminates in at most `|G|` iterations. At exit, every uncapped domain satisfies `D[g] <= cap_limit` and `W_eff = sum(min(D[g], cap_limit))`. To absorb integer-floor rounding drift, a single post-loop guard decrements `cap_limit` by `1` while `cap_limit * 10000 > c * W_eff` (each decrement lowers the left-hand side by `10,000` and the right-hand side by at most `|C| * c < 10,000`). Notice that if domain `d` splits its stake across `m` Sybil keys inside `domain_id`, `D[d]` is unchanged, so Sybil key splitting gains zero extra voting weight.

### Even-Y secp256k1 Schnorr and w=4 Straus Batch Verification

Signatures use secp256k1 (`y^2 = x^3 + 7 mod P`, subgroup order `N`) in Jacobian projective coordinates `(X, Y, Z)` with deterministic SHA-256 nonces prefixed by `OPA-CV08-NONCE\x00`. If the nonce point `R = k * G` has odd `y`, `k` is negated modulo `N` so `R.y` is even, letting signatures omit a parity bit (`r_x` is 32 bytes, `s` is 32 bytes). Challenge scalars use `e = int(SHA256(OPA-CV08-CHAL\x00 || r_x || pub_compressed || msg_digest)) mod N`.

Single verification checks `s*G + (N - e)*P + (-R) == O`. Batch verification over `k` signers assigns 128-bit weights `z_i` (`OPA-CV08-BATCH\x00 || seed || i`) and evaluates:

```text
sum_i (z_i * R_i) + sum_i ((z_i * e_i mod N) * P_i) + ((-sum_i z_i * s_i) mod N) * G == O
```

One 64-iteration nibble scan (`w = 4`, 4 doublings per nibble = 256 total doublings across all `2k + 1` points) replaces `256k` doublings during individual verification. When `batch_verify_schnorr` returns `False`, `identify_invalid_signatures` falls back to individual verification to pinpoint forged signer identifiers.

### Operating Parameters

| Parameter | Default / Range | Role |
| --- | --- | --- |
| `domain_cap_bps` | `2500` (`[1, 10000]`) | Maximum allowed share per domain in basis points of `W_eff` |
| `threshold_bps` | `6667` (`[1, 10000]`) | Quorum acceptance threshold in basis points of `W_eff` |
| `min_distinct_domains` | `3` (`>= 1`) | Minimum unique domains required to finalize a certificate |
| `batch_window_w` | `4` bits | Straus simultaneous multi-scalar multiplication window |
| `batch_seed` | Optional `bytes` | Deterministic `cert_digest` in benchmarks; CSPRNG seed online |
| `hash_domains` | `OPA-CV08-*` | Separate prefixes for leaf, node, nonce, challenge, batch, att, equiv |
| `signature_size` | `64` bytes | 32-byte even-Y `r_x` plus 32-byte scalar `s` |

## Worked Example & Reproducible Benchmarks

Running `python -B disclosures/crypto-verif-0008/code/benchmark.py` (`seed = 20261223`) evaluates two deterministic suites.

In the Sybil capture-resistance suite, `32` validators span `6` domains (`W_raw = 10,000`): `dom-0` splits `4,500` raw weight (`45.0%`) across `10` keys, `dom-1` holds `2,200` (`22.0%`), and `dom-2` through `dom-5` hold `1,000`, `900`, `800`, and `600`. Policy enforces `domain_cap_bps = 2500`, `threshold_bps = 6667`, and `min_distinct_domains = 3`.

| Weighting Mode | `W_eff` | `dom-0` Eff. | `dom-1` Eff. | Max Share (bps) | Cap Violated | `dom-0+dom-1` (bps) | 2-Domain Capture |
| --- | ---: | ---: | ---: | ---: | --- | ---: | --- |
| `uncapped_weighted_quorum` | `10,000` | `4,500` | `2,200` | `4,500.0` | `True` | `6,700.0` | `True` |
| `naive_onetime_clamp` | `8,000` | `2,500` | `2,200` | `3,125.0` | `True` | `5,875.0` | `False` |
| `waterfill_capped_quorum` | `6,600` | `1,650` | `1,650` | `2,500.0` | `False` | `5,000.0` | `False` |

Under `waterfill_capped_quorum`, iteration 1 computes `cap = floor(2500 * 10000 / 10000) = 2500`, capping `dom-0` (`4500`). Iteration 2 computes `S_U = 5500`, `denom = 7500`, `cap = floor(2500 * 5500 / 7500) = 1833`, capping `dom-1` (`2200`). Iteration 3 computes `S_U = 3300`, `denom = 5000`, `cap = floor(2500 * 3300 / 5000) = 1650`. None of `dom-2..dom-5` exceeds `1,650`, giving `W_eff = 1650 + 1650 + 1000 + 900 + 800 + 600 = 6,600` and exact `1650 / 6600 = 25.00%` share for both capped domains. For equivocation quarantine (`epoch = 7, slot = 42`), `dom-0`, `dom-1`, `dom-2`, and one `dom-3` validator (`v-d3-00`) certify `root_a` with weight `4,525 >= 4,401` (`quorum_reached = True`). When `v-d2-00` (weight `200`) double-signs `root_b`, the aggregator returns `slashed:equivocation`, drops `root_a` to `4,325` (`quorum_reached = False`), and emits a `1,287`-byte receipt that verifies offline (`valid_equivocation_receipt`).

The scaling suite tests `N` in `{16, 32, 64, 128}` across `8` domains with `75%` quorum participation (`domain_cap_bps = 2500`, `threshold_bps = 6667`, `min_distinct_domains = 4`):

| Validators (`N`) | Signers (`k`) | Water-Fill (ms) | Indiv. Verify (ms) | Batch Verify (ms) | Speedup | Cert (B) | Receipt (B) | Proof Depth | Receipt Verify (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `16` | `12` | `0.020` | `16.97` | `9.32` | `1.82x` | `2,236` | `1,202` | `4` | `2.87` |
| `32` | `24` | `0.024` | `33.55` | `17.61` | `1.90x` | `3,993` | `1,293` | `5` | `2.83` |
| `64` | `48` | `0.037` | `70.11` | `34.59` | `2.03x` | `7,506` | `1,384` | `6` | `2.92` |
| `128` | `96` | `0.045` | `141.54` | `69.27` | `2.04x` | `14,530` | `1,475` | `7` | `2.83` |

Batch verification speedup rises from `1.82x` at `N = 16` to `2.04x` at `N = 128` (`96` signers), while water-fill projection remains sub-50 microseconds (`0.045 ms`). Equivocation receipt size grows linearly in Merkle depth (`+91` JSON bytes per doubling of `N`) and stays under `1.5 KB` even at `128` validators, verifying offline in under `3 ms`.

## Edge Cases & Failure Modes

1. **Infeasible Domain Cap Configuration:** If `len(domains) * domain_cap_bps < 10000` (for example, `6` domains capped at `1000 bps`), `compute_effective_weights` raises `ValueError` immediately rather than producing an unreachable denominator.
2. **Exact Equal-Share Rounding Boundary:** On four domains with raw weights `(999, 1000, 1000, 1001)` and `domain_cap_bps = 2500`, iterative capping reduces `cap_limit` from `1000` to `999` so all four domains sit at `999 / 3996 = 2500.0 bps` with zero overshoot.
3. **Adversarial Batch-Weight Grinding:** Deriving `z_i` deterministically from `cert_digest` enables reproducible benchmarking, but online verifiers accepting certificates from untrusted aggregators should supply a fresh 16-to-32-byte CSPRNG `batch_seed` so a signer cannot grind signature nonces against fixed batch weights.
4. **Identical-Root Re-Signing vs Equivocation:** Replaying the same attestation returns `ignored:duplicate`; submitting a valid second signature for the same `root_hash` returns `ignored:same_root_resigned` without triggering false slashing. Only two valid signatures over strictly distinct `root_hash` values (`root_a < root_b`) for identical `(roster_root, epoch, slot, validator_id)` produce an `EquivocationReceipt`.
5. **Same-Weight Two-Domain Collusion:** When two domains hold `50%` effective weight against a `45%` threshold but `min_distinct_domains = 3`, `root_status` marks `meets_weight = True` and `meets_domains = False`, returning `None` from `finalize_quorum`.
6. **Public-Key and Scalar Validation:** Off-curve compressed points, zero or out-of-range `s >= N`, wrong `roster_root`, wrong `epoch`/`slot`, duplicate `signer_ids`, non-canonical signer ordering, or mismatched `signer_bitmap_hex` all fail verification cleanly.

## Verification Summary

All tests and benchmarks ran locally on Python `3.14.3` using only the Python `3.12+` standard library:

- `python -B -m unittest discover -s disclosures/crypto-verif-0008/code -p "test_*.py" -v`: **`Ran 6 tests in 0.151s -- OK`**, verifying:
  - `test_secp256k1_schnorr_sign_verify_and_tamper_rejection` (valid, flipped message, mutated scalar, wrong key, batch check, invalid-signer identification)
  - `test_waterfill_domain_cap_enforces_exact_quota_under_sybil_split` (Sybil neutrality, exact intra-domain Hamilton sum, `999/1000/1000/1001` boundary)
  - `test_quorum_certificate_batch_and_individual_verification_and_forgery_detection` (batch and individual agreement, forged signature rejection)
  - `test_min_distinct_domains_blocks_concentrated_collusion` (2-domain collusion rejected despite exceeding weight threshold)
  - `test_equivocation_detection_slashing_quarantine_and_offline_receipt_verification` (weight removed from both roots, receipt verified using only `roster_root`, wrong root rejected, identical-root builder rejected)
  - `test_edge_cases_duplicates_wrong_slot_infeasible_cap_and_validation` (duplicate idempotence, slot mismatch, invalid signature, infeasible cap, invalid bounds)
- `python -B disclosures/crypto-verif-0008/code/benchmark.py`: verified `cap_violated = False` (`2,500.0 bps`, `W_eff = 6,600`) versus `uncapped_weighted_quorum` (`4,500.0 bps`, captured) and `naive_onetime_clamp` (`3,125.0 bps`, violated), equivocation quarantine (`4,525 -> 4,325`, `1,287 B`, offline verified), and `1.82x` to `2.04x` Straus batch verification speedup across `N = 16..128`.
- `tools/verify_disclosure.py` (`Gate A`, `Gate B`, `Gate C`): executes isolated unittest checks, validates `prior_art_report.json` (`NOVEL_DELTA_CONFIRMED`), SVG sanitization, safety/confidentiality scans, multi-page PDF integrity, RFC 3161 `.tsr` digest binding, and exact SHA-256 entries in `manifest.json`.

## License & AI-Assistance Disclosure

- **Technical Specification and Diagram (`disclosure.md`, `diagrams/architecture.svg`):** Dedicated to the public domain under **CC0 1.0 Universal (`CC0-1.0`)**.
- **Reference Implementation, Benchmark, and Unit Tests (`code/*.py`):** Licensed under the **Apache License, Version 2.0 (`Apache-2.0`)**, including its express patent license grant.
- **AI-Assistance Disclosure:** Drafted, implemented, and verified with assistance from **Gemini 4** (`gemini-4-neon`). Every unit test, synthetic benchmark figure, and cited reference URL was executed and verified locally against the committed bundle files prior to publication.
