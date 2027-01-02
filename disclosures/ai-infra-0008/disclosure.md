# Deterministic Multi-Tenant Embedding Cache with Semantic Locality Bucketing and Staleness-Bounded Model-Version Epochs

**Disclosure ID:** `ai-infra-0008`  
**Domain Track:** `ai-infra`  
**CPC Classifications:** `G06N 20/00`, `G06F 16/903`

## Problem Statement & Closest Prior Art

Multi-tenant retrieval-augmented generation (RAG) services repeatedly compute dense query embeddings for exact repeats, formatting variants (case, whitespace, Unicode punctuation, zero-width artifacts), and minor morphological paraphrases. Naive caching strategies fail under production conditions in three distinct ways:

1. **Missed Reuse Under Strict Exact-String Scoping:** Tenant- and epoch-isolated raw-string LRU caching (`scoped_exact_lru`) preserves correctness (`0` stale hits, `0` cross-tenant leaks), yet misses every formatting variant and minor paraphrase. On our 4,000-query multi-tenant trace, `scoped_exact_lru` achieves only a `51.82%` hit rate (`1,927` encoder calls, `2.061x` speedup over uncached execution).
2. **Cross-Tenant Leakage and Rollover Staleness in Shared Caches:** Un-prefixed shared caches (`global_exact_lru` and `naive_lsh_cache`) achieve high nominal hit rates (`71.17%` and `97.70%`) only by violating isolation and version boundaries. Following an embedding-model rollover from `embed-v1` (epoch `1`) to `embed-v2` (epoch `2`), `global_exact_lru` serves `1,673` stale vectors and `2,083` cross-tenant hits with `1.1344` maximum cosine error (`1 - cos`). Unverified `naive_lsh_cache` serves `1,956` stale vectors and `2,389` cross-tenant hits with `1.1677` maximum cosine error, returning near-orthogonal or inverted vectors that corrupt downstream vector retrieval.
3. **Noisy-Neighbor Eviction and Uncalibrated LSH Collisions:** Even inside a single tenant and epoch, raw SimHash bucket matching admits distinct-intent confuser queries that share vocabulary prefixes, while a single tenant emitting a burst of unique queries flushes hot entries belonging to low-volume sibling tenants from a shared FIFO/LRU table. (Fair-share eviction protects non-bursting peers without sacrificing bounded capacity.)

The automated multi-source prior-art scan (`prior_art_report.json`, `2027-01-02T08:20:17Z`) screened `15` unique indexed references (`source_status.arxiv = "ok"`, `source_status.europepmc = "ok"`, `source_status.openalex = "error:HTTPError"`, `source_status.uspto_patentsview = "skipped_no_api_key"`), returning `novelty_verdict = "NOVEL_DELTA_CONFIRMED"` with `max_overlap_score = 0.0675` (duplicate threshold `0.75`). None of the five closest retrieved references integrates deterministic NFKC canonicalization, banded 64-bit BLAKE2b SimHash indexing, cryptographic per-tenant/model/epoch namespace prefixing with optional bounded grace windows, per-namespace online Lipschitz cosine-error gating, and largest-tenant-first LRU quota eviction:

- *Cost-Governed RAG: Unified Per-Tenant Cost Attribution Across Retrieval and Generation in Multi-Tenant LLM Systems* (arXiv, 2026, http://arxiv.org/abs/2607.12188v1, overlap `0.0675`) meters per-tenant retrieval and embedding API costs without specifying a deterministic SimHash locality cache, monotonic model-version epoch namespace prefixing, or an online Lipschitz feature-cosine admission gate.
- *Synthetic-to-Real Text-Based Person Anomaly Search via Multi-Model Retrieval Fusion and Cross-Encoder Reranking* (arXiv, 2026, http://arxiv.org/abs/2610.31930v1, overlap `0.0578`) targets image-text anomaly retrieval fusion and cross-encoder reranking rather than low-latency multi-tenant query-embedding caching with epoch-bounded invalidation.
- *Which Eviction Policy Should an LLM Cache Use? A Systematic Study Across Workloads, Capacities, and Encoders* (arXiv, 2026, http://arxiv.org/abs/2608.20280v3, overlap `0.0449`) compares seven cache eviction policies (FIFO, LRU, LFU, ARC, GDSF, SISO, semantic redundancy) on response caches without combining canonical SimHash locality buckets, cryptographic tenant/epoch key isolation, rolling grace windows, or per-namespace Lipschitz error calibration.
- *AdaGReS: Adaptive Greedy Context Selection via Redundancy-Aware Scoring for Token-Budgeted RAG* (arXiv, 2025, http://arxiv.org/abs/2512.25052v1, overlap `0.0404`) selects retrieved document chunks under token budgets rather than caching dense query vectors under bounded cosine distortion across model-version upgrades.
- *CertEx: Exact Visual Retrieval at Scale by Certified Exclusion* (arXiv, 2026, http://arxiv.org/abs/2610.21325v3, overlap `0.0398`) accelerates exact k-nearest-neighbor vector search via geometric exclusion bounds rather than caching incoming text queries using sparse-feature SimHash bucketing, epoch-prefixed namespaces, and tenant-isolated eviction quotas.

This disclosure specifies, implements, and benchmarks a pure Python standard-library cache (`embedding_cache.py`) that reduces encoder invocations by `25.5%` relative to `scoped_exact_lru` (`1,435` vs `1,927` calls), increases effective hit rate from `51.82%` to `64.42%`, lifts simulated speedup from `2.061x` to `2.771x`, enforces `0` stale-epoch hits and `0` cross-tenant leaks across rollover, sweeps `525` obsolete entries at epoch transition, and holds observed maximum cosine error to `0.1344` (strictly below the `0.1400` configured ceiling; mean `0.0059`, p99 `0.0692`).

## Detailed Technical Architecture

![Deterministic Multi-Tenant Embedding Cache Architecture](diagrams/architecture.svg)

Every lookup passes through four coupled stages inside `EpochSimHashEmbeddingCache`:

1. **Deterministic Canonicalization and Sparse Feature Extraction (`canonicalize_text`, `extract_feature_vector`):** Incoming text undergoes Unicode NFKC normalization, removal of format/zero-width codepoints (`Cf`), whitespace folding of control characters (`Cc`), smart-quote and dash folding, lowercase normalization, punctuation stripping outside word apostrophes, and whitespace collapsing. The canonical string maps to a deterministic L2-normalized sparse vector combining word unigrams (`1.0`), word bigrams (`1.25`), and 4-character token-padded shingles (`0.45`).
2. **Domain-Separated Tenant and Epoch Namespace (`EpochRegistry`, `namespace_digest`):** Each tenant holds a monotonic `EpochState` recording `active_epoch`, `model_id`, `activated_at_s`, `grace_window_s`, and optional `prev_epoch`/`prev_model_id`. Every index key is prefixed with `ns_tag = SHA-256(tenant_id || "\0" || model_id || "\0" || model_epoch)[:16]`. Default lookups resolve strictly to `active_epoch`; rolling migrations may pass `requested_epoch`, which resolves to `prev_epoch` strictly while `grace_window_s > 0` and `now_s < activated_at_s + grace_window_s`. Once expired, callers fall back to `active_epoch` automatically, guaranteeing zero stale serving even before background garbage collection runs.
3. **Two-Tier Lookup with Verified Cosine Gate (`query`):** Tier 1 checks `_exact_index[(ns_tag, SHA-256(canonical)[:32])]` in `O(1)`. On a Tier-1 miss, Tier 2 computes a deterministic 64-bit weighted SimHash (`blake2b` with personalization `b"opa-simh"`), splits the signature into `8` disjoint 8-bit bands, and gathers candidate keys strictly from `(ns_tag, band_idx, band_val)`. Candidates must satisfy both `hamming_distance(sig, cand.simhash) <= 10` and `sparse_cosine(feats, cand.features) >= tau_feat(ns_tag)`, choosing the highest-cosine candidate (ties broken by smaller Hamming distance, then deterministic key order).
4. **Fair-Share Eviction, Per-Namespace Lipschitz Calibration, and Stale Sweeping:** Per-tenant `OrderedDict` pools enforce `max_entries_per_tenant` (`256`). When global occupancy reaches `max_total_entries` (`768`), `_evict_for_insert` evicts the LRU entry from whichever tenant holds the largest pool (ties broken by oldest `last_access_s`, then tenant ID), preventing bursty tenants from displacing smaller peers. Sampled shadow audits (`audit_rate = 0.05`) and cache-miss near-bucket candidates feed dense-versus-sparse distortion pairs into `_update_lipschitz`, updating `L_hat[ns_tag]` exclusively inside that namespace so no tenant leaks calibration state to another. `sweep_stale_epochs(now_s)` removes expired epoch entries and empty band buckets in a single linear pass.

## Algorithms, Data Structures & Operating Parameters

### Verified Feature-Cosine Bound and Online Lipschitz Calibration

Let `f(q)` denote the unit-L2 sparse feature vector of canonicalized query `q`, and let `e(q)` denote the unit-L2 dense embedding produced under `(model_id, model_epoch)`. For cosine distortion `d_cos(u, v) = 1 - dot(u, v)`, assume a local namespace bound `d_cos(e(q), e(c)) <= L^2 * d_cos(f(q), f(c))` with Lipschitz factor `L > 0`. To hold semantic-hit distortion within configured ceiling `eps = max_cosine_error`, the admission gate sets:

```text
tau_feat(ns_tag) = min(1.0, max(min_feature_cosine, 1.0 - eps / (L_hat[ns_tag] ** 2)))
```

Whenever the cache obtains an authoritative dense vector `e_true` for query `q` alongside a candidate `c` within the Hamming gate (either on a cache miss where `c` was a rejected near-neighbor, or during a sampled shadow audit on a semantic hit), and `feat_gap = 1.0 - sparse_cosine(f(q), f(c)) >= 0.01`, the calibrator computes:

```text
actual_err = max(0.0, 1.0 - dense_cosine(e_true, c.embedding))
L_obs      = sqrt(actual_err / feat_gap) * safety_margin
L_hat[ns]  = min(4.0, max(L_hat[ns], L_obs))
```

Because `L_hat[ns]` is monotonically non-decreasing inside a single `(tenant_id, model_id, model_epoch)` namespace and capped at `4.0`, sudden domain drift tightens `tau_feat` immediately while preserving zero cross-tenant information flow. During a shadow audit, if `actual_err > eps`, the query is reclassified as a `miss` and the authoritative vector `e_true` is returned and inserted.

### Operating Parameters

| Parameter | Default Value | Bound / Role |
| --- | --- | --- |
| `dim` | `256` (`>= 16`) | Dense unit-L2 embedding dimension |
| `num_bands` | `8` (`{2, 4, 8, 16}`) | Disjoint slices partitioning 64-bit SimHash |
| `max_hamming_dist` | `10` (`[0, 64]`) | Candidate Hamming pre-filter ceiling |
| `max_cosine_error` | `0.14` (`(0, 1)`) | Target upper bound on `1 - dense_cosine` |
| `min_feature_cosine` | `0.72` (`(0, 1]`) | Floor on verified sparse feature cosine |
| `max_entries_per_tenant` | `256` (`>= 1`) | Per-tenant LRU entry quota |
| `max_total_entries` | `768` (`>= per_tenant`) | Global cache entry ceiling |
| `lipschitz_init` | `1.05` (`> 0`) | Initial per-namespace distortion multiplier |
| `safety_margin` | `1.12` (`>= 1.0`) | Multiplicative headroom on observed `L_obs` |
| `audit_rate` | `0.05` (`[0, 1]`) | Probability of shadow ground-truth re-encode on semantic hit |
| `encode_latency_ms` | `12.0` (`> 0`) | Simulated dense encoder forward-pass latency |
| `exact_hit_latency_ms` | `0.08` | Simulated Tier-1 exact canonical lookup latency |
| `semantic_hit_latency_ms` | `0.25` | Simulated Tier-2 banded SimHash + cosine check latency |

## Worked Example & Reproducible Benchmarks

`build_workload` (`benchmark.py`, `seed = 20270102`, `num_queries = 4,000`) generates a deterministic four-tenant stream (`tenant-a`, `tenant-b`, `tenant-c`, `tenant-d`) drawing from `12` technical query templates across five traffic classes: exact repeats (`30%`), Unicode/case/whitespace/dash/zero-width formatting variants (`28%`), mild morphological near-duplicates with occasional leading `"guide"` insertion (`22%`), distinct-intent confusers sharing a four-word prefix with unrelated tails (`12%`), and unique ad-hoc queries (`8%`). Between indices `900` and `1,899`, `tenant-d` injects a `72%`-probability noisy-neighbor burst of unique ephemeral job queries. At index `2,000`, all four tenants roll over from `embed-v1` (epoch `1`) to `embed-v2` (epoch `2`) with `grace_window_s = 0.0`, rotating the deterministic projection basis orthogonally inside `SyntheticDenseEncoder`.

Running `python -B disclosures/ai-infra-0008/code/benchmark.py` produced:

| Policy | Hit Rate (%) | Exact Hits | Semantic Hits | Encoder Calls | Mean Err | P99 Err | Max Err | Stale Hits | Cross-Tenant Leaks | Latency (ms) | Speedup | Swept |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `no_cache` | `0.00%` | `0` | `0` | `4,000` | `0.0000` | `0.0000` | `0.0000` | `0` | `0` | `48,000.0` | `1.000x` | `0` |
| `scoped_exact_lru` | `51.82%` | `2,073` | `0` | `1,927` | `0.0000` | `0.0000` | `0.0000` | `0` | `0` | `23,289.8` | `2.061x` | `0` |
| `global_exact_lru` | `71.17%` | `2,847` | `0` | `1,153` | `0.5929` | `1.1344` | `1.1344` | `1,673` | `2,083` | `14,063.8` | `3.413x` | `0` |
| `naive_lsh_cache` | `97.70%` | `0` | `3,908` | `92` | `0.5874` | `1.1383` | `1.1677` | `1,956` | `2,389` | `2,081.0` | `23.066x` | `0` |
| `epoch_simhash_cache` | `64.42%` | `2,330` | `247` | `1,435` | `0.0059` | `0.0692` | `0.1344` | `0` | `0` | `17,324.2` | `2.771x` | `525` |

On the `epoch_simhash_cache` run, the cache executed `12` shadow audit checks and `30` online Lipschitz calibration updates (`encoder_calls = 1,435`, which equals `1,423` misses plus `12` shadow audits). Compared with the only safe baseline (`scoped_exact_lru`), `epoch_simhash_cache` increases hit rate by `+12.60` percentage points (`64.42%` vs `51.82%`), eliminates `492` encoder calls (`25.5%` reduction), and increases throughput speedup by `+34.4%` (`2.771x` vs `2.061x`) while retaining `0` stale hits and `0` cross-tenant leaks. Meanwhile, `global_exact_lru` and `naive_lsh_cache` achieve lower simulated latency solely by serving wrong-epoch or wrong-tenant vectors on more than half of all lookups (`1.1344` and `1.1677` max cosine error, roughly `8.4x` and `8.7x` above the `0.1400` bound).

A concrete worked trace from the unit test demonstrates the gate behavior: `"postgresql partial index vacuum bloat mitigation strategy"` caches in `tenant-a` epoch `1`; the pluralized near-duplicate `"postgresql partial index vacuum bloat mitigation strategies"` collides within the Hamming ceiling, clears `tau_feat`, and returns a `semantic` hit with `1 - dense_cosine <= 0.14`; the four-word shared-prefix confuser `"postgresql partial index vacuum billing invoice export"` fails the sparse cosine gate and triggers an exact `miss`.

## Edge Cases & Failure Modes

1. **Empty or Punctuation-Only Queries:** `canonicalize_text` strips control characters, zero-width marks, and punctuation, returning `""`. `extract_feature_vector("")` maps this deterministically to `{"u:__empty__": 1.0}` rather than dividing by zero or raising on empty token lists.
2. **Grace-Window Boundary Condition:** `EpochRegistry.valid_epochs` and `resolve_target` check the strict inequality `now_s < activated_at_s + grace_window_s`. When `grace_window_s = 0.0` (immediate cutover) or once `now_s` reaches the exact expiration timestamp, `prev_epoch` is immediately ineligible and swept on the next `sweep_stale_epochs(now_s)` call.
3. **Cross-Tenant Namespace Collision Resistance:** `namespace_digest` encodes `tenant_id`, `model_id`, and `model_epoch` separated by NUL bytes (`\0`) before taking SHA-256 truncated to `16` hex characters (`64` bits). Note that deployments hosting millions of concurrent tenant-epoch pairs should widen truncation from `16` to `32` hex characters (`128` bits) or retain the full tuple key to maintain negligible birthday-collision probability.
4. **Sudden Embedding-Manifold Drift Below First Audit:** Between sparse shadow audits (`audit_rate = 0.05`), an un-audited semantic hit whose true dense distance suddenly jumped above `max_cosine_error` could slip through until either a miss near-neighbor or a sampled audit updates `L_hat[ns_tag]`. High-sensitivity tenants can set `audit_rate` higher or invoke `observe_calibration` from an asynchronous evaluation worker.
5. **Band False Negatives Under High Hamming Distance:** By the pigeonhole principle, partitioning 64 bits into `8` bands guarantees a candidate bucket collision whenever `hamming_distance <= 7`, whereas pairs at Hamming distance `8..10` may miss every band and degrade gracefully to a safe cache `miss` (never a false-positive hit).
6. **Invalid Configuration Bounds:** `CacheConfig.__post_init__` rejects `dim < 16`, `num_bands` outside `(2, 4, 8, 16)`, `max_hamming_dist` outside `[0, 64]`, `max_cosine_error` outside `(0, 1)`, `min_feature_cosine` outside `(0, 1]`, `max_total_entries < max_entries_per_tenant`, `lipschitz_init <= 0`, `safety_margin < 1.0`, `audit_rate` outside `[0, 1]`, and non-positive `encode_latency_ms`.

## Verification Summary

All unit tests and benchmarks executed locally on Python `3.14.3` using only the Python standard library (zero third-party dependencies):

- `python -B -m unittest discover -s disclosures/ai-infra-0008/code -p "test_*.py" -v`: **`Ran 6 tests in 2.952s — OK`**, covering:
  - `test_canonical_normalization_and_exact_hits` (4 NFKC/punctuation/zero-width variants collapse to 1 canonical form, 1 encoder call)
  - `test_simhash_bucketing_and_verified_cosine_error_bound` (near-duplicate admitted within `0.14`, shared-prefix confuser rejected)
  - `test_epoch_rollover_immediate_and_grace_window_invalidation` (immediate cutover, rolling grace window hit, strict expiry rejection, and exact sweep counts)
  - `test_strict_multi_tenant_isolation_and_noisy_neighbor_quota` (60-query burst by `tenant-c` cannot evict `tenant-a`'s 5 hot entries)
  - `test_online_lipschitz_calibration_tightens_admission_threshold` (orthogonal drift sample increases `L_hat`, blocking previously borderline hit)
  - `test_benchmark_comparison_and_config_validation` (1,000-query regression assertions across all 5 policies plus `CacheConfig` negative checks)
- `python -B disclosures/ai-infra-0008/code/benchmark.py` (`4,000` queries, `seed = 20270102`, `dim = 256`): verified `epoch_simhash_cache` hits `64.42%` (`2.771x` speedup vs `2.061x` for `scoped_exact_lru`), `max_cosine_error = 0.1344 <= 0.1400`, `stale_epoch_hits = 0`, `cross_tenant_leaks = 0`, and `stale_entries_swept = 525`.
- `tools/verify_disclosure.py` (`Gate A`, `Gate B`, `Gate C`): executes isolated unittest checks, validates `prior_art_report.json` (`NOVEL_DELTA_CONFIRMED`), SVG sanitization, safety/confidentiality exclusion scans, multi-page PDF structure, RFC 3161 `.tsr` digest binding, and exact SHA-256 entries in `manifest.json`.

## License & AI-Assistance Disclosure

- **Technical Specification and Diagram (`disclosure.md`, `diagrams/architecture.svg`):** Dedicated to the public domain under **CC0 1.0 Universal (`CC0-1.0`)**.
- **Reference Implementation, Benchmark, and Unit Tests (`code/*.py`):** Licensed under the **Apache License, Version 2.0 (`Apache-2.0`)**, including its express patent grant.
- **AI-Assistance Disclosure:** Drafted, implemented, and verified with assistance from **Gemini 4** (`gemini-4-neon`). Every unit test, synthetic benchmark measurement, and cited reference URL was executed and verified locally against the committed bundle files prior to publication.
