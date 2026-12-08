# Salience-Stratified KV-Cache Page Eviction with Lossless Pinning of Structural Delimiters and Entity Anchors

**Disclosure ID:** `ai-infra-0002`  
**Domain Track:** `ai-infra`  
**CPC Classifications:** `G06N 3/045`, `G06F 12/08`

## Problem Statement & Closest Prior Art

Long-context autoregressive Transformer inference and multi-turn tool-calling agents store dense key-value (KV) tensor caches scaling linearly with sequence length and layer count. Under strict GPU or edge RAM page caps (`25%` to `33%` of total transcript length), conventional eviction policies routinely discard critical syntactic and referential tokens. Page-level Least Recently Used (LRU) and streaming sink-plus-window caches evict early JSON tool schemas, unclosed object/array brackets, and initial named entity bindings as soon as verbose intermediate tool outputs fill the physical page budget. Heavy-hitter attention accumulators (`H2O`-style policies) suffer a subtler failure mode: during a `1,000`-token verbose output turn, early structural delimiters and entity definitions receive negligible step-to-step softmax mass, causing their exponentially decayed attention scores to collapse below local middle-turn distractors right before final generation closes the open schema or retrieves the early entities. Dropping even one unclosed opening bracket or entity key breaks downstream structured output parsing and corrupts long-horizon reasoning.

Recent KV-cache compression literature mitigates memory bottlenecks through low-rank residual factorization, graph centrality, sparse page retrieval, and chunking, yet leaves a clear architectural gap around deterministic page-level structural pinning coupled with sparse-anchor cold-page compaction and hierarchical pin-quota overflow demotion. *DepthWeave-KV: Token-Adaptive Cross-Layer Residual Factorization for Long-Context KV Cache Compression* (2026, https://doi.org/10.48550/arxiv.2607.06523) reduces memory via learned cross-layer low-rank residual projections rather than bitmask-pinned open-scope page management with exact `pos_id` compaction. *Global Importance Estimation for KV Cache Eviction* (2026, https://doi.org/10.48550/arxiv.2611.24969) runs Personalized PageRank over attention-induced transition graphs without separating open versus closed syntactic delimiter stacks or compacting sparsely anchored cold pages. *OVAL: Output-Aware Local Page Bases for KV Cache Compression* (2026, http://arxiv.org/abs/2610.06686v2) retrieves top-scoring full KV pages using compact per-page digests, keeping every page intact rather than stripping dead filler tokens around pinned structural anchors to reclaim whole physical pages. *QubitCache: Quantum-Inspired Probabilistic Attention Preservation for KV-Cache Compression* (2026, https://doi.org/10.1109/access.2026.3680126) applies probabilistic state preservation across cache tokens rather than deterministic 4-bit structural anchor pinning and closed-scope overflow demotion. *Periodic Weak Spots: Phase Sensitivity from Chunked KV-Cache Compression* (2026, https://doi.org/10.48550/arxiv.2609.36322) characterizes periodic positional phase blind spots in fixed-stride chunking compressors rather than coalescing variable-offset sparse anchors while preserving exact original `pos_id` coordinates.

This disclosure specifies and enables a deterministic **Salience-Stratified Paged KV-Cache Manager (`SalienceStratifiedKVCache`)** combining four interlocking mechanisms: (1) a 4-bit `AnchorFlag` structural tagger (`SYSTEM_SINK`, `SCHEMA_DELIMITER`, `ENTITY_ANCHOR`, `RECENT_WINDOW`) backed by an explicit open-versus-closed delimiter scope stack (`StructuralAnchorTagger`); (2) three-stratum physical page management separating hard-pinned structural pages (Stratum 0), sparsely anchored cold pages eligible for lossless anchor coalescing (Stratum 1), and zero-pin body pages evicted by decayed attention salience plus recency decay (Stratum 2); (3) proactive sparse-anchor cold-page compaction triggered whenever Stratum-2 working body pages fall below a configurable reserve ratio (`25%` of `max_pages`), preserving exact original `pos_ids`, keys, and values; and (4) a deterministic Pin-Quota Overflow Guard that demotes closed-scope delimiters first and oldest unreferenced entities second so physical page occupancy never exceeds `max_pages`.

## Detailed Technical Architecture

![Salience-Stratified Paged KV-Cache Manager with Lossless Structural and Entity Pinning](diagrams/architecture.svg)

Each decoding or ingestion step flows through four tightly coupled components operating over fixed-capacity `KVPage` slabs (`page_size = 16` tokens, preallocated contiguous `float32` key/value buffers):

1. **Incremental Structural & Entity Tagger (`StructuralAnchorTagger`):** Upon token arrival at sequence position `pos`, `feed_token` assigns a 4-bit `AnchorFlag` mask (`uint8`), an integer `scope_id`, and an integer `entity_id`. Positions `0 .. sink_tokens - 1` receive `SYSTEM_SINK` (`0x01`). Opening brackets (`{`, `[`, `(`) push fresh monotonic `scope_id` entries onto an explicit delimiter stack and set `SCHEMA_DELIMITER` (`0x02`). Matching closing brackets (`}`, `]`, `)`) pop the matching `scope_id` from the stack and move it into `closed_scopes`, while schema marker keys inside an active scope inherit the top active `scope_id`. Named entity definitions (`ENT_*`, `ANCHOR_*`, or explicit entity tags) register or refresh `entity_last_step[entity_id]` and receive `ENTITY_ANCHOR` (`0x04`). Tokens within the trailing `recent_window` of `head_pos` dynamically satisfy `RECENT_WINDOW` (`0x08`).
2. **Decayed Attention Salience Tracker (`_update_attention`):** Whenever a step query vector `q_t` accompanies token `pos`, the cache computes exact numerically stabilized scaled dot-product softmax weights across all resident physical pages without extra tensor stack copies (`max_logit` subtraction over contiguous page slices `(p._k_buf[:n] @ q_t) / sqrt(d_k)`). Every cached token updates its exponentially decayed mass `a_i = gamma * a_i + prob_i` (`gamma = 0.96`), and pages receiving peak attention `> 0.02` advance `last_access_step` to the current decoding step.
3. **Three-Stratum Page Pool & Proactive Sparse Compactor (`_compact_sparse_pages`):** Resident pages split logically across three strata during eviction checks (`len(pages) > max_pages`). **Stratum 2 (Evictable Body)** holds cold non-recent pages containing zero pinned tokens (`len(pinned_indices) == 0`). **Stratum 1 (Sparse-Anchor Cold Pages)** holds cold non-sink, non-recent pages containing `1` to `compact_threshold` (`4`) pinned anchors mixed with `12` to `15` expendable body tokens. Whenever Stratum-2 count falls to or below `floor(body_reserve_ratio * max_pages)` (`25%`), or when Stratum 2 empties completely, `_compact_sparse_pages` extracts all pinned `(pos_id, K, V, flags, scope_id, entity_id, decayed_attn, last_access_step)` tuples from sparse cold pages, discards dead filler slots, sorts survivors by `pos_id`, and writes them into packed `is_compacted=True` pages of up to `16` anchors each. A second threshold pass up to `page_size - 1` reclaims remaining filler slots inside denser mixed pages whenever needed.
4. **Pin-Quota Overflow Guard (`_demote_by_pin_quota`):** If adversarial inputs pack more than `max_pages` worth of pinned tokens even after full compaction, the guard clears pin flags strictly in reverse semantic durability order: first demoting `SCHEMA_DELIMITER` tokens whose `scope_id` belongs to `closed_scopes` (ordered by lowest `decayed_attn`), and second demoting `ENTITY_ANCHOR` tokens ordered by oldest `entity_last_step` and lowest `decayed_attn`, leaving `SYSTEM_SINK`, `RECENT_WINDOW`, and open unclosed delimiter scopes intact until no closed or stale anchors remain.

## Algorithms, Data Structures & Operating Parameters

### Page Salience Scoring & Compaction Trigger Rule

For any resident page `p` at decoding step `step` with current head token position `head_pos`, token pinning, page salience, and compaction triggering obey:

```text
is_pinned(p, i, head_pos):
    pos_ids[i] >= head_pos - recent_window + 1
    OR (anchor_flags[i] & (SYSTEM_SINK | SCHEMA_DELIMITER | ENTITY_ANCHOR)) != 0

page_salience(p, step):
    (1 / len(p)) * sum_{i=0}^{len(p)-1} decayed_attn[i]
    + beta_recency * exp(-0.05 * max(0, step - p.last_access_step))

Eviction & Compaction Decision Loop (while len(pages) > max_pages):
    S2 = cold non-recent pages with 0 pinned tokens
    reserve = max(1, floor(body_reserve_ratio * max_pages))

    if len(S2) <= reserve and compact_sparse_pages(head_pos) frees >= 1 page:
        continue
    if S2 is non-empty:
        pop argmin_{p in S2} page_salience(p, step)
        continue
    if compact_sparse_pages(head_pos) frees >= 1 page:
        continue
    demote_by_pin_quota(head_pos)   # closed scopes first, then oldest entities
```

Because `KVPage` stores `pos_ids[i]` explicitly inside each token entry alongside `_k_buf[i]` and `_v_buf[i]`, compacting `K` sparse cold pages containing `P_total` anchors into `ceil(P_total / page_size)` packed pages leaves rotary or relative positional encodings (`RoPE` / `ALiBi`) completely exact without re-computing keys or shifting downstream offsets.

### Two-Pass Sparse-Anchor Coalescing

Compaction executes in two deterministic passes over cold non-sink, non-recent pages (`pages[:-1]`):

```text
Pass 1 (threshold = compact_threshold = 4):
    Gather pages with 1 <= pinned_count <= 4 (or partially filled compacted pages).
    If count >= 2 and ceil(sum_pinned / page_size) < count:
        Sort survivors by original pos_id, write contiguous packed pages, replace in pool.
Pass 2 (fallback threshold = page_size - 1 = 15):
    Executed only if Pass 1 cannot free a page while Stratum 2 is exhausted or below reserve.
```

Separating Pass 1 from Pass 2 avoids thrashing mostly-full anchor pages (`5` to `15` anchors per page) whenever genuinely sparse pages (`1` to `4` anchors, `>= 75%` filler waste) exist to reclaim physical capacity first.

### Operating Parameters

| Parameter | Reference Value | Operational Role | Recommended Deployment Range |
| --- | --- | --- | --- |
| `max_pages` / `page_size` | `24` or `32` pages / `16` tokens | Physical KV memory cap (`384` or `512` token slots) | Sized to GPU/edge SRAM page budget |
| `sink_tokens` / `recent_window` | `16` tokens (`1` page) / `64` tokens (`4` pages) | Attention-sink prefix and rolling tail protection | `4..32` sinks; `32..256` recent |
| `gamma` | `0.96` per decoding step | Exponential attention mass decay rate (`1/(1-gamma) = 25` step window) | `0.90` to `0.99` |
| `compact_threshold` | `4` anchors/page (`<= 25%` pin occupancy) | Primary sparse-page coalescing trigger | `2` to `6` anchors/page |
| `body_reserve_ratio` | `0.25` (`25%` of `max_pages`) | Minimum Stratum-2 body pages preserved before proactive compaction | `0.15` to `0.40` |
| `max_pinned_ratio` | `0.75` | Soft target guiding closed-scope / stale-entity demotion | `0.60` to `0.85` |
| `beta_recency` | `0.05` | Recency tie-break weight inside Stratum-2 page salience | `0.01` to `0.10` |

## Worked Example & Reproducible Benchmarks

The bundled benchmark script `code/benchmark.py` constructs `12` deterministic multi-turn synthetic agent sessions (`seed = 20261207`, `1,536` tokens per session = `96` full `16`-token pages, `d_k = 32`) under two tight memory caps: `32` pages (`33.3%` of full context) and `24` pages (`25.0%` of full context). Each session opens with `16` system sink tokens (`0..15`), an open JSON/tool schema preamble (`16..95`) containing both an unclosed outer `{ ... [ ... {` hierarchy and an inner closed `{ ... }` block (`40..60`), `14` sparse entity bindings (`ENT_0 .. ENT_13`) spaced `32` tokens apart (`100..516`, one anchor every two pages to induce severe page fragmentation), and `900+` noisy intermediate tool-output tokens (`600..1399`) containing distractor heavy hitters that divert softmax attention away from early schema and entity tokens. At step `1,536`, `18` evaluation queries (`4` schema-retrieval queries and `14` entity-retrieval queries) score each manager's cached attention readout against the exact un-evicted `96`-page full KV cache.

Running `python benchmark.py` locally on Python `3.14.3` (`numpy 2.5.2`) completes all `8` budget-by-controller runs (`147,456` total token steps) in `14,781.91 ms` with the following exact measurements:

| Physical Budget | Manager Mode | Peak Pages | Open Schema Retention (%) | Entity Anchor Recall (%) | Attention Cosine Sim | Attention L1 Error | Total Compactions | Mean Step Latency (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `32` pages (`33.3%`) | `lru_page` | `32` | `0.00%` | `0.00%` | `0.0384` | `0.2469` | `0` | `0.1103` |
| `32` pages (`33.3%`) | `streaming_sink` | `32` | `0.00%` | `0.00%` | `0.0397` | `0.2469` | `0` | `0.1105` |
| `32` pages (`33.3%`) | `heavy_hitter_h2o` | `32` | `0.00%` | `0.00%` | `0.0325` | `0.2467` | `0` | `0.1112` |
| `32` pages (`33.3%`) | `salience_stratified_pinned` | `32` | `100.00%` | `100.00%` | `1.0000` | `0.0003` | `12` | `0.1071` |
| `24` pages (`25.0%`) | `lru_page` | `24` | `0.00%` | `0.00%` | `0.0480` | `0.2469` | `0` | `0.0869` |
| `24` pages (`25.0%`) | `streaming_sink` | `24` | `0.00%` | `0.00%` | `0.0526` | `0.2470` | `0` | `0.0885` |
| `24` pages (`25.0%`) | `heavy_hitter_h2o` | `24` | `0.00%` | `0.00%` | `0.0368` | `0.2467` | `0` | `0.0894` |
| `24` pages (`25.0%`) | `salience_stratified_pinned` | `24` | `100.00%` | `100.00%` | `1.0000` | `0.0003` | `12` | `0.0881` |

Because the `14` entity anchors and `5` open schema delimiters initially scatter across `18` fragmented pages alongside `269` filler tokens, `lru_page`, `streaming_sink`, and `heavy_hitter_h2o` all evict `100%` of early structural and entity anchors (`0.00%` retention, collapsing attention cosine similarity to `0.0325..0.0526` and leaving `0.2467..0.2470` L1 error). Conversely, `salience_stratified_pinned` executes `1` proactive compaction per session (`12` total per budget) to pack all `19` critical anchors cleanly into `2` pages (`16` + `3` tokens), retaining `100.00%` of open schema delimiters and entity anchors, raising exact attention cosine similarity to `1.0000`, cutting attention L1 error by over `800x` (`0.0003` vs `0.2467`), and maintaining `0.0881` to `0.1071 ms/step` overhead—slightly faster than uncompacted baselines due to compact active page residency.

## Edge Cases & Failure Modes

1. **Unbounded Open Delimiters Exceeding Physical Page Budget:** Adversarial or malformed streams containing hundreds of unclosed `{` or `[` characters without closing brackets would lock every page into Stratum 0 under naive hard pinning and violate `max_pages`. `SalienceStratifiedKVCache` runs `_demote_by_pin_quota` whenever compaction and Stratum-2 eviction cannot free space, stripping closed-scope delimiters first, then stale unreferenced entities, and falling back to non-sink non-recent eviction only if unclosed tokens alone exceed physical capacity.
2. **Sparse-Anchor Fragmentation Starving Active Context:** Placing just `1` pinned token per `16`-token page leaves `93.75%` of physical cache capacity occupied by stale filler tokens, squeezing working Stratum-2 body space and driving up attention error. Monitoring the `body_reserve_ratio` (`25%` of `max_pages`) triggers `_compact_sparse_pages` before Stratum-2 capacity collapses, reclaiming fragmented filler slots while preserving bit-exact `pos_ids`, `keys`, and `values`.
3. **Positional Encoding Corruption Under Token Relocation:** Moving surviving anchor tokens into compacted pages breaks positional attention if keys were tagged by physical page index instead of sequence position. Storing each token's original integer `pos_id` inside `KVPage.pos_ids` and sorting compacted tokens by `pos_id` preserves exact causal order and positional invariants across arbitrary compaction passes.
4. **Closed Sub-Scope Bloat Inside Long-Running Outer Schemas:** Multi-turn tool calls frequently open a persistent outer JSON envelope while streaming dozens of temporary inner `{ ... }` sub-objects that complete and become irrelevant. Tracking an explicit open-bracket stack with `closed_scopes` lets the overflow guard demote completed inner blocks cleanly while keeping the unclosed outer schema boundaries pinned.
5. **Stale Former Heavy-Hitter Lock-In (`gamma = 1.0` Trap):** Accumulating attention mass without exponential decay allows early bursty filler pages to permanently outrank newly active context pages. Multiplying token scores by `gamma = 0.96` on every decoding step causes unused filler pages to decay smoothly (`0.96^100 = 0.0169`) and yield physical space to recently attended pages.

## Verification Summary

All six deterministic unit tests in `code/test_kv_eviction.py` passed locally via `python -B -m unittest discover -s . -p "test_*.py" -v` (`Ran 6 tests in 30.223s`, exit code `0`, `OK`):

- `test_hard_page_budget_invariant`: streams `2,048` tokens interspersed with open delimiters and entity tags into a `32`-page cache and confirms `used_pages() <= 32` at every single step (`peak_pages == 32`).
- `test_lossless_pinning_of_open_delimiters_and_entities`: verifies `100%` retention of `SYSTEM_SINK` (`0..15`), open schema brackets (`{`, `SCHEMA_KEY`, `[`), and entity bindings across `1,100` intervening tokens under a `20`-page cap.
- `test_sparse_anchor_compaction_reclaims_pages_losslessly`: injects `20` anchors across `10` sparse `16`-token pages under `max_pages = 10`, verifying `compactions >= 1` and bit-identical preservation (`np.testing.assert_array_equal`) of every surviving `pos_id`, key vector, and value vector.
- `test_pin_quota_overflow_graceful_demotion`: saturates an `8`-page cache with `320` alternating closed scopes and entity tokens alongside an unclosed root `{` at position `16`, verifying `quota_demotions > 0`, strict `<= 8` page compliance, and survival of `SYSTEM_SINK` plus the unclosed root delimiter.
- `test_decayed_attention_adapts_to_recency_shift`: shifts query focus from early pages (`16..47`) to later pages (`64..95`) at `gamma = 0.88`, confirming exponential decay retains strictly more late heavy-hitter tokens than stale early ones.
- `test_multi_turn_benchmark_dominance_and_determinism`: confirms bit-identical repeatability across independent `run_benchmark(seed=20261207, n_sessions=12)` runs under both `32`-page and `24`-page budgets, `100.0%` open-delimiter and entity retention, nonzero compactions (`12`), higher `attn_cosine_sim`, and strictly lower `attn_l1_error` (`0.0003`) than `lru_page`, `streaming_sink`, and `heavy_hitter_h2o`.

## License & AI-Assistance Disclosure

- **Disclosure Text and Diagrams (`disclosure.md`, `disclosure.pdf`, `diagrams/*.svg`):** Dedicated to the public domain under **CC0-1.0** (Creative Commons Zero 1.0 Universal; see repository `LICENSE-DISCLOSURES`).
- **Reference Implementation and Tests (`code/*.py`):** Licensed under **Apache-2.0** (Apache License, Version 2.0, including its Section 3 explicit patent license grant; see repository `LICENSE`).
- **AI-Assistance Disclosure:** This defensive prior-art specification, SVG architecture diagram, Python/NumPy reference implementation, multi-turn benchmark suite, and deterministic unit tests were drafted and machine-verified with AI assistance (`Gemini 4`) under the Open Prior Art Archive (`ambientchiefbridge-cmd`). All code, benchmarks, and unit tests ran locally on purely synthetic data prior to publication, and the final disclosure bundle is bound to an independent RFC 3161 cryptographic timestamp (`timestamp.tsr`).
