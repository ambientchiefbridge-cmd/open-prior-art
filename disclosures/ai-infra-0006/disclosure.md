# Incremental Grammar-Constrained Token Mask Cache with Prefix Trie Compression for Structured Output Decoding

**Disclosure ID:** `ai-infra-0006`  
**Domain Track:** `ai-infra`  
**CPC Classifications:** `G06N 3/04`, `G06F 40/20`

## Problem Statement & Closest Prior Art

Serving structured JSON responses from autoregressive language models requires restricting next-token sampling at each decoding step to only those vocabulary tokens that preserve syntactic validity under a target JSON Schema. When a model runtime evaluates a naive linear scan across the full subword vocabulary (`V = 1,000` to `128,000` tokens) against a character-level finite-state automaton on every generated token, CPU-side masking overhead scales linearly with `V * avg_token_length` and consumes substantial per-request latency even when valid schema outputs share repetitive key strings and punctuation.

Three concrete performance and correctness pitfalls arise in constrained decoding mask engines:

1. **Redundant Prefix Character Evaluations:** Subword vocabularies contain thousands of tokens sharing identical leading characters (such as prose prefixes or schema key substrings). Walking each token individually through the DFA repeats rejected prefix checks thousands of times per step.
2. **Dense Mask Cache Bloat:** Memoizing a full `ceil(V / 8)`-byte bitset for every visited DFA state reduces latency yet expands memory linearly with both schema state count and vocabulary size—especially wasteful when adjacent states along sequential field transitions flip only a handful of valid punctuation or digit bits.
3. **Subtle Grammar-JSON Mismatches:** Naive bounded-integer generators accept illegal leading zeros (such as `00` or `05`), and dangling delta references after LRU cache eviction crash mask reconstruction unless dependency links are re-anchored safely.

Published structured-decoding papers investigate distance-guided CFG prefix feasibility, runtime grammar-evolution deltas, finite-set trie automata for high-cardinality enums, grammar-aligned sampling distributions, and pushdown oracle invariance without combining a dead-state-free RFC-8259-compliant JSON Schema DFA compiler, smaller-dictionary-iterating prefix-trie DFS pruning, and a chain-depth-bounded LRU anchor/sparse-XOR state-transition diff cache with re-anchoring eviction safety. *Stay Within Your Bounds: Distance-Guided Decoding for Guaranteed Context-Free Grammar Compliance* (arXiv, 2026, http://arxiv.org/abs/2608.28229v1) guides sampling with remaining token-distance bounds for CFGs rather than caching compressed sparse-XOR bitset transitions over a compiled schema DFA. *From Grammar Deltas to Token Masks: Incremental Constrained Decoding under Runtime Grammar Evolution* (arXiv, 2026, http://arxiv.org/abs/2611.32807v1) updates masks when the grammar itself mutates at runtime rather than delta-compressing bitsets across static DFA state transitions within a fixed JSON Schema. *Trie Automata for Constrained Decoding over Large Finite Sets* (arXiv, 2026, http://arxiv.org/abs/2608.12574v1) specializes in high-cardinality finite string set matching rather than combining full typed JSON schemas (objects, nested arrays, RFC 8259 integers, enums, booleans) with bounded-depth XOR transition caching. *Grammar-Aligned Decoding* (arXiv, 2024, http://arxiv.org/abs/2405.21047v4) calibrates proposal probabilities across constrained distributions rather than minimizing per-step CPU mask synthesis latency and cache memory. *Attention Meets Reachability: Structural Equivalence and Efficiency in Grammar-Constrained LLM Decoding* (arXiv, 2026, http://arxiv.org/abs/2603.05540v1) establishes oracle invariance theorems for pushdown CFG automata rather than providing a concrete anchor-plus-sparse-XOR diff cache and LRU eviction protocol.

This disclosure specifies and benchmarks `SchemaDFA`, `compile_json_schema`, `TokenPrefixTrie`, `compute_mask_trie`, `IncrementalMaskCache`, and `constrained_decode`, achieving `38.6x–62.7x` per-step CPU speedup and `2.85x–5.31x` cache RAM compression with exact bit-for-bit parity against naive vocabulary scans.

## Detailed Technical Architecture

![Incremental Grammar-Constrained Token Mask Cache Architecture](diagrams/architecture.svg)

Structured mask synthesis executes across four deterministic components:

1. **Dead-State-Free RFC 8259 Schema DFA Compiler (`SchemaField`, `SchemaDFA`, `compile_json_schema`):** Translates typed JSON object schemas (`enum`, bounded `string`, RFC 8259 non-negative `int` banning illegal leading zeros on multi-digit integers, `bool`, `array_enum`, `array_int`, and recursive nested `object`) into a deterministic character-level automaton containing zero dead-end branches. Every outgoing edge from any reachable state remains extendable to `accept_states`, ensuring greedy or adversarial constrained sampling terminates cleanly in valid JSON.
2. **Prefix-Compressed Subword Vocabulary Trie (`TokenPrefixTrie`):** Indexes the entire subword vocabulary once at startup into compact `_TrieNode` dictionaries storing child characters and terminal `token_ids`. Multiple vocabulary tokens sharing prefixes (`"region"`, `"region\":"`, `"reg"`) collapse along shared trie edges.
3. **Pruned Smaller-Map Intersection DFS (`compute_mask_trie`):** On a cache miss at DFA state `s`, iterative stack DFS traverses `(trie_node, dfa_state)` pairs simultaneously. At each node, it iterates strictly over the smaller of `dfa.transitions[ds]` or `trie_node.children`, pruning entire subword subtrees instantly whenever a leading character has no legal DFA transition. End-of-sequence token `<EOS>` is enabled if and only if `s in accept_states`.
4. **Bounded-Chain Sparse-XOR Transition Diff Cache (`IncrementalMaskCache`):** Stores cached masks in an `OrderedDict` LRU table keyed by `state_id`. Upon storing a newly computed mask `M_cur` reached from `(prev_state, M_prev)`, the cache computes `diff = M_cur ^ M_prev` and extracts sorted flipped bit indices via `lsb = x & -x`. If `(4 + 2 * len(delta_indices)) < raw_mask_bytes` (or `4` bytes per index when `V > 65,535`) and `depth(prev_state) < max_chain_depth` (`6`), it stores a compact `("diff", prev_state, depth + 1, delta_indices)` entry; otherwise it stores a full raw bitset anchor. If LRU eviction drops a state referenced as `parent_state`, dependent diffs are immediately re-anchored so reconstruction never hits a dangling pointer.

## Algorithms, Data Structures & Operating Parameters

### Sparse-XOR Delta Encoding, Reconstruction, and Smaller-Map Pruning

Let `V` be vocabulary size (including `<EOS>`), `B_raw = ceil(V / 8)` be dense packed bitset size in bytes, and `B_idx = 2` bytes for `V <= 65,535` (else `4` bytes). Computing and storing a newly visited state `s` follows:

```text
On get_mask(s, prev_s, prev_mask):
  if s in LRU:
      move_to_end(s)
      deltas = []
      cur = s
      while LRU[cur].kind == "diff":
          deltas.append(LRU[cur].delta_indices)
          cur = LRU[cur].parent_state
      mask = LRU[cur].raw_mask
      for d in reversed(deltas):
          for bit_pos in d:
              mask ^= (1 << bit_pos)
      return mask

  mask = compute_mask_trie(dfa, s, trie, eos_id)
  if prev_s in LRU and LRU[prev_s].depth < max_chain_depth:
      pos = extract_set_bit_positions(mask XOR prev_mask)
      if 4 + B_idx * |pos| < B_raw:
          store diff(parent=prev_s, depth=LRU[prev_s].depth + 1, delta=pos)
      else:
          store anchor(raw_mask=mask, depth=0)
  else:
      store anchor(raw_mask=mask, depth=0)
  evict_and_reanchor_if_over(max_entries)
  return mask
```

On cache hits, `extract_set_bit_positions` is never called—only `<= max_chain_depth` sparse bit flips execute over Python arbitrary-precision bit integers (`mask ^= 1 << bit_pos`). During DFS misses, iterating over `min(|d_edges|, |t_children|)` matters strongly across both sparse key states (`|d_edges| = 1`, `O(1)` lookup inside `t_children`) and wide identifier states (`|d_edges| = 38`, scanning only populated child characters in `trie`).

| Operating Parameter | Default Value | Role / Scaling |
| --- | --- | --- |
| `max_entries` | `512` states | LRU table capacity bounding resident cache entries |
| `max_chain_depth` | `6` hops | Upper bound on XOR reconstruction steps from nearest anchor |
| `index_bytes` (`B_idx`) | `2` B (`V <= 65,535`) | Per-bit-flip index width (`4` B for larger vocabularies) |
| Diff storage threshold | `4 + B_idx * nnz < B_raw` | Automatically falls back to full anchor when transition is dense |

## Worked Example & Reproducible Benchmarks

### Worked Example (`flat_telemetry` State Transition)

In `flat_telemetry`, `id` transitions from the 3rd alphanumeric character state `s_a` (where valid continuations include `[a-z0-9_-]` and closing `"`) to the 5th character state `s_b` (where `max_len = 5` permits only closing `"` and tokens matching `",`). Storing `s_b` as a full dense bitset for `V = 4,096` costs `512` bytes, whereas storing the sparse XOR difference relative to the adjacent state—flipping only the closing-quote/alphanumeric boundary bits—occupies far fewer bytes whenever fewer than `254` tokens toggle admissibility, cutting resident RAM across sequential JSON field states by over `5x`.

### Measured Microsecond Latency & Memory Compression (`benchmark.py`, Seed `20261219`)

Running `python -B disclosures/ai-infra-0006/code/benchmark.py` compiles two JSON schemas (`flat_telemetry`: `152` states, `6` typed fields; `nested_dispatch`: `91` states, nested object + integer array) across synthetic subword vocabularies `V in {1024, 2048, 4096}` over `20` random-logit decode trajectories each. Every single decoding step asserted exact bit-for-bit equality across all three masking methods (`0` mismatches) and independent `json.loads` + `validate_against_schema` conformance (`20/20` valid in every cell).

| Vocab `V` (Trie Nodes) | Schema (States, Steps) | Naive Scan (`us/st`, `tr/st`) | Uncached Trie DFS (`us/st`, `tr/st`, Prune) | Proposed Cache (`us/st`, Speedup, Hit %) | Compressed vs Dense RAM (Ratio) |
| --- | --- | --- | --- | --- | --- |
| `1,024` (`2,747`) | `flat_telemetry` (`152`, `1,048`) | `71.01` (`1,172.0`) | `9.60` (`53.7`, `21.8x`) | **`1.78`** (`39.9x`, `86.1%`) | `4,750 B` vs `18,688 B` (`3.93x`) |
| `1,024` (`2,747`) | `nested_dispatch` (`91`, `800`) | `70.21` (`1,158.9`) | `10.55` (`56.2`, `20.6x`) | **`1.55`** (`45.4x`, `89.4%`) | `3,822 B` vs `10,880 B` (`2.85x`) |
| `2,048` (`5,352`) | `flat_telemetry` (`152`, `1,089`) | `141.31` (`2,307.4`) | `15.31` (`80.3`, `28.7x`) | **`2.96`** (`47.8x`, `86.8%`) | `9,088 B` vs `36,864 B` (`4.06x`) |
| `2,048` (`5,352`) | `nested_dispatch` (`91`, `779`) | `146.41` (`2,306.8`) | `18.90` (`88.6`, `26.0x`) | **`3.79`** (`38.6x`, `89.0%`) | `6,196 B` vs `22,016 B` (`3.55x`) |
| `4,096` (`10,188`) | `flat_telemetry` (`152`, `1,079`) | `289.80` (`4,627.3`) | `28.53` (`137.4`, `33.7x`) | **`4.62`** (`62.7x`, `86.4%`) | `14,176 B` vs `75,264 B` (`5.31x`) |
| `4,096` (`10,188`) | `nested_dispatch` (`91`, `788`) | `284.93` (`4,570.1`) | `29.33` (`143.7`, `31.8x`) | **`5.20`** (`54.8x`, `89.2%`) | `8,420 B` vs `43,520 B` (`5.17x`) |

Both prefix-trie pruning efficiency (`21.8x -> 28.7x -> 33.7x` fewer DFA transitions on `flat_telemetry`) and sparse-XOR cache compression (`3.93x -> 4.06x -> 5.31x` smaller resident RAM) improve steadily as vocabulary size grows, cutting per-step mask latency at `V = 4,096` from `289.80 us` down to **`4.62 us`** (`62.7x` speedup).

## Edge Cases & Failure Modes

1. **Leading-Zero Integer Rejection (RFC 8259):** Allowing `'0'` as the first digit of a multi-digit integer emits outputs such as `{"code":005}` that crash strict `json.loads` parsers. `add_bounded_int_with_next` and `array_int` handle single `'0'` on an isolated branch and restrict multi-digit starts strictly to `'1'..'9'`.
2. **Dangling Delta Parents After LRU Eviction:** Evicting an anchor or intermediate diff state referenced by child entries would break `_reconstruct`. Whenever `len(_entries) > max_entries` evicts `evicted_state`, the cache immediately scans dependent diff entries and promotes them cleanly to standalone anchors via `compute_mask_trie`, maintaining strict cache self-consistency.
3. **Dense State Transitions Where XOR Exceeds Raw Bitset Size:** At transitions where valid token sets swap completely (for instance closing a string quote into a wide digit set when many short multi-char tokens toggle), `4 + B_idx * nnz >= B_raw`. The size guard falls back cleanly to storing a dense anchor so compression never degrades below raw bitset size except for unreferenced anchors.
4. **Overlapping String Enum Prefixes:** If one enum member is a strict prefix of another (for instance `"ok"` and `"ok_fast"`), writing `q_close` unconditionally on the terminal character would create non-deterministic edges. `add_enum_quoted` detects existing prefix states and attaches the closing `"` edge directly to preserve determinism.
5. **Adversarial Model Logits Favoring Invalid Tokens or Premature `<EOS>`:** When invalid tokens and `<EOS>` carry logits of `+1000.0` against `-5.0` for JSON syntax tokens, setting disallowed tokens strictly to `-inf` and enabling `<EOS>` only inside `accept_states` prevents premature truncation and malformed syntax unconditionally.

## Verification Summary

All bit-level mask equivalence invariants, LRU cache XOR reconstruction paths, adversarial JSON conformance checks, compression bounds, pruning factors, and deterministic repeatability passed locally on Python `3.12`:

- `python -B -m unittest discover -s disclosures/ai-infra-0006/code -v`: **`Ran 7 tests in 0.083s — OK`**, verifying bit-for-bit equality between `compute_mask_trie` and `compute_mask_naive` across `40` DFA states, full-trajectory XOR cache parity, valid schema-conformant decoding under `+1000.0` adversarial prose/`<EOS>` logits, nested object + integer array conformance across `5` random trajectories, active sparse-XOR compression (`compressed_cache_bytes < dense_cache_bytes`, `diff_entries_stored > 0`), `> 10x` trie transition pruning at the start state, and identical deterministic output across independent runs.
- `python -B disclosures/ai-infra-0006/code/benchmark.py`: verified `0` mask mismatches and `20/20` valid JSON outputs across all 6 `(V, schema)` benchmark cells reported in Section 4.
- `tools/safety_and_redact.py`: confirmed zero confidentiality or dual-use findings (`[]`).
- `tools/desk.py render`, `tools/desk.py timestamp` (RFC 3161 TSA via `https://freetsa.org/tsr`), `tools/desk.py manifest`, and `tools/desk.py check` validate multi-page PDF structure, canonical payload SHA-256 binding, and full bundle integrity prior to merge.

## License & AI-Assistance Disclosure

- **Technical Specification and Diagram (`disclosure.md`, `diagrams/architecture.svg`):** Dedicated to the public domain under **CC0 1.0 Universal (`CC0-1.0`)**.
- **Reference Implementation, Benchmark, and Unit Tests (`code/*.py`):** Licensed under the **Apache License, Version 2.0 (`Apache-2.0`)**, including its express patent grant.
- **AI-Assistance Disclosure:** Drafted, implemented, and verified with assistance from **Gemini 4** (`gemini-4-neon`), with all automaton transitions, bitmask equivalence assertions, benchmark latencies, memory counts, and verification checks directly executed against the committed code.
