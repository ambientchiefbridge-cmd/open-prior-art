# Capability-Pinned Deterministic Tool-Call Router with Budget-Bounded Speculative Prefetch and Merkle Execution Receipts

**Disclosure ID:** `ai-infra-0001`  
**Domain Track:** `ai-infra`  
**CPC Classifications:** `G06N 20/00`, `G06F 9/50`, `G06F 16/245`

## Problem Statement & Closest Prior Art

Multi-tool language model runtimes routinely incur high interactive latency because file reads, index lookups, test runs, and external API calls execute sequentially behind model decoding. Recent work explores speculative tool execution to mask that latency, yet combining speculation with production security and auditability introduces three coupled defects.

First, speculative tool calls directed at external endpoints leak inferred user intent before the model commits to a reasoning branch. As analyzed in *Ghost Tool Calls: Issue-Time Privacy for Speculative Agent Tools* (2026, https://doi.org/10.48550/arxiv.2606.02483), commit-time rollback cannot retract information already transmitted to a remote observer during an abandoned branch. Second, out-of-order speculative tool execution (such as *TomasuLLM: Out-of-Order Speculative Execution for LLM Agents*, 2026, https://doi.org/10.48550/arxiv.2609.38201) and speculative sandbox reservation (*SpecBox: Speculative Sandbox Scheduling for Efficient LLM Agent Serving*, 2026, https://doi.org/10.48550/arxiv.2607.23933) risk serving stale read values across mutating steps or exhausting compute budgets on abandoned paths unless cache validity is bound to state-mutation epochs and hard prefetch caps. Third, audit pipelines such as *Actions with Receipts: Jointly Binding Claims, Evidence, and Execution for Replayable Tool-Agent Auditing* (2026, https://doi.org/10.48550/arxiv.2610.00327) and multi-axis agent planning benchmarks like *TREK: A Travel Reasoning and Evaluation Kit for LLM Agents in Complex Trip Planning* (2026, http://arxiv.org/abs/2607.26977v2) show that plain execution logs remain vulnerable to post-hoc trace substitution unless receipts cryptographically commit to the active authorization policy, state epoch, arguments, and outputs.

This disclosure specifies and enables a unified single-runtime mechanism that closes those gaps simultaneously: a capability-pinned deterministic tool-call router that (1) locks its entire authorization manifest into an immutable `policy_sha256` digest at session startup, (2) enforces an unconditional issue-time egress barrier permitting speculative prefetch exclusively for `PURE_LOCAL_READ` tools inside a finite cost and entry budget while blocking all `EXTERNAL_READ` and `SIDE_EFFECT` speculation regardless of grant flags, (3) advances a monotonic state epoch on every `SIDE_EFFECT` commit and immediately prefix-invalidates overlapping speculative cache entries, and (4) commits every executed call into a domain-separated binary Merkle receipt tree supporting `O(log N)` inclusion proofs and deterministic replay verification.

## Detailed Technical Architecture

![Capability-Pinned Deterministic Tool-Call Router and Merkle Receipt Pipeline](diagrams/architecture.svg)

The router sits directly between an agent planner (which emits both speculative lookahead hints and committed tool calls) and registered tool handlers. Four cooperating subsystems enforce deterministic behavior across every turn:

1. **Capability-Pinned Gate (`_validate_grant` and `_policy_sha256`):** At router initialization, the full list of `CapabilityGrant` objects is sorted canonically by `tool_name`, serialized with sorted keys and compact separators, and hashed with SHA-256 to produce `policy_sha256`. Every call validates four invariants before any handler executes: the tool must appear in the pinned grant map, the tool's registered `EffectClass` must belong to `grant.allowed_effects`, the requested `namespace` must match or sit strictly under a permitted prefix in `grant.allowed_namespaces` (using slash-delimited boundary matching so `repo` matches `repo/a.py` but never `repo2/a.py`), and the per-tool invocation counter must remain strictly below `grant.max_calls`.
2. **Issue-Time Egress Barrier and Budgeted Speculative Read Cache:** Speculative lookahead calls enter `speculative_prefetch()`. Before inspecting or updating the cache, the router checks two independent conditions: the tool's `EffectClass` must equal `EffectClass.PURE_LOCAL_READ` and `grant.allow_speculative_prefetch` must be `True`. Any `EXTERNAL_READ` or `SIDE_EFFECT` call returns `False` immediately, increments `prefetch_blocked_egress`, and never invokes the underlying handler. Eligible local reads are keyed by `H(policy_sha256, tool_name, namespace, canonical(args))`, checked against the cumulative `prefetch_budget` and `max_prefetch_entries` cap (evicting the oldest `created_epoch` entry when full), executed once, and stored with their `created_epoch`, `ttl_epochs`, and `result_sha256`.
3. **Commit and Monotonic Epoch Barrier (`execute_committed`):** Committed calls pass through `_validate_grant` and `_evict_expired`. If the call is a `PURE_LOCAL_READ` with a live cache entry matching the pinned key, the router pops and returns the prefetched value with `served_from_prefetch = True` without re-invoking the handler. Otherwise the handler executes synchronously. Whenever a committed call has `EffectClass.SIDE_EFFECT`, the router increments the monotonic state counter `epoch -> epoch + 1` and invokes `_invalidate_namespace(namespace)`, removing every cached speculative entry whose namespace equals, descends from, or is an ancestor prefix of the mutated namespace.
4. **Domain-Separated Merkle Receipt Log (`MerkleReceiptLog`):** Every committed call produces an immutable `ExecutionReceipt` capturing `index`, `epoch_before`, `epoch_after`, `tool_name`, `effect_class`, `namespace`, `args_sha256`, `result_sha256`, `policy_sha256`, and `served_from_prefetch`. The receipt JSON is hashed with leaf prefix byte `0x00` (`H(0x00 || canonical_json)`), while internal binary tree nodes hash concatenated children with prefix byte `0x01` (`H(0x01 || left || right)`). Domain separation prevents second-preimage attacks that confuse internal nodes with serialized receipts.

## Algorithms, Data Structures & Operating Parameters

### Canonical Hashing and Prefix Matching

All digests use SHA-256 over deterministic UTF-8 JSON (`sort_keys=True`, `separators=(",", ":")`, `ensure_ascii=True`). Namespace containment checks evaluate:

```text
allowed(ns, grant_ns) := (ns == grant_ns) OR ns.startswith(strip_trailing_slash(grant_ns) + "/")
```

Mutual prefix invalidation on a write to `mutated_ns` removes any cached entry `e` satisfying:

```text
overlaps(e.namespace, mutated_ns) :=
    (e.namespace == mutated_ns)
    OR e.namespace.startswith(strip_trailing_slash(mutated_ns) + "/")
    OR strip_trailing_slash(mutated_ns).startswith(strip_trailing_slash(e.namespace) + "/")
```

Checking both directions handles directory-level invalidations (for example, a write to `doc` invalidates cached `doc/3`, while a write to `doc/3` invalidates a cached directory listing at `doc`).

### Core Operating Parameters

| Parameter | Default in Reference Code | Operational Meaning | Recommended Production Range |
| --- | --- | --- | --- |
| `prefetch_budget` | `10.0` (120.0 in benchmark) | Cumulative estimated cost ceiling for speculative prefetches per session | 10% to 25% of total committed step budget |
| `max_prefetch_entries` | `64` (32 in benchmark) | Hard cardinality limit on cached speculative outputs | 16 to 256 entries depending on payload size |
| `ttl_epochs` | `1` (2 in benchmark) | Maximum number of global side-effect epochs a cached read survives | 0 (strict single-epoch) to 4 epochs |
| `max_calls` | `100` per grant | Hard per-tool invocation cap enforced across commits | Sized per workflow SLA |

### Merkle Tree Inclusion Proof Construction

For `N` committed receipts, `MerkleReceiptLog.root()` constructs a balanced bottom-up binary tree by duplicating the trailing odd node at any level with odd length. An empty log yields the fixed domain-tagged sentinel `SHA-256("OPEN_PRIOR_ART_EMPTY_TREE_V1")`. `inclusion_proof(index)` returns a list of `ceil(log2(N))` pairs `("L" | "R", sibling_hex)`. Any independent auditor verifies membership of receipt `index` in `O(log N)` hash operations via `MerkleReceiptLog.verify_inclusion(leaf_hex, proof, expected_root_hex)` without holding the full trace.

## Worked Example & Reproducible Benchmarks

The bundled script `code/benchmark.py` runs a deterministic 200-step mixed workload over 40 local documents (`doc/0` through `doc/39`), issuing speculative local reads ahead of every step, attempting speculative external search queries every 5 steps (which must be blocked), committing a `SIDE_EFFECT` write every 10 steps (`step % 10 == 3`), and committing `PURE_LOCAL_READ` calls on remaining steps with `prefetch_budget = 120.0` and `max_prefetch_entries = 32`.

Running `python code/benchmark.py` on Python 3.14 produced the following exact metrics (verified deterministic across repeated runs):

| Metric | Measured Value | Significance |
| --- | --- | --- |
| `num_steps` / `committed_calls` | `200` / `200` | Every committed step recorded in receipt log |
| `elapsed_ms` | `11.706 ms` | Sub-60 microsecond routing and Merkle overhead per step |
| `prefetch_attempts` | `240` | 200 local read hints + 40 disallowed external search hints |
| `prefetch_hits` | `108` | 54% of committed steps served directly from valid prefetched reads |
| `prefetch_blocked_egress` | `40` | 100% of speculative external search attempts blocked before network egress |
| `external_calls_leaked` | `0` | Zero external observer calls executed on speculative branches |
| `prefetch_blocked_budget` | `80` | Speculation halted cleanly once cumulative prefetch cost reached `120.0` |
| `prefetch_invalidations` | `12` | Stale speculative entries evicted immediately on overlapping `SIDE_EFFECT` commits |
| `final_epoch` | `20` | Exact count of committed mutating steps (`200 / 10`) |
| `verified_inclusion_proofs` | `200 / 200` | All 200 receipts verified against root at proof depth `8` bits |
| `merkle_root_sha256` | `277497cb91fc9374a608951b5b380a00520935baa9006f57eb07d98912aa371f` | Reproducible across identical runs |

## Edge Cases & Failure Modes

1. **Misconfigured Grant Flags on External Tools:** Even if a caller mistakenly sets `allow_speculative_prefetch=True` on a tool registered as `EffectClass.EXTERNAL_READ`, the router enforces `spec.effect_class == EffectClass.PURE_LOCAL_READ` unconditionally, preventing issue-time external leaks.
2. **Stale Reads Across Unrelated vs Overlapping Namespaces:** Writes to `repo/a.py` advance the global epoch and immediately evict cached entries for `repo/a.py` and `repo`, while cached reads on disjoint namespaces such as `repo/b.py` remain valid only up to `ttl_epochs` global mutations. Setting `ttl_epochs = 0` enforces global full-cache invalidation on every write when tools have hidden cross-namespace dependencies (such as database triggers or symlinked files).
3. **Aliased Paths and Symlinks:** Because namespace prefix invalidation operates on normalized logical strings, production integrations wrapping local filesystems must canonicalize paths (resolving `..` segments and symbolic links) before constructing `namespace` strings so two aliases cannot bypass invalidation.
4. **Non-Deterministic Tool Outputs:** If a `PURE_LOCAL_READ` handler embeds wall-clock timestamps or random IDs in its return value, `result_sha256` and the resulting Merkle root will vary across replays even when inputs match. Callers requiring bit-identical cross-machine roots should strip transient metadata from tool return payloads before hashing.
5. **Concurrent Multi-Worker Mutation:** The reference implementation is single-threaded and deterministic. Deploying it across concurrent worker processes requires serializing `SIDE_EFFECT` commits and epoch increments behind a storage-boundary fencing lock so speculative reads cannot straddle an uncommitted write.

## Verification Summary

All verification checks in `code/test_router.py` ran cleanly via `python -m unittest discover -s . -p "test_*.py" -v` (`Ran 7 tests in 0.018s, OK`):

- `test_speculative_prefetch_hits_on_commit_without_double_execution`: confirms a prefetched `PURE_LOCAL_READ` serves the committed call with `served_from_prefetch=True` and invokes the handler once.
- `test_blocks_external_egress_during_speculation_even_if_grant_flag_true`: confirms `EXTERNAL_READ` speculation is blocked with zero handler calls even when `allow_speculative_prefetch=True`.
- `test_side_effect_commit_advances_epoch_and_invalidates_stale_prefetch`: confirms a write increments `epoch` (`0 -> 1`), evicts stale prefetched entries, and forces fresh execution on the next read.
- `test_prefetch_budget_caps_speculative_spending`: confirms speculative calls stop cleanly when `prefetch_budget` is exhausted.
- `test_capability_namespace_and_effect_enforcement`: confirms out-of-scope namespaces raise `PolicyViolationError`.
- `test_merkle_inclusion_proof_verifies_and_detects_tampering`: confirms `O(log N)` inclusion proofs validate authentic receipts and reject single-byte receipt tampering.
- `test_deterministic_benchmark_zero_leaks_and_full_proof_verification`: confirms two independent 100-step benchmark runs yield identical Merkle roots, zero external leaks, and 100/100 verified inclusion proofs.

## License & AI-Assistance Disclosure

- **Disclosure Text and Diagrams (`disclosure.md`, `disclosure.pdf`, `diagrams/*.svg`):** Dedicated to the public domain under **CC0-1.0** (Creative Commons Zero 1.0 Universal, see repository `LICENSE-DISCLOSURES`).
- **Reference Implementation and Tests (`code/*.py`):** Licensed under **Apache-2.0** (Apache License, Version 2.0, including its Section 3 explicit patent license grant, see repository `LICENSE`).
- **AI-Assistance Disclosure:** This defensive prior-art specification, architecture diagram, reference implementation, and verification suite were drafted and machine-verified with AI assistance (`Gemini 4`) under the Open Prior Art Archive (`ambientchiefbridge-cmd`). All code, benchmarks, and unit tests were executed locally prior to publication, and the complete bundle is bound to an independent RFC 3161 cryptographic timestamp (`timestamp.tsr`).
