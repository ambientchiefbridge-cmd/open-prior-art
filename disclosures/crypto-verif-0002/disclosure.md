# Hierarchical Renyi Differential Privacy Budget Ledger with Atomic Reservation Leases and Zero-Leakage Rollback

**Disclosure ID:** `crypto-verif-0002`  
**Domain Track:** `crypto-verif`  
**CPC Classifications:** `H04L 9/08`, `G06F 21/62`

## Problem Statement & Closest Prior Art

Multi-tenant analytics engines executing concurrent differentially private (DP) queries over shared datasets routinely violate formal `(epsilon, delta)` privacy guarantees through three operational failure modes. First, unsynchronized check-then-act privacy accountants allow simultaneous worker threads to read stale budget snapshots before debiting, producing race-condition overspend past `eps_max`. Second, naive single-bucket odometers ignore hierarchical data-sharding structure—treating disjoint data partitions under sequential composition instead of parallel composition—and rely on loose basic linear composition rather than Renyi Differential Privacy (RDP) moment composition, artificially throttling valid query throughput. Third, distributed query executors routinely suffer transient failures or timeouts: rolling back budget after a worker has already inspected private records leaks sensitive acceptance/failure information ("post-touch leakage refunds"), whereas permanently charging pre-execution infrastructure aborts wastes scarce privacy budget on zero-disclosure failures.

Existing differential privacy accounting literature develops tight composition bounds and adaptive filters while leaving an operational gap around concurrent two-phase lease atomicity coupled to hierarchical RDP composition trees, an irreversible data-touch barrier, and cryptographic audit chaining. *Individual Privacy Accounting via a Renyi Filter* (2020, http://arxiv.org/abs/2008.11193v4) defines adaptive per-participant RDP filtering for sequential queries on a single dataset rather than multi-threaded reservation leases over hierarchical parallel/sequential trees with pre-touch rollback. *Renyi Differential Privacy in the Shuffle Model: Enhanced Amplification Bounds* (2024, http://arxiv.org/abs/2401.04306v1) tightens shuffle-model privacy amplification curves rather than enforcing concurrent transaction isolation or crash-safe lease expiration. *HRNet: Differentially Private Hierarchical and Multi-Resolution Network for Human Mobility Data Synthesization* (2024, https://doi.org/10.14778/3681954.3681983) uses hierarchical model networks for synthetic mobility generation rather than a linearizable privacy-budget ledger. *Private Hyperparameter Tuning with Ex-Post Guarantee* (2025, http://arxiv.org/abs/2508.15183v1) analyzes ex-post privacy accounting over randomized search trials without two-phase data-touch concurrency barriers. *End-to-End Differential Privacy in Training Deep Neural Network Classifiers* (2026, http://arxiv.org/abs/2607.19580v1) trains neural models under single-job DP-SGD accounting rather than multi-tenant hierarchical query lease concurrency and SHA-256 ledger auditing.

This disclosure specifies and enables **`HierarchicalRDPLedger`**, a linearizable privacy budget ledger combining four mechanisms: (1) a tree of `BudgetNode` scopes supporting both `sequential` (elementwise RDP sum) and `parallel` (elementwise RDP maximum across disjoint data shards) composition across a 17-point Renyi order vector with tight Balle et al. (2020) Theorem 21 conversion; (2) atomic Phase-1 reservation leases (`reserve_lease`) guarded by a single reentrant mutex checking all ancestors up to `root` prior to mutating state; (3) an irreversible data-touch barrier (`mark_data_touched`) permitting zero-leakage pre-touch rollback (`rollback_lease`) while raising `RollbackForbiddenError` and conservatively committing TTL-expired post-touch worker crashes (`reap_expired_leases`); and (4) a tamper-evident SHA-256 hash-chained `LedgerEntry` audit log.

## Detailed Technical Architecture

![Hierarchical Renyi-DP Budget Ledger with Two-Phase Leases and Zero-Leakage Rollback](diagrams/architecture.svg)

Every query execution flows through four serialized state transitions managed inside `HierarchicalRDPLedger`:

1. **Multi-Order RDP Cost Evaluation (`rdp_gaussian`, `rdp_laplace`, `rdp_subsampled_gaussian`):** Before requesting budget, the caller computes a 17-element `float64` RDP divergence vector across `DEFAULT_ORDERS = (1.25, 1.5, 2.0, ..., 128.0)`. Gaussian costs compute exact `alpha / (2 * sigma_rel^2)`. Laplace costs apply stabilized log-sum-exp over Proposition 4 of Mironov (2017) to avoid exponential overflow. Poisson-subsampled Gaussian costs (`0 < q <= 1`) evaluate exact binomial moment log-sum-exp at integer orders (Mironov, Talwar, and Zhang 2019), linear convex interpolation on cumulant generating function values `(alpha - 1) * D_alpha` for non-integer orders `alpha > 2`, and monotonicity-bounded `min(D_2, D_alpha^full)` for `1 < alpha < 2`.
2. **Hierarchical Budget Tree & Atomic Phase-1 Lease Gate (`reserve_lease`):** Nodes form a rooted tree where `root` governs total global `(eps_max, delta)` and interior nodes represent disjoint data shards (`composition="parallel"` at `root`) or tenant pools (`composition="sequential"` within each shard). Under `self._lock`, `reserve_lease(node_id, rdp_vec, ttl_s)` computes tentative effective RDP (`committed_rdp + reserved_rdp + child_agg`) upward along the entire ancestor chain `[node_id -> ... -> root]`, converting each node's curve via Balle et al. (2020) Theorem 21 `rdp_to_eps`. If any ancestor exceeds `node.eps_max + 1e-12`, the gate raises `BudgetExhaustedError` without mutating any vector, counter, or audit log. Otherwise it moves `rdp_vec` into `node.reserved_rdp`, creates a `BudgetLease(state="RESERVED", data_touched=False)`, and writes a `RESERVE` audit entry.
3. **Irreversible Data-Touch Barrier & Reaper (`mark_data_touched`, `rollback_lease`, `reap_expired_leases`):** While a worker validates query syntax, compiles SQL/plans, or awaits queue scheduling (`data_touched == False`), any failure calls `rollback_lease(lid)` (or expires untouched via TTL), returning `100%` of `rdp_vec` from `reserved_rdp` without data exposure. Once the worker is ready to read sensitive records, it must invoke `mark_data_touched(lid)`, flipping `data_touched = True` permanently and appending a `TOUCH_DATA` audit record. Any subsequent call to `rollback_lease(lid)` raises `RollbackForbiddenError`, and `reap_expired_leases(now_s)` permanently debits expired `DATA_TOUCHED` leases into `committed_rdp` (`EXPIRED_COMMITTED_CONSERVATIVE`) so worker crashes never erase consumed privacy budget.
4. **Tamper-Evident SHA-256 Hash-Chained Audit Log (`verify_audit_chain`):** Every state transition (`RESERVE`, `TOUCH_DATA`, `ROLLBACK`, `COMMIT`, `REAP_ROLLBACK`, `REAP_COMMIT`) serializes canonical sorted JSON containing `(seq, event, lease_id, node_id, state, data_touched, rdp_sha256, root_eps_after, timestamp_s, prev_hash)` and appends its SHA-256 digest as `entry_hash`. Offline auditors recompute the chain from genesis `0^64` via `verify_audit_chain()` to detect any single-field tampering or dropped entry.

## Algorithms, Data Structures & Operating Parameters

### Exact Subtree Composition & Two-Phase State Invariants

Let `C(u)` denote committed RDP at node `u`, `R(u)` denote active reserved RDP at `u`, and `Children(u)` denote child nodes of `u`. Effective worst-case RDP along every ancestor is evaluated in `R^17` via:

```text
Effective(u) = C(u) + R(u)                                       if Children(u) is empty
             = C(u) + R(u) + sum_{v in Children(u)} Effective(v) if u.composition == "sequential"
             = C(u) + R(u) + max_{v in Children(u)} Effective(v) if u.composition == "parallel"

Conversion to (eps, delta)-DP at node u (Balle et al., 2020, Theorem 21):
  eps(u) = min_{alpha in orders} [ Effective(u)[alpha] + ln((alpha - 1)/alpha) - (ln(u.delta) + ln(alpha)) / (alpha - 1) ]

Two-Phase Lease State Machine:
  RESERVED (data_touched=False) --[rollback_lease / TTL reap]--> ROLLED_BACK / EXPIRED_ROLLED_BACK (R -= vec)
  RESERVED (data_touched=False) --[commit_lease]--------------> COMMITTED (R -= vec, C += vec)
  RESERVED (data_touched=False) --[mark_data_touched]---------> DATA_TOUCHED (irreversible)
  DATA_TOUCHED (data_touched=True) --[rollback_lease]---------> RollbackForbiddenError (rejected)
  DATA_TOUCHED (data_touched=True) --[commit_lease]-----------> COMMITTED (R -= vec, C += vec)
  DATA_TOUCHED (data_touched=True) --[TTL reap (crash)]-------> EXPIRED_COMMITTED_CONSERVATIVE (R -= vec, C += vec)
```

Because `reserve_lease` adds `rdp_vec` to `R(node)` before releasing `self._lock` and `Effective(u)` includes `R(u)` across all ancestors, the invariant `eps(u) <= u.eps_max` holds linearly at every point in wall-clock time across arbitrary OS thread interleavings. Moreover, because disjoint parallel shards compose by elementwise `max` across the full `17`-order vector rather than scalar `eps` values, an order shift on `shard_a` never under-accounts worst-case divergence on `shard_b`.

### Operating Parameters

| Parameter | Reference Value | Operational Role | Recommended Range |
| --- | --- | --- | --- |
| `orders` | `17`-point grid (`1.25 .. 128.0`) | Discrete Renyi alpha orders balancing low-`sigma` and high-`sigma` tightness | `12` to `32` orders in `(1, 256]` |
| `conversion_method` | `"balle2020"` | Tight hypothesis-testing RDP-to-`(eps, delta)` conversion | `"balle2020"` (`"mironov2017"` legacy) |
| `root_eps_max` / `root_delta` | `2.0` / `1e-6` | Top-level dataset privacy ceiling | Domain-specific policy (`0.5` to `10.0`) |
| `ttl_s` | `5.0 s` to `30.0 s` | Lease expiration horizon for stalled/crashed workers | `2.0 s` to `300.0 s` |
| `root_composition` | `"parallel"` | Disjoint shard combination rule (`max` across shards, `sum` within shards) | `"parallel"` for disjoint shards; `"sequential"` otherwise |

## Worked Example & Reproducible Benchmarks

The bundled script `code/benchmark.py` constructs a deterministic multi-tenant analytics workload (`seed = 20261208`, `240` mixed queries across `8` concurrent worker threads: `80` Gaussian queries with `sigma_rel in [9.5, 13.5]`, `80` Laplace queries with `scale_rel in [9.5, 14.0]`, and `80` Poisson-subsampled Gaussian queries with `q = 0.05`, `sigma_rel in [1.8, 2.5]`) over a two-shard hierarchy (`root` parallel `eps_max = 2.0, delta = 1e-6` -> `shard_a`, `shard_b` sequential -> tenants `t1..t4` with `eps_max = 1.5`). To reflect realistic distributed failures, `25%` of queries trigger pre-touch infrastructure aborts and `10%` experience post-touch worker timeouts/crashes.

Running `python benchmark.py` locally on Python `3.14.3` (`numpy 2.5.2`) executes all four accountants in `68.57 ms` total wall-clock time with the following measured results:

| Accountant Architecture | Committed Queries | Peak Root `eps` Spent | `eps_max` Cap | Overspend Violation (`eps`) | Pre-Touch Rollbacks Reclaimed | Crash Conservative Commits | Audit Chain Valid | Mean Query Latency (`us`) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `naive_check_then_act` | `36` | `2.0654` | `2.0000` | `+0.0654` (`BREACH`) | `0` | `0` | `False` | `64.22` |
| `basic_eps_delta_lock` | `6` | `1.9876` | `2.0000` | `0.0000` | `0` | `0` | `False` | `22.34` |
| `flat_rdp_no_rollback` | `30` | `1.9982` | `2.0000` | `0.0000` | `0` | `0` | `False` | `20.39` |
| `hierarchical_rdp_two_phase_ledger` | `68` | `1.9990` | `2.0000` | `0.0000` | `18` | `10` | `True` | `81.93` |

Without atomic lock-guarded reservation, `naive_check_then_act` suffers concurrent TOCTOU races that breach the `2.0` privacy budget (`2.0654`, `+0.0654` overspend). `basic_eps_delta_lock` prevents overspend via locking yet exhausts its budget after just `6` committed queries due to linear `(eps, delta)` composition. `flat_rdp_no_rollback` improves utility to `30` queries via RDP moment composition, but still loses capacity on pre-touch aborts and disjoint shard queries. Combining hierarchical parallel/sequential RDP trees with atomic two-phase leases and pre-touch rollback enables `hierarchical_rdp_two_phase_ledger` to complete `68` committed queries (`11.3x` basic composition and `2.27x` flat RDP), reclaim `18` pre-touch aborted leases cleanly, charge all `10` post-touch worker crashes conservatively, maintain `0.0000` overspend (`1.9990 <= 2.0`), verify `100%` of the SHA-256 hash chain, and run in `81.93 us` per query.

## Edge Cases & Failure Modes

1. **Concurrent Thread Races Near Saturation (TOCTOU Overspend):** Multiple workers querying a nearly saturated tenant simultaneously would each pass a non-atomic headroom check before committing. Guarding bottom-up ancestor evaluation and `reserved_rdp` mutation inside a single `threading.RLock()` makes reservation linearizable, eliminating concurrent overspend even under `12`-thread contention.
2. **Post-Touch Rollback Attempt ("Leakage-by-Abort" Side Channel):** A buggy or adversarial caller could attempt to inspect sensitive records, detect an unfavorable outcome, and roll back the budget lease to retry indefinitely for free. `mark_data_touched()` locks `data_touched = True` irreversibly in both the lease record and hash-chained audit log, raising `RollbackForbiddenError` on any post-touch rollback request.
3. **Worker Crashes Mid-Execution Leaving Stale Reservations:** Without expiration sweeping, crashed workers leak reserved headroom forever or, worse, get auto-refunded after already touching private data. `reap_expired_leases(now_s)` distinguishes `RESERVED` untouched expirations (`EXPIRED_ROLLED_BACK`, safely reclaimed) from `DATA_TOUCHED` expirations (`EXPIRED_COMMITTED_CONSERVATIVE`, permanently committed to `committed_rdp`).
4. **Exponential Overflow on Tight Laplace or High-Order Subsampled RDP:** Direct `exp((alpha - 1) / scale_rel)` evaluation overflows IEEE-754 `float64` at large `alpha = 128` and small `scale_rel`. Evaluating all mechanism moments in log-space via `_logsumexp` and `math.lgamma` guarantees finite exact values across all `17` orders.
5. **Silent Audit Log Mutation or Entry Deletion:** Modifying a historical `data_touched` flag or dropping a `COMMIT` entry in memory or storage would invalidate accountability. Computing `entry_hash = SHA256(canonical_json(..., prev_hash))` across every lease state change lets `verify_audit_chain()` catch any single-bit tamper immediately.

## Verification Summary

All six deterministic unit tests in `code/test_rdp_ledger.py` passed locally via `python -B -m unittest discover -s . -p "test_*.py" -v` (`Ran 6 tests in 0.334s`, exit code `0`, `OK`):

- `test_exact_rdp_mechanisms_and_conversion_tightness`: verifies exact Gaussian formula `alpha / (2 * sigma_rel^2)`, positive monotone Laplace RDP, strict `q = 0.1` subsampled Gaussian amplification below full Gaussian, and `balle2020 <= mironov2017` conversion tightness.
- `test_concurrent_threads_zero_overspend`: spawns `12` concurrent OS threads firing `120` reservations against a tight `eps_max = 1.0` ceiling and confirms exact admission bounds (`root_eps <= 1.0 + 1e-9`) and valid audit chain.
- `test_zero_leakage_rollback_and_post_touch_barrier`: verifies `100%` headroom restoration on pre-touch rollback, `RollbackForbiddenError` enforcement after `mark_data_touched`, and exact split handling (`1` rolled back, `1` conservatively committed) inside `reap_expired_leases`.
- `test_hierarchical_parallel_and_sequential_composition`: verifies disjoint parallel shards `shard_a` and `shard_b` both execute `sigma_rel = 3.1` (`eps ~ 1.54`) independently under `root = 2.0` while rejecting a second sequential query under `shard_a` with `BudgetExhaustedError`.
- `test_hash_chained_audit_log_tamper_detection`: verifies `verify_audit_chain() == True` after reserve/touch/commit/rollback transitions and confirms immediate `False` detection upon mutating a single historical `data_touched` flag.
- `test_benchmark_dominance_and_determinism`: confirms bit-identical single-threaded replay of `run_benchmark(seed=20261208)`, zero overspend and valid audit chain under 8-thread contention, strict query-count dominance over both `basic_eps_delta_lock` and `flat_rdp_no_rollback`, and measurable overspend in `naive_check_then_act`.

## License & AI-Assistance Disclosure

- **Disclosure Text and Diagrams (`disclosure.md`, `disclosure.pdf`, `diagrams/*.svg`):** Dedicated to the public domain under **CC0-1.0** (Creative Commons Zero 1.0 Universal; see repository `LICENSE-DISCLOSURES`).
- **Reference Implementation and Tests (`code/*.py`):** Licensed under **Apache-2.0** (Apache License, Version 2.0, including its Section 3 explicit patent license grant; see repository `LICENSE`).
- **AI-Assistance Disclosure:** This defensive prior-art specification, SVG architecture diagram, Python/NumPy reference implementation, multi-threaded privacy budget benchmark, and deterministic unit tests were drafted and machine-verified with AI assistance (`Gemini 4`) under the Open Prior Art Archive (`ambientchiefbridge-cmd`). All code, benchmarks, and unit tests executed locally on synthetic workloads prior to publication, and the final disclosure bundle is bound to an independent RFC 3161 cryptographic timestamp (`timestamp.tsr`).
