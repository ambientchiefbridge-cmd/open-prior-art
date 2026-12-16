# Content-Addressed Copy-on-Write Sandbox Snapshot Pool for Reproducible Multi-Agent Code Verification

- **Disclosure ID:** `ai-infra-0005`
- **Track:** `ai-infra`
- **CPC Classifications:** `G06F 9/455`, `G06F 21/53`
- **Status:** Defensive Prior-Art Disclosure (Public Domain)
- **Publication Date (UTC):** `2026-12-16`
- **Licenses:** `CC0-1.0` (Specification & Diagram); `Apache-2.0` (Reference Code & Tests)
- **AI Assistance:** Drafted and verified with `Gemini 4`

## Problem Statement & Closest Prior Art

Multi-agent software engineering workflows verify dozens of candidate patches sequentially or concurrently against a shared codebase. Two competing execution strategies create severe reliability or throughput penalties:

1. **Cold Full-Tree Copying (`ColdFullCopyRunner`)**: Copying the entire source repository, test fixtures, and configuration directories before each verification run guarantees isolation, yet duplicates megabytes of unchanged read-only assets across every evaluation (`191.48 MB` across `30` runs of a `6.4 MB` repository), wasting disk bandwidth and wall-clock time.
2. **Sequential Shared Mutable Workspaces (`SharedMutableRunner`)**: Reusing one working directory across agent runs eliminates file copying, yet leaves leftover temporary files, modified configuration settings, and stale module edits behind whenever an agent writes outside expected paths (`26` of `30` runs suffer leaked prior state in benchmark measurements), invalidating test determinism.

Public indexed literature screened in `prior_art_report.json` establishes five related reference systems:

1. **Sandman: A Sandbox Service for Production Agentic Reinforcement Learning** (`OpenAlex W7224740097`, 2026, `https://doi.org/10.48550/arxiv.2610.39711`) orchestrates cluster-level stateful RL environment containers over Kubernetes rather than defining a local user-space SHA-256 content-addressed blob pool with break-on-write hardlink isolation, surgical `O(|dirty|)` slot recycling, and strict side-effect policy receipts.
2. **Factorized Fast Memories for Linearizing Vision Transformers** (`arXiv:2612.23861v1`, 2026, `http://arxiv.org/abs/2612.23861v1`) addresses neural attention weight memory factorization for vision models rather than filesystem snapshot pools or multi-agent code verification receipts.
3. **Themis: A Filesystem Model Checker That Owns the Machine** (`OpenAlex W7172390351`, 2026, `https://doi.org/10.48550/arxiv.2608.01135`) captures OS kernel filesystem state snapshots for differential kernel bug hunting rather than enforcing allowed/forbidden agent path policies and deterministic warm-slot quarantine for patch verification.
4. **Agentic Rubrics as Contextual Verifiers for SWE Agents** (`OpenAlex W7166802094`, 2026, `https://doi.org/10.18653/v1/2026.acl-long.697`) bypasses sandboxed code execution with rubric classifiers rather than accelerating real sandbox execution via digest-keyed CoW workspace reuse and SHA-256 tamper auditing.
5. **Memory Compression for High-Fanout Agent Sandboxes** (`OpenAlex W7212302387`, 2026, `https://doi.org/10.48550/arxiv.2609.11294`) focuses on VM/container RAM page deduplication across concurrent trajectories instead of persistent filesystem-level content-addressed overlays pairing stat-gated diffing, undeclared side-effect quarantine, and cryptographic `ReplayReceipt` attestations.

The technical delta disclosed here combines four mechanisms: (1) a sharded read-only SHA-256 `ContentAddressedStore` (`CAS`) materializing workspaces via zero-copy `os.link()` hardlinks with automatic fallback to read-only file copies; (2) explicit CoW break-on-write mutation (`cow_write_file` unlinks shared hardlinks before writing private payloads); (3) digest-keyed warm slot recycling (`SnapshotSandboxPool`) executing `O(|dirty|)` surgical cleanup when clean, versus immediate directory destruction (`quarantine`) on any undeclared side effect, symlink escape, or CAS corruption; and (4) `ReplayReceipt` attestation binding base Merkle tree digest, patch digest, post-run tree digest, and sorted diff audit.

## Detailed Technical Architecture

The architecture separates immutable storage (`ContentAddressedStore`), digest-indexed warm workspace reuse (`SnapshotSandboxPool`), leased agent execution (`SandboxLease`), and post-run verification (`audit_and_release`):

![Architecture of the content-addressed copy-on-write sandbox snapshot pool](diagrams/architecture.svg)

Upon repository ingest (`build_manifest_from_dir`), files are enumerated in sorted POSIX relative path order while filtering out external symlinks. Each payload is hashed as `SHA256("blob\0" + byte_len + "\0" + data)` and atomically persisted into `blobs/<digest[:2]>/<digest>` using a write-temp, `chmod(0444)` read-only lock, atomic `replace()`, and cached metadata record `(size_bytes, st_ino, st_mtime_ns)` inside `cas.blob_stats`. Sorting `(rel_path, sha256, size_bytes)` produces a deterministic Merkle tree root `tree_digest`. Cross-commit branches that share unmodified files store zero duplicate blobs.

When `pool.acquire(manifest, patch_bytes)` executes:
- **Warm Hit (`warm_queues[tree_digest]` non-empty)**: An already materialized clean sandbox directory pops from the LRU-tracked warm queue in `O(1)` time with zero copies and zero `link()` syscalls.
- **Cold Miss**: A new slot directory is created and populated from `CAS` via `os.link()` hardlinks (copying `0` file bytes for untouched files).

During verification, an agent mutates declared paths using `SandboxLease.cow_write_file()`, which rejects path-traversal components (`..`) and calls `target.unlink()` before writing so the underlying shared CAS inode and any sibling sandboxes never observe the change. On `audit_and_release()`, the verifier scans the sandbox with single-pass sorted `os.scandir()`, computes exact diffs (`added`, `modified`, `deleted`), checks `allowed_write_globs`, `forbidden_globs`, `allow_deletes`, and external symlinks, and emits a SHA-256 `ReplayReceipt`. Clean runs undo only the small dirty delta (`O(|dirty|)` unlink/re-link) and return the slot to the warm pool; runs with any policy violation or CAS mismatch are destroyed immediately (`quarantined`).

## Algorithms, Data Structures & Operating Parameters

### Fast Stat-Gated Scanning with Strict Re-Hash Fallback

Reading and re-hashing hundreds of untouched multi-kilobyte files per run degrades CoW throughput. `scan_sandbox_state` combines two invariants:

1. **Single-pass `os.scandir` traversal**: Calling `entry.stat(follow_symlinks=not is_link)` reuses cached directory entry attributes instead of invoking extra per-file kernel handle opens, while `entry.is_symlink()` checks reparse points in the same pass. Notice on Windows NTFS, `DirEntry.stat()` reports `st_ino == 0` whereas `Path.stat()` records non-zero file IDs; checking `ino_ok = (st.st_ino == b_ino) if (st.st_ino != 0 and b_ino != 0) else True` prevents false misses on Windows while enforcing strict inode identity on POSIX filesystems.
2. **Conditional bypass + adversarial full re-hash**: Files whose `rel_path` matches `base_manifest` and satisfy `ino_ok`, `st_size == b_size`, and `st_mtime_ns == b_mtime_ns` retain their verified `base_entry.sha256` without disk reads (`2.3 ms` per warm audit vs `~107 ms` naive re-read). All modified, added, unlinked, or stat-drifted files—and every file unconditionally when `force_full_rehash=True`—are re-read byte-for-byte and verified via SHA-256.

### Surgical `O(|dirty|)` Reset vs. Tainted Quarantine

1. Compute `(added, modified, deleted)` against `lease.manifest` and check every changed path against `SideEffectPolicy`.
2. Re-hash CAS blobs corresponding to `modified` base paths (and all entries when `force_full_rehash=True`) to detect any in-place hardlink tampering that bypassed `cow_write_file`.
3. If `policy_passed and cas_integrity_ok and len(dirty) <= recycle_dirty_limit`: unlink `added` files, re-link `modified + deleted` paths from `CAS`, evict the oldest LRU warm slot if `len(_warm_lru) >= max_warm_slots`, and push the restored slot onto `_warm_queues[tree_digest]`. Otherwise call `_safe_rmtree(lease.workspace)` and increment `slots_quarantined`.

### Operating Parameters Table

| Component | Parameter | Value | Role |
| --- | --- | --- | --- |
| CAS Object Key | `SHA256("blob\0<len>\0<data>")` | `256`-bit hex | Length-prefixed immutable blob addressing |
| Snapshot Key | `compute_snapshot_key` | `(tree, env, patch)` | Deterministic run cache and receipt identity |
| Warm Pool | `max_warm_slots` | `4` | Bounded LRU standby slot cache |
| Policy Globs | `allowed` / `forbidden` | `src/*.py, tests/*.py` / `config/*, ...` | Side-effect isolation enforcement |
| Recycle Cap | `recycle_dirty_limit` | `32` files | Forces fresh teardown after massive rewrites |
| Workload | `n_modules` / `payload_bytes` | `160` / `40,960 B` (`~6.4 MB`) | Multi-module repo + `6`-file branch evolution |

## Worked Example & Reproducible Benchmarks

Consider `30` verification runs across two repository states (`base_variant = 0` for tasks `0..17`, and `base_variant = 1` modifying `6` modules for tasks `18..29`), with `4` tasks (`indices 5, 13, 21, 27`) injecting undeclared mutations into `config/settings_155.cfg` or creating `tmp_undeclared.log`. Task `0` misses the empty warm pool, hardlinks all `160` read-only blobs cleanly (`0` copied base bytes), patches `src/mod_000.py`, clears audit, unlinks/re-links only `src/mod_000.py`, and enters `warm_queues`. Tasks `1..4` hit the warm slot in `< 0.1 ms`. At Task `5`, the agent writes `config/settings_155.cfg`; `audit_and_release` flags `undeclared_writes = ('config/settings_155.cfg',)` (`policy_passed = False`), quarantines and deletes `slot_0001`, preventing cross-run contamination on Task `6`. Meanwhile `shared_mutable_runner` lets `tmp_undeclared.log` and `config/settings_155.cfg` taint all `26` remaining checks.

Running `python -B benchmark.py` across the `30`-task suite (`160` files, `~6.4 MB` per repo snapshot) produces the exact measured results below:

| Runner | Runs | Total Time (ms) | Time/Run (ms) | Speedup vs Cold | Bytes Copied (KB) | I/O Reduction (%) | Warm Hit (%) | Leaked State Runs | Undeclared Caught | CAS Integrity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `cold_full_copy_runner` | 30 | 3514.86 | 117.16 | 1.00 | 191475.69 | 0.00 | 0.00 | 0 | 0/4 | `True` |
| `shared_mutable_runner` | 30 | 170.74 | 5.69 | 20.59 | 12766.46 | 93.33 | 93.33 | 26 | 0/4 | `True` |
| `proposed_cas_cow_pool` | 30 | 960.84 | 32.03 | 3.66 | 6623.32 | 96.54 | 80.00 | 0 | 4/4 | `True` |

Relative to `cold_full_copy_runner`, `proposed_cas_cow_pool` reduces total execution time from `3514.86 ms` to `960.84 ms` (**`3.66x` speedup**, counting both all `6` cold rebuilds from the `4` quarantines and all `24` warm hits), cuts total copied I/O (including initial CAS ingestion) from `191,475.69 KB` down to `6,623.32 KB` (**`96.54%` reduction**), eliminates every cross-run state leak (`0` vs `26` on `shared_mutable_runner`), detects `4/4` injected side effects, and keeps CAS integrity intact (`True`).

## Edge Cases & Failure Modes

1. **Same-Size and Timestamp-Masked Writes**: Comparing file sizes (`st_size`) alone misses fixed-width config or calibration flag edits (`PASS=001` -> `PASS=002`). Any file whose mtime/inode shifts triggers full byte-wise SHA-256 hashing, and setting `force_full_rehash=True` guarantees detection even if an agent resets `utime` timestamps after editing in place.
2. **Direct In-Place Mutation Bypassing `cow_write_file`**: If untrusted code runs `chmod` on a hardlinked sandbox file and overwrites bytes in place without unlinking first, the write mutates the shared CAS blob. Auditing modified digests (`verify_integrity`) detects the mismatch against `base_manifest` (`cas_integrity_ok = False`) and forces immediate quarantine instead of propagating silent corruption to warm slots.
3. **Symlink Escape Outside Sandbox Boundaries**: An agent patch might drop a symbolic link pointing to an external directory (`/etc` or a parent workspace) to read or hash host secrets during tree walks. Both `build_manifest_from_dir` and `scan_sandbox_state` resolve symlinks and reject any target escaping `workspace.resolve()` into `AuditReport.symlink_escapes`, setting `policy_passed = False`.
4. **Windows Read-Only Blob Teardown Errors (`PermissionError`)**: Setting `stat.S_IREAD` (`0444`) on CAS blobs and hardlinks causes standard `shutil.rmtree` to raise `PermissionError` on Windows when reclaiming tainted slots. Wrapping teardown inside `_safe_rmtree` applies `_safe_chmod_rw` via `onexc`/`onerror` across all Python versions `3.11+` cleanly.
5. **Cross-Device Hardlink Fallback (`EXDEV`)**: Mounting `CAS` and ephemeral `slots/` on separate filesystems causes `os.link()` to raise `OSError`. `link_or_copy` transparently falls back to copying bytes cleanly while recording actual copied byte volume accurately in `RunnerStats.bytes_copied_kb`.

## Verification Summary

All verification commands executed locally after final edits using `python -B`:

- **Benchmark command:** `python -B disclosures/ai-infra-0005/code/benchmark.py` (exit `0`; `3.66x` speedup vs cold copy, `96.54%` I/O reduction, `0` leaks, `4/4` detected side effects).
- **Test suite command:** `python -B -m unittest discover -s disclosures/ai-infra-0005/code -p "test_*.py" -v` (`Ran 7 tests in 5.830s`, `OK`):
  - `test_cas_deduplication_and_order_invariant_tree_digest`: Confirms identical files across paths deduplicate in CAS (`copied_b == 0`) and dictionary order changes preserve `tree_digest`.
  - `test_cow_write_isolates_sibling_sandboxes_and_cas_blobs`: Confirms mutating a shared file in `lease_1` leaves `lease_2` and CAS blobs untouched.
  - `test_undeclared_side_effect_detection_and_tainted_slot_quarantine`: Confirms writes under `config/*` fail policy (`policy_passed == False`) and delete the sandbox immediately without recycling.
  - `test_same_size_byte_mutation_and_cas_integrity_verification`: Confirms equal-byte modifications trigger `modified_files` / `undeclared_writes` and hardlink tamper bypasses fail safety gates cleanly.
  - `test_warm_pool_surgical_reset_prevents_cross_run_leakage`: Confirms warm recycled slot hits (`warm_hit == True`) restore modified files and purge agent-created temporary files before reuse.
  - `test_deterministic_replay_produces_identical_receipt_sha256`: Confirms separate runs with identical inputs yield identical `snapshot_key`, `post_tree_digest`, and `receipt_sha256`.
  - `test_cow_pool_reduces_copied_bytes_vs_cold_full_copy`: Confirms `> 75%` I/O reduction, `speedup_vs_cold > 1.0`, `0` leaked runs, `100%` detection, and catches shared mutable leakage (`leaked_state_runs > 0`).

## License & AI-Assistance Disclosure

- **Specification and Diagram License:** All text in this disclosure document and the accompanying vector diagram (`diagrams/architecture.svg`) are dedicated to the public domain under **Creative Commons Zero 1.0 Universal (`CC0-1.0`)**.
- **Software Implementation License:** All reference source files, benchmarks, and unit tests under `disclosures/ai-infra-0005/code/` are licensed under the **Apache License, Version 2.0 (`Apache-2.0`)**, including its express patent license grant.
- **AI-Assistance Disclosure:** This specification, content-addressed CoW sandbox runtime, throughput/isolation benchmark, vector architecture diagram, and test suite were drafted and verified using `Gemini 4` against local Python execution and public prior-art search results retrieved in `prior_art_report.json`.
