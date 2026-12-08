# Write-Amplification-Bounded Lakehouse Micro-Partition Compaction Planner Using Query-Predicate Heatmaps and Z-Order Overlap Scoring

**Disclosure ID:** `dist-data-0002`  
**Domain Track:** `dist-data`  
**CPC Classifications:** `G06F 16/22`, `G06F 16/2455`

## Problem Statement & Closest Prior Art

Cloud data lakehouses built atop immutable columnar formats (such as Apache Iceberg, Delta Lake, and Apache Hudi) accumulate thousands of small streaming micro-partitions whose multi-dimensional zone-map bounding boxes (`min`, `max` statistics per column) overlap heavily across time, shard keys, and metric dimensions. When multi-dimensional range queries arrive, intersecting bounding boxes prevent metadata pruning, forcing engines to download and scan unselective data files. Standard background maintenance strategies face an undesirable trade-off. Blind size-tiered bin-packing (`BINPACK`) merges small files sequentially by arrival order without re-clustering coordinates, which enlarges per-file bounding boxes even further and degrades zone-map scan pruning. Conversely, eager full-table space-filling sorting (`Z-ORDER` or Hilbert rewrites across all partitions) delivers strong spatial clustering at the cost of massive write amplification (`4x` to `8x` bytes rewritten per byte ingested), inflating cloud object-store I/O bills and metadata commit contention.

Published lakehouse compaction and LSM maintenance work addresses automated thresholds and file hygiene without combining exponentially decayed multi-dimensional query-predicate heatmaps, per-cell bounding-box overlap leverage scoring, multi-scale disjoint overlap neighborhood selection, and hard per-cycle write-amplification byte budgets in a deterministic Z-order planner. *AutoComp: Automated Data Compaction for Log-Structured Tables in Data Lakes* (2025, https://doi.org/10.1145/3722212.3724430) automates compaction scheduling across log-structured table layouts based on small-file fragmentation metrics rather than decaying 2D/3D predicate heatmaps and Z-order overlap-leverage knapsack selection. *Delta Lake Optimization Techniques for Scalable Lakehouse Architectures* (2026, https://doi.org/10.56830/ijsie202409) catalogs operational tuning playbooks (`OPTIMIZE`, `ZORDER BY`, checkpoint cadence, `VACUUM`) without a unified overlap-heat reduction objective constrained by strict per-cycle byte-amplification caps. *LSM-OPD: Boosting Scan in LSM-Trees by Enabling Direct Computing on Compressed Data* (2025, http://arxiv.org/abs/2508.11862v1) accelerates SSTable scans by pushing predicates onto compressed blocks inside LSM trees rather than planning selective micro-partition Z-order rewrites in immutable lakehouses. *Fast updates on read-optimized databases using multi-core CPUs* (2011, https://doi.org/10.14778/2047485.2047491) and *Mainlining databases: supporting fast transactional workloads on universal columnar data file formats* (2020, https://doi.org/10.14778/3436905.3436913) merge delta buffers into read-optimized columnar files rather than ranking overlapping multi-dimensional zone maps by shifting query heatmaps.

This disclosure specifies and enables a deterministic **Write-Amplification-Bounded Compaction Planner (`ZOrderCompactionPlanner`)** combining four mechanisms: (1) an exponentially decayed `D`-dimensional `QueryHeatmap` (`16 x 16` grid, decay `0.985` per query) tracking active predicate hotspots across shifting workloads; (2) a multi-scale spatial overlap candidate builder (`prefix_sizes = {2, 4, 6, 8, 12}`) scored by heatmap-weighted scan cost reduction (including realistic per-file open/footer overhead) per rewritten byte; (3) a strict disjoint greedy knapsack selector enforcing `bytes_rewritten <= wa_budget_bytes` every cycle while skipping well-clustered disjoint tiles; and (4) vectorized 64-bit Morton (`Z`-order) bit-interleaved sorting with atomic `TableSnapshot` swap and SHA-256 canonical data-preservation verification.

## Detailed Technical Architecture

![Write-Amplification-Bounded Lakehouse Compaction via Query Heatmaps and Z-Order Overlap Scoring](diagrams/architecture.svg)

Each ingestion and maintenance cycle operates across four modular stages over immutable `MicroPartition` metadata and row arrays:

1. **Immutable Micro-Partition Store & Tight Zone Maps (`MicroPartition`, `TableSnapshot`):** Every file holds immutable `int64` `row_ids`, `float64` coordinate vectors `coords` of shape `(n, D)`, byte size `size_bytes`, commit `epoch`, and automatically computed tight bounding boxes `[bounds_min, bounds_max]`. Queries filter files via `p.intersects(q_min, q_max)` before scanning constituent rows, returning matched IDs alongside exact `files_scanned` and `bytes_scanned` telemetry. `TableSnapshot.data_digest()` computes a canonical SHA-256 hash over globally sorted `(row_id, coords)` pairs to certify lossless equivalence across all compactions.
2. **Decayed Multi-Dimensional Predicate Heatmap (`QueryHeatmap`):** Every incoming range query `(q_min, q_max)` decays all cells in a `16 x 16` (`256`-cell) grid by `decay = 0.985` (`grid *= decay`) and increments cells intersecting `[q_min, q_max]` by `1.0`. Mapping any file's `[bounds_min, bounds_max]` through `_box_cell_ranges` immediately recovers `box_heat` (total decayed predicate weight landing on that file) and `cell_count` (discretized bounding area) in constant array-slice time without scanning row data.
3. **Multi-Scale Overlap-Heat Leverage Planner (`ZOrderCompactionPlanner`):** For every file `anchor`, `_build_candidates` collects all intersecting partitions, orders them by descending overlapping heat `box_heat(intersection)` and ascending byte size, and generates candidate groups at prefix sizes `{2, 4, 6, 8, max_group_files}` (plus undersized cold fallback batches). `_score_group` computes heatmap-weighted scan cost before compaction (`cost_before`) minus estimated post-Z-order scan cost (`cost_after`, accounting for `m_after = ceil(total_rows / target_rows)` balanced tiles, a `1.25x` Z-tile seam factor, and per-file open overhead equivalent to `60` rows) and divides by `total_bytes` to yield `leverage_per_byte`. `plan_and_compact` iterates candidates in descending `leverage_per_byte` order, selecting disjoint groups that fit strictly within `wa_budget_bytes`.
4. **Vectorized Morton Z-Order Rewriter (`morton_encode_coords`, `execute_zorder_compact`):** Selected groups normalize coordinates onto `[0, 1]^D`, quantize each dimension to 16-bit unsigned integers (`0..65535`), bit-interleave dimensions into exact 32-bit (2D) or 48-bit (3D) Morton keys using vectorized bit-dilation masks, sort rows lexicographically by `(morton_code, row_id)`, slice evenly into `ceil(n_total / target_rows)` micro-partitions, recompute tight zone maps, and atomically swap old partitions for new tiles inside `TableSnapshot`.

## Algorithms, Data Structures & Operating Parameters

### Vectorized Morton Encoding & Overlap-Heat Leverage Equations

Given normalized `16`-bit integer coordinates `(q_0, q_1)` in `[0, 65535]^2`, 2D bit-interleaving maps bit `b` of `q_0` to bit `2*b` and bit `b` of `q_1` to bit `2*b + 1` via four bitwise shift-and-mask rounds (`0x00FF00FF`, `0x0F0F0F0F`, `0x33333333`, `0x55555555`); 3D encoding interleaves `(q_0, q_1, q_2)` across 48 bits analogously. Candidate group scoring evaluates:

```text
open_penalty_bytes = 60.0 * (total_bytes / max(1, total_rows))

cost_before(C) = sum_{p in C} (p.size_bytes + open_penalty_bytes)
                            * (base_cold_weight * cells(p) + sum_{c in cells(p)} H[c])

m_after = max(1, ceil(total_rows / target_rows))
tile_bytes = (total_bytes / m_after) + open_penalty_bytes
avg_tile_cells = clamp(1.25 * cells(Union(C)) / m_after, 1.0, cells(Union(C)))
expected_mult = min(m_after, 1.25)

cost_after(C) = tile_bytes * expected_mult
              * (base_cold_weight * avg_tile_cells + sum_{c in cells(Union(C))} H[c] / m_after)

gain(C)     = max(0.0, cost_before(C) - cost_after(C))
leverage(C) = gain(C) / total_bytes
```

Notice two built-in invariants: (1) when a group `C` consists of already-disjoint well-sized Z-order tiles covering `cells(p)` without overlap, `cost_after >= cost_before` drives `gain(C) = 0` so disjoint files never churn needlessly; (2) when two overlapping groups share identical file sizes and bounding geometry, the group intersecting hotter `H[c]` cells produces proportionally larger `leverage(C)` and wins scarce WA budget first.

### Operating Parameters

| Parameter | Reference Value | Operational Role | Recommended Range |
| --- | --- | --- | --- |
| `grid_res` | `16` per axis (`256` cells in 2D) | Spatial resolution of `QueryHeatmap` | `8` to `32` per axis |
| `decay` | `0.985` per query | Exponential forgetting factor adapting to shifting hot regions | `0.95` to `0.995` |
| `target_rows` / `bytes_per_row` | `600` rows / `64 B` (`~38.4 KB` tile) | Target micro-partition granularity after compaction | Sized to `64 MB–256 MB` in production |
| `max_group_files` | `12` files | Maximum candidate fan-in bounding compaction memory and transaction size | `6` to `24` files |
| `wa_ratio_cap` | `1.5x` ingested bytes/cycle | Hard write-amplification ceiling per maintenance window | `0.5x` to `2.0x` |
| `base_cold_weight` | `1e-3` | Tie-breaker enabling cold small-file consolidation once hot overlaps clear | `1e-4` to `1e-2` |

## Worked Example & Reproducible Benchmarks

The bundled script `code/benchmark.py` runs an 8-cycle streaming lakehouse benchmark (`seed = 20261208`) ingesting `12` overlapping 2D micro-partitions per cycle (`220` to `339` rows each, `96` total ingested files, `26,761` total rows = `1.6334 MB`). Half of ingested partitions span full `x` with random `0.55`-wide `y` bands and half span full `y` with `0.55`-wide `x` bands, modeling unclustered streaming flushes. Each cycle executes `100` multi-dimensional range queries (`800` total, `85%` skewed toward an active hotspot that shifts abruptly from `(0.22, 0.22)` to `(0.78, 0.78)` at cycle `4`) under a `1.5x` WA cap for bounded strategies.

Running `python benchmark.py` locally on Python `3.14.3` (`numpy 2.5.2`) completes all four policies in `1,342.76 ms` total wall-clock time with exact measured results:

| Compaction Policy | Final Files | Ingested (MB) | Rewritten (MB) | Write Amplification | WA Violations | Mean Files Scanned | Mean KB Scanned | Scan Pruning Rate (%) | Pruning % per Rewritten MB | Data Preserved (SHA-256) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `no_compaction` | `96` | `1.6334` | `0.0000` | `0.0000` | `0` | `29.87` | `519.94` | `46.91%` | `0.00` | `True` |
| `size_tiered_binpack` | `48` | `1.6334` | `2.2408` | `1.3719` | `0` | `26.18` | `800.53` | `25.36%` | `11.32` | `True` |
| `eager_full_zorder` | `45` | `1.6334` | `7.3591` | `4.5055` | `0` | `8.97` | `204.59` | `68.33%` | `9.29` | `True` |
| `heatmap_zorder_bounded` | `62` | `1.6334` | `2.1615` | `1.3233` | `0` | `16.12` | `382.22` | `57.49%` | `26.60` | `True` |

Notice the stark failure of naive `size_tiered_binpack`: although it cuts file count in half (`96 -> 48`) within `1.3719x` WA, blind arrival-order concatenation stretches each output file's 2D zone-map bounding box across `[0, 1]^2`, collapsing scan pruning from `46.91%` down to `25.36%` and inflating scanned bytes per query to `800.53 KB` (`+54%` worse than doing nothing). Meanwhile, `eager_full_zorder` reaches `68.33%` pruning by rewriting `7.3591 MB` (`4.5055x` WA), yielding just `9.29` pruning percentage points per rewritten MB. Under the strict `1.5x` WA ceiling (`0` violations, `1.3233x` actual WA = `3.40x` less write traffic than `eager_full_zorder`), `heatmap_zorder_bounded` delivers `57.49%` scan pruning (`+10.58` points above `no_compaction` and `+32.13` points above `size_tiered_binpack`), cuts scanned bytes to `382.22 KB` (`52.2%` below `size_tiered_binpack`), and achieves `26.60` pruning points per rewritten MB—`2.86x` the byte-efficiency of `eager_full_zorder`—with exact SHA-256 data equivalence (`a9407683...`).

## Edge Cases & Failure Modes

1. **Zero-Byte WA Budget or Empty Table Snapshots:** During peak ingestion bursts, operators may set `wa_budget_bytes = 0`, or invoke compaction on tables with `0` or `1` files. `plan_and_compact` returns immediately in `O(1)` time with zero rewrites and zero metadata churn.
2. **Degenerate Zero-Volume Bounding Boxes (`bounds_min == bounds_max`):** Constant-coordinate hot keys collapse bounding-box volume to zero, causing volume-based overlap heuristics to assign zero gain even when dozens of tiny files pile up on the same coordinate. Because `_score_group` models discretized heatmap cell coverage and a `60`-row per-file open penalty, co-located degenerate files receive positive merge leverage and coalesce cleanly into `1` partition.
3. **Abrupt Query Predicate Hotspot Shifts:** A static or cumulative-ever heatmap would continue optimizing an obsolete quadrant after traffic shifts. Decaying the grid by `0.985` per query causes past heat to drop below `22%` within `100` queries and `1%` within `305` queries, redirecting Z-order rewrites to newly hot overlap groups.
4. **Oversized Candidate Groups Stranding Budget (`Budget Fragmentation`):** Emitting only full `12`-file candidate groups strands budget whenever `remaining` falls just below one `12`-file block. Generating multi-scale prefixes (`2, 4, 6, 8, 12` intersecting files) lets the greedy selector pack remaining budget tightly without violating the cap.
5. **Already-Disjoint Properly Sized Z-Order Tiles:** Re-compacting disjoint Z-order partitions wastes I/O for zero pruning gain. Comparing `sum_cell_coverage` and `cost_after` against `cost_before` keeps `gain == 0` for disjoint tiles, suppressing unnecessary background rewrites.

## Verification Summary

All six deterministic unit tests in `code/test_compaction_planner.py` passed locally via `python -B -m unittest discover -s . -p "test_*.py" -v` (`Ran 6 tests in 2.833s`, exit code `0`, `OK`):

- `test_morton_code_exact_bit_interleaving_and_monotonicity`: verifies exact 2D and 3D Morton bit patterns (`(0,0)->0`, `(1,0)->1`, `(0,1)->2`, `(1,1)->3`, `(0b10,0b01)->0b0110`, 3D unit axes `1, 2, 4, 7`) and diagonal monotonicity.
- `test_exact_data_preservation_and_query_equivalence`: verifies identical SHA-256 `data_digest()` and exact `row_id` set equality across `30` random 2D range queries before and after compaction.
- `test_strict_write_amplification_budget_cap`: runs four ingestion/compaction cycles across `0.5x`, `1.0x`, and `1.5x` WA caps and verifies `bytes_rewritten <= wa_budget_bytes` at every single cycle.
- `test_heatmap_prioritizes_hot_cluster_and_adapts_on_shift`: confirms Cluster A (`hot`) compacts first under single-cluster budget while identical Cluster B (`cold`) remains untouched, then verifies Cluster B compacts immediately after shifting query heat to Cluster B.
- `test_edge_cases_empty_zero_budget_degenerate_and_disjoint`: exercises empty snapshots, zero-byte budgets, degenerate constant-point bounding boxes (`2 -> 1` file merge), and already-disjoint partitions (`0` unnecessary rewrites).
- `test_benchmark_pruning_and_wa_dominance`: verifies bit-identical determinism of `run_benchmark(seed=20261208)`, `data_preserved == True` across all four policies, zero WA violations, strictly higher pruning rate and fewer scanned KB than both `no_compaction` and `size_tiered_binpack`, and `< 0.5x` the write amplification of `eager_full_zorder`.

## License & AI-Assistance Disclosure

- **Disclosure Text and Diagrams (`disclosure.md`, `disclosure.pdf`, `diagrams/*.svg`):** Dedicated to the public domain under **CC0-1.0** (Creative Commons Zero 1.0 Universal; see repository `LICENSE-DISCLOSURES`).
- **Reference Implementation and Tests (`code/*.py`):** Licensed under **Apache-2.0** (Apache License, Version 2.0, including its Section 3 explicit patent license grant; see repository `LICENSE`).
- **AI-Assistance Disclosure:** This defensive prior-art specification, SVG architecture diagram, Python/NumPy reference implementation, 8-cycle lakehouse benchmark, and deterministic unit test suite were drafted and machine-verified with AI assistance (`Gemini 4`) under the Open Prior Art Archive (`ambientchiefbridge-cmd`). All code, benchmarks, and unit tests ran locally on synthetic workloads prior to publication, and the final disclosure bundle is bound to an independent RFC 3161 cryptographic timestamp (`timestamp.tsr`).
