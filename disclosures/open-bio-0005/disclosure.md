# Dead-Volume-Minimizing Open Liquid-Handling Plate Scheduler with Tip-Reuse Contamination Graph Constraints

**Disclosure ID:** `open-bio-0005`  
**Domain Track:** `open-bio`  
**CPC Classifications:** `G16B 45/00`, `B01L 3/02`, `G05B 19/418`

## Problem Statement & Closest Prior Art

Benchtop open-source automated pipetting robots execute microplate calibration curves, combinatorial buffer titrations, and screening transfers across `96`-well and `384`-well formats. When a user supplies an ungrouped CSV or JSON transfer table and executes instructions sequentially in input row order, two distinct consumables inefficiencies compound quickly:

1. **Unbounded Plastic Tip Consumption Under Naive and Greedy Grouping:** Picking a fresh disposable filter tip for every single transfer wastes hundreds of sterile tips on one calibration plate (`288` or `416` tips), driving hardware stoppages to swap tip racks mid-protocol and generating unnecessary single-use laboratory waste.
2. **Compounded Multi-Aspiration Dead-Volume Reagent Loss:** Simply grouping transfers by reagent onto one reused tip saves tips yet still loses massive reagent volume if the scheduler performs separate individual aspirations (`volume_i + dead_vol_ul` cushion) for every destination well. Each standalone aspiration requires a trailing blow-out cushion (`10–25 uL`) inside the tip cone to maintain volumetric precision, wasting more reagent in blowout residue across `48–96` wells than is dispensed into wells. Worse, naive cross-reagent tip reuse risks invisible backflow or source-stock dilution whenever tips contact wetted assay wells or step backwards down dilution gradients.

Published laboratory automation literature examines multi-axis imaging-integrated hardware platforms, protein condensation protocols, depth-filter mAb purification mimics, experimental data provenance chains, and automated nanoscale chemistry without specifying an exact combination of transitive-ancestor-guarded directed contamination graph constraints, air-dispense vs wet-contact partition ordering, First-Fit Decreasing (FFD) multi-dispense dead-volume pooling, Kuhn bipartite-matching minimum DAG path-cover tip chaining, and an independent replay invariant checker in open standard-library Python. *An integrated platform for liquid handling and cell imaging in life science applications* (EuropePMC, 2025, https://doi.org/10.1038/s41467-025-66269-8) presents a physical five-axis robot uniting pipetting and microscopy rather than a formal DAG path-cover and FFD multi-dispense scheduler with independent invariant verification. *Small-angle X-ray scattering experiments of monodisperse intrinsically disordered protein samples close to the solubility limit* (EuropePMC, 2021, https://doi.org/10.1016/bs.mie.2020.07.002) describes biomolecular sample preparation outside algorithmic tip-reuse scheduling. *Automation of an integrated micro-scale platform for monoclonal antibody process development by incorporation of a depth filter mimic* (EuropePMC, 2026, https://doi.org/10.1002/btpr.70077) addresses robotic filtration chromatography workflow integration rather than multi-dispense cushion pooling across directed reagent ladders. *Full-process optimization of high-throughput experimental data quality* (EuropePMC, 2026, https://doi.org/10.1039/d6sc06731j) studies experiment metadata traceability pipelines rather than dead-volume combinatorial optimization. *Nanoscale Direct-to-Biology Optimization of Cdk2 Inhibitors* (EuropePMC, 2026, https://doi.org/10.1021/acs.jmedchem.5c03614) investigates acoustic and miniaturized synthesis assays rather than contamination-graph-constrained tip-sharing schedulers for air-displacement pipettes.

This disclosure specifies and verifies `ContaminationGraph`, `schedule_dag_pooled`, baseline comparators `schedule_naive_row_order` and `schedule_reagent_grouped_unpooled`, and independent instruction auditor `verify_plan_invariants`, achieving exact mass balance, zero contamination violations, `82%–86%` dead-volume reagent savings, and `91%–99%` plastic tip savings across representative microplate layouts.

## Detailed Technical Architecture

![Dead-Volume-Minimizing Plate Scheduler Architecture](diagrams/architecture.svg)

Scheduling and verification execute sequentially across four decoupled stages operating purely on abstract well/reagent transfer graphs:

1. **Directed Contamination Model & Protected Sources (`ContaminationGraph`):** Liquid compatibility follows a strict default-deny directed graph over reagent names (`u -> v` in `allowed_edges` permits a tip holding trace residue of `u` to subsequently touch or aspirate `v`), augmented with `protected_sources` (master reservoirs such as `"water"` or `"tris_buffer"` that block any tip carrying prior foreign history even if downstream dilutions exist) and optional `forbid_same_reagent_reuse`. Helper `ContaminationGraph.from_ladders(...)` constructs safe transitive closures along ordered concentration ladders (`water -> pbs_buffer -> calibrant_1 -> calibrant_2 -> calibrant_3`) without blending separate branches.
2. **Oversized Splitting & Air/Contact Partitioning (`_split_oversized`):** Every requested `TransferSpec` exceeding single-stroke usable tip capacity `usable_cap = tip_capacity_ul - dead_vol_ul` is deterministically split into valid strokes `<= usable_cap`. Remaining strokes partition strictly into non-contact blowout dispenses (`contact_dispense = False`) scheduled first and wet immersion dispenses (`contact_dispense = True`) isolated last onto dedicated single-use tips. Ordering clean multi-dispenses ahead of wet-well immersions guarantees tips serving source reservoirs never pick up pooled well mixtures.
3. **FFD Dead-Volume Pooling & Exact DAG Tip Path Cover (`schedule_dag_pooled`):** Within each clean reagent ordered by Kahn topological rank `ranks[r]`, transfers sort deterministically by `(-volume_ul, dest_well, transfer_id)` and pack into multi-dispense pools via First-Fit Decreasing (FFD) up to `usable_cap`. Instead of charging `dead_vol_ul` per transfer, each pooled batch performs one `ASPIRATE(sum(batch) + dead_vol_ul)` followed by sequential `DISPENSE` commands. Next, Stage B constructs a DAG across sorted clean pools adding edge `pool_i -> pool_j` whenever `(i < j)` passes `forbid_same_reagent_reuse`, `protected_sources`, and full transitive ancestor closure `all(a == reg_j or (a, reg_j) in allowed_edges for a in reagent_ancestors[reg_i])`. Exact Kuhn maximum bipartite matching (`_kuhn_min_path_cover`) collapses pools into the minimum number of physical plastic tip chains, emitting explicit `BLOWOUT_WASTE` resets between consecutive pools on a shared tip.
4. **Independent Replay Audit Gate (`verify_plan_invariants`):** Before any command sequence is accepted, a stateless interpreter replays every `PICK_TIP`, `ASPIRATE`, `DISPENSE`, `BLOWOUT_WASTE`, and `DROP_TIP` command step-by-step against the input transfer table, independently auditing cumulative tip exposure set `history`, source/well compatibility, cushion floor `tip_vol >= dead_vol_ul`, tip capacity bounds, tip retirement completeness, and exact `(well, reagent)` volume conservation within `1e-6 uL`.

## Algorithms, Data Structures & Operating Parameters

### Minimum Path Cover via Kuhn Bipartite Matching Under Transitive Safety

Because pooled clean batches are ordered first by deterministic Kahn topological depth `(ranks[reg], pool_idx)` over compatible transitions (`u -> v`), every feasible reuse transition moves strictly forward (`i < j`), guaranteeing an acyclic DAG over vertices `V = {0 .. M - 1}`. By Dilworth and König-Hall's theorem on DAGs, a matching of size `K` in the derived bipartite graph `V_out x V_in` yields a partition of all `M` pools into `M - K` vertex-disjoint directed paths—which equals the exact minimum number of disposable tips:

```text
Reagent ancestor closure:
  for r sorted by topological rank:
      Anc[r] = {r} union Union_{p : (p, r) in allowed_edges} Anc[p]

Pool DAG edge rule (i < j):
  permit edge (i -> j) iff:
    (reg_i == reg_j and reg_i not in forbid_same_reagent_reuse)
    OR (ranks[reg_i] < ranks[reg_j]
        and reg_j not in protected_sources
        and all(a == reg_j or (a, reg_j) in allowed_edges for a in Anc[reg_i]))

Exact tip count = |chains| = M - size(Kuhn_Max_Bipartite_Matching(V, E))
```

Precomputing `Anc[reg_i]` closes an otherwise subtle multi-hop safety gap: even if `(u -> v)` and `(v -> w)` are individually declared edges, a three-step chain `u -> v -> w` would violate strict pairwise compatibility unless `(u -> w)` also holds. Checking `Anc[reg_i]` prevents hidden indirect leakage across branching ladders.

### Wet-Well Contact Immersion Rule vs Air Dispense

In `verify_plan_invariants`, liquid-contact contamination tracking separates two physical regimes:

```text
On DISPENSE(tip, reagent=r, well=w, vol, contact):
  require tip_vol - vol >= dead_vol_ul - 1e-6
  if contact and well_contents[w] non-empty:
      foreign = tip.history - {r}
      require for every h in foreign:
          h in well_contents[w] or all((h, existing) in allowed_edges for existing in well_contents[w])
      tip.history = tip.history union keys(well_contents[w])
```

When a dedicated single-reagent tip holds `history == {r}`, `foreign` is empty so dipping into intended assay wells adds zero foreign contamination—yet `tip.history` immediately absorbs all contents of well `w`. Any later attempt to re-aspirate clean `r` or reuse that tip in another well triggers a deterministic `contamination violation`.

| Operating Parameter | Reference Default | Constraint / Physical Role |
| --- | --- | --- |
| `tip_capacity_ul` | `200.0` uL | Nominal disposable pipette tip maximum aspirate volume |
| `dead_vol_ul` | `15.0` uL | Trailing precision cushion retained after final pooled dispense |
| `usable_cap` | `185.0` uL | `tip_capacity_ul - dead_vol_ul`; governs oversized splitting & FFD bins |
| `volume_tolerance_ul` | `1e-6` uL | Maximum allowed `(well, reagent)` mass-balance discrepancy |

## Worked Example & Reproducible Benchmarks

### Worked Example (`pbs_buffer -> calibrant_1 -> calibrant_2 -> calibrant_3`)

Suppose a calibration protocol requests `16` clean dispenses of `pbs_buffer` (`20 uL` each, total `320 uL`) plus `40 uL` each of `calibrant_1`, `calibrant_2`, and `calibrant_3` along an ascending concentration ladder under `tip_capacity_ul = 200 uL` and `dead_vol_ul = 15 uL` (`usable_cap = 185 uL`):

1. **Row-Order Baseline (`schedule_naive_row_order`):** Executes `19` fresh tips and `19` individual aspirations (`35 uL` or `55 uL` each), discarding `19 * 15 = 285 uL` dead-volume reagent.
2. **Reagent-Grouped Baseline (`schedule_reagent_grouped_unpooled`):** Drops tip count to `4` tips (`1` per reagent) via intra-reagent blowout reuse, yet still executes `19` separate aspirations wasting exact `285 uL` reagent cushion (`0%` reagent savings).
3. **Proposed (`schedule_dag_pooled`):** FFD packs `16 * 20 uL = 320 uL` of `pbs_buffer` cleanly into **`2` multi-dispense pools** (`9 * 20 = 180 uL` + `7 * 20 = 140 uL`), reducing `pbs_buffer` aspirations from `16` down to `2` (`30 uL` wasted instead of `240 uL`). Next, Kuhn matching links all five pools `(pbs_0 -> pbs_1 -> cal1 -> cal2 -> cal3)` into **`1` single contamination-safe DAG tip chain** (confirmed explicitly by `test_dag_bipartite_chaining_reduces_tip_count_safely` where four ladder pools execute on `tips_used = 1` with `0` violations).

### Measured Benchmark Comparison (`benchmark.py`, 96-Well & 384-Well Assays)

Running `python -B disclosures/open-bio-0005/code/benchmark.py` audits all three schedulers against `verify_plan_invariants` (`0` violations across every scenario):

| Benchmark Scenario | Scheduler | Invariant Violations | Tips Used (vs Naive) | Aspirations | Dead-Volume Wasted (vs Naive) | Total Dispensed | Schedule Time |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `96well_calibration` (`288` xfers) | `naive_row_order` | `0` | `288` (`0.0%`) | `288` | `4,320.0 uL` (`0.0%`) | `6,900.0 uL` | `0.50 ms` |
| `96well_calibration` (`288` xfers) | `grouped_unpooled` | `0` | `6` (`-97.92%`) | `288` | `4,320.0 uL` (`0.0%`) | `6,900.0 uL` | `0.37 ms` |
| `96well_calibration` (`288` xfers) | **`proposed_dag_pooled`** | **`0`** | **`3` (`-98.96%`)** | **`42`** | **`630.0 uL` (`-85.42%`)** | `6,900.0 uL` | `0.56 ms` |
| `384well_mixed_screen` (`416` xfers) | `naive_row_order` | `0` | `416` (`0.0%`) | `416` | `6,240.0 uL` (`0.0%`) | `7,422.0 uL` | `0.64 ms` |
| `384well_mixed_screen` (`416` xfers) | `grouped_unpooled` | `0` | `39` (`-90.63%`) | `416` | `6,240.0 uL` (`0.0%`) | `7,422.0 uL` | `0.56 ms` |
| `384well_mixed_screen` (`416` xfers) | **`proposed_dag_pooled`** | **`0`** | **`34` (`-91.83%`)** | **`74`** | **`1,110.0 uL` (`-82.21%`)** | `7,422.0 uL` | `0.68 ms` |

### Dead-Volume Cushion Sensitivity Sweep (`96well_calibration`, `tip_capacity = 200 uL`)

| Trailing Dead Cushion | Naive Tips / Waste | Grouped Unpooled Tips / Waste | Proposed DAG Pooled Tips / Waste (Savings) |
| --- | --- | --- | --- |
| `10.0 uL` | `288` tips / `2,880 uL` | `6` tips / `2,880 uL` | **`3` tips / `390 uL` (`-86.46%`)** |
| `15.0 uL` | `288` tips / `4,320 uL` | `6` tips / `4,320 uL` | **`3` tips / `630 uL` (`-85.42%`)** |
| `25.0 uL` | `288` tips / `7,200 uL` | `6` tips / `7,200 uL` | **`3` tips / `1,100 uL` (`-84.72%`)** |

Reagent savings hold robustly from `-84.72%` to `-86.46%` even when cushion drops or climbs across pipette tip geometries, while computing the complete optimal schedule in under `0.7 ms`.

## Edge Cases & Failure Modes

1. **Protected Stock Sources Amid Ascending Ladders:** Even when `(water -> pbs_buffer)` allows a wet `water` tip to switch safely into `pbs_buffer` aliquots, marking `"water"` in `protected_sources` forbids any downstream reagent (`calibrant_1`) or soiled tip from re-entering `"water"` stock, even if reverse reuse rules are relaxed elsewhere.
2. **Oversized Transfers Exceeding Pipette Usable Stroke:** A requested volume (such as `430 uL` into a `200 uL` tip with `15 uL` cushion, usable `185 uL`) cannot fit inside a single pool bin. Pre-splitting in `_split_oversized` decomposes it into `[185, 185, 60]` strokes before FFD packing while `verify_plan_invariants` confirms exact total mass balance (`430.0000 uL`).
3. **Wet Contact Dispense Followed by Clean Source Access:** If well `D01` already contains `dye_blue` and receives a `contact_dispense=True` transfer of `water`, touching `D01` contaminates that tip's history with `dye_blue`. Executing clean dispenses first and isolating every `contact_dispense=True` transfer onto its own trailing tip guarantees zero contaminated reservoir re-entry.
4. **Cushion Violation in Pooled Blowout Dispensing:** Stopping multi-dispense pooling strictly at `sum(batch) <= tip_capacity_ul - dead_vol_ul` guarantees `tip_vol >= dead_vol_ul` after the final transfer of every batch, preventing air aspiration bubbles on the last destination well.
5. **Cycles in User-Supplied Allowed Edges:** If an external assay definition mistakenly includes bidirectional compatibility `(A -> B)` and `(B -> A)`, strict edge orientation `ranks[reg_i] < ranks[reg_j]` (with alphabetical fallback) and pool index ordering `(i < j)` keep the Kuhn matching graph strictly acyclic, preventing infinite tip loops while allowing zero-cycle optimization.

## Verification Summary

All graph invariants, contamination rejections, dead-volume pooling reductions, bipartite path-cover optimality, oversized splitting, wet-well isolation, and schedule determinism passed local testing on Python `3.12`:

- `python -B -m unittest discover -s disclosures/open-bio-0005/code -v`: **`Ran 7 tests in 0.001s — OK`**, confirming zero contamination across 96-well plates, negative detection of reverse ladder dilution (`calibrant_3 -> calibrant_1`), lower dead-volume waste than row-order execution, optimal single-tip ladder cover (`tips_used = 1` over 4 sequential reagents), exact `430.0 uL` split conservation, rejection of wet-well source re-entry, and identical deterministic schedules across repeated calls.
- `python -B disclosures/open-bio-0005/code/benchmark.py`: verified `0` invariant violations across all 96-well, 384-well, and dead-cushion sweep runs reported in Section 4.
- `tools/safety_and_redact.py`: confirmed zero confidentiality, clinical/PHI, or dual-use findings (`[]`).
- `tools/desk.py render`, `tools/desk.py timestamp` (RFC 3161 TSA via `https://freetsa.org/tsr`), `tools/desk.py manifest`, and `tools/desk.py check` verify multi-page PDF structure, canonical payload SHA-256 binding, and full bundle integrity prior to merge.

## License & AI-Assistance Disclosure

- **Technical Specification and Diagram (`disclosure.md`, `diagrams/architecture.svg`):** Dedicated to the public domain under **CC0 1.0 Universal (`CC0-1.0`)**.
- **Reference Implementation, Benchmark, and Unit Tests (`code/*.py`):** Licensed under the **Apache License, Version 2.0 (`Apache-2.0`)**, including its express patent grant.
- **AI-Assistance Disclosure:** Drafted, implemented, and verified with assistance from **Gemini 4** (`gemini-4-neon`), with all graph algorithms, invariant verifier tests, benchmark waste calculations, and verification checks verified deterministically against the committed files.
