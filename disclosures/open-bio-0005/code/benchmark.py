# Copyright 2026 Open Prior Art Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Reproducible microplate scheduling benchmark for open-bio-0005.

Evaluates schedule_naive_row_order, schedule_reagent_grouped_unpooled, and
schedule_dag_pooled across serial dilution, combinatorial screening, and
384-well mixed assay protocols, verifying zero contamination violations via
verify_plan_invariants on every generated command stream.
"""
from __future__ import annotations

import random
import time

from plate_scheduler import (
    ContaminationGraph,
    TransferSpec,
    schedule_dag_pooled,
    schedule_naive_row_order,
    schedule_reagent_grouped_unpooled,
    verify_plan_invariants,
)


def _well_name_96(idx: int) -> str:
    return f"{chr(ord('A') + idx // 12)}{(idx % 12) + 1:02d}"


def _well_name_384(idx: int) -> str:
    return f"{chr(ord('A') + idx // 24)}{(idx % 24) + 1:02d}"


def build_serial_calibration_96well(seed: int = 20261218) -> tuple[list[TransferSpec], ContaminationGraph]:
    """96-well assay: diluent buffer + 4-level calibrant ladder + 2 isolated dyes."""
    rng = random.Random(seed)
    ladder = ["water", "pbs_buffer", "calibrant_1", "calibrant_2", "calibrant_3"]
    graph = ContaminationGraph.from_ladders(
        ladders=[ladder, ["pbs_buffer", "wash_tween"]],
        protected_sources={"water"},
    )
    transfers: list[TransferSpec] = []
    # Mix transfers across rows (realistic ungrouped cherry-picking plate definition)
    for w_idx in range(96):
        well = _well_name_96(w_idx)
        transfers.append(TransferSpec(f"t-buf-{w_idx}", "pbs_buffer", well, float(rng.choice([25, 35, 45]))))
        cal_reg = ladder[2 + (w_idx % 3)]
        transfers.append(TransferSpec(f"t-cal-{w_idx}", cal_reg, well, float(rng.choice([15, 20, 30]))))
        dye = "dye_blue" if (w_idx // 12) % 2 == 0 else "dye_yellow"
        transfers.append(TransferSpec(f"t-dye-{w_idx}", dye, well, float(rng.choice([10, 15, 20]))))
    # Shuffle row-wise into mixed CSV order
    rng.shuffle(transfers)
    return transfers, graph


def build_384well_screening_plate(seed: int = 20261219) -> tuple[list[TransferSpec], ContaminationGraph]:
    """384-well microplate: two compatible gradients + 32 late wet-contact mix steps."""
    rng = random.Random(seed)
    graph = ContaminationGraph.from_ladders(
        ladders=[
            ["water", "pbs_buffer", "substrate_a", "calibrant_1", "calibrant_2"],
            ["tris_buffer", "reagent_b", "calibrant_3"],
        ],
        protected_sources={"water", "tris_buffer"},
    )
    transfers: list[TransferSpec] = []
    reagents_clean = ["water", "pbs_buffer", "substrate_a", "calibrant_1", "calibrant_2", "tris_buffer", "reagent_b"]
    for w_idx in range(192):
        well = _well_name_384(w_idx)
        r1 = reagents_clean[w_idx % 5]
        r2 = reagents_clean[5 + (w_idx % 2)]
        transfers.append(TransferSpec(f"m1-{w_idx}", r1, well, float(rng.choice([12, 18, 25, 30]))))
        transfers.append(TransferSpec(f"m2-{w_idx}", r2, well, float(rng.choice([10, 15, 20]))))
    for w_idx in range(32):
        well = _well_name_384(w_idx)
        transfers.append(TransferSpec(f"wet-{w_idx}", "calibrant_3", well, 12.0, contact_dispense=True))
    rng.shuffle(transfers)
    return transfers, graph


def run_benchmark() -> None:
    scenarios = [
        ("96well_calibration (288 xfers, 200uL/15uL)", *build_serial_calibration_96well(), 200.0, 15.0),
        ("384well_mixed_screen (416 xfers, 200uL/15uL)", *build_384well_screening_plate(), 200.0, 15.0),
    ]
    for label, transfers, graph, cap_ul, dead_ul in scenarios:
        print(f"Scenario: {label}")
        scheds = [
            ("naive_row_order", schedule_naive_row_order),
            ("grouped_unpooled", schedule_reagent_grouped_unpooled),
            ("proposed_dag_pooled", schedule_dag_pooled),
        ]
        results = {}
        for name, fn in scheds:
            t0 = time.perf_counter()
            cmds = fn(transfers, graph, tip_capacity_ul=cap_ul, dead_vol_ul=dead_ul)
            ms = (time.perf_counter() - t0) * 1000.0
            ver = verify_plan_invariants(transfers, cmds, graph, tip_capacity_ul=cap_ul, dead_vol_ul=dead_ul)
            assert ver.ok, f"Invariant failure in {name}: {ver.violations}"
            results[name] = (ver, ms)
            print(
                f"  {name:20s} | viol=0 | tips={ver.tips_used:3d} | asp={ver.aspirations_count:3d} | "
                f"dead_waste={ver.dead_volume_wasted_ul:7.1f} uL | disp={ver.total_dispensed_ul:7.1f} uL | {ms:.2f} ms"
            )
        n_v = results["naive_row_order"][0]
        p_v = results["proposed_dag_pooled"][0]
        tip_save = (1.0 - p_v.tips_used / n_v.tips_used) * 100.0
        dead_save = (1.0 - p_v.dead_volume_wasted_ul / n_v.dead_volume_wasted_ul) * 100.0
        print(f"  -> Reductions vs naive: tips -{tip_save:.2f}%, dead-volume reagent waste -{dead_save:.2f}%")

    print("Dead-volume cushion sweep on 96-well assay (tip_capacity=200 uL):")
    t_96, g_96 = build_serial_calibration_96well()
    for dv in (10.0, 15.0, 25.0):
        nv = verify_plan_invariants(t_96, schedule_naive_row_order(t_96, g_96, 200.0, dv), g_96, 200.0, dv)
        gv = verify_plan_invariants(t_96, schedule_reagent_grouped_unpooled(t_96, g_96, 200.0, dv), g_96, 200.0, dv)
        pv = verify_plan_invariants(t_96, schedule_dag_pooled(t_96, g_96, 200.0, dv), g_96, 200.0, dv)
        assert nv.ok and gv.ok and pv.ok
        print(
            f"  dead_vol={dv:4.1f} uL | naive=({nv.tips_used} tips, {nv.dead_volume_wasted_ul:.0f} uL) | "
            f"grouped=({gv.tips_used} tips, {gv.dead_volume_wasted_ul:.0f} uL) | "
            f"dag_pooled=({pv.tips_used} tips, {pv.dead_volume_wasted_ul:.0f} uL)"
        )


if __name__ == "__main__":
    run_benchmark()
