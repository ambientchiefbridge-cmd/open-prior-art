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
"""Deterministic unit tests for open-bio-0005 liquid-handling plate scheduler."""
from __future__ import annotations

import unittest

from plate_scheduler import (
    ContaminationGraph,
    LiquidCommand,
    TransferSpec,
    schedule_dag_pooled,
    schedule_naive_row_order,
    verify_plan_invariants,
)


class TestPlateScheduler(unittest.TestCase):
    def setUp(self) -> None:
        self.graph = ContaminationGraph.from_ladders(
            ladders=[["water", "pbs_buffer", "calibrant_1", "calibrant_2", "calibrant_3"]],
            protected_sources={"water"},
        )

    def test_zero_contamination_invariant_on_mixed_96well_plate(self) -> None:
        transfers = []
        ladder = ["water", "pbs_buffer", "calibrant_1", "calibrant_2", "calibrant_3"]
        for i in range(48):
            well = f"{chr(ord('A') + i // 12)}{(i % 12) + 1:02d}"
            reg = ladder[i % len(ladder)]
            transfers.append(TransferSpec(f"x-{i}", reg, well, 25.0))
        transfers.append(TransferSpec("d-1", "dye_blue", "A01", 20.0))
        transfers.append(TransferSpec("d-2", "dye_yellow", "B01", 20.0))
        cmds = schedule_dag_pooled(transfers, self.graph, tip_capacity_ul=200.0, dead_vol_ul=15.0)
        res = verify_plan_invariants(transfers, cmds, self.graph, tip_capacity_ul=200.0, dead_vol_ul=15.0)
        self.assertTrue(res.ok, res.violations)

    def test_verifier_rejects_forbidden_cross_contamination_and_backflow(self) -> None:
        transfers = [
            TransferSpec("t1", "calibrant_3", "A01", 20.0),
            TransferSpec("t2", "calibrant_1", "A02", 20.0),
        ]
        # Reusing calibrant_3 tip backwards into calibrant_1 violates directed dilution ladder
        bad_cmds = [
            LiquidCommand("PICK_TIP", "tip-bad"),
            LiquidCommand("ASPIRATE", "tip-bad", reagent="calibrant_3", volume_ul=35.0),
            LiquidCommand("DISPENSE", "tip-bad", reagent="calibrant_3", well="A01", volume_ul=20.0),
            LiquidCommand("BLOWOUT_WASTE", "tip-bad"),
            LiquidCommand("ASPIRATE", "tip-bad", reagent="calibrant_1", volume_ul=35.0),
            LiquidCommand("DISPENSE", "tip-bad", reagent="calibrant_1", well="A02", volume_ul=20.0),
            LiquidCommand("DROP_TIP", "tip-bad"),
        ]
        res = verify_plan_invariants(transfers, bad_cmds, self.graph)
        self.assertFalse(res.ok)
        self.assertTrue(any("contamination violation" in v for v in res.violations))

    def test_dead_volume_pooling_respects_capacity_and_reduces_waste(self) -> None:
        transfers = [TransferSpec(f"p-{i}", "pbs_buffer", f"A{i + 1:02d}", 20.0) for i in range(16)]
        naive_cmds = schedule_naive_row_order(transfers, self.graph, tip_capacity_ul=200.0, dead_vol_ul=15.0)
        pooled_cmds = schedule_dag_pooled(transfers, self.graph, tip_capacity_ul=200.0, dead_vol_ul=15.0)
        nv = verify_plan_invariants(transfers, naive_cmds, self.graph, 200.0, 15.0)
        pv = verify_plan_invariants(transfers, pooled_cmds, self.graph, 200.0, 15.0)
        self.assertTrue(pv.ok, pv.violations)
        self.assertLess(pv.dead_volume_wasted_ul, nv.dead_volume_wasted_ul)
        self.assertLess(pv.aspirations_count, nv.aspirations_count)

    def test_dag_bipartite_chaining_reduces_tip_count_safely(self) -> None:
        # One transfer each along compatible gradient chain pbs_buffer -> cal1 -> cal2 -> cal3
        chain_regs = ["pbs_buffer", "calibrant_1", "calibrant_2", "calibrant_3"]
        transfers = [TransferSpec(f"c-{i}", r, f"B{i + 1:02d}", 40.0) for i, r in enumerate(chain_regs)]
        cmds = schedule_dag_pooled(transfers, self.graph, tip_capacity_ul=200.0, dead_vol_ul=15.0)
        ver = verify_plan_invariants(transfers, cmds, self.graph, 200.0, 15.0)
        self.assertTrue(ver.ok, ver.violations)
        # All 4 ladder pools share a single compatible tip chain -> tips_used == 1!
        self.assertEqual(ver.tips_used, 1)

    def test_exact_volume_conservation_for_split_oversized_transfer(self) -> None:
        transfers = [TransferSpec("big", "water", "C01", 430.0)]  # exceeds usable 185 uL
        cmds = schedule_dag_pooled(transfers, self.graph, tip_capacity_ul=200.0, dead_vol_ul=15.0)
        ver = verify_plan_invariants(transfers, cmds, self.graph, 200.0, 15.0)
        self.assertTrue(ver.ok, ver.violations)
        self.assertAlmostEqual(ver.total_dispensed_ul, 430.0, places=6)

    def test_wet_destination_well_blocks_unsafe_source_reentry(self) -> None:
        # Tip touching well containing dye_blue cannot subsequently aspirate from sterile water
        transfers = [
            TransferSpec("w1", "dye_blue", "D01", 20.0),
            TransferSpec("w2", "water", "D01", 20.0, contact_dispense=True),
            TransferSpec("w3", "water", "D02", 20.0),
        ]
        # Valid schedule uses isolated tip for contact dispense and checks clean
        cmds = schedule_dag_pooled(transfers, self.graph, tip_capacity_ul=200.0, dead_vol_ul=15.0)
        ver_ok = verify_plan_invariants(transfers, cmds, self.graph, 200.0, 15.0)
        self.assertTrue(ver_ok.ok, ver_ok.violations)

        # Negative test: wet contact into existing dye_blue well using same tip
        tr_wet = [
            TransferSpec("init", "dye_blue", "D01", 20.0),
            TransferSpec("wet", "water", "D01", 20.0, contact_dispense=True),
            TransferSpec("clean", "water", "D02", 20.0),
        ]
        cmds_bad_wet = [
            LiquidCommand("PICK_TIP", "t-d"),
            LiquidCommand("ASPIRATE", "t-d", reagent="dye_blue", volume_ul=35.0),
            LiquidCommand("DISPENSE", "t-d", reagent="dye_blue", well="D01", volume_ul=20.0),
            LiquidCommand("DROP_TIP", "t-d"),
            LiquidCommand("PICK_TIP", "t-w"),
            LiquidCommand("ASPIRATE", "t-w", reagent="water", volume_ul=35.0),
            LiquidCommand("DISPENSE", "t-w", reagent="water", well="D01", volume_ul=20.0, contact_dispense=True),
            LiquidCommand("BLOWOUT_WASTE", "t-w"),
            LiquidCommand("ASPIRATE", "t-w", reagent="water", volume_ul=35.0),
            LiquidCommand("DISPENSE", "t-w", reagent="water", well="D02", volume_ul=20.0),
            LiquidCommand("DROP_TIP", "t-w"),
        ]
        ver_bad = verify_plan_invariants(tr_wet, cmds_bad_wet, self.graph)
        self.assertFalse(ver_bad.ok)
        self.assertTrue(len(ver_bad.violations) >= 1)

    def test_deterministic_schedule_reproducibility(self) -> None:
        transfers = [
            TransferSpec(f"r-{i}", ["pbs_buffer", "calibrant_1", "calibrant_2", "dye_blue"][i % 4], f"E{(i % 12) + 1:02d}", 15.0 + (i % 5) * 5.0)
            for i in range(24)
        ]
        c1 = schedule_dag_pooled(transfers, self.graph)
        c2 = schedule_dag_pooled(transfers, self.graph)
        self.assertEqual(c1, c2)


if __name__ == "__main__":
    unittest.main()
