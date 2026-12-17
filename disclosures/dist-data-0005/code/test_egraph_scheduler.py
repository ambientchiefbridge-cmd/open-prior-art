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
"""Deterministic unit tests for dist-data-0005 profile-guided e-graph scheduler."""
from __future__ import annotations

import unittest

from egraph_scheduler import (
    EGraph,
    ENode,
    NaiveRoundRobinScheduler,
    ProfileGuidedScheduler,
    add,
    const,
    eval_expr,
    matmul,
    mul,
    pred,
    relu,
    rel_filter,
    rel_project,
    scan,
    var,
)


class TestEGraphScheduler(unittest.TestCase):
    def test_egraph_union_find_and_congruence_closure(self) -> None:
        eg = EGraph()
        x = eg.add_expr(var("x"))
        z = eg.add_expr(const(0))
        x_plus_0 = eg.add_enode(ENode("add", (x, z)))
        mul1 = eg.add_enode(ENode("mul", (x, eg.add_expr(var("y")))))
        mul2 = eg.add_enode(ENode("mul", (x_plus_0, eg.find(eg.add_expr(var("y"))))))
        self.assertNotEqual(eg.find(mul1), eg.find(mul2))
        eg.union(x_plus_0, x)
        eg.rebuild()
        # Congruence closure automatically merges mul(x, y) and mul(x+0, y)
        self.assertEqual(eg.find(mul1), eg.find(mul2))

    def test_tensor_arithmetic_algebraic_equivalence(self) -> None:
        expr = add(
            mul(var("u"), relu(add(matmul(var("W"), add(var("x"), var("y"))), var("b")))),
            mul(var("v"), relu(add(matmul(var("W"), add(var("x"), var("y"))), var("b")))),
        )
        res = ProfileGuidedScheduler(max_enodes=100, max_rule_apps=120).run(expr)
        self.assertLess(res.best_cost, res.initial_cost)
        self.assertIn("fused_matmul_bias_relu", res.extracted_expr.pretty())
        for step in range(20):
            env = {
                "u": 0.25 * (step - 5),
                "v": -0.5 + 0.1 * step,
                "W": 1.2 - 0.15 * step,
                "x": 0.3 * step,
                "y": -0.4 * step,
                "b": 0.1 * (step % 4) - 0.2,
            }
            orig_val = float(eval_expr(expr, env))
            fused_val = float(eval_expr(res.extracted_expr, env))
            self.assertAlmostEqual(orig_val, fused_val, places=9)

    def test_sql_filter_project_fusion_equivalence(self) -> None:
        q = rel_project(
            rel_filter(rel_filter(scan("events"), pred("status == 200")), pred("latency_ms <= 50")),
            "req_id,latency_ms",
        )
        res = ProfileGuidedScheduler(max_enodes=60, max_rule_apps=60).run(q)
        self.assertEqual(res.extracted_expr.op, "fused_filter_project")
        self.assertEqual(res.extracted_expr.args[1].op, "and_pred")
        self.assertLess(res.best_cost, res.initial_cost)

        env = {
            "events": [
                {"req_id": 1, "status": 200, "latency_ms": 22, "zone": "us-east"},
                {"req_id": 2, "status": 500, "latency_ms": 10, "zone": "us-east"},
                {"req_id": 3, "status": 200, "latency_ms": 95, "zone": "eu-west"},
                {"req_id": 4, "status": 200, "latency_ms": 50, "zone": "us-west"},
            ]
        }
        self.assertEqual(eval_expr(q, env), eval_expr(res.extracted_expr, env))

    def test_strict_budget_cap_enforcement_on_associative_chain(self) -> None:
        expr = var("v0")
        for i in range(1, 9):
            expr = add(expr, var(f"v{i}"))
        res = ProfileGuidedScheduler(max_enodes=40, max_rule_apps=35, max_iters=10).run(expr)
        self.assertLessEqual(res.enodes_used, 40)
        self.assertLessEqual(res.rule_apps_used, 35)

    def test_profile_guided_beats_naive_under_tight_budget(self) -> None:
        chain = add(add(add(var("x0"), var("x1")), var("x2")), var("x3"))
        l1 = relu(add(matmul(var("W1"), chain), var("b1")))
        l2 = relu(add(matmul(var("W2"), l1), var("b2")))
        expr = add(mul(const(1), add(mul(var("gamma"), l2), var("beta"))), mul(const(0), var("unused")))
        naive = NaiveRoundRobinScheduler(max_enodes=46, max_rule_apps=80, max_iters=14).run(expr)
        guided = ProfileGuidedScheduler(max_enodes=46, max_rule_apps=80, max_iters=14).run(expr)
        self.assertLessEqual(guided.enodes_used, 46)
        self.assertLess(guided.best_cost, naive.best_cost)

    def test_deterministic_extraction_across_runs(self) -> None:
        expr = relu(add(matmul(var("W"), add(mul(var("a"), var("x")), var("y"))), var("b")))
        r1 = ProfileGuidedScheduler(max_enodes=80, max_rule_apps=100, max_iters=15).run(expr)
        r2 = ProfileGuidedScheduler(max_enodes=80, max_rule_apps=100, max_iters=15).run(expr)
        self.assertEqual(r1.best_cost, r2.best_cost)
        self.assertEqual(r1.extracted_expr.pretty(), r2.extracted_expr.pretty())
        self.assertEqual(r1.cost_history, r2.cost_history)
        self.assertEqual(r1.rule_apps_used, r2.rule_apps_used)

    def test_backoff_throttles_expansive_zero_gain_rules(self) -> None:
        # Expression combines associative add chain + fusable tail
        chain = add(add(add(var("t0"), var("t1")), var("t2")), var("t3"))
        expr = add(mul(var("s"), chain), relu(add(matmul(var("W"), chain), var("b"))))
        res = ProfileGuidedScheduler(max_enodes=100, max_rule_apps=120, max_iters=16).run(expr)
        self.assertGreater(res.rule_stats["add_assoc_lr"].skipped_backoff, 0)
        self.assertIn("fused_matmul_bias_relu", res.extracted_expr.pretty())


if __name__ == "__main__":
    unittest.main()
