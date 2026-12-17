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
"""Reproducible benchmark for dist-data-0005.

Evaluates Unoptimized IR, NaiveRoundRobinScheduler, and ProfileGuidedScheduler
across a benchmark suite of deep tensor/arithmetic operator DAGs and multi-stage
SQL filter-project pipelines under strict e-node and rule-application budgets.
"""
from __future__ import annotations

import time

from egraph_scheduler import (
    Expr,
    NaiveRoundRobinScheduler,
    ProfileGuidedScheduler,
    add,
    const,
    eval_expr,
    mul,
    pred,
    relu,
    rel_filter,
    rel_project,
    scan,
    var,
    matmul,
)


def build_tensor_mlp_pipeline() -> Expr:
    """Two-layer MLP + residual affine head with associativity traps ahead of fusions."""
    chain = add(add(add(var("x0"), var("x1")), var("x2")), var("x3"))
    layer1 = relu(add(matmul(var("W1"), chain), var("b1")))
    layer2 = relu(add(matmul(var("W2"), layer1), var("b2")))
    # Unfused FMA + factored terms
    scaled = add(mul(var("gamma"), layer2), var("beta"))
    factored = add(mul(var("u"), scaled), mul(var("v"), scaled))
    return add(mul(factored, const(1)), const(0))


def build_commuted_fma_tensor_graph() -> Expr:
    """Deep arithmetic-tensor graph with commuted operands + identity terms + 3 fusion sites."""
    acc = add(add(var("a0"), var("a1")), add(var("a2"), var("a3")))
    block1 = relu(add(matmul(var("A1"), acc), var("c1")))
    block2 = add(var("bias_tail"), mul(var("alpha"), block1))  # requires add_comm before fma!
    block3 = add(mul(var("p"), block2), mul(var("q"), block2))
    return add(block3, mul(const(0), var("dead_branch")))


def build_sql_analytics_pipeline() -> Expr:
    """Nested multi-filter SQL query feeding arithmetic score weighting + projection."""
    t = scan("orders")
    f1 = rel_filter(t, pred("amount >= 100"))
    f2 = rel_filter(f1, pred("tier == 2"))
    f3 = rel_filter(f2, pred("active == 1"))
    return rel_project(f3, "order_id,amount")


def count_fused_kernels(expr: Expr) -> int:
    fused_ops = {"fma", "fused_matmul_bias_relu", "fused_filter_project", "and_pred"}
    here = 1 if expr.op in fused_ops else 0
    return here + sum(count_fused_kernels(a) for a in expr.args)


def _tensor_env() -> dict[str, object]:
    return {
        "x0": 0.5, "x1": -0.2, "x2": 1.1, "x3": 0.4,
        "W1": 1.5, "b1": 0.25, "W2": -0.8, "b2": 0.9,
        "gamma": 1.2, "beta": -0.3, "u": 0.6, "v": 0.4,
        "a0": 1.0, "a1": 0.5, "a2": -0.25, "a3": 0.75,
        "A1": 2.0, "c1": -0.5, "bias_tail": 0.3, "alpha": 1.4,
        "p": 0.7, "q": 0.3, "dead_branch": 999.0,
    }


def _sql_env() -> dict[str, object]:
    return {
        "orders": [
            {"order_id": 10, "amount": 150, "tier": 2, "active": 1, "note": "ok"},
            {"order_id": 11, "amount": 80, "tier": 2, "active": 1, "note": "low"},
            {"order_id": 12, "amount": 220, "tier": 1, "active": 1, "note": "tier1"},
            {"order_id": 13, "amount": 300, "tier": 2, "active": 1, "note": "vip"},
        ]
    }


def run_benchmark() -> dict[str, object]:
    workloads = [
        ("tensor_mlp_pipeline", build_tensor_mlp_pipeline(), _tensor_env(), False),
        ("commuted_fma_tensor_graph", build_commuted_fma_tensor_graph(), _tensor_env(), False),
        ("sql_analytics_pipeline", build_sql_analytics_pipeline(), _sql_env(), True),
    ]
    budgets = [
        ("tight_50", 50, 90, 16),
        ("medium_90", 90, 160, 20),
        ("wide_180", 180, 280, 24),
    ]

    summary_rows = []
    equivalence_failures = 0

    for b_label, max_enodes, max_apps, max_iters in budgets:
        naive = NaiveRoundRobinScheduler(max_enodes=max_enodes, max_rule_apps=max_apps, max_iters=max_iters)
        guided = ProfileGuidedScheduler(max_enodes=max_enodes, max_rule_apps=max_apps, max_iters=max_iters)

        for w_name, expr, env, is_rel in workloads:
            expected_val = eval_expr(expr, env)

            t0 = time.perf_counter()
            n_res = naive.run(expr)
            n_ms = (time.perf_counter() - t0) * 1000.0

            t1 = time.perf_counter()
            g_res = guided.run(expr)
            g_ms = (time.perf_counter() - t1) * 1000.0

            n_val = eval_expr(n_res.extracted_expr, env)
            g_val = eval_expr(g_res.extracted_expr, env)
            if is_rel:
                if n_val != expected_val or g_val != expected_val:
                    equivalence_failures += 1
            else:
                if abs(float(n_val) - float(expected_val)) > 1e-9 or abs(float(g_val) - float(expected_val)) > 1e-9:
                    equivalence_failures += 1

            summary_rows.append(
                {
                    "budget": b_label,
                    "max_enodes": max_enodes,
                    "workload": w_name,
                    "initial_cost": g_res.initial_cost,
                    "naive_cost": n_res.best_cost,
                    "guided_cost": g_res.best_cost,
                    "naive_nodes": n_res.enodes_used,
                    "guided_nodes": g_res.enodes_used,
                    "naive_apps": n_res.rule_apps_used,
                    "guided_apps": g_res.rule_apps_used,
                    "naive_fused": count_fused_kernels(n_res.extracted_expr),
                    "guided_fused": count_fused_kernels(g_res.extracted_expr),
                    "naive_ms": n_ms,
                    "guided_ms": g_ms,
                }
            )

    # Aggregate statistics for tight_50 and medium_90
    tight_rows = [r for r in summary_rows if r["budget"] == "tight_50"]
    tight_init = sum(int(r["initial_cost"]) for r in tight_rows)
    tight_naive = sum(int(r["naive_cost"]) for r in tight_rows)
    tight_guided = sum(int(r["guided_cost"]) for r in tight_rows)

    all_init = sum(int(r["initial_cost"]) for r in summary_rows)
    all_naive = sum(int(r["naive_cost"]) for r in summary_rows)
    all_guided = sum(int(r["guided_cost"]) for r in summary_rows)

    return {
        "rows": summary_rows,
        "equivalence_failures": equivalence_failures,
        "tight_totals": {"initial": tight_init, "naive": tight_naive, "guided": tight_guided},
        "overall_totals": {"initial": all_init, "naive": all_naive, "guided": all_guided},
    }


def main() -> None:
    res = run_benchmark()
    print(f"Semantic equivalence failures: {res['equivalence_failures']}")
    for row in res["rows"]:
        print(
            f"[{row['budget']:9s}] {row['workload']:26s} | "
            f"init={row['initial_cost']:3d} naive={row['naive_cost']:3d} (nodes={row['naive_nodes']:3d}, apps={row['naive_apps']:3d}, fused={row['naive_fused']}, {row['naive_ms']:.2f}ms) | "
            f"guided={row['guided_cost']:3d} (nodes={row['guided_nodes']:3d}, apps={row['guided_apps']:3d}, fused={row['guided_fused']}, {row['guided_ms']:.2f}ms)"
        )
    tt = res["tight_totals"]
    ot = res["overall_totals"]
    print(
        f"Tight-50 aggregate cost: initial={tt['initial']} naive={tt['naive']} guided={tt['guided']} "
        f"(guided beats naive by {(tt['naive'] - tt['guided']) / tt['naive'] * 100:.2f}% and cuts {(tt['initial'] - tt['guided']) / tt['initial'] * 100:.2f}% vs unoptimized)"
    )
    print(
        f"All-budget aggregate cost: initial={ot['initial']} naive={ot['naive']} guided={ot['guided']}"
    )


if __name__ == "__main__":
    main()
