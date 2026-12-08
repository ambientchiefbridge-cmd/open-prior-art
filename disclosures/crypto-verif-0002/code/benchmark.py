# Copyright 2026 ambientchiefbridge-cmd
# Licensed under the Apache License, Version 2.0 (see repository LICENSE).
"""Deterministic multi-threaded privacy budget benchmark (seed=20261208).

Evaluates 240 mixed Gaussian, Laplace, and Poisson-subsampled Gaussian queries
across 8 concurrent worker threads with 25% pre-touch aborts and 10% post-touch
worker crashes across four privacy accounting architectures.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import time
from typing import Any

import numpy as np

from rdp_ledger import (
    BasicCompositionLockAccountant,
    BudgetExhaustedError,
    FlatRDPLockAccountant,
    HierarchicalRDPLedger,
    NaiveCheckThenActAccountant,
    rdp_gaussian,
    rdp_laplace,
    rdp_subsampled_gaussian,
)


def generate_workload(seed: int = 20261208, n_queries: int = 240) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    tenants = ("t1", "t2", "t3", "t4")
    workload: list[dict[str, Any]] = []
    for idx in range(n_queries):
        kind = idx % 3
        if kind == 0:
            sigma = float(rng.uniform(9.5, 13.5))
            vec = rdp_gaussian(sigma)
        elif kind == 1:
            scale = float(rng.uniform(9.5, 14.0))
            vec = rdp_laplace(scale)
        else:
            sigma = float(rng.uniform(1.8, 2.5))
            vec = rdp_subsampled_gaussian(0.05, sigma)
        outcome_roll = float(rng.random())
        pre_touch_abort = outcome_roll < 0.25
        post_touch_crash = 0.25 <= outcome_roll < 0.35
        workload.append(
            {
                "idx": idx,
                "tenant": tenants[idx % len(tenants)],
                "rdp_vec": vec,
                "pre_touch_abort": pre_touch_abort,
                "post_touch_crash": post_touch_crash,
            }
        )
    return workload


def _build_hierarchy(root_eps_max: float = 2.0, delta: float = 1e-6) -> HierarchicalRDPLedger:
    ledger = HierarchicalRDPLedger(
        root_eps_max=root_eps_max,
        root_delta=delta,
        root_composition="parallel",
        conversion_method="balle2020",
    )
    ledger.add_node("shard_a", "root", eps_max=root_eps_max, delta=delta, composition="sequential")
    ledger.add_node("shard_b", "root", eps_max=root_eps_max, delta=delta, composition="sequential")
    ledger.add_node("t1", "shard_a", eps_max=1.5, delta=delta, composition="sequential")
    ledger.add_node("t2", "shard_a", eps_max=1.5, delta=delta, composition="sequential")
    ledger.add_node("t3", "shard_b", eps_max=1.5, delta=delta, composition="sequential")
    ledger.add_node("t4", "shard_b", eps_max=1.5, delta=delta, composition="sequential")
    return ledger


def run_benchmark(seed: int = 20261208, n_threads: int = 8) -> dict[str, Any]:
    t0_all = time.perf_counter()
    root_eps_max = 2.0
    delta = 1e-6
    workload = generate_workload(seed=seed, n_queries=240)

    # 1. Proposed Hierarchical RDP Ledger with Two-Phase Leases
    t0 = time.perf_counter()
    ledger = _build_hierarchy(root_eps_max=root_eps_max, delta=delta)
    sim_base = 1000.0

    def run_proposed(item: dict[str, Any]) -> bool:
        try:
            lid = ledger.reserve_lease(
                node_id=item["tenant"],
                rdp_vec=item["rdp_vec"],
                ttl_s=5.0,
                now_s=sim_base + item["idx"] * 0.01,
                query_tag=f"q-{item['idx']}",
            )
        except BudgetExhaustedError:
            return False
        if item["pre_touch_abort"]:
            ledger.rollback_lease(lid, now_s=sim_base + item["idx"] * 0.01 + 0.002)
            return False
        ledger.mark_data_touched(lid, now_s=sim_base + item["idx"] * 0.01 + 0.003)
        if item["post_touch_crash"]:
            # Simulate crashed worker whose lease later expires past TTL
            return False
        ledger.commit_lease(lid, now_s=sim_base + item["idx"] * 0.01 + 0.004)
        return True

    with ThreadPoolExecutor(max_workers=n_threads) as pool:
        prop_results = list(pool.map(run_proposed, workload))
    reap_stats = ledger.reap_expired_leases(now_s=sim_base + 100.0)
    prop_ms = (time.perf_counter() - t0) * 1000.0
    prop_eps = ledger.current_eps("root")

    # 2. Naive check-then-act (non-atomic concurrent TOCTOU stress test)
    t0 = time.perf_counter()
    naive = NaiveCheckThenActAccountant(root_eps_max=root_eps_max, root_delta=delta)

    def run_naive(item: dict[str, Any]) -> bool:
        return naive.try_run_query(
            item["rdp_vec"],
            pre_touch_abort=item["pre_touch_abort"],
            post_touch_crash=item["post_touch_crash"],
            prepare_delay_s=0.001,
        )

    with ThreadPoolExecutor(max_workers=n_threads) as pool:
        list(pool.map(run_naive, workload))
    naive_ms = (time.perf_counter() - t0) * 1000.0
    naive_eps = naive.current_eps()

    # 3. Basic Composition Lock Accountant
    t0 = time.perf_counter()
    basic = BasicCompositionLockAccountant(root_eps_max=root_eps_max, root_delta=delta)
    with ThreadPoolExecutor(max_workers=n_threads) as pool:
        list(
            pool.map(
                lambda it: basic.try_run_query(
                    it["rdp_vec"],
                    pre_touch_abort=it["pre_touch_abort"],
                    post_touch_crash=it["post_touch_crash"],
                ),
                workload,
            )
        )
    basic_ms = (time.perf_counter() - t0) * 1000.0

    # 4. Flat RDP Lock Accountant (no parallel composition, no pre-touch rollback)
    t0 = time.perf_counter()
    flat = FlatRDPLockAccountant(root_eps_max=root_eps_max, root_delta=delta)
    with ThreadPoolExecutor(max_workers=n_threads) as pool:
        list(
            pool.map(
                lambda it: flat.try_run_query(
                    it["rdp_vec"],
                    pre_touch_abort=it["pre_touch_abort"],
                    post_touch_crash=it["post_touch_crash"],
                ),
                workload,
            )
        )
    flat_ms = (time.perf_counter() - t0) * 1000.0
    flat_eps = flat.current_eps()

    modes = [
        {
            "mode": "naive_check_then_act",
            "committed_queries": naive.committed,
            "root_eps_spent": round(naive_eps, 4),
            "eps_cap": root_eps_max,
            "overspend_amount": round(max(0.0, naive_eps - root_eps_max), 4),
            "pre_touch_rollbacks": 0,
            "crash_conservative_commits": 0,
            "audit_chain_valid": False,
            "mean_query_us": round((naive_ms * 1000.0) / len(workload), 2),
        },
        {
            "mode": "basic_eps_delta_lock",
            "committed_queries": basic.committed,
            "root_eps_spent": round(basic.eps_spent, 4),
            "eps_cap": root_eps_max,
            "overspend_amount": round(max(0.0, basic.eps_spent - root_eps_max), 4),
            "pre_touch_rollbacks": 0,
            "crash_conservative_commits": 0,
            "audit_chain_valid": False,
            "mean_query_us": round((basic_ms * 1000.0) / len(workload), 2),
        },
        {
            "mode": "flat_rdp_no_rollback",
            "committed_queries": flat.committed,
            "root_eps_spent": round(flat_eps, 4),
            "eps_cap": root_eps_max,
            "overspend_amount": round(max(0.0, flat_eps - root_eps_max), 4),
            "pre_touch_rollbacks": 0,
            "crash_conservative_commits": 0,
            "audit_chain_valid": False,
            "mean_query_us": round((flat_ms * 1000.0) / len(workload), 2),
        },
        {
            "mode": "hierarchical_rdp_two_phase_ledger",
            "committed_queries": sum(1 for r in prop_results if r),
            "root_eps_spent": round(prop_eps, 4),
            "eps_cap": root_eps_max,
            "overspend_amount": round(max(0.0, prop_eps - root_eps_max), 4),
            "pre_touch_rollbacks": ledger.pre_touch_rollbacks,
            "crash_conservative_commits": reap_stats["conservative_committed"],
            "audit_chain_valid": ledger.verify_audit_chain(),
            "mean_query_us": round((prop_ms * 1000.0) / len(workload), 2),
        },
    ]

    return {
        "seed": seed,
        "n_queries": len(workload),
        "n_threads": n_threads,
        "root_eps_max": root_eps_max,
        "root_delta": delta,
        "wall_clock_ms": round((time.perf_counter() - t0_all) * 1000.0, 2),
        "modes": modes,
    }


if __name__ == "__main__":
    print(json.dumps(run_benchmark(), indent=2))
