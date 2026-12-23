# SPDX-License-Identifier: Apache-2.0
"""Reproducible benchmark for dist-data-0008 consistent-hashing partition rebalancer."""
from __future__ import annotations

import json

from bounded_ring_rebalancer import RebalancerConfig, run_scenario


def main() -> None:
    cfg = RebalancerConfig()
    policies = (
        "ketama_standard",
        "unconstrained_bounded_load",
        "quota_hysteresis_rebalancer",
    )
    results = []
    for pol in policies:
        sim = run_scenario(policy=pol, cfg=cfg, seed=20261223, num_keys=12000, initial_nodes=8)
        results.append(sim.summary())
    report = {
        "benchmark": "dist-data-0008-bounded-ring-rebalancer",
        "seed": 20261223,
        "num_keys": 12000,
        "num_vnodes": cfg.num_vnodes,
        "cluster_byte_budget_mb": cfg.cluster_byte_budget_mb,
        "node_bw_cap_mb": cfg.node_bw_cap_mb,
        "vnode_quota_per_epoch": cfg.vnode_quota_per_epoch,
        "load_epsilon": cfg.load_epsilon,
        "skew_high": cfg.skew_high,
        "skew_low": cfg.skew_low,
        "hysteresis_hold_epochs": cfg.hysteresis_hold_epochs,
        "results": results,
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
