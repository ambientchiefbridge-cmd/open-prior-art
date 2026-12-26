# SPDX-License-Identifier: Apache-2.0
"""Reproducible benchmark for dist-data-0009 adaptive WAL group committer."""
from __future__ import annotations

import json

from wal_group_committer import CommitterConfig, generate_workload, simulate_wal_policy


def run_benchmark() -> dict:
    cfg = CommitterConfig()
    scenarios = (
        ("bursty_jitter_mixed", 20261226, 6000),
        ("sustained_stall_overload", 20261227, 6000),
    )
    policies = ("immediate_fsync", "fixed_window", "adaptive_group_commit")
    output: dict = {
        "benchmark": "dist-data-0009-wal-group-committer",
        "config": {
            "sla_p99_ms": cfg.sla_p99_ms,
            "max_window_ms": cfg.max_window_ms,
            "fixed_window_ms": cfg.fixed_window_ms,
            "max_batch_bytes": cfg.max_batch_bytes,
            "max_batch_records": cfg.max_batch_records,
            "soft_inflight_bytes": cfg.soft_inflight_bytes,
            "max_inflight_bytes": cfg.max_inflight_bytes,
            "alpha_up": cfg.alpha_up,
            "alpha_down": cfg.alpha_down,
            "k_sigma": cfg.k_sigma,
            "margin_factor": cfg.margin_factor,
            "base_fsync_ms": cfg.base_fsync_ms,
            "disk_bw_bytes_per_ms": cfg.disk_bw_bytes_per_ms,
        },
        "scenarios": {},
    }
    for name, seed, count in scenarios:
        workload = generate_workload(name, seed=seed, num_writes=count)
        imm = simulate_wal_policy(workload, "immediate_fsync", cfg=cfg)
        rows = [imm]
        for pol in policies[1:]:
            rows.append(
                simulate_wal_policy(
                    workload,
                    pol,
                    cfg=cfg,
                    immediate_fsync_count=imm["fsync_count"],
                )
            )
        output["scenarios"][name] = {
            "seed": seed,
            "num_writes": count,
            "results": rows,
        }
    return output


def main() -> None:
    print(json.dumps(run_benchmark(), indent=2))


if __name__ == "__main__":
    main()
