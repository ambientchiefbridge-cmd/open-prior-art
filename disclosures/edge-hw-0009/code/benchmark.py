# SPDX-License-Identifier: Apache-2.0
"""Reproducible benchmark for edge-hw-0009 sensorless collision controller."""
from __future__ import annotations

import json

from collision_admittance_controller import ArmParams, simulate_scenario


def run_benchmark() -> dict:
    p = ArmParams()
    scenarios = (
        ("aggressive_free_space", 20261226),
        ("slow_rigid_collision", 20261227),
        ("fast_compliant_collision", 20261228),
    )
    modes = (
        "raw_current_threshold",
        "uncompensated_momentum_observer",
        "friction_aware_momentum_admittance",
    )
    out: dict = {
        "benchmark": "edge-hw-0009-sensorless-collision-admittance",
        "params": {
            "m1_kg": p.m1,
            "m2_kg": p.m2,
            "l1_m": p.l1,
            "l2_m": p.l2,
            "tau_max_nm": list(p.tau_max),
            "friction_model_scale": p.friction_model_scale,
            "tau_noise_std_nm": p.tau_noise_std,
            "dt_s": p.dt,
        },
        "scenarios": {},
    }
    for name, seed in scenarios:
        out["scenarios"][name] = {
            "seed": seed,
            "results": [simulate_scenario(name, mode, seed=seed, params=p) for mode in modes],
        }
    return out


def main() -> None:
    print(json.dumps(run_benchmark(), indent=2))


if __name__ == "__main__":
    main()
