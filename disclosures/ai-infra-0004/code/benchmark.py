# Copyright 2026 Ambient Chief Bridge / Open Prior Art Archive
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Reproducible non-stationary cascade routing benchmark comparing fixed-tier
baselines, static calibrated cascade, fixed-rate conformal cascade, and
CUSUM-accelerated prefix conformal risk control across 4 distribution regimes.
"""
from __future__ import annotations

import json
import time

from conformal_cascade import (
    CascadeConfig,
    ConformalCascadeScheduler,
    FixedModelBaseline,
    StaticThresholdCascade,
    generate_shifted_stream,
    simulate_cascade,
)


def run_benchmark(seed: int = 20261213, n_per_regime: int = 600) -> dict[str, object]:
    t0 = time.perf_counter()
    cfg = CascadeConfig()
    stream = generate_shifted_stream(n_per_regime=n_per_regime, seed=seed)
    # Calibrate static baseline on first 300 benign queries
    calib_slice = stream[:300]

    always_small = simulate_cascade(FixedModelBaseline(False), stream, cfg, seed=seed)
    always_large = simulate_cascade(FixedModelBaseline(True), stream, cfg, seed=seed, always_large_mode=True)
    static_cas = simulate_cascade(StaticThresholdCascade.calibrate(calib_slice, cfg.alpha), stream, cfg, seed=seed)

    fixed_eta_cfg = CascadeConfig(use_cusum_boost=False)
    crc_fixed = simulate_cascade(ConformalCascadeScheduler(fixed_eta_cfg), stream, fixed_eta_cfg, seed=seed)

    proposed_immediate = simulate_cascade(ConformalCascadeScheduler(cfg), stream, cfg, seed=seed)
    proposed_delayed_ipw = simulate_cascade(
        ConformalCascadeScheduler(cfg), stream, cfg, feedback_delay=10, audit_rate=0.50, seed=seed
    )

    large_cost = float(always_large["mean_cost_per_query"])
    prop_cost = float(proposed_immediate["mean_cost_per_query"])
    cost_savings_pct = round(100.0 * (large_cost - prop_cost) / max(large_cost, 1e-9), 2)

    rows = [
        {"scheduler": "always_small", **always_small},
        {"scheduler": "always_large", **always_large},
        {"scheduler": "static_threshold_cascade", **static_cas},
        {"scheduler": "conformal_crc_fixed_eta", **crc_fixed},
        {"scheduler": "proposed_conformal_crc_dts", **proposed_immediate},
        {"scheduler": "proposed_delayed10_audit50_ipw", **proposed_delayed_ipw},
    ]
    wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "seed": seed,
        "target_alpha": cfg.alpha,
        "total_queries": len(stream),
        "cost_savings_vs_always_large_pct": cost_savings_pct,
        "wall_clock_ms": wall_ms,
        "results": rows,
    }


if __name__ == "__main__":
    print(json.dumps(run_benchmark(), indent=2))
