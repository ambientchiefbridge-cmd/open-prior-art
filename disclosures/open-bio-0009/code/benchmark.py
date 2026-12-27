# Copyright 2026 ambientchiefbridge-cmd (Open Prior Art Archive)
# SPDX-License-Identifier: Apache-2.0
"""Reproducible benchmark comparing LC-MS peak deconvolution and RT alignment methods."""
from __future__ import annotations

from dataclasses import asdict
import json

from lcms_deconvolver import (
    DeconvolverConfig,
    MethodName,
    evaluate_alignment,
    generate_synthetic_lcms_dataset,
    run_method_timed,
)

METHODS: tuple[MethodName, ...] = (
    "fixed_nn_alignment",
    "binary_iso_linear_rt",
    "isowarp_adduct_deconvolver",
)


def run_scenario(
    name: str,
    seed: int,
    n_compounds: int,
    n_collision_pairs: int,
    drift_amp_s: float,
) -> dict[str, object]:
    runs, truth = generate_synthetic_lcms_dataset(
        seed=seed,
        n_compounds=n_compounds,
        n_runs=4,
        n_collision_pairs=n_collision_pairs,
        drift_amp_s=drift_amp_s,
    )
    cfg = DeconvolverConfig()
    rows: list[dict[str, object]] = []
    for m in METHODS:
        aligned, rt_ms = run_method_timed(m, runs, cfg)
        metrics = evaluate_alignment(m, aligned, truth, runtime_ms=rt_ms)
        rows.append(asdict(metrics))
    return {
        "scenario": name,
        "seed": seed,
        "n_runs": len(runs),
        "n_compounds": n_compounds,
        "n_collision_pairs": n_collision_pairs,
        "drift_amp_s": drift_amp_s,
        "results": rows,
    }


def main() -> None:
    payload = {
        "disclosure_id": "open-bio-0009",
        "primary_nonlinear_drift": run_scenario(
            "primary_nonlinear_drift",
            seed=20261227,
            n_compounds=45,
            n_collision_pairs=12,
            drift_amp_s=14.0,
        ),
        "high_collision_stress": run_scenario(
            "high_collision_stress",
            seed=20261228,
            n_compounds=54,
            n_collision_pairs=16,
            drift_amp_s=18.0,
        ),
    }
    print(json.dumps(payload, indent=2))
    for key in ("primary_nonlinear_drift", "high_collision_stress"):
        sc = payload[key]
        print(f"\n=== {key} (seed={sc['seed']}, drift=+/-{sc['drift_amp_s']}s) ===")  # type: ignore[index]
        print(f"{'Method':<28} {'Emitted':>7} {'TP':>4} {'F1':>7} {'CoF1':>7} {'FDR':>7} {'RT_RMSE':>8} {'mZ_RMSE':>8} {'ms':>7}")
        for r in sc["results"]:  # type: ignore[index]
            print(
                f"{r['method']:<28} {r['n_emitted']:>7d} {r['n_matched_tp']:>4d} "
                f"{r['overall_feature_f1']:>7.4f} {r['coeluting_feature_f1']:>7.4f} "
                f"{r['chimeric_fdr']:>7.4f} {r['rt_alignment_rmse_s']:>8.3f} "
                f"{r['mz_alignment_rmse_ppm']:>8.3f} {r['runtime_ms']:>7.2f}"
            )


if __name__ == "__main__":
    main()
