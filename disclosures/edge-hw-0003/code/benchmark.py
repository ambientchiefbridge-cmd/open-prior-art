# Copyright 2026 Ambient Chief Bridge / Open Prior Art Archive
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Reproducible 6-DOF planar-touch kinematic calibration benchmark comparing
uncalibrated nominal kinematics, unweighted Gauss-Newton, L2 Levenberg-Marquardt,
and D-optimal Huber-IRLS SVD-filtered Levenberg-Marquardt identification.
"""
from __future__ import annotations

import json
import math
import time
import numpy as np

from kinematic_calibrator import (
    DHTable,
    PARAM_NAMES_11,
    PlanarTouchCalibrator,
    evaluate_3d_workspace_rmse,
    generate_planar_touch_candidates,
    select_d_optimal_poses,
)


def make_realistic_perturbed_arm(nominal: DHTable) -> tuple[DHTable, np.ndarray]:
    """Inject millimeter link tolerances and degree-scale joint/twist errors."""
    deg = math.pi / 180.0
    true_deltas = np.array(
        [
            1.45 * deg,     # dtheta_2
            -1.20 * deg,    # dtheta_3
            0.95 * deg,     # dtheta_4
            -1.10 * deg,    # dtheta_5
            1.35 * deg,     # dtheta_6
            0.0028,         # da_2 (+2.8 mm)
            -0.0024,        # da_3 (-2.4 mm)
            -0.0018,        # dd_5 (-1.8 mm)
            0.55 * deg,     # dalpha_1
            -0.48 * deg,    # dalpha_2
            0.62 * deg,     # dalpha_3
        ],
        dtype=float,
    )
    return nominal.with_deltas(true_deltas, include_gauge=False), true_deltas


def run_benchmark(seed: int = 20261212, n_touch: int = 72) -> dict[str, object]:
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    nominal = DHTable.nominal()
    dh_true, true_deltas = make_realistic_perturbed_arm(nominal)

    # Unknown slightly tilted workbench surface
    rx_true, ry_true, h_true = 0.018, -0.014, 0.022
    candidates = generate_planar_touch_candidates(dh_true, rx_true, ry_true, h_true, n_candidates=240, seed=seed)

    # 14-bit magnetic encoder averaged over stationary touch pause (~0.00010 rad)
    enc_noise = rng.normal(0.0, 0.00010, size=candidates.shape)
    noisy_candidates = candidates + enc_noise

    rand_idx = rng.choice(candidates.shape[0], size=n_touch, replace=False)
    random_poses = noisy_candidates[rand_idx].copy()
    dopt_poses, dopt_idx = select_d_optimal_poses(noisy_candidates, n_touch, nominal, plane_guess=(0.0, 0.0, 0.02))
    dopt_poses = dopt_poses.copy()

    # Inject 4 microswitch-bounce / debris outliers (~5.6%) during physical touch execution of BOTH sets
    n_outliers = 4
    rand_out_pos = rng.choice(n_touch, size=n_outliers, replace=False)
    dopt_out_pos = rng.choice(n_touch, size=n_outliers, replace=False)
    for pos in rand_out_pos:
        random_poses[pos, 1] += float(rng.choice([-1.0, 1.0]) * rng.uniform(0.012, 0.018))
    for pos in dopt_out_pos:
        dopt_poses[pos, 1] += float(rng.choice([-1.0, 1.0]) * rng.uniform(0.012, 0.018))

    nom_eval = evaluate_3d_workspace_rmse(dh_true, nominal)

    gn_solver = PlanarTouchCalibrator(
        nominal, use_huber=False, use_svd_filter=False, init_lambda=1e-7, max_iters=35
    )
    res_gn = gn_solver.calibrate(random_poses)
    eval_gn = evaluate_3d_workspace_rmse(dh_true, res_gn["dh_est"])  # type: ignore[arg-type]

    lm_solver = PlanarTouchCalibrator(
        nominal, use_huber=False, use_svd_filter=False, init_lambda=1e-3, max_iters=35
    )
    res_lm = lm_solver.calibrate(random_poses)
    eval_lm = evaluate_3d_workspace_rmse(dh_true, res_lm["dh_est"])  # type: ignore[arg-type]

    prop_solver = PlanarTouchCalibrator(
        nominal, use_huber=True, huber_delta_m=0.00045, use_svd_filter=True, svd_rel_tol=1e-3, init_lambda=1e-3, max_iters=35
    )
    res_prop = prop_solver.calibrate(dopt_poses)
    eval_prop = evaluate_3d_workspace_rmse(dh_true, res_prop["dh_est"])  # type: ignore[arg-type]

    def summary_row(name: str, eval_d: dict[str, float], res_d: dict[str, object] | None) -> dict[str, object]:
        rmse_red = round(
            100.0 * (nom_eval["workspace_rmse_mm"] - eval_d["workspace_rmse_mm"]) / max(nom_eval["workspace_rmse_mm"], 1e-9),
            2,
        )
        if res_d is None:
            return {
                "variant": name,
                **eval_d,
                "rmse_reduction_pct": rmse_red,
                "param_rms_err": None,
                "jacobian_cond": None,
                "plane_h_err_mm": None,
                "plane_tilt_err_deg": None,
                "iterations": 0,
            }
        delta_est: np.ndarray = res_d["delta_dh"]  # type: ignore[assignment]
        px, py, ph = res_d["plane_est"]  # type: ignore[misc]
        plane_h_err_mm = round(1000.0 * abs(ph - h_true), 3)
        ang_err_deg = round(math.degrees(math.hypot(px - rx_true, py - ry_true)), 4)
        param_err = round(float(np.sqrt(np.mean((delta_est - true_deltas) ** 2))), 6)
        return {
            "variant": name,
            **eval_d,
            "rmse_reduction_pct": rmse_red,
            "param_rms_err": param_err,
            "jacobian_cond": round(float(res_d["jacobian_cond"]), 2),  # type: ignore[arg-type]
            "plane_h_err_mm": plane_h_err_mm,
            "plane_tilt_err_deg": ang_err_deg,
            "iterations": int(res_d["iterations"]),  # type: ignore[arg-type]
        }

    wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    rows = [
        summary_row("uncalibrated_nominal", nom_eval, None),
        summary_row("random_pose_unweighted_gn", eval_gn, res_gn),
        summary_row("random_pose_l2_lm", eval_lm, res_lm),
        summary_row("proposed_dopt_huber_svd_lm", eval_prop, res_prop),
    ]
    prop_deltas: np.ndarray = res_prop["delta_dh"]  # type: ignore[assignment]
    recovered_table = {
        name: {
            "true": round(float(t_val), 6),
            "estimated": round(float(e_val), 6),
        }
        for name, t_val, e_val in zip(PARAM_NAMES_11, true_deltas, prop_deltas)
    }

    return {
        "seed": seed,
        "n_candidates": int(candidates.shape[0]),
        "n_touch_poses": n_touch,
        "outliers_in_random": n_outliers,
        "outliers_in_dopt": n_outliers,
        "wall_clock_ms": wall_ms,
        "results": rows,
        "recovered_parameters": recovered_table,
    }


if __name__ == "__main__":
    print(json.dumps(run_benchmark(), indent=2))
