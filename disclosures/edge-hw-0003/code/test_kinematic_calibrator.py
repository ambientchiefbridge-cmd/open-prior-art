# Copyright 2026 Ambient Chief Bridge / Open Prior Art Archive
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Deterministic verification suite for closed-loop planar-touch 6-DOF DH calibration."""
from __future__ import annotations

import unittest
import numpy as np

from benchmark import make_realistic_perturbed_arm, run_benchmark
from kinematic_calibrator import (
    DHTable,
    PARAM_NAMES_11,
    PlanarTouchCalibrator,
    build_jacobian_and_residuals,
    evaluate_3d_workspace_rmse,
    forward_kinematics,
    generate_planar_touch_candidates,
    observability_metrics,
    plane_normal_from_tilt,
    select_d_optimal_poses,
)


class TestKinematicCalibrator(unittest.TestCase):
    def test_dh_forward_kinematics_analytical_zero_pose(self) -> None:
        nom = DHTable.nominal()
        p_tip, rot, origins = forward_kinematics(np.zeros(6), nom)
        self.assertEqual(len(origins), 7)
        self.assertTrue(np.allclose(rot.T @ rot, np.eye(3), atol=1e-12))
        self.assertAlmostEqual(float(np.linalg.det(rot)), 1.0, places=12)
        exp_x = float(nom.a[0] + nom.a[1] + nom.a[2] + nom.p_tool[0])
        exp_y = float(-(nom.d[3] + nom.p_tool[2]))
        exp_z = float(nom.d[0] - nom.d[4])
        self.assertAlmostEqual(float(p_tip[0]), exp_x, places=11)
        self.assertAlmostEqual(float(p_tip[1]), exp_y, places=11)
        self.assertAlmostEqual(float(p_tip[2]), exp_z, places=11)

    def test_planar_touch_generator_collision_free_and_exact(self) -> None:
        nom = DHTable.nominal()
        dh_true, _ = make_realistic_perturbed_arm(nom)
        rx, ry, h = 0.015, -0.012, 0.020
        n = plane_normal_from_tilt(rx, ry)
        poses = generate_planar_touch_candidates(dh_true, rx, ry, h, n_candidates=48, seed=101)
        self.assertEqual(poses.shape, (48, 6))
        for q in poses:
            p_tip, _, origins = forward_kinematics(q, dh_true)
            self.assertLess(abs(float(np.dot(n, p_tip) - h)), 1e-10)
            for org in origins[2:]:
                self.assertGreaterEqual(float(np.dot(n, org) - h), 0.0249)

    def test_noiseless_exact_parameter_recovery(self) -> None:
        nom = DHTable.nominal()
        dh_true, true_deltas = make_realistic_perturbed_arm(nom)
        rx, ry, h = 0.018, -0.014, 0.022
        cands = generate_planar_touch_candidates(dh_true, rx, ry, h, n_candidates=120, seed=202)
        dopt, _ = select_d_optimal_poses(cands, 55, nom)
        solver = PlanarTouchCalibrator(nom, use_huber=False, use_svd_filter=True, svd_rel_tol=1e-4)
        res = solver.calibrate(dopt)
        est_deltas: np.ndarray = res["delta_dh"]  # type: ignore[assignment]
        self.assertLess(float(np.max(np.abs(est_deltas - true_deltas))), 1e-6)
        eval_res = evaluate_3d_workspace_rmse(dh_true, res["dh_est"])  # type: ignore[arg-type]
        self.assertLess(eval_res["workspace_rmse_mm"], 0.005)

    def test_noisy_outlier_robustness_exceeds_85pct_rmse_reduction(self) -> None:
        nom = DHTable.nominal()
        dh_true, _ = make_realistic_perturbed_arm(nom)
        rng = np.random.default_rng(303)
        cands = generate_planar_touch_candidates(dh_true, 0.016, -0.011, 0.019, n_candidates=180, seed=303)
        dopt, _ = select_d_optimal_poses(cands, 72, nom)
        noisy = dopt + rng.normal(0.0, 0.00010, size=dopt.shape)
        for idx in (3, 17, 34, 51):
            noisy[idx, 1] += 0.016 if idx % 2 == 0 else -0.015

        nom_err = evaluate_3d_workspace_rmse(dh_true, nom)["workspace_rmse_mm"]
        solver = PlanarTouchCalibrator(nom, use_huber=True, huber_delta_m=0.00045, use_svd_filter=True)
        res = solver.calibrate(noisy)
        cal_err = evaluate_3d_workspace_rmse(dh_true, res["dh_est"])["workspace_rmse_mm"]  # type: ignore[arg-type]
        reduction = 100.0 * (nom_err - cal_err) / nom_err
        self.assertGreater(reduction, 90.0)
        weights: np.ndarray = res["weights"]  # type: ignore[assignment]
        for idx in (3, 17, 34, 51):
            self.assertLess(float(weights[idx]), 0.35)

    def test_d_optimal_pose_selection_improves_observability(self) -> None:
        nom = DHTable.nominal()
        dh_true, _ = make_realistic_perturbed_arm(nom)
        cands = generate_planar_touch_candidates(dh_true, 0.015, -0.012, 0.020, n_candidates=180, seed=404)
        rng = np.random.default_rng(404)
        rand_poses = cands[rng.choice(cands.shape[0], size=60, replace=False)]
        dopt_poses, _ = select_d_optimal_poses(cands, 60, nom)
        theta0 = np.zeros(len(PARAM_NAMES_11) + 3, dtype=float)
        theta0[-3:] = [0.0, 0.0, 0.02]
        _, j_rand = build_jacobian_and_residuals(rand_poses, theta0, nom)
        _, j_dopt = build_jacobian_and_residuals(dopt_poses, theta0, nom)
        cond_r, logdet_r = observability_metrics(j_rand)
        cond_d, logdet_d = observability_metrics(j_dopt)
        self.assertGreater(logdet_d, logdet_r)
        self.assertLess(cond_d, cond_r)

    def test_svd_gauge_filter_stabilizes_unobservable_base_modes(self) -> None:
        nom = DHTable.nominal()
        dh_true, _ = make_realistic_perturbed_arm(nom)
        cands = generate_planar_touch_candidates(dh_true, 0.0, 0.0, 0.020, n_candidates=120, seed=505)
        dopt, _ = select_d_optimal_poses(cands, 55, nom)
        solver = PlanarTouchCalibrator(nom, use_huber=True, use_svd_filter=True, svd_rel_tol=1e-3, include_gauge=True)
        res = solver.calibrate(dopt)
        delta_full: np.ndarray = res["delta_dh"]  # type: ignore[assignment]
        self.assertLess(abs(float(delta_full[0])), 1e-6)  # dtheta_1 nullspace suppressed
        self.assertLess(abs(float(delta_full[3])), 0.002)  # dd_4 near-nullspace tightly bounded
        self.assertLess(float(res["residual_rms_mm"]), 0.05)  # type: ignore[arg-type]

    def test_benchmark_determinism_and_dominance(self) -> None:
        b1 = run_benchmark(seed=20261212, n_touch=72)
        b2 = run_benchmark(seed=20261212, n_touch=72)
        self.assertEqual(b1["results"], b2["results"])
        rows = {r["variant"]: r for r in b1["results"]}  # type: ignore[index]
        prop = rows["proposed_dopt_huber_svd_lm"]
        l2_lm = rows["random_pose_l2_lm"]
        gn = rows["random_pose_unweighted_gn"]
        self.assertGreater(float(prop["rmse_reduction_pct"]), 88.0)
        self.assertLess(float(prop["workspace_rmse_mm"]), float(l2_lm["workspace_rmse_mm"]))
        self.assertLess(float(prop["workspace_rmse_mm"]), float(gn["workspace_rmse_mm"]))


if __name__ == "__main__":
    unittest.main()
