# Copyright 2026 Ambient Chief Bridge / Open Prior Art Archive
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Closed-loop kinematic self-calibration for low-cost 6-DOF articulated arms
using single-plane touch constraints, D-optimal observability pose selection,
Huber-IRLS outlier rejection, and SVD-filtered Levenberg-Marquardt DH identification.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np


PARAM_NAMES_11: tuple[str, ...] = (
    "dtheta_2",
    "dtheta_3",
    "dtheta_4",
    "dtheta_5",
    "dtheta_6",
    "da_2",
    "da_3",
    "dd_5",
    "dalpha_1",
    "dalpha_2",
    "dalpha_3",
)

PARAM_NAMES_FULL: tuple[str, ...] = (
    "dtheta_1",
    "dd_1",
    "da_1",
    "dd_4",
) + PARAM_NAMES_11


@dataclass(frozen=True)
class DHTable:
    """Standard 6-DOF articulated manipulator DH parameters (radians, meters)."""

    theta_off: np.ndarray
    d: np.ndarray
    a: np.ndarray
    alpha: np.ndarray
    p_tool: np.ndarray

    @classmethod
    def nominal(cls) -> "DHTable":
        return cls(
            theta_off=np.zeros(6, dtype=float),
            d=np.array([0.080, 0.0, 0.0, 0.045, 0.055, 0.0], dtype=float),
            a=np.array([0.030, 0.240, 0.210, 0.0, 0.0, 0.0], dtype=float),
            alpha=np.array([math.pi / 2.0, 0.0, 0.0, math.pi / 2.0, -math.pi / 2.0, 0.0], dtype=float),
            # Rigid calibrated eccentric L-stylus (breaks global planar-touch scale ambiguity)
            p_tool=np.array([0.045, 0.0, 0.085], dtype=float),
        )

    def with_deltas(self, delta_vec: np.ndarray, include_gauge: bool = False) -> "DHTable":
        th = self.theta_off.copy()
        dd = self.d.copy()
        aa = self.a.copy()
        al = self.alpha.copy()
        idx = 0
        if include_gauge:
            th[0] += float(delta_vec[0])
            dd[0] += float(delta_vec[1])
            aa[0] += float(delta_vec[2])
            dd[3] += float(delta_vec[3])
            idx = 4
        th[1] += float(delta_vec[idx + 0])
        th[2] += float(delta_vec[idx + 1])
        th[3] += float(delta_vec[idx + 2])
        th[4] += float(delta_vec[idx + 3])
        th[5] += float(delta_vec[idx + 4])
        aa[1] += float(delta_vec[idx + 5])
        aa[2] += float(delta_vec[idx + 6])
        dd[4] += float(delta_vec[idx + 7])
        al[0] += float(delta_vec[idx + 8])
        al[1] += float(delta_vec[idx + 9])
        al[2] += float(delta_vec[idx + 10])
        return DHTable(theta_off=th, d=dd, a=aa, alpha=al, p_tool=self.p_tool.copy())


def clamp_val(val: float, lo: float, hi: float) -> float:
    return lo if val < lo else (hi if val > hi else val)


def dh_transform(theta: float, d: float, a: float, alpha: float) -> np.ndarray:
    ct = math.cos(theta)
    st = math.sin(theta)
    ca = math.cos(alpha)
    sa = math.sin(alpha)
    return np.array(
        [
            [ct, -st * ca, st * sa, a * ct],
            [st, ct * ca, -ct * sa, a * st],
            [0.0, sa, ca, d],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=float,
    )


def forward_kinematics(q: np.ndarray, dh: DHTable) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    """Compute tool-tip position (3,), rotation (3,3), and intermediate joint origins."""
    t_mat = np.eye(4, dtype=float)
    origins: list[np.ndarray] = [np.zeros(3, dtype=float)]
    for i in range(6):
        t_i = dh_transform(
            float(q[i]) + float(dh.theta_off[i]),
            float(dh.d[i]),
            float(dh.a[i]),
            float(dh.alpha[i]),
        )
        t_mat = t_mat @ t_i
        origins.append(t_mat[:3, 3].copy())
    rot = t_mat[:3, :3].copy()
    p_tip = t_mat[:3, 3] + rot @ dh.p_tool
    return p_tip, rot, origins


def plane_normal_from_tilt(rx: float, ry: float) -> np.ndarray:
    """Unit normal n = Rx(rx) Ry(ry) [0, 0, 1]^T."""
    sx, cx = math.sin(rx), math.cos(rx)
    sy, cy = math.sin(ry), math.cos(ry)
    return np.array([sy, -sx * cy, cx * cy], dtype=float)


def plane_residual(p_tip: np.ndarray, rx: float, ry: float, h: float) -> float:
    n = plane_normal_from_tilt(rx, ry)
    return float(np.dot(n, p_tip) - h)


def solve_q2_for_plane_touch(
    q_seed: np.ndarray,
    dh: DHTable,
    rx: float,
    ry: float,
    h: float,
    q2_bounds: tuple[float, float] = (-0.65, 1.65),
) -> tuple[np.ndarray, bool]:
    """Solve scalar root n^T p_tip(q) - h = 0 by adjusting shoulder pitch q[1]."""
    q = q_seed.copy()
    n = plane_normal_from_tilt(rx, ry)

    def f_eval(q2: float) -> tuple[float, float]:
        q_try = q.copy()
        q_try[1] = q2
        p_tip, _, origins = forward_kinematics(q_try, dh)
        min_clearance = min(float(np.dot(n, org) - h) for org in origins[2:])
        return float(np.dot(n, p_tip) - h), min_clearance

    grid = np.linspace(q2_bounds[0], q2_bounds[1], 36)
    vals = [f_eval(float(g))[0] for g in grid]
    for idx in range(len(grid) - 1):
        v0, v1 = vals[idx], vals[idx + 1]
        if v0 == 0.0:
            q[1] = float(grid[idx])
            _, clr = f_eval(q[1])
            return q, clr >= 0.025
        if v0 * v1 < 0.0:
            a, b = float(grid[idx]), float(grid[idx + 1])
            fa, _ = f_eval(a)
            for _ in range(52):
                mid = 0.5 * (a + b)
                fm, _ = f_eval(mid)
                if abs(fm) < 1e-13:
                    a = b = mid
                    break
                if fa * fm <= 0.0:
                    b = mid
                else:
                    a, fa = mid, fm
            q2_sol = 0.5 * (a + b)
            _, clr = f_eval(q2_sol)
            if clr >= 0.025:
                q[1] = q2_sol
                return q, True
    return q, False


def generate_planar_touch_candidates(
    dh_true: DHTable,
    rx: float,
    ry: float,
    h: float,
    n_candidates: int = 240,
    seed: int = 20261212,
) -> np.ndarray:
    """Generate collision-free diverse joint configurations touching the unknown plane."""
    rng = np.random.default_rng(seed)
    poses: list[np.ndarray] = []
    attempts = 0
    while len(poses) < n_candidates and attempts < n_candidates * 25:
        attempts += 1
        q1 = float(rng.uniform(-2.7, 2.7))
        q3 = float(rng.uniform(-2.35, -0.30) if attempts % 3 != 0 else rng.uniform(0.30, 2.25))
        q4 = float(rng.uniform(-2.0, 2.0))
        q5 = float(rng.uniform(-1.55, 1.55))
        q6 = float(rng.uniform(-2.8, 2.8))
        q_seed = np.array([q1, 0.2, q3, q4, q5, q6], dtype=float)
        q_sol, ok = solve_q2_for_plane_touch(q_seed, dh_true, rx, ry, h)
        if ok:
            p_tip, rot, _ = forward_kinematics(q_sol, dh_true)
            r_xy = math.hypot(float(p_tip[0]), float(p_tip[1]))
            if 0.12 <= r_xy <= 0.50 and abs(float(rot[2, 2])) >= 0.18:
                poses.append(q_sol)
    if len(poses) < n_candidates:
        raise RuntimeError(f"Generated only {len(poses)}/{n_candidates} valid planar touch poses")
    return np.vstack(poses)


def _jacobian_row(
    q: np.ndarray,
    theta_vec: np.ndarray,
    nominal_dh: DHTable,
    include_gauge: bool = False,
    eps: float = 1e-6,
) -> tuple[float, np.ndarray]:
    """Compute scalar residual r_i and central-difference Jacobian row wrt [dh_deltas, rx, ry, h]."""
    n_dh = len(PARAM_NAMES_FULL) if include_gauge else len(PARAM_NAMES_11)
    dh_cur = nominal_dh.with_deltas(theta_vec[:n_dh], include_gauge=include_gauge)
    rx, ry, h = float(theta_vec[n_dh]), float(theta_vec[n_dh + 1]), float(theta_vec[n_dh + 2])
    p_tip, _, _ = forward_kinematics(q, dh_cur)
    r0 = plane_residual(p_tip, rx, ry, h)

    j_row = np.zeros(len(theta_vec), dtype=float)
    for k in range(len(theta_vec)):
        tp = theta_vec.copy()
        tm = theta_vec.copy()
        tp[k] += eps
        tm[k] -= eps
        dh_p = nominal_dh.with_deltas(tp[:n_dh], include_gauge=include_gauge)
        dh_m = nominal_dh.with_deltas(tm[:n_dh], include_gauge=include_gauge)
        pp, _, _ = forward_kinematics(q, dh_p)
        pm, _, _ = forward_kinematics(q, dh_m)
        rp = plane_residual(pp, float(tp[n_dh]), float(tp[n_dh + 1]), float(tp[n_dh + 2]))
        rm = plane_residual(pm, float(tm[n_dh]), float(tm[n_dh + 1]), float(tm[n_dh + 2]))
        j_row[k] = (rp - rm) / (2.0 * eps)
    return r0, j_row


def build_jacobian_and_residuals(
    poses: np.ndarray,
    theta_vec: np.ndarray,
    nominal_dh: DHTable,
    include_gauge: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    m = poses.shape[0]
    p = len(theta_vec)
    r = np.zeros(m, dtype=float)
    j_mat = np.zeros((m, p), dtype=float)
    for i in range(m):
        ri, jrow = _jacobian_row(poses[i], theta_vec, nominal_dh, include_gauge=include_gauge)
        r[i] = ri
        j_mat[i, :] = jrow
    return r, j_mat


def observability_metrics(j_mat: np.ndarray) -> tuple[float, float]:
    """Return (condition_number, log_det_JtJ) using column-normalized SVD."""
    col_norms = np.linalg.norm(j_mat, axis=0)
    col_norms = np.where(col_norms > 1e-12, col_norms, 1.0)
    j_scaled = j_mat / col_norms
    s = np.linalg.svd(j_scaled, compute_uv=False)
    s_pos = s[s > 1e-12]
    cond = float(s[0] / s_pos[-1]) if len(s_pos) == j_mat.shape[1] else float("inf")
    log_det = float(np.sum(2.0 * np.log(np.maximum(s, 1e-12))))
    return cond, log_det


def select_d_optimal_poses(
    candidate_poses: np.ndarray,
    n_select: int,
    nominal_dh: DHTable,
    plane_guess: tuple[float, float, float] = (0.0, 0.0, 0.02),
) -> tuple[np.ndarray, np.ndarray]:
    """Greedily select n_select poses maximizing log det(J^T J + eps I) via rank-1 updates."""
    theta0 = np.zeros(len(PARAM_NAMES_11) + 3, dtype=float)
    theta0[-3:] = np.array(plane_guess, dtype=float)
    _, j_all = build_jacobian_and_residuals(candidate_poses, theta0, nominal_dh, include_gauge=False)
    col_scale = np.maximum(np.linalg.norm(j_all, axis=0), 1e-6)
    j_norm = j_all / col_scale

    n_cand, p = j_norm.shape
    inv_info = np.eye(p, dtype=float) * 1e4
    selected_idx: list[int] = []
    remaining = np.ones(n_cand, dtype=bool)

    for _ in range(min(n_select, n_cand)):
        rem_indices = np.flatnonzero(remaining)
        j_rem = j_norm[rem_indices]
        quad = np.einsum("ij,jk,ik->i", j_rem, inv_info, j_rem)
        best_pos = int(np.argmax(quad))
        chosen = int(rem_indices[best_pos])
        selected_idx.append(chosen)
        remaining[chosen] = False

        v = j_norm[chosen]
        inv_v = inv_info @ v
        denom = 1.0 + float(np.dot(v, inv_v))
        inv_info = inv_info - np.outer(inv_v, inv_v) / denom

    idx_arr = np.array(selected_idx, dtype=int)
    return candidate_poses[idx_arr], idx_arr


class PlanarTouchCalibrator:
    """Joint DH + unknown-plane solver supporting weighted/SVD Levenberg-Marquardt
    and unweighted Gauss-Newton baselines.
    """

    def __init__(
        self,
        nominal_dh: DHTable | None = None,
        use_huber: bool = True,
        huber_delta_m: float = 0.00045,
        use_svd_filter: bool = True,
        svd_rel_tol: float = 1e-3,
        include_gauge: bool = False,
        init_lambda: float = 1e-3,
        max_iters: int = 35,
    ) -> None:
        self.nominal_dh = nominal_dh or DHTable.nominal()
        self.use_huber = use_huber
        self.huber_delta_m = huber_delta_m
        self.use_svd_filter = use_svd_filter
        self.svd_rel_tol = svd_rel_tol
        self.include_gauge = include_gauge
        self.init_lambda = init_lambda
        self.max_iters = max_iters

    def calibrate(
        self,
        poses: np.ndarray,
        plane_init: tuple[float, float, float] | None = None,
    ) -> dict[str, object]:
        n_dh = len(PARAM_NAMES_FULL) if self.include_gauge else len(PARAM_NAMES_11)
        theta = np.zeros(n_dh + 3, dtype=float)
        if plane_init is None:
            z_vals = [float(forward_kinematics(q, self.nominal_dh)[0][2]) for q in poses]
            theta[n_dh:] = np.array([0.0, 0.0, float(np.median(z_vals))], dtype=float)
        else:
            theta[n_dh:] = np.array(plane_init, dtype=float)

        lam = self.init_lambda
        weights = np.ones(poses.shape[0], dtype=float)

        for it in range(self.max_iters):
            r, j_mat = build_jacobian_and_residuals(poses, theta, self.nominal_dh, include_gauge=self.include_gauge)
            if self.use_huber and it >= 1:
                scale = max(self.huber_delta_m, 1e-6)
                abs_r = np.abs(r)
                weights = np.where(abs_r <= scale, 1.0, scale / np.maximum(abs_r, 1e-12))
            else:
                weights = np.ones_like(r)

            sqrt_w = np.sqrt(weights)
            rw = sqrt_w * r
            jw = j_mat * sqrt_w[:, None]
            cur_cost = 0.5 * float(np.dot(rw, rw))

            if self.use_svd_filter:
                u, s, vt = np.linalg.svd(jw, full_matrices=False)
                s_max = float(s[0]) if len(s) > 0 else 1.0
                cutoff = self.svd_rel_tol * s_max
                filt = np.where(s > cutoff, s / (s * s + lam), 0.0)
                delta = -(vt.T @ (filt * (u.T @ rw)))
            else:
                jtj = jw.T @ jw
                diag_d = np.maximum(np.diag(jtj), 1e-8)
                lhs = jtj + lam * np.diag(diag_d)
                delta = -np.linalg.solve(lhs, jw.T @ rw)

            max_step = float(np.max(np.abs(delta)))
            if max_step > 0.25:
                delta = delta * (0.25 / max_step)

            theta_try = theta + delta
            r_try, _ = build_jacobian_and_residuals(poses, theta_try, self.nominal_dh, include_gauge=self.include_gauge)
            rw_try = sqrt_w * r_try
            try_cost = 0.5 * float(np.dot(rw_try, rw_try))

            if try_cost < cur_cost:
                rel_imp = (cur_cost - try_cost) / max(cur_cost, 1e-12)
                theta = theta_try
                lam = max(lam * 0.35, 1e-9)
                if np.linalg.norm(delta) < 1e-8 or rel_imp < 1e-9:
                    break
            else:
                lam = min(lam * 4.0, 1e6)

        r_final, j_final = build_jacobian_and_residuals(poses, theta, self.nominal_dh, include_gauge=self.include_gauge)
        cond, log_det = observability_metrics(j_final)
        dh_est = self.nominal_dh.with_deltas(theta[:n_dh], include_gauge=self.include_gauge)
        plane_est = (float(theta[n_dh]), float(theta[n_dh + 1]), float(theta[n_dh + 2]))
        residual_rms_mm = 1000.0 * float(math.sqrt(float(np.mean(r_final * r_final))))
        return {
            "dh_est": dh_est,
            "delta_dh": theta[:n_dh],
            "plane_est": plane_est,
            "residual_rms_mm": residual_rms_mm,
            "jacobian_cond": cond,
            "jacobian_log_det": log_det,
            "weights": weights,
            "iterations": it + 1,
        }


def evaluate_3d_workspace_rmse(
    dh_true: DHTable,
    dh_model: DHTable,
    n_eval: int = 200,
    seed: int = 9999,
) -> dict[str, float]:
    """Evaluate 3D end-effector tip position RMSE and orientation error across held-out poses."""
    rng = np.random.default_rng(seed)
    pos_sq: list[float] = []
    rot_err_deg: list[float] = []
    for _ in range(n_eval):
        q = np.array(
            [
                rng.uniform(-2.8, 2.8),
                rng.uniform(-0.5, 1.2),
                rng.uniform(-2.1, -0.3),
                rng.uniform(-2.0, 2.0),
                rng.uniform(-1.6, 1.6),
                rng.uniform(-3.0, 3.0),
            ],
            dtype=float,
        )
        p_t, r_t, _ = forward_kinematics(q, dh_true)
        p_m, r_m, _ = forward_kinematics(q, dh_model)
        pos_sq.append(float(np.sum((p_t - p_m) ** 2)))
        trace_val = clamp_val((float(np.trace(r_t.T @ r_m)) - 1.0) * 0.5, -1.0, 1.0)
        rot_err_deg.append(math.degrees(math.acos(trace_val)))

    rmse_mm = 1000.0 * math.sqrt(sum(pos_sq) / max(1, len(pos_sq)))
    max_pos_mm = 1000.0 * math.sqrt(max(pos_sq))
    mean_rot_deg = sum(rot_err_deg) / max(1, len(rot_err_deg))
    return {
        "workspace_rmse_mm": round(rmse_mm, 4),
        "workspace_max_err_mm": round(max_pos_mm, 4),
        "workspace_mean_rot_deg": round(mean_rot_deg, 4),
    }
