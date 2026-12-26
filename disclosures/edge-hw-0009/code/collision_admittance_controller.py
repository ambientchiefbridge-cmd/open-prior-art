# SPDX-License-Identifier: Apache-2.0
"""Reference implementation: sensorless collision detection and admittance retraction.

Models a 2-DOF planar collaborative robot manipulator with Stribeck joint
friction, model-mismatch disturbance, and unilateral compliant wall contact.
Compares three control/detection modes:
1. raw_current_threshold: gravity-adjusted motor-torque threshold + damped stop.
2. uncompensated_momentum_observer: generalized-momentum observer without
   Stribeck friction compensation + fixed threshold + damped stop.
3. friction_aware_momentum_admittance: Stribeck-compensated generalized-momentum
   observer + velocity/acceleration-aware threshold + overdamped admittance
   retraction controller.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any

import numpy as np


@dataclass(frozen=True)
class ArmParams:
    """Physical and friction parameters for a 2-DOF planar manipulator."""

    m1: float = 2.4
    m2: float = 1.6
    l1: float = 0.45
    l2: float = 0.38
    lc1: float = 0.225
    lc2: float = 0.19
    g: float = 9.81
    tau_max: tuple[float, float] = (38.0, 22.0)
    f_c: tuple[float, float] = (1.8, 1.1)
    f_s: tuple[float, float] = (2.8, 1.7)
    v_s: float = 0.08
    f_v: tuple[float, float] = (1.2, 0.7)
    v_eps: float = 0.02
    friction_model_scale: float = 0.92
    tau_noise_std: float = 0.06
    dt: float = 0.001
    i1: float = field(init=False)
    i2: float = field(init=False)
    a1: float = field(init=False)
    a2: float = field(init=False)
    a3: float = field(init=False)

    def __post_init__(self) -> None:
        if self.m1 <= 0.0 or self.m2 <= 0.0 or self.l1 <= 0.0 or self.l2 <= 0.0:
            raise ValueError("masses and lengths must be positive")
        if self.dt <= 0.0 or self.v_s <= 0.0 or self.v_eps <= 0.0:
            raise ValueError("dt, v_s, and v_eps must be positive")
        if self.tau_max[0] <= 0.0 or self.tau_max[1] <= 0.0:
            raise ValueError("tau_max entries must be positive")
        if self.tau_noise_std < 0.0:
            raise ValueError("tau_noise_std must be >= 0")
        i1 = self.m1 * (self.l1 ** 2) / 12.0
        i2 = self.m2 * (self.l2 ** 2) / 12.0
        object.__setattr__(self, "i1", i1)
        object.__setattr__(self, "i2", i2)
        object.__setattr__(self, "a1", i1 + self.m1 * self.lc1 ** 2 + i2 + self.m2 * (self.l1 ** 2 + self.lc2 ** 2))
        object.__setattr__(self, "a2", self.m2 * self.l1 * self.lc2)
        object.__setattr__(self, "a3", i2 + self.m2 * self.lc2 ** 2)


@dataclass(frozen=True)
class ContactWall:
    """Unilateral planar obstacle parameterized by anchor point and outward normal."""

    point: tuple[float, float]
    normal: tuple[float, float]
    stiffness_n_per_m: float
    damping_ns_per_m: float

    def __post_init__(self) -> None:
        nrm = math.hypot(self.normal[0], self.normal[1])
        if nrm <= 1e-9:
            raise ValueError("wall normal must be non-zero")
        if self.stiffness_n_per_m < 0.0 or self.damping_ns_per_m < 0.0:
            raise ValueError("wall stiffness and damping must be >= 0")


def mass_matrix(q: np.ndarray, p: ArmParams) -> np.ndarray:
    c2 = math.cos(float(q[1]))
    m11 = p.a1 + 2.0 * p.a2 * c2
    m12 = p.a3 + p.a2 * c2
    return np.array([[m11, m12], [m12, p.a3]], dtype=float)


def coriolis_matrix(q: np.ndarray, qd: np.ndarray, p: ArmParams) -> np.ndarray:
    h = -p.a2 * math.sin(float(q[1]))
    w1, w2 = float(qd[0]), float(qd[1])
    return np.array([[h * w2, h * (w1 + w2)], [-h * w1, 0.0]], dtype=float)


def gravity_vector(q: np.ndarray, p: ArmParams) -> np.ndarray:
    c1 = math.cos(float(q[0]))
    c12 = math.cos(float(q[0] + q[1]))
    g2 = p.m2 * p.lc2 * p.g * c12
    g1 = (p.m1 * p.lc1 + p.m2 * p.l1) * p.g * c1 + g2
    return np.array([g1, g2], dtype=float)


def stribeck_friction(qd: np.ndarray, p: ArmParams, scale: float = 1.0) -> np.ndarray:
    fc = np.array(p.f_c, dtype=float)
    fs = np.array(p.f_s, dtype=float)
    fv = np.array(p.f_v, dtype=float)
    sgn = np.tanh(qd / p.v_eps)
    stribeck = fc + (fs - fc) * np.exp(-((qd / p.v_s) ** 2))
    return scale * (stribeck * sgn + fv * qd)


def forward_kinematics(q: np.ndarray, p: ArmParams) -> np.ndarray:
    q1, q12 = float(q[0]), float(q[0] + q[1])
    return np.array(
        [p.l1 * math.cos(q1) + p.l2 * math.cos(q12), p.l1 * math.sin(q1) + p.l2 * math.sin(q12)],
        dtype=float,
    )


def jacobian(q: np.ndarray, p: ArmParams) -> np.ndarray:
    s1, c1 = math.sin(float(q[0])), math.cos(float(q[0]))
    s12, c12 = math.sin(float(q[0] + q[1])), math.cos(float(q[0] + q[1]))
    return np.array(
        [
            [-p.l1 * s1 - p.l2 * s12, -p.l2 * s12],
            [p.l1 * c1 + p.l2 * c12, p.l2 * c12],
        ],
        dtype=float,
    )


def contact_force_and_torque(
    q: np.ndarray,
    qd: np.ndarray,
    wall: ContactWall | None,
    p: ArmParams,
) -> tuple[float, float, np.ndarray]:
    """Return (normal_force_n, penetration_m, external_joint_torque_nm)."""
    if wall is None:
        return 0.0, 0.0, np.zeros(2, dtype=float)
    pt = np.array(wall.point, dtype=float)
    n = np.array(wall.normal, dtype=float)
    n = n / float(np.linalg.norm(n))
    pos = forward_kinematics(q, p)
    signed_dist = float(np.dot(pos - pt, n))
    if signed_dist >= 0.0:
        return 0.0, 0.0, np.zeros(2, dtype=float)
    pen = -signed_dist
    jac = jacobian(q, p)
    v_n = float(np.dot(jac @ qd, n))
    f_n = max(0.0, wall.stiffness_n_per_m * pen - wall.damping_ns_per_m * v_n)
    tau_ext = jac.T @ (f_n * n)
    return f_n, pen, tau_ext


def _accel(
    q: np.ndarray,
    qd: np.ndarray,
    tau_cmd: np.ndarray,
    tau_ext: np.ndarray,
    p: ArmParams,
) -> np.ndarray:
    m_mat = mass_matrix(q, p)
    c_mat = coriolis_matrix(q, qd, p)
    g_vec = gravity_vector(q, p)
    fric = stribeck_friction(qd, p, scale=1.0)
    rhs = tau_cmd + tau_ext - c_mat @ qd - g_vec - fric
    return np.linalg.solve(m_mat, rhs)


def step_plant_rk4(
    q: np.ndarray,
    qd: np.ndarray,
    tau_cmd: np.ndarray,
    wall: ContactWall | None,
    p: ArmParams,
) -> tuple[np.ndarray, np.ndarray]:
    """Advance manipulator dynamics by p.dt using 4th-order Runge-Kutta."""
    dt = p.dt

    def deriv(state_q: np.ndarray, state_qd: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        _, _, t_ext = contact_force_and_torque(state_q, state_qd, wall, p)
        return state_qd, _accel(state_q, state_qd, tau_cmd, t_ext, p)

    k1q, k1v = deriv(q, qd)
    k2q, k2v = deriv(q + 0.5 * dt * k1q, qd + 0.5 * dt * k1v)
    k3q, k3v = deriv(q + 0.5 * dt * k2q, qd + 0.5 * dt * k2v)
    k4q, k4v = deriv(q + dt * k3q, qd + dt * k3v)
    q_next = q + (dt / 6.0) * (k1q + 2.0 * k2q + 2.0 * k3q + k4q)
    qd_next = qd + (dt / 6.0) * (k1v + 2.0 * k2v + 2.0 * k3v + k4v)
    return q_next, qd_next


class MomentumResidualObserver:
    """De Luca generalized-momentum observer with optional Stribeck compensation."""

    def __init__(
        self,
        p: ArmParams,
        q0: np.ndarray,
        qd0: np.ndarray,
        gain_ko: tuple[float, float] = (55.0, 60.0),
        filter_alpha: float = 0.35,
        compensate_friction: bool = True,
    ) -> None:
        if gain_ko[0] <= 0.0 or gain_ko[1] <= 0.0:
            raise ValueError("observer gains must be positive")
        if not (0.0 < filter_alpha <= 1.0):
            raise ValueError("filter_alpha must be in (0, 1]")
        self.p = p
        self.ko = np.array(gain_ko, dtype=float)
        self.filter_alpha = filter_alpha
        self.compensate_friction = compensate_friction
        self.p0 = mass_matrix(q0, p) @ qd0
        self.integral = np.zeros(2, dtype=float)
        self.r_raw = np.zeros(2, dtype=float)
        self.r_filt = np.zeros(2, dtype=float)
        self._prev_u: np.ndarray | None = None

    def update(self, q: np.ndarray, qd: np.ndarray, tau_meas: np.ndarray) -> np.ndarray:
        dt = self.p.dt
        p_cur = mass_matrix(q, self.p) @ qd
        c_mat = coriolis_matrix(q, qd, self.p)
        g_vec = gravity_vector(q, self.p)
        fric_hat = stribeck_friction(qd, self.p, scale=self.p.friction_model_scale) if self.compensate_friction else np.zeros(2, dtype=float)
        # p_dot = tau_cmd + C^T qd - g - fric + tau_ext
        u = tau_meas + c_mat.T @ qd - g_vec - fric_hat
        if self._prev_u is None:
            self._prev_u = u.copy()
        u_mid = 0.5 * (self._prev_u + u)
        self._prev_u = u.copy()

        # Trapezoidal integration of (u + r_raw) gives unconditionally stable residual tracking.
        half_k_dt = 0.5 * self.ko * dt
        num = self.ko * ((p_cur - self.p0) - (self.integral + dt * u_mid + 0.5 * dt * self.r_raw))
        r_new = num / (1.0 + half_k_dt)
        self.integral = self.integral + dt * u_mid + 0.5 * dt * (self.r_raw + r_new)
        self.r_raw = r_new
        self.r_filt = (1.0 - self.filter_alpha) * self.r_filt + self.filter_alpha * r_new
        return self.r_filt.copy()


class FrictionAwareThreshold:
    """Dynamic joint-residual threshold tracking breakaway, viscous, and inertial uncertainty."""

    def __init__(
        self,
        base_nm: tuple[float, float] = (0.55, 0.35),
        c_brk_nm: tuple[float, float] = (0.35, 0.22),
        v_brk: float = 0.14,
        c_visc: tuple[float, float] = (0.14, 0.09),
        c_acc: tuple[float, float] = (0.015, 0.01),
        confirm_samples: int = 2,
        fast_edge_ratio: float = 1.65,
    ) -> None:
        if confirm_samples < 1:
            raise ValueError("confirm_samples must be >= 1")
        self.base = np.array(base_nm, dtype=float)
        self.c_brk = np.array(c_brk_nm, dtype=float)
        self.v_brk = v_brk
        self.c_visc = np.array(c_visc, dtype=float)
        self.c_acc = np.array(c_acc, dtype=float)
        self.confirm_samples = confirm_samples
        self.fast_edge_ratio = fast_edge_ratio
        self._streak = 0

    def threshold(self, qd: np.ndarray, qdd_ref: np.ndarray) -> np.ndarray:
        return (
            self.base
            + self.c_brk * np.exp(-((qd / self.v_brk) ** 2))
            + self.c_visc * np.abs(qd)
            + self.c_acc * np.abs(qdd_ref)
        )

    def check(self, residual: np.ndarray, qd: np.ndarray, qdd_ref: np.ndarray) -> tuple[bool, float]:
        th = self.threshold(qd, qdd_ref)
        ratio = float(np.max(np.abs(residual) / th))
        if ratio >= self.fast_edge_ratio:
            self._streak += 1
            return True, ratio
        if ratio >= 1.0:
            self._streak += 1
            return self._streak >= self.confirm_samples, ratio
        self._streak = 0
        return False, ratio


class AdmittanceRetractionController:
    """Critically/overdamped joint retraction law triggered immediately on impact."""

    def __init__(
        self,
        retract_rad: float = 0.22,
        omega_n: float = 18.0,
        zeta: float = 1.25,
        kp_track: float = 180.0,
        kd_track: float = 28.0,
    ) -> None:
        if zeta < 1.0:
            raise ValueError("zeta must be >= 1.0 for zero-overshoot retraction")
        self.retract_rad = retract_rad
        self.omega_n = omega_n
        self.zeta = zeta
        self.kp_track = kp_track
        self.kd_track = kd_track
        self.active = False
        self.q_target = np.zeros(2, dtype=float)
        self.q_cmd = np.zeros(2, dtype=float)
        self.qd_cmd = np.zeros(2, dtype=float)

    def engage(self, q: np.ndarray, qd: np.ndarray, residual: np.ndarray) -> None:
        self.active = True
        norm_r = float(np.linalg.norm(residual))
        recoil_dir = residual / norm_r if norm_r > 1e-6 else -np.sign(qd)
        if float(np.linalg.norm(recoil_dir)) < 1e-6:
            recoil_dir = np.array([-1.0, 1.0], dtype=float) / math.sqrt(2.0)
        self.q_target = q + self.retract_rad * recoil_dir
        self.q_cmd = q.copy()
        self.qd_cmd = qd.copy()

    def compute_torque(self, q: np.ndarray, qd: np.ndarray, p: ArmParams) -> np.ndarray:
        # Overdamped reference filter produces monotonic retraction with zero overshoot.
        qdd_ref = (self.omega_n ** 2) * (self.q_target - self.q_cmd) - 2.0 * self.zeta * self.omega_n * self.qd_cmd
        self.qd_cmd = self.qd_cmd + p.dt * qdd_ref
        self.q_cmd = self.q_cmd + p.dt * self.qd_cmd
        m_mat = mass_matrix(q, p)
        g_vec = gravity_vector(q, p)
        fric_hat = stribeck_friction(qd, p, scale=p.friction_model_scale)
        tau = m_mat @ qdd_ref + g_vec + fric_hat + self.kp_track * (self.q_cmd - q) + self.kd_track * (self.qd_cmd - qd)
        lim = np.array(p.tau_max, dtype=float)
        return np.clip(tau, -lim, lim)


def _trajectory_ref(scenario: str, t: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return smooth desired (q_d, qd_d, qdd_d) for each deterministic scenario."""
    if scenario == "aggressive_free_space":
        w1, w2 = 3.2, 4.1
        q_d = np.array([0.45 + 0.55 * math.sin(w1 * t), 0.75 + 0.45 * math.sin(w2 * t + 0.4)], dtype=float)
        qd_d = np.array([0.55 * w1 * math.cos(w1 * t), 0.45 * w2 * math.cos(w2 * t + 0.4)], dtype=float)
        qdd_d = np.array([-0.55 * (w1 ** 2) * math.sin(w1 * t), -0.45 * (w2 ** 2) * math.sin(w2 * t + 0.4)], dtype=float)
        return q_d, qd_d, qdd_d
    if scenario == "slow_rigid_collision":
        # Slow sweep in +q1 toward a rigid vertical wall placed at x = 0.61 m.
        v1, v2 = 0.28, 0.0
        q_d = np.array([0.32 + v1 * t, 0.72 + v2 * t], dtype=float)
        qd_d = np.array([v1, v2], dtype=float)
        qdd_d = np.zeros(2, dtype=float)
        return q_d, qd_d, qdd_d
    if scenario == "fast_compliant_collision":
        # Faster sweep into a compliant obstacle placed at x = 0.58 m.
        v1, v2 = 0.95, 0.0
        q_d = np.array([0.28 + v1 * t, 0.68 + v2 * t], dtype=float)
        qd_d = np.array([v1, v2], dtype=float)
        qdd_d = np.zeros(2, dtype=float)
        return q_d, qd_d, qdd_d
    raise ValueError(f"unknown scenario: {scenario!r}")


def _scenario_wall(scenario: str) -> ContactWall | None:
    if scenario == "aggressive_free_space":
        return None
    if scenario == "slow_rigid_collision":
        # Arm at q=(0.32, 0.72) has x ~ 0.616 m, moving in -x as q1 increases!
        # Wall blocks motion at x = 0.56 m with outward normal (+1, 0).
        return ContactWall(point=(0.56, 0.0), normal=(1.0, 0.0), stiffness_n_per_m=4000.0, damping_ns_per_m=28.0)
    if scenario == "fast_compliant_collision":
        return ContactWall(point=(0.52, 0.0), normal=(1.0, 0.0), stiffness_n_per_m=1800.0, damping_ns_per_m=20.0)
    raise ValueError(f"unknown scenario: {scenario!r}")


def _scenario_duration(scenario: str) -> float:
    return 2.0 if scenario == "aggressive_free_space" else 1.5


def simulate_scenario(
    scenario: str,
    controller_mode: str,
    seed: int = 20261226,
    params: ArmParams | None = None,
) -> dict[str, Any]:
    """Run closed-loop simulation for one scenario and controller mode."""
    p = params or ArmParams()
    if controller_mode not in (
        "raw_current_threshold",
        "uncompensated_momentum_observer",
        "friction_aware_momentum_admittance",
    ):
        raise ValueError(f"unknown controller_mode: {controller_mode!r}")

    rng = np.random.default_rng(seed)
    wall = _scenario_wall(scenario)
    duration = _scenario_duration(scenario)
    steps = int(round(duration / p.dt))

    q0, qd0, _ = _trajectory_ref(scenario, 0.0)
    q = q0.copy()
    qd = qd0.copy()
    lim = np.array(p.tau_max, dtype=float)

    # Calibrated thresholds (~10% margin above aggressive free-space peaks) ensuring
    # zero false trips across aggressive free-space motion:
    # - raw_current_threshold monitors |tau_meas - g(q)| (free-space peak ~7.49/3.69 Nm).
    # - uncompensated_momentum_observer omits Stribeck compensation (peak ~3.90/2.41 Nm).
    raw_th = np.array([8.25, 4.10], dtype=float)
    uncomp_th = np.array([4.30, 2.65], dtype=float)

    observer = MomentumResidualObserver(
        p=p,
        q0=q,
        qd0=qd,
        compensate_friction=(controller_mode == "friction_aware_momentum_admittance"),
    )
    dyn_th = FrictionAwareThreshold()
    admittance = AdmittanceRetractionController()

    kp = np.array([170.0, 110.0], dtype=float)
    kd = np.array([24.0, 16.0], dtype=float)

    detected = False
    first_contact_t: float | None = None
    detect_t: float | None = None
    clearance_t: float | None = None
    cleared_once = False
    reimpact_count = 0
    in_contact_prev = False
    false_trips = 0
    peak_force_n = 0.0
    peak_penetration_m = 0.0
    contact_impulse_ns = 0.0
    peak_ratio = 0.0
    max_abs_torque = 0.0
    uncomp_streak = 0
    raw_streak = 0

    for k in range(steps):
        t = k * p.dt
        q_d, qd_d, qdd_d = _trajectory_ref(scenario, t)
        f_n, pen, _ = contact_force_and_torque(q, qd, wall, p)
        in_contact = f_n > 0.25

        if in_contact and first_contact_t is None:
            first_contact_t = t
        if detected and not in_contact and first_contact_t is not None and clearance_t is None:
            clearance_t = t
            cleared_once = True
        if cleared_once and in_contact and not in_contact_prev:
            reimpact_count += 1
        in_contact_prev = in_contact

        peak_force_n = max(peak_force_n, f_n)
        peak_penetration_m = max(peak_penetration_m, pen)
        contact_impulse_ns += f_n * p.dt

        if not detected:
            m_mat = mass_matrix(q, p)
            c_mat = coriolis_matrix(q, qd, p)
            g_vec = gravity_vector(q, p)
            ff_fric = stribeck_friction(qd, p, scale=p.friction_model_scale)
            tau_cmd = m_mat @ qdd_d + c_mat @ qd_d + g_vec + ff_fric + kp * (q_d - q) + kd * (qd_d - qd)
            tau_cmd = np.clip(tau_cmd, -lim, lim)
        elif controller_mode == "friction_aware_momentum_admittance":
            tau_cmd = admittance.compute_torque(q, qd, p)
        else:
            # Baseline damped hold/brake stop after collision detection.
            g_vec = gravity_vector(q, p)
            tau_cmd = np.clip(g_vec - np.array([28.0, 18.0]) * qd, -lim, lim)

        max_abs_torque = max(max_abs_torque, float(np.max(np.abs(tau_cmd))))
        noise = rng.normal(0.0, p.tau_noise_std, size=2)
        tau_meas = tau_cmd + noise

        if controller_mode == "raw_current_threshold":
            dev = np.abs(tau_meas - gravity_vector(q, p))
            ratio = float(np.max(dev / raw_th))
            peak_ratio = max(peak_ratio, ratio)
            raw_streak = raw_streak + 1 if ratio >= 1.0 else 0
            tripped = (not detected) and (raw_streak >= 2)
        elif controller_mode == "uncompensated_momentum_observer":
            r_filt = observer.update(q, qd, tau_meas)
            ratio = float(np.max(np.abs(r_filt) / uncomp_th))
            peak_ratio = max(peak_ratio, ratio)
            uncomp_streak = uncomp_streak + 1 if ratio >= 1.0 else 0
            tripped = (not detected) and (uncomp_streak >= 2)
        else:
            r_filt = observer.update(q, qd, tau_meas)
            hit, ratio = dyn_th.check(r_filt, qd, qdd_d)
            peak_ratio = max(peak_ratio, ratio)
            tripped = (not detected) and hit

        if tripped:
            if wall is None:
                false_trips += 1
            else:
                detected = True
                detect_t = t
                if controller_mode == "friction_aware_momentum_admittance":
                    admittance.engage(q, qd, r_filt)

        q, qd = step_plant_rk4(q, qd, tau_cmd, wall, p)

    detect_latency_ms = None
    if first_contact_t is not None and detect_t is not None:
        detect_latency_ms = round((detect_t - first_contact_t) * 1000.0, 2)
    clearance_time_ms = None
    if detect_t is not None and clearance_t is not None:
        clearance_time_ms = round((clearance_t - detect_t) * 1000.0, 2)

    return {
        "scenario": scenario,
        "controller_mode": controller_mode,
        "false_trips": false_trips,
        "detected": detected,
        "detection_latency_ms": detect_latency_ms,
        "peak_contact_force_n": round(peak_force_n, 2),
        "peak_penetration_mm": round(peak_penetration_m * 1000.0, 2),
        "contact_impulse_ns": round(contact_impulse_ns, 3),
        "clearance_time_ms": clearance_time_ms,
        "reimpact_count": reimpact_count,
        "peak_threshold_ratio": round(peak_ratio, 3),
        "max_abs_torque_nm": round(max_abs_torque, 2),
        "states_finite": bool(np.all(np.isfinite(q)) and np.all(np.isfinite(qd))),
    }
