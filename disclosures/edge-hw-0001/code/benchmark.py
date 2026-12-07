# Copyright 2026 ambientchiefbridge-cmd
# Licensed under the Apache License, Version 2.0 (see repository LICENSE).
"""Deterministic 40-second 3D IMU + delayed UWB/Vision benchmark with 20-sigma multipath outliers."""
from __future__ import annotations

import json
import math
import time
from typing import Any

import numpy as np

from es_ekf import (
    FilterConfig,
    GRAVITY_WORLD,
    NominalState,
    RobustDelayedESEKF,
    quat_angle_error_deg,
    quat_from_rotvec,
    quat_multiply,
    quat_to_rotmat,
)


def _rotmat_to_rotvec(R: np.ndarray) -> np.ndarray:
    tr = max(-1.0, min(3.0, float(np.trace(R))))
    cos_theta = max(-1.0, min(1.0, 0.5 * (tr - 1.0)))
    theta = math.acos(cos_theta)
    if theta < 1e-8:
        return 0.5 * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]], dtype=np.float64)
    denom = 2.0 * math.sin(theta)
    if abs(denom) < 1e-8:
        return np.zeros(3, dtype=np.float64)
    axis = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]], dtype=np.float64) / denom
    return theta * axis


def _euler_to_quat(roll: float, pitch: float, yaw: float) -> np.ndarray:
    qx = quat_from_rotvec(np.array([roll, 0.0, 0.0], dtype=np.float64))
    qy = quat_from_rotvec(np.array([0.0, pitch, 0.0], dtype=np.float64))
    qz = quat_from_rotvec(np.array([0.0, 0.0, yaw], dtype=np.float64))
    return quat_multiply(qz, quat_multiply(qy, qx))


def generate_dataset(duration_s: float = 40.0, dt: float = 0.01, seed: int = 20261207) -> dict[str, Any]:
    """Generate a 3D trajectory with exact IMU samples, delayed out-of-order UWB/Vision, and 20-sigma outliers."""
    rng = np.random.default_rng(seed)
    n_steps = int(round(duration_s / dt))
    ts = np.arange(n_steps + 1, dtype=np.float64) * dt

    # Smooth 3D figure-8 + vertical oscillation trajectory
    omega_traj = 2.0 * math.pi / 20.0
    p_true = np.column_stack([
        6.0 * np.sin(omega_traj * ts),
        3.5 * np.sin(2.0 * omega_traj * ts),
        1.5 + 0.8 * np.sin(0.75 * omega_traj * ts),
    ])
    v_true = np.column_stack([
        6.0 * omega_traj * np.cos(omega_traj * ts),
        7.0 * omega_traj * np.cos(2.0 * omega_traj * ts),
        0.6 * omega_traj * np.cos(0.75 * omega_traj * ts),
    ])
    q_true = np.zeros((n_steps + 1, 4), dtype=np.float64)
    for k, t in enumerate(ts):
        roll = 0.14 * math.sin(0.9 * t)
        pitch = 0.11 * math.cos(0.7 * t)
        yaw = 0.45 * math.sin(0.3 * t)
        q_true[k] = _euler_to_quat(roll, pitch, yaw)

    true_ba = np.array([0.04, -0.03, 0.025], dtype=np.float64)
    true_bg = np.array([-0.002, 0.0018, -0.0015], dtype=np.float64)

    accel_meas = np.zeros((n_steps, 3), dtype=np.float64)
    gyro_meas = np.zeros((n_steps, 3), dtype=np.float64)
    for k in range(n_steps):
        r0 = quat_to_rotmat(q_true[k])
        r1 = quat_to_rotmat(q_true[k + 1])
        w_body = _rotmat_to_rotvec(r0.T @ r1) / dt
        a_world = (v_true[k + 1] - v_true[k]) / dt
        r_mid = 0.5 * (r0 + r1)
        a_body = np.linalg.solve(r_mid, a_world - GRAVITY_WORLD)
        accel_meas[k] = a_body + true_ba + rng.normal(0.0, 0.045, size=3)
        gyro_meas[k] = w_body + true_bg + rng.normal(0.0, 0.004, size=3)

    beacons = np.array(
        [
            [-10.0, -8.0, 0.5],
            [10.0, -8.0, 4.0],
            [10.0, 8.0, 1.0],
            [-10.0, 8.0, 4.5],
        ],
        dtype=np.float64,
    )

    # Queue asynchronous measurements with realistic delays (60-260 ms),
    # 20-sigma to 30-sigma multipath outliers, and occasional intentionally over-stale packets (> 750 ms).
    packets: list[dict[str, Any]] = []
    sigma_uwb = 0.12
    sigma_vis = 0.10

    # UWB at 10 Hz (every 10 IMU steps = 0.10 s)
    for k in range(10, n_steps + 1, 10):
        t_meas = float(ts[k])
        b_idx = (k // 10) % len(beacons)
        beacon = beacons[b_idx]
        true_rng = float(np.linalg.norm(p_true[k] - beacon))
        is_outlier = (k % 80 == 0)  # deterministic 12.5% multipath burst
        is_too_old = (k == 170 or k == 2970)
        if is_outlier:
            # 22-sigma to 28-sigma multipath spike
            spike = float(rng.uniform(22.0, 28.0) * sigma_uwb)
            meas_rng = true_rng + spike
        else:
            meas_rng = true_rng + float(rng.normal(0.0, sigma_uwb))
        delay_s = 0.78 if is_too_old else float(rng.uniform(0.06, 0.26))
        packets.append(
            {
                "kind": "uwb_range",
                "meas_time": t_meas,
                "arrival_time": min(duration_s, t_meas + delay_s),
                "beacon_pos": beacon,
                "measured_range": meas_rng,
                "sigma_range": sigma_uwb,
                "is_outlier": is_outlier,
                "is_too_old": is_too_old,
            }
        )

    # Delayed 3D visual/fiducial pose at 4 Hz (every 25 IMU steps = 0.25 s)
    for k in range(25, n_steps + 1, 25):
        t_meas = float(ts[k])
        is_outlier = (k % 500 == 0)  # 5% vision glitch
        if is_outlier:
            glitch = rng.normal(0.0, 1.0, size=3)
            glitch = glitch / max(1e-9, float(np.linalg.norm(glitch))) * (24.0 * sigma_vis)
            meas_pos = p_true[k] + glitch
        else:
            meas_pos = p_true[k] + rng.normal(0.0, sigma_vis, size=3)
        delay_s = float(rng.uniform(0.08, 0.24))
        packets.append(
            {
                "kind": "pos_3d",
                "meas_time": t_meas,
                "arrival_time": min(duration_s, t_meas + delay_s),
                "measured_pos": meas_pos,
                "sigma_pos": sigma_vis,
                "is_outlier": is_outlier,
                "is_too_old": False,
            }
        )

    packets.sort(key=lambda p: (p["arrival_time"], p["meas_time"]))
    return {
        "dt": dt,
        "ts": ts,
        "p_true": p_true,
        "v_true": v_true,
        "q_true": q_true,
        "accel_meas": accel_meas,
        "gyro_meas": gyro_meas,
        "packets": packets,
    }


def evaluate_mode(name: str, data: dict[str, Any], cfg: FilterConfig | None) -> dict[str, Any]:
    """Run one estimator configuration on the dataset and compute error and integrity metrics."""
    ts = data["ts"]
    dt = float(data["dt"])
    p_true = data["p_true"]
    v_true = data["v_true"]
    q_true = data["q_true"]
    accel_meas = data["accel_meas"]
    gyro_meas = data["gyro_meas"]
    packets = data["packets"]

    init_st = NominalState(
        p=p_true[0].copy() + np.array([0.15, -0.10, 0.05]),
        v=v_true[0].copy(),
        q=q_true[0].copy(),
        b_a=np.zeros(3, dtype=np.float64),
        b_g=np.zeros(3, dtype=np.float64),
    )

    if name == "imu_dead_reckoning":
        # Pure open-loop IMU integration baseline
        dummy_cfg = FilterConfig(use_ring_buffer=False, use_huber_gate=False, use_hard_gate=False)
        flt = RobustDelayedESEKF(init_timestamp_s=0.0, init_state=init_st, config=dummy_cfg)
        p_est = np.zeros_like(p_true)
        v_est = np.zeros_like(v_true)
        q_est = np.zeros_like(q_true)
        p_est[0], v_est[0], q_est[0] = flt.state.p.copy(), flt.state.v.copy(), flt.state.q.copy()
        for k in range(len(accel_meas)):
            flt.propagate_imu(float(ts[k + 1]), accel_meas[k], gyro_meas[k], dt)
            p_est[k + 1], v_est[k + 1], q_est[k + 1] = flt.state.p.copy(), flt.state.v.copy(), flt.state.q.copy()
        return _summarize_errors(name, p_est, v_est, q_est, p_true, v_true, q_true, flt, 0, 0)

    assert cfg is not None
    flt = RobustDelayedESEKF(init_timestamp_s=0.0, init_state=init_st, config=cfg)
    p_est = np.zeros_like(p_true)
    v_est = np.zeros_like(v_true)
    q_est = np.zeros_like(q_true)
    p_est[0], v_est[0], q_est[0] = flt.state.p.copy(), flt.state.v.copy(), flt.state.q.copy()

    pkt_idx = 0
    n_pkts = len(packets)
    outliers_injected = 0
    outliers_rejected = 0

    for k in range(len(accel_meas)):
        t_cur = float(ts[k + 1])
        flt.propagate_imu(t_cur, accel_meas[k], gyro_meas[k], dt)
        while pkt_idx < n_pkts and packets[pkt_idx]["arrival_time"] <= t_cur + 1e-12:
            pkt = packets[pkt_idx]
            pkt_idx += 1
            if pkt["kind"] == "uwb_range":
                res = flt.update_uwb_range(
                    meas_timestamp_s=pkt["meas_time"],
                    beacon_pos=pkt["beacon_pos"],
                    measured_range=pkt["measured_range"],
                    sigma_range=pkt["sigma_range"],
                )
            else:
                res = flt.update_position(
                    meas_timestamp_s=pkt["meas_time"],
                    measured_pos=pkt["measured_pos"],
                    sigma_pos=pkt["sigma_pos"],
                )
            if pkt["is_outlier"] and not pkt["is_too_old"]:
                outliers_injected += 1
                if res["status"].startswith("rejected_hard"):
                    outliers_rejected += 1

        p_est[k + 1] = flt.state.p.copy()
        v_est[k + 1] = flt.state.v.copy()
        q_est[k + 1] = flt.state.q.copy()

    return _summarize_errors(
        name, p_est, v_est, q_est, p_true, v_true, q_true, flt, outliers_injected, outliers_rejected
    )


def _summarize_errors(
    name: str,
    p_est: np.ndarray,
    v_est: np.ndarray,
    q_est: np.ndarray,
    p_true: np.ndarray,
    v_true: np.ndarray,
    q_true: np.ndarray,
    flt: RobustDelayedESEKF,
    outliers_injected: int,
    outliers_rejected: int,
) -> dict[str, Any]:
    pos_err = np.linalg.norm(p_est - p_true, axis=1)
    vel_err = np.linalg.norm(v_est - v_true, axis=1)
    att_err = np.array([quat_angle_error_deg(q_est[i], q_true[i]) for i in range(len(q_true))], dtype=np.float64)
    min_eig = float(np.min(np.linalg.eigvalsh(0.5 * (flt.P + flt.P.T))))
    lats = flt.stats["latencies_ms"]
    return {
        "mode": name,
        "pos_rmse_m": round(float(np.sqrt(np.mean(pos_err ** 2))), 4),
        "pos_max_m": round(float(np.max(pos_err)), 4),
        "vel_rmse_mps": round(float(np.sqrt(np.mean(vel_err ** 2))), 4),
        "att_rmse_deg": round(float(np.sqrt(np.mean(att_err ** 2))), 4),
        "outliers_injected": outliers_injected,
        "outliers_rejected": outliers_rejected,
        "outlier_rejection_pct": round(100.0 * outliers_rejected / max(1, outliers_injected), 2) if outliers_injected else 0.0,
        "accepted_nominal": flt.stats["accepted_nominal"],
        "accepted_huber": flt.stats["accepted_huber"],
        "dropped_too_old": flt.stats["dropped_too_old"],
        "rewinds_executed": flt.stats["rewinds_executed"],
        "max_ring_slots": flt.ring.max_occupancy,
        "min_cov_eig": min_eig,
        "mean_update_ms": round(float(np.mean(lats)), 4) if lats else 0.0,
        "p95_update_ms": round(float(np.percentile(lats, 95)), 4) if lats else 0.0,
    }


def run_benchmark(seed: int = 20261207) -> dict[str, Any]:
    t0 = time.perf_counter()
    data = generate_dataset(duration_s=40.0, dt=0.01, seed=seed)
    modes = {
        "imu_dead_reckoning": None,
        "naive_es_ekf": FilterConfig(use_ring_buffer=False, use_huber_gate=False, use_hard_gate=False),
        "hard_gate_no_rewind": FilterConfig(use_ring_buffer=False, use_huber_gate=False, use_hard_gate=True),
        "proposed_huber_ring_es_ekf": FilterConfig(use_ring_buffer=True, use_huber_gate=True, use_hard_gate=True),
    }
    results = {name: evaluate_mode(name, data, cfg) for name, cfg in modes.items()}
    return {
        "seed": seed,
        "duration_s": 40.0,
        "imu_steps": len(data["accel_meas"]),
        "total_packets": len(data["packets"]),
        "results": results,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


if __name__ == "__main__":
    print(json.dumps(run_benchmark(), indent=2))
