# Copyright 2026 ambientchiefbridge-cmd
# Licensed under the Apache License, Version 2.0 (see repository LICENSE).
"""15-DOF Error-State Extended Kalman Filter with Huber-Mahalanobis Gating and Ring Buffer.

Supports high-rate IMU propagation, asynchronous delayed scalar UWB range and 3D
position updates via fixed-capacity circular state ring buffer with chronological
rewind-and-replay, two-tier Huber/hard Mahalanobis innovation gating, Joseph-form
covariance updates, and an anti-lockout covariance recovery watchdog.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
import time
from typing import Any

import numpy as np


GRAVITY_WORLD = np.array([0.0, 0.0, -9.80665], dtype=np.float64)


def skew(v: np.ndarray) -> np.ndarray:
    """Return 3x3 skew-symmetric matrix [v]_x."""
    x, y, z = float(v[0]), float(v[1]), float(v[2])
    return np.array(
        [
            [0.0, -z, y],
            [z, 0.0, -x],
            [-y, x, 0.0],
        ],
        dtype=np.float64,
    )


def quat_normalize(q: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(q))
    if norm <= 1e-15:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    qn = q / norm
    if qn[0] < 0.0:
        qn = -qn
    return qn


def quat_multiply(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product q1 (*) q2 for [w, x, y, z] quaternions."""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )


def quat_conjugate(q: np.ndarray) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float64)


def quat_from_rotvec(rv: np.ndarray) -> np.ndarray:
    """Exponential map so(3) -> Unit Quaternion."""
    theta = float(np.linalg.norm(rv))
    if theta < 1e-8:
        half = 0.5 * rv
        return quat_normalize(np.array([1.0, half[0], half[1], half[2]], dtype=np.float64))
    half_theta = 0.5 * theta
    axis = rv / theta
    s = math.sin(half_theta)
    return quat_normalize(
        np.array([math.cos(half_theta), axis[0] * s, axis[1] * s, axis[2] * s], dtype=np.float64)
    )


def rotvec_to_rotmat(rv: np.ndarray) -> np.ndarray:
    """Rodrigues formula SO(3) exponential map."""
    theta = float(np.linalg.norm(rv))
    k = skew(rv)
    if theta < 1e-8:
        return np.eye(3, dtype=np.float64) + k + 0.5 * (k @ k)
    k_unit = k / theta
    return (
        np.eye(3, dtype=np.float64)
        + math.sin(theta) * k_unit
        + (1.0 - math.cos(theta)) * (k_unit @ k_unit)
    )


def quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    """Active rotation matrix R(q) mapping body-frame vectors to world frame."""
    w, x, y, z = quat_normalize(q)
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def quat_angle_error_deg(q_est: np.ndarray, q_true: np.ndarray) -> float:
    """Geodesic rotation error in degrees between two unit quaternions."""
    dq = quat_multiply(quat_conjugate(quat_normalize(q_true)), quat_normalize(q_est))
    w = max(-1.0, min(1.0, abs(float(dq[0]))))
    return math.degrees(2.0 * math.acos(w))


@dataclass
class NominalState:
    """16-scalar nominal navigation state (p, v, q, b_a, b_g)."""

    p: np.ndarray
    v: np.ndarray
    q: np.ndarray
    b_a: np.ndarray
    b_g: np.ndarray

    def copy(self) -> NominalState:
        return NominalState(
            p=self.p.copy(),
            v=self.v.copy(),
            q=self.q.copy(),
            b_a=self.b_a.copy(),
            b_g=self.b_g.copy(),
        )


@dataclass
class FilterConfig:
    """Noise, ring-buffer, and Huber-Mahalanobis gating parameters."""

    ring_capacity: int = 64
    sigma_accel_noise: float = 0.08
    sigma_gyro_noise: float = 0.008
    sigma_accel_walk: float = 0.004
    sigma_gyro_walk: float = 0.0005
    huber_delta: float = 2.0
    hard_gate_gamma: float = 6.0
    lockout_limit: int = 8
    lockout_inflate_factor: float = 1.50
    max_cov_diag: float = 25.0
    use_ring_buffer: bool = True
    use_huber_gate: bool = True
    use_hard_gate: bool = True


@dataclass
class AttachedMeasurement:
    """Accepted measurement stored inside a ring slot for chronological replay."""

    timestamp_s: float
    kind: str  # "uwb_range" or "pos_3d"
    payload: dict[str, Any]
    order_seq: int


@dataclass
class RingSlot:
    """Fixed-schema circular buffer slot."""

    timestamp_s: float
    imu_from_prev: tuple[np.ndarray, np.ndarray, float] | None
    post_state: NominalState
    post_cov: np.ndarray
    measurements: list[AttachedMeasurement] = field(default_factory=list)


class StateRingBuffer:
    """Fixed-capacity circular buffer enabling out-of-order rewind-and-replay."""

    def __init__(self, capacity: int, init_timestamp_s: float, init_state: NominalState, init_cov: np.ndarray) -> None:
        if capacity < 4:
            raise ValueError("ring capacity must be >= 4")
        self.capacity = capacity
        self.slots: deque[RingSlot] = deque()
        self.tail_anchor_state: NominalState | None = None
        self.tail_anchor_cov: np.ndarray | None = None
        self.max_occupancy = 0
        self._push_slot(
            RingSlot(
                timestamp_s=float(init_timestamp_s),
                imu_from_prev=None,
                post_state=init_state.copy(),
                post_cov=init_cov.copy(),
            )
        )

    def _push_slot(self, slot: RingSlot) -> None:
        if len(self.slots) == self.capacity:
            evicted = self.slots.popleft()
            self.tail_anchor_state = evicted.post_state.copy()
            self.tail_anchor_cov = evicted.post_cov.copy()
        self.slots.append(slot)
        self.max_occupancy = max(self.max_occupancy, len(self.slots))

    def oldest_timestamp(self) -> float:
        return self.slots[0].timestamp_s

    def newest_timestamp(self) -> float:
        return self.slots[-1].timestamp_s

    def find_target_index(self, meas_timestamp_s: float, max_gap_s: float = 0.02) -> int | None:
        """Locate closest ring slot index for meas_timestamp_s, or None if too old."""
        if meas_timestamp_s < self.slots[0].timestamp_s - max_gap_s:
            return None
        best_idx = 0
        best_dist = abs(self.slots[0].timestamp_s - meas_timestamp_s)
        for idx in range(1, len(self.slots)):
            dist = abs(self.slots[idx].timestamp_s - meas_timestamp_s)
            if dist <= best_dist:
                best_dist = dist
                best_idx = idx
            else:
                break
        if best_dist > max_gap_s and meas_timestamp_s < self.slots[0].timestamp_s:
            return None
        return best_idx


class RobustInnovationGate:
    """Two-tier Huber-weighted and hard Mahalanobis innovation gate with anti-lockout watchdog."""

    def __init__(self, cfg: FilterConfig) -> None:
        self.cfg = cfg
        self.consecutive_rejections = 0
        self.watchdog_triggers = 0

    def evaluate(
        self,
        innovation: np.ndarray,
        S: np.ndarray,
        is_replay: bool = False,
    ) -> dict[str, Any]:
        dim = int(innovation.shape[0])
        try:
            s_inv_y = np.linalg.solve(S, innovation)
            quad = max(0.0, float(innovation.T @ s_inv_y))
        except np.linalg.LinAlgError:
            quad = float("inf")
        d_m = math.sqrt(quad / max(1, dim))

        if not self.cfg.use_hard_gate and not self.cfg.use_huber_gate:
            return {
                "accepted": True,
                "weight": 1.0,
                "d_mahal": d_m,
                "status": "accepted_ungated",
                "watchdog_inflate": False,
            }

        if self.cfg.use_hard_gate and d_m > self.cfg.hard_gate_gamma:
            watchdog_inflate = False
            if not is_replay:
                self.consecutive_rejections += 1
                if self.consecutive_rejections >= self.cfg.lockout_limit:
                    self.consecutive_rejections = 0
                    self.watchdog_triggers += 1
                    watchdog_inflate = True
            return {
                "accepted": False,
                "weight": 0.0,
                "d_mahal": d_m,
                "status": "rejected_hard_watchdog" if watchdog_inflate else "rejected_hard",
                "watchdog_inflate": watchdog_inflate,
            }

        if not is_replay:
            self.consecutive_rejections = 0

        if self.cfg.use_huber_gate and d_m > self.cfg.huber_delta:
            weight = self.cfg.huber_delta / max(1e-12, d_m)
            return {
                "accepted": True,
                "weight": float(weight),
                "d_mahal": d_m,
                "status": "accepted_huber",
                "watchdog_inflate": False,
            }

        return {
            "accepted": True,
            "weight": 1.0,
            "d_mahal": d_m,
            "status": "accepted_nominal",
            "watchdog_inflate": False,
        }


class RobustDelayedESEKF:
    """15-DOF ES-EKF supporting delayed measurements via ring-buffer rewind and Huber gating."""

    def __init__(
        self,
        init_timestamp_s: float = 0.0,
        init_state: NominalState | None = None,
        init_cov: np.ndarray | None = None,
        config: FilterConfig | None = None,
    ) -> None:
        self.cfg = config or FilterConfig()
        if init_state is None:
            self.state = NominalState(
                p=np.zeros(3, dtype=np.float64),
                v=np.zeros(3, dtype=np.float64),
                q=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
                b_a=np.zeros(3, dtype=np.float64),
                b_g=np.zeros(3, dtype=np.float64),
            )
        else:
            self.state = init_state.copy()

        if init_cov is None:
            diag = np.array(
                [0.25] * 3 + [0.15] * 3 + [0.05] * 3 + [0.02] * 3 + [0.005] * 3,
                dtype=np.float64,
            )
            self.P = np.diag(diag)
        else:
            self.P = 0.5 * (init_cov + init_cov.T)

        self.timestamp_s = float(init_timestamp_s)
        self.gate = RobustInnovationGate(self.cfg)
        self.ring = StateRingBuffer(
            capacity=self.cfg.ring_capacity,
            init_timestamp_s=self.timestamp_s,
            init_state=self.state,
            init_cov=self.P,
        )
        self._seq_counter = 0

        # Telemetry counters
        self.stats: dict[str, Any] = {
            "imu_steps": 0,
            "updates_total": 0,
            "accepted_nominal": 0,
            "accepted_huber": 0,
            "accepted_ungated": 0,
            "rejected_hard": 0,
            "dropped_too_old": 0,
            "rewinds_executed": 0,
            "max_replay_depth": 0,
            "latencies_ms": [],
        }

    def _propagate_pair(
        self,
        st: NominalState,
        P: np.ndarray,
        accel_meas: np.ndarray,
        gyro_meas: np.ndarray,
        dt: float,
    ) -> tuple[NominalState, np.ndarray]:
        a_b = accel_meas - st.b_a
        w_b = gyro_meas - st.b_g

        dq = quat_from_rotvec(w_b * dt)
        q_next = quat_normalize(quat_multiply(st.q, dq))

        r_cur = quat_to_rotmat(st.q)
        r_nxt = quat_to_rotmat(q_next)
        a_world = 0.5 * (r_cur + r_nxt) @ a_b + GRAVITY_WORLD

        p_next = st.p + st.v * dt + 0.5 * a_world * (dt * dt)
        v_next = st.v + a_world * dt

        nxt = NominalState(
            p=p_next,
            v=v_next,
            q=q_next,
            b_a=st.b_a.copy(),
            b_g=st.b_g.copy(),
        )

        # Error-state discrete Jacobian F_x (Solà 2017 right-multiplicative convention)
        F = np.eye(15, dtype=np.float64)
        F[0:3, 3:6] = np.eye(3, dtype=np.float64) * dt
        F[3:6, 6:9] = -(r_cur @ skew(a_b)) * dt
        F[3:6, 9:12] = -r_cur * dt
        F[6:9, 6:9] = rotvec_to_rotmat(-w_b * dt)
        F[6:9, 12:15] = -np.eye(3, dtype=np.float64) * dt

        Q = np.zeros((15, 15), dtype=np.float64)
        Q[0:3, 0:3] = np.eye(3, dtype=np.float64) * (1e-9 * dt)
        Q[3:6, 3:6] = np.eye(3, dtype=np.float64) * ((self.cfg.sigma_accel_noise ** 2) * (dt ** 2))
        Q[6:9, 6:9] = np.eye(3, dtype=np.float64) * ((self.cfg.sigma_gyro_noise ** 2) * (dt ** 2))
        Q[9:12, 9:12] = np.eye(3, dtype=np.float64) * ((self.cfg.sigma_accel_walk ** 2) * dt)
        Q[12:15, 12:15] = np.eye(3, dtype=np.float64) * ((self.cfg.sigma_gyro_walk ** 2) * dt)

        P_next = F @ P @ F.T + Q
        P_next = 0.5 * (P_next + P_next.T)
        return nxt, P_next

    def propagate_imu(
        self,
        timestamp_s: float,
        accel_meas: np.ndarray,
        gyro_meas: np.ndarray,
        dt: float,
    ) -> None:
        """Propagate nominal state and error covariance across one IMU interval."""
        if dt <= 0.0:
            raise ValueError("dt must be positive")
        accel = np.asarray(accel_meas, dtype=np.float64)
        gyro = np.asarray(gyro_meas, dtype=np.float64)
        self.state, self.P = self._propagate_pair(self.state, self.P, accel, gyro, dt)
        self.timestamp_s = float(timestamp_s)
        self.stats["imu_steps"] += 1

        if self.cfg.use_ring_buffer:
            self.ring._push_slot(
                RingSlot(
                    timestamp_s=self.timestamp_s,
                    imu_from_prev=(accel.copy(), gyro.copy(), float(dt)),
                    post_state=self.state.copy(),
                    post_cov=self.P.copy(),
                )
            )

    def _measurement_model(
        self,
        st: NominalState,
        kind: str,
        payload: dict[str, Any],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (innovation, Jacobian H, nominal measurement covariance R)."""
        if kind == "uwb_range":
            beacon = np.asarray(payload["beacon_pos"], dtype=np.float64)
            z = float(payload["measured_range"])
            sigma = float(payload["sigma_range"])
            diff = st.p - beacon
            dist = max(1e-6, float(np.linalg.norm(diff)))
            y = np.array([z - dist], dtype=np.float64)
            H = np.zeros((1, 15), dtype=np.float64)
            H[0, 0:3] = diff / dist
            R = np.array([[sigma * sigma]], dtype=np.float64)
            return y, H, R

        if kind == "pos_3d":
            z = np.asarray(payload["measured_pos"], dtype=np.float64)
            sigma = float(payload["sigma_pos"])
            y = z - st.p
            H = np.zeros((3, 15), dtype=np.float64)
            H[:, 0:3] = np.eye(3, dtype=np.float64)
            R = np.eye(3, dtype=np.float64) * (sigma * sigma)
            return y, H, R

        raise ValueError(f"Unknown measurement kind {kind!r}")

    def _apply_gated_to_pair(
        self,
        st: NominalState,
        P: np.ndarray,
        kind: str,
        payload: dict[str, Any],
        is_replay: bool = False,
    ) -> tuple[NominalState, np.ndarray, dict[str, Any]]:
        y, H, R = self._measurement_model(st, kind, payload)
        S = H @ P @ H.T + R
        gate_res = self.gate.evaluate(y, S, is_replay=is_replay)

        if not gate_res["accepted"]:
            if gate_res["watchdog_inflate"]:
                P_new = P * self.cfg.lockout_inflate_factor
                diag = np.diag(P_new)
                over = diag > self.cfg.max_cov_diag
                if np.any(over):
                    scale = np.where(over, self.cfg.max_cov_diag / diag, 1.0)
                    s_mat = np.sqrt(scale)
                    P_new = P_new * np.outer(s_mat, s_mat)
                P_new = 0.5 * (P_new + P_new.T)
                return st, P_new, gate_res
            return st, P, gate_res

        R_eff = R / max(1e-6, float(gate_res["weight"]))
        S_eff = H @ P @ H.T + R_eff
        K = np.linalg.solve(S_eff.T, (P @ H.T).T).T
        dx = K @ y

        I_KH = np.eye(15, dtype=np.float64) - K @ H
        P_upd = I_KH @ P @ I_KH.T + K @ R_eff @ K.T
        P_upd = 0.5 * (P_upd + P_upd.T)

        # Error-state injection into nominal state + tangent reset G
        dtheta = dx[6:9]
        st_upd = NominalState(
            p=st.p + dx[0:3],
            v=st.v + dx[3:6],
            q=quat_normalize(quat_multiply(st.q, quat_from_rotvec(dtheta))),
            b_a=st.b_a + dx[9:12],
            b_g=st.b_g + dx[12:15],
        )
        G = np.eye(15, dtype=np.float64)
        G[6:9, 6:9] = np.eye(3, dtype=np.float64) - 0.5 * skew(dtheta)
        P_upd = G @ P_upd @ G.T
        P_upd = 0.5 * (P_upd + P_upd.T)

        return st_upd, P_upd, gate_res

    def _fuse_measurement(
        self,
        meas_timestamp_s: float,
        kind: str,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        self.stats["updates_total"] += 1
        self._seq_counter += 1

        if not self.cfg.use_ring_buffer:
            self.state, self.P, gate_res = self._apply_gated_to_pair(
                self.state, self.P, kind, payload, is_replay=False
            )
            self._record_gate_stat(gate_res["status"])
            dt_ms = (time.perf_counter() - t0) * 1000.0
            self.stats["latencies_ms"].append(dt_ms)
            gate_res["latency_ms"] = dt_ms
            gate_res["replayed_steps"] = 0
            return gate_res

        idx = self.ring.find_target_index(float(meas_timestamp_s))
        if idx is None:
            self.stats["dropped_too_old"] += 1
            dt_ms = (time.perf_counter() - t0) * 1000.0
            self.stats["latencies_ms"].append(dt_ms)
            return {
                "accepted": False,
                "weight": 0.0,
                "d_mahal": float("nan"),
                "status": "dropped_too_old",
                "watchdog_inflate": False,
                "latency_ms": dt_ms,
                "replayed_steps": 0,
            }

        n_slots = len(self.ring.slots)
        # Fast path: measurement belongs to the latest head slot
        if idx == n_slots - 1 and (
            not self.ring.slots[idx].measurements
            or float(meas_timestamp_s) >= self.ring.slots[idx].measurements[-1].timestamp_s
        ):
            self.state, self.P, gate_res = self._apply_gated_to_pair(
                self.state, self.P, kind, payload, is_replay=False
            )
            if gate_res["accepted"]:
                self.ring.slots[idx].measurements.append(
                    AttachedMeasurement(float(meas_timestamp_s), kind, payload, self._seq_counter)
                )
            self.ring.slots[idx].post_state = self.state.copy()
            self.ring.slots[idx].post_cov = self.P.copy()
            self._record_gate_stat(gate_res["status"])
            dt_ms = (time.perf_counter() - t0) * 1000.0
            self.stats["latencies_ms"].append(dt_ms)
            gate_res["latency_ms"] = dt_ms
            gate_res["replayed_steps"] = 0
            return gate_res

        # Rewind to pre-target state, gate at the exact delayed timestamp, then replay forward
        if idx == 0:
            if self.ring.tail_anchor_state is None or self.ring.tail_anchor_cov is None:
                cur_state = self.ring.slots[0].post_state.copy()
                cur_cov = self.ring.slots[0].post_cov.copy()
            else:
                cur_state = self.ring.tail_anchor_state.copy()
                cur_cov = self.ring.tail_anchor_cov.copy()
        else:
            cur_state = self.ring.slots[idx - 1].post_state.copy()
            cur_cov = self.ring.slots[idx - 1].post_cov.copy()

        # Propagate IMU entering slot idx (unless idx == 0 with no prior anchor)
        slot0 = self.ring.slots[idx]
        if slot0.imu_from_prev is not None and not (idx == 0 and self.ring.tail_anchor_state is None):
            cur_state, cur_cov = self._propagate_pair(cur_state, cur_cov, *slot0.imu_from_prev)

        # Replay slot[idx] measurements strictly preceding meas_timestamp_s before gating new one
        existing_sorted = sorted(slot0.measurements, key=lambda m: (m.timestamp_s, m.kind, m.order_seq))
        before = [m for m in existing_sorted if (m.timestamp_s, m.kind) <= (float(meas_timestamp_s), kind)]
        after = [m for m in existing_sorted if (m.timestamp_s, m.kind) > (float(meas_timestamp_s), kind)]

        for m in before:
            cur_state, cur_cov, _ = self._apply_gated_to_pair(cur_state, cur_cov, m.kind, m.payload, is_replay=True)

        cur_state, cur_cov, gate_res = self._apply_gated_to_pair(
            cur_state, cur_cov, kind, payload, is_replay=False
        )
        self._record_gate_stat(gate_res["status"])

        if not gate_res["accepted"] and not gate_res["watchdog_inflate"]:
            # Hard rejection leaves nominal trajectory & covariance completely unchanged
            dt_ms = (time.perf_counter() - t0) * 1000.0
            self.stats["latencies_ms"].append(dt_ms)
            gate_res["latency_ms"] = dt_ms
            gate_res["replayed_steps"] = 0
            return gate_res

        if gate_res["accepted"]:
            slot0.measurements.append(
                AttachedMeasurement(float(meas_timestamp_s), kind, payload, self._seq_counter)
            )
            slot0.measurements.sort(key=lambda m: (m.timestamp_s, m.kind, m.order_seq))

        for m in after:
            cur_state, cur_cov, _ = self._apply_gated_to_pair(cur_state, cur_cov, m.kind, m.payload, is_replay=True)

        slot0.post_state = cur_state.copy()
        slot0.post_cov = cur_cov.copy()

        # Replay remaining slots idx+1 .. n_slots-1 in exact chronological order
        for k in range(idx + 1, n_slots):
            sk = self.ring.slots[k]
            if sk.imu_from_prev is not None:
                cur_state, cur_cov = self._propagate_pair(cur_state, cur_cov, *sk.imu_from_prev)
            for m in sorted(sk.measurements, key=lambda m: (m.timestamp_s, m.kind, m.order_seq)):
                cur_state, cur_cov, _ = self._apply_gated_to_pair(
                    cur_state, cur_cov, m.kind, m.payload, is_replay=True
                )
            sk.post_state = cur_state.copy()
            sk.post_cov = cur_cov.copy()

        self.state = cur_state
        self.P = cur_cov
        replayed = (n_slots - 1) - idx
        self.stats["rewinds_executed"] += 1
        self.stats["max_replay_depth"] = max(self.stats["max_replay_depth"], replayed)

        dt_ms = (time.perf_counter() - t0) * 1000.0
        self.stats["latencies_ms"].append(dt_ms)
        gate_res["latency_ms"] = dt_ms
        gate_res["replayed_steps"] = replayed
        return gate_res

    def _record_gate_stat(self, status: str) -> None:
        if status == "accepted_nominal":
            self.stats["accepted_nominal"] += 1
        elif status == "accepted_huber":
            self.stats["accepted_huber"] += 1
        elif status == "accepted_ungated":
            self.stats["accepted_ungated"] += 1
        elif status.startswith("rejected_hard"):
            self.stats["rejected_hard"] += 1

    def update_uwb_range(
        self,
        meas_timestamp_s: float,
        beacon_pos: np.ndarray,
        measured_range: float,
        sigma_range: float = 0.12,
    ) -> dict[str, Any]:
        """Fuse a delayed UWB scalar range measurement against a known 3D anchor."""
        return self._fuse_measurement(
            meas_timestamp_s=meas_timestamp_s,
            kind="uwb_range",
            payload={
                "beacon_pos": np.asarray(beacon_pos, dtype=np.float64).copy(),
                "measured_range": float(measured_range),
                "sigma_range": float(sigma_range),
            },
        )

    def update_position(
        self,
        meas_timestamp_s: float,
        measured_pos: np.ndarray,
        sigma_pos: float = 0.10,
    ) -> dict[str, Any]:
        """Fuse a delayed 3D visual/fiducial position measurement."""
        return self._fuse_measurement(
            meas_timestamp_s=meas_timestamp_s,
            kind="pos_3d",
            payload={
                "measured_pos": np.asarray(measured_pos, dtype=np.float64).copy(),
                "sigma_pos": float(sigma_pos),
            },
        )
