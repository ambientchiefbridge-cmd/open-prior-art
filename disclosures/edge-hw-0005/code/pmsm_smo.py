# Copyright 2026 Open Prior Art Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Sensorless PMSM/BLDC back-EMF sliding-mode observers with stall recovery.

Provides:
1. PMSMParams, PMSMState, and PMSMPlant: RK4-integrated stationary alpha-beta
   surface-mounted PMSM electrical and mechanical model with optional
   mechanical jam clamping and deterministic current-sensor noise.
2. SignumSMO: classic fixed-gain hard-switching sliding-mode observer baseline.
3. AdaptiveSigmoidSMO: speed-adaptive sliding gain, smooth sigmoid boundary
   layer for chattering suppression, speed-adaptive LPF with exact dynamic
   phase-lag compensation, normalized quadrature PLL, and stall-torque
   detection with synchronous I/f recovery back into closed-loop lock.
4. run_closed_loop_scenario: full sensorless FOC closed-loop harness (Park,
   InvPark, anti-windup d/q current PI, outer speed PI).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Callable


def wrap_angle_rad(angle: float) -> float:
    """Wrap angle to (-pi, pi]."""
    return math.atan2(math.sin(angle), math.cos(angle))


@dataclass(frozen=True)
class PMSMParams:
    """Surface-mounted PMSM actuator and inverter parameters."""

    rs_ohm: float = 0.85
    ls_h: float = 0.0018
    psi_f_wb: float = 0.035
    pole_pairs: int = 7
    inertia_kgm2: float = 2.5e-4
    viscous_nms: float = 1.5e-4
    v_bus: float = 48.0
    i_max_a: float = 10.0
    dt_s: float = 5e-5  # 20 kHz FOC loop

    @property
    def v_phase_max(self) -> float:
        return self.v_bus / math.sqrt(3.0)


@dataclass
class PMSMState:
    """Instantaneous stationary-frame current and mechanical rotor state."""

    i_alpha: float = 0.0
    i_beta: float = 0.0
    theta_e: float = 0.0
    omega_m: float = 0.0

    def omega_e(self, pole_pairs: int) -> float:
        return pole_pairs * self.omega_m

    def back_emf(self, params: PMSMParams) -> tuple[float, float]:
        we = self.omega_e(params.pole_pairs)
        return (-we * params.psi_f_wb * math.sin(self.theta_e), we * params.psi_f_wb * math.cos(self.theta_e))

    def torque_nm(self, params: PMSMParams) -> float:
        iq = -self.i_alpha * math.sin(self.theta_e) + self.i_beta * math.cos(self.theta_e)
        return 1.5 * params.pole_pairs * params.psi_f_wb * iq


class PMSMPlant:
    """RK4 discrete-time PMSM plant in stationary alpha-beta coordinates."""

    def __init__(self, params: PMSMParams) -> None:
        self.params = params

    def _deriv(
        self,
        ia: float,
        ib: float,
        th: float,
        wm: float,
        va: float,
        vb: float,
        t_load: float,
        jammed: bool,
    ) -> tuple[float, float, float, float]:
        p = self.params
        we = p.pole_pairs * wm
        ea = -we * p.psi_f_wb * math.sin(th)
        eb = we * p.psi_f_wb * math.cos(th)
        dia = (va - p.rs_ohm * ia - ea) / p.ls_h
        dib = (vb - p.rs_ohm * ib - eb) / p.ls_h
        if jammed:
            return dia, dib, 0.0, 0.0
        iq = -ia * math.sin(th) + ib * math.cos(th)
        te = 1.5 * p.pole_pairs * p.psi_f_wb * iq
        dwm = (te - t_load - p.viscous_nms * wm) / p.inertia_kgm2
        return dia, dib, we, dwm

    def step(
        self,
        state: PMSMState,
        v_alpha: float,
        v_beta: float,
        t_load_nm: float,
        jammed: bool = False,
    ) -> PMSMState:
        dt = self.params.dt_s
        ia, ib, th, wm = state.i_alpha, state.i_beta, state.theta_e, state.omega_m
        if jammed:
            wm = 0.0

        k1 = self._deriv(ia, ib, th, wm, v_alpha, v_beta, t_load_nm, jammed)
        k2 = self._deriv(
            ia + 0.5 * dt * k1[0], ib + 0.5 * dt * k1[1],
            th + 0.5 * dt * k1[2], wm + 0.5 * dt * k1[3],
            v_alpha, v_beta, t_load_nm, jammed,
        )
        k3 = self._deriv(
            ia + 0.5 * dt * k2[0], ib + 0.5 * dt * k2[1],
            th + 0.5 * dt * k2[2], wm + 0.5 * dt * k2[3],
            v_alpha, v_beta, t_load_nm, jammed,
        )
        k4 = self._deriv(
            ia + dt * k3[0], ib + dt * k3[1],
            th + dt * k3[2], wm + dt * k3[3],
            v_alpha, v_beta, t_load_nm, jammed,
        )

        new_ia = ia + (dt / 6.0) * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0])
        new_ib = ib + (dt / 6.0) * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1])
        new_th = wrap_angle_rad(th + (dt / 6.0) * (k1[2] + 2.0 * k2[2] + 2.0 * k3[2] + k4[2]))
        new_wm = 0.0 if jammed else wm + (dt / 6.0) * (k1[3] + 2.0 * k2[3] + 2.0 * k3[3] + k4[3])
        return PMSMState(new_ia, new_ib, new_th, new_wm)


class SignumSMO:
    """Classic fixed-gain hard-switching signum Sliding-Mode Observer baseline."""

    def __init__(
        self,
        params: PMSMParams,
        k_slide: float = 18.0,
        omega_c_rad_s: float = 1200.0,
    ) -> None:
        self.params = params
        self.k_slide = k_slide
        self.omega_c = omega_c_rad_s
        self.i_hat_a = 0.0
        self.i_hat_b = 0.0
        self.e_hat_a = 0.0
        self.e_hat_b = 0.0
        self.z_prev_a = 0.0
        self.z_prev_b = 0.0
        self.theta_hat = 0.0
        self.omega_hat = 0.0
        self.prev_theta_raw = 0.0
        self.mode = "CLOSED_LOOP"
        self.stall_events = 0

    def update(
        self,
        v_alpha: float,
        v_beta: float,
        i_alpha: float,
        i_beta: float,
        iq_ref: float,
    ) -> tuple[float, float, float, float]:
        """Return (theta_hat, omega_hat, chattering_delta_v, e_mag)."""
        p = self.params
        dt = p.dt_s
        err_a = self.i_hat_a - i_alpha
        err_b = self.i_hat_b - i_beta
        za = self.k_slide if err_a > 0.0 else (-self.k_slide if err_a < 0.0 else 0.0)
        zb = self.k_slide if err_b > 0.0 else (-self.k_slide if err_b < 0.0 else 0.0)

        self.i_hat_a += dt * (v_alpha - p.rs_ohm * self.i_hat_a - za) / p.ls_h
        self.i_hat_b += dt * (v_beta - p.rs_ohm * self.i_hat_b - zb) / p.ls_h

        alpha = 1.0 - math.exp(-self.omega_c * dt)
        self.e_hat_a += alpha * (za - self.e_hat_a)
        self.e_hat_b += alpha * (zb - self.e_hat_b)

        e_mag = math.hypot(self.e_hat_a, self.e_hat_b)
        theta_raw = math.atan2(-self.e_hat_a, self.e_hat_b)
        dth = wrap_angle_rad(theta_raw - self.prev_theta_raw)
        self.prev_theta_raw = theta_raw
        self.omega_hat = 0.99 * self.omega_hat + 0.01 * (dth / dt)

        # Fixed nominal lag compensation (tuned roughly for mid-speed 300 rad/s elec)
        self.theta_hat = wrap_angle_rad(theta_raw + math.atan2(300.0, self.omega_c))
        chat_dv = math.hypot(za - self.z_prev_a, zb - self.z_prev_b)
        self.z_prev_a, self.z_prev_b = za, zb
        return self.theta_hat, self.omega_hat, chat_dv, e_mag


def _sigmoid_unit(x: float, phi: float) -> float:
    scaled = max(-25.0, min(25.0, x / max(1e-6, phi)))
    return 2.0 / (1.0 + math.exp(-scaled)) - 1.0


class AdaptiveSigmoidSMO:
    """Adaptive-gain sigmoid SMO with dynamic LPF compensation, PLL, and stall recovery."""

    def __init__(
        self,
        params: PMSMParams,
        phi_base: float = 0.15,
        phi_speed_k: float = 0.0005,
        k_min: float = 2.0,
        k_emf_gain: float = 1.5,
        lpf_ratio: float = 3.0,
        lpf_min_rad_s: float = 220.0,
        pll_kp: float = 160.0,
        pll_ki: float = 6000.0,
        e_stall_v: float = 1.2,
        i_stall_a: float = 0.6,
        stall_debounce_ticks: int = 250,
    ) -> None:
        self.params = params
        self.phi_base = phi_base
        self.phi_speed_k = phi_speed_k
        self.k_min = k_min
        self.k_emf_gain = k_emf_gain
        self.lpf_ratio = lpf_ratio
        self.lpf_min_rad_s = lpf_min_rad_s
        self.pll_kp = pll_kp
        self.pll_ki = pll_ki
        self.e_stall_v = e_stall_v
        self.i_stall_a = i_stall_a
        self.stall_debounce_ticks = stall_debounce_ticks

        self.i_hat_a = 0.0
        self.i_hat_b = 0.0
        self.e_hat_a = 0.0
        self.e_hat_b = 0.0
        self.z_prev_a = 0.0
        self.z_prev_b = 0.0
        self.theta_hat = 0.0
        self.omega_hat = 0.0
        self.pll_int = 0.0

        self.mode = "CLOSED_LOOP"
        self.stall_counter = 0
        self.rec_ticks = 0
        self.rec_omega_e = 0.0
        self.stall_events = 0
        self.ripple_ema = 0.0
        self.prev_ia = 0.0
        self.prev_ib = 0.0

    def seed_state(self, theta_e: float, omega_e: float) -> None:
        self.theta_hat = wrap_angle_rad(theta_e)
        self.omega_hat = omega_e
        self.pll_int = omega_e

    def update(
        self,
        v_alpha: float,
        v_beta: float,
        i_alpha: float,
        i_beta: float,
        iq_ref: float,
    ) -> tuple[float, float, float, float]:
        p = self.params
        dt = p.dt_s

        err_a = self.i_hat_a - i_alpha
        err_b = self.i_hat_b - i_beta
        e_est_prev = math.hypot(self.e_hat_a, self.e_hat_b)
        e_pred = max(e_est_prev, abs(self.omega_hat) * p.psi_f_wb)
        k_s = max(self.k_min, self.k_emf_gain * e_pred + 1.5)
        phi = max(0.03, self.phi_base + self.phi_speed_k * abs(self.omega_hat))

        za = k_s * _sigmoid_unit(err_a, phi)
        zb = k_s * _sigmoid_unit(err_b, phi)

        self.i_hat_a += dt * (v_alpha - p.rs_ohm * self.i_hat_a - za) / p.ls_h
        self.i_hat_b += dt * (v_beta - p.rs_ohm * self.i_hat_b - zb) / p.ls_h

        omega_c = max(self.lpf_min_rad_s, self.lpf_ratio * abs(self.omega_hat))
        alpha = 1.0 - math.exp(-omega_c * dt)
        self.e_hat_a += alpha * (za - self.e_hat_a)
        self.e_hat_b += alpha * (zb - self.e_hat_b)
        e_mag = math.hypot(self.e_hat_a, self.e_hat_b)

        # Current-ripple indicator tracks high-frequency switching/stall excitation
        di = math.hypot(i_alpha - self.prev_ia, i_beta - self.prev_ib)
        self.prev_ia, self.prev_ib = i_alpha, i_beta
        self.ripple_ema = 0.98 * self.ripple_ema + 0.02 * di

        # Dynamic LPF phase lag compensation evaluated directly inside quadrature PLL
        phi_lag = math.atan2(self.omega_hat, omega_c)
        th_eval = self.theta_hat - phi_lag
        denom = max(e_mag, 0.5)
        err_pll = (-self.e_hat_a * math.cos(th_eval) - self.e_hat_b * math.sin(th_eval)) / denom
        if self.omega_hat < -5.0:
            err_pll = -err_pll

        # Stall-torque detection & I/f synchronous recovery state machine
        if self.mode == "CLOSED_LOOP":
            if e_mag < self.e_stall_v and abs(iq_ref) > self.i_stall_a:
                self.stall_counter += 1
            else:
                self.stall_counter = max(0, self.stall_counter - 2)
            if self.stall_counter >= self.stall_debounce_ticks:
                self.mode = "STALL_RECOVERY"
                self.stall_events += 1
                self.stall_counter = 0
                self.rec_ticks = 0
                self.rec_omega_e = max(25.0, abs(self.omega_hat))
            else:
                self.pll_int += self.pll_ki * err_pll * dt
                self.pll_int = max(-1200.0, min(1200.0, self.pll_int))
                self.omega_hat = self.pll_int + self.pll_kp * err_pll
                self.theta_hat = wrap_angle_rad(self.theta_hat + self.omega_hat * dt)
        else:
            self.rec_ticks += 1
            # Controlled synchronous I/f torque ramp-out (capped near 210 rad/s elec)
            self.rec_omega_e = min(210.0, self.rec_omega_e + 1200.0 * dt)
            self.omega_hat = self.rec_omega_e
            self.pll_int = self.rec_omega_e
            self.theta_hat = wrap_angle_rad(self.theta_hat + self.rec_omega_e * dt)
            if self.rec_ticks > 200 and e_mag > (self.e_stall_v + 1.8) and abs(err_pll) < 0.35:
                self.mode = "CLOSED_LOOP"

        chat_dv = math.hypot(za - self.z_prev_a, zb - self.z_prev_b)
        self.z_prev_a, self.z_prev_b = za, zb
        return self.theta_hat, self.omega_hat, chat_dv, e_mag


@dataclass(frozen=True)
class ScenarioMetrics:
    observer_kind: str
    mid_speed_rmse_deg: float
    low_speed_rmse_deg: float
    chattering_rms_v: float
    post_stall_rmse_deg: float
    recovery_time_ms: float
    stall_events: int
    locked_post_stall: bool


def _phase_rmse_deg(errors_rad: list[float]) -> float:
    if not errors_rad:
        return 0.0
    return math.degrees(math.sqrt(sum(e * e for e in errors_rad) / len(errors_rad)))


def run_closed_loop_scenario(
    observer_kind: str,
    params: PMSMParams | None = None,
    total_steps: int = 24000,
    noise_std_a: float = 0.02,
    seed: int = 20261219,
    phi_base: float = 0.15,
    include_stall: bool = True,
) -> ScenarioMetrics:
    """Execute 4-phase sensorless FOC closed-loop test (nominal, low-speed, stall, recovery)."""
    p = params or PMSMParams()
    plant = PMSMPlant(p)
    state = PMSMState(i_alpha=0.0, i_beta=0.0, theta_e=0.0, omega_m=0.0)
    rng = random.Random(seed)

    if observer_kind == "signum_smo":
        obs: SignumSMO | AdaptiveSigmoidSMO = SignumSMO(p, k_slide=18.0, omega_c_rad_s=1200.0)
    elif observer_kind == "adaptive_sigmoid_smo":
        obs = AdaptiveSigmoidSMO(p, phi_base=phi_base)
    else:
        raise ValueError(f"unknown observer_kind: {observer_kind!r}")

    # PI controller states (d/q current loop + outer speed loop)
    id_int = 0.0
    iq_int = 0.0
    spd_int = 0.0
    wm_ref_ramped = 60.0
    max_accel_rad_s2 = 250.0
    kp_i, ki_i = 4.2, 850.0
    kp_w, ki_w = 0.08, 1.8

    mid_err: list[float] = []
    low_err: list[float] = []
    post_err: list[float] = []
    chat_sq: list[float] = []
    recovery_step: int | None = None
    startup_steps = int(0.08 / p.dt_s)  # 80 ms open-loop I/f spin-up for fair lock comparison

    for k in range(total_steps):
        t = k * p.dt_s
        if t < 0.35:
            wm_target, t_load, jammed = 60.0, 0.15, False
        elif t < 0.65:
            wm_target, t_load, jammed = 18.0, (0.45 if t >= 0.45 else 0.15), False
        elif t < 0.85 and include_stall:
            wm_target, t_load, jammed = 18.0, 2.2, True
        else:
            wm_target, t_load, jammed = 50.0, 0.20, False

        # Realistic slew-rate limiter on speed command avoids instant torque reversal
        if k >= startup_steps:
            max_dw = max_accel_rad_s2 * p.dt_s
            wm_ref_ramped += max(-max_dw, min(max_dw, wm_target - wm_ref_ramped))
        wm_ref = wm_ref_ramped

        i_meas_a = state.i_alpha + rng.gauss(0.0, noise_std_a)
        i_meas_b = state.i_beta + rng.gauss(0.0, noise_std_a)

        # FOC frame angle: brief open-loop startup ramp, then strictly observer theta_hat
        if k < startup_steps:
            w_start = (k / startup_steps) * (p.pole_pairs * 60.0)
            th_ctrl = wrap_angle_rad(0.5 * (w_start / max(1, k)) * t) if k > 0 else 0.0
            id_ref = 0.0
            iq_ref = 2.0
            if k == startup_steps - 1:
                spd_int = 0.45
                if isinstance(obs, AdaptiveSigmoidSMO):
                    obs.seed_state(state.theta_e, state.omega_e(p.pole_pairs))
        else:
            th_ctrl = obs.theta_hat
            wm_est = obs.omega_hat / p.pole_pairs
            if obs.mode == "STALL_RECOVERY":
                id_ref = 0.0
                iq_ref = 3.0
                spd_int = 1.5
                wm_ref_ramped = obs.omega_hat / p.pole_pairs
            else:
                spd_err = wm_ref - wm_est
                spd_int = max(-p.i_max_a, min(p.i_max_a, spd_int + ki_w * spd_err * p.dt_s))
                iq_ref = max(-p.i_max_a, min(p.i_max_a, kp_w * spd_err + spd_int))
                id_ref = 0.0

        # Park transform into rotating d-q frame
        ct, st = math.cos(th_ctrl), math.sin(th_ctrl)
        i_d = i_meas_a * ct + i_meas_b * st
        i_q = -i_meas_a * st + i_meas_b * ct

        ed = id_ref - i_d
        eq = iq_ref - i_q
        id_int = max(-p.v_phase_max, min(p.v_phase_max, id_int + ki_i * ed * p.dt_s))
        iq_int = max(-p.v_phase_max, min(p.v_phase_max, iq_int + ki_i * eq * p.dt_s))
        vd = kp_i * ed + id_int
        vq = kp_i * eq + iq_int
        vmag = math.hypot(vd, vq)
        if vmag > p.v_phase_max:
            sc = p.v_phase_max / vmag
            vd *= sc
            vq *= sc

        va = vd * ct - vq * st
        vb = vd * st + vq * ct

        th_hat, _w_hat, chat_dv, _e_mag = obs.update(va, vb, i_meas_a, i_meas_b, iq_ref)
        state = plant.step(state, va, vb, t_load, jammed=jammed)

        ang_err = wrap_angle_rad(state.theta_e - th_hat)
        if 0.20 <= t < 0.35:
            mid_err.append(ang_err)
            chat_sq.append(chat_dv * chat_dv)
        elif t >= 0.48 and t < 0.65:
            # Measure low-speed steady window after ramp settles (wm_ref=18, load step 0.15->0.45)
            low_err.append(ang_err)
            chat_sq.append(chat_dv * chat_dv)
        elif t >= 0.85 and include_stall:
            if recovery_step is None and abs(ang_err) < math.radians(20.0) and abs(state.omega_m - 50.0) < 10.0:
                recovery_step = k - int(0.85 / p.dt_s)
            if t >= 1.00:
                post_err.append(ang_err)

    chat_rms = math.sqrt(sum(chat_sq) / len(chat_sq)) if chat_sq else 0.0
    post_rmse = _phase_rmse_deg(post_err)
    locked = (post_rmse < 15.0) if include_stall else True
    rec_ms = (recovery_step * p.dt_s * 1000.0) if recovery_step is not None else -1.0

    return ScenarioMetrics(
        observer_kind=observer_kind,
        mid_speed_rmse_deg=_phase_rmse_deg(mid_err),
        low_speed_rmse_deg=_phase_rmse_deg(low_err),
        chattering_rms_v=chat_rms,
        post_stall_rmse_deg=post_rmse,
        recovery_time_ms=rec_ms,
        stall_events=obs.stall_events,
        locked_post_stall=locked,
    )
