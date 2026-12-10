# Copyright 2026 Ambient Chief Bridge / Open Prior Art Archive
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Phase-locked adaptive droop inverter controller with virtual inertia damping,
bounded ROCOF clamping, smooth circular current-limit saturation, and sag-gated
fast anti-islanding fault ride-through.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable


TWO_PI = 2.0 * math.pi
F_NOM_HZ = 60.0
W_NOM_RAD = TWO_PI * F_NOM_HZ


def clamp(val: float, lo: float, hi: float) -> float:
    return lo if val < lo else (hi if val > hi else val)


def wrap_pi(angle: float) -> float:
    wrapped = (angle + math.pi) % TWO_PI - math.pi
    return wrapped


def smooth_p4_saturate(x: float, limit: float) -> float:
    """C-infinity odd saturator strictly bounded in (-limit, +limit)."""
    if limit <= 1e-9:
        return 0.0
    ratio = x / limit
    return x / ((1.0 + ratio * ratio * ratio * ratio) ** 0.25)


@dataclass(frozen=True)
class InverterConfig:
    dt: float = 0.001
    f_nom_hz: float = F_NOM_HZ
    p_set_pu: float = 0.55
    i_max_pu: float = 1.20
    droop_rp: float = 0.03
    j_boost_s: float = 7.5
    j_recovery_s: float = 0.25
    d_boost_pu: float = 8.0
    d_recovery_pu: float = 16.0
    rocof_max_hz_s: float = 9.5
    tau_freq_s: float = 0.012
    tau_rocof_s: float = 0.020
    tau_washout_s: float = 0.45
    tau_inv_s: float = 0.012
    lvrt_v_thresh_pu: float = 0.88
    lvrt_kq: float = 1.85
    kp_pll: float = 85.0
    ki_pll: float = 1200.0
    probe_amp_pu: float = 0.036
    probe_freq_hz: float = 12.5
    island_corr_thresh: float = 0.0008
    island_confirm_s: float = 0.055
    sag_blank_s: float = 0.140
    overcurrent_trip_pu: float = 1.28


@dataclass(frozen=True)
class GridPlantConfig:
    h_grid_s: float = 1.2
    d_grid_pu: float = 0.8
    r_gov_pu: float = 0.05
    tau_gov_s: float = 0.45
    inv_penetration_pu: float = 0.42
    x_line_pu: float = 0.08
    island_qf: float = 1.8
    tau_island_s: float = 0.018
    f_nom_hz: float = F_NOM_HZ


@dataclass
class PlantState:
    t: float = 0.0
    df_pu: float = 0.0
    p_mech_pu: float = 0.0
    theta_grid_rad: float = 0.0
    df_island_pu: float = 0.0
    i_d_inv_pu: float = 0.55
    i_q_inv_pu: float = 0.0


class GridMicrogridPlant:
    """Discrete-time RK4 low-inertia grid + islanding RLC PCC plant."""

    def __init__(self, cfg: GridPlantConfig | None = None) -> None:
        self.cfg = cfg or GridPlantConfig()
        self.state = PlantState()

    def reset(self, p_init_inv: float = 0.55) -> PlantState:
        self.state = PlantState(i_d_inv_pu=p_init_inv)
        return self.state

    def step(
        self,
        dt: float,
        i_d_ref_pu: float,
        i_q_ref_pu: float,
        v_sag_pu: float,
        phase_jump_rad: float,
        p_load_step_pu: float,
        is_islanded: bool,
        tripped: bool,
        tau_inv_s: float = 0.012,
    ) -> dict[str, float]:
        c = self.cfg
        st = self.state
        target_d = 0.0 if tripped else i_d_ref_pu
        target_q = 0.0 if tripped else i_q_ref_pu

        def deriv(
            df: float, p_mech: float, df_isl: float, id_val: float, iq_val: float
        ) -> tuple[float, float, float, float, float]:
            did = (target_d - id_val) / tau_inv_s
            diq = (target_q - iq_val) / tau_inv_s
            p_inv = v_sag_pu * id_val
            d_pmech = ((-df / c.r_gov_pu) - p_mech) / c.tau_gov_s
            d_df = (
                p_mech
                + c.inv_penetration_pu * (p_inv - 0.55)
                - p_load_step_pu
                - c.d_grid_pu * df
            ) / (2.0 * c.h_grid_s)
            if is_islanded:
                # Matched local RLC tank: reactive mismatch shifts island frequency
                iq_eq = (-iq_val) / (2.0 * c.island_qf)
                d_isl = (iq_eq - df_isl) / c.tau_island_s
            else:
                # Weak grid reactive voltage/frequency coupling proportional to grid df
                iq_coup = -c.x_line_pu * 0.04 * iq_val
                d_isl = ((df + iq_coup) - df_isl) / 0.012
            return d_df, d_pmech, d_isl, did, diq

        df0, pm0, isl0, id0, iq0 = (
            st.df_pu,
            st.p_mech_pu,
            st.df_island_pu,
            st.i_d_inv_pu,
            st.i_q_inv_pu,
        )
        k1 = deriv(df0, pm0, isl0, id0, iq0)
        k2 = deriv(
            df0 + 0.5 * dt * k1[0],
            pm0 + 0.5 * dt * k1[1],
            isl0 + 0.5 * dt * k1[2],
            id0 + 0.5 * dt * k1[3],
            iq0 + 0.5 * dt * k1[4],
        )
        k3 = deriv(
            df0 + 0.5 * dt * k2[0],
            pm0 + 0.5 * dt * k2[1],
            isl0 + 0.5 * dt * k2[2],
            id0 + 0.5 * dt * k2[3],
            iq0 + 0.5 * dt * k2[4],
        )
        k4 = deriv(
            df0 + dt * k3[0],
            pm0 + dt * k3[1],
            isl0 + dt * k3[2],
            id0 + dt * k3[3],
            iq0 + dt * k3[4],
        )

        st.df_pu = df0 + (dt / 6.0) * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0])
        st.p_mech_pu = pm0 + (dt / 6.0) * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1])
        st.df_island_pu = isl0 + (dt / 6.0) * (k1[2] + 2.0 * k2[2] + 2.0 * k3[2] + k4[2])
        st.i_d_inv_pu = id0 + (dt / 6.0) * (k1[3] + 2.0 * k2[3] + 2.0 * k3[3] + k4[3])
        st.i_q_inv_pu = iq0 + (dt / 6.0) * (k1[4] + 2.0 * k2[4] + 2.0 * k3[4] + k4[4])

        true_df_pu = st.df_island_pu if is_islanded else st.df_pu
        st.theta_grid_rad = wrap_pi(st.theta_grid_rad + dt * TWO_PI * c.f_nom_hz * true_df_pu)
        st.t += dt

        i_mag = math.hypot(st.i_d_inv_pu, st.i_q_inv_pu)
        v_bus = clamp(v_sag_pu + c.x_line_pu * 0.25 * st.i_q_inv_pu, 0.05, 1.15)
        theta_bus = wrap_pi(st.theta_grid_rad + phase_jump_rad)
        return {
            "t": st.t,
            "f_true_hz": c.f_nom_hz * (1.0 + true_df_pu),
            "df_true_pu": true_df_pu,
            "v_bus_pu": v_bus,
            "theta_bus_rad": theta_bus,
            "i_d_pu": st.i_d_inv_pu,
            "i_q_pu": st.i_q_inv_pu,
            "i_mag_pu": i_mag,
        }


class AdaptiveDroopInverter:
    """Proposed phase-locked adaptive virtual-inertia droop controller with
    bounded ROCOF clamping, circular d-q current saturation, and sag-gated
    synchronous reactive-probe anti-islanding fault ride-through.
    """

    def __init__(self, cfg: InverterConfig | None = None) -> None:
        self.cfg = cfg or InverterConfig()
        self.reset()

    def reset(self) -> None:
        self.t = 0.0
        self.theta_pll = 0.0
        self.xi_pll = 0.0
        self.df_pll_pu = 0.0
        self.df_filt_pu = 0.0
        self.df_prev_pu = 0.0
        self.df_wash_pu = 0.0
        self.rocof_filt_hz_s = 0.0
        self.sag_blank_timer = 0.0
        self.hp1_prev_in = 0.0
        self.hp1_prev_out = 0.0
        self.hp2_prev_in = 0.0
        self.hp2_prev_out = 0.0
        self.corr_cos = 0.0
        self.corr_sin = 0.0
        self.island_timer = 0.0
        self.tripped = False
        self.trip_reason = ""
        self.saturated = False
        self.last_rocof_clamped_hz_s = 0.0

    def step(self, theta_bus_rad: float, v_meas_pu: float, rocof_noise_hz_s: float = 0.0) -> tuple[float, float, bool]:
        c = self.cfg
        dt = c.dt
        if self.tripped:
            self.t += dt
            return 0.0, 0.0, True

        # 1. Voltage-normalized SRF-PLL with sag anti-windup hold
        err_theta = wrap_pi(theta_bus_rad - self.theta_pll)
        sag_active = v_meas_pu < c.lvrt_v_thresh_pu
        sin_err = math.sin(err_theta)
        if not sag_active:
            self.xi_pll = clamp(self.xi_pll + c.ki_pll * sin_err * dt, -30.0, 30.0)
        delta_w = c.kp_pll * sin_err + self.xi_pll
        self.df_pll_pu = clamp(delta_w / W_NOM_RAD, -0.08, 0.08)
        self.theta_pll = wrap_pi(self.theta_pll + dt * delta_w)

        # 2. Filtered frequency + washout + clamped ROCOF
        alpha_f = dt / (c.tau_freq_s + dt)
        self.df_filt_pu += alpha_f * (self.df_pll_pu - self.df_filt_pu)
        alpha_w = dt / (c.tau_washout_s + dt)
        self.df_wash_pu += alpha_w * (self.df_filt_pu - self.df_wash_pu)

        raw_rocof_hz_s = ((self.df_filt_pu - self.df_prev_pu) / dt) * c.f_nom_hz + rocof_noise_hz_s
        self.df_prev_pu = self.df_filt_pu
        alpha_r = dt / (c.tau_rocof_s + dt)
        self.rocof_filt_hz_s += alpha_r * (raw_rocof_hz_s - self.rocof_filt_hz_s)
        rocof_clamped_hz_s = clamp(self.rocof_filt_hz_s, -c.rocof_max_hz_s, c.rocof_max_hz_s)
        self.last_rocof_clamped_hz_s = rocof_clamped_hz_s
        rocof_clamped_pu_s = rocof_clamped_hz_s / c.f_nom_hz

        # 3. Asymmetric virtual inertia & damping: boost when accelerating away, relax on return
        accelerating_away = (self.df_filt_pu * rocof_clamped_pu_s) > 0.0 and not sag_active
        j_eff = c.j_boost_s if accelerating_away else c.j_recovery_s
        d_eff = c.d_boost_pu if accelerating_away else c.d_recovery_pu

        p_droop = -(1.0 / c.droop_rp) * self.df_filt_pu
        p_inertia = -j_eff * rocof_clamped_pu_s
        p_damp = -d_eff * (self.df_filt_pu - self.df_wash_pu)
        p_ref = c.p_set_pu + p_droop + p_inertia + p_damp

        # 4. Sag-gated synchronous reactive probing + 2nd-order HPF anti-islanding detector
        rc_hp = 1.0 / (TWO_PI * 8.0)
        a_hp = rc_hp / (rc_hp + dt)
        hp1 = a_hp * (self.hp1_prev_out + self.df_pll_pu - self.hp1_prev_in)
        self.hp1_prev_in = self.df_pll_pu
        self.hp1_prev_out = hp1
        hp2 = a_hp * (self.hp2_prev_out + hp1 - self.hp2_prev_in)
        self.hp2_prev_in = hp1
        self.hp2_prev_out = hp2

        if sag_active:
            self.sag_blank_timer = c.sag_blank_s
            self.corr_cos = 0.0
            self.corr_sin = 0.0
            self.island_timer = 0.0
            i_q_probe = 0.0
        elif self.sag_blank_timer > 0.0:
            self.sag_blank_timer = max(0.0, self.sag_blank_timer - dt)
            self.corr_cos = 0.0
            self.corr_sin = 0.0
            self.island_timer = 0.0
            i_q_probe = 0.0
        else:
            phase_p = TWO_PI * c.probe_freq_hz * self.t
            i_q_probe = c.probe_amp_pu * math.sin(phase_p)
            a_corr = dt / (0.040 + dt)
            self.corr_cos += a_corr * (hp2 * math.cos(phase_p) - self.corr_cos)
            self.corr_sin += a_corr * (hp2 * math.sin(phase_p) - self.corr_sin)
            corr_mag = math.hypot(self.corr_cos, self.corr_sin)
            if corr_mag >= c.island_corr_thresh or abs(self.df_filt_pu * c.f_nom_hz) >= 2.2:
                self.island_timer += dt
                if self.island_timer >= c.island_confirm_s:
                    self.tripped = True
                    self.trip_reason = "island_detected"
            else:
                self.island_timer = max(0.0, self.island_timer - 2.0 * dt)

        # 5. Circular d-q priority current limit saturation (I_max strict enforcement)
        i_q_lvrt = clamp(c.lvrt_kq * max(0.0, c.lvrt_v_thresh_pu - v_meas_pu), 0.0, c.i_max_pu)
        i_q_ref = clamp(i_q_lvrt + i_q_probe, -c.i_max_pu, c.i_max_pu)
        i_d_avail = math.sqrt(max(0.0, c.i_max_pu * c.i_max_pu - i_q_ref * i_q_ref))

        v_eff = max(v_meas_pu, 0.25)
        i_d_raw = max(0.0, p_ref / v_eff)
        self.saturated = (i_d_raw > 0.90 * i_d_avail) or sag_active
        i_d_ref = smooth_p4_saturate(i_d_raw, i_d_avail)

        if self.tripped:
            self.t += dt
            return 0.0, 0.0, True
        self.t += dt
        return i_d_ref, i_q_ref, False


class FixedDroopBaseline:
    """Baseline 1: static P-f droop without virtual inertia and hard LVRT/overcurrent trip."""

    def __init__(self, dt: float = 0.001, p_set_pu: float = 0.55, droop_rp: float = 0.04, i_max_pu: float = 1.20) -> None:
        self.dt = dt
        self.p_set_pu = p_set_pu
        self.droop_rp = droop_rp
        self.i_max_pu = i_max_pu
        self.reset()

    def reset(self) -> None:
        self.t = 0.0
        self.theta_pll = 0.0
        self.xi_pll = 0.0
        self.df_filt_pu = 0.0
        self.tripped = False
        self.trip_reason = ""
        self.lvrt_timer = 0.0

    def step(self, theta_bus_rad: float, v_meas_pu: float, rocof_noise_hz_s: float = 0.0) -> tuple[float, float, bool]:
        del rocof_noise_hz_s
        if self.tripped:
            self.t += self.dt
            return 0.0, 0.0, True

        err_theta = wrap_pi(theta_bus_rad - self.theta_pll)
        sin_err = math.sin(err_theta)
        self.xi_pll += 1200.0 * sin_err * self.dt
        delta_w = 85.0 * sin_err + self.xi_pll
        df_pll = clamp(delta_w / W_NOM_RAD, -0.08, 0.08)
        self.theta_pll = wrap_pi(self.theta_pll + self.dt * delta_w)
        alpha_f = self.dt / (0.015 + self.dt)
        self.df_filt_pu += alpha_f * (df_pll - self.df_filt_pu)

        # Conventional fast under-voltage trip without LVRT ride-through
        if v_meas_pu < 0.70:
            self.lvrt_timer += self.dt
            if self.lvrt_timer >= 0.08:
                self.tripped = True
                self.trip_reason = "uv_nuisance_trip"
                self.t += self.dt
                return 0.0, 0.0, True
        else:
            self.lvrt_timer = 0.0

        p_ref = max(0.0, self.p_set_pu - (1.0 / self.droop_rp) * self.df_filt_pu)
        i_d = clamp(p_ref / max(v_meas_pu, 0.25), 0.0, self.i_max_pu)
        self.t += self.dt
        return i_d, 0.0, False


class StaticVSMHardClipBaseline:
    """Baseline 2: fixed virtual inertia without ROCOF clamping, symmetric recovery damping,
    or circular priority current saturation (clips d/q independently).
    """

    def __init__(
        self,
        dt: float = 0.001,
        p_set_pu: float = 0.55,
        droop_rp: float = 0.03,
        j_const_s: float = 6.0,
        d_const_pu: float = 4.0,
        i_max_pu: float = 1.20,
    ) -> None:
        self.dt = dt
        self.p_set_pu = p_set_pu
        self.droop_rp = droop_rp
        self.j_const_s = j_const_s
        self.d_const_pu = d_const_pu
        self.i_max_pu = i_max_pu
        self.reset()

    def reset(self) -> None:
        self.t = 0.0
        self.theta_pll = 0.0
        self.xi_pll = 0.0
        self.df_filt_pu = 0.0
        self.df_prev_pu = 0.0
        self.df_wash_pu = 0.0
        self.tripped = False
        self.trip_reason = ""
        self.sag_timer = 0.0

    def step(self, theta_bus_rad: float, v_meas_pu: float, rocof_noise_hz_s: float = 0.0) -> tuple[float, float, bool]:
        if self.tripped:
            self.t += self.dt
            return 0.0, 0.0, True

        err_theta = wrap_pi(theta_bus_rad - self.theta_pll)
        sin_err = math.sin(err_theta)
        self.xi_pll += 1200.0 * sin_err * self.dt  # Unfrozen integrator during sag
        delta_w = 85.0 * sin_err + self.xi_pll
        df_pll = clamp(delta_w / W_NOM_RAD, -0.08, 0.08)
        self.theta_pll = wrap_pi(self.theta_pll + self.dt * delta_w)

        alpha_f = self.dt / (0.012 + self.dt)
        self.df_filt_pu += alpha_f * (df_pll - self.df_filt_pu)
        self.df_wash_pu += (self.dt / (0.45 + self.dt)) * (self.df_filt_pu - self.df_wash_pu)

        rocof_pu_s = ((self.df_filt_pu - self.df_prev_pu) / self.dt) + (rocof_noise_hz_s / F_NOM_HZ)
        self.df_prev_pu = self.df_filt_pu

        p_ref = (
            self.p_set_pu
            - (1.0 / self.droop_rp) * self.df_filt_pu
            - self.j_const_s * rocof_pu_s
            - self.d_const_pu * (self.df_filt_pu - self.df_wash_pu)
        )
        # Rectangular axis clip (violates circular norm I_max during combined d+q injection)
        i_q = clamp(1.85 * max(0.0, 0.88 - v_meas_pu), 0.0, self.i_max_pu)
        i_d = clamp(p_ref / max(v_meas_pu, 0.25), 0.0, self.i_max_pu)

        # Naive sag-unaware passive frequency trip
        if abs(self.df_filt_pu * F_NOM_HZ) > 1.35:
            self.sag_timer += self.dt
            if self.sag_timer >= 0.05:
                self.tripped = True
                self.trip_reason = "freq_trip"
        else:
            self.sag_timer = 0.0

        self.t += self.dt
        return i_d, i_q, self.tripped


def simulate_transient(
    controller_factory: Callable[[], object],
    duration_s: float,
    profile_fn: Callable[[float], tuple[float, float, float, bool, float]],
    plant_cfg: GridPlantConfig | None = None,
) -> dict[str, object]:
    """Run closed-loop ODE simulation over duration_s using step dt = 0.001 s.

    profile_fn(t) returns (v_sag_pu, phase_jump_rad, p_load_step_pu, is_islanded, rocof_noise_hz_s).
    """
    plant = GridMicrogridPlant(plant_cfg)
    ctrl = controller_factory()
    dt = 0.001
    steps = int(round(duration_s / dt))
    v_meas = 1.0
    theta_meas = 0.0

    times: list[float] = []
    freqs: list[float] = []
    i_mags: list[float] = []
    pll_errs: list[float] = []
    trips: list[bool] = []
    rocof_clamped: list[float] = []

    for idx in range(steps):
        t = idx * dt
        v_sag, pjump, pload, islanded, rnoise = profile_fn(t)
        v_in = clamp(v_sag, 0.05, 1.15)
        id_ref, iq_ref, tripped = ctrl.step(theta_meas, v_in, rnoise)  # type: ignore[attr-defined]
        out = plant.step(dt, id_ref, iq_ref, v_sag, pjump, pload, islanded, tripped)
        v_meas = out["v_bus_pu"]
        theta_meas = out["theta_bus_rad"]
        times.append(out["t"])
        freqs.append(out["f_true_hz"])
        i_mags.append(out["i_mag_pu"])
        pll_errs.append(abs(wrap_pi(theta_meas - getattr(ctrl, "theta_pll", 0.0))))
        trips.append(bool(tripped))
        rocof_clamped.append(float(getattr(ctrl, "last_rocof_clamped_hz_s", 0.0)))

    return {
        "times": times,
        "freqs": freqs,
        "i_mags": i_mags,
        "pll_errs": pll_errs,
        "trips": trips,
        "rocof_clamped": rocof_clamped,
        "trip_reason": getattr(ctrl, "trip_reason", ""),
    }
