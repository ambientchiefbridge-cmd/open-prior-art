# Copyright 2026 Ambient Chief Bridge / Open Prior Art Archive
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Thermal-mass pre-cooling and variable-speed heat-pump load-shifting controller
combining a two-node RC observer, analytical-adjoint TOU receding-horizon planner,
and dwell-time-consistent discrete control barrier functions (DT-CBF).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Sequence


def clamp(val: float, lo: float, hi: float) -> float:
    return lo if val < lo else (hi if val > hi else val)


@dataclass(frozen=True)
class BuildingPlantConfig:
    dt_s: float = 300.0
    substeps: int = 4
    c_air_kj_k: float = 2400.0
    c_mass_kj_k: float = 30000.0
    g_ao_kw_k: float = 0.16
    g_am_kw_k: float = 2.40
    g_mo_kw_k: float = 0.035
    f_sol_a: float = 0.45
    f_sol_m: float = 0.55
    p_elec_max_kw: float = 3.6
    m_min: float = 0.20
    cop_ref: float = 4.2
    cop_slope: float = 0.065
    t_ref_c: float = 25.0
    cop_min: float = 2.1
    cop_max: float = 4.8

    def cop(self, t_out_c: float) -> float:
        return clamp(self.cop_ref - self.cop_slope * (t_out_c - self.t_ref_c), self.cop_min, self.cop_max)


@dataclass(frozen=True)
class ControllerConfig:
    t_min_c: float = 20.5
    t_max_c: float = 25.0
    eps_guard_c: float = 0.25
    t_comfort_pref_c: float = 22.8
    gamma_hi: float = 0.55
    gamma_lo: float = 0.55
    dist_worst_kw: float = 0.55
    min_on_steps: int = 3
    min_off_steps: int = 3
    horizon_steps: int = 96
    block_steps: int = 6
    obs_gain_air: float = 0.55
    obs_gain_mass: float = 0.16
    peak_start_hour: int = 16
    peak_end_hour: int = 20
    mid_rates_usd_kwh: tuple[float, float, float] = (0.12, 0.22, 0.48)


@dataclass
class PlantState:
    t_air_c: float = 22.5
    t_mass_c: float = 22.5
    step_idx: int = 0


def default_tou_rate(hour_of_day: float, cfg: ControllerConfig | None = None) -> float:
    c = cfg or ControllerConfig()
    h = hour_of_day % 24.0
    if c.peak_start_hour <= h < c.peak_end_hour:
        return c.mid_rates_usd_kwh[2]
    if (12.0 <= h < c.peak_start_hour) or (c.peak_end_hour <= h < 22.0):
        return c.mid_rates_usd_kwh[1]
    return c.mid_rates_usd_kwh[0]


def _step_two_node(
    ta: float,
    tm: float,
    t_out: float,
    q_sol: float,
    q_int: float,
    q_cool: float,
    cfg: BuildingPlantConfig,
) -> tuple[float, float]:
    h = cfg.dt_s / cfg.substeps
    ca = cfg.c_air_kj_k
    cm = cfg.c_mass_kj_k
    gao = cfg.g_ao_kw_k
    gam = cfg.g_am_kw_k
    gmo = cfg.g_mo_kw_k
    fsa = cfg.f_sol_a
    fsm = cfg.f_sol_m

    def deriv(a: float, m: float) -> tuple[float, float]:
        da = (gao * (t_out - a) + gam * (m - a) + fsa * q_sol + q_int - q_cool) / ca
        dm = (gam * (a - m) + gmo * (t_out - m) + fsm * q_sol) / cm
        return da, dm

    a, m = ta, tm
    for _ in range(cfg.substeps):
        k1a, k1m = deriv(a, m)
        k2a, k2m = deriv(a + 0.5 * h * k1a, m + 0.5 * h * k1m)
        k3a, k3m = deriv(a + 0.5 * h * k2a, m + 0.5 * h * k2m)
        k4a, k4m = deriv(a + h * k3a, m + h * k3m)
        a += (h / 6.0) * (k1a + 2.0 * k2a + 2.0 * k3a + k4a)
        m += (h / 6.0) * (k1m + 2.0 * k2m + 2.0 * k3m + k4m)
    return a, m


def _extract_linear_model(cfg: BuildingPlantConfig) -> tuple[tuple[float, float, float, float], tuple[float, float]]:
    """Extract exact discrete-time Jacobian (A_d, B_q) of _step_two_node wrt (T_a, T_m) and q_cool."""
    base_a, base_m = _step_two_node(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, cfg)
    a00, a10 = _step_two_node(1.0, 0.0, 0.0, 0.0, 0.0, 0.0, cfg)
    a01, a11 = _step_two_node(0.0, 1.0, 0.0, 0.0, 0.0, 0.0, cfg)
    bq0, bq1 = _step_two_node(0.0, 0.0, 0.0, 0.0, 0.0, 1.0, cfg)
    ad = (a00 - base_a, a01 - base_a, a10 - base_m, a11 - base_m)
    bq = (bq0 - base_a, bq1 - base_m)
    return ad, bq


class TwoNodeThermalPlant:
    """Two-node RC building plant with outdoor-temperature-dependent heat-pump COP."""

    def __init__(self, cfg: BuildingPlantConfig | None = None, init_air_c: float = 22.5, init_mass_c: float = 22.5) -> None:
        self.cfg = cfg or BuildingPlantConfig()
        self.state = PlantState(t_air_c=init_air_c, t_mass_c=init_mass_c, step_idx=0)

    def reset(self, init_air_c: float = 22.5, init_mass_c: float = 22.5) -> PlantState:
        self.state = PlantState(t_air_c=init_air_c, t_mass_c=init_mass_c, step_idx=0)
        return self.state

    def step(
        self,
        u_on: int,
        mod: float,
        t_out_c: float,
        q_solar_kw: float,
        q_internal_kw: float,
    ) -> dict[str, float]:
        c = self.cfg
        on_flag = 1 if int(u_on) > 0 else 0
        eff_mod = clamp(mod, c.m_min, 1.0) if on_flag else 0.0
        cop_val = c.cop(t_out_c)
        p_elec = eff_mod * c.p_elec_max_kw
        q_cool = p_elec * cop_val
        na, nm = _step_two_node(
            self.state.t_air_c,
            self.state.t_mass_c,
            t_out_c,
            q_solar_kw,
            q_internal_kw,
            q_cool,
            c,
        )
        self.state.t_air_c = na
        self.state.t_mass_c = nm
        self.state.step_idx += 1
        return {
            "t_air_c": na,
            "t_mass_c": nm,
            "p_elec_kw": p_elec,
            "q_cool_kw": q_cool,
            "cop": cop_val,
            "u_on": float(on_flag),
            "mod": eff_mod,
        }


class ThermalMassObserver:
    """Discrete Luenberger observer estimating latent structural mass temperature T_m."""

    def __init__(
        self,
        plant_cfg: BuildingPlantConfig,
        l_air: float = 0.55,
        l_mass: float = 0.16,
        init_air_c: float = 22.5,
        init_mass_c: float = 22.5,
    ) -> None:
        self.plant_cfg = plant_cfg
        self.l_air = l_air
        self.l_mass = l_mass
        self.t_air_hat = init_air_c
        self.t_mass_hat = init_mass_c
        self._initialized = False

    def reset(self, init_air_c: float = 22.5, init_mass_c: float = 22.5) -> None:
        self.t_air_hat = init_air_c
        self.t_mass_hat = init_mass_c
        self._initialized = False

    def update(
        self,
        t_air_meas_c: float,
        t_out_c: float,
        q_solar_est_kw: float,
        q_int_est_kw: float,
        prev_q_cool_kw: float,
    ) -> tuple[float, float]:
        if not self._initialized:
            self.t_air_hat = t_air_meas_c
            self._initialized = True
            return self.t_air_hat, self.t_mass_hat

        ta_pred, tm_pred = _step_two_node(
            self.t_air_hat,
            self.t_mass_hat,
            t_out_c,
            q_solar_est_kw,
            q_int_est_kw,
            prev_q_cool_kw,
            self.plant_cfg,
        )
        innov = t_air_meas_c - ta_pred
        self.t_air_hat = ta_pred + self.l_air * innov
        self.t_mass_hat = tm_pred + self.l_mass * innov
        return self.t_air_hat, self.t_mass_hat


class ThermalMassCBFController:
    """TOU receding-horizon pre-cooling controller safeguarded by dwell-time-
    consistent discrete control barrier functions (DT-CBF) and compressor hysteresis.
    """

    def __init__(
        self,
        plant_cfg: BuildingPlantConfig | None = None,
        ctrl_cfg: ControllerConfig | None = None,
        init_air_c: float = 22.5,
        init_mass_c: float = 22.5,
    ) -> None:
        self.pcfg = plant_cfg or BuildingPlantConfig()
        self.ccfg = ctrl_cfg or ControllerConfig()
        self.observer = ThermalMassObserver(
            self.pcfg,
            l_air=self.ccfg.obs_gain_air,
            l_mass=self.ccfg.obs_gain_mass,
            init_air_c=init_air_c,
            init_mass_c=init_mass_c,
        )
        self.ad, self.bq = _extract_linear_model(self.pcfg)
        self.alpha_q = -self.bq[0]  # Positive K drop per kW of cooling in one step
        self.reset(init_air_c, init_mass_c)

    def reset(self, init_air_c: float = 22.5, init_mass_c: float = 22.5) -> None:
        self.observer.reset(init_air_c, init_mass_c)
        self.u_on = 0
        self.on_steps = 0
        self.off_steps = self.ccfg.min_off_steps
        self.prev_q_cool_kw = 0.0
        self.short_cycle_violations = 0
        self.cbf_interventions = 0
        self.dwell_holds = 0
        self._cached_q_plan = 0.0
        self._plan_age = 999

    def _plan_precool_power(
        self,
        ta_hat: float,
        tm_hat: float,
        forecast_steps: Sequence[tuple[float, float, float, float]],
    ) -> float:
        """Optimize block-constant modulation via exact affine rollout and adjoint gradient."""
        p = self.pcfg
        c = self.ccfg
        h_steps = min(len(forecast_steps), c.horizon_steps)
        if h_steps <= 0:
            return 0.0

        a00, a01, a10, a11 = self.ad
        bq0, bq1 = self.bq
        b_len = c.block_steps
        n_blocks = max(1, (h_steps + b_len - 1) // b_len)
        t_min_eff = c.t_min_c + c.eps_guard_c
        t_max_eff = c.t_max_c - c.eps_guard_c
        dt_hr = p.dt_s / 3600.0

        # Precompute free-drift exogenous increment (q_cool = 0) per horizon step
        cops: list[float] = []
        rates: list[float] = []
        q_max_step: list[float] = []
        w_a: list[float] = []
        w_m: list[float] = []
        for i in range(h_steps):
            t_out, q_sol, q_int, rate = forecast_steps[i]
            wa, wm = _step_two_node(0.0, 0.0, t_out, q_sol, q_int, 0.0, p)
            cop_i = p.cop(t_out)
            cops.append(cop_i)
            rates.append(rate)
            q_max_step.append(p.p_elec_max_kw * cop_i)
            w_a.append(wa)
            w_m.append(wm)

        mods = [0.05 if rates[min(h_steps - 1, b * b_len)] >= c.mid_rates_usd_kwh[2] - 1e-6 else 0.35 for b in range(n_blocks)]
        peak_rate = c.mid_rates_usd_kwh[2]
        ta_traj = [0.0] * h_steps
        tm_traj = [0.0] * h_steps

        # Exact forward-backward adjoint projected gradient descent (28 iterations)
        lr = 0.25
        for _ in range(28):
            ta, tm = ta_hat, tm_hat
            for i in range(h_steps):
                b = min(n_blocks - 1, i // b_len)
                q_c = mods[b] * q_max_step[i]
                ta_next = a00 * ta + a01 * tm + bq0 * q_c + w_a[i]
                tm_next = a10 * ta + a11 * tm + bq1 * q_c + w_m[i]
                ta, tm = ta_next, tm_next
                ta_traj[i] = ta
                tm_traj[i] = tm

            # Backward adjoint pass
            lam_a = 0.0
            lam_m = 0.15 * 2.0 * max(0.0, tm_traj[-1] - (t_max_eff - 0.9))
            grad = [0.0] * n_blocks
            for i in range(h_steps - 1, -1, -1):
                b = min(n_blocks - 1, i // b_len)
                ta_i = ta_traj[i]
                # Soft comfort barrier & peak-coasting bias
                d_ta = 0.0
                if ta_i > t_max_eff:
                    d_ta += 2.0 * 120.0 * (ta_i - t_max_eff)
                elif ta_i < t_min_eff:
                    d_ta += 2.0 * 120.0 * (ta_i - t_min_eff)
                # Slight off-peak comfort centering vs higher tolerance during peak
                w_pref = 0.0015 if rates[i] >= peak_rate - 1e-6 else 0.004
                target_pref = t_max_eff - 0.15 if rates[i] >= peak_rate - 1e-6 else c.t_comfort_pref_c
                d_ta += 2.0 * w_pref * (ta_i - target_pref)

                adj_a = lam_a + d_ta
                adj_m = lam_m
                # Electricity + demand-spike quadratic penalty during peak tariff
                peak_weight = 1.0 + (2.5 if rates[i] >= peak_rate - 1e-6 else 0.0)
                d_elec_dm = rates[i] * p.p_elec_max_kw * dt_hr * peak_weight
                grad[b] += d_elec_dm + q_max_step[i] * (adj_a * bq0 + adj_m * bq1)

                lam_a = a00 * adj_a + a10 * adj_m
                lam_m = a01 * adj_a + a11 * adj_m

            # Temporal smoothness gradient
            for b in range(n_blocks):
                if b > 0:
                    grad[b] += 0.04 * (mods[b] - mods[b - 1])
                if b < n_blocks - 1:
                    grad[b] -= 0.04 * (mods[b + 1] - mods[b])

            for b in range(n_blocks):
                mods[b] = clamp(mods[b] - lr * grad[b], 0.0, 1.0)
            lr *= 0.94

        return mods[0] * q_max_step[0]

    def _cbf_bounds(
        self,
        ta_hat: float,
        tm_hat: float,
        t_out: float,
        q_sol_est: float,
        q_int_est: float,
    ) -> tuple[float, float]:
        """Compute [q_cbf_min, q_cbf_max] enforcing DT-CBF with worst-case disturbance."""
        c = self.ccfg
        p = self.pcfg
        t_max_eff = c.t_max_c - c.eps_guard_c
        t_min_eff = c.t_min_c + c.eps_guard_c

        ta_warm_zero, _ = _step_two_node(
            ta_hat, tm_hat, t_out, q_sol_est, q_int_est + c.dist_worst_kw, 0.0, p
        )
        h_hi_cur = t_max_eff - ta_hat
        ta_upper_limit = t_max_eff - (1.0 - c.gamma_hi) * h_hi_cur
        q_cbf_min = max(0.0, (ta_warm_zero - ta_upper_limit) / max(self.alpha_q, 1e-6))

        ta_cool_zero, _ = _step_two_node(
            ta_hat, tm_hat, t_out, q_sol_est, q_int_est - c.dist_worst_kw, 0.0, p
        )
        h_lo_cur = ta_hat - t_min_eff
        ta_lower_limit = t_min_eff + (1.0 - c.gamma_lo) * h_lo_cur
        q_cbf_max = max(0.0, (ta_cool_zero - ta_lower_limit) / max(self.alpha_q, 1e-6))
        return q_cbf_min, q_cbf_max

    def _can_dwell_off(
        self,
        ta_hat: float,
        tm_hat: float,
        forecast_steps: Sequence[tuple[float, float, float, float]],
    ) -> bool:
        """Check whether locking compressor OFF for min_off_steps stays below T_max_eff."""
        c = self.ccfg
        p = self.pcfg
        t_max_eff = c.t_max_c - c.eps_guard_c
        ta, tm = ta_hat, tm_hat
        for j in range(c.min_off_steps):
            t_out, q_sol, q_int, _ = forecast_steps[min(j, len(forecast_steps) - 1)]
            ta, tm = _step_two_node(ta, tm, t_out, q_sol, q_int + c.dist_worst_kw, 0.0, p)
            if ta > t_max_eff:
                return False
        return True

    def _can_dwell_on(
        self,
        ta_hat: float,
        tm_hat: float,
        forecast_steps: Sequence[tuple[float, float, float, float]],
    ) -> bool:
        """Check whether locking compressor ON at m_min for min_on_steps stays above T_min_eff."""
        c = self.ccfg
        p = self.pcfg
        t_min_eff = c.t_min_c + c.eps_guard_c
        ta, tm = ta_hat, tm_hat
        for j in range(c.min_on_steps):
            t_out, q_sol, q_int, _ = forecast_steps[min(j, len(forecast_steps) - 1)]
            q_min_hw = p.m_min * p.p_elec_max_kw * p.cop(t_out)
            ta, tm = _step_two_node(ta, tm, t_out, q_sol, q_int - c.dist_worst_kw, q_min_hw, p)
            if ta < t_min_eff:
                return False
        return True

    def step(
        self,
        t_air_meas_c: float,
        t_out_c: float,
        q_solar_est_kw: float,
        q_int_est_kw: float,
        forecast_steps: Sequence[tuple[float, float, float, float]],
    ) -> tuple[int, float, float, float]:
        """Compute safe (u_on, mod, ta_hat, tm_hat) at current 5-minute step."""
        p = self.pcfg
        c = self.ccfg
        ta_hat, tm_hat = self.observer.update(
            t_air_meas_c, t_out_c, q_solar_est_kw, q_int_est_kw, self.prev_q_cool_kw
        )

        if self._plan_age >= 3:
            self._cached_q_plan = self._plan_precool_power(ta_hat, tm_hat, forecast_steps)
            self._plan_age = 0
        else:
            self._plan_age += 1
        q_plan = self._cached_q_plan

        cop_now = p.cop(t_out_c)
        q_max_hw = p.p_elec_max_kw * cop_now
        q_min_hw = p.m_min * q_max_hw
        q_cbf_min, q_cbf_max = self._cbf_bounds(ta_hat, tm_hat, t_out_c, q_solar_est_kw, q_int_est_kw)

        if q_cbf_min > q_cbf_max:
            q_safe_des = clamp(q_cbf_min, 0.0, q_max_hw)
        else:
            q_safe_des = clamp(q_plan, q_cbf_min, q_cbf_max)
        if abs(q_safe_des - q_plan) > 0.05:
            self.cbf_interventions += 1

        prev_on = self.u_on
        if prev_on == 1:
            if self.on_steps < c.min_on_steps:
                u_next = 1
                q_target = clamp(q_safe_des, q_min_hw, min(q_max_hw, max(q_min_hw, q_cbf_max)))
            else:
                off_safe = self._can_dwell_off(ta_hat, tm_hat, forecast_steps)
                # Turn OFF when planned cooling drops below minimum turn-down or lower CBF demands shutdown
                lower_force_off = (q_cbf_max < 0.85 * q_min_hw) and (q_cbf_min <= 0.0)
                wants_off = ((q_safe_des < 0.65 * q_min_hw) or lower_force_off) and (q_cbf_min <= 0.0)
                if wants_off and off_safe:
                    u_next = 0
                    q_target = 0.0
                else:
                    if wants_off and not off_safe:
                        self.dwell_holds += 1
                    u_next = 1
                    q_target = clamp(q_safe_des, q_min_hw, min(q_max_hw, max(q_min_hw, q_cbf_max)))
        else:
            if self.off_steps < c.min_off_steps:
                u_next = 0
                q_target = 0.0
            else:
                on_safe = self._can_dwell_on(ta_hat, tm_hat, forecast_steps)
                must_cool = q_cbf_min > 1e-6
                wants_on = (q_safe_des >= 0.78 * q_min_hw) and (q_cbf_max >= q_min_hw)
                if must_cool or (wants_on and on_safe):
                    u_next = 1
                    q_target = clamp(q_safe_des, q_min_hw, min(q_max_hw, max(q_min_hw, q_cbf_max)))
                else:
                    if wants_on and not on_safe:
                        self.dwell_holds += 1
                    u_next = 0
                    q_target = 0.0

        mod_next = clamp(q_target / max(q_max_hw, 1e-9), p.m_min, 1.0) if u_next == 1 else 0.0
        self.prev_q_cool_kw = (mod_next * q_max_hw) if u_next == 1 else 0.0

        if u_next == 1:
            if prev_on == 0:
                if self.off_steps < c.min_off_steps:
                    self.short_cycle_violations += 1
                self.on_steps = 1
                self.off_steps = 0
            else:
                self.on_steps += 1
        else:
            if prev_on == 1:
                if self.on_steps < c.min_on_steps:
                    self.short_cycle_violations += 1
                self.off_steps = 1
                self.on_steps = 0
            else:
                self.off_steps += 1
        self.u_on = u_next
        return u_next, mod_next, ta_hat, tm_hat


class DeadbandThermostatBaseline:
    """Baseline 1: conventional fixed-setpoint thermostat with 15-min lockouts."""

    def __init__(
        self,
        plant_cfg: BuildingPlantConfig | None = None,
        setpoint_c: float = 22.8,
        deadband_c: float = 0.6,
        min_on_steps: int = 3,
        min_off_steps: int = 3,
    ) -> None:
        self.pcfg = plant_cfg or BuildingPlantConfig()
        self.setpoint_c = setpoint_c
        self.deadband_c = deadband_c
        self.min_on_steps = min_on_steps
        self.min_off_steps = min_off_steps
        self.reset()

    def reset(self) -> None:
        self.u_on = 0
        self.on_steps = 0
        self.off_steps = self.min_off_steps
        self.short_cycle_violations = 0

    def step(self, t_air_meas_c: float, hour_of_day: float = 0.0) -> tuple[int, float]:
        del hour_of_day
        prev_on = self.u_on
        if prev_on == 1:
            if self.on_steps >= self.min_on_steps and t_air_meas_c <= self.setpoint_c - self.deadband_c:
                u_next = 0
            else:
                u_next = 1
        else:
            if self.off_steps >= self.min_off_steps and t_air_meas_c >= self.setpoint_c + self.deadband_c:
                u_next = 1
            else:
                u_next = 0

        if u_next == 1:
            mod = clamp(0.42 + 0.35 * max(0.0, t_air_meas_c - self.setpoint_c), self.pcfg.m_min, 1.0)
            if prev_on == 0:
                if self.off_steps < self.min_off_steps:
                    self.short_cycle_violations += 1
                self.on_steps = 1
                self.off_steps = 0
            else:
                self.on_steps += 1
        else:
            mod = 0.0
            if prev_on == 1:
                if self.on_steps < self.min_on_steps:
                    self.short_cycle_violations += 1
                self.off_steps = 1
                self.on_steps = 0
            else:
                self.off_steps += 1
        self.u_on = u_next
        return u_next, mod


class NaiveTOUSetbackBaseline:
    """Baseline 2: reactive TOU setback raising setpoint to 25.0 C during peak without
    pre-cooling, dwell-time barrier checks, or minimum-run-time lockouts.
    """

    def __init__(
        self,
        plant_cfg: BuildingPlantConfig | None = None,
        ctrl_cfg: ControllerConfig | None = None,
        min_on_steps: int = 3,
        min_off_steps: int = 3,
    ) -> None:
        self.pcfg = plant_cfg or BuildingPlantConfig()
        self.ccfg = ctrl_cfg or ControllerConfig()
        self.min_on_steps = min_on_steps
        self.min_off_steps = min_off_steps
        self.reset()

    def reset(self) -> None:
        self.u_on = 0
        self.on_steps = 0
        self.off_steps = self.min_off_steps
        self.short_cycle_violations = 0

    def step(self, t_air_meas_c: float, hour_of_day: float) -> tuple[int, float]:
        c = self.ccfg
        prev_on = self.u_on
        in_peak = c.peak_start_hour <= (hour_of_day % 24.0) < c.peak_end_hour
        sp = 25.0 if in_peak else 22.8
        band = 0.15 if in_peak else 0.40

        if prev_on == 1:
            u_next = 0 if t_air_meas_c <= sp - band else 1
        else:
            u_next = 1 if t_air_meas_c >= sp + band else 0

        if u_next == 1:
            mod = clamp(0.42 + 0.45 * max(0.0, t_air_meas_c - sp), self.pcfg.m_min, 1.0)
            if prev_on == 0:
                if self.off_steps < self.min_off_steps:
                    self.short_cycle_violations += 1
                self.on_steps = 1
                self.off_steps = 0
            else:
                self.on_steps += 1
        else:
            mod = 0.0
            if prev_on == 1:
                if self.on_steps < self.min_on_steps:
                    self.short_cycle_violations += 1
                self.off_steps = 1
                self.on_steps = 0
            else:
                self.off_steps += 1
        self.u_on = u_next
        return u_next, mod


def build_weather_and_gain_trace(
    days: int = 7,
    dt_s: float = 300.0,
    seed: int = 20261212,
    heatwave_boost_c: float = 4.5,
) -> list[dict[str, float]]:
    """Build deterministic synthetic summer weather, solar, internal gain, and forecast trace."""
    rng = random.Random(seed)
    steps_per_day = int(round(86400.0 / dt_s))
    total_steps = days * steps_per_day
    trace: list[dict[str, float]] = []

    for k in range(total_steps):
        day = k // steps_per_day
        hour = (k % steps_per_day) * (dt_s / 3600.0)
        hw = heatwave_boost_c if day in (3, 4) else (1.5 if day == 5 else 0.0)
        t_out = 28.5 + hw + 6.0 * math.sin(2.0 * math.pi * (hour - 9.5) / 24.0)
        sun_arg = math.sin(math.pi * (hour - 6.0) / 14.0) if 6.0 <= hour <= 20.0 else 0.0
        q_solar_est = 2.50 * (max(0.0, sun_arg) ** 1.35)
        q_int_est = 0.42 + (0.40 if 16.5 <= hour <= 21.5 else (0.18 if 7.5 <= hour < 16.5 else 0.0))
        extra_gain = (0.30 if day in (3, 4) and 13.0 <= hour <= 19.0 else 0.0) + rng.gauss(0.0, 0.12)
        q_int_true = max(0.20, q_int_est + extra_gain)
        q_sol_true = max(0.0, q_solar_est * (1.0 + (0.05 if day in (3, 4) else 0.0)))
        meas_noise = rng.gauss(0.0, 0.10)
        trace.append({
            "step": float(k),
            "hour": hour,
            "t_out_c": t_out,
            "q_sol_true": q_sol_true,
            "q_int_true": q_int_true,
            "q_sol_est": q_solar_est,
            "q_int_est": q_int_est,
            "meas_noise_c": meas_noise,
            "tou_rate": default_tou_rate(hour),
        })
    return trace


def simulate_schedule(
    variant: str,
    trace: Sequence[dict[str, float]],
    plant_cfg: BuildingPlantConfig | None = None,
    ctrl_cfg: ControllerConfig | None = None,
    init_air_c: float = 22.5,
    init_mass_c: float = 22.5,
) -> dict[str, object]:
    """Run closed-loop simulation over trace for 'proposed', 'deadband', or 'naive_tou'."""
    pcfg = plant_cfg or BuildingPlantConfig()
    ccfg = ctrl_cfg or ControllerConfig()
    plant = TwoNodeThermalPlant(pcfg, init_air_c=init_air_c, init_mass_c=init_mass_c)

    if variant == "proposed":
        ctrl: object = ThermalMassCBFController(pcfg, ccfg, init_air_c=init_air_c, init_mass_c=init_air_c - 0.5)
    elif variant == "deadband":
        ctrl = DeadbandThermostatBaseline(pcfg, min_on_steps=ccfg.min_on_steps, min_off_steps=ccfg.min_off_steps)
    elif variant == "naive_tou":
        ctrl = NaiveTOUSetbackBaseline(pcfg, ccfg, min_on_steps=ccfg.min_on_steps, min_off_steps=ccfg.min_off_steps)
    else:
        raise ValueError(f"Unknown controller variant: {variant}")

    dt_hr = pcfg.dt_s / 3600.0
    n = len(trace)
    t_air_hist: list[float] = []
    t_mass_hist: list[float] = []
    mass_sq_err: list[float] = []
    peak_powers: list[float] = []
    total_kwh = 0.0
    peak_kwh = 0.0
    total_cost = 0.0
    starts = 0
    prev_on = 0
    comfort_violations = 0
    max_overshoot_c = 0.0
    max_undershoot_c = 0.0

    for k, row in enumerate(trace):
        t_meas = plant.state.t_air_c + row["meas_noise_c"]
        if variant == "proposed":
            assert isinstance(ctrl, ThermalMassCBFController)
            fc = [
                (
                    trace[min(n - 1, k + j)]["t_out_c"],
                    trace[min(n - 1, k + j)]["q_sol_est"],
                    trace[min(n - 1, k + j)]["q_int_est"],
                    trace[min(n - 1, k + j)]["tou_rate"],
                )
                for j in range(ccfg.horizon_steps)
            ]
            u_on, mod, _, tm_hat = ctrl.step(t_meas, row["t_out_c"], row["q_sol_est"], row["q_int_est"], fc)
            mass_sq_err.append((tm_hat - plant.state.t_mass_c) ** 2)
        else:
            u_on, mod = ctrl.step(t_meas, row["hour"])  # type: ignore[attr-defined]

        if u_on == 1 and prev_on == 0:
            starts += 1
        prev_on = u_on

        out = plant.step(u_on, mod, row["t_out_c"], row["q_sol_true"], row["q_int_true"])
        ta = out["t_air_c"]
        p_kw = out["p_elec_kw"]
        t_air_hist.append(ta)
        t_mass_hist.append(out["t_mass_c"])

        step_kwh = p_kw * dt_hr
        total_kwh += step_kwh
        total_cost += step_kwh * row["tou_rate"]
        if ccfg.peak_start_hour <= row["hour"] < ccfg.peak_end_hour:
            peak_kwh += step_kwh
            peak_powers.append(p_kw)

        if ta > ccfg.t_max_c:
            comfort_violations += 1
            max_overshoot_c = max(max_overshoot_c, ta - ccfg.t_max_c)
        elif ta < ccfg.t_min_c:
            comfort_violations += 1
            max_undershoot_c = max(max_undershoot_c, ccfg.t_min_c - ta)

    peak_avg_kw = sum(peak_powers) / max(1, len(peak_powers))
    peak_max_kw = max(peak_powers) if peak_powers else 0.0
    observer_rmse_c = math.sqrt(sum(mass_sq_err[48:]) / max(1, len(mass_sq_err[48:]))) if len(mass_sq_err) > 48 else 0.0

    return {
        "variant": variant,
        "steps": n,
        "comfort_violations": comfort_violations,
        "max_overshoot_c": round(max_overshoot_c, 4),
        "max_undershoot_c": round(max_undershoot_c, 4),
        "short_cycle_violations": int(getattr(ctrl, "short_cycle_violations", 0)),
        "compressor_starts": starts,
        "total_kwh": round(total_kwh, 3),
        "peak_window_kwh": round(peak_kwh, 3),
        "peak_window_avg_kw": round(peak_avg_kw, 4),
        "peak_window_max_kw": round(peak_max_kw, 4),
        "tou_cost_usd": round(total_cost, 3),
        "observer_mass_rmse_c": round(observer_rmse_c, 4),
        "cbf_interventions": int(getattr(ctrl, "cbf_interventions", 0)),
        "dwell_holds": int(getattr(ctrl, "dwell_holds", 0)),
        "t_air_min_c": round(min(t_air_hist), 3),
        "t_air_max_c": round(max(t_air_hist), 3),
    }
