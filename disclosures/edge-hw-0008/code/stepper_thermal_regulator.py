# Copyright 2026 Open Prior Art Archive Contributors
# SPDX-License-Identifier: Apache-2.0
"""Thermal-aware stepper-motor microstepping current regulator.

Couples an online two-node winding/housing RC Luenberger thermal observer with
back-EMF load-angle stall-margin estimation, asymmetric current slew scaling,
and a C1 cubic-Hermite thermal-ceiling torque/velocity derating envelope.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

import numpy as np

ALPHA_CU_PER_C = 0.00393  # Copper temperature coefficient of resistance (1/K)
PolicyName = Literal["fixed_peak_current", "fixed_eco_current", "thermal_aware_regulator"]


def _wrap_pi(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def _hermite_smoothstep(x: float) -> float:
    s = min(1.0, max(0.0, x))
    return s * s * (3.0 - 2.0 * s)


def copper_resistance(r_25: float, temp_w_c: float) -> float:
    """Temperature-dependent effective two-phase winding resistance (ohm)."""
    return r_25 * (1.0 + ALPHA_CU_PER_C * (temp_w_c - 25.0))


@dataclass(frozen=True)
class StepperPlantConfig:
    """Electromechanical and two-node RC thermal parameters for a bipolar stepper."""

    pole_pairs: int = 50
    inertia_kg_m2: float = 6.0e-5
    torque_const_nm_per_a: float = 0.24
    viscous_nm_s_per_rad: float = 3.0e-3
    r_winding_25_ohm: float = 2.8
    core_loss_coeff: float = 2.0e-5
    c_winding_j_per_k: float = 8.0
    c_housing_j_per_k: float = 22.0
    r_wh_k_per_w: float = 1.2
    r_ha_k_per_w: float = 7.6
    i_max_a: float = 1.68
    i_eco_a: float = 1.00
    emf_noise_std_v: float = 0.025
    thermistor_noise_std_c: float = 0.35
    dt_s: float = 0.001

    def __post_init__(self) -> None:
        if self.pole_pairs < 1:
            raise ValueError("pole_pairs must be >= 1")
        for name in (
            "inertia_kg_m2",
            "torque_const_nm_per_a",
            "r_winding_25_ohm",
            "c_winding_j_per_k",
            "c_housing_j_per_k",
            "r_wh_k_per_w",
            "r_ha_k_per_w",
            "i_max_a",
            "i_eco_a",
            "dt_s",
        ):
            if getattr(self, name) <= 0.0:
                raise ValueError(f"{name} must be positive")
        if self.viscous_nm_s_per_rad < 0.0 or self.core_loss_coeff < 0.0:
            raise ValueError("viscous_nm_s_per_rad and core_loss_coeff must be >= 0")
        if self.emf_noise_std_v < 0.0 or self.thermistor_noise_std_c < 0.0:
            raise ValueError("noise standard deviations must be >= 0")
        if self.i_eco_a > self.i_max_a:
            raise ValueError("i_eco_a must be <= i_max_a")


@dataclass(frozen=True)
class RegulatorConfig:
    """Closed-loop observer, stall-margin scaler, and thermal-derating parameters."""

    i_min_a: float = 0.72
    i_max_a: float = 1.68
    i_low_speed_a: float = 1.25
    margin_boost: float = 0.74
    margin_trim: float = 0.86
    slew_up_a_per_s: float = 48.0
    slew_down_a_per_s: float = 0.45
    omega_emf_min_rad_s: float = 3.0
    alpha_emf: float = 0.28
    observer_gain_h: float = 0.45
    t_soft_c: float = 82.0
    t_ceiling_c: float = 100.0
    t_fault_c: float = 115.0
    t_amb_ref_c: float = 50.0
    v_min_scale: float = 0.50
    thermal_guard_c: float = 1.8

    def __post_init__(self) -> None:
        if not (0.0 < self.i_min_a < self.i_max_a):
            raise ValueError("require 0 < i_min_a < i_max_a")
        if not (self.i_min_a <= self.i_low_speed_a <= self.i_max_a):
            raise ValueError("i_low_speed_a must lie in [i_min_a, i_max_a]")
        if not (0.0 < self.margin_boost < self.margin_trim < 1.0):
            raise ValueError("require 0 < margin_boost < margin_trim < 1")
        if self.slew_up_a_per_s <= 0.0 or self.slew_down_a_per_s <= 0.0:
            raise ValueError("slew rates must be positive")
        if self.omega_emf_min_rad_s <= 0.0:
            raise ValueError("omega_emf_min_rad_s must be positive")
        if not (0.0 < self.alpha_emf <= 1.0):
            raise ValueError("alpha_emf must lie in (0, 1]")
        if self.observer_gain_h <= 0.0:
            raise ValueError("observer_gain_h must be positive")
        if not (self.t_soft_c < self.t_ceiling_c < self.t_fault_c):
            raise ValueError("require t_soft_c < t_ceiling_c < t_fault_c")
        if not (0.05 <= self.v_min_scale <= 1.0):
            raise ValueError("v_min_scale must lie in [0.05, 1.0]")
        if self.thermal_guard_c < 0.0:
            raise ValueError("thermal_guard_c must be >= 0")


@dataclass(frozen=True)
class WorkloadScenario:
    """Deterministic motion and friction workload profile."""

    name: str
    duration_s: float
    t_amb_c: float
    t_w_init_c: float
    t_h_init_c: float
    profile_kind: Literal["variable_friction", "thermal_stress"]
    seed: int = 20261224

    def target_speed_and_load(self, t_s: float) -> tuple[float, float]:
        """Return (commanded mechanical speed rad/s, external friction torque N*m)."""
        if self.profile_kind == "variable_friction":
            if t_s < 1.0:
                omega_cmd = 18.0 * (t_s / 1.0)
                tau_load = 0.045
            elif t_s < 8.0:
                omega_cmd = 18.0
                tau_load = 0.042
            elif t_s < 10.5:
                omega_cmd = 18.0
                # Rapid binding / friction spike ramped over 120 ms
                ramp = min(1.0, (t_s - 8.0) / 0.12)
                tau_load = 0.042 + ramp * (0.210 - 0.042)
            elif t_s < 16.0:
                omega_cmd = 18.0
                tau_load = 0.045
            elif t_s < 20.0:
                omega_cmd = 20.0
                tau_load = 0.095
            elif t_s < 24.0:
                omega_cmd = 18.0
                ramp = min(1.0, (t_s - 20.0) / 0.12)
                tau_load = 0.095 + ramp * (0.225 - 0.095)
            else:
                omega_cmd = 16.0
                tau_load = 0.045
            return omega_cmd, tau_load

        # High-ambient sustained thermal-stress scenario (forces thermal derating)
        omega_cmd = 18.0 if t_s >= 1.5 else 18.0 * (t_s / 1.5)
        if 35.0 <= t_s < 43.0:
            ramp = min(1.0, (t_s - 35.0) / 0.15)
            tau_load = 0.215 + ramp * (0.245 - 0.215)
        elif 85.0 <= t_s < 93.0:
            ramp = min(1.0, (t_s - 85.0) / 0.15)
            tau_load = 0.215 + ramp * (0.245 - 0.215)
        else:
            tau_load = 0.215
        return omega_cmd, tau_load


class WindingThermalObserver:
    """Two-node RC Luenberger observer estimating winding temperature from housing sensor."""

    def __init__(self, plant: StepperPlantConfig, gain_h: float, t_w0: float, t_h0: float) -> None:
        self._plant = plant
        self._gain_h = gain_h
        self.t_w_hat = float(t_w0)
        self.t_h_hat = float(t_h0)

    def update(self, i_coil_a: float, omega_m: float, t_h_meas_c: float, t_amb_c: float) -> float:
        p = self._plant
        dt = p.dt_s
        r_hat = copper_resistance(p.r_winding_25_ohm, self.t_w_hat)
        p_loss = (i_coil_a * i_coil_a) * r_hat + p.core_loss_coeff * (omega_m * omega_m)

        dt_w = (p_loss - (self.t_w_hat - self.t_h_hat) / p.r_wh_k_per_w) / p.c_winding_j_per_k
        dt_h = (
            (self.t_w_hat - self.t_h_hat) / p.r_wh_k_per_w
            - (self.t_h_hat - t_amb_c) / p.r_ha_k_per_w
        ) / p.c_housing_j_per_k + self._gain_h * (t_h_meas_c - self.t_h_hat)

        self.t_w_hat += dt_w * dt
        self.t_h_hat += dt_h * dt
        return self.t_w_hat


class BackEmfStallEstimator:
    """Sensorless load-angle and cosine stall-margin estimator from phase back-EMF."""

    def __init__(self, alpha_emf: float, omega_emf_min: float) -> None:
        self._alpha = alpha_emf
        self._omega_min = omega_emf_min
        self._delta_filt = 0.25
        self.stall_margin_hat = math.cos(self._delta_filt)
        self.emf_active = False

    def update(self, e_inphase_meas: float, e_quad_meas: float, omega_cmd: float) -> tuple[float, float]:
        if abs(omega_cmd) < self._omega_min:
            self.emf_active = False
            return self.stall_margin_hat, 0.0

        self.emf_active = True
        sign_w = 1.0 if omega_cmd >= 0.0 else -1.0
        # Rectify relative to commanded travel direction; if e_quad <= 0, load angle >= pi/2.
        ei = max(0.0, sign_w * e_inphase_meas)
        eq = max(1.0e-4, sign_w * e_quad_meas)
        delta_inst = min(math.pi * 0.5, max(0.0, math.atan2(ei, eq)))
        self._delta_filt = (1.0 - self._alpha) * self._delta_filt + self._alpha * delta_inst
        self.stall_margin_hat = math.cos(self._delta_filt)
        blend = min(1.0, (abs(omega_cmd) - self._omega_min) / max(1.0, self._omega_min))
        return self.stall_margin_hat, blend


class ThermalAwareStepperRegulator:
    """Asymmetric stall-margin current scaler with smooth C1 Hermite thermal derating."""

    def __init__(self, plant: StepperPlantConfig, cfg: RegulatorConfig, t_w0: float, t_h0: float) -> None:
        self._plant = plant
        self._cfg = cfg
        self.observer = WindingThermalObserver(plant, cfg.observer_gain_h, t_w0, t_h0)
        self.stall_est = BackEmfStallEstimator(cfg.alpha_emf, cfg.omega_emf_min_rad_s)
        self.i_cmd_a = cfg.i_low_speed_a
        self.v_scale = 1.0
        self.fault_latched = False

    def continuous_safe_current(self, t_amb_c: float) -> float:
        """Exact steady-state safe current holding winding temperature <= ceiling - guard."""
        p = self._plant
        c = self._cfg
        t_target = c.t_ceiling_c - c.thermal_guard_c
        delta_t = max(1.0, t_target - t_amb_c)
        r_tot = p.r_wh_k_per_w + p.r_ha_k_per_w
        r_ceil = copper_resistance(p.r_winding_25_ohm, t_target)
        # Deduct a small reserve for core iron loss at cruise speed.
        p_safe = max(0.1, delta_t / r_tot - 0.08)
        return min(c.i_max_a, max(c.i_min_a, math.sqrt(p_safe / r_ceil)))

    def thermal_envelope(self, t_w_hat: float, t_amb_c: float) -> tuple[float, float]:
        """Return (i_thermal_cap_a, velocity_scale) using C1 cubic-Hermite blending."""
        c = self._cfg
        t_eff_ceil = c.t_ceiling_c - c.thermal_guard_c
        if t_w_hat >= c.t_fault_c:
            self.fault_latched = True
        if self.fault_latched:
            return c.i_min_a, c.v_min_scale

        s = (t_w_hat - c.t_soft_c) / max(1.0e-6, t_eff_ceil - c.t_soft_c)
        h = _hermite_smoothstep(s)
        i_safe = self.continuous_safe_current(max(t_amb_c, c.t_amb_ref_c))
        i_cap = c.i_max_a - h * (c.i_max_a - i_safe)
        v_scale = 1.0 - h * (1.0 - c.v_min_scale)
        return i_cap, v_scale

    def step(
        self,
        e_inphase_meas: float,
        e_quad_meas: float,
        omega_cmd: float,
        t_h_meas_c: float,
        t_amb_c: float,
    ) -> tuple[float, float, float, float]:
        """Advance observer/estimator and return (i_cmd_a, v_scale, t_w_hat, stall_margin_hat)."""
        c = self._cfg
        dt = self._plant.dt_s

        t_w_hat = self.observer.update(self.i_cmd_a, omega_cmd * self.v_scale, t_h_meas_c, t_amb_c)
        margin_hat, blend = self.stall_est.update(e_inphase_meas, e_quad_meas, omega_cmd * self.v_scale)
        i_therm_cap, v_scale = self.thermal_envelope(t_w_hat, t_amb_c)

        # Asymmetric stall-margin current demand with hysteresis deadband.
        i_next = self.i_cmd_a
        if not self.stall_est.emf_active:
            target = c.i_low_speed_a
            if i_next < target:
                i_next = min(target, i_next + c.slew_up_a_per_s * dt)
            else:
                i_next = max(target, i_next - c.slew_down_a_per_s * dt)
        else:
            if margin_hat < c.margin_boost:
                # Scale attack rate by margin deficit for fast jam recovery.
                urgency = min(3.0, 1.0 + 3.0 * (c.margin_boost - margin_hat))
                i_next += c.slew_up_a_per_s * urgency * dt
            elif margin_hat > c.margin_trim:
                i_next -= c.slew_down_a_per_s * dt

            # Blend toward low-speed floor near crossover speed.
            floor_a = c.i_min_a + (1.0 - blend) * (c.i_low_speed_a - c.i_min_a)
            i_next = max(floor_a, i_next)

        i_next = min(i_therm_cap, max(c.i_min_a, i_next))
        self.i_cmd_a = i_next
        self.v_scale = v_scale
        return self.i_cmd_a, self.v_scale, t_w_hat, margin_hat


@dataclass(frozen=True)
class SimulationSummary:
    """Aggregate metrics for one policy on one scenario."""

    scenario: str
    policy: str
    duration_s: float
    steps_simulated: int
    skipped_full_steps: int
    max_abs_load_angle_deg: float
    copper_energy_j: float
    mean_copper_power_w: float
    mean_current_a: float
    max_current_a: float
    max_t_w_true_c: float
    final_t_w_true_c: float
    max_t_w_hat_c: float
    observer_rmse_c: float
    observer_max_err_c: float
    observer_final_err_c: float
    min_v_scale: float
    thermal_ceiling_violations: int
    min_stall_margin_true: float
    jam_peak_current_a: float


def _rk4_mech_step(
    theta_e: float,
    omega_m: float,
    theta_e_cmd: float,
    i_coil: float,
    tau_load: float,
    plant: StepperPlantConfig,
) -> tuple[float, float]:
    """Integrate electrical rotor angle and mechanical velocity via RK4."""
    p = plant.pole_pairs
    k_t = plant.torque_const_nm_per_a
    j = plant.inertia_kg_m2
    b = plant.viscous_nm_s_per_rad
    dt = plant.dt_s

    def deriv(th_e: float, om: float) -> tuple[float, float]:
        delta = _wrap_pi(theta_e_cmd - th_e)
        tau_em = k_t * i_coil * math.sin(delta)
        d_th = p * om
        d_om = (tau_em - b * om - tau_load) / j
        return d_th, d_om

    k1_t, k1_o = deriv(theta_e, omega_m)
    k2_t, k2_o = deriv(theta_e + 0.5 * dt * k1_t, omega_m + 0.5 * dt * k1_o)
    k3_t, k3_o = deriv(theta_e + 0.5 * dt * k2_t, omega_m + 0.5 * dt * k2_o)
    k4_t, k4_o = deriv(theta_e + dt * k3_t, omega_m + dt * k3_o)

    next_th = theta_e + (dt / 6.0) * (k1_t + 2.0 * k2_t + 2.0 * k3_t + k4_t)
    next_om = omega_m + (dt / 6.0) * (k1_o + 2.0 * k2_o + 2.0 * k3_o + k4_o)
    return next_th, next_om


def simulate_policy(
    scenario: WorkloadScenario,
    policy: PolicyName,
    plant: StepperPlantConfig | None = None,
    reg_cfg: RegulatorConfig | None = None,
) -> SimulationSummary:
    """Run deterministic closed-loop simulation of one driving policy."""
    p = plant or StepperPlantConfig()
    rc = reg_cfg or RegulatorConfig(i_max_a=p.i_max_a)
    rng = np.random.default_rng(scenario.seed)

    n_steps = int(round(scenario.duration_s / p.dt_s))
    theta_e = 0.0
    theta_e_cmd = 0.0
    omega_m = 0.0
    t_w = scenario.t_w_init_c
    t_h = scenario.t_h_init_c

    # Observer initializes solely from housing thermistor (no oracle winding temperature).
    regulator = ThermalAwareStepperRegulator(p, rc, t_w0=t_h, t_h0=t_h)
    i_coil = p.i_max_a if policy == "fixed_peak_current" else (p.i_eco_a if policy == "fixed_eco_current" else rc.i_low_speed_a)
    v_scale = 1.0

    skipped_full_steps = 0
    max_abs_delta = 0.0
    copper_energy = 0.0
    sum_current = 0.0
    max_current = 0.0
    max_t_w = t_w
    max_t_w_hat = t_w
    sum_sq_err = 0.0
    max_obs_err = 0.0
    last_obs_err = 0.0
    min_v_scale = 1.0
    ceiling_violations = 0
    min_margin_true = 1.0
    jam_peak_current = 0.0

    for k in range(n_steps):
        t_s = k * p.dt_s
        omega_cmd, tau_load = scenario.target_speed_and_load(t_s)
        eff_omega_cmd = omega_cmd * v_scale
        theta_e_cmd += p.pole_pairs * eff_omega_cmd * p.dt_s

        # Electromechanical step
        theta_e, omega_m = _rk4_mech_step(theta_e, omega_m, theta_e_cmd, i_coil, tau_load, p)
        raw_delta = theta_e_cmd - theta_e
        if abs(raw_delta) >= math.pi:
            slips = int(abs(raw_delta) // (2.0 * math.pi)) + (1 if (abs(raw_delta) % (2.0 * math.pi)) >= math.pi else 0)
            skipped_full_steps += 4 * slips
            shift = 2.0 * math.pi * slips * (1.0 if raw_delta > 0.0 else -1.0)
            theta_e_cmd -= shift
            raw_delta -= shift
        delta = _wrap_pi(raw_delta)
        abs_delta = abs(delta)
        if abs_delta > max_abs_delta:
            max_abs_delta = abs_delta
        margin_true = math.cos(min(math.pi * 0.5, abs_delta))
        if margin_true < min_margin_true:
            min_margin_true = margin_true

        # Energy-consistent phase back-EMF observables with deterministic sensor noise
        e_inphase_meas = p.torque_const_nm_per_a * omega_m * math.sin(delta) + float(rng.normal(0.0, p.emf_noise_std_v))
        e_quad_meas = p.torque_const_nm_per_a * omega_m * math.cos(delta) + float(rng.normal(0.0, p.emf_noise_std_v))
        t_h_meas = t_h + float(rng.normal(0.0, p.thermistor_noise_std_c))

        # True two-node RC thermal update
        r_true = copper_resistance(p.r_winding_25_ohm, t_w)
        p_cu = (i_coil * i_coil) * r_true
        p_core = p.core_loss_coeff * (omega_m * omega_m)
        dt_w = (p_cu + p_core - (t_w - t_h) / p.r_wh_k_per_w) / p.c_winding_j_per_k
        dt_h = (
            (t_w - t_h) / p.r_wh_k_per_w
            - (t_h - scenario.t_amb_c) / p.r_ha_k_per_w
        ) / p.c_housing_j_per_k
        t_w += dt_w * p.dt_s
        t_h += dt_h * p.dt_s

        copper_energy += p_cu * p.dt_s
        sum_current += i_coil
        if i_coil > max_current:
            max_current = i_coil
        if t_w > max_t_w:
            max_t_w = t_w
        if t_w > rc.t_ceiling_c:
            ceiling_violations += 1
        if scenario.profile_kind == "variable_friction" and (8.0 <= t_s < 10.5 or 20.0 <= t_s < 24.0):
            if i_coil > jam_peak_current:
                jam_peak_current = i_coil

        # Control update for next step
        if policy == "fixed_peak_current":
            i_coil = p.i_max_a
            v_scale = 1.0
            t_w_hat = regulator.observer.update(i_coil, eff_omega_cmd, t_h_meas, scenario.t_amb_c)
        elif policy == "fixed_eco_current":
            i_coil = p.i_eco_a
            v_scale = 1.0
            t_w_hat = regulator.observer.update(i_coil, eff_omega_cmd, t_h_meas, scenario.t_amb_c)
        elif policy == "thermal_aware_regulator":
            i_coil, v_scale, t_w_hat, _ = regulator.step(
                e_inphase_meas=e_inphase_meas,
                e_quad_meas=e_quad_meas,
                omega_cmd=omega_cmd,
                t_h_meas_c=t_h_meas,
                t_amb_c=scenario.t_amb_c,
            )
        else:
            raise ValueError(f"Unknown policy: {policy}")

        if t_w_hat > max_t_w_hat:
            max_t_w_hat = t_w_hat
        err = t_w_hat - t_w
        last_obs_err = abs(err)
        sum_sq_err += err * err
        if last_obs_err > max_obs_err:
            max_obs_err = last_obs_err
        if v_scale < min_v_scale:
            min_v_scale = v_scale

    return SimulationSummary(
        scenario=scenario.name,
        policy=policy,
        duration_s=scenario.duration_s,
        steps_simulated=n_steps,
        skipped_full_steps=skipped_full_steps,
        max_abs_load_angle_deg=round(math.degrees(max_abs_delta), 2),
        copper_energy_j=round(copper_energy, 2),
        mean_copper_power_w=round(copper_energy / scenario.duration_s, 3),
        mean_current_a=round(sum_current / n_steps, 4),
        max_current_a=round(max_current, 4),
        max_t_w_true_c=round(max_t_w, 2),
        final_t_w_true_c=round(t_w, 2),
        max_t_w_hat_c=round(max_t_w_hat, 2),
        observer_rmse_c=round(math.sqrt(sum_sq_err / n_steps), 3),
        observer_max_err_c=round(max_obs_err, 3),
        observer_final_err_c=round(last_obs_err, 3),
        min_v_scale=round(min_v_scale, 4),
        thermal_ceiling_violations=ceiling_violations,
        min_stall_margin_true=round(min_margin_true, 4),
        jam_peak_current_a=round(jam_peak_current, 4),
    )


def default_scenarios(seed: int = 20261224) -> tuple[WorkloadScenario, WorkloadScenario]:
    """Return the two canonical benchmark workloads (variable friction and thermal stress)."""
    scenario_a = WorkloadScenario(
        name="scenario_a_variable_friction",
        duration_s=28.0,
        t_amb_c=25.0,
        t_w_init_c=32.0,
        t_h_init_c=28.0,
        profile_kind="variable_friction",
        seed=seed,
    )
    scenario_b = WorkloadScenario(
        name="scenario_b_thermal_stress",
        duration_s=120.0,
        t_amb_c=50.0,
        t_w_init_c=82.0,
        t_h_init_c=74.0,
        profile_kind="thermal_stress",
        seed=seed + 1,
    )
    return scenario_a, scenario_b
