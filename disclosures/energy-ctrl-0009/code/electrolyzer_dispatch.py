# Copyright 2026 ambientchiefbridge-cmd (Open Prior Art Archive)
# SPDX-License-Identifier: Apache-2.0
"""Multi-stack PEM/alkaline electrolyzer dispatch with TR-CBF, BP-CBF, and BESS bridging."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

import numpy as np

PolicyName = Literal[
    "naive_threshold_staging",
    "greedy_battery_staging",
    "thermal_barrier_dispatch",
]

STATE_OFF = 0
STATE_WARM_STANDBY = 1
STATE_ONLINE = 2

R_GAS_J_PER_MOL_K = 8.314462618
M_H2_KG_PER_MOL = 0.00201588
HHV_H2_KWH_PER_KG = 39.41


@dataclass(frozen=True)
class StackSpec:
    """Physical and thermal specification for one modular electrolyzer stack."""

    name: str
    p_rated_kw: float = 100.0
    p_min_kw: float = 18.0
    p_standby_kw: float = 2.5
    c_th_kj_per_k: float = 660.0
    r_th_k_per_kw: float = 12.5
    q_cool_max_kw: float = 45.0
    t_op_c: float = 65.0
    t_warm_c: float = 50.0
    t_cold_c: float = 40.0
    t_max_c: float = 72.0

    def __post_init__(self) -> None:
        if self.p_rated_kw <= 0.0:
            raise ValueError("p_rated_kw must be positive")
        if not (0.0 < self.p_min_kw < self.p_rated_kw):
            raise ValueError("p_min_kw must lie in (0, p_rated_kw)")
        if self.p_standby_kw < 0.0 or self.p_standby_kw >= self.p_min_kw:
            raise ValueError("p_standby_kw must lie in [0, p_min_kw)")
        if self.c_th_kj_per_k <= 0.0 or self.r_th_k_per_kw <= 0.0:
            raise ValueError("thermal capacitance and resistance must be positive")
        if self.q_cool_max_kw <= 0.0:
            raise ValueError("q_cool_max_kw must be positive")
        if not (self.t_cold_c < self.t_warm_c < self.t_op_c < self.t_max_c):
            raise ValueError("must satisfy t_cold_c < t_warm_c < t_op_c < t_max_c")


def default_stacks() -> tuple[StackSpec, ...]:
    """Return four heterogeneous 100 kW modular electrolyzer stacks."""
    return (
        StackSpec("S0", p_rated_kw=100.0, p_min_kw=18.0, p_standby_kw=2.5, c_th_kj_per_k=620.0, r_th_k_per_kw=12.0),
        StackSpec("S1", p_rated_kw=100.0, p_min_kw=18.0, p_standby_kw=2.5, c_th_kj_per_k=660.0, r_th_k_per_kw=12.5),
        StackSpec("S2", p_rated_kw=100.0, p_min_kw=18.0, p_standby_kw=2.5, c_th_kj_per_k=700.0, r_th_k_per_kw=13.0),
        StackSpec("S3", p_rated_kw=100.0, p_min_kw=18.0, p_standby_kw=2.5, c_th_kj_per_k=740.0, r_th_k_per_kw=13.5),
    )


@dataclass(frozen=True)
class PlantConfig:
    """Simulation horizon, hydrogen buffer vessel, auxiliary BESS, and safety limits."""

    dt_s: float = 60.0
    horizon_h: float = 48.0
    substeps: int = 6
    t_amb_c: float = 20.0
    v_tank_m3: float = 2.5
    t_tank_k: float = 300.0
    p_buf_min_bar: float = 30.0
    p_buf_max_bar: float = 200.0
    p_buf_init_bar: float = 150.0
    e_bat_kwh: float = 80.0
    p_bat_max_kw: float = 60.0
    soc_min: float = 0.15
    soc_max: float = 0.90
    soc_init: float = 0.55
    eta_bat: float = 0.95
    r_max_k_per_min: float = 1.5
    crossover_limit_pct: float = 2.0
    t_init_c: float = 54.0
    seed: int = 20261227

    def __post_init__(self) -> None:
        if self.dt_s <= 0.0 or self.horizon_h <= 0.0 or self.substeps < 1:
            raise ValueError("dt_s, horizon_h must be positive and substeps >= 1")
        if self.v_tank_m3 <= 0.0 or self.t_tank_k <= 0.0:
            raise ValueError("tank volume and temperature must be positive")
        if not (0.0 < self.p_buf_min_bar <= self.p_buf_init_bar <= self.p_buf_max_bar):
            raise ValueError("must satisfy 0 < p_buf_min_bar <= p_buf_init_bar <= p_buf_max_bar")
        if self.e_bat_kwh <= 0.0 or self.p_bat_max_kw <= 0.0:
            raise ValueError("battery energy and power limits must be positive")
        if not (0.0 <= self.soc_min <= self.soc_init <= self.soc_max <= 1.0):
            raise ValueError("must satisfy 0 <= soc_min <= soc_init <= soc_max <= 1")
        if not (0.5 <= self.eta_bat <= 1.0):
            raise ValueError("eta_bat must lie in [0.5, 1.0]")
        if self.r_max_k_per_min <= 0.0 or self.crossover_limit_pct <= 0.0:
            raise ValueError("safety limits must be positive")


@dataclass(frozen=True)
class ControllerConfig:
    """Operating parameters for the barrier-coordinated dispatch controller."""

    p_turndown_guard_kw: float = 2.0
    r_margin_k_per_min: float = 0.12
    p_buf_margin_bar: float = 3.0
    gamma_p: float = 0.45
    soc_bridge_reserve: float = 0.28
    standby_hold_steps: int = 20
    stage_up_hysteresis_kw: float = 8.0
    min_run_steps: int = 4

    def __post_init__(self) -> None:
        if self.p_turndown_guard_kw < 0.0:
            raise ValueError("p_turndown_guard_kw must be non-negative")
        if self.r_margin_k_per_min < 0.0:
            raise ValueError("r_margin_k_per_min must be non-negative")
        if self.p_buf_margin_bar < 0.0:
            raise ValueError("p_buf_margin_bar must be non-negative")
        if not (0.0 < self.gamma_p <= 1.0):
            raise ValueError("gamma_p must lie in (0, 1]")
        if not (0.0 <= self.soc_bridge_reserve <= 1.0):
            raise ValueError("soc_bridge_reserve must lie in [0, 1]")
        if self.standby_hold_steps < 0 or self.min_run_steps < 1:
            raise ValueError("invalid hold/min_run step counts")
        if self.stage_up_hysteresis_kw < 0.0:
            raise ValueError("stage_up_hysteresis_kw must be non-negative")


@dataclass(frozen=True)
class SimulationMetrics:
    """Aggregate safety, thermal, inventory, and yield telemetry for one policy run."""

    policy: PolicyName
    total_renewable_kwh: float
    utilized_kwh: float
    curtailed_kwh: float
    curtailment_pct: float
    total_h2_kg: float
    vented_h2_kg: float
    offtake_served_kg: float
    offtake_shortfall_kg: float
    specific_energy_kwh_per_kg: float
    cold_start_cycles: int
    turndown_violation_steps: int
    crossover_trips: int
    thermal_ramp_violations: int
    max_abs_dt_dt_k_per_min: float
    pressure_violations: int
    min_pressure_bar: float
    max_pressure_bar: float
    min_soc: float
    max_soc: float
    standby_steps: int
    thermal_barrier_clamps: int
    pressure_barrier_clamps: int


def bar_per_kg_h2(plant: PlantConfig) -> float:
    """Ideal-gas pressure sensitivity (bar per kg of stored H2) for buffer vessel."""
    return (R_GAS_J_PER_MOL_K * plant.t_tank_k) / (M_H2_KG_PER_MOL * plant.v_tank_m3) * 1e-5


def stack_hhv_efficiency(load_frac: float, temp_c: float, spec: StackSpec) -> float:
    """Faradaic/voltage HHV efficiency as a smooth function of load fraction and temperature."""
    if load_frac <= 0.0:
        return 0.0
    f = min(max(load_frac, 0.0), 1.2)
    # Peak efficiency near 0.35-0.45 rated load; slight cold-stack penalty below t_op_c.
    temp_pen = 0.05 * max(0.0, (spec.t_op_c - temp_c) / 45.0)
    eta = 0.77 - 0.13 * f - 0.025 * ((f - 0.38) ** 2) - temp_pen
    if f < 0.15:
        eta -= 0.08 * ((0.15 - f) / 0.15)
    return min(max(eta, 0.48), 0.79)


def stack_waste_heat_kw(p_kw: float, temp_c: float, spec: StackSpec) -> float:
    """Waste heat power rejected into stack thermal mass (kW)."""
    if p_kw <= 0.0:
        return 0.0
    load_frac = p_kw / spec.p_rated_kw
    # Thermoneutral fraction slightly exceeds HHV conversion efficiency because of auxiliary losses.
    eta_th = min(0.84, stack_hhv_efficiency(load_frac, temp_c, spec) + 0.04)
    return p_kw * (1.0 - eta_th)


def _invert_waste_heat_for_max_power(
    q_waste_cap_kw: float,
    temp_c: float,
    spec: StackSpec,
) -> float:
    """Monotone bisection finding maximum stack power P in [0, P_rated] with Q_waste(P) <= cap."""
    if q_waste_cap_kw <= 0.0:
        return 0.0
    if stack_waste_heat_kw(spec.p_rated_kw, temp_c, spec) <= q_waste_cap_kw:
        return spec.p_rated_kw
    lo, hi = 0.0, spec.p_rated_kw
    for _ in range(24):
        mid = 0.5 * (lo + hi)
        if stack_waste_heat_kw(mid, temp_c, spec) <= q_waste_cap_kw:
            lo = mid
        else:
            hi = mid
    return lo


def h2_kg_per_kwh(load_frac: float, temp_c: float, spec: StackSpec) -> float:
    """Instantaneous hydrogen yield in kg per kWh of electrical input."""
    return stack_hhv_efficiency(load_frac, temp_c, spec) / HHV_H2_KWH_PER_KG


def generate_profiles(plant: PlantConfig) -> tuple[np.ndarray, np.ndarray]:
    """Generate deterministic 48-hour intermittent renewable power (kW) and H2 offtake (kg/h)."""
    n_steps = int(round((plant.horizon_h * 3600.0) / plant.dt_s))
    rng = np.random.default_rng(plant.seed)
    t_h = (np.arange(n_steps, dtype=float) * plant.dt_s) / 3600.0

    # Clear-sky solar curve across two diurnal cycles (peak 300 kW).
    hour_mod = np.mod(t_h, 24.0)
    solar_clear = np.where(
        (hour_mod >= 6.0) & (hour_mod <= 18.0),
        300.0 * np.maximum(0.0, np.sin(math.pi * (hour_mod - 6.0) / 12.0)) ** 1.35,
        0.0,
    )

    # Correlated AR(1) cloud attenuation plus sharp multi-minute cloud-edge dropouts.
    cloud = np.ones(n_steps, dtype=float)
    z = 0.0
    for k in range(1, n_steps):
        z = 0.90 * z + rng.normal(0.0, 0.24)
        cloud[k] = min(max(0.76 + 0.34 * math.tanh(z), 0.14), 1.0)
    # Inject deterministic deep cloud transients (10-18 min drops) during peak solar.
    for start_h, dur_min, depth in (
        (10.5, 14, 0.14),
        (13.2, 16, 0.10),
        (33.8, 15, 0.12),
        (37.4, 18, 0.08),
    ):
        i0 = int(round((start_h * 3600.0) / plant.dt_s))
        i1 = min(n_steps, i0 + int(round((dur_min * 60.0) / plant.dt_s)))
        cloud[i0:i1] = np.minimum(cloud[i0:i1], depth)
    solar = solar_clear * cloud

    # Wind feed (0-230 kW) with diurnal trough and two deep overnight lulls.
    wind_base = 112.0 + 68.0 * np.sin(2.0 * math.pi * (t_h - 3.0) / 21.0)
    wind_ar = np.zeros(n_steps, dtype=float)
    w = 0.0
    for k in range(1, n_steps):
        w = 0.94 * w + rng.normal(0.0, 12.0)
        wind_ar[k] = w
    wind = np.clip(wind_base + wind_ar, 0.0, 230.0)
    for start_h, end_h, factor in ((2.5, 5.2, 0.05), (21.5, 25.0, 0.06), (43.0, 44.5, 0.08)):
        mask = (t_h >= start_h) & (t_h <= end_h)
        wind[mask] *= factor

    p_ren_kw = np.clip(solar + wind, 0.0, 460.0)

    # Industrial hydrogen offtake demand (2.0-3.0 kg/h, higher during daytime shifts).
    offtake_kg_h = 2.45 + 0.40 * np.sin(2.0 * math.pi * (t_h - 8.0) / 24.0) + 0.10 * np.cos(2.0 * math.pi * t_h / 12.0)
    offtake_kg_h = np.clip(offtake_kg_h, 2.0, 3.0)
    return p_ren_kw, offtake_kg_h


def _choose_barrier_dispatch(
    p_ren_kw: float,
    offtake_kg_h: float,
    temps_c: np.ndarray,
    states: np.ndarray,
    run_age: np.ndarray,
    standby_age: np.ndarray,
    cum_stress: np.ndarray,
    p_buf_bar: float,
    soc: float,
    stacks: tuple[StackSpec, ...],
    plant: PlantConfig,
    ctrl: ControllerConfig,
) -> tuple[np.ndarray, np.ndarray, float, int, int]:
    """Compute next stack states, powers, BESS net discharge (kW), and barrier clamp counts."""
    n = len(stacks)
    dt_h = plant.dt_s / 3600.0
    dp_per_kg = bar_per_kg_h2(plant)
    r_safe = max(0.05, plant.r_max_k_per_min - ctrl.r_margin_k_per_min)
    th_clamps = 0
    bp_clamps = 0

    # 1. Buffer-pressure control barrier function (BP-CBF) upper power ceiling.
    h_hi = plant.p_buf_max_bar - ctrl.p_buf_margin_bar - p_buf_bar
    max_dp_bar = max(0.0, ctrl.gamma_p * h_hi)
    # Allow steady offtake replacement plus bounded headroom rise.
    m_dot_offtake_kg_h = offtake_kg_h
    m_dot_cap_kg_h = max(0.0, m_dot_offtake_kg_h + (max_dp_bar / (dp_per_kg * dt_h)))
    # Conservative conversion from max H2 rate to electrical power using peak efficiency.
    best_kg_per_kwh = 0.78 / HHV_H2_KWH_PER_KG
    p_bank_cap_bp = m_dot_cap_kg_h / best_kg_per_kwh
    if p_ren_kw > p_bank_cap_bp + 1e-6:
        bp_clamps = 1

    # 2. Per-stack thermal-ramp control barrier function (TR-CBF) upper power cap.
    p_max_th = np.zeros(n, dtype=float)
    p_guard = np.array([s.p_min_kw + ctrl.p_turndown_guard_kw for s in stacks], dtype=float)
    for i, s in enumerate(stacks):
        loss_kw = (temps_c[i] - plant.t_amb_c) / s.r_th_k_per_kw
        # Cooling matches excess temperature smoothly above t_op_c, capped by ramp rate.
        q_cool_est = min(
            s.q_cool_max_kw,
            max(0.0, (temps_c[i] - (s.t_op_c - 1.5)) * 6.5),
        )
        max_q_cool = max(0.0, (r_safe / 60.0) * s.c_th_kj_per_k - loss_kw)
        # Active cooling used when hot stays within ramp limits.
        q_cool_avail = max(q_cool_est, 0.0)
        if temps_c[i] >= s.t_max_c - 1.5:
            q_cool_avail = max(q_cool_avail, min(s.q_cool_max_kw, max_q_cool + 0.0))
        q_waste_cap = (r_safe / 60.0) * s.c_th_kj_per_k + loss_kw + q_cool_avail
        p_cap = _invert_waste_heat_for_max_power(q_waste_cap, float(temps_c[i]), s)
        # Additional over-temperature cap approaching t_max_c.
        if temps_c[i] > s.t_op_c + 2.0:
            over = min(1.0, (temps_c[i] - (s.t_op_c + 2.0)) / max(0.5, s.t_max_c - (s.t_op_c + 2.0)))
            p_cap = min(p_cap, s.p_rated_kw * (1.0 - 0.55 * over))
        p_max_th[i] = max(0.0, min(s.p_rated_kw, p_cap))

    # Available BESS discharge powers: smoothing above soc_bridge_reserve, bridge below it.
    e_total_avail_kwh = max(0.0, (soc - plant.soc_min) * plant.e_bat_kwh)
    e_smooth_avail_kwh = max(0.0, (soc - ctrl.soc_bridge_reserve) * plant.e_bat_kwh)
    p_dis_total_max = min(plant.p_bat_max_kw, (e_total_avail_kwh * plant.eta_bat) / dt_h)
    p_dis_smooth_max = min(plant.p_bat_max_kw, (e_smooth_avail_kwh * plant.eta_bat) / dt_h)
    p_chg_max = min(
        plant.p_bat_max_kw,
        max(0.0, (plant.soc_max - soc) * plant.e_bat_kwh) / (dt_h * plant.eta_bat),
    )

    # Effective energy budget for operating online stacks (never exceed BP-CBF).
    # Use smoothing BESS power to buffer temporary dips, and keep full bridge reserve for turndown/standby.
    p_ren_capped = min(p_ren_kw, p_bank_cap_bp)
    p_avail_smooth = min(p_bank_cap_bp, p_ren_capped + p_dis_smooth_max)

    # Determine optimal active stack count with hysteresis and minimum-run hold.
    curr_online = [i for i in range(n) if states[i] == STATE_ONLINE]
    k_curr = len(curr_online)

    # Rank stacks for staying online / turning on: keep warm & already-online first, then low stress.
    def _rank_key(idx: int) -> tuple[int, int, float, float, int]:
        s = stacks[idx]
        is_on = 0 if states[idx] == STATE_ONLINE else 1
        is_warm = 0 if (temps_c[idx] >= s.t_cold_c or states[idx] == STATE_WARM_STANDBY) else 1
        return (is_on, is_warm, -float(temps_c[idx]), float(cum_stress[idx]), idx)

    ordered = sorted(range(n), key=_rank_key)

    # Maximum power we can deliver if k stacks run online.
    # Also ensure stacks that cannot even take p_guard under TR-CBF are not brought online.
    feasible_order = [i for i in ordered if p_max_th[i] >= p_guard[i]]
    max_feasible = len(feasible_order)

    # Keep online stacks riding through brief cloud drops using reserved BESS bridge.
    p_ren_plus_bridge = min(p_bank_cap_bp, p_ren_capped + p_dis_total_max)

    k_target = 0
    for k in range(1, max_feasible + 1):
        chosen_k = feasible_order[:k]
        p_min_req = float(sum(p_guard[i] for i in chosen_k))
        # Standby allowance for non-active warm stacks.
        p_stby_est = sum(stacks[i].p_standby_kw for i in range(n) if i not in chosen_k and (temps_c[i] >= stacks[i].t_cold_c))
        if k <= k_curr:
            # Retain stack if renewable + bridge BESS (or smoothing) covers minimum turndown.
            can_hold = (p_ren_plus_bridge >= p_min_req + 0.5 * p_stby_est)
            # Release excess stacks cleanly if renewable stays low and reserve is tight.
            if k > 1 and p_avail_smooth < p_min_req and soc <= ctrl.soc_bridge_reserve:
                can_hold = False
            if can_hold:
                k_target = k
        else:
            # Stage up only with renewable + hysteresis headroom (avoid cycling on battery alone).
            target_add_margin = (k - 1) * 44.0 + p_guard[chosen_k[-1]] + ctrl.stage_up_hysteresis_kw
            if p_ren_capped >= max(p_min_req + p_stby_est + ctrl.stage_up_hysteresis_kw, target_add_margin):
                k_target = k
            elif k == 1 and p_ren_capped >= p_min_req + ctrl.stage_up_hysteresis_kw:
                k_target = 1

    # Respect minimum run time while bridge power can keep a stack above p_min_kw.
    if k_curr > k_target:
        removable = [i for i in feasible_order if states[i] == STATE_ONLINE]
        protected = [i for i in removable if run_age[i] < ctrl.min_run_steps]
        if len(protected) > k_target:
            min_prot_kw = float(sum(p_guard[i] for i in protected[: len(protected)]))
            if p_ren_plus_bridge >= min_prot_kw:
                k_target = min(max_feasible, len(protected))

    # Build active set strictly from feasible_order, preserving currently online stacks first.
    active_set = set(feasible_order[:k_target])
    next_states = np.full(n, STATE_OFF, dtype=int)
    p_cmd = np.zeros(n, dtype=float)

    for i in active_set:
        next_states[i] = STATE_ONLINE
        p_cmd[i] = p_guard[i]

    # Place recently online or still-warm stacks into WARM_STANDBY when budget allows.
    standby_candidates = [
        i for i in range(n)
        if i not in active_set
        and (
            states[i] == STATE_ONLINE
            or (states[i] == STATE_WARM_STANDBY and standby_age[i] < ctrl.standby_hold_steps)
            or temps_c[i] >= stacks[i].t_cold_c + 2.0
        )
    ]
    standby_candidates.sort(key=lambda i: (-float(temps_c[i]), float(cum_stress[i]), i))

    p_used = float(np.sum(p_cmd))
    # Budget for standby: renewable headroom first, then reserved BESS bridge.
    p_stby_budget = max(0.0, (p_ren_kw + p_dis_total_max) - p_used)
    for i in standby_candidates:
        need = stacks[i].p_standby_kw
        if p_stby_budget >= need:
            next_states[i] = STATE_WARM_STANDBY
            p_cmd[i] = need
            p_used += need
            p_stby_budget -= need

    # Allocate remaining online power (within TR-CBF & BP-CBF) toward peak efficiency (~45% rated).
    p_online_floor = float(sum(p_cmd[i] for i in active_set))
    p_stby_total = p_used - p_online_floor
    # Reserve battery charging if renewable exceeds online demand; discharge only above reserve to smooth.
    if p_ren_capped >= p_used:
        online_target_total = min(p_bank_cap_bp, p_ren_capped - p_stby_total)
    else:
        # Deficit: draw only enough from battery to hold minimum floors + standby (bridge mode).
        online_target_total = p_online_floor

    extra = max(0.0, online_target_total - p_online_floor)
    active_list = sorted(active_set, key=lambda i: (p_cmd[i] / stacks[i].p_rated_kw, float(cum_stress[i]), i))

    # First pass: bring each active stack toward optimal 45% efficiency point.
    for i in active_list:
        if extra <= 1e-9:
            break
        opt_p = min(p_max_th[i], 0.45 * stacks[i].p_rated_kw)
        room = max(0.0, opt_p - p_cmd[i])
        grant = min(room, extra)
        p_cmd[i] += grant
        extra -= grant

    # Second pass: distribute surplus proportionally across remaining TR-CBF headroom.
    for _ in range(4):
        if extra <= 1e-9:
            break
        rooms = {i: max(0.0, p_max_th[i] - p_cmd[i]) for i in active_list}
        tot_room = sum(rooms.values())
        if tot_room <= 1e-9:
            th_clamps += 1
            break
        for i in active_list:
            grant = min(rooms[i], extra * (rooms[i] / tot_room))
            p_cmd[i] += grant
            extra -= grant

    if extra > 1e-3 and active_list:
        th_clamps += 1

    # Check if any active stack actually hit its TR-CBF cap while power remained.
    for i in active_list:
        if p_cmd[i] >= p_max_th[i] - 1e-3 and p_max_th[i] < stacks[i].p_rated_kw - 1e-3 and p_ren_capped > float(np.sum(p_cmd)):
            th_clamps = max(th_clamps, 1)

    total_load_kw = float(np.sum(p_cmd))
    net_diff = total_load_kw - p_ren_kw
    if net_diff >= 0.0:
        # Discharge BESS (positive p_bat_dis_kw).
        p_bat_dis_kw = min(net_diff, p_dis_total_max)
    else:
        # Charge BESS with excess renewable (negative p_bat_dis_kw).
        p_bat_dis_kw = -min(-net_diff, p_chg_max)

    return next_states, p_cmd, p_bat_dis_kw, (1 if th_clamps > 0 else 0), bp_clamps


def _choose_naive_dispatch(
    p_ren_kw: float,
    states: np.ndarray,
    low_load_timer: np.ndarray,
    p_buf_bar: float,
    stacks: tuple[StackSpec, ...],
    plant: PlantConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Naive threshold staging: no BESS, no warm standby, no TR-CBF/BP-CBF, 2-step drop debounce."""
    n = len(stacks)
    next_states = np.full(n, STATE_OFF, dtype=int)
    p_cmd = np.zeros(n, dtype=float)
    if p_buf_bar >= plant.p_buf_max_bar:
        low_load_timer[:] = 0
        return next_states, p_cmd

    # Naive fixed power bands turn stacks on abruptly; keep falling stacks on for 2 steps.
    k_want = int(math.ceil(p_ren_kw / 100.0)) if p_ren_kw > 6.0 else 0
    k_want = min(n, max(0, k_want))
    curr_on = [i for i in range(n) if states[i] == STATE_ONLINE]
    active = list(range(k_want))
    for i in curr_on:
        if i not in active and p_ren_kw > 3.0 and low_load_timer[i] < 2:
            active.append(i)
            low_load_timer[i] += 1
        elif i in active:
            low_load_timer[i] = 0
    for i in range(n):
        if i not in curr_on:
            low_load_timer[i] = 0

    if not active:
        return next_states, p_cmd

    share = p_ren_kw / len(active)
    for i in active:
        next_states[i] = STATE_ONLINE
        p_cmd[i] = min(stacks[i].p_rated_kw, max(0.0, share))
    return next_states, p_cmd


def _choose_greedy_battery_dispatch(
    p_ren_kw: float,
    soc: float,
    p_buf_bar: float,
    stacks: tuple[StackSpec, ...],
    plant: PlantConfig,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Greedy BESS smoothing without bridge reserve, warm standby, or thermal/pressure barriers."""
    n = len(stacks)
    dt_h = plant.dt_s / 3600.0
    p_dis_max = min(plant.p_bat_max_kw, max(0.0, (soc - plant.soc_min) * plant.e_bat_kwh) * plant.eta_bat / dt_h)
    p_chg_max = min(plant.p_bat_max_kw, max(0.0, (plant.soc_max - soc) * plant.e_bat_kwh) / (dt_h * plant.eta_bat))

    next_states = np.full(n, STATE_OFF, dtype=int)
    p_cmd = np.zeros(n, dtype=float)
    if p_buf_bar >= plant.p_buf_max_bar:
        return next_states, p_cmd, -min(p_ren_kw, p_chg_max)

    # Greedily spend battery on top of renewables to run as many stacks as possible.
    p_avail = p_ren_kw + p_dis_max
    k_want = min(n, int(math.ceil(p_avail / 95.0))) if p_avail > 8.0 else 0
    if k_want == 0:
        return next_states, p_cmd, -min(p_ren_kw, p_chg_max)

    # Push greedily up to 92% rated when battery is available (no reserve held back).
    target_total = min(p_avail, k_want * 92.0)
    share = target_total / k_want
    for i in range(k_want):
        next_states[i] = STATE_ONLINE
        p_cmd[i] = min(stacks[i].p_rated_kw, share)

    total_load = float(np.sum(p_cmd))
    net = total_load - p_ren_kw
    p_bat_dis = min(net, p_dis_max) if net >= 0.0 else -min(-net, p_chg_max)
    return next_states, p_cmd, p_bat_dis


def simulate_plant(
    policy: PolicyName,
    stacks: tuple[StackSpec, ...] | None = None,
    plant: PlantConfig | None = None,
    ctrl: ControllerConfig | None = None,
    p_ren_override: np.ndarray | None = None,
    offtake_override: np.ndarray | None = None,
    t_init_override: float | None = None,
) -> SimulationMetrics:
    """Execute closed-loop multi-stack electrolyzer, buffer, and BESS simulation."""
    if policy not in ("naive_threshold_staging", "greedy_battery_staging", "thermal_barrier_dispatch"):
        raise ValueError(f"Unknown policy: {policy}")
    stacks = stacks if stacks is not None else default_stacks()
    if len(stacks) < 1:
        raise ValueError("at least one electrolyzer stack is required")
    plant = plant if plant is not None else PlantConfig()
    ctrl = ctrl if ctrl is not None else ControllerConfig()

    if p_ren_override is not None and offtake_override is not None:
        p_ren_seq = np.asarray(p_ren_override, dtype=float)
        offtake_seq = np.asarray(offtake_override, dtype=float)
        if p_ren_seq.shape != offtake_seq.shape or p_ren_seq.ndim != 1 or p_ren_seq.size < 1:
            raise ValueError("override arrays must be non-empty 1D arrays of equal length")
    else:
        p_ren_seq, offtake_seq = generate_profiles(plant)

    n = len(stacks)
    n_steps = int(p_ren_seq.size)
    dt_sub = plant.dt_s / plant.substeps
    dt_h = plant.dt_s / 3600.0
    dp_per_kg = bar_per_kg_h2(plant)

    t_init = plant.t_init_c if t_init_override is None else float(t_init_override)
    temps_c = np.full(n, t_init, dtype=float)
    states = np.full(n, STATE_OFF, dtype=int)
    crossover_pct = np.zeros(n, dtype=float)
    run_age = np.zeros(n, dtype=int)
    standby_age = np.zeros(n, dtype=int)
    cum_stress = np.zeros(n, dtype=float)
    low_load_timer = np.zeros(n, dtype=int)

    p_buf_bar = plant.p_buf_init_bar
    soc = plant.soc_init

    total_ren_kwh = 0.0
    utilized_kwh = 0.0
    total_h2_kg = 0.0
    vented_h2_kg = 0.0
    offtake_served_kg = 0.0
    offtake_shortfall_kg = 0.0
    cold_starts = 0
    turndown_viols = 0
    crossover_trips = 0
    ramp_viols = 0
    max_abs_rate = 0.0
    pressure_viols = 0
    min_p_buf = p_buf_bar
    max_p_buf = p_buf_bar
    min_soc = soc
    max_soc = soc
    standby_steps = 0
    th_clamps = 0
    bp_clamps = 0

    for k in range(n_steps):
        p_ren = max(0.0, float(p_ren_seq[k]))
        offtake_h = max(0.0, float(offtake_seq[k]))
        total_ren_kwh += p_ren * dt_h

        prev_states = states.copy()
        prev_temps = temps_c.copy()
        p_bat_dis = 0.0

        if policy == "naive_threshold_staging":
            states, p_cmd = _choose_naive_dispatch(p_ren, prev_states, low_load_timer, p_buf_bar, stacks, plant)
        elif policy == "greedy_battery_staging":
            states, p_cmd, p_bat_dis = _choose_greedy_battery_dispatch(p_ren, soc, p_buf_bar, stacks, plant)
        else:
            states, p_cmd, p_bat_dis, th_c, bp_c = _choose_barrier_dispatch(
                p_ren,
                offtake_h,
                temps_c,
                prev_states,
                run_age,
                standby_age,
                cum_stress,
                p_buf_bar,
                soc,
                stacks,
                plant,
                ctrl,
            )
            th_clamps += th_c
            bp_clamps += bp_c

        # Track cold starts, run age, standby steps, and minimum-turndown violations.
        for i, s in enumerate(stacks):
            if states[i] == STATE_ONLINE and prev_states[i] != STATE_ONLINE:
                if temps_c[i] < s.t_cold_c:
                    cold_starts += 1
                    cum_stress[i] += 5.0
                run_age[i] = 1
                standby_age[i] = 0
            elif states[i] == STATE_ONLINE:
                run_age[i] += 1
                standby_age[i] = 0
            elif states[i] == STATE_WARM_STANDBY:
                standby_steps += 1
                standby_age[i] += 1
                run_age[i] = 0
            else:
                run_age[i] = 0
                standby_age[i] = 0

            if states[i] == STATE_ONLINE and 0.0 < p_cmd[i] < s.p_min_kw - 1e-6:
                turndown_viols += 1
                cum_stress[i] += 1.0

        # Update BESS SoC and account electrical utilization from renewable source.
        if p_bat_dis >= 0.0:
            soc_delta = -(p_bat_dis * dt_h / plant.eta_bat) / plant.e_bat_kwh
            ren_used_kw = min(p_ren, float(np.sum(p_cmd)))
        else:
            p_chg = -p_bat_dis
            soc_delta = (p_chg * dt_h * plant.eta_bat) / plant.e_bat_kwh
            ren_used_kw = min(p_ren, float(np.sum(p_cmd)) + p_chg)
        soc = min(plant.soc_max, max(plant.soc_min, soc + soc_delta))
        min_soc = min(min_soc, soc)
        max_soc = max(max_soc, soc)
        utilized_kwh += ren_used_kw * dt_h

        # Integrate thermal, crossover, and buffer ODEs over sub-steps.
        step_h2_kg = 0.0
        step_ramp_viol = False
        step_cross_trip = False
        r_safe = max(0.05, plant.r_max_k_per_min - ctrl.r_margin_k_per_min)

        for _ in range(plant.substeps):
            for i, s in enumerate(stacks):
                loss_kw = (temps_c[i] - plant.t_amb_c) / s.r_th_k_per_kw
                if states[i] == STATE_ONLINE:
                    q_heat = stack_waste_heat_kw(float(p_cmd[i]), float(temps_c[i]), s)
                    load_frac = float(p_cmd[i]) / s.p_rated_kw
                    step_h2_kg += float(p_cmd[i]) * h2_kg_per_kwh(load_frac, float(temps_c[i]), s) * (dt_sub / 3600.0)
                    # Crossover equilibrium rises sharply below minimum turndown.
                    x_eq = 0.32 / max(load_frac, 0.03)
                    crossover_pct[i] += (dt_sub / 40.0) * (x_eq - crossover_pct[i])
                    if crossover_pct[i] > plant.crossover_limit_pct:
                        step_cross_trip = True
                elif states[i] == STATE_WARM_STANDBY:
                    # Thermostat standby heater maintains T near t_warm_c without H2 generation.
                    q_need_hold = max(0.0, loss_kw + 0.6 * (s.t_warm_c - temps_c[i]))
                    q_heat = min(float(p_cmd[i]), q_need_hold) if temps_c[i] <= s.t_warm_c + 1.0 else 0.0
                    crossover_pct[i] += (dt_sub / 30.0) * (0.0 - crossover_pct[i])
                else:
                    q_heat = 0.0
                    crossover_pct[i] += (dt_sub / 30.0) * (0.0 - crossover_pct[i])

                # Active cooling loop.
                if policy == "thermal_barrier_dispatch":
                    q_cool_raw = min(s.q_cool_max_kw, max(0.0, (temps_c[i] - (s.t_op_c - 1.5)) * 6.5))
                    # Bound cooling so cooling rate respects TR-CBF.
                    q_cool_cap = max(0.0, (r_safe / 60.0) * s.c_th_kj_per_k + q_heat - loss_kw)
                    q_cool = min(q_cool_raw, q_cool_cap)
                else:
                    q_cool = min(s.q_cool_max_kw, max(0.0, (temps_c[i] - (s.t_op_c - 1.0)) * 9.0))

                d_temp_per_s = (q_heat - loss_kw - q_cool) / s.c_th_kj_per_k
                inst_rate = abs(d_temp_per_s) * 60.0
                if inst_rate > max_abs_rate:
                    max_abs_rate = inst_rate
                if inst_rate > plant.r_max_k_per_min + 1e-6:
                    step_ramp_viol = True
                temps_c[i] = max(plant.t_amb_c, temps_c[i] + d_temp_per_s * dt_sub)
                cum_stress[i] += 0.02 * inst_rate * (dt_sub / 60.0)

        # Also check 1-minute finite-difference thermal ramp rate per stack.
        step_rates = np.abs(temps_c - prev_temps) / (plant.dt_s / 60.0)
        fd_max = float(np.max(step_rates))
        if fd_max > max_abs_rate:
            max_abs_rate = fd_max
        if fd_max > plant.r_max_k_per_min + 1e-6:
            step_ramp_viol = True
        if step_ramp_viol:
            ramp_viols += 1
        if step_cross_trip:
            crossover_trips += 1

        # Update pressurized hydrogen buffer tank inventory.
        total_h2_kg += step_h2_kg
        demand_kg = offtake_h * dt_h
        p_buf_bar += step_h2_kg * dp_per_kg
        max_avail_kg = max(0.0, (p_buf_bar - plant.p_buf_min_bar) / dp_per_kg)
        served_kg = min(demand_kg, max_avail_kg)
        shortfall_kg = demand_kg - served_kg
        p_buf_bar -= served_kg * dp_per_kg
        offtake_served_kg += served_kg
        offtake_shortfall_kg += shortfall_kg

        if p_buf_bar > plant.p_buf_max_bar + 1e-6:
            pressure_viols += 1
            vented_kg = (p_buf_bar - plant.p_buf_max_bar) / dp_per_kg
            vented_h2_kg += vented_kg
            total_h2_kg -= vented_kg
            p_buf_bar = plant.p_buf_max_bar
        elif p_buf_bar < plant.p_buf_min_bar - 1e-6:
            pressure_viols += 1
            p_buf_bar = plant.p_buf_min_bar
        min_p_buf = min(min_p_buf, p_buf_bar)
        max_p_buf = max(max_p_buf, p_buf_bar)

    curtailed_kwh = max(0.0, total_ren_kwh - utilized_kwh)
    curtailment_pct = (100.0 * curtailed_kwh / total_ren_kwh) if total_ren_kwh > 0.0 else 0.0
    spec_energy = (utilized_kwh / total_h2_kg) if total_h2_kg > 0.0 else 0.0

    return SimulationMetrics(
        policy=policy,
        total_renewable_kwh=round(total_ren_kwh, 2),
        utilized_kwh=round(utilized_kwh, 2),
        curtailed_kwh=round(curtailed_kwh, 2),
        curtailment_pct=round(curtailment_pct, 2),
        total_h2_kg=round(total_h2_kg, 3),
        vented_h2_kg=round(vented_h2_kg, 3),
        offtake_served_kg=round(offtake_served_kg, 3),
        offtake_shortfall_kg=round(offtake_shortfall_kg, 3),
        specific_energy_kwh_per_kg=round(spec_energy, 2),
        cold_start_cycles=int(cold_starts),
        turndown_violation_steps=int(turndown_viols),
        crossover_trips=int(crossover_trips),
        thermal_ramp_violations=int(ramp_viols),
        max_abs_dt_dt_k_per_min=round(max_abs_rate, 3),
        pressure_violations=int(pressure_viols),
        min_pressure_bar=round(min_p_buf, 2),
        max_pressure_bar=round(max_p_buf, 2),
        min_soc=round(min_soc, 3),
        max_soc=round(max_soc, 3),
        standby_steps=int(standby_steps),
        thermal_barrier_clamps=int(th_clamps),
        pressure_barrier_clamps=int(bp_clamps),
    )
