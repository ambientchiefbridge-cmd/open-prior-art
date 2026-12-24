# Copyright 2026 Open Prior Art Archive Contributors
# SPDX-License-Identifier: Apache-2.0
"""Multi-zone cold-storage thermal-inertia arbitrage controller.

Couples a two-node air-and-product RC thermal plant and frost-degradation model
with a discrete higher-order control barrier function (HO-CBF) for product-core
temperature limits, a staggered defrost-cycle mutual-exclusion interlock, and a
time-of-use (ToU) pre-cooling and feeder peak-kW allocator.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

import numpy as np

PolicyName = Literal["thermostatic_bang_bang", "naive_peak_shedding", "thermal_arbitrage_interlock"]


@dataclass(frozen=True)
class ZoneConfig:
    """Thermal, refrigeration, and defrost parameters for one cold-storage zone."""

    name: str
    c_air_kj_per_k: float
    c_core_kj_per_k: float
    r_amb_k_per_kw: float
    r_ac_k_per_kw: float
    q_cool_max_kw: float
    cop_nominal: float
    p_defrost_kw: float
    defrost_leak_frac: float = 0.35
    frost_gain_cool: float = 0.0085
    frost_gain_door: float = 0.022
    t_air_init_c: float = -20.5
    t_core_init_c: float = -20.2
    frost_init: float = 0.15

    def __post_init__(self) -> None:
        for attr in (
            "c_air_kj_per_k",
            "c_core_kj_per_k",
            "r_amb_k_per_kw",
            "r_ac_k_per_kw",
            "q_cool_max_kw",
            "cop_nominal",
            "p_defrost_kw",
        ):
            if getattr(self, attr) <= 0.0:
                raise ValueError(f"{self.name}.{attr} must be positive")
        if not (0.0 <= self.defrost_leak_frac <= 1.0):
            raise ValueError(f"{self.name}.defrost_leak_frac must lie in [0, 1]")
        if self.frost_init < 0.0:
            raise ValueError(f"{self.name}.frost_init must be >= 0")


@dataclass(frozen=True)
class WarehouseConfig:
    """Simulation timing, tariff schedule, and plant operating bounds."""

    dt_s: float = 300.0
    horizon_h: float = 72.0
    substeps: int = 10
    t_core_max_c: float = -18.0
    t_air_min_c: float = -26.0
    frost_beta: float = 0.60
    defrost_duration_steps: int = 4
    off_peak_usd_per_kwh: float = 0.08
    mid_peak_usd_per_kwh: float = 0.15
    on_peak_usd_per_kwh: float = 0.36
    demand_charge_usd_per_kw: float = 1.80
    seed: int = 20261224

    def __post_init__(self) -> None:
        if self.dt_s <= 0.0 or self.horizon_h <= 0.0 or self.substeps < 1:
            raise ValueError("dt_s, horizon_h must be > 0 and substeps >= 1")
        if self.t_air_min_c >= self.t_core_max_c:
            raise ValueError("require t_air_min_c < t_core_max_c")
        if self.defrost_duration_steps < 1:
            raise ValueError("defrost_duration_steps must be >= 1")
        if self.frost_beta < 0.0:
            raise ValueError("frost_beta must be >= 0")


@dataclass(frozen=True)
class ControllerConfig:
    """Barrier, defrost interlock, pre-cooling, and feeder-cap parameters."""

    t_air_precool_c: float = -25.5
    t_air_prepeak_c: float = -25.5
    t_air_mid_c: float = -22.8
    tau_cbf_s: float = 2400.0
    core_safety_margin_c: float = 0.65
    gamma_cbf: float = 0.35
    f_soft: float = 0.56
    f_hard: float = 0.88
    min_defrost_gap_steps: int = 2
    pre_defrost_cushion_c: float = 1.2
    p_feeder_cap_kw: float = 46.0
    # Thermostatic baseline band
    t_bb_low_c: float = -21.8
    t_bb_high_c: float = -19.2
    # Naive shedding upper air band (no product-core HO-CBF)
    t_naive_peak_high_c: float = -14.5

    def __post_init__(self) -> None:
        if not (0.0 < self.gamma_cbf <= 1.0):
            raise ValueError("gamma_cbf must lie in (0, 1]")
        if not (0.0 < self.f_soft < self.f_hard):
            raise ValueError("require 0 < f_soft < f_hard")
        if self.tau_cbf_s <= 0.0 or self.p_feeder_cap_kw <= 0.0:
            raise ValueError("tau_cbf_s and p_feeder_cap_kw must be positive")
        if self.min_defrost_gap_steps < 0:
            raise ValueError("min_defrost_gap_steps must be >= 0")
        if self.t_air_precool_c >= self.t_air_mid_c:
            raise ValueError("require t_air_precool_c < t_air_mid_c")
        if self.t_bb_low_c >= self.t_bb_high_c:
            raise ValueError("require t_bb_low_c < t_bb_high_c")


def default_zones() -> tuple[ZoneConfig, ...]:
    """Return four heterogeneous frozen storage zones with staggered initial frost."""
    return (
        ZoneConfig(
            name="Z0_blast",
            c_air_kj_per_k=950.0,
            c_core_kj_per_k=14000.0,
            r_amb_k_per_kw=3.9,
            r_ac_k_per_kw=1.9,
            q_cool_max_kw=36.0,
            cop_nominal=2.15,
            p_defrost_kw=20.0,
            frost_init=0.40,
        ),
        ZoneConfig(
            name="Z1_produce",
            c_air_kj_per_k=1150.0,
            c_core_kj_per_k=17000.0,
            r_amb_k_per_kw=4.2,
            r_ac_k_per_kw=2.1,
            q_cool_max_kw=34.0,
            cop_nominal=2.25,
            p_defrost_kw=18.5,
            frost_init=0.36,
        ),
        ZoneConfig(
            name="Z2_seafood",
            c_air_kj_per_k=1050.0,
            c_core_kj_per_k=15500.0,
            r_amb_k_per_kw=3.8,
            r_ac_k_per_kw=2.0,
            q_cool_max_kw=38.0,
            cop_nominal=2.10,
            p_defrost_kw=21.0,
            frost_init=0.38,
        ),
        ZoneConfig(
            name="Z3_pallets",
            c_air_kj_per_k=1300.0,
            c_core_kj_per_k=19500.0,
            r_amb_k_per_kw=4.6,
            r_ac_k_per_kw=2.3,
            q_cool_max_kw=32.0,
            cop_nominal=2.30,
            p_defrost_kw=17.5,
            frost_init=0.34,
        ),
    )


def ambient_temp_c(t_s: float) -> float:
    """Diurnal exterior ambient temperature swinging between 22 C and 36 C."""
    hour = (t_s / 3600.0) % 24.0
    return 29.0 + 7.0 * math.sin(2.0 * math.pi * (hour - 9.5) / 24.0)


def tariff_info(t_s: float, wh: WarehouseConfig) -> tuple[str, float]:
    """Return (period_name, usd_per_kwh) for the daily time-of-use schedule."""
    hour = (t_s / 3600.0) % 24.0
    if hour < 7.0 or hour >= 22.0:
        return "off_peak", wh.off_peak_usd_per_kwh
    if 15.0 <= hour < 20.0:
        return "on_peak", wh.on_peak_usd_per_kwh
    return "mid_peak", wh.mid_peak_usd_per_kwh


def effective_cop(zone: ZoneConfig, t_amb_c: float) -> float:
    """Ambient-temperature-adjusted refrigeration coefficient of performance."""
    factor = max(0.62, 1.0 - 0.012 * (t_amb_c - 25.0))
    return zone.cop_nominal * factor


def build_door_schedule(
    zones: tuple[ZoneConfig, ...],
    n_steps: int,
    seed: int,
    extra_peak_spike: bool = False,
) -> np.ndarray:
    """Generate deterministic loading-dock door heat loads (kW) of shape (n_steps, n_zones)."""
    rng = np.random.default_rng(seed)
    n_z = len(zones)
    q_door = np.zeros((n_steps, n_z), dtype=float)
    for k in range(n_steps):
        hour = ((k * 300.0) / 3600.0) % 24.0
        for z in range(n_z):
            # Regular dock activity during daytime shifts
            if 8.0 <= hour < 10.0 or 12.5 <= hour < 14.0 or 16.0 <= hour < 17.5:
                if rng.random() < 0.22:
                    q_door[k, z] = 9.0 + float(rng.uniform(0.0, 5.0))
            elif 10.0 <= hour < 19.0 and rng.random() < 0.05:
                q_door[k, z] = 6.0 + float(rng.uniform(0.0, 4.0))
    if extra_peak_spike:
        # Inject an acute 50-minute mid-peak dock-open heat event on zone 0
        for k in range(min(n_steps, 192), min(n_steps, 202)):
            q_door[k, 0] = 24.0
    return q_door


class DefrostInterlock:
    """Single-slot mutual-exclusion interlock with cooldown gap between evaporator defrosts."""

    def __init__(self, n_zones: int, duration_steps: int, min_gap_steps: int) -> None:
        self._n_zones = n_zones
        self._duration = duration_steps
        self._min_gap = min_gap_steps
        self.active_zone: int | None = None
        self.remaining_steps: int = 0
        self.cooldown_left: int = 0

    def step(
        self,
        frost: np.ndarray,
        t_core: np.ndarray,
        t_core_max_c: float,
        period: str,
        f_soft: float,
        f_hard: float,
        pre_defrost_cushion_c: float,
    ) -> list[bool]:
        """Advance mutex state and return per-zone defrost-active flags for this step."""
        flags = [False] * self._n_zones
        if self.active_zone is not None:
            z = self.active_zone
            flags[z] = True
            self.remaining_steps -= 1
            if self.remaining_steps <= 0:
                self.active_zone = None
                self.cooldown_left = self._min_gap
            return flags

        if self.cooldown_left > 0:
            self.cooldown_left -= 1
            return flags

        # Priority 1: Emergency exclusive defrost at hard frost ceiling (even during peak).
        hard_cands = [(-float(frost[z]), z) for z in range(self._n_zones) if float(frost[z]) >= f_hard]
        chosen: int | None = None
        if hard_cands:
            hard_cands.sort()
            chosen = hard_cands[0][1]
        elif period != "on_peak":
            # Priority 2: Staggered proactive defrost during off-peak / mid-peak windows.
            soft_cands = []
            for z in range(self._n_zones):
                cushion = t_core_max_c - float(t_core[z])
                if float(frost[z]) >= f_soft and (cushion >= pre_defrost_cushion_c or float(frost[z]) >= 0.78):
                    soft_cands.append((-float(frost[z]), z))
            if soft_cands:
                soft_cands.sort()
                chosen = soft_cands[0][1]

        if chosen is not None:
            self.active_zone = chosen
            self.remaining_steps = self._duration - 1
            if self.remaining_steps <= 0:
                self.active_zone = None
                self.cooldown_left = self._min_gap
            flags[chosen] = True
        return flags


class ThermalArbitrageDefrostController:
    """Coupled HO-CBF product-core guard + ToU arbitrage + defrost mutex + feeder cap."""

    def __init__(self, zones: tuple[ZoneConfig, ...], wh: WarehouseConfig, cfg: ControllerConfig) -> None:
        self._zones = zones
        self._wh = wh
        self._cfg = cfg
        self.interlock = DefrostInterlock(len(zones), wh.defrost_duration_steps, cfg.min_defrost_gap_steps)

    def _cbf_floor_duty(
        self,
        z: ZoneConfig,
        t_air: float,
        t_core: float,
        frost_val: float,
        t_amb: float,
        q_door_kw: float,
    ) -> tuple[float, float]:
        """Compute (u_min_cbf, barrier_margin_h2_c) enforcing discrete core-barrier safety."""
        wh = self._wh
        c = self._cfg
        h1 = wh.t_core_max_c - t_core
        d_core_dt = (t_air - t_core) / (z.r_ac_k_per_kw * z.c_core_kj_per_k)
        h2 = h1 - c.tau_cbf_s * max(0.0, d_core_dt) - c.core_safety_margin_c

        # Allow air to ride thermal inertia while capping extreme excursions above -15.5 C.
        eff_h1 = max(0.0, h1 - c.core_safety_margin_c)
        t_air_safe = t_core + eff_h1 * (z.r_ac_k_per_kw * z.c_core_kj_per_k) / c.tau_cbf_s
        t_air_safe = min(-15.5, max(wh.t_air_min_c, t_air_safe))

        eta_frost = 1.0 / (1.0 + wh.frost_beta * frost_val)
        q_avail = z.q_cool_max_kw * eta_frost
        q_wall = (t_amb - t_air) / z.r_amb_k_per_kw
        q_ac = (t_air - t_core) / z.r_ac_k_per_kw
        q_disturb = q_wall + q_door_kw - q_ac

        if t_air <= t_air_safe and h2 > 0.12:
            return 0.0, h2

        # Cooling power required to pull air toward t_air_safe within one control interval
        target_air = min(t_air_safe, t_air - c.gamma_cbf * max(0.0, t_air - t_air_safe))
        q_needed = q_disturb + z.c_air_kj_per_k * (t_air - target_air) / wh.dt_s
        if h2 <= 0.12:
            q_needed = max(q_needed, q_avail)
        return min(1.0, max(0.0, q_needed / max(1.0e-6, q_avail))), h2

    def compute_action(
        self,
        t_s: float,
        t_air: np.ndarray,
        t_core: np.ndarray,
        frost: np.ndarray,
        t_amb: float,
        q_door_row: np.ndarray,
    ) -> tuple[np.ndarray, list[bool], int]:
        """Return (u_cool[n_zones], defrost_flags[n_zones], cbf_override_count)."""
        wh = self._wh
        c = self._cfg
        period, _ = tariff_info(t_s, wh)
        hour = (t_s / 3600.0) % 24.0
        n_z = len(self._zones)

        defrost_flags = self.interlock.step(
            frost=frost,
            t_core=t_core,
            t_core_max_c=wh.t_core_max_c,
            period=period,
            f_soft=c.f_soft,
            f_hard=c.f_hard,
            pre_defrost_cushion_c=c.pre_defrost_cushion_c,
        )

        # Target air temperature setpoint from ToU arbitrage profile
        if period == "off_peak":
            t_set = c.t_air_precool_c
        elif 13.0 <= hour < 15.0:
            t_set = c.t_air_prepeak_c
        elif period == "mid_peak":
            t_set = c.t_air_mid_c
        else:
            t_set = -9.0  # Coast upward on product-core thermal inertia unless HO-CBF intervenes

        u_min = np.zeros(n_z, dtype=float)
        u_des = np.zeros(n_z, dtype=float)
        h2_arr = np.zeros(n_z, dtype=float)
        p_unit = np.zeros(n_z, dtype=float)
        cbf_overrides = 0

        for idx, z in enumerate(self._zones):
            cop = effective_cop(z, t_amb)
            p_unit[idx] = z.q_cool_max_kw / cop
            if defrost_flags[idx]:
                u_min[idx] = 0.0
                u_des[idx] = 0.0
                h2_arr[idx] = wh.t_core_max_c - float(t_core[idx])
                continue

            u_cbf, h2 = self._cbf_floor_duty(z, float(t_air[idx]), float(t_core[idx]), float(frost[idx]), t_amb, float(q_door_row[idx]))
            h2_arr[idx] = h2
            u_min[idx] = u_cbf

            eta_frost = 1.0 / (1.0 + wh.frost_beta * float(frost[idx]))
            q_avail = z.q_cool_max_kw * eta_frost
            q_wall = (t_amb - float(t_air[idx])) / z.r_amb_k_per_kw
            q_ac = (float(t_air[idx]) - float(t_core[idx])) / z.r_ac_k_per_kw
            if period == "on_peak":
                u_arb = 0.0
            else:
                q_track = q_wall + float(q_door_row[idx]) - q_ac + z.c_air_kj_per_k * (float(t_air[idx]) - t_set) / wh.dt_s
                u_arb = min(1.0, max(0.0, q_track / max(1.0e-6, q_avail)))

            if u_cbf > u_arb + 1.0e-6:
                cbf_overrides += 1
            u_des[idx] = max(u_cbf, u_arb)

        # Enforce feeder peak-kW ceiling: honor defrost & HO-CBF floors first, then tighten margins.
        p_defrost = sum(self._zones[i].p_defrost_kw for i in range(n_z) if defrost_flags[i])
        u_out = u_min.copy()
        p_used = p_defrost + float(np.dot(u_out, p_unit))
        p_rem = max(0.0, c.p_feeder_cap_kw - p_used)

        extra_order = sorted(range(n_z), key=lambda i: (h2_arr[i], i))
        for idx in extra_order:
            if defrost_flags[idx] or p_rem <= 1.0e-6:
                continue
            headroom = max(0.0, u_des[idx] - u_out[idx])
            if headroom <= 0.0:
                continue
            p_want = headroom * p_unit[idx]
            grant = min(p_want, p_rem)
            u_out[idx] += grant / p_unit[idx]
            p_rem -= grant

        return u_out, defrost_flags, cbf_overrides


@dataclass(frozen=True)
class SimulationSummary:
    """Aggregate 72-hour performance and safety metrics for one policy."""

    policy: str
    zones: int
    steps: int
    total_energy_kwh: float
    energy_cost_usd: float
    demand_charge_usd: float
    total_cost_usd: float
    peak_kw: float
    peak_on_peak_kw: float
    max_t_core_c: float
    core_violation_steps: int
    max_concurrent_defrosts: int
    concurrent_defrost_steps: int
    total_defrost_cycles: int
    max_frost_level: float
    cbf_override_events: int
    mean_on_peak_kw: float


def simulate_warehouse(
    policy: PolicyName,
    zones: tuple[ZoneConfig, ...] | None = None,
    wh: WarehouseConfig | None = None,
    ctrl_cfg: ControllerConfig | None = None,
    extra_peak_spike: bool = False,
) -> SimulationSummary:
    """Run deterministic multi-zone cold-storage simulation for one control policy."""
    zlist = zones if zones is not None else default_zones()
    w = wh if wh is not None else WarehouseConfig()
    c = ctrl_cfg if ctrl_cfg is not None else ControllerConfig()

    n_z = len(zlist)
    n_steps = int(round((w.horizon_h * 3600.0) / w.dt_s))
    q_door = build_door_schedule(zlist, n_steps, seed=w.seed, extra_peak_spike=extra_peak_spike)

    t_air = np.array([z.t_air_init_c for z in zlist], dtype=float)
    t_core = np.array([z.t_core_init_c for z in zlist], dtype=float)
    frost = np.array([z.frost_init for z in zlist], dtype=float)

    # Baseline states
    bb_cooling = [False] * n_z
    base_defrost_rem = [0] * n_z
    base_prev_defrost = [False] * n_z

    controller = ThermalArbitrageDefrostController(zlist, w, c)

    total_kwh = 0.0
    energy_cost = 0.0
    peak_kw = 0.0
    peak_on_peak_kw = 0.0
    on_peak_kw_sum = 0.0
    on_peak_steps = 0
    max_t_core = float(np.max(t_core))
    core_violations = 0
    max_conc_def = 0
    conc_def_steps = 0
    total_def_cycles = 0
    max_frost = float(np.max(frost))
    cbf_events = 0
    prev_prop_def = [False] * n_z

    dt_sub = w.dt_s / w.substeps
    dt_h = w.dt_s / 3600.0

    for k in range(n_steps):
        t_s = k * w.dt_s
        t_amb = ambient_temp_c(t_s)
        period, rate = tariff_info(t_s, w)
        u_cool = np.zeros(n_z, dtype=float)
        defrost_flags = [False] * n_z

        if policy == "thermostatic_bang_bang":
            for i in range(n_z):
                if base_defrost_rem[i] > 0:
                    defrost_flags[i] = True
                    base_defrost_rem[i] -= 1
                elif frost[i] >= c.f_hard:
                    defrost_flags[i] = True
                    base_defrost_rem[i] = w.defrost_duration_steps - 1
                else:
                    if t_air[i] >= c.t_bb_high_c:
                        bb_cooling[i] = True
                    elif t_air[i] <= c.t_bb_low_c:
                        bb_cooling[i] = False
                    u_cool[i] = 1.0 if bb_cooling[i] else 0.0
                if defrost_flags[i] and not base_prev_defrost[i]:
                    total_def_cycles += 1
                base_prev_defrost[i] = defrost_flags[i]
        elif policy == "naive_peak_shedding":
            for i in range(n_z):
                if base_defrost_rem[i] > 0:
                    defrost_flags[i] = True
                    base_defrost_rem[i] -= 1
                elif frost[i] >= c.f_hard:
                    defrost_flags[i] = True
                    base_defrost_rem[i] = w.defrost_duration_steps - 1
                else:
                    low = c.t_air_precool_c if period == "off_peak" else c.t_bb_low_c
                    high = -22.5 if period == "off_peak" else (c.t_naive_peak_high_c if period == "on_peak" else c.t_bb_high_c)
                    if t_air[i] >= high:
                        bb_cooling[i] = True
                    elif t_air[i] <= low:
                        bb_cooling[i] = False
                    u_cool[i] = 1.0 if bb_cooling[i] else 0.0
                if defrost_flags[i] and not base_prev_defrost[i]:
                    total_def_cycles += 1
                base_prev_defrost[i] = defrost_flags[i]
        elif policy == "thermal_arbitrage_interlock":
            u_cool, defrost_flags, ov = controller.compute_action(t_s, t_air, t_core, frost, t_amb, q_door[k])
            cbf_events += ov
            for i in range(n_z):
                if defrost_flags[i] and not prev_prop_def[i]:
                    total_def_cycles += 1
                prev_prop_def[i] = defrost_flags[i]
        else:
            raise ValueError(f"Unknown policy: {policy}")

        n_def = sum(1 for flag in defrost_flags if flag)
        if n_def > max_conc_def:
            max_conc_def = n_def
        if n_def >= 2:
            conc_def_steps += 1

        # Electric power & tariff accounting
        step_kw = 0.0
        for i, z in enumerate(zlist):
            if defrost_flags[i]:
                step_kw += z.p_defrost_kw
            else:
                cop = effective_cop(z, t_amb)
                step_kw += float(u_cool[i]) * (z.q_cool_max_kw / cop)

        step_kwh = step_kw * dt_h
        total_kwh += step_kwh
        energy_cost += step_kwh * rate
        if step_kw > peak_kw:
            peak_kw = step_kw
        if period == "on_peak":
            on_peak_kw_sum += step_kw
            on_peak_steps += 1
            if step_kw > peak_on_peak_kw:
                peak_on_peak_kw = step_kw

        # Sub-stepped coupled air-core RC thermal integration + frost dynamics
        for _ in range(w.substeps):
            for i, z in enumerate(zlist):
                q_wall = (t_amb - t_air[i]) / z.r_amb_k_per_kw
                q_ac = (t_air[i] - t_core[i]) / z.r_ac_k_per_kw
                if defrost_flags[i]:
                    q_cool_eff = 0.0
                    q_def_leak = z.p_defrost_kw * z.defrost_leak_frac
                else:
                    eta_frost = 1.0 / (1.0 + w.frost_beta * frost[i])
                    q_cool_eff = float(u_cool[i]) * z.q_cool_max_kw * eta_frost
                    q_def_leak = 0.0

                dt_air = (q_wall + float(q_door[k, i]) + q_def_leak - q_ac - q_cool_eff) / z.c_air_kj_per_k
                dt_core = q_ac / z.c_core_kj_per_k
                t_air[i] = max(w.t_air_min_c, t_air[i] + dt_air * dt_sub)
                t_core[i] += dt_core * dt_sub

        # Update evaporator frost accumulation / melt per 5-min control step
        for i, z in enumerate(zlist):
            if defrost_flags[i]:
                frost[i] = max(0.0, frost[i] - 1.0 / w.defrost_duration_steps - 0.15)
            else:
                door_open = 1.0 if q_door[k, i] > 0.0 else 0.0
                frost[i] += z.frost_gain_cool * float(u_cool[i]) + z.frost_gain_door * door_open
            if frost[i] > max_frost:
                max_frost = float(frost[i])

        cur_max_core = float(np.max(t_core))
        if cur_max_core > max_t_core:
            max_t_core = cur_max_core
        if np.any(t_core > w.t_core_max_c):
            core_violations += 1

    demand_charge = peak_kw * w.demand_charge_usd_per_kw
    return SimulationSummary(
        policy=policy,
        zones=n_z,
        steps=n_steps,
        total_energy_kwh=round(total_kwh, 2),
        energy_cost_usd=round(energy_cost, 2),
        demand_charge_usd=round(demand_charge, 2),
        total_cost_usd=round(energy_cost + demand_charge, 2),
        peak_kw=round(peak_kw, 2),
        peak_on_peak_kw=round(peak_on_peak_kw, 2),
        max_t_core_c=round(max_t_core, 2),
        core_violation_steps=core_violations,
        max_concurrent_defrosts=max_conc_def,
        concurrent_defrost_steps=conc_def_steps,
        total_defrost_cycles=total_def_cycles,
        max_frost_level=round(max_frost, 3),
        cbf_override_events=cbf_events,
        mean_on_peak_kw=round(on_peak_kw_sum / max(1, on_peak_steps), 2),
    )
