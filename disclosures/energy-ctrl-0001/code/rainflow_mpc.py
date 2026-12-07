# Copyright 2026 ambientchiefbridge-cmd
# Licensed under the Apache License, Version 2.0 (see repository LICENSE).
"""Cycle-Degradation-Aware Receding-Horizon Microgrid Battery Dispatch Controller.

Combines an integer-free sparse linear program (HiGHS) with piecewise-linear
depth-of-discharge (DoD) strata derived from a convex cycle-aging law and
closed-loop ASTM E1049-85 online rainflow discrepancy calibration.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any

import numpy as np
from scipy.optimize import linprog
from scipy import sparse


@dataclass(frozen=True)
class BatterySpec:
    """Physical, economic, and piecewise-linear aging parameters of a BESS."""

    e_cap_kwh: float = 200.0
    soc_min: float = 0.10
    soc_max: float = 0.90
    soc_init: float = 0.50
    p_ch_max_kw: float = 80.0
    p_dis_max_kw: float = 80.0
    eta_ch: float = 0.95
    eta_dis: float = 0.95
    ramp_max_kw_per_step: float = 50.0
    grid_limit_kw: float = 150.0
    replacement_cost_usd: float = 60000.0
    cycle_k: float = 1.0 / 3000.0
    cycle_beta: float = 1.85
    n_segments: int = 8
    dt_hours: float = 0.5

    @property
    def e_min_kwh(self) -> float:
        return self.soc_min * self.e_cap_kwh

    @property
    def e_max_kwh(self) -> float:
        return self.soc_max * self.e_cap_kwh

    @property
    def e_usable_kwh(self) -> float:
        return self.e_max_kwh - self.e_min_kwh

    def phi(self, dod: float) -> float:
        """Fractional state-of-health loss for one full cycle of normalized DoD."""
        d = max(0.0, min(1.0, float(dod)))
        return self.cycle_k * (d ** self.cycle_beta)


class RainflowAgingModel:
    """Exact ASTM E1049-85 three-point rainflow cycle counter and cost evaluator."""

    def __init__(self, spec: BatterySpec) -> None:
        self.spec = spec

    @staticmethod
    def _extract_turning_points(soc_series: np.ndarray | list[float], eps: float = 1e-12) -> list[float]:
        arr = [float(x) for x in soc_series]
        if not arr:
            return []
        dedup: list[float] = [arr[0]]
        for val in arr[1:]:
            if abs(val - dedup[-1]) > eps:
                dedup.append(val)
        if len(dedup) <= 2:
            return dedup
        turns: list[float] = [dedup[0]]
        for idx in range(1, len(dedup) - 1):
            prev_v = turns[-1]
            cur_v = dedup[idx]
            nxt_v = dedup[idx + 1]
            if (cur_v - prev_v) * (nxt_v - cur_v) < 0.0:
                turns.append(cur_v)
        if abs(dedup[-1] - turns[-1]) > eps:
            turns.append(dedup[-1])
        return turns

    @classmethod
    def extract_cycles(
        cls,
        soc_series: np.ndarray | list[float],
    ) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
        """Return (full_cycles, half_cycles) as lists of (dod, mean_soc)."""
        turns = cls._extract_turning_points(soc_series)
        if len(turns) < 2:
            return [], []

        stack: list[float] = []
        full_cycles: list[tuple[float, float]] = []
        half_cycles: list[tuple[float, float]] = []

        for pt in turns:
            stack.append(pt)
            while len(stack) >= 3:
                x = abs(stack[-1] - stack[-2])
                y = abs(stack[-2] - stack[-3])
                if x < y - 1e-12:
                    break
                if len(stack) == 3:
                    half_cycles.append((y, 0.5 * (stack[-2] + stack[-3])))
                    stack.pop(0)
                else:
                    full_cycles.append((y, 0.5 * (stack[-2] + stack[-3])))
                    top = stack.pop()
                    stack.pop()
                    stack.pop()
                    stack.append(top)

        for idx in range(len(stack) - 1):
            rng = abs(stack[idx + 1] - stack[idx])
            if rng > 1e-12:
                half_cycles.append((rng, 0.5 * (stack[idx + 1] + stack[idx])))

        return full_cycles, half_cycles

    def evaluate(self, soc_series: np.ndarray | list[float]) -> dict[str, Any]:
        """Compute full cycles, half cycles, fractional SoH fade, and USD aging cost."""
        full_cycles, half_cycles = self.extract_cycles(soc_series)
        soh_full = sum(self.spec.phi(dod) for dod, _ in full_cycles)
        soh_half = sum(0.5 * self.spec.phi(dod) for dod, _ in half_cycles)
        soh_total = soh_full + soh_half
        cost_usd = soh_total * self.spec.replacement_cost_usd
        equivalent_full_cycles = (
            sum(dod for dod, _ in full_cycles) + 0.5 * sum(dod for dod, _ in half_cycles)
        )
        return {
            "full_cycle_count": len(full_cycles),
            "half_cycle_count": len(half_cycles),
            "equivalent_full_cycles": float(equivalent_full_cycles),
            "soh_loss_fraction": float(soh_total),
            "soh_loss_pct": float(100.0 * soh_total),
            "aging_cost_usd": float(cost_usd),
        }


class OnlineRainflowTracker:
    """Incremental turning-point tracker computing exact closed + residual rainflow cost."""

    def __init__(self, spec: BatterySpec) -> None:
        self.model = RainflowAgingModel(spec)
        self.soc_history: list[float] = []

    def push(self, soc: float) -> dict[str, Any]:
        self.soc_history.append(float(soc))
        return self.model.evaluate(self.soc_history)


class PiecewiseDoDSegments:
    """Convex piecewise-linear DoD strata with strictly increasing marginal slopes."""

    def __init__(self, spec: BatterySpec) -> None:
        self.spec = spec
        m = spec.n_segments
        if m < 2:
            raise ValueError("n_segments must be >= 2")
        self.n_segments = m
        self.seg_cap_kwh = spec.e_usable_kwh / m
        self.seg_caps = np.full(m, self.seg_cap_kwh, dtype=np.float64)

        delta_per_seg = self.seg_cap_kwh / spec.e_cap_kwh
        slopes = np.zeros(m, dtype=np.float64)
        for idx in range(m):
            d_lo = idx * delta_per_seg
            d_hi = (idx + 1) * delta_per_seg
            incremental_soh = spec.phi(d_hi) - spec.phi(d_lo)
            slopes[idx] = (spec.replacement_cost_usd * incremental_soh) / self.seg_cap_kwh
        self.marginal_cost_usd_per_kwh = slopes
        self.flat_slope_usd_per_kwh = float(
            (spec.replacement_cost_usd * spec.phi(spec.e_usable_kwh / spec.e_cap_kwh))
            / spec.e_usable_kwh
        )

    def initial_segment_state(self, energy_kwh: float) -> np.ndarray:
        """Distribute initial usable energy proportionally so shallow strata remain active."""
        usable = max(0.0, min(self.spec.e_usable_kwh, energy_kwh - self.spec.e_min_kwh))
        frac = usable / max(1e-12, self.spec.e_usable_kwh)
        return np.full(self.n_segments, frac * self.seg_cap_kwh, dtype=np.float64)

    def synchronize_segment_state(self, seg_state: np.ndarray, actual_energy_kwh: float) -> np.ndarray:
        """Reconcile cumulative segment sum with physical energy without distorting strata order."""
        target_usable = max(0.0, min(self.spec.e_usable_kwh, actual_energy_kwh - self.spec.e_min_kwh))
        synced = np.clip(seg_state.astype(np.float64, copy=True), 0.0, self.seg_cap_kwh)
        diff = target_usable - float(np.sum(synced))
        if abs(diff) <= 1e-9:
            return synced
        if diff > 0.0:
            for idx in range(self.n_segments):
                room = self.seg_cap_kwh - synced[idx]
                add = min(room, diff)
                synced[idx] += add
                diff -= add
                if diff <= 1e-12:
                    break
        else:
            need = -diff
            for idx in range(self.n_segments):
                avail = synced[idx]
                take = min(avail, need)
                synced[idx] -= take
                need -= take
                if need <= 1e-12:
                    break
        return synced


class RainflowRecedingHorizonController:
    """Sparse LP receding-horizon dispatch controller with PWL rainflow aging penalty."""

    def __init__(
        self,
        spec: BatterySpec,
        horizon_steps: int = 48,
        aging_mode: str = "pwl_rainflow",
        feedback_gain: float = 0.15,
    ) -> None:
        if aging_mode not in ("pwl_rainflow", "flat_linear", "blind"):
            raise ValueError(f"Unsupported aging_mode {aging_mode!r}")
        self.spec = spec
        self.horizon_steps = horizon_steps
        self.aging_mode = aging_mode
        self.feedback_gain = feedback_gain
        self.segments = PiecewiseDoDSegments(spec)
        self.tracker = OnlineRainflowTracker(spec)

        init_e = spec.soc_init * spec.e_cap_kwh
        self.seg_state = self.segments.initial_segment_state(init_e)
        self.prev_p_net_kw = 0.0
        self.lp_aging_cost_cum_usd = 0.0
        self.kappa = 1.0
        self.tracker.push(spec.soc_init)

    def _effective_slopes(self) -> np.ndarray:
        if self.aging_mode == "blind":
            return np.zeros(self.segments.n_segments, dtype=np.float64)
        if self.aging_mode == "flat_linear":
            return np.full(
                self.segments.n_segments,
                self.segments.flat_slope_usd_per_kwh,
                dtype=np.float64,
            )
        return self.segments.marginal_cost_usd_per_kwh * self.kappa

    def plan_and_step(
        self,
        current_energy_kwh: float,
        load_kw: np.ndarray,
        pv_kw: np.ndarray,
        import_price: np.ndarray,
        export_price: np.ndarray,
    ) -> dict[str, Any]:
        """Solve horizon LP from current_energy_kwh and execute step 0."""
        t0 = time.perf_counter()
        h = min(self.horizon_steps, len(load_kw), len(pv_kw), len(import_price), len(export_price))
        m = self.segments.n_segments
        dt = self.spec.dt_hours

        self.seg_state = self.segments.synchronize_segment_state(self.seg_state, current_energy_kwh)
        slopes = self._effective_slopes()

        # Variables per step k in 0..h-1:
        #   p_ch[0..m-1], p_dis[0..m-1], e_next[0..m-1], p_imp, p_exp, p_curt
        stride = 3 * m + 3
        n_vars = h * stride

        def idx_pch(k: int, s: int) -> int:
            return k * stride + s

        def idx_pdis(k: int, s: int) -> int:
            return k * stride + m + s

        def idx_enext(k: int, s: int) -> int:
            return k * stride + 2 * m + s

        def idx_imp(k: int) -> int:
            return k * stride + 3 * m

        def idx_exp(k: int) -> int:
            return k * stride + 3 * m + 1

        def idx_curt(k: int) -> int:
            return k * stride + 3 * m + 2

        c = np.zeros(n_vars, dtype=np.float64)
        lb = np.zeros(n_vars, dtype=np.float64)
        ub = np.full(n_vars, np.inf, dtype=np.float64)

        # Conservative terminal value using 25th percentile positive tariff avoids artificial EOD drain
        pos_prices = import_price[:h][import_price[:h] > 0.0]
        v_term = float(np.quantile(pos_prices, 0.25)) * self.spec.eta_dis if pos_prices.size else 0.05

        for k in range(h):
            imp_p = float(import_price[k])
            exp_p = float(export_price[k])
            c[idx_imp(k)] = imp_p * dt
            c[idx_exp(k)] = -exp_p * dt
            c[idx_curt(k)] = 1e-4 * dt

            ub[idx_imp(k)] = self.spec.grid_limit_kw
            ub[idx_exp(k)] = self.spec.grid_limit_kw
            ub[idx_curt(k)] = max(0.0, float(pv_kw[k]))

            for s in range(m):
                ub[idx_pch(k, s)] = self.spec.p_ch_max_kw
                ub[idx_pdis(k, s)] = self.spec.p_dis_max_kw
                ub[idx_enext(k, s)] = self.segments.seg_cap_kwh
                # Half-cycle charging/discharging marginal aging penalty
                c[idx_pch(k, s)] = 0.5 * slopes[s] * self.spec.eta_ch * dt + 1e-6 * dt
                c[idx_pdis(k, s)] = 0.5 * (slopes[s] / self.spec.eta_dis) * dt + 1e-6 * dt

        for s in range(m):
            c[idx_enext(h - 1, s)] -= v_term

        eq_rows: list[int] = []
        eq_cols: list[int] = []
        eq_vals: list[float] = []
        b_eq: list[float] = []

        ub_rows: list[int] = []
        ub_cols: list[int] = []
        ub_vals: list[float] = []
        b_ub: list[float] = []

        def add_eq(terms: list[tuple[int, float]], rhs: float) -> None:
            r = len(b_eq)
            for col, val in terms:
                eq_rows.append(r)
                eq_cols.append(col)
                eq_vals.append(val)
            b_eq.append(rhs)

        def add_ub(terms: list[tuple[int, float]], rhs: float) -> None:
            r = len(b_ub)
            for col, val in terms:
                ub_rows.append(r)
                ub_cols.append(col)
                ub_vals.append(val)
            b_ub.append(rhs)

        for k in range(h):
            # 1. Microgrid nodal power balance:
            # p_imp - p_exp + sum(p_dis) - sum(p_ch) - p_curt = load - pv
            bal_terms = [(idx_imp(k), 1.0), (idx_exp(k), -1.0), (idx_curt(k), -1.0)]
            for s in range(m):
                bal_terms.append((idx_pdis(k, s), 1.0))
                bal_terms.append((idx_pch(k, s), -1.0))
            add_eq(bal_terms, float(load_kw[k]) - float(pv_kw[k]))

            # 2. Segment energy dynamics
            for s in range(m):
                terms = [
                    (idx_enext(k, s), 1.0),
                    (idx_pch(k, s), -self.spec.eta_ch * dt),
                    (idx_pdis(k, s), dt / self.spec.eta_dis),
                ]
                if k == 0:
                    add_eq(terms, float(self.seg_state[s]))
                else:
                    terms.append((idx_enext(k - 1, s), -1.0))
                    add_eq(terms, 0.0)

            # 3. Aggregate inverter charge & discharge limits
            add_ub([(idx_pch(k, s), 1.0) for s in range(m)], self.spec.p_ch_max_kw)
            add_ub([(idx_pdis(k, s), 1.0) for s in range(m)], self.spec.p_dis_max_kw)

            # 4. Inverter ramp-rate constraints on net battery output p_net = p_dis - p_ch
            ramp = self.spec.ramp_max_kw_per_step
            if k == 0:
                pos_terms: list[tuple[int, float]] = []
                neg_terms: list[tuple[int, float]] = []
                for s in range(m):
                    pos_terms.extend([(idx_pdis(0, s), 1.0), (idx_pch(0, s), -1.0)])
                    neg_terms.extend([(idx_pdis(0, s), -1.0), (idx_pch(0, s), 1.0)])
                add_ub(pos_terms, ramp + self.prev_p_net_kw)
                add_ub(neg_terms, ramp - self.prev_p_net_kw)
            else:
                pos_terms = []
                neg_terms = []
                for s in range(m):
                    pos_terms.extend([
                        (idx_pdis(k, s), 1.0), (idx_pch(k, s), -1.0),
                        (idx_pdis(k - 1, s), -1.0), (idx_pch(k - 1, s), 1.0),
                    ])
                    neg_terms.extend([
                        (idx_pdis(k, s), -1.0), (idx_pch(k, s), 1.0),
                        (idx_pdis(k - 1, s), 1.0), (idx_pch(k - 1, s), -1.0),
                    ])
                add_ub(pos_terms, ramp)
                add_ub(neg_terms, ramp)

        a_eq = sparse.csc_matrix((eq_vals, (eq_rows, eq_cols)), shape=(len(b_eq), n_vars))
        a_ub = sparse.csc_matrix((ub_vals, (ub_rows, ub_cols)), shape=(len(b_ub), n_vars))
        bounds = list(zip(lb.tolist(), ub.tolist()))

        res = linprog(
            c=c,
            A_ub=a_ub,
            b_ub=np.asarray(b_ub, dtype=np.float64),
            A_eq=a_eq,
            b_eq=np.asarray(b_eq, dtype=np.float64),
            bounds=bounds,
            method="highs",
            options={"presolve": True},
        )
        if not res.success:
            raise RuntimeError(f"MPC LP solve failed: {res.message}")

        x = res.x
        p_ch_vec = np.array([x[idx_pch(0, s)] for s in range(m)], dtype=np.float64)
        p_dis_vec = np.array([x[idx_pdis(0, s)] for s in range(m)], dtype=np.float64)
        e_next_vec = np.array([x[idx_enext(0, s)] for s in range(m)], dtype=np.float64)

        p_ch = float(np.sum(p_ch_vec))
        p_dis = float(np.sum(p_dis_vec))
        # Net out tiny solver-tolerance overlap if any
        if p_ch > 1e-9 and p_dis > 1e-9:
            net = p_dis - p_ch
            if net >= 0.0:
                p_dis, p_ch = net, 0.0
            else:
                p_ch, p_dis = -net, 0.0

        p_imp = float(x[idx_imp(0)])
        p_exp = float(x[idx_exp(0)])
        p_curt = float(x[idx_curt(0)])
        next_energy_kwh = self.spec.e_min_kwh + float(np.sum(e_next_vec))
        next_soc = next_energy_kwh / self.spec.e_cap_kwh

        # Update persistent segment state and online rainflow discrepancy feedback
        step_lp_aging = float(
            np.sum(0.5 * slopes * (self.spec.eta_ch * p_ch_vec + p_dis_vec / self.spec.eta_dis) * dt)
        )
        self.lp_aging_cost_cum_usd += step_lp_aging
        self.seg_state = np.clip(e_next_vec, 0.0, self.segments.seg_cap_kwh)
        self.prev_p_net_kw = p_dis - p_ch

        rf_eval = self.tracker.push(next_soc)
        if self.aging_mode == "pwl_rainflow" and self.lp_aging_cost_cum_usd > 1.0:
            ratio = rf_eval["aging_cost_usd"] / self.lp_aging_cost_cum_usd
            target_k = max(0.75, min(1.50, ratio))
            self.kappa = max(0.75, min(1.50, (1.0 - self.feedback_gain) * self.kappa + self.feedback_gain * target_k))

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "p_ch_kw": p_ch,
            "p_dis_kw": p_dis,
            "p_imp_kw": p_imp,
            "p_exp_kw": p_exp,
            "p_curt_kw": p_curt,
            "next_energy_kwh": next_energy_kwh,
            "next_soc": next_soc,
            "kappa": self.kappa,
            "solve_ms": elapsed_ms,
        }


class GreedyTariffController:
    """Rule-based greedy arbitrage controller ignoring nonlinear cycle degradation."""

    def __init__(self, spec: BatterySpec, low_thr: float = 0.165, high_thr: float = 0.195) -> None:
        self.spec = spec
        self.low_thr = low_thr
        self.high_thr = high_thr
        self.prev_p_net_kw = 0.0

    def _braking_power_limit(self, room_kwh: float, eff_scale: float) -> float:
        """Maximum power that can ramp linearly to zero without overrunning SoC bounds."""
        ramp = self.spec.ramp_max_kw_per_step
        dt = self.spec.dt_hours
        # Available room must accommodate current step + k*ramp deceleration steps
        for p_cand in np.linspace(self.spec.p_ch_max_kw, 0.0, 161):
            needed = float(p_cand) * dt * eff_scale
            rem = float(p_cand) - ramp
            while rem > 1e-9:
                needed += rem * dt * eff_scale
                rem -= ramp
            if needed <= room_kwh + 1e-9:
                return float(p_cand)
        return 0.0

    def plan_and_step(
        self,
        current_energy_kwh: float,
        load_kw: np.ndarray,
        pv_kw: np.ndarray,
        import_price: np.ndarray,
        export_price: np.ndarray,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        dt = self.spec.dt_hours
        imp_p = float(import_price[0])
        net_load = float(load_kw[0]) - float(pv_kw[0])

        max_ch_brake = self._braking_power_limit(
            max(0.0, self.spec.e_max_kwh - current_energy_kwh),
            self.spec.eta_ch,
        )
        max_dis_brake = self._braking_power_limit(
            max(0.0, current_energy_kwh - self.spec.e_min_kwh),
            1.0 / self.spec.eta_dis,
        )

        desired_p_net = 0.0
        if net_load < 0.0 or imp_p <= self.low_thr:
            desired_p_net = -min(self.spec.p_ch_max_kw, max_ch_brake)
        elif imp_p >= self.high_thr:
            desired_p_net = min(self.spec.p_dis_max_kw, max_dis_brake)

        ramp = self.spec.ramp_max_kw_per_step
        lo_net = max(-self.spec.p_ch_max_kw, -max_ch_brake, self.prev_p_net_kw - ramp)
        hi_net = min(self.spec.p_dis_max_kw, max_dis_brake, self.prev_p_net_kw + ramp)
        if lo_net > hi_net:
            p_net = 0.5 * (lo_net + hi_net)
        else:
            p_net = max(lo_net, min(hi_net, desired_p_net))

        if p_net >= 0.0:
            p_dis = p_net
            p_ch = 0.0
        else:
            p_ch = -p_net
            p_dis = 0.0

        actual_p_net = p_dis - p_ch
        grid_req = net_load - actual_p_net
        p_curt = 0.0
        if grid_req >= 0.0:
            p_imp = min(self.spec.grid_limit_kw, grid_req)
            p_exp = 0.0
        else:
            p_imp = 0.0
            avail_exp = -grid_req
            p_exp = min(self.spec.grid_limit_kw, avail_exp)
            p_curt = max(0.0, avail_exp - p_exp)

        next_energy_kwh = current_energy_kwh + (self.spec.eta_ch * p_ch - p_dis / self.spec.eta_dis) * dt
        next_energy_kwh = max(self.spec.e_min_kwh, min(self.spec.e_max_kwh, next_energy_kwh))
        self.prev_p_net_kw = actual_p_net
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "p_ch_kw": p_ch,
            "p_dis_kw": p_dis,
            "p_imp_kw": p_imp,
            "p_exp_kw": p_exp,
            "p_curt_kw": p_curt,
            "next_energy_kwh": next_energy_kwh,
            "next_soc": next_energy_kwh / self.spec.e_cap_kwh,
            "kappa": 1.0,
            "solve_ms": elapsed_ms,
        }


def generate_microgrid_profile(
    days: int = 7,
    dt_hours: float = 0.5,
    seed: int = 20261207,
    horizon_pad_steps: int = 48,
) -> dict[str, np.ndarray]:
    """Generate deterministic 7-day load, solar PV, and volatile intraday tariff profiles."""
    rng = np.random.default_rng(seed)
    steps_per_day = int(round(24.0 / dt_hours))
    sim_steps = days * steps_per_day
    total_steps = sim_steps + horizon_pad_steps

    hours = (np.arange(total_steps, dtype=np.float64) * dt_hours) % 24.0
    day_idx = (np.arange(total_steps, dtype=np.float64) * dt_hours) // 24.0

    # Commercial microgrid load with morning and evening activity peaks
    load_base = (
        42.0
        + 26.0 * np.exp(-0.5 * ((hours - 10.5) / 2.8) ** 2)
        + 38.0 * np.exp(-0.5 * ((hours - 18.5) / 2.2) ** 2)
        + 6.0 * np.sin(2.0 * np.pi * hours / 24.0)
    )
    load_noise = rng.normal(0.0, 3.2, size=total_steps)
    load_kw = np.clip(load_base + load_noise, 18.0, 120.0)

    # Daily cloudiness factor + intraday cloud transients
    daily_cloud = rng.uniform(0.55, 1.05, size=days + 3)
    cloud_per_step = daily_cloud[day_idx.astype(int)]
    solar_bell = np.maximum(0.0, np.sin(np.pi * (hours - 6.0) / 12.0)) ** 1.35
    solar_bell = np.where((hours >= 6.0) & (hours <= 18.0), solar_bell, 0.0)
    transient = np.clip(1.0 + rng.normal(0.0, 0.08, size=total_steps), 0.5, 1.25)
    pv_kw = np.clip(118.0 * cloud_per_step * solar_bell * transient, 0.0, 130.0)

    # Intraday tariff: overnight shoulder, midday solar trough, moderate morning bump, evening spike,
    # plus intraday price volatility spikes that tempt blind arbitrage into shallow destructive cycling.
    base_tariff = (
        0.16
        - 0.11 * np.exp(-0.5 * ((hours - 12.5) / 1.8) ** 2)
        + 0.06 * np.exp(-0.5 * ((hours - 8.0) / 1.2) ** 2)
        + 0.22 * np.exp(-0.5 * ((hours - 19.0) / 1.6) ** 2)
    )
    intraday_wave = 0.035 * np.sin(2.0 * np.pi * np.arange(total_steps) / 5.0)
    spike_mask = rng.random(total_steps) < 0.10
    spikes = np.where(spike_mask, rng.choice([-0.06, 0.09], size=total_steps), 0.0)
    noise = rng.normal(0.0, 0.015, size=total_steps)
    import_price = np.clip(base_tariff + intraday_wave + spikes + noise, 0.01, 0.52)
    export_price = np.clip(0.55 * import_price, 0.005, 0.25)

    return {
        "sim_steps": np.array([sim_steps], dtype=np.int64),
        "load_kw": load_kw,
        "pv_kw": pv_kw,
        "import_price": import_price,
        "export_price": export_price,
    }


def run_closed_loop(
    controller: Any,
    spec: BatterySpec,
    profile: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Execute closed-loop microgrid dispatch over the simulation horizon."""
    sim_steps = int(profile["sim_steps"][0])
    load_kw = profile["load_kw"]
    pv_kw = profile["pv_kw"]
    imp_p = profile["import_price"]
    exp_p = profile["export_price"]

    energy_kwh = spec.soc_init * spec.e_cap_kwh
    soc_trace = [spec.soc_init]
    p_ch_hist: list[float] = []
    p_dis_hist: list[float] = []
    p_imp_hist: list[float] = []
    p_exp_hist: list[float] = []
    p_curt_hist: list[float] = []
    solve_ms_hist: list[float] = []
    kappa_hist: list[float] = []

    max_soc_viol = 0.0
    max_power_viol = 0.0
    max_ramp_viol = 0.0
    max_grid_viol = 0.0
    max_simul_ch_dis = 0.0
    prev_net = 0.0

    dt = spec.dt_hours
    bill_usd = 0.0
    baseline_bill_usd = 0.0

    for t in range(sim_steps):
        step_out = controller.plan_and_step(
            current_energy_kwh=energy_kwh,
            load_kw=load_kw[t:],
            pv_kw=pv_kw[t:],
            import_price=imp_p[t:],
            export_price=exp_p[t:],
        )
        p_ch = float(step_out["p_ch_kw"])
        p_dis = float(step_out["p_dis_kw"])
        p_imp = float(step_out["p_imp_kw"])
        p_exp = float(step_out["p_exp_kw"])
        p_curt = float(step_out["p_curt_kw"])

        # Advance physical plant identically for all controllers
        energy_kwh = energy_kwh + (spec.eta_ch * p_ch - p_dis / spec.eta_dis) * dt
        soc = energy_kwh / spec.e_cap_kwh
        soc_trace.append(soc)

        max_soc_viol = max(max_soc_viol, max(0.0, spec.soc_min - soc, soc - spec.soc_max))
        max_power_viol = max(
            max_power_viol,
            max(0.0, p_ch - spec.p_ch_max_kw, p_dis - spec.p_dis_max_kw, -p_ch, -p_dis),
        )
        p_net = p_dis - p_ch
        max_ramp_viol = max(max_ramp_viol, max(0.0, abs(p_net - prev_net) - spec.ramp_max_kw_per_step))
        max_grid_viol = max(
            max_grid_viol,
            max(0.0, p_imp - spec.grid_limit_kw, p_exp - spec.grid_limit_kw),
        )
        max_simul_ch_dis = max(max_simul_ch_dis, min(p_ch, p_dis))
        prev_net = p_net

        bill_usd += (p_imp * float(imp_p[t]) - p_exp * float(exp_p[t])) * dt
        net_no_batt = float(load_kw[t]) - float(pv_kw[t])
        if net_no_batt >= 0.0:
            baseline_bill_usd += min(spec.grid_limit_kw, net_no_batt) * float(imp_p[t]) * dt
        else:
            baseline_bill_usd -= min(spec.grid_limit_kw, -net_no_batt) * float(exp_p[t]) * dt

        p_ch_hist.append(p_ch)
        p_dis_hist.append(p_dis)
        p_imp_hist.append(p_imp)
        p_exp_hist.append(p_exp)
        p_curt_hist.append(p_curt)
        solve_ms_hist.append(float(step_out["solve_ms"]))
        kappa_hist.append(float(step_out["kappa"]))

    rf = RainflowAgingModel(spec).evaluate(soc_trace)
    bill_savings_usd = baseline_bill_usd - bill_usd
    # Adjust for any net energy stored above/below initial SoC at conservative terminal tariff
    terminal_kwh = energy_kwh - spec.soc_init * spec.e_cap_kwh
    terminal_adj = terminal_kwh * float(np.median(imp_p[:sim_steps])) * spec.eta_dis
    net_economic_value_usd = bill_savings_usd + terminal_adj - rf["aging_cost_usd"]

    return {
        "energy_bill_usd": round(bill_usd, 4),
        "no_battery_bill_usd": round(baseline_bill_usd, 4),
        "gross_bill_savings_usd": round(bill_savings_usd, 4),
        "terminal_inventory_adj_usd": round(terminal_adj, 4),
        "rainflow_aging_cost_usd": round(rf["aging_cost_usd"], 4),
        "net_economic_value_usd": round(net_economic_value_usd, 4),
        "soh_loss_pct": round(rf["soh_loss_pct"], 6),
        "equivalent_full_cycles": round(rf["equivalent_full_cycles"], 4),
        "full_cycles": rf["full_cycle_count"],
        "half_cycles": rf["half_cycle_count"],
        "total_charge_kwh": round(float(np.sum(p_ch_hist) * dt), 3),
        "total_discharge_kwh": round(float(np.sum(p_dis_hist) * dt), 3),
        "total_curtail_kwh": round(float(np.sum(p_curt_hist) * dt), 3),
        "max_soc_violation": float(max_soc_viol),
        "max_power_violation": float(max_power_viol),
        "max_ramp_violation": float(max_ramp_viol),
        "max_grid_violation": float(max_grid_viol),
        "max_simultaneous_ch_dis": float(max_simul_ch_dis),
        "mean_solve_ms": round(float(np.mean(solve_ms_hist)), 3),
        "p95_solve_ms": round(float(np.percentile(solve_ms_hist, 95)), 3),
        "final_kappa": round(float(kappa_hist[-1]), 4),
        "min_kappa": round(float(min(kappa_hist)), 4),
        "max_kappa": round(float(max(kappa_hist)), 4),
        "final_soc": round(float(soc_trace[-1]), 4),
    }
