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
"""Transformer-thermal-ceiling EV fleet charging scheduler with laxity allocation.

Provides:
1. TransformerParams & TransformerThermalModel: discrete IEEE C57.91-style
   two-state top-oil and winding hot-spot thermal model with Arrhenius insulation
   aging rate F_AA calculation.
2. compute_safe_ev_power_cap: monotonic multi-step lookahead bisection solving the
   maximum EV aggregate charging power that maintains winding hot-spot
   temperature strictly below (theta_hs_ceiling_c - safety_margin_c).
3. Three closed-loop allocation policies sharing exact active-set water-filling:
   - 'uncontrolled_asap': unconstrained charger rate.
   - 'thermal_round_robin': equal thermal-capped allocation ignoring deadlines.
   - 'thermal_laxity_proportional': feasible-first tiered deadline-laxity
     proportional allocation respecting exact per-EVSE limits and ceiling cap.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence


@dataclass(frozen=True)
class TransformerParams:
    """IEEE C57.91-style distribution transformer thermal and electrical ratings."""

    s_rated_kva: float = 150.0
    loss_ratio_r: float = 5.0
    delta_theta_oil_r: float = 45.0
    delta_theta_hs_r: float = 25.0
    tau_oil_min: float = 120.0
    tau_w_min: float = 10.0
    n_oil: float = 0.8
    m_w: float = 0.8
    theta_hs_ceiling_c: float = 105.0
    safety_margin_c: float = 0.5
    site_kw_limit: float = 180.0
    ev_power_factor: float = 0.98
    base_q_kvar_ratio: float = 0.30


@dataclass(frozen=True)
class ThermalState:
    """Instantaneous transformer top-oil rise, hot-spot rise, and ambient temp."""

    delta_theta_oil_c: float
    delta_theta_hs_c: float
    theta_amb_c: float

    def top_oil_c(self) -> float:
        return self.theta_amb_c + self.delta_theta_oil_c

    def hot_spot_c(self) -> float:
        return self.theta_amb_c + self.delta_theta_oil_c + self.delta_theta_hs_c

    def aging_factor_faa(self) -> float:
        """IEEE C57.91 insulation relative aging acceleration factor (ref 110 C)."""
        theta_hs = self.hot_spot_c()
        return math.exp(15000.0 / 383.0 - 15000.0 / (theta_hs + 273.0))


class TransformerThermalModel:
    """Exact exponential sub-stepped integrator for top-oil and winding rises."""

    def __init__(self, params: TransformerParams, substeps: int = 5) -> None:
        if params.s_rated_kva <= 0.0 or params.tau_oil_min <= 0.0 or params.tau_w_min <= 0.0:
            raise ValueError("transformer ratings and time constants must be positive")
        if substeps < 1:
            raise ValueError("substeps must be >= 1")
        self.params = params
        self.substeps = substeps
        self._ev_tan_phi = math.tan(math.acos(params.ev_power_factor))

    def apparent_load_kva(self, p_base_kw: float, p_ev_kw: float) -> float:
        p_tot = max(0.0, p_base_kw) + max(0.0, p_ev_kw)
        q_tot = max(0.0, p_base_kw) * self.params.base_q_kvar_ratio + max(0.0, p_ev_kw) * self._ev_tan_phi
        return math.hypot(p_tot, q_tot)

    def ultimate_rises(self, s_kva: float) -> tuple[float, float]:
        p = self.params
        k = max(0.0, s_kva) / p.s_rated_kva
        k2 = k * k
        oil_u = p.delta_theta_oil_r * (((k2 * p.loss_ratio_r + 1.0) / (p.loss_ratio_r + 1.0)) ** p.n_oil)
        hs_u = p.delta_theta_hs_r * (k ** (2.0 * p.m_w))
        return oil_u, hs_u

    def step(
        self,
        state: ThermalState,
        p_base_kw: float,
        p_ev_kw: float,
        theta_amb_c: float,
        dt_min: float,
    ) -> ThermalState:
        p = self.params
        s_kva = self.apparent_load_kva(p_base_kw, p_ev_kw)
        oil_u, hs_u = self.ultimate_rises(s_kva)
        sub_dt = dt_min / self.substeps
        alpha_oil = 1.0 - math.exp(-sub_dt / p.tau_oil_min)
        alpha_w = 1.0 - math.exp(-sub_dt / p.tau_w_min)
        d_oil = state.delta_theta_oil_c
        d_hs = state.delta_theta_hs_c
        for _ in range(self.substeps):
            d_oil = d_oil + alpha_oil * (oil_u - d_oil)
            d_hs = d_hs + alpha_w * (hs_u - d_hs)
        return ThermalState(delta_theta_oil_c=d_oil, delta_theta_hs_c=d_hs, theta_amb_c=theta_amb_c)


def compute_safe_ev_power_cap(
    model: TransformerThermalModel,
    state: ThermalState,
    p_base_kw: float,
    theta_amb_c: float,
    dt_min: float,
    guard_steps: int = 2,
) -> float:
    """Solve max p_ev <= site headroom whose peak hot-spot stays strictly below ceiling."""
    p = model.params
    target_c = p.theta_hs_ceiling_c - p.safety_margin_c
    if state.hot_spot_c() >= target_c:
        return 0.0
    hi = max(0.0, p.site_kw_limit - max(0.0, p_base_kw))
    if hi <= 1e-9:
        return 0.0

    def worst_hs(p_ev: float) -> float:
        st = state
        peak = -1e9
        for _ in range(max(1, guard_steps)):
            st = model.step(st, p_base_kw, p_ev, theta_amb_c, dt_min)
            peak = max(peak, st.hot_spot_c())
        return peak

    if worst_hs(0.0) > target_c:
        return 0.0
    if worst_hs(hi) <= target_c:
        return hi

    lo = 0.0
    for _ in range(42):
        mid = 0.5 * (lo + hi)
        if worst_hs(mid) <= target_c:
            lo = mid
        else:
            hi = mid
    return lo


@dataclass(frozen=True)
class EVSession:
    """Single workplace or depot EV charging demand session."""

    vehicle_id: str
    arrival_step: int
    departure_step: int
    energy_needed_kwh: float
    p_max_kw: float
    eta_chg: float = 0.92


def waterfill_weighted(
    caps: Sequence[float],
    weights: Sequence[float],
    budget: float,
) -> list[float]:
    """Exact O(n^2) active-set weighted water-filling allocating up to budget."""
    n = len(caps)
    alloc = [0.0] * n
    if n == 0 or budget <= 1e-12:
        return alloc
    if sum(caps) <= budget + 1e-12:
        return [float(c) for c in caps]

    active = [i for i in range(n) if caps[i] > 1e-12 and weights[i] > 0.0]
    rem = float(budget)
    while active and rem > 1e-12:
        w_sum = sum(weights[i] for i in active)
        if w_sum <= 1e-15:
            break
        scale = rem / w_sum
        newly_capped = []
        for i in active:
            if scale * weights[i] >= caps[i] - 1e-12:
                newly_capped.append(i)
        if not newly_capped:
            for i in active:
                alloc[i] = scale * weights[i]
            rem = 0.0
            break
        for i in newly_capped:
            alloc[i] = caps[i]
            rem -= caps[i]
        capped_set = set(newly_capped)
        active = [i for i in active if i not in capped_set]
    return alloc


def allocate_laxity_proportional(
    indices: Sequence[int],
    rem_kwh: Sequence[float],
    sessions: Sequence[EVSession],
    step_idx: int,
    dt_min: float,
    p_cap_kw: float,
    urgent_band_h: float = 0.50,
    eps_lax_h: float = 0.15,
) -> dict[int, float]:
    """Three-tier feasible-first laxity proportional power allocator.

    Tier 1: Feasible urgent sessions (-1e-6 <= laxity_h <= urgent_band_h).
    Tier 2: Feasible positive-laxity sessions (laxity_h > urgent_band_h).
    Tier 3: Strictly infeasible sessions (laxity_h < -1e-6) receive spare capacity
            so unachievable deadlines never starve achievable vehicles.
    """
    dt_h = dt_min / 60.0
    out: dict[int, float] = {idx: 0.0 for idx in indices}
    if not indices or p_cap_kw <= 1e-9:
        return out

    tier1: list[tuple[int, float, float]] = []
    tier2: list[tuple[int, float, float]] = []
    tier3: list[tuple[int, float, float]] = []

    for idx in indices:
        s = sessions[idx]
        r_kwh = rem_kwh[idx]
        cap_i = min(s.p_max_kw, r_kwh / (s.eta_chg * dt_h))
        if cap_i <= 1e-12:
            continue
        tau_rem_h = max(dt_h, (s.departure_step - step_idx) * dt_h)
        t_need_h = r_kwh / (s.eta_chg * s.p_max_kw)
        laxity_h = tau_rem_h - t_need_h
        r_req_kw = r_kwh / (s.eta_chg * tau_rem_h)

        if -1e-6 <= laxity_h <= urgent_band_h:
            w = r_req_kw / (max(laxity_h, 0.0) + 0.05)
            tier1.append((idx, cap_i, w))
        elif laxity_h > urgent_band_h:
            w = r_req_kw / (laxity_h + eps_lax_h)
            tier2.append((idx, cap_i, w))
        else:
            w = r_req_kw
            tier3.append((idx, cap_i, w))

    budget_left = p_cap_kw
    for tier in (tier1, tier2, tier3):
        if not tier or budget_left <= 1e-9:
            continue
        allocs = waterfill_weighted([x[1] for x in tier], [x[2] for x in tier], budget_left)
        for (idx, _cap, _w), val in zip(tier, allocs):
            out[idx] = val
            budget_left -= val
    return out


@dataclass(frozen=True)
class SimulationSummary:
    """Closed-loop EV depot thermal and charge-completion performance metrics."""

    policy: str
    max_hot_spot_c: float
    ceiling_violations: int
    mean_aging_faa: float
    total_vehicles: int
    completed_on_time: int
    completion_rate: float
    total_shortfall_kwh: float
    max_vehicle_shortfall_kwh: float
    energy_delivered_kwh: float
    peak_ev_kw: float
    hot_spot_trace_c: tuple[float, ...]
    ev_kw_trace: tuple[float, ...]


def simulate_fleet(
    sessions: Sequence[EVSession],
    base_load_kw: Sequence[float],
    amb_temp_c: Sequence[float],
    params: TransformerParams,
    policy: str,
    dt_min: float = 5.0,
    initial_state: ThermalState | None = None,
) -> SimulationSummary:
    """Run deterministic closed-loop fleet simulation over discrete time steps."""
    if policy not in ("uncontrolled_asap", "thermal_round_robin", "thermal_laxity_proportional"):
        raise ValueError(f"unsupported policy: {policy!r}")
    steps = len(base_load_kw)
    if len(amb_temp_c) != steps or steps == 0:
        raise ValueError("base_load_kw and amb_temp_c must have identical non-zero length")

    model = TransformerThermalModel(params)
    state = initial_state or ThermalState(delta_theta_oil_c=14.0, delta_theta_hs_c=4.0, theta_amb_c=amb_temp_c[0])
    dt_h = dt_min / 60.0

    rem_kwh = [float(s.energy_needed_kwh) for s in sessions]
    departed_shortfall = [0.0 for _ in sessions]
    hot_trace: list[float] = []
    ev_trace: list[float] = []
    faa_sum = 0.0
    violations = 0
    energy_delivered = 0.0

    for t in range(steps):
        p_base = float(base_load_kw[t])
        t_amb = float(amb_temp_c[t])
        active = [
            i for i, s in enumerate(sessions)
            if s.arrival_step <= t < s.departure_step and rem_kwh[i] > 1e-9
        ]

        if not active:
            alloc_map: dict[int, float] = {}
        elif policy == "uncontrolled_asap":
            alloc_map = {
                i: min(sessions[i].p_max_kw, rem_kwh[i] / (sessions[i].eta_chg * dt_h))
                for i in active
            }
        elif policy == "thermal_round_robin":
            p_cap = compute_safe_ev_power_cap(model, state, p_base, t_amb, dt_min)
            caps = [min(sessions[i].p_max_kw, rem_kwh[i] / (sessions[i].eta_chg * dt_h)) for i in active]
            allocs = waterfill_weighted(caps, [1.0] * len(active), p_cap)
            alloc_map = dict(zip(active, allocs))
        else:
            p_cap = compute_safe_ev_power_cap(model, state, p_base, t_amb, dt_min)
            alloc_map = allocate_laxity_proportional(active, rem_kwh, sessions, t, dt_min, p_cap)

        p_ev_tot = 0.0
        for i, p_kw in alloc_map.items():
            e_in = min(rem_kwh[i], p_kw * sessions[i].eta_chg * dt_h)
            rem_kwh[i] = max(0.0, rem_kwh[i] - e_in)
            energy_delivered += e_in
            p_ev_tot += p_kw

        state = model.step(state, p_base, p_ev_tot, t_amb, dt_min)
        hs = state.hot_spot_c()
        if hs > params.theta_hs_ceiling_c + 1e-9:
            violations += 1
        faa_sum += state.aging_factor_faa()
        hot_trace.append(hs)
        ev_trace.append(p_ev_tot)

        for i, s in enumerate(sessions):
            if s.departure_step == t + 1:
                departed_shortfall[i] = rem_kwh[i]

    # Record shortfalls for any vehicles whose window extends past simulation horizon
    for i, s in enumerate(sessions):
        if s.departure_step > steps:
            departed_shortfall[i] = rem_kwh[i]

    completed = sum(1 for sf in departed_shortfall if sf <= 0.05)
    total_n = len(sessions)
    return SimulationSummary(
        policy=policy,
        max_hot_spot_c=max(hot_trace),
        ceiling_violations=violations,
        mean_aging_faa=faa_sum / steps,
        total_vehicles=total_n,
        completed_on_time=completed,
        completion_rate=(completed / total_n) if total_n else 1.0,
        total_shortfall_kwh=sum(departed_shortfall),
        max_vehicle_shortfall_kwh=max(departed_shortfall) if departed_shortfall else 0.0,
        energy_delivered_kwh=energy_delivered,
        peak_ev_kw=max(ev_trace),
        hot_spot_trace_c=tuple(hot_trace),
        ev_kw_trace=tuple(ev_trace),
    )
