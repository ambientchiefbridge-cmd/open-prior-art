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
"""Sub-second solar PV ramp-rate limiter with ultracapacitor SoC centering.

Provides:
1. PVUltracapParams & UltracapPlant: discrete-time ultracapacitor energy-balance
   model with voltage-dependent current power limits, charge/discharge efficiency,
   self-discharge leakage, hard [soc_min, soc_max] clamping, and PV curtailment.
2. generate_cloud_transient_profile: deterministic 30-minute (5 Hz) broken-cumulus
   irradiance profile featuring steep cloud-edge drops, multi-cloud clusters,
   cloud-enhancement clearing surges, and calm plateaus, plus optional noisy
   short-horizon upstream lookahead signals.
3. Four comparable control policies:
   - 'unfiltered_pv': direct inverter export with no smoothing.
   - 'fixed_highpass_filter': static first-order high-pass/low-pass ramp filter
     with fixed mid-band SoC_ref = 0.50 recentering.
   - 'adaptive_centered_no_lookahead': deadband ramp-rate limiter with dynamic
     PV-coupled SoC_target(P_pv) recentering clamped inside the ramp envelope.
   - 'adaptive_centered_lookahead': adds causal short-horizon cloud-edge
     pre-damping strictly bounded inside alpha_pre * R_max.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import random

VALID_POLICIES: tuple[str, ...] = (
    "unfiltered_pv",
    "fixed_highpass_filter",
    "adaptive_centered_no_lookahead",
    "adaptive_centered_lookahead",
)


@dataclass(frozen=True)
class PVUltracapParams:
    """Ratings and controller gains for a 250 kW PV + ultracapacitor plant."""

    p_rated_kw: float = 250.0
    dt_s: float = 0.2
    r_max_kw_per_s: float = 2.5  # 1.0% P_rated / s utility ramp ceiling
    e_nom_kj: float = 12_000.0  # 3.33 kWh ultracapacitor energy capacity
    soc_min: float = 0.0625  # V_min = 0.25 * V_max
    soc_max: float = 0.98
    p_uc_max_kw: float = 250.0
    i_max_scale_kw: float = 360.0  # p_avail(soc) = min(p_uc_max, i_max_scale * sqrt(soc))
    eta_chg: float = 0.96
    eta_dis: float = 0.96
    leak_kw: float = 0.15  # Parasitic self-discharge / standby loss
    deadband_kw: float = 0.40  # Suppresses inverter micro-cycling during calm irradiance
    soc_lo_target: float = 0.22  # Reserve target at low PV (headroom for upward surges)
    soc_hi_target: float = 0.88  # Reserve target at full PV (cushion for cloud drops)
    k_center_kw_per_soc: float = 42.0  # Proportional SoC-centering bias gain
    tau_hp_s: float = 35.0  # Fixed high-pass baseline smoothing time constant
    lookahead_s: float = 6.0  # Upstream sky-imager / pyranometer lead horizon
    lookahead_drop_thresh_kw: float = 20.0
    lookahead_alpha_pre: float = 0.88  # Pre-ramp cap as fraction of R_max
    ramp_tol_kw_per_s: float = 1e-3  # Floating-point tolerance on ramp compliance check

    def __post_init__(self) -> None:
        if self.p_rated_kw <= 0.0 or self.dt_s <= 0.0 or self.r_max_kw_per_s <= 0.0:
            raise ValueError("p_rated_kw, dt_s, and r_max_kw_per_s must be positive")
        if self.e_nom_kj <= 0.0:
            raise ValueError("e_nom_kj must be positive")
        if not (0.0 < self.soc_min < self.soc_max <= 1.0):
            raise ValueError("Require 0 < soc_min < soc_max <= 1")
        if not (0.0 < self.eta_chg <= 1.0 and 0.0 < self.eta_dis <= 1.0):
            raise ValueError("Efficiencies must lie in (0, 1]")
        if not (0.0 < self.lookahead_alpha_pre <= 1.0):
            raise ValueError("lookahead_alpha_pre must lie in (0, 1]")


class UltracapPlant:
    """Discrete-time ultracapacitor energy state and physical power-rail enforcer."""

    def __init__(self, params: PVUltracapParams, initial_soc: float = 0.50) -> None:
        self.params = params
        if not (params.soc_min <= initial_soc <= params.soc_max):
            raise ValueError(
                f"initial_soc={initial_soc} outside [{params.soc_min}, {params.soc_max}]"
            )
        self.energy_kj = initial_soc * params.e_nom_kj

    @property
    def soc(self) -> float:
        return self.energy_kj / self.params.e_nom_kj

    def available_power_kw(self) -> float:
        return min(self.params.p_uc_max_kw, self.params.i_max_scale_kw * math.sqrt(max(self.soc, 0.0)))

    def apply(
        self,
        p_pv_kw: float,
        p_grid_cmd_kw: float,
        allow_curtailment: bool = True,
    ) -> dict[str, float | bool]:
        """Dispatch ultracapacitor to meet p_grid_cmd_kw within physical energy/power limits.

        Convention: p_uc_kw > 0 discharges ultracapacitor into the grid bus;
        p_uc_kw < 0 charges ultracapacitor from surplus PV.
        """
        pr = self.params
        dt = pr.dt_s
        # Apply parasitic leakage before power exchange.
        e_min = pr.soc_min * pr.e_nom_kj
        e_max = pr.soc_max * pr.e_nom_kj
        e_after_leak = max(e_min, self.energy_kj - pr.leak_kw * dt)
        p_avail = min(pr.p_uc_max_kw, pr.i_max_scale_kw * math.sqrt(max(e_after_leak / pr.e_nom_kj, 0.0)))

        # Maximum discharge (positive) and charge (negative) power sustainable for dt.
        p_dis_max = min(p_avail, ((e_after_leak - e_min) * pr.eta_dis) / dt)
        p_chg_max = min(p_avail, (e_max - e_after_leak) / (pr.eta_chg * dt))

        p_uc_req = p_grid_cmd_kw - p_pv_kw
        sat_low = False
        sat_high = False
        p_curt = 0.0

        if p_uc_req >= 0.0:
            if p_uc_req > p_dis_max + 1e-9:
                p_uc = p_dis_max
                sat_low = True
            else:
                p_uc = p_uc_req
            delta_e_kj = -(p_uc * dt) / pr.eta_dis
        else:
            chg_req = -p_uc_req
            if chg_req > p_chg_max + 1e-9:
                p_uc = -p_chg_max
                if allow_curtailment:
                    # Curtail excess PV so inverter export still tracks p_grid_cmd_kw.
                    p_curt = chg_req - p_chg_max
                else:
                    sat_high = True
            else:
                p_uc = -chg_req
            delta_e_kj = (-p_uc) * dt * pr.eta_chg

        self.energy_kj = min(e_max, max(e_min, e_after_leak + delta_e_kj))
        p_grid_actual = p_pv_kw - p_curt + p_uc
        return {
            "p_grid_kw": p_grid_actual,
            "p_uc_kw": p_uc,
            "p_curt_kw": p_curt,
            "soc": self.soc,
            "sat_low": sat_low,
            "sat_high": sat_high,
        }


def dynamic_soc_target(p_pv_kw: float, params: PVUltracapParams) -> float:
    """PV-coupled state-of-charge reserve target.

    Full solar output charges the ultracapacitor high to cushion downward cloud
    drops; low output drains toward soc_lo_target to absorb upward clearing surges.
    """
    frac = min(1.0, max(0.0, p_pv_kw / params.p_rated_kw))
    return params.soc_lo_target + (params.soc_hi_target - params.soc_lo_target) * frac


def _clamp(val: float, lo: float, hi: float) -> float:
    return lo if val < lo else (hi if val > hi else val)


def generate_cloud_transient_profile(
    n_steps: int = 9000,
    dt_s: float = 0.2,
    p_rated_kw: float = 250.0,
    seed: int = 20261221,
) -> list[float]:
    """Generate a deterministic 30-minute (5 Hz) broken-cumulus PV power trace.

    Includes steep cloud-edge drops (-70% in 2-4 s), clearing surges (+10%
    cloud enhancement clamped to inverter rating), back-to-back multi-cloud
    clusters, and calm high-irradiance plateaus.
    """
    rng = random.Random(seed)
    # Piecewise cloud transmittance envelope over 1,800 s (9,000 steps at 0.2 s).
    # Each tuple: (start_s, end_s, target_pu)
    events: list[tuple[float, float, float]] = [
        (0.0, 140.0, 0.94),
        (140.0, 143.0, 0.24),  # Steep cloud drop #1
        (143.0, 210.0, 0.24),
        (210.0, 214.0, 0.98),  # Fast clearing surge
        (214.0, 380.0, 0.94),
        (380.0, 383.5, 0.22),  # Back-to-back cloud cluster start
        (383.5, 425.0, 0.22),
        (425.0, 429.0, 0.80),
        (429.0, 470.0, 0.80),
        (470.0, 473.0, 0.20),  # Cloud #2 in cluster
        (473.0, 560.0, 0.20),
        (560.0, 564.0, 0.96),
        (564.0, 740.0, 0.94),
        (740.0, 742.5, 0.26),  # Deep drop #3
        (742.5, 810.0, 0.26),
        (810.0, 813.0, 0.99),  # Cloud enhancement surge
        (813.0, 990.0, 0.95),
        (990.0, 993.0, 0.25),  # Cluster #2
        (993.0, 1040.0, 0.25),
        (1040.0, 1044.0, 0.84),
        (1044.0, 1090.0, 0.84),
        (1090.0, 1093.0, 0.22),
        (1093.0, 1170.0, 0.22),
        (1170.0, 1175.0, 0.95),
        (1175.0, 1360.0, 0.93),
        (1360.0, 1363.0, 0.23),  # Drop #5
        (1363.0, 1435.0, 0.23),
        (1435.0, 1439.0, 0.97),
        (1439.0, 1600.0, 0.92),
        (1600.0, 1603.0, 0.30),  # Final afternoon cloud
        (1603.0, 1670.0, 0.30),
        (1670.0, 1674.0, 0.90),
        (1674.0, 1805.0, 0.90),
    ]
    out: list[float] = []
    cur_pu = 0.94
    ev_idx = 0
    for k in range(n_steps):
        t = k * dt_s
        while ev_idx + 1 < len(events) and t >= events[ev_idx][1]:
            ev_idx += 1
        t0, t1, target_pu = events[ev_idx]
        if t1 > t0:
            alpha = _clamp((t - t0) / (t1 - t0), 0.0, 1.0)
            # Smooth transition when entering new segment
            prev_pu = events[ev_idx - 1][2] if ev_idx > 0 else target_pu
            if target_pu != prev_pu and alpha < 1.0:
                cur_pu = prev_pu + (target_pu - prev_pu) * alpha
            else:
                cur_pu = target_pu
        # Small realistic irradiance ripple (stays inside deadband when calm)
        ripple = rng.gauss(0.0, 0.0025)
        pu = _clamp(cur_pu + ripple, 0.0, 1.0)
        out.append(pu * p_rated_kw)
    return out


def build_lookahead_series(
    pv_kw: list[float],
    params: PVUltracapParams,
    forecast_noise_frac: float = 0.0,
    seed: int = 20261222,
) -> list[float]:
    """Build causal upstream irradiance lookahead signal with optional forecast noise."""
    horizon_steps = max(1, int(round(params.lookahead_s / params.dt_s)))
    rng = random.Random(seed)
    n = len(pv_kw)
    lookahead: list[float] = []
    for k in range(n):
        idx = min(n - 1, k + horizon_steps)
        val = pv_kw[idx]
        if forecast_noise_frac > 0.0:
            val = _clamp(val * (1.0 + rng.uniform(-forecast_noise_frac, forecast_noise_frac)), 0.0, params.p_rated_kw)
        lookahead.append(val)
    return lookahead


def run_pv_ramp_simulation(
    policy: str,
    pv_kw: list[float] | None = None,
    params: PVUltracapParams | None = None,
    initial_soc: float | None = None,
    forecast_noise_frac: float = 0.0,
    seed: int = 20261221,
) -> dict[str, object]:
    """Execute closed-loop PV + ultracapacitor ramp-rate limiting simulation."""
    if policy not in VALID_POLICIES:
        raise ValueError(f"Unknown policy {policy!r}; expected one of {VALID_POLICIES}")
    pr = params or PVUltracapParams()
    profile = pv_kw if pv_kw is not None else generate_cloud_transient_profile(
        n_steps=9000, dt_s=pr.dt_s, p_rated_kw=pr.p_rated_kw, seed=seed
    )
    if not profile:
        raise ValueError("pv_kw profile must be non-empty")

    if initial_soc is None:
        if policy in ("adaptive_centered_no_lookahead", "adaptive_centered_lookahead"):
            init_soc = dynamic_soc_target(profile[0], pr)
        else:
            init_soc = 0.50
    else:
        init_soc = initial_soc
    plant = UltracapPlant(pr, initial_soc=init_soc)
    lookahead = (
        build_lookahead_series(profile, pr, forecast_noise_frac=forecast_noise_frac, seed=seed + 1)
        if policy == "adaptive_centered_lookahead"
        else None
    )

    max_step_kw = pr.r_max_kw_per_s * pr.dt_s
    p_grid_prev = profile[0]
    hp_state = profile[0]
    violation_steps = 0
    sat_low_steps = 0
    sat_high_steps = 0
    max_ramp_kw_per_s = 0.0
    ramp_sq_sum = 0.0
    peak_uc_kw = 0.0
    uc_throughput_kj = 0.0
    pv_energy_kj = 0.0
    curt_energy_kj = 0.0
    min_soc = plant.soc
    max_soc = plant.soc
    soc_trace: list[float] = []
    grid_trace: list[float] = []

    for k, p_pv in enumerate(profile):
        if policy == "unfiltered_pv":
            p_grid_actual = p_pv
            p_uc = 0.0
            p_curt = 0.0
            sat_low = False
            sat_high = False
            soc_now = plant.soc
        elif policy == "fixed_highpass_filter":
            # Static first-order low-pass export / high-pass UC filter with fixed SoC_ref = 0.50
            alpha_lp = pr.dt_s / (pr.tau_hp_s + pr.dt_s)
            hp_state += alpha_lp * (p_pv - hp_state)
            p_center_bias = pr.k_center_kw_per_soc * (plant.soc - 0.50)
            p_cmd = _clamp(hp_state + p_center_bias, 0.0, pr.p_rated_kw)
            # Apply inverter ceiling clamp for nominal step, leaving energy rail to enforce reality.
            p_cmd = _clamp(p_cmd, p_grid_prev - max_step_kw, p_grid_prev + max_step_kw)
            res = plant.apply(p_pv, p_cmd, allow_curtailment=True)
            p_grid_actual = float(res["p_grid_kw"])
            p_uc = float(res["p_uc_kw"])
            p_curt = float(res["p_curt_kw"])
            sat_low = bool(res["sat_low"])
            sat_high = bool(res["sat_high"])
            soc_now = float(res["soc"])
        else:
            # Deadband ramp-rate limiter + dynamic PV-coupled SoC centering.
            soc_tgt = dynamic_soc_target(p_pv, pr)
            err = p_pv - p_grid_prev
            # Suppress small ripple inside deadband when SoC is close to target.
            if abs(err) <= pr.deadband_kw and abs(plant.soc - soc_tgt) < 0.04:
                p_base = p_grid_prev
            else:
                p_base = p_pv

            # Proportional SoC-centering bias toward dynamic PV-coupled target.
            p_center = pr.k_center_kw_per_soc * (plant.soc - soc_tgt)
            p_desired = _clamp(p_base + p_center, 0.0, pr.p_rated_kw)

            # Optional causal upstream cloud-edge lookahead pre-damping.
            if lookahead is not None:
                delta_ahead = lookahead[k] - p_pv
                if abs(delta_ahead) >= pr.lookahead_drop_thresh_kw:
                    pre_step = pr.lookahead_alpha_pre * max_step_kw
                    if delta_ahead < 0.0 and p_grid_prev > lookahead[k]:
                        p_desired = min(p_desired, p_grid_prev - pre_step)
                    elif delta_ahead > 0.0 and p_grid_prev < lookahead[k]:
                        p_desired = max(p_desired, p_grid_prev + pre_step)

            p_cmd = _clamp(p_desired, p_grid_prev - max_step_kw, p_grid_prev + max_step_kw)
            res = plant.apply(p_pv, p_cmd, allow_curtailment=True)
            p_grid_actual = float(res["p_grid_kw"])
            p_uc = float(res["p_uc_kw"])
            p_curt = float(res["p_curt_kw"])
            sat_low = bool(res["sat_low"])
            sat_high = bool(res["sat_high"])
            soc_now = float(res["soc"])

        if k > 0:
            ramp = abs(p_grid_actual - p_grid_prev) / pr.dt_s
            if ramp > max_ramp_kw_per_s:
                max_ramp_kw_per_s = ramp
            ramp_sq_sum += ramp * ramp
            if ramp > pr.r_max_kw_per_s + pr.ramp_tol_kw_per_s:
                violation_steps += 1

        if sat_low:
            sat_low_steps += 1
        if sat_high:
            sat_high_steps += 1
        peak_uc_kw = max(peak_uc_kw, abs(p_uc))
        uc_throughput_kj += abs(p_uc) * pr.dt_s
        pv_energy_kj += p_pv * pr.dt_s
        curt_energy_kj += p_curt * pr.dt_s
        min_soc = min(min_soc, soc_now)
        max_soc = max(max_soc, soc_now)
        soc_trace.append(soc_now)
        grid_trace.append(p_grid_actual)
        p_grid_prev = p_grid_actual

    n_transitions = max(1, len(profile) - 1)
    compliance_pct = 100.0 * (1.0 - violation_steps / n_transitions)
    rms_ramp = math.sqrt(ramp_sq_sum / n_transitions)
    curt_pct = 100.0 * curt_energy_kj / max(pv_energy_kj, 1e-9)

    return {
        "policy": policy,
        "steps": len(profile),
        "duration_s": round(len(profile) * pr.dt_s, 1),
        "ramp_compliance_pct": round(compliance_pct, 2),
        "violation_steps": violation_steps,
        "max_ramp_kw_per_s": round(max_ramp_kw_per_s, 2),
        "rms_ramp_kw_per_s": round(rms_ramp, 2),
        "sat_low_steps": sat_low_steps,
        "sat_downtime_s": round((sat_low_steps + sat_high_steps) * pr.dt_s, 2),
        "min_soc": round(min_soc, 4),
        "max_soc": round(max_soc, 4),
        "final_soc": round(plant.soc, 4),
        "peak_uc_kw": round(peak_uc_kw, 2),
        "uc_throughput_kwh": round(uc_throughput_kj / 3600.0, 3),
        "curtailment_pct": round(curt_pct, 2),
        "soc_trace": soc_trace,
        "grid_trace": grid_trace,
    }
