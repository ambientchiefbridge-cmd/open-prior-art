# Copyright 2026 Open Prior Art Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""Decentralized consensus feeder voltage regulator using local recursive
reactive-power sensitivity estimation and masked neighbor gossip."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
import random
import statistics
from typing import Dict, List, Optional, Sequence, Tuple


ANSI_V_MIN = 0.95
ANSI_V_MAX = 1.05
HARMONIC_PERIOD = 24


@dataclass(frozen=True)
class BranchSpec:
    """Single radial distribution line segment ending at bus `child`."""

    child: int
    parent: int
    r_pu: float
    x_pu: float


@dataclass(frozen=True)
class InverterConfig:
    """Smart inverter physical ratings and controller parameters."""

    bus_id: int
    s_max_pu: float = 0.145
    q_slew_per_tick_pu: float = 0.095
    v_inner_low: float = 0.980
    v_inner_high: float = 1.018
    gain_v: float = 0.45
    alpha_gossip: float = 0.45
    relax_rate: float = 0.035


@dataclass(frozen=True)
class GossipMessage:
    """Minimal masked neighbor payload carrying zero raw power or voltage telemetry."""

    sender_id: int
    tick: int
    masked_utilization: float


@dataclass
class FeederMetrics:
    """Measured AC power-flow, ANSI compliance, consensus, and estimation metrics."""

    controller_name: str
    scenario_name: str
    total_ticks: int
    peak_voltage_pu: float
    min_voltage_pu: float
    ansi_violation_bus_ticks: int
    post_settling_violation_bus_ticks: int
    max_ansi_exceedance_pu: float
    utilization_std_at_peak: float
    mean_rls_rel_error_pct: float
    cumulative_real_loss_pu: float
    gossip_packets_sent: int
    gossip_packets_dropped: int
    max_powerflow_residual_pu: float


def default_radial_feeder() -> Tuple[List[BranchSpec], List[int], Dict[int, List[int]]]:
    """Return 12-bus branched radial feeder topology, inverter buses, and neighbor graph."""
    branches = [
        BranchSpec(1, 0, 0.0080, 0.0105),
        BranchSpec(2, 1, 0.0090, 0.0115),
        BranchSpec(3, 2, 0.0100, 0.0125),
        BranchSpec(4, 3, 0.0115, 0.0145),
        BranchSpec(5, 4, 0.0135, 0.0165),
        BranchSpec(6, 5, 0.0160, 0.0190),
        BranchSpec(7, 6, 0.0185, 0.0215),
        BranchSpec(8, 7, 0.0205, 0.0235),
        BranchSpec(9, 8, 0.0215, 0.0245),
        BranchSpec(10, 9, 0.0225, 0.0255),
        # Branched lateral off bus 5
        BranchSpec(11, 5, 0.0175, 0.0200),
        BranchSpec(12, 11, 0.0195, 0.0220),
    ]
    inverter_buses = [3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
    neighbors: Dict[int, List[int]] = {
        3: [4, 5],
        4: [3, 5, 6],
        5: [3, 4, 6, 7, 11],
        6: [4, 5, 7, 8, 11],
        7: [5, 6, 8, 9],
        8: [6, 7, 9, 10],
        9: [7, 8, 10],
        10: [8, 9],
        11: [5, 6, 12],
        12: [5, 11],
    }
    return branches, inverter_buses, neighbors


def default_inverter_configs(inverter_buses: Sequence[int]) -> Dict[int, InverterConfig]:
    """Upstream buses host larger substation-proximal inverters; tail buses host rooftop PV."""
    cfgs: Dict[int, InverterConfig] = {}
    for b in inverter_buses:
        s_max = 0.210 if b <= 5 else 0.144
        cfgs[b] = InverterConfig(bus_id=b, s_max_pu=s_max)
    return cfgs


class RadialFeederPlant:
    """Exact complex Backward-Forward Sweep (BFS) AC distribution power-flow solver."""

    def __init__(self, branches: Sequence[BranchSpec], v_substation_pu: float = 1.00) -> None:
        self.branches = {b.child: b for b in branches}
        self.num_buses = max(self.branches.keys())
        self.v_sub = complex(v_substation_pu, 0.0)
        self.children: Dict[int, List[int]] = {i: [] for i in range(self.num_buses + 1)}
        for b in branches:
            self.children[b.parent].append(b.child)
        self.topo_order: List[int] = []
        queue = [0]
        while queue:
            cur = queue.pop(0)
            for ch in self.children.get(cur, []):
                self.topo_order.append(ch)
                queue.append(ch)

    def solve(
        self,
        p_net_inj: Dict[int, float],
        q_net_inj: Dict[int, float],
        tol: float = 1e-10,
        max_iter: int = 80,
    ) -> Tuple[Dict[int, float], float, float]:
        """Solve exact AC radial power flow."""
        v_cplx: Dict[int, complex] = {i: self.v_sub for i in range(self.num_buses + 1)}
        i_branch: Dict[int, complex] = {i: 0j for i in range(1, self.num_buses + 1)}

        for _ in range(max_iter):
            v_prev = dict(v_cplx)
            i_node: Dict[int, complex] = {}
            for bus in range(1, self.num_buses + 1):
                s_load = complex(-p_net_inj.get(bus, 0.0), -q_net_inj.get(bus, 0.0))
                i_node[bus] = (s_load / v_cplx[bus]).conjugate()

            for bus in reversed(self.topo_order):
                i_sum = i_node[bus]
                for ch in self.children.get(bus, []):
                    i_sum += i_branch[ch]
                i_branch[bus] = i_sum

            v_cplx[0] = self.v_sub
            for bus in self.topo_order:
                br = self.branches[bus]
                z = complex(br.r_pu, br.x_pu)
                v_cplx[bus] = v_cplx[br.parent] - z * i_branch[bus]

            diff = max(abs(v_cplx[i] - v_prev[i]) for i in range(1, self.num_buses + 1))
            if diff < tol:
                break

        p_loss = 0.0
        max_res = 0.0
        for bus in self.topo_order:
            br = self.branches[bus]
            z = complex(br.r_pu, br.x_pu)
            i_in = (v_cplx[br.parent] - v_cplx[bus]) / z
            p_loss += (abs(i_in) ** 2) * br.r_pu
            i_out = 0j
            for ch in self.children.get(bus, []):
                ch_br = self.branches[ch]
                i_out += (v_cplx[bus] - v_cplx[ch]) / complex(ch_br.r_pu, ch_br.x_pu)
            s_calc_inj = -v_cplx[bus] * (i_in - i_out).conjugate()
            s_spec_inj = complex(p_net_inj.get(bus, 0.0), q_net_inj.get(bus, 0.0))
            max_res = max(max_res, abs(s_calc_inj - s_spec_inj))

        v_mag = {i: abs(v_cplx[i]) for i in range(self.num_buses + 1)}
        return v_mag, p_loss, max_res

    def analytical_q_sensitivity_diag(
        self,
        p_net_inj: Dict[int, float],
        q_net_inj: Dict[int, float],
        eps: float = 1e-4,
    ) -> Dict[int, float]:
        """Compute numerical finite-difference diagonal dV_i / dQ_i at operating point."""
        v_base, _, _ = self.solve(p_net_inj, q_net_inj)
        sens: Dict[int, float] = {}
        for bus in range(1, self.num_buses + 1):
            q_pert = dict(q_net_inj)
            q_pert[bus] = q_pert.get(bus, 0.0) + eps
            v_pert, _, _ = self.solve(p_net_inj, q_pert)
            sens[bus] = (v_pert[bus] - v_base[bus]) / eps
        return sens


class LocalSensitivityRLS:
    """Harmonic lock-in + Huber-RLS sensitivity estimator for local dV_i / dQ_i."""

    def __init__(
        self,
        init_sens: float = 0.09,
        forgetting: float = 0.985,
        init_cov: float = 8000.0,
        exc_threshold: float = 0.015,
        huber_delta: float = 0.0008,
        sens_min: float = 0.015,
        sens_max: float = 0.250,
    ) -> None:
        self.s_hat = init_sens
        self.forgetting = forgetting
        self.cov = init_cov
        self.exc_threshold = exc_threshold
        self.huber_delta = huber_delta
        self.sens_min = sens_min
        self.sens_max = sens_max
        self._dv_prev: Optional[float] = None
        self._dq_prev: Optional[float] = None
        self._buf: deque[Tuple[float, float, float, float]] = deque(maxlen=HARMONIC_PERIOD)

    def update(
        self,
        delta_v: float,
        delta_q: float,
        carrier_cos: float,
        carrier_sin: float,
        unsaturated: bool,
    ) -> float:
        if self._dv_prev is None or self._dq_prev is None:
            self._dv_prev = delta_v
            self._dq_prev = delta_q
            return self.s_hat

        ddv = delta_v - self._dv_prev
        ddq = delta_q - self._dq_prev
        self._dv_prev = delta_v
        self._dq_prev = delta_q

        # Record clean second-differences with bounded disturbance check
        self._buf.append((ddv, ddq, carrier_cos, carrier_sin))

        if (not unsaturated) or len(self._buf) < HARMONIC_PERIOD:
            return self.s_hat

        # Skip block update when macro cloud-ramp or large control jumps hit inside window
        if max(abs(x[0]) for x in self._buf) > 0.011:
            return self.s_hat

        yc = sum(dv2 * wc for dv2, _, wc, _ in self._buf)
        ys = sum(dv2 * ws for dv2, _, _, ws in self._buf)
        xc = sum(dq2 * wc for _, dq2, wc, _ in self._buf)
        xs = sum(dq2 * ws for _, dq2, _, ws in self._buf)

        x_norm = math.hypot(xc, xs)
        if x_norm < self.exc_threshold:
            return self.s_hat

        proj_y = (yc * xc + ys * xs) / x_norm
        ratio = proj_y / x_norm
        if ratio <= 0.015 or ratio > 0.26:
            return self.s_hat

        err = proj_y - self.s_hat * x_norm
        abs_err = abs(err)
        w_huber = 1.0 if abs_err <= self.huber_delta else (self.huber_delta / abs_err)

        x2 = (x_norm * x_norm) * w_huber
        denom = self.forgetting + self.cov * x2
        gain = (self.cov * x_norm * w_huber) / denom
        self.s_hat = max(self.sens_min, min(self.sens_max, self.s_hat + gain * err))
        self.cov = max(5.0, min(15000.0, (1.0 / self.forgetting) * (self.cov - gain * x_norm * self.cov)))
        return self.s_hat


def capability_q_max(s_max_pu: float, p_pv_pu: float) -> float:
    """Inverter reactive power limit Q_cap = sqrt(max(0, S_max^2 - P_pv^2))."""
    return math.sqrt(max(0.0, s_max_pu * s_max_pu - p_pv_pu * p_pv_pu))


class MaskedNeighborGossip:
    """Zero-raw-power neighbor gossip with correlated temporal mask cancellation."""

    def __init__(self, bus_ids: Sequence[int], mask_sigma: float = 0.020, rho: float = 0.85, seed: int = 1337) -> None:
        self.rng = random.Random(seed)
        self.mask_sigma = mask_sigma
        self.rho = rho
        self.prev_noise: Dict[int, float] = {b: 0.0 for b in bus_ids}

    def build_message(self, bus_id: int, tick: int, true_utilization: float) -> GossipMessage:
        w = self.rng.uniform(-self.mask_sigma, self.mask_sigma)
        delta = max(-0.05, min(0.05, w - self.rho * self.prev_noise[bus_id]))
        self.prev_noise[bus_id] = w
        masked = max(-1.08, min(1.08, true_utilization + delta))
        return GossipMessage(sender_id=bus_id, tick=tick, masked_utilization=masked)


_FREQ_SLOT: Dict[int, int] = {
    3: 11,
    4: 10,
    5: 9,
    6: 8,
    7: 7,
    8: 6,
    9: 5,
    10: 4,
    11: 3,
    12: 2,
}


def harmonic_probe_pair(bus_id: int, tick: int) -> Tuple[float, float]:
    """Return quadrature DFT carrier (cos, sin) at bus-unique harmonic integer."""
    k = _FREQ_SLOT.get(bus_id, 11)
    angle = 2.0 * math.pi * k * (tick % HARMONIC_PERIOD) / float(HARMONIC_PERIOD)
    return math.cos(angle), math.sin(angle)


class ConsensusSensitivityVoltVarController:
    """Proposed decentralized regulator pairing online RLS sensitivity normalization
    with privacy-preserving neighbor utilization gossip over lossy links.

    Architecture separates:
      - Immediate local proportional-sensitivity stabilization `u_local(V_i, s_hat_i)`,
        which never averages downward against idle upstream neighbors;
      - Cooperative neighbor stress field `u_coop_i`, synced via masked neighbor gossip
        so stressed downstream buses recruit upstream headroom without saturation;
      - Low-pass harmonic separation so consensus updates never pollute DFT probe ID.
    """

    name = "proposed_consensus_rls_volt_var"

    def __init__(
        self,
        cfgs: Dict[int, InverterConfig],
        neighbors: Dict[int, List[int]],
        p_drop: float = 0.0,
        gossip_subrounds: int = 2,
        seed: int = 20261215,
    ) -> None:
        self.cfgs = cfgs
        self.neighbors = neighbors
        self.p_drop = p_drop
        self.gossip_subrounds = gossip_subrounds
        self.rng = random.Random(seed)
        self.bus_ids = sorted(cfgs.keys())
        self.rls: Dict[int, LocalSensitivityRLS] = {b: LocalSensitivityRLS() for b in self.bus_ids}
        self.gossip = MaskedNeighborGossip(self.bus_ids, seed=seed + 17)
        self.q_inv: Dict[int, float] = {b: 0.0 for b in self.bus_ids}
        self.u_coop: Dict[int, float] = {b: 0.0 for b in self.bus_ids}
        self.u_demand: Dict[int, float] = {b: 0.0 for b in self.bus_ids}
        self.rx_smooth: Dict[int, float] = {b: 0.0 for b in self.bus_ids}
        self.v_prev: Optional[Dict[int, float]] = None
        self.q_prev: Optional[Dict[int, float]] = None
        self.unsat_prev: Dict[int, bool] = {b: True for b in self.bus_ids}
        self.packets_sent = 0
        self.packets_dropped = 0
        self.last_messages: List[GossipMessage] = []

    def step(self, tick: int, v_mag: Dict[int, float], p_pv: Dict[int, float]) -> Dict[int, float]:
        # 1. Update local harmonic lock-in Huber-RLS sensitivity estimator
        if self.v_prev is not None and self.q_prev is not None:
            for b in self.bus_ids:
                dv = v_mag[b] - self.v_prev[b]
                dq = self.q_inv[b] - self.q_prev[b]
                wc, ws = harmonic_probe_pair(b, tick - 2)
                self.rls[b].update(dv, dq, wc, ws, self.unsat_prev[b])

        # 2. Local proportional+integral voltage demand using normalized sensitivity 1/s_hat
        u_local: Dict[int, float] = {}
        e_v_map: Dict[int, float] = {}
        q_cap_map: Dict[int, float] = {}
        for b in self.bus_ids:
            cfg = self.cfgs[b]
            v = v_mag[b]
            # Suppress probe-band feedback crosstalk during calm ticks without slowing ramp response
            if self.v_prev is not None and abs(v - self.v_prev[b]) < 0.0045:
                v_ctrl = 0.5 * v + 0.5 * self.v_prev[b]
            else:
                v_ctrl = v
            q_cap = capability_q_max(cfg.s_max_pu, p_pv[b])
            q_cap_map[b] = q_cap

            if v_ctrl > cfg.v_inner_high:
                e_v = v_ctrl - cfg.v_inner_high
            elif v_ctrl < cfg.v_inner_low:
                e_v = v_ctrl - cfg.v_inner_low
            else:
                e_v = 0.0
            e_v_map[b] = e_v

            s_hat = self.rls[b].s_hat
            # Anti-windup integral state follows local exceedance, decays softly inside deadband
            u_int = self.u_demand[b]
            if (v < 1.003 and u_int < 0.0) or (v > 0.997 and u_int > 0.0):
                u_int *= 0.35
            elif abs(e_v) < 1e-9:
                u_int *= (1.0 - cfg.relax_rate)
            u_int = max(-1.0, min(1.0, u_int - cfg.gain_v * e_v / (s_hat * max(q_cap, 0.025))))
            self.u_demand[b] = u_int

            # Instantaneous proportional term ensures rapid cloud-ramp tracking
            u_prop = max(-1.0, min(1.0, -0.55 * e_v / max(s_hat * max(q_cap, 0.025), 0.002)))
            u_local[b] = max(-1.0, min(1.0, 0.65 * u_int + 0.35 * u_prop))

        # 3. Masked neighbor gossip diffuses stress upstream without pulling stressed nodes off V limit
        u_shared = {b: 0.5 * u_local[b] + 0.5 * self.u_coop[b] for b in self.bus_ids}
        for sub in range(self.gossip_subrounds):
            outbox = {
                b: self.gossip.build_message(b, tick * self.gossip_subrounds + sub, u_shared[b])
                for b in self.bus_ids
            }
            self.last_messages = list(outbox.values())
            rx_utils: Dict[int, List[float]] = {b: [] for b in self.bus_ids}
            for sender in self.bus_ids:
                for nbr in self.neighbors[sender]:
                    self.packets_sent += 1
                    if self.rng.random() < self.p_drop:
                        self.packets_dropped += 1
                    else:
                        rx_utils[nbr].append(outbox[sender].masked_utilization)

            u_next_shared: Dict[int, float] = {}
            for b in self.bus_ids:
                cfg = self.cfgs[b]
                rx = rx_utils[b]
                if rx:
                    nbr_raw = sum(rx) / len(rx)
                    # Low-pass temporal smoothing cancels anti-correlated mask noise cleanly
                    self.rx_smooth[b] = 0.55 * nbr_raw + 0.45 * self.rx_smooth[b]
                    nbr_mean = self.rx_smooth[b]
                    diff = nbr_mean - u_shared[b]
                    u_cand = u_shared[b] + cfg.alpha_gossip * diff
                else:
                    nbr_mean = u_shared[b]
                    u_cand = u_shared[b]
                if abs(e_v_map[b]) < 1e-9 and abs(nbr_mean) < 0.05:
                    u_cand *= (1.0 - cfg.relax_rate)
                # Anchor toward local demand so idle upstream neighbors cannot pull a stressed bus below its local effort
                if u_local[b] < -0.02:
                    u_cand = min(u_cand, u_local[b])
                elif u_local[b] > 0.02:
                    u_cand = max(u_cand, u_local[b])
                u_next_shared[b] = max(-1.0, min(1.0, u_cand))
            u_shared = u_next_shared

        self.u_coop = dict(u_shared)

        # 4. Smoothly combine shared consensus utilization with local stability demand + probe
        next_q: Dict[int, float] = {}
        next_unsat: Dict[int, bool] = {}
        for b in self.bus_ids:
            cfg = self.cfgs[b]
            q_cap = q_cap_map[b]
            v = v_mag[b]

            # Safety voltage envelope prevents neighbor over-support from pushing calm buses across opposite bound
            u_eff = self.u_coop[b]
            if v < 0.986 and u_eff < 0.0:
                scale = max(0.0, (v - 0.968) / (0.986 - 0.968))
                u_eff *= scale
            elif v > 1.014 and u_eff > 0.0:
                scale = max(0.0, (1.032 - v) / (1.032 - 1.014))
                u_eff *= scale

            q_target = max(-q_cap, min(q_cap, u_eff * q_cap))

            probe_amp = 0.0036 if tick < 52 else 0.0024
            probe_amp = min(probe_amp, max(0.0, 0.5 * (q_cap - abs(q_target))))
            wc_cur, _ = harmonic_probe_pair(b, tick)
            q_target_probed = max(-q_cap, min(q_cap, q_target + probe_amp * wc_cur))

            raw_step = q_target_probed - self.q_inv[b]
            slew_clipped = abs(raw_step) > cfg.q_slew_per_tick_pu
            dq_step = max(-cfg.q_slew_per_tick_pu, min(cfg.q_slew_per_tick_pu, raw_step))
            next_q[b] = max(-q_cap, min(q_cap, self.q_inv[b] + dq_step))
            next_unsat[b] = (not slew_clipped) and (abs(q_target) + probe_amp <= 0.96 * q_cap) and (probe_amp >= 0.0018)

        self.v_prev = dict(v_mag)
        self.q_prev = dict(self.q_inv)
        self.unsat_prev = next_unsat
        self.q_inv = next_q
        return dict(self.q_inv)


class LocalIEEE1547Droop:
    """Baseline strictly local piecewise Volt-VAR droop without neighbor communication."""

    name = "static_ieee1547_local_droop"

    def __init__(self, cfgs: Dict[int, InverterConfig], tau_alpha: float = 0.45) -> None:
        self.cfgs = cfgs
        self.tau_alpha = tau_alpha
        self.q_inv: Dict[int, float] = {b: 0.0 for b in cfgs}
        self.packets_sent = 0
        self.packets_dropped = 0
        self.rls: Dict[int, LocalSensitivityRLS] = {}

    def _droop_u(self, v: float) -> float:
        if 0.98 <= v <= 1.02:
            return 0.0
        if v > 1.02:
            return -min(1.0, (v - 1.02) / 0.03)
        return min(1.0, (0.98 - v) / 0.03)

    def step(self, tick: int, v_mag: Dict[int, float], p_pv: Dict[int, float]) -> Dict[int, float]:
        _ = tick
        next_q: Dict[int, float] = {}
        for b, cfg in self.cfgs.items():
            q_cap = capability_q_max(cfg.s_max_pu, p_pv[b])
            q_des = self._droop_u(v_mag[b]) * q_cap
            q_filt = (1.0 - self.tau_alpha) * self.q_inv[b] + self.tau_alpha * q_des
            dq_step = max(-cfg.q_slew_per_tick_pu, min(cfg.q_slew_per_tick_pu, q_filt - self.q_inv[b]))
            next_q[b] = max(-q_cap, min(q_cap, self.q_inv[b] + dq_step))
        self.q_inv = next_q
        return dict(self.q_inv)


class UncontrolledUnityPF:
    """Baseline operating inverters at unity power factor (Q = 0)."""

    name = "uncontrolled_unity_pf"

    def __init__(self, cfgs: Dict[int, InverterConfig]) -> None:
        self.cfgs = cfgs
        self.q_inv: Dict[int, float] = {b: 0.0 for b in cfgs}
        self.packets_sent = 0
        self.packets_dropped = 0
        self.rls: Dict[int, LocalSensitivityRLS] = {}

    def step(self, tick: int, v_mag: Dict[int, float], p_pv: Dict[int, float]) -> Dict[int, float]:
        _ = (tick, v_mag, p_pv)
        return dict(self.q_inv)


def generate_feeder_profile(
    scenario: str,
    num_buses: int = 12,
    inverter_buses: Sequence[int] = (3, 4, 5, 6, 7, 8, 9, 10, 11, 12),
    ticks: int = 180,
    seed: int = 20261215,
) -> List[Tuple[Dict[int, float], Dict[int, float], Dict[int, float]]]:
    """Generate deterministic time series of (p_pv, p_load, q_load) per bus."""
    rng = random.Random(seed)
    series: List[Tuple[Dict[int, float], Dict[int, float], Dict[int, float]]] = []
    inv_set = set(inverter_buses)

    for t in range(ticks):
        p_pv: Dict[int, float] = {b: 0.0 for b in range(1, num_buses + 1)}
        p_load: Dict[int, float] = {}
        q_load: Dict[int, float] = {}

        for b in range(1, num_buses + 1):
            base_l = 0.015 + 0.002 * (b / num_buses) + rng.uniform(-0.0005, 0.0005)
            if scenario in ("cloud_transient_0pct_drop", "cloud_transient_25pct_drop"):
                cluster_w = 1.75 if b >= 6 else 0.42
                if t < 28:
                    pv_level = 0.044 * cluster_w
                elif t < 68:
                    ramp = min(1.0, (t - 28) / 10.0)
                    pv_level = (0.044 + 0.048 * ramp) * cluster_w
                elif t < 102:
                    ramp = min(1.0, (t - 68) / 6.0)
                    pv_level = (0.092 - 0.078 * ramp) * cluster_w
                elif t < 150:
                    ramp = min(1.0, (t - 102) / 10.0)
                    pv_level = (0.014 + 0.079 * ramp) * cluster_w
                else:
                    pv_level = 0.056 * cluster_w
                load_scale = 0.42 if (28 <= t < 68 or 102 <= t < 150) else 1.25
                p_load[b] = base_l * load_scale
                q_load[b] = 0.40 * p_load[b]
            elif scenario == "evening_undervoltage_ramp":
                if t < 40:
                    pv_level = 0.085
                    load_scale = 0.85
                elif t < 100:
                    frac = min(1.0, (t - 40) / 12.0)
                    pv_level = 0.085 * (1.0 - 0.90 * frac)
                    load_scale = 0.85 + 2.95 * frac
                else:
                    pv_level = 0.006
                    load_scale = 3.75
                p_load[b] = base_l * load_scale
                q_load[b] = 0.62 * p_load[b]
            else:
                raise ValueError(f"Unknown feeder scenario: {scenario}")

            if b in inv_set:
                max_pv = 0.139 if b >= 6 else 0.120
                p_pv[b] = max(0.0, min(max_pv, pv_level + rng.uniform(-0.0012, 0.0012)))

        series.append((p_pv, p_load, q_load))
    return series


def run_feeder_simulation(
    controller,
    scenario_name: str,
    profile: Sequence[Tuple[Dict[int, float], Dict[int, float], Dict[int, float]]],
    settling_warmup_ticks: int = 12,
) -> FeederMetrics:
    """Execute closed-loop AC feeder simulation and collect compliance metrics."""
    branches, inverter_buses, _ = default_radial_feeder()
    plant = RadialFeederPlant(branches)
    peak_v = 0.0
    min_v = 2.0
    ansi_viol = 0
    post_viol = 0
    max_exceed = 0.0
    cum_loss = 0.0
    max_res = 0.0
    peak_tick_util_std = 0.0
    highest_bus_v_seen = 0.0

    for t, (p_pv, p_load, q_load) in enumerate(profile):
        q_inv = controller.q_inv
        p_net = {b: p_pv.get(b, 0.0) - p_load.get(b, 0.0) for b in range(1, plant.num_buses + 1)}
        q_net = {b: q_inv.get(b, 0.0) - q_load.get(b, 0.0) for b in range(1, plant.num_buses + 1)}

        v_mag, p_loss, kcl_res = plant.solve(p_net, q_net)
        cum_loss += p_loss
        max_res = max(max_res, kcl_res)

        bus_vs = [v_mag[b] for b in range(1, plant.num_buses + 1)]
        v_hi = max(bus_vs)
        v_lo = min(bus_vs)
        peak_v = max(peak_v, v_hi)
        min_v = min(min_v, v_lo)

        for v in bus_vs:
            if v > ANSI_V_MAX or v < ANSI_V_MIN:
                ansi_viol += 1
                if t >= settling_warmup_ticks:
                    post_viol += 1
                exceed = max(v - ANSI_V_MAX, ANSI_V_MIN - v)
                max_exceed = max(max_exceed, exceed)

        if v_hi > highest_bus_v_seen:
            highest_bus_v_seen = v_hi
            utils = []
            for b in inverter_buses:
                qc = max(1e-4, capability_q_max(controller.cfgs[b].s_max_pu, p_pv[b]))
                utils.append(q_inv[b] / qc)
            peak_tick_util_std = statistics.pstdev(utils)

        controller.step(t, v_mag, p_pv)

    rel_err_pct = 0.0
    if controller.rls:
        p_pv_last, p_load_last, q_load_last = profile[-1]
        p_net_last = {b: p_pv_last.get(b, 0.0) - p_load_last.get(b, 0.0) for b in range(1, plant.num_buses + 1)}
        q_net_last = {b: controller.q_inv.get(b, 0.0) - q_load_last.get(b, 0.0) for b in range(1, plant.num_buses + 1)}
        true_sens = plant.analytical_q_sensitivity_diag(p_net_last, q_net_last)
        errs = [
            abs(controller.rls[b].s_hat - true_sens[b]) / max(true_sens[b], 1e-6) * 100.0
            for b in inverter_buses
        ]
        rel_err_pct = statistics.mean(errs)

    return FeederMetrics(
        controller_name=controller.name,
        scenario_name=scenario_name,
        total_ticks=len(profile),
        peak_voltage_pu=round(peak_v, 5),
        min_voltage_pu=round(min_v, 5),
        ansi_violation_bus_ticks=ansi_viol,
        post_settling_violation_bus_ticks=post_viol,
        max_ansi_exceedance_pu=round(max_exceed, 5),
        utilization_std_at_peak=round(peak_tick_util_std, 4),
        mean_rls_rel_error_pct=round(rel_err_pct, 2),
        cumulative_real_loss_pu=round(cum_loss, 4),
        gossip_packets_sent=controller.packets_sent,
        gossip_packets_dropped=controller.packets_dropped,
        max_powerflow_residual_pu=max_res,
    )
