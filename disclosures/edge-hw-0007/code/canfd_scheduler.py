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
"""Deterministic CAN-FD motor-control frame scheduler and watchdog simulator.

Provides:
1. ISO 11898-1 CAN-FD DLC quantization and worst-case bit-stuffed airtime model.
2. Earliest-phase periodic control slot table with explicit schedulability checks.
3. Priority-ceiling non-preemptive guard-band gate eliminating head-of-line
   blocking from lower-priority diagnostic and telemetry frames.
4. Dual-tier airtime-denominated token-bucket shaper bounding aggregate bus load.
5. Closed-form Response-Time Analysis (RTA) comparing unshaped vs guard-banded WCRT.
6. Per-axis missed-deadline and bus-off safe-torque watchdog FSM with latched
   two-condition recovery guard.
7. Discrete-event non-preemptive CAN-FD bus simulator with 6-axis rotary joint
   dynamics supporting three ablation policies.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import heapq
import math
import random

VALID_CANFD_DLCS: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 20, 24, 32, 48, 64)
VALID_POLICIES: tuple[str, ...] = (
    "unshaped_canfd",
    "strict_priority_no_guard",
    "priority_ceiling_shaped",
)


def quantize_canfd_dlc(payload_bytes: int) -> int:
    """Round payload byte length up to the smallest valid ISO 11898-1 CAN-FD DLC."""
    if payload_bytes < 0 or payload_bytes > 64:
        raise ValueError(f"CAN-FD payload must be in [0, 64] bytes, got {payload_bytes}")
    for dlc in VALID_CANFD_DLCS:
        if payload_bytes <= dlc:
            return dlc
    raise ValueError(f"Unsupported CAN-FD payload size: {payload_bytes}")


@dataclass(frozen=True)
class CANFDTiming:
    """Bit-rate and framing timing parameters for standard 11-bit BRS CAN-FD."""

    nominal_bps: float = 1_000_000.0
    data_bps: float = 5_000_000.0
    arb_bits: int = 18  # SOF + 11-bit ID + RRS + IDE + FDF + r0 + BRS + ESI
    trailer_bits: int = 13  # CRC delim + ACK slot + ACK delim + EOF(7) + IFS(3)
    safety_margin_us: float = 2.0

    def __post_init__(self) -> None:
        if self.nominal_bps <= 0.0 or self.data_bps <= 0.0:
            raise ValueError("Bit rates must be strictly positive")
        if self.safety_margin_us < 0.0:
            raise ValueError("safety_margin_us must be non-negative")


def frame_airtime_us(
    payload_bytes: int,
    timing: CANFDTiming | None = None,
    worst_case_stuffing: bool = True,
) -> float:
    """Compute CAN-FD frame airtime in microseconds (including IFS).

    Uses ISO 11898-1 DLC quantization, dynamic bit-stuffing bounds on the
    arbitration and data phases, and fixed stuff bits across the CRC field.
    """
    t = timing or CANFDTiming()
    dlc_bytes = quantize_canfd_dlc(payload_bytes)

    if worst_case_stuffing:
        arb_total = t.arb_bits + max(0, (t.arb_bits - 1) // 4)
    else:
        arb_total = t.arb_bits

    data_bits = 4 + 8 * dlc_bytes  # 4-bit DLC + quantized payload
    if worst_case_stuffing:
        data_stuffed = data_bits + max(0, (data_bits - 1) // 4)
    else:
        data_stuffed = data_bits

    raw_crc_bits = 17 if dlc_bytes <= 16 else 21
    stuff_count_bits = 4
    crc_with_fixed_stuff = raw_crc_bits + stuff_count_bits
    if worst_case_stuffing:
        crc_with_fixed_stuff += math.ceil(crc_with_fixed_stuff / 4.0)

    nominal_us = (arb_total + t.trailer_bits) * 1_000_000.0 / t.nominal_bps
    data_us = (data_stuffed + crc_with_fixed_stuff) * 1_000_000.0 / t.data_bps
    return nominal_us + data_us


@dataclass(frozen=True)
class ControlSlot:
    """One periodic control frame slot assigned inside the cycle period."""

    slot_index: int
    axis: int
    kind: str  # "cmd" or "fb"
    can_id: int
    payload_bytes: int
    offset_us: float
    airtime_us: float
    deadline_offset_us: float


class PhaseSlotTable:
    """Earliest-phase non-overlapping periodic slot table for multi-axis CAN-FD."""

    def __init__(
        self,
        num_axes: int = 6,
        period_us: float = 1000.0,
        control_window_us: float = 720.0,
        cmd_bytes: int = 8,
        fb_bytes: int = 8,
        timing: CANFDTiming | None = None,
        inter_slot_gap_us: float = 0.0,
    ) -> None:
        if num_axes <= 0:
            raise ValueError("num_axes must be positive")
        if period_us <= 0.0 or control_window_us <= 0.0 or control_window_us > period_us:
            raise ValueError("Require 0 < control_window_us <= period_us")
        if inter_slot_gap_us < 0.0:
            raise ValueError("inter_slot_gap_us must be non-negative")

        self.num_axes = num_axes
        self.period_us = period_us
        self.control_window_us = control_window_us
        self.timing = timing or CANFDTiming()
        self.inter_slot_gap_us = inter_slot_gap_us

        c_cmd = frame_airtime_us(cmd_bytes, self.timing, worst_case_stuffing=True)
        c_fb = frame_airtime_us(fb_bytes, self.timing, worst_case_stuffing=True)
        slots: list[ControlSlot] = []
        cursor = 0.0
        for axis in range(num_axes):
            cmd_slot = ControlSlot(
                slot_index=2 * axis,
                axis=axis,
                kind="cmd",
                can_id=0x010 + 2 * axis,
                payload_bytes=cmd_bytes,
                offset_us=cursor,
                airtime_us=c_cmd,
                deadline_offset_us=control_window_us,
            )
            slots.append(cmd_slot)
            cursor += c_cmd + inter_slot_gap_us

            fb_slot = ControlSlot(
                slot_index=2 * axis + 1,
                axis=axis,
                kind="fb",
                can_id=0x011 + 2 * axis,
                payload_bytes=fb_bytes,
                offset_us=cursor,
                airtime_us=c_fb,
                deadline_offset_us=control_window_us,
            )
            slots.append(fb_slot)
            cursor += c_fb + inter_slot_gap_us

        self.control_busy_us = cursor - (inter_slot_gap_us if slots else 0.0)
        if self.control_busy_us > control_window_us:
            raise ValueError(
                f"Infeasible control schedule: busy {self.control_busy_us:.2f} us "
                f"> control_window_us {control_window_us:.2f} us"
            )
        self.slots: tuple[ControlSlot, ...] = tuple(slots)
        self.utilization = self.control_busy_us / period_us

    def next_control_slot_start(self, now_us: float) -> float:
        """Return start timestamp of the next reserved control slot at or after now_us.

        While inside the reserved active control window [k*T, k*T + control_busy_us),
        returns now_us so non-realtime frames are strictly barred from entering the bus
        until the window completes at k*T + control_busy_us.
        """
        cycle = math.floor(now_us / self.period_us)
        cycle_start = cycle * self.period_us
        rel = now_us - cycle_start
        if rel < self.control_busy_us - 1e-9:
            return now_us
        return cycle_start + self.period_us

    def admits_nrt_frame(self, now_us: float, airtime_us: float) -> bool:
        """Priority-ceiling non-preemptive guard-band admission check."""
        cycle = math.floor(now_us / self.period_us)
        cycle_start = cycle * self.period_us
        rel = now_us - cycle_start
        if rel < self.control_busy_us - 1e-9:
            return False
        next_start = cycle_start + self.period_us
        return (now_us + airtime_us + self.timing.safety_margin_us) <= next_start + 1e-9


class TokenBucketShaper:
    """Airtime-denominated dual-tier token bucket for non-realtime traffic."""

    def __init__(
        self,
        total_rate_us_per_ms: float,
        total_burst_us: float,
        diag_share: float = 0.65,
    ) -> None:
        if total_rate_us_per_ms < 0.0 or total_burst_us < 0.0:
            raise ValueError("Token bucket rate and burst must be non-negative")
        if not (0.0 <= diag_share <= 1.0):
            raise ValueError("diag_share must lie in [0, 1]")
        self.total_rate = total_rate_us_per_ms
        self.diag_rate = total_rate_us_per_ms * diag_share
        self.telem_rate = total_rate_us_per_ms * (1.0 - diag_share)
        self.diag_cap = total_burst_us * diag_share
        self.telem_cap = total_burst_us * (1.0 - diag_share)
        self.diag_tokens = self.diag_cap
        self.telem_tokens = self.telem_cap
        self.last_us = 0.0

    def _refill(self, now_us: float) -> None:
        if now_us <= self.last_us:
            return
        dt_ms = (now_us - self.last_us) / 1000.0
        self.diag_tokens = min(self.diag_cap, self.diag_tokens + dt_ms * self.diag_rate)
        self.telem_tokens = min(self.telem_cap, self.telem_tokens + dt_ms * self.telem_rate)
        self.last_us = now_us

    def can_consume(self, tier: str, cost_us: float, now_us: float) -> bool:
        self._refill(now_us)
        if tier == "diagnostic":
            return self.diag_tokens + 1e-9 >= cost_us
        return self.telem_tokens + 1e-9 >= cost_us

    def consume(self, tier: str, cost_us: float, now_us: float) -> None:
        self._refill(now_us)
        if tier == "diagnostic":
            self.diag_tokens = max(0.0, self.diag_tokens - cost_us)
        else:
            self.telem_tokens = max(0.0, self.telem_tokens - cost_us)


def compute_wcrt_bounds(slot_table: PhaseSlotTable, max_nrt_bytes: int = 64) -> dict[str, float]:
    """Closed-form Response-Time Analysis (RTA) bounds for the control burst."""
    c_nrt_max = frame_airtime_us(max_nrt_bytes, slot_table.timing, worst_case_stuffing=True)
    # Without guard band, a 64B NRT frame starting just before t=0 blocks the whole burst.
    unshaped_wcrt_us = c_nrt_max + slot_table.control_busy_us
    # With earliest-phase slots + guard band, NRT blocking B_eff == 0; last slot completes at control_busy_us.
    shaped_burst_wcrt_us = slot_table.control_busy_us
    # Individual control frame latency measured from its assigned slot offset.
    shaped_slot_wcrt_us = max(s.airtime_us for s in slot_table.slots)
    return {
        "max_nrt_blocking_us": c_nrt_max,
        "control_busy_us": slot_table.control_busy_us,
        "control_window_us": slot_table.control_window_us,
        "unshaped_blocking_burst_wcrt_us": unshaped_wcrt_us,
        "shaped_burst_wcrt_us": shaped_burst_wcrt_us,
        "shaped_per_slot_wcrt_us": shaped_slot_wcrt_us,
        "shaped_headroom_us": slot_table.control_window_us - shaped_burst_wcrt_us,
    }


class WatchdogState(Enum):
    NORMAL = "NORMAL"
    DEGRADED_HOLD = "DEGRADED_HOLD"
    SAFE_TORQUE_OFF_LATCHED = "SAFE_TORQUE_OFF_LATCHED"


class WatchdogController:
    """Deterministic per-axis missed-deadline and bus-off safe-torque FSM."""

    def __init__(self, hold_decay: float = 0.70, max_consecutive_misses: int = 2) -> None:
        if not (0.0 <= hold_decay <= 1.0):
            raise ValueError("hold_decay must lie in [0, 1]")
        if max_consecutive_misses < 1:
            raise ValueError("max_consecutive_misses must be >= 1")
        self.hold_decay = hold_decay
        self.max_consecutive_misses = max_consecutive_misses
        self.state = WatchdogState.NORMAL
        self.consecutive_misses = 0
        self.last_valid_torque_nm = 0.0
        self.trips = 0

    def step(self, target_torque_nm: float, delivered_on_time: bool, bus_off_fault: bool = False) -> float:
        """Advance watchdog by one control cycle and return applied motor torque (Nm)."""
        if self.state == WatchdogState.SAFE_TORQUE_OFF_LATCHED:
            return 0.0

        if bus_off_fault:
            self.state = WatchdogState.SAFE_TORQUE_OFF_LATCHED
            self.consecutive_misses += 1
            self.trips += 1
            return 0.0

        if delivered_on_time:
            self.consecutive_misses = 0
            self.last_valid_torque_nm = target_torque_nm
            self.state = WatchdogState.NORMAL
            return target_torque_nm

        self.consecutive_misses += 1
        if self.consecutive_misses >= self.max_consecutive_misses:
            self.state = WatchdogState.SAFE_TORQUE_OFF_LATCHED
            self.trips += 1
            return 0.0

        self.state = WatchdogState.DEGRADED_HOLD
        self.last_valid_torque_nm *= self.hold_decay
        return self.last_valid_torque_nm

    def request_recovery(self, bus_healthy: bool, zero_cmd_verified: bool) -> bool:
        """Require both healthy bus status and verified zero-torque command to unlatch."""
        if self.state != WatchdogState.SAFE_TORQUE_OFF_LATCHED:
            return True
        if bus_healthy and zero_cmd_verified:
            self.state = WatchdogState.NORMAL
            self.consecutive_misses = 0
            self.last_valid_torque_nm = 0.0
            return True
        return False


@dataclass
class AxisActuator:
    """Discrete-time damped rotary joint driven by watchdog-gated torque."""

    inertia_kgm2: float = 0.04
    viscous_b_nms_per_rad: float = 0.25
    omega_rad_s: float = 0.0
    theta_rad: float = 0.0

    def step(self, applied_torque_nm: float, dt_s: float, load_torque_nm: float = 0.0) -> None:
        alpha = (applied_torque_nm - self.viscous_b_nms_per_rad * self.omega_rad_s - load_torque_nm) / self.inertia_kgm2
        self.omega_rad_s += alpha * dt_s
        self.theta_rad += self.omega_rad_s * dt_s


@dataclass
class FrameEvent:
    """Single CAN-FD frame queued for bus arbitration."""

    can_id: int
    seq: int
    release_us: float
    expected_start_us: float
    deadline_us: float
    airtime_us: float
    payload_bytes: int
    frame_class: str  # "ctrl_cmd", "ctrl_fb", "telemetry", "diagnostic"
    cycle: int = -1
    axis: int = -1
    target_torque_nm: float = 0.0

    def __lt__(self, other: "FrameEvent") -> bool:
        if self.can_id != other.can_id:
            return self.can_id < other.can_id
        if self.release_us != other.release_us:
            return self.release_us < other.release_us
        return self.seq < other.seq


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(math.ceil(pct * len(sorted_vals))) - 1))
    return sorted_vals[idx]


def _generate_nrt_traffic(
    num_cycles: int,
    period_us: float,
    timing: CANFDTiming,
    seed: int,
    burst_enabled: bool,
    adversarial_pre_tick: bool,
    allow_high_prio_diag: bool,
) -> list[FrameEvent]:
    """Generate deterministic bursty telemetry and diagnostic frames."""
    if not burst_enabled:
        return []
    rng = random.Random(seed)
    frames: list[FrameEvent] = []
    seq = 1_000_000

    for c in range(num_cycles):
        base = c * period_us
        if adversarial_pre_tick:
            # Place a 64B diagnostic frame 1 us before every control cycle boundary
            # to expose non-preemptive head-of-line blocking without a guard band.
            if c > 0:
                seq += 1
                frames.append(
                    FrameEvent(
                        can_id=0x220,
                        seq=seq,
                        release_us=base - 1.0,
                        expected_start_us=base - 1.0,
                        deadline_us=base + period_us,
                        airtime_us=frame_airtime_us(64, timing, True),
                        payload_bytes=64,
                        frame_class="diagnostic",
                    )
                )
            continue

        # Periodic 32B telemetry frame every 2 cycles
        if c % 2 == 0:
            seq += 1
            rel = base + rng.uniform(700.0, 960.0)
            frames.append(
                FrameEvent(
                    can_id=0x300 + (c % 8),
                    seq=seq,
                    release_us=rel,
                    expected_start_us=rel,
                    deadline_us=rel + 5000.0,
                    airtime_us=frame_airtime_us(32, timing, True),
                    payload_bytes=32,
                    frame_class="telemetry",
                )
            )

        # Sporadic heavy 64B diagnostic burst every 25 cycles (6 frames back-to-back),
        # plus occasional near-boundary diagnostic frames stressing non-preemptive gaps.
        if c % 25 == 5:
            burst_t = max(0.0, base - 2.0) if c > 0 else base + 705.0
            for j in range(6):
                seq += 1
                # In unshaped legacy CAN-FD, firmware/diag burst may include an urgent low ID.
                diag_id = (0x008 + j) if (allow_high_prio_diag and j < 2) else (0x200 + j)
                frames.append(
                    FrameEvent(
                        can_id=diag_id,
                        seq=seq,
                        release_us=burst_t + j * 15.0,
                        expected_start_us=burst_t + j * 15.0,
                        deadline_us=burst_t + 10_000.0,
                        airtime_us=frame_airtime_us(64, timing, True),
                        payload_bytes=64,
                        frame_class="diagnostic",
                    )
                )
        elif c % 10 == 9:
            seq += 1
            rel = base + 998.0  # 2 us before next control cycle start
            frames.append(
                FrameEvent(
                    can_id=0x210,
                    seq=seq,
                    release_us=rel,
                    expected_start_us=rel,
                    deadline_us=rel + 5000.0,
                    airtime_us=frame_airtime_us(64, timing, True),
                    payload_bytes=64,
                    frame_class="diagnostic",
                )
            )

    return frames


def run_canfd_simulation(
    policy: str,
    num_cycles: int = 2000,
    num_axes: int = 6,
    period_us: float = 1000.0,
    control_window_us: float = 720.0,
    seed: int = 20261221,
    burst_enabled: bool = True,
    adversarial_pre_tick: bool = False,
    bus_off_cycles: tuple[int, int] | None = None,
    nrt_rate_us_per_ms: float = 280.0,
    nrt_burst_us: float = 520.0,
) -> dict[str, object]:
    """Run deterministic discrete-event CAN-FD arbitration and 6-axis torque-loop simulation."""
    if policy not in VALID_POLICIES:
        raise ValueError(f"Unknown policy {policy!r}; expected one of {VALID_POLICIES}")
    if num_cycles <= 0:
        raise ValueError("num_cycles must be positive")

    timing = CANFDTiming()
    slot_table = PhaseSlotTable(
        num_axes=num_axes,
        period_us=period_us,
        control_window_us=control_window_us,
        timing=timing,
    )
    use_token_bucket = policy in ("strict_priority_no_guard", "priority_ceiling_shaped")
    use_guard_band = policy == "priority_ceiling_shaped"
    allow_high_prio_diag = policy == "unshaped_canfd"

    # Keep token bucket below (1 - U_ctrl) headroom with safety cap so U_total <= 0.966
    # while leaving comfortable room for diagnostic bursts without starvation.
    shaper = TokenBucketShaper(total_rate_us_per_ms=nrt_rate_us_per_ms, total_burst_us=nrt_burst_us)

    # Pre-generate all periodic control frames and NRT frames.
    arrivals: list[tuple[float, int, FrameEvent]] = []
    seq = 0
    desired_torques: dict[tuple[int, int], float] = {}
    for c in range(num_cycles):
        base = c * period_us
        for s in slot_table.slots:
            seq += 1
            tau = 2.0 * math.sin(2.0 * math.pi * (0.5 + 0.15 * s.axis) * (c * period_us / 1_000_000.0) + 0.4 * s.axis)
            if s.kind == "cmd":
                desired_torques[(c, s.axis)] = tau
            rel = base + s.offset_us if use_guard_band else base
            ev = FrameEvent(
                can_id=s.can_id,
                seq=seq,
                release_us=rel,
                expected_start_us=base + s.offset_us,
                deadline_us=base + s.deadline_offset_us,
                airtime_us=s.airtime_us,
                payload_bytes=s.payload_bytes,
                frame_class="ctrl_cmd" if s.kind == "cmd" else "ctrl_fb",
                cycle=c,
                axis=s.axis,
                target_torque_nm=tau,
            )
            arrivals.append((rel, seq, ev))

    nrt_frames = _generate_nrt_traffic(
        num_cycles=num_cycles,
        period_us=period_us,
        timing=timing,
        seed=seed,
        burst_enabled=burst_enabled,
        adversarial_pre_tick=adversarial_pre_tick,
        allow_high_prio_diag=allow_high_prio_diag,
    )
    for ev in nrt_frames:
        arrivals.append((ev.release_us, ev.seq, ev))
    arrivals.sort(key=lambda item: (item[0], item[1]))

    # Discrete-event non-preemptive arbitration loop.
    ready_ctrl: list[FrameEvent] = []
    ready_nrt: list[FrameEvent] = []
    arr_idx = 0
    total_arrivals = len(arrivals)
    bus_free_us = 0.0
    delivered_cmd: set[tuple[int, int]] = set()
    ctrl_rts: list[float] = []
    ctrl_jitters: list[float] = []
    ctrl_missed = 0
    nrt_delivered = 0
    nrt_total = len(nrt_frames)
    nrt_blocked_ctrl_count = 0
    cycle_busy = [0.0] * num_cycles

    def _enqueue_up_to(t_us: float) -> None:
        nonlocal arr_idx
        while arr_idx < total_arrivals and arrivals[arr_idx][0] <= t_us + 1e-9:
            ev = arrivals[arr_idx][2]
            arr_idx += 1
            if ev.frame_class.startswith("ctrl_"):
                heapq.heappush(ready_ctrl, ev)
            else:
                heapq.heappush(ready_nrt, ev)

    def _is_bus_off(t_us: float) -> bool:
        if bus_off_cycles is None:
            return False
        c = int(math.floor(t_us / period_us))
        return bus_off_cycles[0] <= c < bus_off_cycles[1]

    def _pick_nrt(now_us: float) -> FrameEvent | None:
        deferred: list[FrameEvent] = []
        chosen: FrameEvent | None = None
        while ready_nrt:
            cand = heapq.heappop(ready_nrt)
            tier = "diagnostic" if cand.frame_class == "diagnostic" else "telemetry"
            if use_token_bucket and not shaper.can_consume(tier, cand.airtime_us, now_us):
                deferred.append(cand)
                continue
            if use_guard_band and not slot_table.admits_nrt_frame(now_us, cand.airtime_us):
                deferred.append(cand)
                continue
            chosen = cand
            break
        for d in deferred:
            heapq.heappush(ready_nrt, d)
        return chosen

    def _next_token_or_guard_wake(now_us: float) -> float:
        # Next cycle's post-control-window edge or slight token refill step.
        cycle = math.floor(now_us / period_us)
        cycle_start = cycle * period_us
        rel = now_us - cycle_start
        if use_guard_band and rel < slot_table.control_busy_us - 1e-9:
            return cycle_start + slot_table.control_busy_us
        if use_guard_band and ready_nrt:
            # Wait until next cycle's NRT window if no queued frame fits before next_start.
            return cycle_start + period_us + slot_table.control_busy_us
        return now_us + 25.0

    end_time_us = num_cycles * period_us + period_us
    while arr_idx < total_arrivals or ready_ctrl or ready_nrt:
        _enqueue_up_to(bus_free_us)

        if not ready_ctrl and not ready_nrt:
            if arr_idx < total_arrivals:
                bus_free_us = max(bus_free_us, arrivals[arr_idx][0])
                continue
            break

        # Non-preemptive CAN arbitration: lowest CAN ID among eligible ready frames wins.
        nrt_cand = _pick_nrt(bus_free_us)
        ctrl_cand = ready_ctrl[0] if ready_ctrl else None

        chosen: FrameEvent | None = None
        if ctrl_cand is not None and nrt_cand is not None:
            if nrt_cand.can_id < ctrl_cand.can_id:
                chosen = nrt_cand
            else:
                chosen = heapq.heappop(ready_ctrl)
                heapq.heappush(ready_nrt, nrt_cand)
        elif ctrl_cand is not None:
            chosen = heapq.heappop(ready_ctrl)
        elif nrt_cand is not None:
            chosen = nrt_cand
        else:
            # Only blocked NRT frames remain; advance to next arrival or wake boundary.
            next_wake = _next_token_or_guard_wake(bus_free_us)
            if arr_idx < total_arrivals:
                next_wake = min(next_wake, arrivals[arr_idx][0])
            if next_wake <= bus_free_us + 1e-9:
                next_wake = bus_free_us + 1.0
            if next_wake > end_time_us + 50_000.0:
                break
            bus_free_us = next_wake
            continue

        start_us = max(bus_free_us, chosen.release_us)
        finish_us = start_us + chosen.airtime_us
        if not chosen.frame_class.startswith("ctrl_"):
            if use_token_bucket:
                tier = "diagnostic" if chosen.frame_class == "diagnostic" else "telemetry"
                shaper.consume(tier, chosen.airtime_us, start_us)
            # Check whether this non-preemptive NRT frame overlaps any control cycle release.
            c_finish = int(math.floor((finish_us - 1e-9) / period_us))
            c_start = int(math.floor(start_us / period_us))
            if c_finish > c_start:
                nrt_blocked_ctrl_count += 1
            nrt_delivered += 1
        else:
            bus_off = _is_bus_off(start_us)
            rt_us = finish_us - chosen.expected_start_us
            jitter_us = abs(start_us - chosen.expected_start_us)
            ctrl_rts.append(rt_us)
            ctrl_jitters.append(jitter_us)
            missed = bus_off or (finish_us > chosen.deadline_us + 1e-9)
            if missed:
                ctrl_missed += 1
            elif chosen.frame_class == "ctrl_cmd":
                delivered_cmd.add((chosen.cycle, chosen.axis))

        # Accumulate per-cycle bus occupancy accurately across cycle boundaries.
        t_cur = start_us
        while t_cur < finish_us - 1e-9:
            ci = int(math.floor(t_cur / period_us))
            c_end = (ci + 1) * period_us
            seg = min(finish_us, c_end) - t_cur
            if 0 <= ci < num_cycles:
                cycle_busy[ci] += seg
            t_cur += seg

        bus_free_us = finish_us

    # Closed-loop 6-axis actuator + watchdog torque-RMSE evaluation.
    watchdogs = [WatchdogController(hold_decay=0.70, max_consecutive_misses=2) for _ in range(num_axes)]
    actuators = [AxisActuator() for _ in range(num_axes)]
    sq_err_sum = 0.0
    dt_s = period_us / 1_000_000.0
    final_states: list[str] = []
    for c in range(num_cycles):
        in_fault = bus_off_cycles is not None and (bus_off_cycles[0] <= c < bus_off_cycles[1])
        for a in range(num_axes):
            target = desired_torques[(c, a)]
            on_time = (c, a) in delivered_cmd
            applied = watchdogs[a].step(target, delivered_on_time=on_time, bus_off_fault=in_fault)
            actuators[a].step(applied, dt_s)
            err = applied - target
            sq_err_sum += err * err
    final_states = [w.state.value for w in watchdogs]
    watchdog_trips = sum(w.trips for w in watchdogs)
    torque_rmse = math.sqrt(sq_err_sum / (num_cycles * num_axes))

    ctrl_rts.sort()
    ctrl_jitters.sort()
    peak_util_pct = (max(cycle_busy) / period_us) * 100.0 if cycle_busy else 0.0
    avg_util_pct = (sum(cycle_busy) / (num_cycles * period_us)) * 100.0 if cycle_busy else 0.0

    return {
        "policy": policy,
        "num_cycles": num_cycles,
        "num_axes": num_axes,
        "ctrl_frames": num_cycles * num_axes * 2,
        "missed_deadlines": ctrl_missed,
        "max_wcrt_us": round(ctrl_rts[-1], 2) if ctrl_rts else 0.0,
        "p99_rt_us": round(_percentile(ctrl_rts, 0.99), 2),
        "peak_jitter_us": round(ctrl_jitters[-1], 2) if ctrl_jitters else 0.0,
        "nrt_total": nrt_total,
        "nrt_delivered": nrt_delivered,
        "nrt_blocking_events": nrt_blocked_ctrl_count,
        "peak_bus_util_pct": round(peak_util_pct, 2),
        "avg_bus_util_pct": round(avg_util_pct, 2),
        "torque_rmse_nm": round(torque_rmse, 4),
        "watchdog_trips": watchdog_trips,
        "final_watchdog_states": final_states,
        "watchdogs": watchdogs,
    }
