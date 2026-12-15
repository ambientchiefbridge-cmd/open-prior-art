# Copyright 2026 Open Prior Art Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""Energy-neutral supercapacitor duty-cycle scheduler with predictive
harvest-floor guarding and dynamic atomic non-volatile checkpoint sizing."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
import random
from typing import List, Optional, Tuple


@dataclass(frozen=True)
class SupercapConfig:
    """Physical parameters for the supercapacitor, DC-DC rail, radio, and FRAM."""

    capacitance_f: float = 0.047
    v_max: float = 3.30
    v_brownout: float = 1.80
    v_boot: float = 2.35
    r_esr_ohm: float = 1.20
    i_leak_at_vmax_a: float = 1.5e-5
    v_rail: float = 1.80
    eta_min: float = 0.80
    eta_max: float = 0.88
    e_boot_j: float = 0.0030

    # Sense task profile (1 sensor sample into volatile SRAM)
    t_sense_s: float = 0.14
    p_sense_rail_w: float = 0.022
    bytes_per_sample: int = 96
    max_sram_samples: int = 8

    # Radio TX burst profile (coalesces up to batch_max_samples per frame)
    t_tx_s: float = 0.24
    p_tx_rail_w: float = 0.098
    batch_max_samples: int = 3
    p_tx_per_sample_j: float = 0.0012

    # Atomic dual-buffered FRAM checkpoint profile
    t_ckpt_base_s: float = 0.012
    t_ckpt_per_byte_s: float = 3.5e-5
    i_ckpt_peak_a: float = 0.024
    e_ckpt_header_j: float = 0.00028
    e_ckpt_per_byte_j: float = 4.2e-6
    e_ckpt_crc_j: float = 0.00012

    # Standby / SRAM-retention vs deep FRAM-backed power-off rail draw
    p_retention_rail_w: float = 0.00032
    p_off_rail_w: float = 1.8e-5


@dataclass
class SimulationMetrics:
    """Measured execution, yield, reliability, and energy-balance metrics."""

    scheduler_name: str
    scenario_name: str
    total_time_s: float
    completed_packets: int
    delivered_samples: int
    failed_transmissions: int
    uncheckpointed_brownouts: int
    power_off_sleeps: int
    atomic_checkpoints: int
    lost_samples: int
    min_terminal_voltage_v: float
    min_oc_voltage_v: float
    harvest_gross_mj: float
    harvest_curtailed_mj: float
    harvest_utilization_pct: float
    energy_balance_residual_mj: float


class SupercapPlant:
    """Nonlinear supercapacitor charge-balance simulator with quadratic ESR droop.

    At each sub-step, net terminal power satisfies:
        P_net = (V_oc - I_cap * R_esr) * I_cap
    giving exact Joule balance:
        dE_int/dt = P_harv_eff - P_term - I_cap^2 * R_esr - V_oc * I_leak
    """

    def __init__(self, cfg: SupercapConfig, v_init: float = 2.65) -> None:
        self.cfg = cfg
        self.e_max = 0.5 * cfg.capacitance_f * (cfg.v_max ** 2)
        self.e_int = min(self.e_max, 0.5 * cfg.capacitance_f * (v_init ** 2))
        self.e_init = self.e_int

        # Node memory and power-state registers
        self.powered = v_init >= cfg.v_boot
        self.dirty_bytes = 0
        self.dirty_samples = 0
        self.nvm_samples = 0
        self.nvm_bytes = 0

        # Cumulative conservation counters (Joules)
        self.e_harv_gross = 0.0
        self.e_curtailed = 0.0
        self.e_term_consumed = 0.0
        self.e_esr_loss = 0.0
        self.e_leak_loss = 0.0

        # Operational outcome counters
        self.completed_packets = 0
        self.delivered_samples = 0
        self.failed_transmissions = 0
        self.uncheckpointed_brownouts = 0
        self.power_off_sleeps = 0
        self.atomic_checkpoints = 0
        self.lost_samples = 0
        self.min_v_term = v_init
        self.min_v_oc = v_init
        self.tick_elapsed_s = 0.0

    @property
    def v_oc(self) -> float:
        return math.sqrt(max(0.0, 2.0 * self.e_int / self.cfg.capacitance_f))

    def begin_tick(self) -> None:
        self.tick_elapsed_s = 0.0

    def eta_reg(self, v_oc: Optional[float] = None) -> float:
        v = self.v_oc if v_oc is None else v_oc
        frac = max(0.0, min(1.0, (v - self.cfg.v_brownout) / (self.cfg.v_max - self.cfg.v_brownout)))
        return self.cfg.eta_min + (self.cfg.eta_max - self.cfg.eta_min) * frac

    def _solve_esr_current(self, v_oc: float, p_net_term: float) -> Tuple[bool, float, float]:
        """Solve R_esr * I_cap^2 - V_oc * I_cap + P_net_term = 0."""
        disc = v_oc * v_oc - 4.0 * self.cfg.r_esr_ohm * p_net_term
        if disc < 0.0:
            i_max = v_oc / (2.0 * self.cfg.r_esr_ohm)
            return False, i_max, max(0.0, v_oc - i_max * self.cfg.r_esr_ohm)
        i_cap = (v_oc - math.sqrt(disc)) / (2.0 * self.cfg.r_esr_ohm)
        v_term = v_oc - i_cap * self.cfg.r_esr_ohm
        return True, i_cap, v_term

    def _step_subinterval(self, dt_s: float, p_harv_w: float, p_rail_w: float, active_task: str) -> bool:
        """Advance plant by dt_s. Returns False if brownout occurred during step."""
        self.tick_elapsed_s += dt_s
        v_oc = self.v_oc
        eta = self.eta_reg(v_oc)
        p_term_load = p_rail_w / eta
        p_leak = v_oc * self.cfg.i_leak_at_vmax_a * (v_oc / self.cfg.v_max)

        p_net = p_term_load - p_harv_w
        ok_quad, i_cap, v_term = self._solve_esr_current(v_oc, p_net)
        p_esr = (i_cap ** 2) * self.cfg.r_esr_ohm

        self.min_v_term = min(self.min_v_term, v_term)
        self.min_v_oc = min(self.min_v_oc, v_oc)

        e_harv_step = max(0.0, p_harv_w) * dt_s
        e_term_step = p_term_load * dt_s
        e_esr_step = p_esr * dt_s
        e_leak_step = p_leak * dt_s

        self.e_harv_gross += e_harv_step
        self.e_term_consumed += e_term_step
        self.e_esr_loss += e_esr_step
        self.e_leak_loss += e_leak_step

        e_next = self.e_int + (e_harv_step - e_term_step - e_esr_step - e_leak_step)
        if e_next > self.e_max:
            self.e_curtailed += e_next - self.e_max
            self.e_int = self.e_max
        elif e_next < 0.0:
            shortfall = -e_next
            self.e_term_consumed = max(0.0, self.e_term_consumed - shortfall)
            self.e_int = 0.0
            ok_quad = False
        else:
            self.e_int = e_next

        v_oc_after = self.v_oc
        self.min_v_oc = min(self.min_v_oc, v_oc_after)

        brownout = (not ok_quad) or (v_term < self.cfg.v_brownout) or (v_oc_after < self.cfg.v_brownout)
        if brownout:
            if self.powered and (active_task != "sleep" or self.dirty_bytes > 0):
                self.uncheckpointed_brownouts += 1
                self.lost_samples += self.dirty_samples
                if active_task == "tx":
                    self.failed_transmissions += 1
            self.dirty_bytes = 0
            self.dirty_samples = 0
            self.powered = False
            return False
        return True

    def run_interval(self, duration_s: float, p_harv_w: float, p_rail_w: float, active_task: str, max_dt_s: float = 0.02) -> bool:
        """Simulate a continuous interval in deterministic sub-steps."""
        if duration_s <= 1e-12:
            return True
        n_steps = max(1, int(math.ceil(duration_s / max_dt_s)))
        dt = duration_s / n_steps
        for _ in range(n_steps):
            ok = self._step_subinterval(dt, p_harv_w, p_rail_w, active_task)
            if not ok and active_task != "sleep":
                return False
        return True

    def finish_tick_idle(self, dt_total_s: float, p_harv_w: float) -> None:
        """Advance remainder of current tick in either SRAM retention or deep power-off."""
        rem = max(0.0, dt_total_s - self.tick_elapsed_s)
        if rem <= 1e-12:
            return
        # If powered, node pays SRAM retention draw; if powered off, ultra-low comparator draw.
        if self.powered:
            self.run_interval(rem, p_harv_w, self.cfg.p_retention_rail_w, active_task="sleep")
        else:
            self.run_interval(rem, p_harv_w, self.cfg.p_off_rail_w, active_task="sleep")

    def try_wakeup(self, p_harv_w: float) -> bool:
        """Attempt cold boot from dormant state when V_oc >= V_boot."""
        if self.powered:
            return True
        if self.v_oc < self.cfg.v_boot:
            return False
        boot_dt = 0.02
        p_boot_rail = self.cfg.e_boot_j * self.eta_reg(self.v_oc) / boot_dt
        ok = self.run_interval(boot_dt, p_harv_w, p_boot_rail, active_task="boot")
        if ok:
            self.powered = True
        return ok

    def execute_sense(self, p_harv_w: float) -> bool:
        """Acquire one sensor sample into volatile SRAM."""
        if not self.powered:
            return False
        ok = self.run_interval(self.cfg.t_sense_s, p_harv_w, self.cfg.p_sense_rail_w, active_task="sense")
        if ok and (self.dirty_samples + self.nvm_samples) < self.cfg.max_sram_samples:
            self.dirty_samples += 1
            self.dirty_bytes += self.cfg.bytes_per_sample
        return ok

    def execute_checkpoint(self, p_harv_w: float, forced_bytes: Optional[int] = None) -> bool:
        """Commit buffered volatile SRAM bytes atomically into dual-bank FRAM."""
        if not self.powered:
            return False
        n_bytes = self.dirty_bytes if forced_bytes is None else max(0, forced_bytes)
        if n_bytes == 0:
            return True
        t_ckpt = self.cfg.t_ckpt_base_s + n_bytes * self.cfg.t_ckpt_per_byte_s
        e_rail = self.cfg.e_ckpt_header_j + n_bytes * self.cfg.e_ckpt_per_byte_j + self.cfg.e_ckpt_crc_j
        p_rail = e_rail / t_ckpt
        ok = self.run_interval(t_ckpt, p_harv_w, p_rail, active_task="checkpoint")
        if ok:
            self.nvm_samples += self.dirty_samples
            self.nvm_bytes += self.dirty_bytes
            self.dirty_samples = 0
            self.dirty_bytes = 0
            self.atomic_checkpoints += 1
        return ok

    def execute_tx(self, p_harv_w: float, require_payload: int = 1) -> bool:
        """Transmit up to batch_max_samples queued/dirty samples in a radio frame."""
        if not self.powered:
            return False
        available = self.dirty_samples + self.nvm_samples
        if available < require_payload:
            return False
        tx_samples = min(self.cfg.batch_max_samples, available)
        p_rail = self.cfg.p_tx_rail_w + (tx_samples * self.cfg.p_tx_per_sample_j) / self.cfg.t_tx_s
        ok = self.run_interval(self.cfg.t_tx_s, p_harv_w, p_rail, active_task="tx")
        if ok:
            from_nvm = min(self.nvm_samples, tx_samples)
            self.nvm_samples -= from_nvm
            self.nvm_bytes = self.nvm_samples * self.cfg.bytes_per_sample
            from_dirty = tx_samples - from_nvm
            self.dirty_samples -= from_dirty
            self.dirty_bytes = self.dirty_samples * self.cfg.bytes_per_sample
            self.completed_packets += 1
            self.delivered_samples += tx_samples
        return ok

    def enter_controlled_sleep(self) -> None:
        """Cleanly enter zero-SRAM deep retention after atomic checkpoint."""
        if self.powered and self.dirty_bytes == 0:
            self.powered = False
            self.power_off_sleeps += 1

    def energy_balance_residual_mj(self) -> float:
        """Return Joule conservation residual (should stay near 0.0 mJ)."""
        lhs = self.e_harv_gross - self.e_curtailed - self.e_term_consumed - self.e_esr_loss - self.e_leak_loss
        rhs = self.e_int - self.e_init
        return (lhs - rhs) * 1000.0


class HarvestFloorGuard:
    """Rolling lower-tail quantile + negative-slew harvest-floor estimator."""

    def __init__(
        self,
        window_size: int = 18,
        quantile: float = 0.15,
        slew_gain: float = 0.85,
        ewma_alpha: float = 0.45,
    ) -> None:
        self.window: deque[float] = deque(maxlen=window_size)
        self.quantile = quantile
        self.slew_gain = slew_gain
        self.ewma_alpha = ewma_alpha
        self._p_ewma: Optional[float] = None
        self._p_prev: Optional[float] = None

    def update(self, p_harv_w: float) -> float:
        p = max(0.0, p_harv_w)
        self.window.append(p)
        if self._p_ewma is None:
            self._p_ewma = p
            self._p_prev = p
            dp_neg = 0.0
        else:
            prev_ewma = self._p_ewma
            self._p_ewma = self.ewma_alpha * p + (1.0 - self.ewma_alpha) * prev_ewma
            dp_neg = max(0.0, prev_ewma - self._p_ewma) + 0.5 * max(0.0, (self._p_prev or p) - p)
            self._p_prev = p

        sorted_w = sorted(self.window)
        idx = max(0, min(len(sorted_w) - 1, int(math.floor(self.quantile * (len(sorted_w) - 1)))))
        p_q = sorted_w[idx]

        floor_w = min(p_q, 0.90 * p) - self.slew_gain * dp_neg
        return max(0.0, floor_w)


class AtomicCheckpointSizer:
    """Dynamic dirty-payload checkpoint energy and ESR droop gate calculator."""

    def __init__(self, cfg: SupercapConfig, v_droop_margin: float = 0.06) -> None:
        self.cfg = cfg
        self.v_droop_margin = v_droop_margin

    def checkpoint_energy_j(self, dirty_bytes: int, v_oc: float) -> float:
        if dirty_bytes <= 0:
            return 0.0
        frac = max(0.0, min(1.0, (v_oc - self.cfg.v_brownout) / (self.cfg.v_max - self.cfg.v_brownout)))
        eta = self.cfg.eta_min + (self.cfg.eta_max - self.cfg.eta_min) * frac
        e_rail = self.cfg.e_ckpt_header_j + dirty_bytes * self.cfg.e_ckpt_per_byte_j + self.cfg.e_ckpt_crc_j
        return (e_rail / eta) * 1.08

    def esr_floor_energy_j(self, i_peak_cap_a: float) -> float:
        v_req = self.cfg.v_brownout + max(0.0, i_peak_cap_a) * self.cfg.r_esr_ohm + self.v_droop_margin
        return 0.5 * self.cfg.capacitance_f * (v_req ** 2)

    def predict_terminal_voltage(self, v_oc: float, p_rail_w: float, p_harv_floor_w: float) -> Tuple[bool, float, float]:
        """Compute worst-case terminal voltage and cap current for task at P_floor."""
        frac = max(0.0, min(1.0, (v_oc - self.cfg.v_brownout) / (self.cfg.v_max - self.cfg.v_brownout)))
        eta = self.cfg.eta_min + (self.cfg.eta_max - self.cfg.eta_min) * frac
        p_net = (p_rail_w / eta) - p_harv_floor_w
        disc = v_oc * v_oc - 4.0 * self.cfg.r_esr_ohm * p_net
        if disc < 0.0:
            return False, v_oc / (2.0 * self.cfg.r_esr_ohm), 0.0
        i_cap = (v_oc - math.sqrt(disc)) / (2.0 * self.cfg.r_esr_ohm)
        v_term = v_oc - i_cap * self.cfg.r_esr_ohm
        return v_term >= (self.cfg.v_brownout + self.v_droop_margin), i_cap, v_term


class PredictiveHarvestFloorScheduler:
    """Proposed energy-neutral scheduler combining harvest-floor guarding,
    ESR-droop admission checks, and dirty-byte-proportional atomic commits."""

    name = "proposed_harvest_floor_atomic_ckpt"

    def __init__(self, cfg: SupercapConfig) -> None:
        self.cfg = cfg
        self.guard = HarvestFloorGuard()
        self.sizer = AtomicCheckpointSizer(cfg, v_droop_margin=0.06)
        self.p_floor_w = 0.0
        self.ticks_since_sense = 999
        self.ticks_since_tx = 999
        self.low_floor_streak = 0

    def _task_energy_worst_j(self, plant: SupercapPlant, t_s: float, p_rail_w: float) -> float:
        eta = plant.eta_reg()
        e_term = (p_rail_w / eta) * t_s
        p_net = (p_rail_w / eta) - self.p_floor_w
        v_oc = max(self.cfg.v_brownout, plant.v_oc)
        disc = max(0.0, v_oc * v_oc - 4.0 * self.cfg.r_esr_ohm * p_net)
        i_cap = (v_oc - math.sqrt(disc)) / (2.0 * self.cfg.r_esr_ohm)
        e_esr_worst = (i_cap ** 2) * self.cfg.r_esr_ohm * t_s * 1.25
        return (e_term * 1.05) + e_esr_worst - (self.p_floor_w * t_s)

    def _can_admit(self, plant: SupercapPlant, t_s: float, p_rail_w: float, dirty_after_bytes: int) -> bool:
        if not plant.powered:
            return False
        v_oc = plant.v_oc
        ok_vt, i_cap_task, _ = self.sizer.predict_terminal_voltage(v_oc, p_rail_w, self.p_floor_w)
        if not ok_vt:
            return False
        ok_vckpt, i_cap_ckpt, _ = self.sizer.predict_terminal_voltage(
            v_oc,
            (self.cfg.e_ckpt_header_j + dirty_after_bytes * self.cfg.e_ckpt_per_byte_j) / self.cfg.t_ckpt_base_s,
            self.p_floor_w,
        )
        if not ok_vckpt:
            return False

        e_task_net = self._task_energy_worst_j(plant, t_s, p_rail_w)
        e_floor = self.sizer.esr_floor_energy_j(max(i_cap_task, i_cap_ckpt, self.cfg.i_ckpt_peak_a))
        e_ckpt = self.sizer.checkpoint_energy_j(dirty_after_bytes, v_oc)
        e_cushion = 0.0040
        return (plant.e_int - e_task_net) >= (e_floor + e_ckpt + e_cushion)

    def _needs_preemptive_checkpoint(self, plant: SupercapPlant) -> bool:
        if not plant.powered:
            return False
        v_oc = plant.v_oc
        e_floor = self.sizer.esr_floor_energy_j(self.cfg.i_ckpt_peak_a)
        e_ckpt = self.sizer.checkpoint_energy_j(plant.dirty_bytes, v_oc)
        # Retention cushion accounts for upcoming eclipse hold while powered
        retention_cushion = 0.012 if self.low_floor_streak >= 3 else 0.005
        if plant.dirty_bytes > 0:
            if plant.e_int <= (e_floor + e_ckpt + retention_cushion):
                return True
            if self.low_floor_streak >= 4 and v_oc < 2.45:
                return True
        return False

    def step(self, plant: SupercapPlant, dt_s: float, p_harv_w: float) -> None:
        plant.begin_tick()
        self.p_floor_w = self.guard.update(p_harv_w)
        self.low_floor_streak = self.low_floor_streak + 1 if self.p_floor_w < 0.0012 else 0
        self.ticks_since_sense += 1
        self.ticks_since_tx += 1

        if not plant.powered:
            if not plant.try_wakeup(p_harv_w):
                plant.finish_tick_idle(dt_s, p_harv_w)
                return

        # 1. Preemptive atomic checkpoint and clean sleep if cliff/reserve requires
        if self._needs_preemptive_checkpoint(plant):
            if plant.execute_checkpoint(p_harv_w):
                plant.enter_controlled_sleep()
            plant.finish_tick_idle(dt_s, p_harv_w)
            return

        # Also power off cleanly with empty SRAM when floor has collapsed and cap is low
        if self.low_floor_streak >= 6 and plant.dirty_bytes == 0 and plant.v_oc < 2.25:
            plant.enter_controlled_sleep()
            plant.finish_tick_idle(dt_s, p_harv_w)
            return

        # 2. Opportunistic batching / TX cadence
        available = plant.dirty_samples + plant.nvm_samples
        high_surplus = plant.v_oc >= 2.85 or self.p_floor_w >= 0.010
        target_sense_period = 1 if high_surplus else 2
        tx_batch_trigger = 1 if plant.v_oc >= 2.95 else (2 if available < self.cfg.batch_max_samples else self.cfg.batch_max_samples)

        can_buffer = available < self.cfg.max_sram_samples
        if can_buffer and self.ticks_since_sense >= target_sense_period:
            after_bytes = plant.dirty_bytes + self.cfg.bytes_per_sample
            if self._can_admit(plant, self.cfg.t_sense_s, self.cfg.p_sense_rail_w, after_bytes):
                if plant.execute_sense(p_harv_w):
                    self.ticks_since_sense = 0
                else:
                    plant.finish_tick_idle(dt_s, p_harv_w)
                    return

        # 3. Evaluate radio TX burst using updated energy & harvest floor
        available = plant.dirty_samples + plant.nvm_samples
        need_drain = plant.v_oc >= 3.05 and available >= 1
        should_try_tx = (available >= tx_batch_trigger) or need_drain or (available >= 1 and self.ticks_since_tx >= 4)

        if should_try_tx and (dt_s - plant.tick_elapsed_s) >= self.cfg.t_tx_s + 0.02:
            tx_n = min(self.cfg.batch_max_samples, available)
            served_from_dirty = max(0, tx_n - plant.nvm_samples)
            dirty_after_tx = max(0, plant.dirty_samples - served_from_dirty) * self.cfg.bytes_per_sample
            p_tx_rail = self.cfg.p_tx_rail_w + (tx_n * self.cfg.p_tx_per_sample_j) / self.cfg.t_tx_s
            if self._can_admit(plant, self.cfg.t_tx_s, p_tx_rail, dirty_after_tx):
                if plant.execute_tx(p_harv_w, require_payload=1):
                    self.ticks_since_tx = 0
                else:
                    plant.finish_tick_idle(dt_s, p_harv_w)
                    return

        # 4. Post-burst preemptive checkpoint check before dark interval
        if self._needs_preemptive_checkpoint(plant):
            t_ckpt = self.cfg.t_ckpt_base_s + plant.dirty_bytes * self.cfg.t_ckpt_per_byte_s
            if (dt_s - plant.tick_elapsed_s) >= t_ckpt:
                if plant.execute_checkpoint(p_harv_w):
                    plant.enter_controlled_sleep()

        plant.finish_tick_idle(dt_s, p_harv_w)


class FixedDutyCycleScheduler:
    """Baseline fixed-period sense+TX scheduler without harvest-floor or dynamic checkpointing."""

    name = "fixed_duty_cycle"

    def __init__(self, cfg: SupercapConfig, period_s: int = 8) -> None:
        self.cfg = cfg
        self.period_s = period_s
        self.tick = 0

    def step(self, plant: SupercapPlant, dt_s: float, p_harv_w: float) -> None:
        plant.begin_tick()
        self.tick += 1
        if not plant.powered:
            if not plant.try_wakeup(p_harv_w):
                plant.finish_tick_idle(dt_s, p_harv_w)
                return

        if self.tick % self.period_s == 0:
            if plant.execute_sense(p_harv_w):
                plant.execute_tx(p_harv_w, require_payload=1)

        plant.finish_tick_idle(dt_s, p_harv_w)


class ReactiveThresholdScheduler:
    """Baseline comparator scheduler using static V_on/V_ckpt and worst-case RAM flush."""

    name = "reactive_voltage_threshold"

    def __init__(self, cfg: SupercapConfig, v_on: float = 2.15, v_tx: float = 2.22, v_ckpt: float = 1.92) -> None:
        self.cfg = cfg
        self.v_on = v_on
        self.v_tx = v_tx
        self.v_ckpt = v_ckpt
        self.tick = 0

    def step(self, plant: SupercapPlant, dt_s: float, p_harv_w: float) -> None:
        plant.begin_tick()
        self.tick += 1
        if not plant.powered:
            if not plant.try_wakeup(p_harv_w):
                plant.finish_tick_idle(dt_s, p_harv_w)
                return

        # Static reactive checkpoint triggered only when V_oc drops past fixed threshold
        if plant.v_oc <= self.v_ckpt and plant.dirty_bytes > 0:
            plant.execute_checkpoint(p_harv_w, forced_bytes=self.cfg.max_sram_samples * self.cfg.bytes_per_sample)
            plant.enter_controlled_sleep()
            plant.finish_tick_idle(dt_s, p_harv_w)
            return

        if plant.v_oc >= self.v_on and (plant.dirty_samples + plant.nvm_samples) < self.cfg.max_sram_samples and (self.tick % 2 == 0):
            if not plant.execute_sense(p_harv_w):
                plant.finish_tick_idle(dt_s, p_harv_w)
                return

        if plant.v_oc >= self.v_tx and (plant.dirty_samples + plant.nvm_samples) >= 2:
            plant.execute_tx(p_harv_w, require_payload=1)

        plant.finish_tick_idle(dt_s, p_harv_w)


def generate_harvest_trace(scenario: str, duration_s: int = 1200, seed: int = 20261215) -> List[float]:
    """Generate deterministic ambient harvesting power traces in Watts."""
    rng = random.Random(seed)
    trace: List[float] = []
    for t in range(duration_s):
        if scenario == "solar_cloud_cliff":
            base = 0.014 + 0.008 * math.sin(2.0 * math.pi * t / 300.0)
            if (140 <= t < 230) or (480 <= t < 575) or (820 <= t < 915):
                p = 0.0002 + rng.uniform(0.0, 0.0002)
            else:
                p = max(0.001, base + rng.gauss(0.0, 0.0012))
        elif scenario == "vibration_bursty":
            cycle = t % 140
            if cycle < 42:
                p = max(0.0, 0.018 + 0.006 * math.sin(0.5 * t) + rng.gauss(0.0, 0.0025))
            elif cycle < 65:
                p = max(0.0, 0.002 + rng.uniform(0.0, 0.0015))
            else:
                p = rng.uniform(0.0, 0.00015)
        elif scenario == "deep_eclipse_mixed":
            if (180 <= t < 280) or (590 <= t < 700) or (920 <= t < 1020):
                p = 0.0
            else:
                envelope = 0.010 + 0.012 * max(0.0, math.sin(2.0 * math.pi * t / 240.0))
                p = max(0.0008, envelope + rng.gauss(0.0, 0.0015))
        else:
            raise ValueError(f"Unknown scenario: {scenario}")
        trace.append(p)
    return trace


def run_simulation(
    scheduler,
    trace_w: List[float],
    scenario_name: str,
    cfg: Optional[SupercapConfig] = None,
    dt_s: float = 1.0,
    v_init: float = 2.65,
) -> SimulationMetrics:
    """Execute full charge-balance simulation and return measured metrics."""
    config = cfg or SupercapConfig()
    plant = SupercapPlant(config, v_init=v_init)
    for p_harv_w in trace_w:
        scheduler.step(plant, dt_s, p_harv_w)

    gross_mj = plant.e_harv_gross * 1000.0
    curtailed_mj = plant.e_curtailed * 1000.0
    utilized_mj = max(0.0, gross_mj - curtailed_mj)
    util_pct = (100.0 * utilized_mj / gross_mj) if gross_mj > 1e-12 else 0.0

    return SimulationMetrics(
        scheduler_name=scheduler.name,
        scenario_name=scenario_name,
        total_time_s=len(trace_w) * dt_s,
        completed_packets=plant.completed_packets,
        delivered_samples=plant.delivered_samples,
        failed_transmissions=plant.failed_transmissions,
        uncheckpointed_brownouts=plant.uncheckpointed_brownouts,
        power_off_sleeps=plant.power_off_sleeps,
        atomic_checkpoints=plant.atomic_checkpoints,
        lost_samples=plant.lost_samples,
        min_terminal_voltage_v=round(plant.min_v_term, 4),
        min_oc_voltage_v=round(plant.min_v_oc, 4),
        harvest_gross_mj=round(gross_mj, 3),
        harvest_curtailed_mj=round(curtailed_mj, 3),
        harvest_utilization_pct=round(util_pct, 2),
        energy_balance_residual_mj=round(plant.energy_balance_residual_mj(), 8),
    )
