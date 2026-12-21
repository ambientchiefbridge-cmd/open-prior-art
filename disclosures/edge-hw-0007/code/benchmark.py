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
"""Reproducible benchmark for deterministic CAN-FD motor-control scheduling."""
from __future__ import annotations

from canfd_scheduler import (
    CANFDTiming,
    PhaseSlotTable,
    VALID_POLICIES,
    compute_wcrt_bounds,
    frame_airtime_us,
    run_canfd_simulation,
)


def main() -> None:
    timing = CANFDTiming()
    table = PhaseSlotTable(num_axes=6, period_us=1000.0, control_window_us=720.0, timing=timing)
    bounds = compute_wcrt_bounds(table, max_nrt_bytes=64)

    print("=== CAN-FD Analytical Timing & RTA Bounds ===")
    print(f"Nominal / Data Rate: {timing.nominal_bps / 1e6:.1f} Mbps / {timing.data_bps / 1e6:.1f} Mbps")
    print(f"8B Ctrl Airtime (worst-case stuffed): {frame_airtime_us(8, timing, True):.2f} us")
    print(f"32B Telemetry Airtime: {frame_airtime_us(32, timing, True):.2f} us")
    print(f"64B Diagnostic Airtime: {frame_airtime_us(64, timing, True):.2f} us")
    print(f"Control Window Busy (6 axes x 2 frames): {bounds['control_busy_us']:.2f} us / {bounds['control_window_us']:.2f} us")
    print(f"Unshaped Blocking Burst WCRT Bound: {bounds['unshaped_blocking_burst_wcrt_us']:.2f} us")
    print(f"Priority-Ceiling Burst WCRT Bound: {bounds['shaped_burst_wcrt_us']:.2f} us")
    print(f"Priority-Ceiling Per-Slot WCRT Bound: {bounds['shaped_per_slot_wcrt_us']:.2f} us")
    print()

    print("=== Bursty Diagnostic/Telemetry Benchmark (2,000 cycles, 6 axes, seed=20261221) ===")
    header = (
        "| Policy | Ctrl Frames | Missed | Max WCRT (us) | p99 RT (us) | Peak Jitter (us) "
        "| NRT Delivered | NRT Blocks | Peak Util (%) | Torque RMSE (Nm) | Trips |"
    )
    sep = "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    print(header)
    print(sep)
    for policy in VALID_POLICIES:
        r = run_canfd_simulation(policy=policy, num_cycles=2000, seed=20261221)
        print(
            f"| `{r['policy']}` | {r['ctrl_frames']} | {r['missed_deadlines']} "
            f"| {r['max_wcrt_us']:.2f} | {r['p99_rt_us']:.2f} | {r['peak_jitter_us']:.2f} "
            f"| {r['nrt_delivered']}/{r['nrt_total']} | {r['nrt_blocking_events']} "
            f"| {r['peak_bus_util_pct']:.2f}% | {r['torque_rmse_nm']:.4f} | {r['watchdog_trips']} |"
        )
    print()

    print("=== Adversarial Pre-Tick 64B Blocking Stress (500 cycles) ===")
    print(header)
    print(sep)
    for policy in ("strict_priority_no_guard", "priority_ceiling_shaped"):
        r = run_canfd_simulation(
            policy=policy,
            num_cycles=500,
            seed=20261221,
            adversarial_pre_tick=True,
        )
        print(
            f"| `{r['policy']}` | {r['ctrl_frames']} | {r['missed_deadlines']} "
            f"| {r['max_wcrt_us']:.2f} | {r['p99_rt_us']:.2f} | {r['peak_jitter_us']:.2f} "
            f"| {r['nrt_delivered']}/{r['nrt_total']} | {r['nrt_blocking_events']} "
            f"| {r['peak_bus_util_pct']:.2f}% | {r['torque_rmse_nm']:.4f} | {r['watchdog_trips']} |"
        )
    print()

    print("=== Bus-Off Fault Injection (500 cycles, fault cycles [200, 260)) ===")
    rf = run_canfd_simulation(
        policy="priority_ceiling_shaped",
        num_cycles=500,
        seed=20261221,
        bus_off_cycles=(200, 260),
    )
    print(f"Watchdog trips: {rf['watchdog_trips']}")
    print(f"Final states (before recovery): {rf['final_watchdog_states']}")
    print(f"Missed deadlines during injected fault: {rf['missed_deadlines']}")


if __name__ == "__main__":
    main()
