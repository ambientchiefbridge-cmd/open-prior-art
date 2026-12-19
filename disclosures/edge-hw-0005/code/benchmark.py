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
"""Reproducible benchmark for edge-hw-0005 sensorless PMSM/BLDC observers.

Evaluates SignumSMO vs AdaptiveSigmoidSMO across a 1.2-second (24,000-step,
20 kHz) 4-phase robotics actuator trajectory including a low-speed load step
and a 200 ms hard mechanical jam stall with recovery, plus a sigmoid boundary
layer width sweep.
"""
from __future__ import annotations

import math
import time

from pmsm_smo import run_closed_loop_scenario


def main() -> None:
    print("Four-phase 1.2 s sensorless FOC benchmark (24,000 steps @ 20 kHz, noise=0.02 A):")
    for kind in ("signum_smo", "adaptive_sigmoid_smo"):
        t0 = time.perf_counter()
        m = run_closed_loop_scenario(kind, include_stall=True)
        ms = (time.perf_counter() - t0) * 1000.0
        print(
            f"  {kind:21s} | mid_RMSE={m.mid_speed_rmse_deg:6.2f} deg | "
            f"low_RMSE={m.low_speed_rmse_deg:6.2f} deg | chat_RMS={m.chattering_rms_v:6.3f} V | "
            f"post_stall_RMSE={m.post_stall_rmse_deg:6.2f} deg | rec_time={m.recovery_time_ms:6.2f} ms | "
            f"stalls={m.stall_events} | locked={m.locked_post_stall} | {ms:.1f} ms"
        )

    base = run_closed_loop_scenario("signum_smo", include_stall=True)
    prop = run_closed_loop_scenario("adaptive_sigmoid_smo", include_stall=True)
    atten_pct = (1.0 - prop.chattering_rms_v / max(1e-9, base.chattering_rms_v)) * 100.0
    atten_db = 20.0 * math.log10(max(1e-9, base.chattering_rms_v) / max(1e-9, prop.chattering_rms_v))
    print(f"Chattering attenuation: -{atten_pct:.2f}% ({atten_db:.2f} dB)")

    print("Sigmoid boundary-layer phi_base sweep (full 4-phase):")
    for phi in (0.05, 0.15, 0.30, 0.60):
        m = run_closed_loop_scenario("adaptive_sigmoid_smo", phi_base=phi, include_stall=True)
        print(
            f"  phi={phi:4.2f} A | mid_RMSE={m.mid_speed_rmse_deg:6.2f} deg | "
            f"low_RMSE={m.low_speed_rmse_deg:6.2f} deg | chat_RMS={m.chattering_rms_v:6.3f} V | "
            f"post_stall_RMSE={m.post_stall_rmse_deg:6.2f} deg | locked={m.locked_post_stall}"
        )


if __name__ == "__main__":
    main()
