# Copyright 2027 Open Prior Art Contributors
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
"""Reproducible bursty mixed long/short serving benchmark for ai-infra-0009."""
from __future__ import annotations

from dataclasses import asdict
import json
import random

from prefill_decode_scheduler import (
    InferenceRequest,
    SchedulerConfig,
    VALID_POLICIES,
    run_simulation,
)


def build_workload(num_reqs: int = 240, seed: int = 20270102) -> list[InferenceRequest]:
    """Build deterministic bursty workload mixing heavy long prompts and interactive shorts."""
    rng = random.Random(seed)
    reqs: list[InferenceRequest] = []
    now_ms = 0.0
    rid = 1

    while len(reqs) < num_reqs:
        # Periodically inject a burst of 4 long-prompt RAG/context requests.
        if (rid % 18) == 1 and len(reqs) + 4 <= num_reqs:
            for _ in range(4):
                prompt_len = rng.choice((768, 896, 1024, 1280))
                decode_len = rng.randint(48, 88)
                reqs.append(
                    InferenceRequest(
                        req_id=rid,
                        arrival_ms=round(now_ms, 2),
                        prompt_len=prompt_len,
                        decode_len=decode_len,
                        ttft_slo_ms=950.0,
                        tpot_slo_ms=48.0,
                        is_short=False,
                    )
                )
                rid += 1
                now_ms += rng.uniform(1.0, 4.0)
            continue

        is_short = rng.random() < 0.80
        if is_short:
            prompt_len = rng.randint(48, 176)
            decode_len = rng.randint(20, 56)
            ttft_slo_ms = 140.0
            tpot_slo_ms = 34.0
        else:
            prompt_len = rng.choice((640, 768, 1024))
            decode_len = rng.randint(40, 80)
            ttft_slo_ms = 950.0
            tpot_slo_ms = 48.0

        reqs.append(
            InferenceRequest(
                req_id=rid,
                arrival_ms=round(now_ms, 2),
                prompt_len=prompt_len,
                decode_len=decode_len,
                ttft_slo_ms=ttft_slo_ms,
                tpot_slo_ms=tpot_slo_ms,
                is_short=is_short,
            )
        )
        rid += 1
        now_ms += rng.uniform(25.0, 45.0)

    return reqs


def run_benchmark(num_reqs: int = 240, seed: int = 20270102) -> dict:
    cfg = SchedulerConfig()
    reqs = build_workload(num_reqs=num_reqs, seed=seed)
    rows = [asdict(run_simulation(pol, reqs, cfg)) for pol in VALID_POLICIES]

    print(
        f"Workload: num_reqs={num_reqs}, seed={seed}, total_kv_blocks={cfg.total_kv_blocks}, "
        f"block_size={cfg.block_size}, max_sg_runs={cfg.max_sg_runs_per_req}"
    )
    print(
        f"{'Policy':<23} {'SLO%':>6} {'Goodput':>8} {'P99TTFT':>8} {'ShP99':>8} "
        f"{'P99TPOT':>8} {'Evict':>6} {'SGMis':>6} {'Migr':>6} {'DL':>3}"
    )
    print("-" * 92)
    for r in rows:
        print(
            f"{r['policy']:<23} {r['slo_attainment_pct']:>5.1f}% {r['goodput_rps']:>7.2f} "
            f"{r['p99_ttft_ms']:>8.1f} {r['short_p99_ttft_ms']:>8.1f} {r['p99_tpot_ms']:>8.1f} "
            f"{r['kv_evictions']:>6} {r['sg_limit_misses']:>6} {r['compaction_migrations']:>6} "
            f"{r['deadlock_events']:>3}"
        )

    summary = {
        "seed": seed,
        "num_reqs": num_reqs,
        "total_kv_blocks": cfg.total_kv_blocks,
        "block_size": cfg.block_size,
        "max_sg_runs_per_req": cfg.max_sg_runs_per_req,
        "results": rows,
    }
    print("\nJSON_SUMMARY=" + json.dumps(summary))
    return summary


if __name__ == "__main__":
    run_benchmark()
