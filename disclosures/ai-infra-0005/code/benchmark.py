# Copyright 2026 Open Prior Art Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""Reproducible multi-agent workspace throughput, I/O reduction, and
side-effect isolation benchmark for the CAS CoW Sandbox Snapshot Pool."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import sys
import tempfile

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from sandbox_pool import _safe_rmtree, run_benchmark_comparison


def main() -> None:
    tmp_dir = Path(tempfile.mkdtemp(prefix="ai_infra_0005_bench_"))
    try:
        stats = run_benchmark_comparison(tmp_dir, n_runs=30)
    finally:
        _safe_rmtree(tmp_dir)

    print(
        f"{'Runner':<26} {'Runs':>4} {'ms':>8} {'Speedup':>7} {'CopyKB':>10} "
        f"{'IORed%':>7} {'Hit%':>6} {'Leaks':>5} {'Det/Inj':>7} {'CAS_OK':>6}"
    )
    print("-" * 98)
    for s in stats:
        det_str = f"{s.undeclared_detected}/{s.undeclared_injected}"
        print(
            f"{s.runner_name:<26} {s.total_runs:>4d} {s.elapsed_ms:>8.2f} "
            f"{s.speedup_vs_cold:>7.2f} {s.bytes_copied_kb:>10.2f} "
            f"{s.io_reduction_pct:>7.2f} {s.warm_hit_rate_pct:>6.2f} "
            f"{s.leaked_state_runs:>5d} {det_str:>7} {str(s.cas_integrity_ok):>6}"
        )

    print("\nJSON_RESULTS_BEGIN")
    print(json.dumps([asdict(s) for s in stats], indent=2))
    print("JSON_RESULTS_END")


if __name__ == "__main__":
    main()
