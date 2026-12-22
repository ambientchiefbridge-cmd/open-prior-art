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
"""Reproducible benchmark for ai-infra-0007 speculative draft-tree scheduler."""
from __future__ import annotations

import json

from spec_tree_scheduler import (
    MixedEntropyWorkload,
    SchedulerParams,
    VALID_POLICIES,
    build_alt_proposal,
    residual_multibranch_exact_probs,
    run_policy,
)


def run_benchmark() -> dict:
    params = SchedulerParams()
    workload = MixedEntropyWorkload(vocab_size=params.vocab_size, cycle_len=500)
    num_tokens = 2_000
    seed = 20261222

    # Analytical marginal equivalence verification across all 4 regimes.
    max_marginal_err = 0.0
    for pos in (10, 200, 320, 450):
        t_probs, d_probs = workload.distributions(pos, prev_tok=7, greedy=False)
        q_alt = build_alt_proposal(d_probs)
        proposals = (d_probs, q_alt) if q_alt is not None else (d_probs,)
        exact = residual_multibranch_exact_probs(t_probs, proposals)
        err = max(abs(a - b) for a, b in zip(t_probs, exact))
        if err > max_marginal_err:
            max_marginal_err = err

    # Deterministic greedy equivalence check across all 5 policies.
    greedy_ref = run_policy("target_only", workload, params, num_tokens=num_tokens, seed=seed, greedy=True)
    greedy_matches: dict[str, bool] = {}
    for pol in VALID_POLICIES:
        g_res = run_policy(pol, workload, params, num_tokens=num_tokens, seed=seed, greedy=True)
        greedy_matches[pol] = g_res.tokens == greedy_ref.tokens

    print(
        f"Workload: num_tokens={num_tokens}, seed={seed}, vocab={params.vocab_size}, "
        f"max_abs_marginal_err={max_marginal_err:.2e}"
    )
    print(f"Greedy exact match all policies: {all(greedy_matches.values())} ({greedy_matches})")
    print(
        f"{'Policy':<24} {'Steps':>6} {'Tok/Stp':>8} {'Speedup':>8} {'Acc(%)':>7} "
        f"{'RejKV':>6} {'AvgRej':>7} {'MaxRej':>6} {'PeakDebt':>8} {'Exc':>3}"
    )
    print("-" * 93)

    rows: list[dict] = []
    for pol in VALID_POLICIES:
        res = run_policy(pol, workload, params, num_tokens=num_tokens, seed=seed, greedy=False)
        row = {
            "policy": pol,
            "greedy_exact_match": greedy_matches[pol],
            "tokens_emitted": res.tokens_emitted,
            "target_steps": res.target_steps,
            "tokens_per_step": round(res.tokens_per_step, 3),
            "effective_speedup": round(res.effective_speedup, 3),
            "total_drafted_nodes": res.total_drafted_nodes,
            "total_draft_accepted": res.total_draft_accepted,
            "draft_acceptance_pct": round(res.draft_acceptance_rate * 100.0, 2),
            "total_rejected_slots": res.total_rejected_slots,
            "mean_rollback_per_step": round(res.mean_rollback_per_step, 3),
            "max_rollback_per_step": res.max_rollback_per_step,
            "peak_rollback_debt": round(res.peak_rollback_debt, 2),
            "budget_exceedances": res.budget_exceedances,
            "committed_kv_pages": res.committed_kv_pages,
            "max_tail_leak": res.max_tail_leak,
        }
        rows.append(row)
        print(
            f"{pol:<24} {res.target_steps:>6} {res.tokens_per_step:>8.3f} "
            f"{res.effective_speedup:>7.3f}x {res.draft_acceptance_rate * 100:>6.2f}% "
            f"{res.total_rejected_slots:>6} {res.mean_rollback_per_step:>7.3f} "
            f"{res.max_rollback_per_step:>6} {res.peak_rollback_debt:>8.2f} {res.budget_exceedances:>3}"
        )

    summary = {
        "seed": seed,
        "num_tokens": num_tokens,
        "max_abs_marginal_err": max_marginal_err,
        "greedy_all_exact": all(greedy_matches.values()),
        "results": rows,
    }
    print("\nJSON_SUMMARY=" + json.dumps(summary))
    return summary


if __name__ == "__main__":
    run_benchmark()
