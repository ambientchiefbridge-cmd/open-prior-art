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
"""Deterministic unittest suite for ai-infra-0007."""
from __future__ import annotations

import random
import unittest

from spec_tree_scheduler import (
    AdaptiveTreeScheduler,
    KVRollbackBudgeter,
    MixedEntropyWorkload,
    SchedulerParams,
    VALID_POLICIES,
    _sample_categorical,
    build_alt_proposal,
    residual_multibranch_exact_probs,
    run_policy,
    verify_node_residual,
)


class TestSpecTreeScheduler(unittest.TestCase):
    def test_exact_greedy_token_equivalence_across_all_policies(self) -> None:
        params = SchedulerParams()
        workload = MixedEntropyWorkload(vocab_size=params.vocab_size, cycle_len=500)
        ref = run_policy("target_only", workload, params, num_tokens=1_000, seed=42, greedy=True)
        for pol in VALID_POLICIES:
            res = run_policy(pol, workload, params, num_tokens=1_000, seed=42, greedy=True)
            self.assertEqual(res.tokens, ref.tokens, f"Greedy mismatch for {pol}")
            self.assertEqual(res.max_tail_leak, 0)
            if pol in ("target_only", "adaptive_budgeted_tree"):
                self.assertEqual(res.budget_exceedances, 0)

    def test_exact_stochastic_distribution_equivalence_analytical_and_empirical(self) -> None:
        target = (0.35, 0.25, 0.15, 0.10, 0.08, 0.07)
        draft = (0.10, 0.40, 0.20, 0.05, 0.15, 0.10)
        q_alt = build_alt_proposal(draft)
        assert q_alt is not None

        exact = residual_multibranch_exact_probs(target, (draft, q_alt))
        max_err = max(abs(a - b) for a, b in zip(target, exact))
        self.assertLess(max_err, 1e-12)

        # Empirical Monte Carlo check over 30,000 draws.
        rng = random.Random(20261222)
        counts = [0] * len(target)
        trials = 30_000
        for _ in range(trials):
            c0 = _sample_categorical(rng, draft)
            c1 = _sample_categorical(rng, q_alt)
            tok, _, _ = verify_node_residual(rng, target, [(c0, draft), (c1, q_alt)])
            counts[tok] += 1
        emp_max_err = max(abs(counts[i] / trials - target[i]) for i in range(len(target)))
        self.assertLess(emp_max_err, 0.012)

    def test_kv_tail_rollback_budget_and_prefix_integrity_invariants(self) -> None:
        params = SchedulerParams(rollback_allowance_per_step=2.0, max_rollback_debt=6.0, max_nodes_per_step=10)
        budgeter = KVRollbackBudgeter(params)
        for step in range(40):
            cap = budgeter.max_allowed_nodes()
            self.assertGreaterEqual(cap, 1)
            self.assertLessEqual(cap, params.max_nodes_per_step)
            budgeter.allocate_tail(cap)
            # Adversarial worst case: every single drafted node rejects.
            budgeter.commit_and_reclaim([step % params.vocab_size], draft_accepted_count=0)
            self.assertEqual(budgeter.kv_tail_len, 0)
            self.assertLessEqual(budgeter.rollback_debt, params.max_rollback_debt + 1e-9)
        self.assertEqual(budgeter.budget_exceedances, 0)
        self.assertEqual(budgeter.max_tail_leak, 0)
        self.assertEqual(len(budgeter.kv_prefix), 40)

    def test_adaptive_horizon_tracks_entropy_regime_shifts(self) -> None:
        params = SchedulerParams()
        sched = AdaptiveTreeScheduler(params)
        # Sustained high-alignment span expands depth.
        for _ in range(25):
            sched.observe(spine_trials=4, spine_accepts=4, alt_trials=0, alt_accepts=0)
            d_hi, _ = sched.choose_config(max_allowed_nodes=params.max_nodes_per_step)
        self.assertGreaterEqual(d_hi, 6)

        # Sustained low-alignment high-entropy span contracts depth cleanly.
        for _ in range(25):
            sched.observe(spine_trials=4, spine_accepts=0, alt_trials=1, alt_accepts=0)
            d_lo, b_lo = sched.choose_config(max_allowed_nodes=params.max_nodes_per_step)
        self.assertLessEqual(d_lo, 2)
        self.assertEqual(b_lo, 1)

    def test_adaptive_budgeted_scheduler_beats_fixed_baselines_on_mixed_entropy(self) -> None:
        params = SchedulerParams()
        workload = MixedEntropyWorkload(vocab_size=params.vocab_size, cycle_len=500)
        res_adapt = run_policy("adaptive_budgeted_tree", workload, params, num_tokens=2_000, seed=20261222)
        res_k2 = run_policy("fixed_k2_chain", workload, params, num_tokens=2_000, seed=20261222)
        res_k6 = run_policy("fixed_k6_chain", workload, params, num_tokens=2_000, seed=20261222)
        res_tree = run_policy("fixed_tree_d4_b2", workload, params, num_tokens=2_000, seed=20261222)

        self.assertEqual(res_adapt.budget_exceedances, 0)
        self.assertEqual(res_adapt.max_tail_leak, 0)
        self.assertGreater(res_adapt.effective_speedup, res_k2.effective_speedup)
        self.assertGreater(res_adapt.effective_speedup, res_k6.effective_speedup)
        self.assertGreater(res_adapt.effective_speedup, res_tree.effective_speedup)
        self.assertLess(res_adapt.total_rejected_slots, res_k6.total_rejected_slots)

    def test_edge_cases_disjoint_support_tight_budget_and_param_validation(self) -> None:
        # Disjoint draft/target support still emits exact target mass.
        target = (0.0, 0.0, 0.6, 0.4)
        draft = (0.5, 0.5, 0.0, 0.0)
        q_alt = build_alt_proposal(draft)
        assert q_alt is not None
        exact = residual_multibranch_exact_probs(target, (draft, q_alt))
        self.assertLess(max(abs(a - b) for a, b in zip(target, exact)), 1e-12)

        # Deterministic draft (one-hot) yields None for alt proposal.
        self.assertIsNone(build_alt_proposal((1.0, 0.0, 0.0, 0.0)))

        # Parameter validation checks.
        with self.assertRaises(ValueError):
            SchedulerParams(vocab_size=2)
        with self.assertRaises(ValueError):
            SchedulerParams(d_min=5, d_max=3)
        with self.assertRaises(ValueError):
            SchedulerParams(max_branch=3)
        with self.assertRaises(ValueError):
            SchedulerParams(ewma_alpha=0.0)
        with self.assertRaises(ValueError):
            SchedulerParams(max_rollback_debt=0.5)


if __name__ == "__main__":
    unittest.main()
