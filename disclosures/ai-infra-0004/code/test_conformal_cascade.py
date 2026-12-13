# Copyright 2026 Ambient Chief Bridge / Open Prior Art Archive
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Deterministic verification suite for online conformal prefix cascade routing."""
from __future__ import annotations

import random
import unittest

from benchmark import run_benchmark
from conformal_cascade import (
    CascadeConfig,
    ConformalCascadeScheduler,
    PrefixDifficultySignal,
    StaticThresholdCascade,
    generate_shifted_stream,
    simulate_cascade,
)


class TestConformalCascadeScheduler(unittest.TestCase):
    def test_prefix_difficulty_monotonicity_and_bounds(self) -> None:
        low = PrefixDifficultySignal(0.10, 0.12, 0.15, 0.05)
        mid = PrefixDifficultySignal(0.50, 0.45, 0.55, 0.40)
        high = PrefixDifficultySignal(0.95, 0.90, 0.98, 0.92)
        self.assertGreaterEqual(low.difficulty_score(), 0.0)
        self.assertLessEqual(high.difficulty_score(), 1.0)
        self.assertLess(low.difficulty_score(), mid.difficulty_score())
        self.assertLess(mid.difficulty_score(), high.difficulty_score())

    def test_theoretical_conformal_risk_bound_under_adversarial_sequence(self) -> None:
        cfg = CascadeConfig(alpha=0.10, eta_base=0.05, use_cusum_boost=False, tau_init=0.50)
        sched = ConformalCascadeScheduler(cfg)
        rng = random.Random(42)
        losses = []
        t_steps = 2500
        for t in range(t_steps):
            score = 0.5 + 0.45 * ((t % 19) / 18.0 - 0.5)
            sig = PrefixDifficultySignal(score, score, score, score)
            esc, _ = sched.decide(sig)
            # Adversarial non-stationary failure whenever using small model with score >= 0.45
            loss = (0.0 if rng.random() < 0.98 else 1.0) if esc else (1.0 if score >= 0.45 else 0.0)
            losses.append(loss)
            sched.observe_feedback(loss)
        emp_err = sum(losses) / t_steps
        theoretical_slack = (cfg.tau_max - cfg.tau_min + 2.0 * cfg.eta_base) / (cfg.eta_base * t_steps)
        self.assertLessEqual(abs(emp_err - cfg.alpha), theoretical_slack + 0.01)

    def test_abrupt_distribution_shift_sla_control_vs_static(self) -> None:
        cfg = CascadeConfig(alpha=0.08)
        stream = generate_shifted_stream(n_per_regime=600, seed=20261213)
        static_sched = StaticThresholdCascade.calibrate(stream[:300], cfg.alpha)
        dyn_sched = ConformalCascadeScheduler(cfg)
        res_stat = simulate_cascade(static_sched, stream, cfg, seed=20261213)
        res_dyn = simulate_cascade(dyn_sched, stream, cfg, seed=20261213)
        self.assertGreater(float(res_stat["overall_error_rate"]), 0.14)
        self.assertLessEqual(float(res_dyn["overall_error_rate"]), cfg.alpha + 0.012)
        self.assertGreater(int(res_dyn["cusum_triggers"]), 0)
        r3_stat = res_stat["per_regime"]["regime3_miscalibrated_ood"]["err_rate"]  # type: ignore[index]
        r3_dyn = res_dyn["per_regime"]["regime3_miscalibrated_ood"]["err_rate"]  # type: ignore[index]
        self.assertLess(float(r3_dyn), float(r3_stat) * 0.55)

    def test_benign_return_cost_reclamation(self) -> None:
        cfg = CascadeConfig(alpha=0.08)
        stream = generate_shifted_stream(n_per_regime=600, seed=99)
        res_dyn = simulate_cascade(ConformalCascadeScheduler(cfg), stream, cfg, seed=99)
        esc_r2 = res_dyn["per_regime"]["regime2_hard_shift"]["esc_rate"]  # type: ignore[index]
        esc_r4 = res_dyn["per_regime"]["regime4_benign_return"]["esc_rate"]  # type: ignore[index]
        self.assertGreater(float(esc_r2), 0.55)
        self.assertLess(float(esc_r4), float(esc_r2) - 0.25)

    def test_delayed_and_partial_audit_feedback_stability(self) -> None:
        cfg = CascadeConfig(alpha=0.08)
        stream = generate_shifted_stream(n_per_regime=600, seed=1234)
        res_del = simulate_cascade(
            ConformalCascadeScheduler(cfg),
            stream,
            cfg,
            feedback_delay=12,
            audit_rate=0.50,
            seed=1234,
        )
        self.assertLessEqual(float(res_del["overall_error_rate"]), cfg.alpha + 0.015)
        self.assertLess(float(res_del["mean_cost_per_query"]), 7.2)

    def test_benchmark_determinism_and_dominance(self) -> None:
        b1 = run_benchmark(seed=20261213, n_per_regime=600)
        b2 = run_benchmark(seed=20261213, n_per_regime=600)
        self.assertEqual(b1["results"], b2["results"])
        rows = {r["scheduler"]: r for r in b1["results"]}  # type: ignore[index]
        prop = rows["proposed_conformal_crc_dts"]
        stat = rows["static_threshold_cascade"]
        fixed = rows["conformal_crc_fixed_eta"]
        self.assertLessEqual(float(prop["overall_error_rate"]), 0.088)
        self.assertGreater(float(b1["cost_savings_vs_always_large_pct"]), 50.0)
        self.assertLess(float(prop["overall_error_rate"]), float(stat["overall_error_rate"]))
        r2_prop = prop["per_regime"]["regime2_hard_shift"]["err_rate"]  # type: ignore[index]
        r2_fixed = fixed["per_regime"]["regime2_hard_shift"]["err_rate"]  # type: ignore[index]
        self.assertLessEqual(float(r2_prop), float(r2_fixed))


if __name__ == "__main__":
    unittest.main()
