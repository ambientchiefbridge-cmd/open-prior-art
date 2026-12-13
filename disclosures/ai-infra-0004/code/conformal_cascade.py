# Copyright 2026 Ambient Chief Bridge / Open Prior Art Archive
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Cost-aware multi-model cascade scheduler using online conformal risk control
(CRC) on prefix difficulty signals, CUSUM shift-rate adaptation, and
Horvitz-Thompson IPW updates for delayed and partial-audit feedback.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
import random
from typing import Sequence


def clamp(val: float, lo: float, hi: float) -> float:
    return lo if val < lo else (hi if val > hi else val)


@dataclass(frozen=True)
class PrefixDifficultySignal:
    """Normalized [0, 1] online telemetry extracted from small-model prefix decoding."""

    mean_entropy: float
    margin_deficit: float
    peak_entropy: float
    verifier_anomaly: float

    def difficulty_score(self) -> float:
        raw = (
            0.40 * self.mean_entropy
            + 0.25 * self.margin_deficit
            + 0.20 * self.peak_entropy
            + 0.15 * self.verifier_anomaly
        )
        return clamp(raw, 0.0, 1.0)


@dataclass(frozen=True)
class CascadeQuery:
    query_id: int
    regime: str
    signal: PrefixDifficultySignal
    err_small: int
    err_large: int


@dataclass(frozen=True)
class CascadeConfig:
    alpha: float = 0.08
    eta_base: float = 0.035
    eta_fast: float = 0.140
    tau_init: float = 0.50
    tau_min: float = -0.10
    tau_max: float = 1.10
    cusum_drift: float = 0.045
    cusum_thresh: float = 2.35
    fast_window_updates: int = 16
    use_cusum_boost: bool = True
    cost_small: float = 1.0
    cost_prefix: float = 0.20
    cost_large: float = 12.0
    lat_small_ms: float = 45.0
    lat_prefix_ms: float = 12.0
    lat_large_ms: float = 320.0


class ConformalCascadeScheduler:
    """Online conformal risk controller with CUSUM shift boost and IPW partial auditing."""

    def __init__(self, cfg: CascadeConfig | None = None) -> None:
        self.cfg = cfg or CascadeConfig()
        self.reset()

    def reset(self) -> None:
        self.tau = self.cfg.tau_init
        self.cusum_g = 0.0
        self.fast_rem = 0
        self.cusum_triggers = 0
        self.updates_applied = 0

    def decide(self, signal: PrefixDifficultySignal) -> tuple[bool, float]:
        score = signal.difficulty_score()
        escalate = score >= self.tau
        return escalate, score

    def observe_feedback(self, realized_loss: float, audited: bool = True, audit_rate: float = 1.0) -> float:
        """Update conformal threshold tau using unbiased IPW loss and CUSUM rate control."""
        c = self.cfg
        # Exact Horvitz-Thompson estimator: E[loss_hat] = p*(L/p) + (1-p)*0 = L
        loss_hat = (float(realized_loss) / max(audit_rate, 1e-6)) if audited else 0.0

        if c.use_cusum_boost:
            self.cusum_g = max(0.0, self.cusum_g + (loss_hat - c.alpha - c.cusum_drift))
            if self.cusum_g >= c.cusum_thresh:
                self.cusum_triggers += 1
                self.cusum_g = 0.0
                self.fast_rem = c.fast_window_updates

        if self.fast_rem > 0:
            eta = c.eta_fast
            self.fast_rem -= 1
        else:
            eta = c.eta_base

        self.tau = clamp(self.tau - eta * (loss_hat - c.alpha), c.tau_min, c.tau_max)
        self.updates_applied += 1
        return self.tau


class StaticThresholdCascade:
    """Baseline: fixed threshold calibrated once on initial benign slice."""

    def __init__(self, tau_static: float) -> None:
        self.tau = tau_static
        self.cusum_triggers = 0

    @classmethod
    def calibrate(cls, calib_queries: Sequence[CascadeQuery], alpha: float) -> "StaticThresholdCascade":
        best_tau = 0.0
        for cand in [i / 200.0 for i in range(201)]:
            errs = []
            for q in calib_queries:
                esc = q.signal.difficulty_score() >= cand
                errs.append(q.err_large if esc else q.err_small)
            if (sum(errs) / max(1, len(errs))) <= alpha:
                best_tau = cand
        return cls(best_tau)

    def decide(self, signal: PrefixDifficultySignal) -> tuple[bool, float]:
        score = signal.difficulty_score()
        return score >= self.tau, score

    def observe_feedback(self, realized_loss: float, audited: bool = True, audit_rate: float = 1.0) -> float:
        del realized_loss, audited, audit_rate
        return self.tau


class FixedModelBaseline:
    """Baseline routing 100% of traffic to small or large model."""

    def __init__(self, always_large: bool) -> None:
        self.always_large = always_large
        self.tau = 0.0 if always_large else 1.0
        self.cusum_triggers = 0

    def decide(self, signal: PrefixDifficultySignal) -> tuple[bool, float]:
        return self.always_large, signal.difficulty_score()

    def observe_feedback(self, realized_loss: float, audited: bool = True, audit_rate: float = 1.0) -> float:
        del realized_loss, audited, audit_rate
        return self.tau


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-clamp(x, -25.0, 25.0)))


def generate_shifted_stream(n_per_regime: int = 600, seed: int = 20261213) -> list[CascadeQuery]:
    """Build deterministic 4-regime inference stream modeling benign traffic, abrupt
    reasoning difficulty shift, OOD score miscalibration, and benign recovery.
    """
    rng = random.Random(seed)
    stream: list[CascadeQuery] = []
    qid = 0

    specs = (
        # (name, diff_mu, diff_sd, small_bias, large_base_err)
        ("regime1_benign", 0.34, 0.16, -2.15, 0.012),
        ("regime2_hard_shift", 0.63, 0.17, -0.45, 0.022),
        ("regime3_miscalibrated_ood", 0.44, 0.14, 0.35, 0.018),
        ("regime4_benign_return", 0.33, 0.15, -2.20, 0.012),
    )

    for regime_name, mu, sd, small_bias, large_err_p in specs:
        for _ in range(n_per_regime):
            base_z = clamp(rng.gauss(mu, sd), 0.02, 0.98)
            s_mean = clamp(base_z + rng.gauss(0.0, 0.05), 0.0, 1.0)
            s_margin = clamp(base_z + rng.gauss(0.02, 0.07), 0.0, 1.0)
            s_peak = clamp(base_z + rng.gauss(0.06, 0.08), 0.0, 1.0)
            s_ver = clamp((0.85 * base_z + (0.20 if "ood" in regime_name else 0.0)) + rng.gauss(0.0, 0.08), 0.0, 1.0)
            sig = PrefixDifficultySignal(s_mean, s_margin, s_peak, s_ver)
            score = sig.difficulty_score()

            # Small-model error probability rises sharply with true latent difficulty + shift bias
            p_err_small = _sigmoid(5.6 * (score - 0.50) + small_bias + (0.95 if "ood" in regime_name else 0.0))
            err_small = 1 if rng.random() < p_err_small else 0
            err_large = 1 if rng.random() < large_err_p else 0
            stream.append(CascadeQuery(qid, regime_name, sig, err_small, err_large))
            qid += 1

    return stream


def simulate_cascade(
    scheduler: object,
    stream: Sequence[CascadeQuery],
    cfg: CascadeConfig | None = None,
    feedback_delay: int = 0,
    audit_rate: float = 1.0,
    seed: int = 20261213,
    always_large_mode: bool = False,
) -> dict[str, object]:
    """Run stream through scheduler with optional feedback delay and partial audits."""
    c = cfg or CascadeConfig()
    rng = random.Random(seed + 500)
    pending: deque[tuple[int, float, bool]] = deque()

    total_err = 0
    total_esc = 0
    total_cost = 0.0
    latencies: list[float] = []
    tau_trace: list[float] = []

    regime_stats: dict[str, dict[str, float]] = {}

    for step_idx, q in enumerate(stream):
        # Deliver any delayed feedback arriving at step_idx
        while pending and pending[0][0] <= step_idx:
            _, loss_due, audited_due = pending.popleft()
            scheduler.observe_feedback(loss_due, audited=audited_due, audit_rate=audit_rate)  # type: ignore[attr-defined]

        esc, _ = scheduler.decide(q.signal)  # type: ignore[attr-defined]
        loss = q.err_large if esc else q.err_small
        if always_large_mode:
            cost = c.cost_large
            lat = c.lat_large_ms
        elif esc:
            cost = c.cost_prefix + c.cost_large
            lat = c.lat_prefix_ms + c.lat_large_ms
        else:
            cost = c.cost_small
            lat = c.lat_small_ms

        total_err += loss
        total_esc += 1 if esc else 0
        total_cost += cost
        latencies.append(lat)
        tau_trace.append(float(getattr(scheduler, "tau", 0.5)))

        rs = regime_stats.setdefault(q.regime, {"n": 0.0, "err": 0.0, "esc": 0.0, "cost": 0.0})
        rs["n"] += 1.0
        rs["err"] += float(loss)
        rs["esc"] += 1.0 if esc else 0.0
        rs["cost"] += cost

        audited = (rng.random() < audit_rate) if audit_rate < 1.0 else True
        if feedback_delay <= 0:
            scheduler.observe_feedback(float(loss), audited=audited, audit_rate=audit_rate)  # type: ignore[attr-defined]
        else:
            pending.append((step_idx + feedback_delay, float(loss), audited))

    while pending:
        _, loss_due, audited_due = pending.popleft()
        scheduler.observe_feedback(loss_due, audited=audited_due, audit_rate=audit_rate)  # type: ignore[attr-defined]

    n = max(1, len(stream))
    lat_sorted = sorted(latencies)
    p95_idx = min(len(lat_sorted) - 1, int(0.95 * len(lat_sorted)))
    per_regime_summary = {
        r_name: {
            "err_rate": round(vals["err"] / max(1.0, vals["n"]), 4),
            "esc_rate": round(vals["esc"] / max(1.0, vals["n"]), 4),
            "mean_cost": round(vals["cost"] / max(1.0, vals["n"]), 3),
        }
        for r_name, vals in regime_stats.items()
    }

    return {
        "n_queries": len(stream),
        "overall_error_rate": round(total_err / n, 4),
        "overall_esc_rate": round(total_esc / n, 4),
        "mean_cost_per_query": round(total_cost / n, 3),
        "mean_latency_ms": round(sum(latencies) / n, 2),
        "p95_latency_ms": round(lat_sorted[p95_idx], 2),
        "final_tau": round(float(getattr(scheduler, "tau", 0.5)), 4),
        "cusum_triggers": int(getattr(scheduler, "cusum_triggers", 0)),
        "per_regime": per_regime_summary,
    }
