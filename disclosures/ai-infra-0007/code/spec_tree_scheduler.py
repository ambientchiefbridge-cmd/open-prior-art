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
"""Adaptive speculative draft-tree verification scheduler with KV rollback budgets.

Pure Python 3.12+ standard-library implementation containing:
1. Exact lossless sequential residual multi-branch rejection sampling
   (telescoping marginal equivalence P(emit x) == target_probs[x] for any
   draft/target pair and independent sibling proposal distributions).
2. KVRollbackBudgeter: token-bucket rollback-debt controller capping drafted
   nodes per step to guarantee zero debt-ceiling exceedances and clean KV-tail
   page reclamation.
3. AdaptiveTreeScheduler: EWMA acceptance-rate and alt-branch-hit estimator
   with bounded step-to-step depth hysteresis selecting (depth, branch_width)
   to maximize expected net tokens per effective step cost.
4. MixedEntropyWorkload: deterministic 4-regime synthetic token workload
   (boilerplate, bimodal code, high-entropy burst, recovery) for fair
   cross-policy evaluation.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import random

VALID_POLICIES: tuple[str, ...] = (
    "target_only",
    "fixed_k2_chain",
    "fixed_k6_chain",
    "fixed_tree_d4_b2",
    "adaptive_budgeted_tree",
)


@dataclass(frozen=True)
class SchedulerParams:
    """Operating parameters for adaptive draft-tree scheduling and KV budgeting."""

    vocab_size: int = 32
    d_min: int = 1
    d_max: int = 8
    max_branch: int = 2
    ewma_alpha: float = 0.28
    max_depth_delta: int = 2
    rollback_allowance_per_step: float = 3.5
    max_rollback_debt: float = 16.0
    max_nodes_per_step: int = 12
    kv_page_size: int = 16
    cost_target_base: float = 1.0
    cost_draft_node: float = 0.08
    cost_verify_node: float = 0.04
    cost_rollback_slot: float = 0.07

    def __post_init__(self) -> None:
        if self.vocab_size < 4:
            raise ValueError("vocab_size must be >= 4")
        if self.d_min < 1 or self.d_max < self.d_min:
            raise ValueError("Require 1 <= d_min <= d_max")
        if self.max_branch not in (1, 2):
            raise ValueError("max_branch must be 1 or 2")
        if not (0.0 < self.ewma_alpha <= 1.0):
            raise ValueError("ewma_alpha must lie in (0, 1]")
        if self.max_depth_delta < 1:
            raise ValueError("max_depth_delta must be >= 1")
        if self.rollback_allowance_per_step < 0.0 or self.max_rollback_debt < 1.0:
            raise ValueError("Invalid rollback budget bounds")
        if self.max_nodes_per_step < 1 or self.kv_page_size < 1:
            raise ValueError("max_nodes_per_step and kv_page_size must be >= 1")
        if self.cost_target_base <= 0.0:
            raise ValueError("cost_target_base must be positive")
        if (
            self.cost_draft_node < 0.0
            or self.cost_verify_node < 0.0
            or self.cost_rollback_slot < 0.0
        ):
            raise ValueError("Per-node and rollback costs must be non-negative")


@dataclass(frozen=True)
class DraftNode:
    """Single speculative draft node in a spine-plus-alt verification tree."""

    token: int
    depth: int
    branch_index: int  # 0 = primary spine, 1 = alternative sibling
    proposal_probs: tuple[float, ...]
    parent_idx: int | None
    is_alt_leaf: bool = False


@dataclass(frozen=True)
class DraftTree:
    """Rooted draft tree with spine nodes and optional shallow alt siblings."""

    depth: int
    branch_width: int
    nodes: tuple[DraftNode, ...]

    @property
    def node_count(self) -> int:
        return len(self.nodes)


@dataclass(frozen=True)
class RunSummary:
    """Aggregated telemetry and equivalence result for a single policy run."""

    policy: str
    tokens_emitted: int
    target_steps: int
    tokens_per_step: float
    total_effective_cost: float
    effective_speedup: float
    total_drafted_nodes: int
    total_draft_accepted: int
    draft_acceptance_rate: float
    total_rejected_slots: int
    mean_rollback_per_step: float
    max_rollback_per_step: int
    peak_rollback_debt: float
    budget_exceedances: int
    committed_kv_pages: int
    max_tail_leak: int
    tokens: tuple[int, ...]


def tree_node_count(depth: int, branch_width: int) -> int:
    """Spine has depth nodes; branch_width=2 adds alt leaves at depths 0 and 1."""
    if depth <= 0:
        return 0
    if branch_width == 1:
        return depth
    return depth + min(depth, 2)


def _normalize(probs: list[float]) -> tuple[float, ...]:
    s = sum(probs)
    if s <= 0.0:
        inv = 1.0 / len(probs)
        return tuple(inv for _ in probs)
    return tuple(x / s for x in probs)


def build_alt_proposal(draft_probs: tuple[float, ...]) -> tuple[float, ...] | None:
    """Build deterministic top-1-excluded residual draft distribution for sibling 1.

    Independent of the random token drawn from sibling 0, preserving exact
    telescoping marginal equivalence in residual rejection sampling.
    """
    top_idx = max(range(len(draft_probs)), key=draft_probs.__getitem__)
    rem = [0.0 if i == top_idx else p for i, p in enumerate(draft_probs)]
    if sum(rem) <= 1e-12:
        return None
    return _normalize(rem)


def _sample_categorical(rng: random.Random, probs: tuple[float, ...] | list[float]) -> int:
    u = rng.random()
    acc = 0.0
    last_pos = 0
    for idx, p in enumerate(probs):
        if p > 0.0:
            last_pos = idx
            acc += p
            if u <= acc:
                return idx
    return last_pos


def residual_multibranch_exact_probs(
    target_probs: tuple[float, ...],
    proposals: tuple[tuple[float, ...], ...],
) -> tuple[float, ...]:
    """Compute exact analytical output marginal distribution for residual verifier."""
    v = len(target_probs)
    r = list(target_probs)
    z = sum(r)
    emitted = [0.0] * v
    for q in proposals:
        if z <= 1e-15:
            break
        r_next = [0.0] * v
        for x in range(v):
            accept_mass = min(r[x], z * q[x])
            emitted[x] += accept_mass
            r_next[x] = max(0.0, r[x] - z * q[x])
        r = r_next
        z = sum(r)
    if z > 0.0:
        for x in range(v):
            emitted[x] += r[x]
    return tuple(emitted)


def verify_node_residual(
    rng: random.Random,
    target_probs: tuple[float, ...],
    siblings: list[tuple[int, tuple[float, ...]]],
) -> tuple[int, int | None, bool]:
    """Verify 1 or 2 independent sibling proposals against target_probs.

    Returns (emitted_token, accepted_sibling_index_or_None, was_alt_hit).
    """
    v = len(target_probs)
    r = list(target_probs)
    z = sum(r)

    for sib_idx, (cand, q) in enumerate(siblings):
        if z <= 1e-15:
            break
        qc = q[cand]
        accept_p = 0.0 if qc <= 0.0 else min(1.0, r[cand] / (z * qc))
        if rng.random() < accept_p:
            return cand, sib_idx, (sib_idx > 0)
        for x in range(v):
            r[x] = max(0.0, r[x] - z * q[x])
        z = sum(r)

    if z <= 1e-15:
        fallback = _sample_categorical(rng, target_probs)
    else:
        norm_r = [val / z for val in r]
        fallback = _sample_categorical(rng, norm_r)
    return fallback, None, False


class KVRollbackBudgeter:
    """Token-bucket KV-tail rollback budget controller with page tracking."""

    def __init__(self, params: SchedulerParams) -> None:
        self.params = params
        self.rollback_debt: float = 0.0
        self.peak_rollback_debt: float = 0.0
        self.budget_exceedances: int = 0
        self.total_drafted_nodes: int = 0
        self.total_rejected_slots: int = 0
        self.max_rollback_per_step: int = 0
        self.kv_prefix: list[int] = []
        self.kv_tail_len: int = 0
        self.max_tail_leak: int = 0

    def max_allowed_nodes(self) -> int:
        """Largest draft-tree node count guaranteeing rollback_debt <= max_rollback_debt."""
        headroom = (
            self.params.max_rollback_debt
            - self.rollback_debt
            + self.params.rollback_allowance_per_step
        )
        cap = int(math.floor(headroom))
        return max(1, min(self.params.max_nodes_per_step, cap))

    def allocate_tail(self, node_count: int) -> None:
        if node_count < 0:
            raise ValueError("node_count must be non-negative")
        self.kv_tail_len = node_count
        self.total_drafted_nodes += node_count

    def commit_and_reclaim(
        self,
        emitted_tokens: list[int],
        draft_accepted_count: int,
    ) -> int:
        """Commit emitted tokens, reclaim rejected KV-tail slots, update debt."""
        rejected = max(0, self.kv_tail_len - draft_accepted_count)
        self.kv_prefix.extend(emitted_tokens)
        self.kv_tail_len = 0
        if self.kv_tail_len > self.max_tail_leak:
            self.max_tail_leak = self.kv_tail_len

        self.total_rejected_slots += rejected
        if rejected > self.max_rollback_per_step:
            self.max_rollback_per_step = rejected

        self.rollback_debt = max(
            0.0,
            self.rollback_debt + rejected - self.params.rollback_allowance_per_step,
        )
        if self.rollback_debt > self.peak_rollback_debt:
            self.peak_rollback_debt = self.rollback_debt
        if self.rollback_debt > self.params.max_rollback_debt + 1e-9:
            self.budget_exceedances += 1
        return rejected

    @property
    def committed_kv_pages(self) -> int:
        return math.ceil(len(self.kv_prefix) / self.params.kv_page_size) if self.kv_prefix else 0


class AdaptiveTreeScheduler:
    """EWMA acceptance-rate scheduler with KV-rollback cap and depth hysteresis."""

    def __init__(self, params: SchedulerParams) -> None:
        self.params = params
        self.alpha_hat: float = 0.55
        self.alt_hit_hat: float = 0.30
        self.prev_depth: int = min(params.d_max, max(params.d_min, 2))
        self.prev_branch: int = 1
        self.depth_history: list[tuple[int, int]] = []

    def expected_tokens_and_cost(self, depth: int, branch_width: int) -> tuple[float, float]:
        a = max(0.05, min(0.98, self.alpha_hat))
        h_alt = max(0.02, min(0.95, self.alt_hit_hat))
        nodes = tree_node_count(depth, branch_width)

        # Expected emitted tokens (accepted drafts + 1 fallback/bonus token).
        if branch_width == 1:
            e_tokens = sum(a ** i for i in range(depth + 1))
        else:
            # Spine length depth with alt leaves at depths 0 and (if depth >= 2) 1.
            # Evaluate exact backward recursion along the spine.
            # At a leaf-ended spine of 0 remaining nodes: emit 1 bonus token.
            e_rem = 1.0
            for lvl in range(depth - 1, -1, -1):
                if lvl <= 1:
                    p_alt = (1.0 - a) * h_alt
                    p_fb = max(0.0, 1.0 - a - p_alt)
                    # Prim accepts -> 1 + e_rem; alt leaf accepts -> 1 + 1 bonus; fallback -> 1.
                    e_rem = a * (1.0 + e_rem) + p_alt * 2.0 + p_fb * 1.0
                else:
                    e_rem = a * (1.0 + e_rem) + (1.0 - a) * 1.0
            e_tokens = e_rem

        e_draft_acc = max(0.0, e_tokens - 1.0)
        e_rejected = max(0.0, float(nodes) - e_draft_acc)
        p = self.params
        e_cost = (
            p.cost_target_base
            + nodes * (p.cost_draft_node + p.cost_verify_node)
            + e_rejected * p.cost_rollback_slot
        )
        return e_tokens, e_cost

    def choose_config(self, max_allowed_nodes: int) -> tuple[int, int]:
        p = self.params
        candidates: list[tuple[int, int]] = []
        for d in range(p.d_min, p.d_max + 1):
            for b in range(1, p.max_branch + 1):
                nc = tree_node_count(d, b)
                if nc > max_allowed_nodes:
                    continue
                candidates.append((d, b))

        if not candidates:
            chosen = (1, 1)
            self.prev_depth, self.prev_branch = chosen
            self.depth_history.append(chosen)
            return chosen

        # Enforce bounded step-to-step depth delta unless budget forces contraction.
        hyst = [
            (d, b)
            for (d, b) in candidates
            if abs(d - self.prev_depth) <= p.max_depth_delta
        ]
        pool = hyst if hyst else candidates

        best_cfg = pool[0]
        best_score = -1.0
        for d, b in pool:
            e_tok, e_cost = self.expected_tokens_and_cost(d, b)
            score = e_tok / max(1e-9, e_cost)
            if score > best_score + 1e-12:
                best_score = score
                best_cfg = (d, b)

        self.prev_depth, self.prev_branch = best_cfg
        self.depth_history.append(best_cfg)
        return best_cfg

    def observe(
        self,
        spine_trials: int,
        spine_accepts: int,
        alt_trials: int,
        alt_accepts: int,
    ) -> None:
        g = self.params.ewma_alpha
        if spine_trials > 0:
            obs_a = spine_accepts / spine_trials
            self.alpha_hat = (1.0 - g) * self.alpha_hat + g * obs_a
        if alt_trials > 0:
            obs_alt = alt_accepts / alt_trials
            self.alt_hit_hat = (1.0 - g) * self.alt_hit_hat + g * obs_alt


class MixedEntropyWorkload:
    """Deterministic 4-regime synthetic token distribution generator."""

    def __init__(self, vocab_size: int = 32, cycle_len: int = 500) -> None:
        if vocab_size < 12:
            raise ValueError("vocab_size must be >= 12 for 4-regime synthetic workload")
        self.vocab_size = vocab_size
        self.cycle_len = cycle_len

    def regime_at(self, pos: int) -> str:
        phase = pos % self.cycle_len
        frac = phase / self.cycle_len
        if frac < 0.32:
            return "boilerplate"
        if frac < 0.56:
            return "ambiguous_code"
        if frac < 0.80:
            return "high_entropy"
        return "recovery"

    def distributions(
        self,
        pos: int,
        prev_tok: int,
        greedy: bool = False,
    ) -> tuple[tuple[float, ...], tuple[float, ...]]:
        """Return (target_probs, draft_probs) depending strictly on (pos, prev_tok)."""
        v = self.vocab_size
        regime = self.regime_at(pos)
        t_idx = (pos * 7 + prev_tok * 3 + 1) % v
        r_idx = (t_idx + 1 + (prev_tok % 3)) % v
        if r_idx == t_idx:
            r_idx = (t_idx + 1) % v

        target = [0.0] * v
        draft = [0.0] * v

        if regime == "boilerplate":
            # Predictable repetitive span: draft matches target closely.
            target[t_idx] = 0.93
            target[r_idx] = 0.04
            draft[t_idx] = 0.92
            draft[r_idx] = 0.04
            tail_t = 0.03 / (v - 2)
            tail_d = 0.04 / (v - 2)
            for i in range(v):
                if i != t_idx and i != r_idx:
                    target[i] = tail_t
                    draft[i] = tail_d
        elif regime == "ambiguous_code":
            # Bimodal fork: top-2 tokens hold 90% of mass; draft slightly flips ranking.
            target[t_idx] = 0.48
            target[r_idx] = 0.42
            draft[t_idx] = 0.41
            draft[r_idx] = 0.48
            tail = 0.10 / (v - 2)
            d_tail = 0.11 / (v - 2)
            for i in range(v):
                if i != t_idx and i != r_idx:
                    target[i] = tail
                    draft[i] = d_tail
        elif regime == "high_entropy":
            # Diffuse distribution with draft misalignment.
            shift_base = (t_idx + 5) % v
            for k_off in range(8):
                target[(shift_base + k_off) % v] += 0.11
            tail_t = 0.12 / (v - 8)
            for i in range(v):
                if target[i] == 0.0:
                    target[i] = tail_t
            draft[t_idx] = 0.65
            draft[r_idx] = 0.18
            tail_d = 0.17 / (v - 2)
            for i in range(v):
                if i != t_idx and i != r_idx:
                    draft[i] = tail_d
        else:
            # Recovery regime: moderate-high alignment.
            target[t_idx] = 0.78
            target[r_idx] = 0.12
            draft[t_idx] = 0.76
            draft[r_idx] = 0.14
            tail = 0.10 / (v - 2)
            for i in range(v):
                if i != t_idx and i != r_idx:
                    target[i] = tail
                    draft[i] = tail

        if greedy:
            best_t = max(range(v), key=target.__getitem__)
            one_hot = [0.0] * v
            one_hot[best_t] = 1.0
            target = one_hot

        return _normalize(target), _normalize(draft)


def _draft_tree_for_step(
    rng: random.Random,
    workload: MixedEntropyWorkload,
    pos: int,
    prev_tok: int,
    depth: int,
    branch_width: int,
) -> DraftTree:
    nodes: list[DraftNode] = []
    cur_prev = prev_tok
    parent_idx: int | None = None
    for lvl in range(depth):
        _, d_probs = workload.distributions(pos + lvl, cur_prev, greedy=False)
        prim_tok = _sample_categorical(rng, d_probs)
        prim_idx = len(nodes)
        nodes.append(
            DraftNode(
                token=prim_tok,
                depth=lvl,
                branch_index=0,
                proposal_probs=d_probs,
                parent_idx=parent_idx,
                is_alt_leaf=False,
            )
        )
        if branch_width == 2 and lvl <= 1:
            q_alt = build_alt_proposal(d_probs)
            if q_alt is not None:
                alt_tok = _sample_categorical(rng, q_alt)
                nodes.append(
                    DraftNode(
                        token=alt_tok,
                        depth=lvl,
                        branch_index=1,
                        proposal_probs=q_alt,
                        parent_idx=parent_idx,
                        is_alt_leaf=True,
                    )
                )
        parent_idx = prim_idx
        cur_prev = prim_tok
    return DraftTree(depth=depth, branch_width=branch_width, nodes=tuple(nodes))


def run_policy(
    policy: str,
    workload: MixedEntropyWorkload,
    params: SchedulerParams,
    num_tokens: int = 2_000,
    seed: int = 20261222,
    greedy: bool = False,
) -> RunSummary:
    """Execute a decoding policy for num_tokens and return full telemetry."""
    if policy not in VALID_POLICIES:
        raise ValueError(f"Unknown policy {policy!r}; expected one of {VALID_POLICIES}")
    if num_tokens <= 0:
        raise ValueError("num_tokens must be positive")

    rng = random.Random(seed)
    budgeter = KVRollbackBudgeter(params)
    scheduler = AdaptiveTreeScheduler(params) if policy == "adaptive_budgeted_tree" else None

    tokens: list[int] = []
    target_steps = 0
    total_cost = 0.0
    total_draft_accepted = 0
    prev_tok = 0

    while len(tokens) < num_tokens:
        target_steps += 1
        pos = len(tokens)
        remaining = num_tokens - pos

        if policy == "target_only":
            t_probs, _ = workload.distributions(pos, prev_tok, greedy=greedy)
            tok = _sample_categorical(rng, t_probs)
            tokens.append(tok)
            budgeter.commit_and_reclaim([tok], draft_accepted_count=0)
            total_cost += params.cost_target_base
            prev_tok = tok
            continue

        if policy == "fixed_k2_chain":
            depth, bw = 2, 1
        elif policy == "fixed_k6_chain":
            depth, bw = 6, 1
        elif policy == "fixed_tree_d4_b2":
            depth, bw = 4, 2
        else:
            assert scheduler is not None
            cap = budgeter.max_allowed_nodes()
            depth, bw = scheduler.choose_config(cap)

        tree = _draft_tree_for_step(rng, workload, pos, prev_tok, depth, bw)
        budgeter.allocate_tail(tree.node_count)

        # Group tree nodes by depth level for sequential exact residual verification.
        by_depth: dict[int, list[tuple[int, tuple[float, ...]]]] = {}
        for node in tree.nodes:
            by_depth.setdefault(node.depth, []).append((node.token, node.proposal_probs))

        emitted: list[int] = []
        cur_prev = prev_tok
        draft_accepted = 0
        spine_trials = 0
        spine_accepts = 0
        alt_trials = 0
        alt_accepts = 0
        reached_full_spine = True

        for lvl in range(tree.depth):
            sibs = by_depth[lvl]
            t_probs, _ = workload.distributions(pos + lvl, cur_prev, greedy=greedy)
            tok, acc_sib, was_alt = verify_node_residual(rng, t_probs, sibs)
            emitted.append(tok)
            cur_prev = tok
            spine_trials += 1

            if acc_sib is None:
                if len(sibs) > 1:
                    alt_trials += 1
                reached_full_spine = False
                break

            draft_accepted += 1
            if was_alt:
                alt_trials += 1
                alt_accepts += 1
                # Alt sibling is a leaf: draw one exact bonus token from target.
                bonus_probs, _ = workload.distributions(pos + lvl + 1, cur_prev, greedy=greedy)
                bonus_tok = _sample_categorical(rng, bonus_probs)
                emitted.append(bonus_tok)
                cur_prev = bonus_tok
                reached_full_spine = False
                break
            spine_accepts += 1

        if reached_full_spine:
            bonus_probs, _ = workload.distributions(pos + tree.depth, cur_prev, greedy=greedy)
            bonus_tok = _sample_categorical(rng, bonus_probs)
            emitted.append(bonus_tok)
            cur_prev = bonus_tok

        # Trim final step cleanly to exact num_tokens while accounting full step cost/rollback.
        if len(emitted) > remaining:
            emitted = emitted[:remaining]
            draft_accepted = min(draft_accepted, len(emitted))

        rejected = budgeter.commit_and_reclaim(emitted, draft_accepted_count=draft_accepted)
        if scheduler is not None:
            scheduler.observe(spine_trials, spine_accepts, alt_trials, alt_accepts)

        tokens.extend(emitted)
        total_draft_accepted += draft_accepted
        total_cost += (
            params.cost_target_base
            + tree.node_count * (params.cost_draft_node + params.cost_verify_node)
            + rejected * params.cost_rollback_slot
        )
        prev_tok = tokens[-1]

    t_only_cost = num_tokens * params.cost_target_base
    return RunSummary(
        policy=policy,
        tokens_emitted=len(tokens),
        target_steps=target_steps,
        tokens_per_step=len(tokens) / target_steps,
        total_effective_cost=total_cost,
        effective_speedup=t_only_cost / total_cost,
        total_drafted_nodes=budgeter.total_drafted_nodes,
        total_draft_accepted=total_draft_accepted,
        draft_acceptance_rate=(
            total_draft_accepted / budgeter.total_drafted_nodes
            if budgeter.total_drafted_nodes > 0
            else 0.0
        ),
        total_rejected_slots=budgeter.total_rejected_slots,
        mean_rollback_per_step=budgeter.total_rejected_slots / target_steps,
        max_rollback_per_step=budgeter.max_rollback_per_step,
        peak_rollback_debt=budgeter.peak_rollback_debt,
        budget_exceedances=budgeter.budget_exceedances,
        committed_kv_pages=budgeter.committed_kv_pages,
        max_tail_leak=budgeter.max_tail_leak,
        tokens=tuple(tokens),
    )
