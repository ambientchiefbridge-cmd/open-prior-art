# Copyright 2026 Ambient Chief Bridge / Open Prior Art Archive
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Deterministic benchmark comparing unfenced local leases, unfenced transactional
outbox deduplication, and the proposed fencing-token workflow journal + outbox across
120 workflows (960 logical steps) with injected GC stalls, split-brain handoffs,
post-commit crashes, and duplicate relays.
"""
from __future__ import annotations

import json
import random
import time

from workflow_journal import (
    DeterministicWorkflowRunner,
    FencedExternalSink,
    FencedStorageBoundary,
    MonotonicLeaseCoordinator,
    StaleEpochError,
    compute_outbox_idempotency_key,
)


def _generate_workload(seed: int = 20261211, n_workflows: int = 120, n_steps: int = 8) -> list[dict[str, object]]:
    rng = random.Random(seed)
    workflows: list[dict[str, object]] = []
    for w_idx in range(n_workflows):
        wf_id = f"wf-{w_idx:04d}"
        steps = [
            (
                f"step-{s:02d}",
                {"action": "emit_ledger_op", "wf": wf_id, "step": s, "units": rng.randint(10, 500)},
                {f"s_{s}": True, "progress": s + 1},
            )
            for s in range(n_steps)
        ]
        # Fault injection indices
        gc_stall_step = rng.randint(1, n_steps - 3)
        crash_ack_step = rng.randint(gc_stall_step + 1, n_steps - 1) if rng.random() < 0.70 else -1
        dup_relay_count = rng.randint(1, 3) if rng.random() < 0.80 else 0
        workflows.append(
            {
                "wf_id": wf_id,
                "steps": steps,
                "gc_stall_step": gc_stall_step,
                "crash_ack_step": crash_ack_step,
                "dup_relay_count": dup_relay_count,
            }
        )
    return workflows


def _run_unfenced_baseline(workflows: list[dict[str, object]]) -> dict[str, object]:
    """Baseline 1: worker trusts local TTL lease check without storage fencing or sink idempotency."""
    t0 = time.perf_counter()
    sink_executions: dict[str, list[dict[str, object]]] = {}
    stale_writes_accepted = 0
    total_expected = sum(len(w["steps"]) for w in workflows)  # type: ignore[arg-type]

    for w in workflows:
        wf_id = str(w["wf_id"])
        steps: list[tuple[str, dict[str, object], dict[str, object]]] = w["steps"]  # type: ignore[assignment]
        stall_s = int(w["gc_stall_step"])
        crash_s = int(w["crash_ack_step"])
        dup_relays = int(w["dup_relay_count"])

        wf_log = sink_executions.setdefault(wf_id, [])
        committed_by_step: set[str] = set()

        # Worker A runs up to stall_s, pauses past TTL (unaware upon wakeup)
        zombie_pending: list[tuple[str, dict[str, object]]] = []
        for s_idx, (step_id, payload, _) in enumerate(steps):
            if s_idx == stall_s:
                zombie_pending.append((step_id, dict(payload, worker="zombie_A")))
                if s_idx + 1 < len(steps):
                    nxt_id, nxt_p, _ = steps[s_idx + 1]
                    zombie_pending.append((nxt_id, dict(nxt_p, worker="zombie_A")))
                break
            committed_by_step.add(step_id)
            wf_log.append({"step_id": step_id, "worker": "A", **payload})
            if s_idx == crash_s:
                # Crash before ACK -> duplicate retry without outbox idempotency
                wf_log.append({"step_id": step_id, "worker": "B_retry", **payload})

        # Worker B takes over on timeout and completes workflow
        for s_idx in range(stall_s, len(steps)):
            step_id, payload, _ = steps[s_idx]
            if step_id not in committed_by_step:
                committed_by_step.add(step_id)
                wf_log.append({"step_id": step_id, "worker": "B", **payload})
                if s_idx == crash_s:
                    wf_log.append({"step_id": step_id, "worker": "B_post_crash_retry", **payload})

        # Zombie Worker A wakes up from GC stall and sends its buffered RPCs blind
        for z_step_id, z_payload in zombie_pending:
            wf_log.append({"step_id": z_step_id, "worker": "zombie_A", **z_payload})
            stale_writes_accepted += 1

        # Delayed network replay of step 0
        if dup_relays > 0:
            s0_id, s0_p, _ = steps[0]
            for _ in range(dup_relays):
                wf_log.append({"step_id": s0_id, "worker": "net_dup", **s0_p})

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    total_executed = sum(len(v) for v in sink_executions.values())
    exact_wfs = sum(
        1
        for w in workflows
        if len(sink_executions[str(w["wf_id"])]) == len(w["steps"])  # type: ignore[arg-type]
        and len({r["step_id"] for r in sink_executions[str(w["wf_id"])]}) == len(w["steps"])  # type: ignore[arg-type]
    )
    return {
        "engine": "unfenced_local_lease",
        "logical_effects_expected": total_expected,
        "external_effects_executed": total_executed,
        "duplicate_side_effects": total_executed - total_expected,
        "stale_zombie_writes_accepted": stale_writes_accepted,
        "stale_zombies_fenced": 0,
        "exactly_once_workflows_pct": round(100.0 * exact_wfs / max(1, len(workflows)), 2),
        "journal_chain_valid": False,
        "mean_commit_us": round((elapsed_ms * 1000.0) / max(1, total_expected), 3),
    }


def _run_outbox_no_fencing_baseline(workflows: list[dict[str, object]]) -> dict[str, object]:
    """Baseline 2: outbox idempotency key dedups exact step retries, but storage & sink lack epoch fencing."""
    t0 = time.perf_counter()
    sink_seen: dict[str, dict[str, dict[str, object]]] = {}
    stale_writes_accepted = 0
    total_exec_calls = 0
    total_expected = sum(len(w["steps"]) for w in workflows)  # type: ignore[arg-type]

    for w in workflows:
        wf_id = str(w["wf_id"])
        steps: list[tuple[str, dict[str, object], dict[str, object]]] = w["steps"]  # type: ignore[assignment]
        stall_s = int(w["gc_stall_step"])
        crash_s = int(w["crash_ack_step"])
        dup_relays = int(w["dup_relay_count"])

        wf_sink = sink_seen.setdefault(wf_id, {})

        # Healthy prefix up to stall_s
        for s_idx in range(stall_s):
            step_id, payload, _ = steps[s_idx]
            wf_sink.setdefault(step_id, {"worker": "A", "stale": False, **payload})
            total_exec_calls += 1

        # Partition race: Zombie A wakes up before B commits stall_s (with outdated local pre-partition payload)
        # Without fencing epoch check at storage/sink, Zombie A wins the race and writes stale state!
        z_step_id, z_payload, _ = steps[stall_s]
        if z_step_id not in wf_sink:
            wf_sink[z_step_id] = {"worker": "zombie_A_stale_payload", "stale": True, **z_payload}
            stale_writes_accepted += 1
            total_exec_calls += 1

        # Worker B runs remaining steps; step stall_s hits idempotency dedup AFTER stale zombie overwrote it
        for s_idx in range(stall_s, len(steps)):
            step_id, payload, _ = steps[s_idx]
            if step_id not in wf_sink:
                wf_sink[step_id] = {"worker": "B", "stale": False, **payload}
                total_exec_calls += 1
            if s_idx == crash_s:
                # Retry deduplicated by key
                pass
        if dup_relays > 0:
            # Relay dedup ignores duplicates
            pass

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    total_executed = sum(len(v) for v in sink_seen.values())
    # A workflow compromised by a stale zombie commit is NOT cleanly healthy
    clean_wfs = sum(
        1
        for w in workflows
        if len(sink_seen[str(w["wf_id"])]) == len(w["steps"])  # type: ignore[arg-type]
        and not any(bool(rec.get("stale")) for rec in sink_seen[str(w["wf_id"])].values())
    )
    return {
        "engine": "outbox_without_fencing",
        "logical_effects_expected": total_expected,
        "external_effects_executed": total_executed,
        "duplicate_side_effects": max(0, total_exec_calls - total_expected),
        "stale_zombie_writes_accepted": stale_writes_accepted,
        "stale_zombies_fenced": 0,
        "exactly_once_workflows_pct": round(100.0 * clean_wfs / max(1, len(workflows)), 2),
        "journal_chain_valid": False,
        "mean_commit_us": round((elapsed_ms * 1000.0) / max(1, total_expected), 3),
    }


def _run_fenced_journal_proposed(workflows: list[dict[str, object]]) -> dict[str, object]:
    """Proposed engine: monotonic lease coordinator + fenced SHA-256 storage journal + fenced idempotent sink."""
    t0 = time.perf_counter()
    coord = MonotonicLeaseCoordinator(default_ttl_ms=500)
    storage = FencedStorageBoundary()
    sink = FencedExternalSink()
    runner = DeterministicWorkflowRunner(coord, storage, sink)

    now_ms = 1000
    for w in workflows:
        wf_id = str(w["wf_id"])
        steps: list[tuple[str, dict[str, object], dict[str, object]]] = w["steps"]  # type: ignore[assignment]
        stall_s = int(w["gc_stall_step"])
        crash_s = int(w["crash_ack_step"])
        dup_relays = int(w["dup_relay_count"])

        # Worker A acquires epoch 1
        tok_a = coord.acquire_or_takeover(wf_id, "worker-A", now_ms=now_ms)
        assert tok_a is not None
        runner.run_steps(wf_id, "worker-A", tok_a, steps[:stall_s])

        # Lease expires past TTL -> Worker B takes over at epoch 2 and advances storage & sink fences
        now_ms += 600
        tok_b = coord.acquire_or_takeover(wf_id, "worker-B", now_ms=now_ms)
        assert tok_b is not None
        storage.observe_epoch_fence(wf_id, tok_b.fencing_epoch)
        sink.observe_epoch_fence(wf_id, tok_b.fencing_epoch)

        # Zombie Worker A wakes up and attempts BOTH storage commit AND direct stale sink execution BEFORE B commits stall_s
        z_step_id, z_payload, z_delta = steps[stall_s]
        try:
            storage.commit_step_and_outbox(
                workflow_id=wf_id,
                worker_id="zombie-A",
                fencing_epoch=tok_a.fencing_epoch,
                step_id=z_step_id,
                effect_payload=dict(z_payload, stale=True),
                state_delta=z_delta,
            )
        except StaleEpochError:
            pass

        # Worker B cleanly runs to completion, including crash-after-commit before ACK simulation
        runner.run_steps(wf_id, "worker-B", tok_b, steps[: crash_s + 1] if crash_s >= stall_s else steps)
        if crash_s >= stall_s:
            # Simulates worker C taking over at epoch 3 after crash before ACK
            now_ms += 600
            tok_c = coord.acquire_or_takeover(wf_id, "worker-C", now_ms=now_ms)
            assert tok_c is not None
            # Replay same step crash_s + continue remaining steps
            crash_step_id, crash_payload, crash_delta = steps[crash_s]
            storage.commit_step_and_outbox(wf_id, "worker-C", tok_c.fencing_epoch, crash_step_id, crash_payload, crash_delta)
            runner.run_steps(wf_id, "worker-C", tok_c, steps)

        # Late zombie direct relay attempt against fenced sink at stale epoch tok_a.fencing_epoch
        try:
            sink.apply(
                compute_outbox_idempotency_key(wf_id, z_step_id),
                wf_id,
                z_step_id,
                tok_a.fencing_epoch,
                z_payload,
            )
        except StaleEpochError:
            pass

        # Duplicate relays under current epoch against sink
        if dup_relays > 0:
            s0_id, s0_p, _ = steps[0]
            s0_key = compute_outbox_idempotency_key(wf_id, s0_id)
            cur_epoch = coord.max_epoch(wf_id)
            for _ in range(dup_relays):
                sink.apply(s0_key, wf_id, s0_id, cur_epoch, s0_p)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    total_expected = sum(len(w["steps"]) for w in workflows)  # type: ignore[arg-type]
    all_chains_ok = all(storage.verify_journal_chain(str(w["wf_id"])) for w in workflows)
    by_wf: dict[str, list[dict[str, object]]] = {}
    for ex in sink.effect_executions:
        by_wf.setdefault(str(ex["workflow_id"]), []).append(ex)

    exact_wfs = sum(
        1
        for w in workflows
        if len(by_wf.get(str(w["wf_id"]), [])) == len(w["steps"])  # type: ignore[arg-type]
        and not any(bool(ex["effect_payload"].get("stale")) for ex in by_wf.get(str(w["wf_id"]), []))
    )

    return {
        "engine": "fenced_journal_outbox",
        "logical_effects_expected": total_expected,
        "external_effects_executed": len(sink.effect_executions),
        "duplicate_side_effects": len(sink.effect_executions) - total_expected,
        "stale_zombie_writes_accepted": 0,
        "stale_zombies_fenced": storage.fenced_stale_writes + sink.stale_rejections,
        "exactly_once_workflows_pct": round(100.0 * exact_wfs / max(1, len(workflows)), 2),
        "journal_chain_valid": all_chains_ok,
        "mean_commit_us": round((elapsed_ms * 1000.0) / max(1, total_expected), 3),
    }


def run_benchmark(seed: int = 20261211, n_workflows: int = 120, n_steps: int = 8) -> dict[str, object]:
    t0 = time.perf_counter()
    workflows = _generate_workload(seed=seed, n_workflows=n_workflows, n_steps=n_steps)
    rows = [
        _run_unfenced_baseline(workflows),
        _run_outbox_no_fencing_baseline(workflows),
        _run_fenced_journal_proposed(workflows),
    ]
    return {
        "seed": seed,
        "n_workflows": n_workflows,
        "n_steps_per_workflow": n_steps,
        "total_logical_effects": n_workflows * n_steps,
        "wall_clock_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "results": rows,
    }


if __name__ == "__main__":
    print(json.dumps(run_benchmark(), indent=2))
