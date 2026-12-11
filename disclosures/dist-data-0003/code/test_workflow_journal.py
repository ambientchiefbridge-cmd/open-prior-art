# Copyright 2026 Ambient Chief Bridge / Open Prior Art Archive
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Deterministic unittest verification suite for fencing-token workflow journal & outbox."""
from __future__ import annotations

import dataclasses
import unittest

from benchmark import run_benchmark
from workflow_journal import (
    DeterministicWorkflowRunner,
    FencedExternalSink,
    FencedStorageBoundary,
    JournalCorruptionError,
    MonotonicLeaseCoordinator,
    StaleEpochError,
    compute_outbox_idempotency_key,
)


class TestWorkflowJournal(unittest.TestCase):
    def test_zombie_gc_stall_fenced_at_storage_and_sink(self) -> None:
        coord = MonotonicLeaseCoordinator(default_ttl_ms=400)
        storage = FencedStorageBoundary()
        sink = FencedExternalSink()

        tok_a = coord.acquire_or_takeover("wf-1", "worker-A", now_ms=0)
        assert tok_a is not None
        self.assertIsNone(coord.acquire_or_takeover("wf-1", "worker-B", now_ms=200))

        # Lease expires at 400 ms; Worker B takes over and advances fence barrier
        tok_b = coord.acquire_or_takeover("wf-1", "worker-B", now_ms=500)
        assert tok_b is not None
        self.assertGreater(tok_b.fencing_epoch, tok_a.fencing_epoch)
        storage.observe_epoch_fence("wf-1", tok_b.fencing_epoch)
        sink.observe_epoch_fence("wf-1", tok_b.fencing_epoch)

        # Zombie Worker A tries to commit at storage AND hit sink directly
        with self.assertRaises(StaleEpochError):
            storage.commit_step_and_outbox("wf-1", "worker-A", tok_a.fencing_epoch, "step-01", {"v": 99})
        with self.assertRaises(StaleEpochError):
            sink.apply(compute_outbox_idempotency_key("wf-1", "step-01"), "wf-1", "step-01", tok_a.fencing_epoch, {"v": 99})

        self.assertEqual(storage.fenced_stale_writes, 1)
        self.assertEqual(sink.stale_rejections, 1)
        self.assertEqual(len(sink.effect_executions), 0)

    def test_crash_after_commit_before_ack_replays_idempotently(self) -> None:
        coord = MonotonicLeaseCoordinator(default_ttl_ms=500)
        storage = FencedStorageBoundary()
        sink = FencedExternalSink()

        tok1 = coord.acquire_or_takeover("wf-ack", "worker-1", now_ms=0)
        assert tok1 is not None
        st1, e1, r1 = storage.commit_step_and_outbox("wf-ack", "worker-1", tok1.fencing_epoch, "s0", {"op": "charge", "n": 42}, {"done": True})
        self.assertEqual(st1, "COMMITTED")

        # Worker-1 crashes before reading ACK; worker-2 replays s0 under epoch 2
        tok2 = coord.acquire_or_takeover("wf-ack", "worker-2", now_ms=600)
        assert tok2 is not None
        st2, e2, r2 = storage.commit_step_and_outbox("wf-ack", "worker-2", tok2.fencing_epoch, "s0", {"op": "charge", "n": 42}, {"done": True})
        self.assertEqual(st2, "ALREADY_COMMITTED")
        self.assertEqual(e1.entry_hash, e2.entry_hash)
        self.assertEqual(r1.idempotency_key, r2.idempotency_key)

        storage.dispatch_outbox("wf-ack", sink, max_retries=3)
        self.assertEqual(len(sink.effect_executions), 1)
        self.assertEqual(sink.duplicate_ignores, 2)

    def test_rapid_partition_takeovers_preserve_monotonic_epoch_and_deterministic_replay(self) -> None:
        coord = MonotonicLeaseCoordinator(default_ttl_ms=100)
        storage = FencedStorageBoundary()
        sink = FencedExternalSink()
        runner = DeterministicWorkflowRunner(coord, storage, sink)
        steps = [
            (f"step-{i}", {"val": i * 10}, {f"k{i}": i})
            for i in range(5)
        ]

        epochs = []
        now = 0
        for idx in range(5):
            tok = coord.acquire_or_takeover("wf-rapid", f"w-{idx}", now_ms=now)
            assert tok is not None
            epochs.append(tok.fencing_epoch)
            runner.run_steps("wf-rapid", f"w-{idx}", tok, steps[: idx + 1])
            now += 150

        self.assertEqual(epochs, [1, 2, 3, 4, 5])
        self.assertEqual(len(sink.effect_executions), 5)
        self.assertTrue(storage.verify_journal_chain("wf-rapid"))
        done_steps, snap = storage.replay_state("wf-rapid")
        self.assertEqual(done_steps, {f"step-{i}" for i in range(5)})
        self.assertEqual(snap["k4"], 4)

    def test_sha256_journal_chain_detects_single_field_tampering(self) -> None:
        coord = MonotonicLeaseCoordinator()
        storage = FencedStorageBoundary()
        tok = coord.acquire_or_takeover("wf-tamper", "w-1", now_ms=0)
        assert tok is not None
        storage.commit_step_and_outbox("wf-tamper", "w-1", tok.fencing_epoch, "s0", {"x": 1}, {"acc": 1})
        storage.commit_step_and_outbox("wf-tamper", "w-1", tok.fencing_epoch, "s1", {"x": 2}, {"acc": 3})
        self.assertTrue(storage.verify_journal_chain("wf-tamper"))

        # Corrupt entry_hash or fencing_epoch directly on journal entry 0
        orig = storage.journals["wf-tamper"][0]
        storage.journals["wf-tamper"][0] = dataclasses.replace(orig, fencing_epoch=99)
        with self.assertRaises(JournalCorruptionError):
            storage.verify_journal_chain("wf-tamper")

    def test_lease_renewal_fails_after_eviction_or_expiry(self) -> None:
        coord = MonotonicLeaseCoordinator(default_ttl_ms=300)
        tok_a = coord.acquire_or_takeover("wf-ren", "w-A", now_ms=0)
        assert tok_a is not None
        tok_a2 = coord.renew(tok_a, now_ms=200)
        self.assertEqual(tok_a2.fencing_epoch, tok_a.fencing_epoch)
        self.assertEqual(tok_a2.expires_at_ms, 500)

        # Past expiry triggers StaleEpochError on renewal
        with self.assertRaises(StaleEpochError):
            coord.renew(tok_a2, now_ms=600)

        # Even valid-time token evicted by force takeover cannot renew
        coord.force_fence_takeover("wf-ren", "w-B", now_ms=250)
        with self.assertRaises(StaleEpochError):
            coord.renew(tok_a2, now_ms=260)

    def test_benchmark_determinism_and_zero_duplicate_guarantee(self) -> None:
        r1 = run_benchmark(seed=20261211, n_workflows=120, n_steps=8)
        r2 = run_benchmark(seed=20261211, n_workflows=120, n_steps=8)
        strip = lambda rows: [{k: v for k, v in row.items() if k != "mean_commit_us"} for row in rows]
        c1, c2 = strip(r1["results"]), strip(r2["results"])  # type: ignore[arg-type]
        self.assertEqual(c1, c2)

        unfenced, no_fence, prop = c1
        self.assertEqual(prop["duplicate_side_effects"], 0)
        self.assertEqual(prop["stale_zombie_writes_accepted"], 0)
        self.assertGreater(prop["stale_zombies_fenced"], 200)
        self.assertEqual(prop["exactly_once_workflows_pct"], 100.0)
        self.assertTrue(prop["journal_chain_valid"])
        self.assertGreater(unfenced["duplicate_side_effects"], 200)
        self.assertGreater(no_fence["stale_zombie_writes_accepted"], 100)


if __name__ == "__main__":
    unittest.main()
