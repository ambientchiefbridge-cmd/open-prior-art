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
"""Continuous-batching prefill-decode scheduler with TTFT-slack preemption and KV compaction."""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import math
from typing import Optional

VALID_POLICIES: tuple[str, ...] = (
    "fcfs_no_chunk",
    "static_chunked",
    "slack_no_compact",
    "slack_preempt_compact",
)


def expected_block_checksum(req_id: int, logical_idx: int) -> str:
    """Deterministic integrity tag bound to one request's logical KV block."""
    payload = f"{req_id}:{logical_idx}".encode("ascii")
    return hashlib.blake2b(payload, digest_size=8, person=b"opa-kv09").hexdigest()


def count_contiguous_runs(blocks: list[int]) -> int:
    """Count physically contiguous runs (scatter-gather descriptors) in sorted block IDs."""
    if not blocks:
        return 0
    ordered = sorted(blocks)
    runs = 1
    for prev, cur in zip(ordered, ordered[1:]):
        if cur != prev + 1:
            runs += 1
    return runs


@dataclass(frozen=True)
class SchedulerConfig:
    """Operating bounds for the discrete-event prefill-decode serving simulator."""

    total_kv_blocks: int = 224
    block_size: int = 16
    token_budget_per_step: int = 384
    static_chunk_size: int = 192
    min_chunk_size: int = 48
    max_sg_runs_per_req: int = 4
    decode_reserve_blocks: int = 14
    max_compact_migrations_per_step: int = 12
    frag_high_watermark: float = 0.55
    max_active_prefills: int = 3
    base_step_ms: float = 3.0
    per_token_prefill_ms: float = 0.030
    per_token_decode_ms: float = 0.14
    compact_ms_per_block: float = 0.06
    decode_budget_weight: int = 6

    def __post_init__(self) -> None:
        if self.total_kv_blocks < 32:
            raise ValueError("total_kv_blocks must be >= 32")
        if self.block_size < 4:
            raise ValueError("block_size must be >= 4")
        if self.token_budget_per_step < 64:
            raise ValueError("token_budget_per_step must be >= 64")
        if self.static_chunk_size < 16 or self.static_chunk_size > self.token_budget_per_step:
            raise ValueError("static_chunk_size must be in [16, token_budget_per_step]")
        if self.min_chunk_size < 16 or self.min_chunk_size > self.token_budget_per_step:
            raise ValueError("min_chunk_size must be in [16, token_budget_per_step]")
        if self.max_sg_runs_per_req < 2:
            raise ValueError("max_sg_runs_per_req must be >= 2")
        if self.decode_reserve_blocks < 2 or self.decode_reserve_blocks >= self.total_kv_blocks:
            raise ValueError("decode_reserve_blocks must be in [2, total_kv_blocks)")
        if self.max_compact_migrations_per_step < 1:
            raise ValueError("max_compact_migrations_per_step must be >= 1")
        if self.max_active_prefills < 1:
            raise ValueError("max_active_prefills must be >= 1")
        if not (0.0 < self.frag_high_watermark < 1.0):
            raise ValueError("frag_high_watermark must be in (0, 1)")
        if self.base_step_ms <= 0.0 or self.per_token_prefill_ms <= 0.0 or self.per_token_decode_ms <= 0.0:
            raise ValueError("step timing coefficients must be > 0")
        if self.compact_ms_per_block < 0.0:
            raise ValueError("compact_ms_per_block must be >= 0")


@dataclass(frozen=True)
class InferenceRequest:
    """Immutable specification of one incoming LLM inference request."""

    req_id: int
    arrival_ms: float
    prompt_len: int
    decode_len: int
    ttft_slo_ms: float
    tpot_slo_ms: float
    is_short: bool


@dataclass
class _ActiveState:
    req: InferenceRequest
    prefill_done: int = 0
    decode_done: int = 0
    status: str = "waiting"  # waiting, paused_prefill, prefilling, decoding, completed
    first_token_ms: Optional[float] = None
    finish_ms: Optional[float] = None
    last_step_ms: float = 0.0
    evictions: int = 0
    preemptions: int = 0
    allocated_blocks: int = 0
    sg_limit_misses: int = 0
    rejected_oversized: bool = False
    tpot_samples: list[float] = field(default_factory=list)


class KVBlockPool:
    """Paged physical KV arena enforcing RDMA scatter-gather run ceilings and live compaction."""

    def __init__(self, total_blocks: int, max_sg_runs_per_req: int) -> None:
        self.total_blocks = total_blocks
        self.max_sg_runs_per_req = max_sg_runs_per_req
        self.slots: list[Optional[tuple[int, int, str]]] = [None] * total_blocks
        self.req_blocks: dict[int, list[int]] = {}
        self.total_migrations = 0

    def free_count(self) -> int:
        return sum(1 for s in self.slots if s is None)

    def _free_runs(self) -> list[list[int]]:
        runs: list[list[int]] = []
        cur: list[int] = []
        for idx, slot in enumerate(self.slots):
            if slot is None:
                cur.append(idx)
            elif cur:
                runs.append(cur)
                cur = []
        if cur:
            runs.append(cur)
        return runs

    def largest_free_run(self) -> int:
        runs = self._free_runs()
        return max((len(r) for r in runs), default=0)

    def fragmentation_ratio(self) -> float:
        free = self.free_count()
        if free == 0:
            return 0.0
        return 1.0 - (self.largest_free_run() / free)

    def blocks_for_req(self, req_id: int) -> int:
        return len(self.req_blocks.get(req_id, ()))

    def allocate_blocks(self, req_id: int, count: int) -> tuple[bool, str]:
        """Atomically allocate `count` logical blocks respecting max_sg_runs_per_req."""
        if count <= 0:
            return True, "ok"
        if self.free_count() < count:
            return False, "no_free"

        existing = list(self.req_blocks.get(req_id, []))
        existing_set = set(existing)
        chosen: list[int] = []
        remaining = count

        # 1. Prefer free blocks immediately adjacent to this request's existing physical blocks.
        if existing:
            neighbors: set[int] = set()
            for blk in existing:
                if blk > 0 and self.slots[blk - 1] is None:
                    neighbors.add(blk - 1)
                if blk + 1 < self.total_blocks and self.slots[blk + 1] is None:
                    neighbors.add(blk + 1)
            for nb in sorted(neighbors):
                if remaining == 0:
                    break
                if nb not in existing_set and nb not in chosen:
                    chosen.append(nb)
                    remaining -= 1

        # 2. Fill remaining demand from best-fit or largest contiguous free runs.
        if remaining > 0:
            chosen_set = set(chosen)
            avail_runs: list[list[int]] = []
            cur: list[int] = []
            for idx, slot in enumerate(self.slots):
                if slot is None and idx not in chosen_set:
                    cur.append(idx)
                elif cur:
                    avail_runs.append(cur)
                    cur = []
            if cur:
                avail_runs.append(cur)

            fitting = [r for r in avail_runs if len(r) >= remaining]
            if fitting:
                best = min(fitting, key=lambda r: (len(r), r[0]))
                chosen.extend(best[:remaining])
                remaining = 0
            else:
                for run in sorted(avail_runs, key=lambda r: (-len(r), r[0])):
                    take = min(remaining, len(run))
                    chosen.extend(run[:take])
                    remaining -= take
                    if remaining == 0:
                        break

        if remaining > 0:
            return False, "no_free"

        combined = existing + chosen
        if count_contiguous_runs(combined) > self.max_sg_runs_per_req:
            return False, "frag_sg_limit"

        start_logical = len(existing)
        for offset, phys_idx in enumerate(chosen):
            logical_idx = start_logical + offset
            self.slots[phys_idx] = (req_id, logical_idx, expected_block_checksum(req_id, logical_idx))
        self.req_blocks[req_id] = combined
        return True, "ok"

    def free_req(self, req_id: int) -> int:
        blocks = self.req_blocks.pop(req_id, None)
        if not blocks:
            return 0
        for phys_idx in blocks:
            self.slots[phys_idx] = None
        return len(blocks)

    def compact_bounded(self, max_migrations: int) -> int:
        """Relocate up to `max_migrations` high-index live blocks into lowest free slots."""
        if max_migrations <= 0:
            return 0
        moved = 0
        left = 0
        right = self.total_blocks - 1
        while moved < max_migrations and left < right:
            while left < right and self.slots[left] is not None:
                left += 1
            while left < right and self.slots[right] is None:
                right -= 1
            if left >= right:
                break
            payload = self.slots[right]
            assert payload is not None
            req_id, logical_idx, checksum = payload
            self.slots[left] = (req_id, logical_idx, checksum)
            self.slots[right] = None
            self.req_blocks[req_id][logical_idx] = left
            moved += 1
            left += 1
            right -= 1
        self.total_migrations += moved
        return moved

    def defragment_request(self, req_id: int, max_migrations: int) -> int:
        """Coalesce one fragmented request into a single contiguous run within migration budget."""
        blocks = self.req_blocks.get(req_id)
        if not blocks or max_migrations <= 0:
            return 0
        if count_contiguous_runs(blocks) <= 1:
            return 0
        k = len(blocks)
        if k > self.total_blocks:
            return 0
        # 1. If a contiguous free run already fits all k blocks, relocate straight into it.
        free_runs = [r for r in self._free_runs() if len(r) >= k]
        if free_runs:
            target_run = min(free_runs, key=lambda r: (len(r), r[0]))
            moved = 0
            for logical_idx, src in enumerate(list(blocks)):
                if moved >= max_migrations:
                    break
                dst = target_run[logical_idx]
                payload = self.slots[src]
                assert payload is not None
                self.slots[dst] = payload
                self.slots[src] = None
                self.req_blocks[req_id][logical_idx] = dst
                moved += 1
            self.total_migrations += moved
            return moved
        # 2. Otherwise pick the window minimizing displaced blocks and swap-coalesce in-place.
        req_set = set(blocks)
        best_start = 0
        best_hits = -1
        for start in range(self.total_blocks - k + 1):
            hits = sum(1 for p in range(start, start + k) if p in req_set)
            if hits > best_hits:
                best_hits = hits
                best_start = start
        outside = [p for p in blocks if not (best_start <= p < best_start + k)]
        moved = 0
        out_idx = 0
        for dst in range(best_start, best_start + k):
            if out_idx >= len(outside) or moved + 2 > max_migrations:
                break
            cur_slot = self.slots[dst]
            if cur_slot is not None and cur_slot[0] == req_id:
                continue
            src = outside[out_idx]
            out_idx += 1
            src_payload = self.slots[src]
            assert src_payload is not None
            s_req, s_log, _ = src_payload
            if cur_slot is None:
                if moved + 1 > max_migrations:
                    break
                self.slots[dst] = src_payload
                self.slots[src] = None
                self.req_blocks[s_req][s_log] = dst
                moved += 1
            else:
                d_req, d_log, _ = cur_slot
                self.slots[dst] = src_payload
                self.slots[src] = cur_slot
                self.req_blocks[s_req][s_log] = dst
                self.req_blocks[d_req][d_log] = src
                moved += 2
        self.total_migrations += moved
        return moved

    def verify_integrity(self) -> int:
        """Verify zero duplicate ownership, exact bijection, and exact block checksums."""
        errors = 0
        seen: set[int] = set()
        for req_id, blocks in self.req_blocks.items():
            for logical_idx, phys_idx in enumerate(blocks):
                if phys_idx < 0 or phys_idx >= self.total_blocks or phys_idx in seen:
                    errors += 1
                    continue
                seen.add(phys_idx)
                slot = self.slots[phys_idx]
                if slot is None:
                    errors += 1
                    continue
                s_req, s_log, s_chk = slot
                if s_req != req_id or s_log != logical_idx or s_chk != expected_block_checksum(req_id, logical_idx):
                    errors += 1
        for idx, slot in enumerate(self.slots):
            if slot is not None and idx not in seen:
                errors += 1
        return errors


@dataclass(frozen=True)
class SimulationMetrics:
    """Quantitative metrics returned for one scheduling policy run."""

    policy: str
    total_reqs: int
    completed_reqs: int
    rejected_oversized: int
    total_time_ms: float
    goodput_rps: float
    slo_attainment_pct: float
    p50_ttft_ms: float
    p99_ttft_ms: float
    short_p99_ttft_ms: float
    p99_tpot_ms: float
    kv_evictions: int
    prefill_preemptions: int
    sg_limit_misses: int
    compaction_migrations: int
    peak_frag_ratio: float
    deadlock_events: int
    kv_integrity_errors: int
    leaked_blocks: int


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return ordered[idx]


def _blocks_needed(total_tokens: int, block_size: int) -> int:
    return (total_tokens + block_size - 1) // block_size


def _ensure_blocks(pool: KVBlockPool, st: _ActiveState, target_tokens: int, block_size: int) -> tuple[bool, str]:
    needed = _blocks_needed(target_tokens, block_size)
    delta = needed - st.allocated_blocks
    if delta <= 0:
        return True, "ok"
    ok, reason = pool.allocate_blocks(st.req.req_id, delta)
    if ok:
        st.allocated_blocks = needed
    elif reason == "frag_sg_limit":
        st.sg_limit_misses += 1
    return ok, reason


def _evict_state(pool: KVBlockPool, st: _ActiveState) -> None:
    pool.free_req(st.req.req_id)
    st.allocated_blocks = 0
    st.prefill_done = 0
    st.decode_done = 0
    st.first_token_ms = None
    st.tpot_samples.clear()
    st.status = "waiting"
    st.evictions += 1


def _ttft_slack(st: _ActiveState, now_ms: float, avail_prefill_tok: int, est_step_ms: float, cfg: SchedulerConfig) -> float:
    rem_tokens = max(1, st.req.prompt_len - st.prefill_done)
    eff_rate = max(cfg.min_chunk_size, avail_prefill_tok)
    est_rem_ms = (rem_tokens / eff_rate) * est_step_ms
    deadline = st.req.arrival_ms + st.req.ttft_slo_ms
    return deadline - now_ms - est_rem_ms


def run_simulation(policy: str, requests: list[InferenceRequest], cfg: SchedulerConfig) -> SimulationMetrics:
    """Run deterministic discrete-event continuous-batching simulation for one policy."""
    if policy not in VALID_POLICIES:
        raise ValueError(f"Unknown policy {policy!r}; expected one of {VALID_POLICIES}")

    ordered_reqs = sorted(requests, key=lambda r: (r.arrival_ms, r.req_id))
    pool = KVBlockPool(cfg.total_kv_blocks, cfg.max_sg_runs_per_req)
    states: dict[int, _ActiveState] = {r.req_id: _ActiveState(req=r) for r in ordered_reqs}
    next_arrival = 0
    active_ids: list[int] = []
    now_ms = 0.0
    total_evictions = 0
    total_preemptions = 0
    deadlock_events = 0
    peak_frag = 0.0
    max_integrity_errors = 0
    prev_step_ms = cfg.base_step_ms + 8.0
    active_fcfs_prefill_id: Optional[int] = None
    last_prefill_ids: set[int] = set()
    max_steps = max(20_000, len(ordered_reqs) * 400)
    steps = 0

    while (next_arrival < len(ordered_reqs) or active_ids) and steps < max_steps:
        steps += 1
        # Admit newly arrived requests.
        while next_arrival < len(ordered_reqs) and ordered_reqs[next_arrival].arrival_ms <= now_ms:
            req = ordered_reqs[next_arrival]
            next_arrival += 1
            st = states[req.req_id]
            # Reject requests whose full prompt + decode strictly exceeds physical pool capacity.
            if _blocks_needed(req.prompt_len + req.decode_len, cfg.block_size) > cfg.total_kv_blocks:
                st.rejected_oversized = True
                st.status = "completed"
                continue
            active_ids.append(req.req_id)

        if not active_ids:
            if next_arrival < len(ordered_reqs):
                now_ms = max(now_ms, ordered_reqs[next_arrival].arrival_ms)
                continue
            break

        # Prune completed requests defensively.
        active_ids = [rid for rid in active_ids if states[rid].status != "completed"]
        if not active_ids:
            continue

        decoding = [states[rid] for rid in active_ids if states[rid].status == "decoding"]
        prefill_pool = [states[rid] for rid in active_ids if states[rid].status in ("waiting", "paused_prefill", "prefilling")]

        migrations_this_step = 0
        frag_now = pool.fragmentation_ratio()
        if frag_now > peak_frag:
            peak_frag = frag_now

        # Proactive bounded live compaction under high fragmentation.
        if (
            policy == "slack_preempt_compact"
            and frag_now >= cfg.frag_high_watermark
            and pool.free_count() > 0
            and pool.largest_free_run() < max(4, cfg.decode_reserve_blocks // 2)
        ):
            migrations_this_step += pool.compact_bounded(cfg.max_compact_migrations_per_step)
            err_cnt = pool.verify_integrity()
            if err_cnt > max_integrity_errors:
                max_integrity_errors = err_cnt

        prefill_tokens_this_step = 0
        decode_tokens_this_step = 0
        cur_prefill_ids: set[int] = set()
        saw_sg_miss = False
        token_budget = cfg.token_budget_per_step

        if policy == "fcfs_no_chunk":
            # Monolithic head-of-line prefill blocks decode and shorter later arrivals.
            if active_fcfs_prefill_id is not None and states[active_fcfs_prefill_id].status != "prefilling":
                active_fcfs_prefill_id = None
            if active_fcfs_prefill_id is None and prefill_pool:
                head = min(prefill_pool, key=lambda s: (s.req.arrival_ms, s.req.req_id))
                need_full = _blocks_needed(head.req.prompt_len + head.req.decode_len, cfg.block_size)
                # Monolithic FCFS waits for prompt+decode capacity when active decodes are running.
                if (not decoding) or pool.free_count() >= need_full:
                    ok, reason = _ensure_blocks(pool, head, head.req.prompt_len, cfg.block_size)
                    if ok:
                        head.status = "prefilling"
                        active_fcfs_prefill_id = head.req.req_id
                    elif reason == "frag_sg_limit":
                        saw_sg_miss = True
            if active_fcfs_prefill_id is not None:
                head = states[active_fcfs_prefill_id]
                take = min(token_budget, head.req.prompt_len - head.prefill_done)
                head.prefill_done += take
                prefill_tokens_this_step += take
                token_budget -= take
                cur_prefill_ids.add(head.req.req_id)
                if head.prefill_done >= head.req.prompt_len:
                    head.status = "decoding"
                    head.first_token_ms = now_ms
                    head.last_step_ms = now_ms
                    head.decode_done = 1
                    active_fcfs_prefill_id = None
                    if head.decode_done >= head.req.decode_len:
                        head.finish_ms = now_ms
                        head.status = "completed"
                        pool.free_req(head.req.req_id)
            else:
                # Advance decodes when no head-of-line prefill is running.
                for st in sorted(decoding, key=lambda s: (s.req.arrival_ms, s.req.req_id)):
                    if token_budget <= 0:
                        break
                    ok, reason = _ensure_blocks(pool, st, st.req.prompt_len + st.decode_done + 1, cfg.block_size)
                    if not ok:
                        if reason == "frag_sg_limit":
                            saw_sg_miss = True
                        continue
                    st.decode_done += 1
                    decode_tokens_this_step += 1
                    token_budget -= 1
                    if st.first_token_ms is not None:
                        st.tpot_samples.append(max(0.0, now_ms - st.last_step_ms))
                    st.last_step_ms = now_ms
                    if st.decode_done >= st.req.decode_len:
                        st.finish_ms = now_ms
                        st.status = "completed"
                        pool.free_req(st.req.req_id)
        else:
            # 1. Decode-first scheduling protects TPOT / ITL stability.
            active_decoding = sorted(decoding, key=lambda s: (s.req.arrival_ms, s.req.req_id))
            for st in active_decoding:
                if token_budget <= 0:
                    break
                ok, reason = _ensure_blocks(pool, st, st.req.prompt_len + st.decode_done + 1, cfg.block_size)
                if not ok:
                    if reason == "frag_sg_limit":
                        saw_sg_miss = True
                        if policy == "slack_preempt_compact" and migrations_this_step < cfg.max_compact_migrations_per_step:
                            budget_m = cfg.max_compact_migrations_per_step - migrations_this_step
                            moved = pool.defragment_request(st.req.req_id, budget_m)
                            if moved == 0:
                                moved = pool.compact_bounded(budget_m)
                            migrations_this_step += moved
                            ok, _ = _ensure_blocks(pool, st, st.req.prompt_len + st.decode_done + 1, cfg.block_size)
                        if not ok:
                            continue
                    else:
                        continue
                st.decode_done += 1
                decode_tokens_this_step += 1
                token_budget -= 1
                if st.first_token_ms is not None:
                    st.tpot_samples.append(max(0.0, now_ms - st.last_step_ms))
                st.last_step_ms = now_ms
                if st.decode_done >= st.req.decode_len:
                    st.finish_ms = now_ms
                    st.status = "completed"
                    pool.free_req(st.req.req_id)

            # 2. Chunked prefill admission and ordering.
            still_decoding = sum(1 for rid in active_ids if states[rid].status == "decoding")
            reserve = cfg.decode_reserve_blocks if still_decoding > 0 else 0
            if policy == "static_chunked":
                cand_prefills = sorted(prefill_pool, key=lambda s: (s.req.arrival_ms, s.req.req_id))
                chunk_cap = cfg.static_chunk_size
            else:
                avail_prefill = max(cfg.min_chunk_size, token_budget)
                cand_prefills = sorted(
                    prefill_pool,
                    key=lambda s: (
                        _ttft_slack(s, now_ms, avail_prefill, prev_step_ms, cfg),
                        0 if s.req.is_short else 1,
                        s.req.arrival_ms,
                        s.req.req_id,
                    ),
                )
                chunk_cap = max(cfg.min_chunk_size, cfg.token_budget_per_step - still_decoding * cfg.decode_budget_weight)

            for st in cand_prefills:
                if token_budget <= 0:
                    break
                rem_prompt = st.req.prompt_len - st.prefill_done
                if rem_prompt <= 0:
                    continue
                is_new = st.allocated_blocks == 0
                in_flight_prefills = sum(
                    1 for s in prefill_pool if s.allocated_blocks > 0 and s.status in ("paused_prefill", "prefilling")
                )
                # Admission cap prevents unbounded paused_prefill sets from exhausting the KV pool.
                if is_new:
                    cap_limit = cfg.max_active_prefills
                    if policy != "static_chunked" and st.req.is_short:
                        cap_limit += 1
                    if in_flight_prefills >= cap_limit:
                        continue
                    needed_prompt_est = _blocks_needed(st.req.prompt_len, cfg.block_size)
                    if (still_decoding > 0 or in_flight_prefills > 0) and policy != "static_chunked":
                        if pool.free_count() < reserve + min(needed_prompt_est, _blocks_needed(chunk_cap, cfg.block_size)):
                            continue
                take = min(token_budget, chunk_cap, rem_prompt)
                target_tok = st.prefill_done + take
                needed_new = _blocks_needed(target_tok, cfg.block_size) - st.allocated_blocks
                # Reserve decode continuation headroom so active decodes cannot deadlock.
                if policy != "static_chunked" and still_decoding > 0 and needed_new > 0 and is_new:
                    if pool.free_count() - needed_new < reserve:
                        continue
                ok, reason = _ensure_blocks(pool, st, target_tok, cfg.block_size)
                if not ok:
                    if reason == "frag_sg_limit":
                        saw_sg_miss = True
                        if policy == "slack_preempt_compact" and migrations_this_step < cfg.max_compact_migrations_per_step:
                            budget_m = cfg.max_compact_migrations_per_step - migrations_this_step
                            moved = pool.defragment_request(st.req.req_id, budget_m)
                            if moved == 0:
                                moved = pool.compact_bounded(budget_m)
                            migrations_this_step += moved
                            ok2, _ = _ensure_blocks(pool, st, target_tok, cfg.block_size)
                            if not ok2:
                                continue
                        else:
                            continue
                    else:
                        continue
                st.prefill_done += take
                prefill_tokens_this_step += take
                token_budget -= take
                st.status = "prefilling"
                cur_prefill_ids.add(st.req.req_id)
                if st.prefill_done >= st.req.prompt_len:
                    st.status = "decoding"
                    st.first_token_ms = now_ms
                    st.last_step_ms = now_ms
                    st.decode_done = 1
                    still_decoding += 1
                    if st.decode_done >= st.req.decode_len:
                        st.finish_ms = now_ms
                        st.status = "completed"
                        pool.free_req(st.req.req_id)
                        still_decoding -= 1

            # Mark previously running prefills that yielded this step as paused_prefill (retaining KV).
            if policy in ("slack_no_compact", "slack_preempt_compact"):
                for prev_id in last_prefill_ids:
                    if prev_id not in cur_prefill_ids and states[prev_id].status == "prefilling":
                        states[prev_id].status = "paused_prefill"
                        states[prev_id].preemptions += 1
                        total_preemptions += 1

        # Recovery on stall / fragmentation miss without forward progress.
        if prefill_tokens_this_step == 0 and decode_tokens_this_step == 0:
            if policy == "slack_preempt_compact" and saw_sg_miss and migrations_this_step == 0 and pool.free_count() > 0:
                moved = pool.compact_bounded(cfg.max_compact_migrations_per_step)
                migrations_this_step += moved
            if migrations_this_step == 0 and active_ids:
                # Evict lowest-progress paused/waiting/prefilling request first, else newest decode.
                evict_cands = [states[rid] for rid in active_ids if states[rid].allocated_blocks > 0]
                if evict_cands:
                    victim = min(
                        evict_cands,
                        key=lambda s: (
                            0 if s.status in ("paused_prefill", "prefilling") else 1,
                            s.prefill_done + s.decode_done,
                            -s.allocated_blocks,
                            -s.req.arrival_ms,
                        ),
                    )
                    _evict_state(pool, victim)
                    total_evictions += 1
                    if active_fcfs_prefill_id == victim.req.req_id:
                        active_fcfs_prefill_id = None
                    if policy == "slack_preempt_compact" and pool.free_count() > 0:
                        migrations_this_step += pool.compact_bounded(cfg.max_compact_migrations_per_step)
                else:
                    deadlock_events += 1
                    break

        step_ms = (
            cfg.base_step_ms
            + cfg.per_token_prefill_ms * prefill_tokens_this_step
            + cfg.per_token_decode_ms * decode_tokens_this_step
            + cfg.compact_ms_per_block * migrations_this_step
        )
        # Re-stamp first_token_ms / finish_ms to step completion edge for newly finished tokens.
        now_ms += step_ms
        prev_step_ms = step_ms
        last_prefill_ids = cur_prefill_ids
        frag_after = pool.fragmentation_ratio()
        if frag_after > peak_frag:
            peak_frag = frag_after
        if migrations_this_step > 0:
            err_cnt = pool.verify_integrity()
            if err_cnt > max_integrity_errors:
                max_integrity_errors = err_cnt

    completed = [s for s in states.values() if s.status == "completed" and not s.rejected_oversized]
    rejected_oversized = sum(1 for s in states.values() if s.rejected_oversized)
    ttfts = [(s.first_token_ms - s.req.arrival_ms) for s in completed if s.first_token_ms is not None]
    short_ttfts = [
        (s.first_token_ms - s.req.arrival_ms)
        for s in completed
        if s.first_token_ms is not None and s.req.is_short
    ]
    tpots: list[float] = []
    slo_ok = 0
    for s in completed:
        ttft = (s.first_token_ms - s.req.arrival_ms) if s.first_token_ms is not None else math.inf
        avg_tpot = (sum(s.tpot_samples) / len(s.tpot_samples)) if s.tpot_samples else 0.0
        tpots.extend(s.tpot_samples)
        if ttft <= s.req.ttft_slo_ms and avg_tpot <= s.req.tpot_slo_ms:
            slo_ok += 1

    total_time_s = max(now_ms / 1000.0, 1e-6)
    leaked_blocks = sum(1 for slot in pool.slots if slot is not None)
    final_integrity_errors = max(max_integrity_errors, pool.verify_integrity())

    return SimulationMetrics(
        policy=policy,
        total_reqs=len(ordered_reqs),
        completed_reqs=len(completed),
        rejected_oversized=rejected_oversized,
        total_time_ms=round(now_ms, 2),
        goodput_rps=round(slo_ok / total_time_s, 3),
        slo_attainment_pct=round((slo_ok / max(1, len(completed))) * 100.0, 2),
        p50_ttft_ms=round(_percentile(ttfts, 50.0), 2),
        p99_ttft_ms=round(_percentile(ttfts, 99.0), 2),
        short_p99_ttft_ms=round(_percentile(short_ttfts, 99.0), 2),
        p99_tpot_ms=round(_percentile(tpots, 99.0), 2),
        kv_evictions=total_evictions,
        prefill_preemptions=total_preemptions,
        sg_limit_misses=sum(s.sg_limit_misses for s in states.values()),
        compaction_migrations=pool.total_migrations,
        peak_frag_ratio=round(peak_frag, 3),
        deadlock_events=deadlock_events,
        kv_integrity_errors=final_integrity_errors,
        leaked_blocks=leaked_blocks,
    )
