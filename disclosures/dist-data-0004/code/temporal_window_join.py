# Copyright 2026 Ambient Chief Bridge / Open Prior Art Archive
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Memory-bounded streaming temporal window join combining adaptive empirical
lateness-quantile watermark slack control with epoch-disjoint spill-sorted
key-range buckets and O(1)-RAM streaming merge execution.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
import os
from pathlib import Path
import tempfile
from typing import Iterable, Iterator, Sequence


def clamp(val: float, lo: float, hi: float) -> float:
    return lo if val < lo else (hi if val > hi else val)


@dataclass(frozen=True)
class StreamEvent:
    side: str       # "L" or "R"
    key: int
    event_ts: float
    seq_id: int
    payload: str = ""


@dataclass(frozen=True)
class JoinConfig:
    w_before_s: float = 5.0
    w_after_s: float = 5.0
    max_in_mem_records: int = 600
    num_buckets: int = 16
    key_space: int = 200
    target_quantile: float = 0.98
    lateness_window: int = 256
    min_slack_s: float = 0.5
    max_slack_s: float = 35.0
    ewma_up: float = 0.35
    ewma_down: float = 0.08
    slack_margin: float = 1.15
    adaptive_slack: bool = True
    fixed_slack_s: float = 2.0
    allow_spill: bool = True


@dataclass(frozen=True)
class SpillRunMeta:
    path: Path
    min_ts: float
    max_ts: float
    count: int


class AdaptiveWatermarkController:
    """Tracks per-stream event-time maxima and adjusts watermark slack from empirical
    lateness quantiles using asymmetric rise/decay EWMA smoothing.
    """

    def __init__(self, cfg: JoinConfig) -> None:
        self.cfg = cfg
        self.max_ts_l = float("-inf")
        self.max_ts_r = float("-inf")
        self.watermark = float("-inf")
        self.lateness_buf: deque[float] = deque(maxlen=cfg.lateness_window)
        self.current_slack = cfg.min_slack_s if cfg.adaptive_slack else cfg.fixed_slack_s

    def observe(self, side: str, event_ts: float) -> float:
        c = self.cfg
        if side == "L":
            prev_max = self.max_ts_l
            if event_ts > self.max_ts_l:
                self.max_ts_l = event_ts
        else:
            prev_max = self.max_ts_r
            if event_ts > self.max_ts_r:
                self.max_ts_r = event_ts

        if math.isfinite(prev_max):
            lateness = max(0.0, prev_max - event_ts)
            self.lateness_buf.append(lateness)

        if c.adaptive_slack and len(self.lateness_buf) >= 16:
            ordered = sorted(self.lateness_buf)
            q_idx = min(len(ordered) - 1, int(math.ceil(c.target_quantile * len(ordered))) - 1)
            q_val = ordered[max(0, q_idx)] * c.slack_margin
            alpha = c.ewma_up if q_val > self.current_slack else c.ewma_down
            self.current_slack = clamp(
                (1.0 - alpha) * self.current_slack + alpha * q_val,
                c.min_slack_s,
                c.max_slack_s,
            )

        if math.isfinite(self.max_ts_l) and math.isfinite(self.max_ts_r):
            cand_w = min(self.max_ts_l, self.max_ts_r) - self.current_slack
            if cand_w > self.watermark:
                self.watermark = cand_w
        return self.watermark


def _write_sorted_run(path: Path, events: Sequence[StreamEvent]) -> SpillRunMeta:
    min_ts = float("inf")
    max_ts = float("-inf")
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for ev in events:
            if ev.event_ts < min_ts:
                min_ts = ev.event_ts
            if ev.event_ts > max_ts:
                max_ts = ev.event_ts
            fh.write(f"{ev.key}\t{ev.event_ts:.9f}\t{ev.seq_id}\n")
    return SpillRunMeta(path=path, min_ts=min_ts, max_ts=max_ts, count=len(events))


def _iter_run_records(path: Path, side: str) -> Iterator[StreamEvent]:
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            yield StreamEvent(side=side, key=int(parts[0]), event_ts=float(parts[1]), seq_id=int(parts[2]))


def _merge_join_sorted_l_r(
    left_iter: Iterable[StreamEvent],
    right_iter: Iterable[StreamEvent],
    w_before_s: float,
    w_after_s: float,
    out_pairs: list[tuple[int, int]],
) -> None:
    """Two-pointer streaming temporal join over two streams sorted by (key, event_ts, seq_id).

    Match condition: l.key == r.key and (l.event_ts - w_before_s) <= r.event_ts <= (l.event_ts + w_after_s).
    """
    r_it = iter(right_iter)
    cur_r: StreamEvent | None = next(r_it, None)
    win: deque[StreamEvent] = deque()
    win_key: int | None = None

    def advance_r() -> StreamEvent | None:
        return next(r_it, None)

    for l in left_iter:
        lo_ts = l.event_ts - w_before_s
        hi_ts = l.event_ts + w_after_s

        if win_key is not None and win_key < l.key:
            win.clear()
            win_key = None

        while cur_r is not None and (cur_r.key < l.key or (cur_r.key == l.key and cur_r.event_ts < lo_ts)):
            cur_r = advance_r()

        while cur_r is not None and cur_r.key == l.key and cur_r.event_ts <= hi_ts:
            win.append(cur_r)
            win_key = l.key
            cur_r = advance_r()

        while win and (win[0].key != l.key or win[0].event_ts < lo_ts):
            win.popleft()

        for r in win:
            out_pairs.append((l.seq_id, r.seq_id))


class SpillableTemporalWindowJoin:
    """Memory-bounded streaming temporal join with adaptive watermark slack and
    epoch-disjoint spill-sorted key-range buckets.
    """

    def __init__(self, cfg: JoinConfig | None = None) -> None:
        self.cfg = cfg or JoinConfig()
        self.wm = AdaptiveWatermarkController(self.cfg)
        self._tmp_dir = tempfile.TemporaryDirectory(prefix="opa-tjoin-")
        self._run_seq = 0
        self.hot_l: list[list[StreamEvent]] = [[] for _ in range(self.cfg.num_buckets)]
        self.hot_r: list[list[StreamEvent]] = [[] for _ in range(self.cfg.num_buckets)]
        self.runs_l: list[list[SpillRunMeta]] = [[] for _ in range(self.cfg.num_buckets)]
        self.runs_r: list[list[SpillRunMeta]] = [[] for _ in range(self.cfg.num_buckets)]
        self.bucket_activity: list[int] = [0 for _ in range(self.cfg.num_buckets)]
        self.in_mem_records = 0
        self.peak_in_mem_records = 0
        self.accepted_events = 0
        self.late_drops = 0
        self.spill_runs_created = 0
        self.spill_runs_reclaimed = 0
        self.matches: list[tuple[int, int]] = []
        self._closed = False

    def close(self) -> None:
        if not self._closed:
            self._tmp_dir.cleanup()
            self._closed = True

    def __enter__(self) -> "SpillableTemporalWindowJoin":
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()

    def _bucket_for(self, key: int) -> int:
        b = (key * self.cfg.num_buckets) // max(1, self.cfg.key_space)
        return 0 if b < 0 else (self.cfg.num_buckets - 1 if b >= self.cfg.num_buckets else b)

    def _join_slice_against_runs(self, side: str, sorted_ev: list[StreamEvent], bucket: int) -> None:
        if not sorted_ev:
            return
        min_q = min(e.event_ts for e in sorted_ev)
        max_q = max(e.event_ts for e in sorted_ev)
        c = self.cfg
        if side == "L":
            for run in self.runs_r[bucket]:
                if run.max_ts < min_q - c.w_before_s or run.min_ts > max_q + c.w_after_s:
                    continue
                _merge_join_sorted_l_r(
                    sorted_ev,
                    _iter_run_records(run.path, "R"),
                    c.w_before_s,
                    c.w_after_s,
                    self.matches,
                )
        else:
            for run in self.runs_l[bucket]:
                if run.max_ts < min_q - c.w_after_s or run.min_ts > max_q + c.w_before_s:
                    continue
                _merge_join_sorted_l_r(
                    _iter_run_records(run.path, "L"),
                    sorted_ev,
                    c.w_before_s,
                    c.w_after_s,
                    self.matches,
                )

    def _reclaim_expired_hot_and_runs(self) -> None:
        w = self.wm.watermark
        if not math.isfinite(w):
            return
        c = self.cfg
        for b in range(c.num_buckets):
            # Evict expired hot records ONLY after joining them against overlapping runs
            if self.hot_l[b]:
                exp_l = [e for e in self.hot_l[b] if e.event_ts + c.w_after_s < w]
                if exp_l:
                    if self.runs_r[b]:
                        exp_l.sort(key=lambda e: (e.key, e.event_ts, e.seq_id))
                        self._join_slice_against_runs("L", exp_l, b)
                    self.hot_l[b] = [e for e in self.hot_l[b] if e.event_ts + c.w_after_s >= w]
                    self.in_mem_records -= len(exp_l)

            if self.hot_r[b]:
                exp_r = [e for e in self.hot_r[b] if e.event_ts + c.w_before_s < w]
                if exp_r:
                    if self.runs_l[b]:
                        exp_r.sort(key=lambda e: (e.key, e.event_ts, e.seq_id))
                        self._join_slice_against_runs("R", exp_r, b)
                    self.hot_r[b] = [e for e in self.hot_r[b] if e.event_ts + c.w_before_s >= w]
                    self.in_mem_records -= len(exp_r)

            # Unlink disk runs strictly expired relative to BOTH future arrivals AND current hot RAM
            max_hot_r_check = max((e.event_ts for e in self.hot_r[b]), default=float("inf"))
            kept_l: list[SpillRunMeta] = []
            for run in self.runs_l[b]:
                if run.max_ts + c.w_after_s < w and (not self.hot_r[b] or min(e.event_ts for e in self.hot_r[b]) > run.max_ts + c.w_after_s):
                    try:
                        os.unlink(run.path)
                    except OSError:
                        pass
                    self.spill_runs_reclaimed += 1
                else:
                    kept_l.append(run)
            self.runs_l[b] = kept_l
            del max_hot_r_check

            kept_r: list[SpillRunMeta] = []
            for run in self.runs_r[b]:
                if run.max_ts + c.w_before_s < w and (not self.hot_l[b] or min(e.event_ts for e in self.hot_l[b]) > run.max_ts + c.w_before_s):
                    try:
                        os.unlink(run.path)
                    except OSError:
                        pass
                    self.spill_runs_reclaimed += 1
                else:
                    kept_r.append(run)
            self.runs_r[b] = kept_r

    def _spill_coldest_bucket(self) -> None:
        # Select bucket with highest RAM occupancy weighted against coldness
        best_b = max(
            range(self.cfg.num_buckets),
            key=lambda b: (len(self.hot_l[b]) + len(self.hot_r[b]), -self.bucket_activity[b], -b),
        )
        hl = self.hot_l[best_b]
        hr = self.hot_r[best_b]
        if not hl and not hr:
            return

        hl.sort(key=lambda e: (e.key, e.event_ts, e.seq_id))
        hr.sort(key=lambda e: (e.key, e.event_ts, e.seq_id))

        # Epoch-disjoint rule: join new_L vs existing runs_R and new_R vs existing runs_L BEFORE adding new runs
        self._join_slice_against_runs("L", hl, best_b)
        self._join_slice_against_runs("R", hr, best_b)

        base_dir = Path(self._tmp_dir.name)
        if hl:
            self._run_seq += 1
            meta_l = _write_sorted_run(base_dir / f"run_{best_b}_L_{self._run_seq}.tsv", hl)
            self.runs_l[best_b].append(meta_l)
            self.spill_runs_created += 1
            self.in_mem_records -= len(hl)
            self.hot_l[best_b] = []
        if hr:
            self._run_seq += 1
            meta_r = _write_sorted_run(base_dir / f"run_{best_b}_R_{self._run_seq}.tsv", hr)
            self.runs_r[best_b].append(meta_r)
            self.spill_runs_created += 1
            self.in_mem_records -= len(hr)
            self.hot_r[best_b] = []

    def process_event(self, ev: StreamEvent) -> None:
        c = self.cfg
        w_cur = self.wm.observe(ev.side, ev.event_ts)
        if math.isfinite(w_cur) and ev.event_ts < w_cur:
            self.late_drops += 1
            return

        self.accepted_events += 1
        b = self._bucket_for(ev.key)
        self.bucket_activity[b] += 1

        if ev.side == "L":
            lo_ts = ev.event_ts - c.w_before_s
            hi_ts = ev.event_ts + c.w_after_s
            for r in self.hot_r[b]:
                if r.key == ev.key and lo_ts <= r.event_ts <= hi_ts:
                    self.matches.append((ev.seq_id, r.seq_id))
            self.hot_l[b].append(ev)
        else:
            for l in self.hot_l[b]:
                if l.key == ev.key and (l.event_ts - c.w_before_s) <= ev.event_ts <= (l.event_ts + c.w_after_s):
                    self.matches.append((l.seq_id, ev.seq_id))
            self.hot_r[b].append(ev)

        self.in_mem_records += 1
        if self.in_mem_records > self.peak_in_mem_records:
            self.peak_in_mem_records = self.in_mem_records

        if self.accepted_events % 64 == 0:
            self._reclaim_expired_hot_and_runs()

        if self.in_mem_records > c.max_in_mem_records:
            self._reclaim_expired_hot_and_runs()
            while c.allow_spill and self.in_mem_records > c.max_in_mem_records:
                before = self.in_mem_records
                self._spill_coldest_bucket()
                if self.in_mem_records >= before:
                    break
            if self.in_mem_records > self.peak_in_mem_records:
                self.peak_in_mem_records = self.in_mem_records

    def finalize(self) -> list[tuple[int, int]]:
        """Flush all remaining hot events against on-disk runs and return all matched pairs."""
        for b in range(self.cfg.num_buckets):
            if self.hot_l[b]:
                self.hot_l[b].sort(key=lambda e: (e.key, e.event_ts, e.seq_id))
                self._join_slice_against_runs("L", self.hot_l[b], b)
                self.hot_l[b] = []
            if self.hot_r[b]:
                self.hot_r[b].sort(key=lambda e: (e.key, e.event_ts, e.seq_id))
                self._join_slice_against_runs("R", self.hot_r[b], b)
                self.hot_r[b] = []
        self.in_mem_records = 0
        return list(self.matches)


def batch_reference_join(
    events: Sequence[StreamEvent],
    w_before_s: float = 5.0,
    w_after_s: float = 5.0,
) -> set[tuple[int, int]]:
    """Exact offline batch sort-merge join ground truth returning (l_seq, r_seq) pairs."""
    left = sorted((e for e in events if e.side == "L"), key=lambda e: (e.key, e.event_ts, e.seq_id))
    right = sorted((e for e in events if e.side == "R"), key=lambda e: (e.key, e.event_ts, e.seq_id))
    pairs: list[tuple[int, int]] = []
    _merge_join_sorted_l_r(left, right, w_before_s, w_after_s, pairs)
    return set(pairs)
