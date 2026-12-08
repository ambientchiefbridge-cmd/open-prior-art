# Copyright 2026 ambientchiefbridge-cmd
# Licensed under the Apache License, Version 2.0 (see repository LICENSE).
"""Write-Amplification-Bounded Lakehouse Micro-Partition Compaction Planner.

Implements:
1. Exact 2D and 3D Morton (Z-order) bit-interleaving encoding.
2. Immutable MicroPartition objects with tight min/max zone-map bounds.
3. TableSnapshot supporting zone-map scan pruning and SHA-256 canonical data digests.
4. Decayed multi-dimensional QueryHeatmap tracking predicate cell frequencies.
5. ZOrderCompactionPlanner ranking overlapping partition groups by heatmap-weighted
   pruning gain per rewritten byte under strict write-amplification byte caps.
6. Baseline policies (no_compaction, size_tiered_binpack, eager_full_zorder).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import math
from typing import Iterable, Sequence

import numpy as np


def _part1by1_arr(n: np.ndarray) -> np.ndarray:
    x = n.astype(np.uint64) & np.uint64(0xFFFF)
    x = (x | (x << np.uint64(8))) & np.uint64(0x00FF00FF)
    x = (x | (x << np.uint64(4))) & np.uint64(0x0F0F0F0F)
    x = (x | (x << np.uint64(2))) & np.uint64(0x33333333)
    x = (x | (x << np.uint64(1))) & np.uint64(0x55555555)
    return x


def _part1by2_arr(n: np.ndarray) -> np.ndarray:
    x = n.astype(np.uint64) & np.uint64(0xFFFF)
    x = (x | (x << np.uint64(16))) & np.uint64(0x0000FFFF0000FFFF)
    x = (x | (x << np.uint64(8))) & np.uint64(0x00FF00FF00FF00FF)
    x = (x | (x << np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    x = (x | (x << np.uint64(2))) & np.uint64(0x3333333333333333)
    x = (x | (x << np.uint64(1))) & np.uint64(0x5555555555555555)
    return x


def morton_encode_2d(x: int, y: int) -> int:
    """Bit-interleave two 16-bit unsigned integers into a 32-bit 2D Morton code."""
    arr_x = _part1by1_arr(np.array([x], dtype=np.uint64))[0]
    arr_y = _part1by1_arr(np.array([y], dtype=np.uint64))[0]
    return int(arr_x | (arr_y << np.uint64(1)))


def morton_encode_3d(x: int, y: int, z: int) -> int:
    """Bit-interleave three 16-bit unsigned integers into a 48-bit 3D Morton code."""
    ax = _part1by2_arr(np.array([x], dtype=np.uint64))[0]
    ay = _part1by2_arr(np.array([y], dtype=np.uint64))[0]
    az = _part1by2_arr(np.array([z], dtype=np.uint64))[0]
    return int(ax | (ay << np.uint64(1)) | (az << np.uint64(2)))


def morton_encode_coords(
    coords: np.ndarray,
    domain_min: Sequence[float],
    domain_max: Sequence[float],
) -> np.ndarray:
    """Vectorized 16-bit quantized 2D or 3D Morton encoding for (N, D) coordinates."""
    if len(coords) == 0:
        return np.zeros(0, dtype=np.uint64)
    d = coords.shape[1]
    dmin = np.asarray(domain_min, dtype=np.float64)
    dmax = np.asarray(domain_max, dtype=np.float64)
    span = np.maximum(1e-12, dmax - dmin)
    norm = np.clip((coords - dmin) / span, 0.0, 1.0)
    q = np.clip(np.rint(norm * 65535.0), 0, 65535).astype(np.uint64)
    if d == 2:
        return _part1by1_arr(q[:, 0]) | (_part1by1_arr(q[:, 1]) << np.uint64(1))
    if d == 3:
        return (
            _part1by2_arr(q[:, 0])
            | (_part1by2_arr(q[:, 1]) << np.uint64(1))
            | (_part1by2_arr(q[:, 2]) << np.uint64(2))
        )
    raise ValueError(f"Unsupported coordinate dimensionality {d}; expected 2 or 3")


@dataclass
class MicroPartition:
    """Immutable columnar micro-partition with tight multi-dimensional zone maps."""

    file_id: int
    row_ids: np.ndarray
    coords: np.ndarray
    size_bytes: int
    epoch: int = 0
    bounds_min: np.ndarray = field(init=False)
    bounds_max: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        self.row_ids = np.asarray(self.row_ids, dtype=np.int64)
        self.coords = np.asarray(self.coords, dtype=np.float64)
        if len(self.row_ids) > 0:
            self.bounds_min = np.min(self.coords, axis=0)
            self.bounds_max = np.max(self.coords, axis=0)
        else:
            d = self.coords.shape[1] if self.coords.ndim == 2 else 2
            self.bounds_min = np.zeros(d, dtype=np.float64)
            self.bounds_max = np.zeros(d, dtype=np.float64)

    @property
    def n_rows(self) -> int:
        return int(len(self.row_ids))

    def intersects(self, q_min: np.ndarray, q_max: np.ndarray) -> bool:
        if self.n_rows == 0:
            return False
        return bool(np.all(self.bounds_max >= q_min) and np.all(self.bounds_min <= q_max))

    def query_matching_ids(self, q_min: np.ndarray, q_max: np.ndarray) -> np.ndarray:
        if self.n_rows == 0:
            return np.zeros(0, dtype=np.int64)
        mask = np.all((self.coords >= q_min) & (self.coords <= q_max), axis=1)
        return self.row_ids[mask]


class TableSnapshot:
    """Versioned collection of immutable columnar micro-partitions."""

    def __init__(self, dims: int = 2, bytes_per_row: int = 64) -> None:
        self.dims = dims
        self.bytes_per_row = bytes_per_row
        self.partitions: dict[int, MicroPartition] = {}
        self.next_file_id = 1
        self.epoch = 0
        self.total_ingested_bytes = 0
        self.total_rewritten_bytes = 0

    def add_partition(self, row_ids: np.ndarray, coords: np.ndarray, count_ingested: bool = True) -> MicroPartition:
        fid = self.next_file_id
        self.next_file_id += 1
        sz = int(len(row_ids) * self.bytes_per_row)
        mp = MicroPartition(
            file_id=fid,
            row_ids=row_ids,
            coords=coords,
            size_bytes=sz,
            epoch=self.epoch,
        )
        self.partitions[fid] = mp
        if count_ingested:
            self.total_ingested_bytes += sz
        return mp

    def replace_partitions(
        self,
        old_ids: Iterable[int],
        new_batches: Sequence[tuple[np.ndarray, np.ndarray]],
    ) -> list[MicroPartition]:
        old_list = list(old_ids)
        rewritten = 0
        for fid in old_list:
            part = self.partitions.pop(fid)
            rewritten += part.size_bytes
        self.total_rewritten_bytes += rewritten
        self.epoch += 1
        created: list[MicroPartition] = []
        for rids, crds in new_batches:
            if len(rids) == 0:
                continue
            created.append(self.add_partition(rids, crds, count_ingested=False))
        return created

    def total_rows(self) -> int:
        return sum(p.n_rows for p in self.partitions.values())

    def total_bytes(self) -> int:
        return sum(p.size_bytes for p in self.partitions.values())

    def file_count(self) -> int:
        return len(self.partitions)

    def query_scan(self, q_min: Sequence[float], q_max: Sequence[float]) -> tuple[np.ndarray, int, int]:
        """Execute zone-map-pruned range scan and return (matched_row_ids, files_scanned, bytes_scanned)."""
        qmin = np.asarray(q_min, dtype=np.float64)
        qmax = np.asarray(q_max, dtype=np.float64)
        matched: list[np.ndarray] = []
        files_scanned = 0
        bytes_scanned = 0
        for p in self.partitions.values():
            if p.intersects(qmin, qmax):
                files_scanned += 1
                bytes_scanned += p.size_bytes
                hits = p.query_matching_ids(qmin, qmax)
                if len(hits) > 0:
                    matched.append(hits)
        if not matched:
            return np.zeros(0, dtype=np.int64), files_scanned, bytes_scanned
        return np.sort(np.concatenate(matched)), files_scanned, bytes_scanned

    def data_digest(self) -> str:
        """Return canonical SHA-256 digest over all sorted (row_id, coords) rows."""
        if not self.partitions:
            return hashlib.sha256(b"EMPTY").hexdigest()
        all_ids = np.concatenate([p.row_ids for p in self.partitions.values() if p.n_rows > 0])
        all_coords = np.vstack([p.coords for p in self.partitions.values() if p.n_rows > 0])
        order = np.argsort(all_ids, kind="mergesort")
        h = hashlib.sha256()
        h.update(all_ids[order].astype(np.int64).tobytes())
        h.update(np.round(all_coords[order], 12).astype(np.float64).tobytes())
        return h.hexdigest()


class QueryHeatmap:
    """Exponentially-decayed multi-dimensional query predicate grid."""

    def __init__(
        self,
        grid_res: int = 16,
        domain_min: Sequence[float] = (0.0, 0.0),
        domain_max: Sequence[float] = (1.0, 1.0),
        decay: float = 0.985,
    ) -> None:
        self.grid_res = grid_res
        self.domain_min = np.asarray(domain_min, dtype=np.float64)
        self.domain_max = np.asarray(domain_max, dtype=np.float64)
        self.dims = len(self.domain_min)
        self.decay = decay
        self.grid = np.zeros((grid_res,) * self.dims, dtype=np.float64)

    def _box_cell_ranges(self, b_min: np.ndarray, b_max: np.ndarray) -> tuple[slice, ...]:
        span = np.maximum(1e-12, self.domain_max - self.domain_min)
        lo_norm = np.clip((b_min - self.domain_min) / span, 0.0, 1.0 - 1e-12)
        hi_norm = np.clip((b_max - self.domain_min) / span, 0.0, 1.0 - 1e-12)
        lo_idx = np.clip(np.floor(lo_norm * self.grid_res).astype(int), 0, self.grid_res - 1)
        hi_idx = np.clip(np.floor(hi_norm * self.grid_res).astype(int), 0, self.grid_res - 1)
        return tuple(slice(int(lo_idx[d]), int(hi_idx[d]) + 1) for d in range(self.dims))

    def record_query(self, q_min: Sequence[float], q_max: Sequence[float]) -> None:
        self.grid *= self.decay
        sl = self._box_cell_ranges(np.asarray(q_min, dtype=np.float64), np.asarray(q_max, dtype=np.float64))
        self.grid[sl] += 1.0

    def box_heat(self, b_min: np.ndarray, b_max: np.ndarray) -> float:
        sl = self._box_cell_ranges(b_min, b_max)
        return float(np.sum(self.grid[sl]))

    def cell_count(self, b_min: np.ndarray, b_max: np.ndarray) -> int:
        sl = self._box_cell_ranges(b_min, b_max)
        cnt = 1
        for s in sl:
            cnt *= max(1, s.stop - s.start)
        return cnt


@dataclass(frozen=True)
class CompactionGroupScore:
    file_ids: tuple[int, ...]
    total_bytes: int
    total_rows: int
    scan_cost_before: float
    scan_cost_after: float
    gain: float
    leverage_per_byte: float


class ZOrderCompactionPlanner:
    """Write-amplification-bounded compaction planner guided by query-predicate
    heatmaps and multi-dimensional bounding-box overlap scoring.
    """

    def __init__(
        self,
        target_rows: int = 600,
        max_group_files: int = 12,
        domain_min: Sequence[float] = (0.0, 0.0),
        domain_max: Sequence[float] = (1.0, 1.0),
        base_cold_weight: float = 1e-3,
    ) -> None:
        self.target_rows = target_rows
        self.max_group_files = max_group_files
        self.domain_min = tuple(float(x) for x in domain_min)
        self.domain_max = tuple(float(x) for x in domain_max)
        self.base_cold_weight = base_cold_weight

    def _score_group(
        self,
        parts: Sequence[MicroPartition],
        heatmap: QueryHeatmap,
    ) -> CompactionGroupScore:
        total_bytes = sum(p.size_bytes for p in parts)
        total_rows = sum(p.n_rows for p in parts)
        fids = tuple(sorted(p.file_id for p in parts))
        if len(parts) < 2 or total_rows == 0 or total_bytes == 0:
            return CompactionGroupScore(fids, total_bytes, total_rows, 0.0, 0.0, 0.0, 0.0)

        # Include realistic per-file open/footer metadata penalty (equivalent to 60 rows)
        open_penalty_bytes = 60.0 * (total_bytes / max(1, total_rows))

        cost_before = 0.0
        union_min = np.min(np.stack([p.bounds_min for p in parts], axis=0), axis=0)
        union_max = np.max(np.stack([p.bounds_max for p in parts], axis=0), axis=0)
        sum_cell_coverage = 0
        for p in parts:
            sl = heatmap._box_cell_ranges(p.bounds_min, p.bounds_max)
            n_cells = heatmap.cell_count(p.bounds_min, p.bounds_max)
            sum_cell_coverage += n_cells
            heat_p = float(np.sum(heatmap.grid[sl]))
            cost_before += float(p.size_bytes + open_penalty_bytes) * (self.base_cold_weight * n_cells + heat_p)

        m_after = max(1, math.ceil(total_rows / self.target_rows))
        sl_u = heatmap._box_cell_ranges(union_min, union_max)
        u_cells = heatmap.cell_count(union_min, union_max)
        heat_u = float(np.sum(heatmap.grid[sl_u]))

        tile_bytes = float(total_bytes) / m_after + open_penalty_bytes
        avg_tile_cells = max(1.0, min(float(u_cells), 1.25 * (float(u_cells) / m_after)))
        expected_mult = max(1.0, min(float(m_after), 1.25))
        cost_after = tile_bytes * expected_mult * (self.base_cold_weight * avg_tile_cells + (heat_u / max(1, m_after)))
        if m_after < len(parts) and sum_cell_coverage <= 1.15 * u_cells:
            if (total_rows / len(parts)) < 0.5 * self.target_rows:
                cost_after *= 0.85

        gain = max(0.0, cost_before - cost_after)
        leverage = gain / float(total_bytes)
        return CompactionGroupScore(
            file_ids=fids,
            total_bytes=total_bytes,
            total_rows=total_rows,
            scan_cost_before=cost_before,
            scan_cost_after=cost_after,
            gain=gain,
            leverage_per_byte=leverage,
        )

    def _build_candidates(
        self,
        snapshot: TableSnapshot,
        heatmap: QueryHeatmap,
    ) -> list[CompactionGroupScore]:
        parts = sorted(snapshot.partitions.values(), key=lambda p: p.file_id)
        if len(parts) < 2:
            return []

        seen_groups: set[tuple[int, ...]] = set()
        candidates: list[CompactionGroupScore] = []

        # 1. Multi-scale spatial overlap groups around each anchor file
        prefix_sizes = tuple(sorted({2, 4, 6, 8, self.max_group_files}))
        for anchor in parts:
            overlaps = [
                other
                for other in parts
                if other.file_id != anchor.file_id and anchor.intersects(other.bounds_min, other.bounds_max)
            ]
            if overlaps:
                def overlap_key(o: MicroPartition) -> tuple[float, int]:
                    imin = np.maximum(anchor.bounds_min, o.bounds_min)
                    imax = np.minimum(anchor.bounds_max, o.bounds_max)
                    ov_heat = heatmap.box_heat(imin, imax)
                    return (-ov_heat, o.size_bytes)

                overlaps.sort(key=overlap_key)
                for k_sz in prefix_sizes:
                    if k_sz - 1 > len(overlaps) and k_sz != prefix_sizes[0]:
                        if len(overlaps) + 1 < k_sz and len(overlaps) + 1 in prefix_sizes:
                            continue
                    grp = [anchor] + overlaps[: k_sz - 1]
                    if len(grp) < 2:
                        continue
                    key = tuple(sorted(p.file_id for p in grp))
                    if key not in seen_groups:
                        seen_groups.add(key)
                        sc = self._score_group(grp, heatmap)
                        if sc.gain > 0.0:
                            candidates.append(sc)

        # 2. Small-file bin-pack fallback groups
        small = [p for p in parts if p.n_rows < int(0.6 * self.target_rows)]
        if len(small) >= 2:
            small.sort(key=lambda p: (-heatmap.box_heat(p.bounds_min, p.bounds_max), p.size_bytes, p.file_id))
            for i in range(0, len(small) - 1, self.max_group_files):
                grp = small[i : i + self.max_group_files]
                if len(grp) < 2:
                    continue
                key = tuple(sorted(p.file_id for p in grp))
                if key not in seen_groups:
                    seen_groups.add(key)
                    sc = self._score_group(grp, heatmap)
                    if sc.gain > 0.0:
                        candidates.append(sc)

        candidates.sort(key=lambda c: (-c.leverage_per_byte, -c.gain, c.file_ids))
        return candidates

    def execute_zorder_compact(
        self,
        snapshot: TableSnapshot,
        file_ids: Sequence[int],
    ) -> list[MicroPartition]:
        parts = [snapshot.partitions[fid] for fid in file_ids if fid in snapshot.partitions]
        if not parts:
            return []
        all_ids = np.concatenate([p.row_ids for p in parts])
        all_coords = np.vstack([p.coords for p in parts])
        morton = morton_encode_coords(all_coords, self.domain_min, self.domain_max)
        # Lexicographic sort by (morton_code, row_id)
        order = np.lexsort((all_ids, morton))
        sorted_ids = all_ids[order]
        sorted_coords = all_coords[order]

        n_total = len(sorted_ids)
        n_tiles = max(1, math.ceil(n_total / self.target_rows))
        tile_sz = math.ceil(n_total / n_tiles)
        batches: list[tuple[np.ndarray, np.ndarray]] = []
        for start in range(0, n_total, tile_sz):
            end = min(n_total, start + tile_sz)
            batches.append((sorted_ids[start:end], sorted_coords[start:end]))
        return snapshot.replace_partitions(file_ids, batches)

    def plan_and_compact(
        self,
        snapshot: TableSnapshot,
        heatmap: QueryHeatmap,
        wa_budget_bytes: int,
    ) -> dict[str, int]:
        """Select highest-leverage disjoint overlap groups within strict WA byte budget."""
        if wa_budget_bytes <= 0 or snapshot.file_count() < 2:
            return {"groups_compacted": 0, "files_rewritten": 0, "bytes_rewritten": 0}

        candidates = self._build_candidates(snapshot, heatmap)
        used_files: set[int] = set()
        remaining = int(wa_budget_bytes)
        groups_done = 0
        files_done = 0
        bytes_done = 0

        for cand in candidates:
            if cand.total_bytes > remaining:
                continue
            if any(fid in used_files for fid in cand.file_ids):
                continue
            used_files.update(cand.file_ids)
            remaining -= cand.total_bytes
            self.execute_zorder_compact(snapshot, cand.file_ids)
            groups_done += 1
            files_done += len(cand.file_ids)
            bytes_done += cand.total_bytes

        return {
            "groups_compacted": groups_done,
            "files_rewritten": files_done,
            "bytes_rewritten": bytes_done,
        }


def run_size_tiered_binpack(
    snapshot: TableSnapshot,
    wa_budget_bytes: int,
    target_rows: int = 600,
) -> int:
    """Baseline policy: bin-packs smallest files in file order without spatial Z-order or heatmaps."""
    if wa_budget_bytes <= 0 or snapshot.file_count() < 2:
        return 0
    small = sorted(snapshot.partitions.values(), key=lambda p: (p.size_bytes, p.file_id))
    selected: list[MicroPartition] = []
    acc_bytes = 0
    for p in small:
        if p.n_rows >= target_rows:
            continue
        if acc_bytes + p.size_bytes > wa_budget_bytes:
            break
        selected.append(p)
        acc_bytes += p.size_bytes
    if len(selected) < 2:
        return 0
    all_ids = np.concatenate([p.row_ids for p in selected])
    all_coords = np.vstack([p.coords for p in selected])
    n_total = len(all_ids)
    n_tiles = max(1, math.ceil(n_total / target_rows))
    tile_sz = math.ceil(n_total / n_tiles)
    batches = [
        (all_ids[s : min(n_total, s + tile_sz)], all_coords[s : min(n_total, s + tile_sz)])
        for s in range(0, n_total, tile_sz)
    ]
    snapshot.replace_partitions([p.file_id for p in selected], batches)
    return acc_bytes


def run_eager_full_zorder(
    snapshot: TableSnapshot,
    planner: ZOrderCompactionPlanner,
) -> int:
    """Baseline policy: unconditionally rewrites the entire table in Z-order every cycle."""
    if snapshot.file_count() < 2:
        return 0
    all_fids = sorted(snapshot.partitions.keys())
    total_b = snapshot.total_bytes()
    planner.execute_zorder_compact(snapshot, all_fids)
    return total_b
