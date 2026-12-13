# Copyright 2026 Ambient Chief Bridge / Open Prior Art Archive
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Deterministic synthetic structural-variant reconciliation benchmark comparing
fixed-window greedy, loose-window greedy, and interval-tree homology-shift clique
reconciliation across precision, recall, F1, duplicate splits, over-merges, and
10-permutation order invariance.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import random
import time

from sv_reconciler import (
    AugmentedIntervalTree,
    ReconciledSV,
    ReconcilerConfig,
    SVBreakpointReconciler,
    SVCall,
    compute_microhomology_length,
    reconcile_greedy_baseline,
)


@dataclass(frozen=True)
class TruthSV:
    truth_id: str
    chrom: str
    svtype: str
    start: int
    end: int
    svlen: int
    strand: str
    mh_len: int


def _make_synthetic_chrom_with_repeats(
    length: int,
    repeat_loci: list[tuple[int, int, int]],
    rng: random.Random,
) -> str:
    """Create a purely synthetic ACGT sequence containing exact direct repeats at SV loci."""
    bases = [rng.choice("ACGT") for _ in range(length)]
    for start, end, mh_len in repeat_loci:
        if mh_len <= 0 or end + mh_len >= length:
            continue
        tract = [rng.choice("ACGT") for _ in range(mh_len)]
        bases[start : start + mh_len] = tract
        bases[end : end + mh_len] = tract
    return "".join(bases)


def generate_synthetic_sv_dataset(
    seed: int = 20261213,
    n_truth: int = 300,
) -> tuple[list[TruthSV], list[SVCall], dict[str, str]]:
    """Build deterministic multi-caller synthetic SV dataset with microhomology shifts,
    closely spaced adjacent SVs, overlapping opposite-strand inversions, and FPs.
    """
    rng = random.Random(seed)
    chroms = ("chrSim1", "chrSim2", "chrSim3", "chrSim4")
    per_chrom = n_truth // len(chroms)
    truths: list[TruthSV] = []
    calls: list[SVCall] = []
    seqs: dict[str, str] = {}
    call_counter = 0

    for c_idx, chrom in enumerate(chroms):
        cursor = 5000
        chrom_loci: list[tuple[int, int, int]] = []
        chrom_truths: list[TruthSV] = []
        for idx in range(per_chrom):
            # Include 25% closely spaced adjacent pairs (180..270 bp apart) and 15% opposite-strand INV pairs
            svtype = ("DEL", "DUP", "INV", "INS")[(idx + c_idx) % 4]
            if svtype == "DEL":
                strand = "+-"
            elif svtype == "DUP":
                strand = "-+"
            elif svtype == "INV":
                strand = "++" if (idx % 2 == 0) else "--"
            else:
                strand = "+" if (idx % 2 == 0) else "-"

            svlen = rng.randint(450, 2600)
            mh_len = rng.randint(75, 220) if (idx % 3 != 0) else rng.randint(0, 18)
            start = cursor
            end = start + (1 if svtype == "INS" else svlen)

            if mh_len >= 40 and svtype != "INS":
                chrom_loci.append((start, end, mh_len))

            tid = f"T_{chrom}_{idx:03d}"
            chrom_truths.append(TruthSV(tid, chrom, svtype, start, end, svlen, strand, mh_len))

            # Occasionally insert an opposite-strand INV at nearly identical locus, or closely adjacent SV
            if idx % 7 == 1 and svtype == "INV":
                opp_strand = "--" if strand == "++" else "++"
                tid2 = f"T_{chrom}_{idx:03d}_opp"
                chrom_truths.append(TruthSV(tid2, chrom, "INV", start + 12, end - 10, svlen - 22, opp_strand, mh_len))
                cursor = end + rng.randint(1200, 2500)
            elif idx % 5 == 0 and svtype != "INS":
                # Tightly adjacent neighbor 190..260 bp downstream (tests loose-window over-merge!)
                cursor = end + rng.randint(190, 260)
            else:
                cursor = end + rng.randint(1200, 2600)

        chrom_len = cursor + 2000
        seq = _make_synthetic_chrom_with_repeats(chrom_len, chrom_loci, rng)
        seqs[chrom] = seq

        for tr in chrom_truths:
            measured_mh = compute_microhomology_length(seq, tr.start, tr.end) if tr.svtype != "INS" else tr.mh_len
            eff_mh = max(tr.mh_len, measured_mh)
            truths.append(TruthSV(tr.truth_id, tr.chrom, tr.svtype, tr.start, tr.end, tr.svlen, tr.strand, eff_mh))

            # Three heterogeneous callers: short-read left-biased, long-read right-shifted, assembly midpoint
            for caller, bias_frac, jitter_sd, reads_range, mapq_range, drop_prob in (
                ("short_read_sr", 0.0, 7, (6, 18), (38, 60), 0.12),
                ("long_read_lr", 0.92, 12, (8, 26), (45, 60), 0.08),
                ("assembly_asm", 0.45, 5, (10, 30), (50, 60), 0.18),
            ):
                if rng.random() < drop_prob:
                    continue
                shift = int(round(eff_mh * bias_frac)) + rng.randint(-jitter_sd, jitter_sd)
                s_call = tr.start + shift
                if tr.svtype == "INS":
                    e_call = s_call + 1
                    len_call = max(50, tr.svlen + rng.randint(-12, 12))
                else:
                    e_call = tr.end + shift + rng.randint(-jitter_sd, jitter_sd)
                    if e_call <= s_call:
                        e_call = s_call + tr.svlen
                    len_call = e_call - s_call
                # 6% chance a single noisy caller flips strand (should be rejected from valid cluster)
                call_strand = tr.strand
                if rng.random() < 0.04 and tr.svtype in ("DEL", "DUP"):
                    call_strand = "++" if tr.svtype == "DEL" else "+-"
                call_counter += 1
                calls.append(
                    SVCall(
                        call_id=f"C{call_counter:05d}",
                        caller=caller,
                        chrom=tr.chrom,
                        start=s_call,
                        end=e_call,
                        svtype=tr.svtype,
                        svlen=len_call,
                        strand=call_strand,
                        support_reads=rng.randint(*reads_range),
                        mapq=rng.randint(*mapq_range),
                        cipos=max(10, jitter_sd * 2),
                        ciend=max(10, jitter_sd * 2),
                        mh_len=eff_mh,
                    )
                )

            # Inject low-support single-caller false positive background noise (~13%)
            if rng.random() < 0.13:
                call_counter += 1
                fp_s = tr.start + rng.randint(420, 750)
                fp_len = rng.randint(400, 1200)
                calls.append(
                    SVCall(
                        call_id=f"FP{call_counter:05d}",
                        caller=rng.choice(("short_read_sr", "long_read_lr")),
                        chrom=tr.chrom,
                        start=fp_s,
                        end=fp_s + (1 if tr.svtype == "INS" else fp_len),
                        svtype=tr.svtype,
                        svlen=fp_len,
                        strand=tr.strand,
                        support_reads=rng.randint(2, 4),
                        mapq=rng.randint(15, 28),
                        cipos=18,
                        ciend=18,
                        mh_len=0,
                    )
                )

    return truths, calls, seqs


def _evaluate_predictions(
    truths: list[TruthSV],
    preds: list[ReconciledSV],
) -> dict[str, float | int]:
    """Match reconciled predictions one-to-one against ground truth and detect splits/over-merges."""
    truth_by_key: dict[tuple[str, str, str], list[int]] = {}
    for idx, t in enumerate(truths):
        truth_by_key.setdefault((t.chrom, t.svtype, t.strand), []).append(idx)

    pred_matches: list[list[int]] = []
    truth_hit_counts = [0] * len(truths)
    over_merges = 0
    matched_preds = 0
    bp_errors: list[float] = []

    for p in preds:
        cand_indices = truth_by_key.get((p.chrom, p.svtype, p.strand), [])
        matched_here: list[int] = []
        best_t_idx = -1
        best_err = float("inf")
        for t_idx in cand_indices:
            t = truths[t_idx]
            tol = t.mh_len + 75
            if abs(p.start - t.start) <= tol and (t.svtype == "INS" or abs(p.end - t.end) <= tol):
                len_ratio = min(abs(p.svlen), abs(t.svlen)) / max(1, max(abs(p.svlen), abs(t.svlen)))
                if len_ratio >= 0.70:
                    matched_here.append(t_idx)
                    err = abs(p.start - t.start) if t.svtype == "INS" else 0.5 * (abs(p.start - t.start) + abs(p.end - t.end))
                    if err < best_err:
                        best_err = err
                        best_t_idx = t_idx
        pred_matches.append(matched_here)
        if best_t_idx >= 0:
            truth_hit_counts[best_t_idx] += 1
            matched_preds += 1
            bp_errors.append(best_err)
        if len(p.member_ids) > 3:
            # Check if distinct true loci got collapsed into one cluster
            distinct_callers_count = len(p.callers)
            if len(p.member_ids) > distinct_callers_count + 1 or len(matched_here) > 1:
                over_merges += 1
        elif len(matched_here) > 1:
            over_merges += 1

    tp_truths = sum(1 for c in truth_hit_counts if c >= 1)
    duplicate_splits = sum(max(0, c - 1) for c in truth_hit_counts)
    fp_preds = len(preds) - matched_preds
    fn_truths = len(truths) - tp_truths
    precision = tp_truths / max(1, tp_truths + fp_preds + duplicate_splits)
    recall = tp_truths / max(1, len(truths))
    f1 = (2.0 * precision * recall) / max(1e-9, precision + recall)
    mean_bp_err = sum(bp_errors) / max(1, len(bp_errors))
    return {
        "truth_total": len(truths),
        "emitted_total": len(preds),
        "tp_truths": tp_truths,
        "fp_preds": fp_preds,
        "fn_truths": fn_truths,
        "duplicate_splits": duplicate_splits,
        "over_merge_errors": over_merges,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "mean_bp_err": round(mean_bp_err, 2),
    }


def _measure_permutation_invariance(
    calls: list[SVCall],
    runner,
    n_perms: int = 10,
    seed: int = 777,
) -> float:
    rng = random.Random(seed)
    ref = runner(calls)
    ref_sig = [(r.chrom, r.svtype, r.strand, r.start, r.end, r.member_ids) for r in ref]
    exact_matches = 0
    for _ in range(n_perms):
        perm = list(calls)
        rng.shuffle(perm)
        out = runner(perm)
        sig = [(r.chrom, r.svtype, r.strand, r.start, r.end, r.member_ids) for r in out]
        if sig == ref_sig:
            exact_matches += 1
    return round(100.0 * exact_matches / max(1, n_perms), 1)


def _measure_tree_vs_bruteforce_speedup(calls: list[SVCall], pad: int = 335) -> float:
    bucket = [c for c in calls if c.chrom == "chrSim1" and c.svtype == "DEL"]
    if len(bucket) < 10:
        return 1.0
    intervals = [(c.start - pad, max(c.start + 1, c.end) + pad, idx) for idx, c in enumerate(bucket)]
    t0 = time.perf_counter()
    tree = AugmentedIntervalTree(intervals)
    tree_hits = 0
    for c in bucket:
        tree_hits += len(tree.query_overlaps(c.start - pad, max(c.start + 1, c.end) + pad))
    t_tree = time.perf_counter() - t0

    t1 = time.perf_counter()
    brute_hits = 0
    for u in bucket:
        ql, qh = u.start - pad, max(u.start + 1, u.end) + pad
        for v in bucket:
            vl, vh = v.start - pad, max(v.start + 1, v.end) + pad
            if vl <= qh and vh >= ql:
                brute_hits += 1
    t_brute = time.perf_counter() - t1
    assert tree_hits == brute_hits
    return round(t_brute / max(t_tree, 1e-9), 2)


def run_benchmark(seed: int = 20261213, n_truth: int = 300) -> dict[str, object]:
    t0 = time.perf_counter()
    truths, calls, _ = generate_synthetic_sv_dataset(seed=seed, n_truth=n_truth)
    rng = random.Random(seed + 1)
    shuffled_calls = list(calls)
    rng.shuffle(shuffled_calls)

    cfg = ReconcilerConfig()
    reconciler = SVBreakpointReconciler(cfg)

    fixed_preds = reconcile_greedy_baseline(shuffled_calls, max_bp_tol=50, min_ro=0.50, check_strand=True)
    loose_preds = reconcile_greedy_baseline(shuffled_calls, max_bp_tol=350, min_ro=0.30, check_strand=False)
    prop_preds = reconciler.reconcile(shuffled_calls, apply_score_filter=True)

    rows = []
    for name, preds, fn in (
        (
            "fixed_window_greedy_50bp",
            fixed_preds,
            lambda cs: reconcile_greedy_baseline(cs, max_bp_tol=50, min_ro=0.50, check_strand=True),
        ),
        (
            "loose_window_greedy_350bp",
            loose_preds,
            lambda cs: reconcile_greedy_baseline(cs, max_bp_tol=350, min_ro=0.30, check_strand=False),
        ),
        (
            "proposed_homology_tree_clique",
            prop_preds,
            lambda cs: reconciler.reconcile(cs, apply_score_filter=True),
        ),
    ):
        metrics = _evaluate_predictions(truths, preds)
        inv_pct = _measure_permutation_invariance(shuffled_calls, fn, n_perms=10, seed=seed + 99)
        rows.append({"method": name, **metrics, "order_invariance_pct": inv_pct})

    speedup = _measure_tree_vs_bruteforce_speedup(shuffled_calls)
    wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "seed": seed,
        "truth_sv_count": len(truths),
        "raw_call_count": len(calls),
        "tree_vs_bruteforce_speedup_x": speedup,
        "wall_clock_ms": wall_ms,
        "results": rows,
    }


if __name__ == "__main__":
    print(json.dumps(run_benchmark(), indent=2))
