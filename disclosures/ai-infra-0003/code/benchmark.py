# Copyright 2026 Ambient Chief Bridge / Open Prior Art Archive
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Deterministic benchmark comparing naive keyword overlap, uncalibrated span-hash
overlap, and the proposed split-conformal claim-span verification pipeline across
240 engineering claims spanning faithful, paraphrased, numeric-hallucinated,
polarity-flipped, tampered-span, and unsupported examples.
"""
from __future__ import annotations

import json
import random
import time

from claim_verifier import (
    AtomicClaim,
    ClaimVerificationPipeline,
    ConformalAbstentionCalibrator,
    DocumentRecord,
    SpanAnchor,
    make_span_anchor,
    score_claim_against_span,
    verify_span_anchor,
)


def _build_corpus() -> tuple[dict[str, DocumentRecord], list[tuple[str, str, int, int, dict[str, str]]]]:
    templates = [
        (
            "doc-nvme-01",
            "NVMe submission queue entries span 64 bytes per slot and limit ring latency below 12 us under 128 threads.",
            {
                "faithful": "NVMe submission queue entries occupy 64 bytes per slot with ring latency under 12 us for 128 threads",
                "num_bad": "NVMe submission queue entries occupy 128 bytes per slot with ring latency under 45 us for 128 threads",
                "pol_bad": "NVMe submission queue entries do not limit ring latency below 12 us under 128 threads",
                "extrap": "NVMe submission queue entries dynamically compress DMA descriptors into 16-byte headers across fiber links",
            },
        ),
        (
            "doc-cache-02",
            "L2 directory coherence protocol MOESI-4 enforces 64-byte cachelines and bounds snooping misses below 3.5% on write-heavy workloads.",
            {
                "faithful": "MOESI-4 L2 coherence maintains 64-byte cachelines and keeps snooping misses below 3.5% during write-heavy runs",
                "num_bad": "MOESI-4 L2 coherence maintains 128-byte cachelines and keeps snooping misses below 14.2% during write-heavy runs",
                "pol_bad": "MOESI-4 L2 coherence disables 64-byte cachelines and rejects write-heavy snooping bounds",
                "extrap": "MOESI-4 L2 coherence predicts prefetch stride tables with on-die neural branches at 4.8 GHz",
            },
        ),
        (
            "doc-buck-03",
            "Synchronous GaN buck stage switches at 1.2 MHz and holds output ripple below 18 mV across a 40 A load step.",
            {
                "faithful": "The synchronous GaN buck stage operates at 1.2 MHz with output ripple under 18 mV on a 40 A step",
                "num_bad": "The synchronous GaN buck stage operates at 2.4 MHz with output ripple under 55 mV on a 40 A step",
                "pol_bad": "The asynchronous GaN buck stage increases output ripple above 18 mV on a 40 A step",
                "extrap": "The synchronous GaN buck stage integrates three-phase resonant magnetic cores with zero switching loss",
            },
        ),
        (
            "doc-ldpc-04",
            "Layered min-sum LDPC-5G decoder converges within 12 iterations at 2.4 dB SNR without stalling pipeline throughput.",
            {
                "faithful": "The layered min-sum LDPC-5G decoder converges within 12 iterations at 2.4 dB SNR preserving pipeline throughput",
                "num_bad": "The layered min-sum LDPC-5G decoder converges within 36 iterations at 6.5 dB SNR preserving pipeline throughput",
                "pol_bad": "The layered min-sum LDPC-5G decoder drops pipeline throughput and cannot converge at 2.4 dB SNR",
                "extrap": "The layered min-sum LDPC-5G decoder replaces belief propagation with trellis Viterbi pruning in hardware",
            },
        ),
        (
            "doc-bloom-05",
            "Blocked Bloom-AVX2 filter uses 512-bit cache-aligned blocks and caps false positives at 0.8% using 10 bits per key.",
            {
                "faithful": "Blocked Bloom-AVX2 filter aligns 512-bit blocks and limits false positives to 0.8% at 10 bits per key",
                "num_bad": "Blocked Bloom-AVX2 filter aligns 256-bit blocks and limits false positives to 4.5% at 10 bits per key",
                "pol_bad": "Blocked Bloom-AVX2 filter does not cap false positives at 0.8% when allocating 10 bits per key",
                "extrap": "Blocked Bloom-AVX2 filter serializes cuckoo hash buckets to disk tables via asynchronous io_uring rings",
            },
        ),
        (
            "doc-ntp-06",
            "Kalman PTP-IEEE1588 oscillator discipline locks drift inside 85 ns over asymmetric Ethernet links spanning 40 km.",
            {
                "faithful": "Kalman PTP-IEEE1588 discipline locks clock drift within 85 ns across 40 km asymmetric Ethernet links",
                "num_bad": "Kalman PTP-IEEE1588 discipline locks clock drift within 420 ns across 40 km asymmetric Ethernet links",
                "pol_bad": "Kalman PTP-IEEE1588 discipline increases drift above 85 ns across 40 km asymmetric Ethernet links",
                "extrap": "Kalman PTP-IEEE1588 discipline broadcasts rubidium atomic reference frames through geostationary transponders",
            },
        ),
        (
            "doc-raft-07",
            "Pipelined Raft-Batch quorum replicates 256 KB WAL segments in 1.6 ms with fsync group commit enabled.",
            {
                "faithful": "Pipelined Raft-Batch quorum replicates 256 KB WAL segments in 1.6 ms while fsync group commit is enabled",
                "num_bad": "Pipelined Raft-Batch quorum replicates 512 KB WAL segments in 9.4 ms while fsync group commit is enabled",
                "pol_bad": "Pipelined Raft-Batch quorum disables fsync group commit and blocks 256 KB WAL replication",
                "extrap": "Pipelined Raft-Batch quorum delegates consensus voting to hardware Paxos NIC rings over RDMA",
            },
        ),
        (
            "doc-simd-08",
            "Vectorized LZ4-Fast block codec saturates 14 GB/s decompression using 64 KB sliding dictionary windows.",
            {
                "faithful": "Vectorized LZ4-Fast codec sustains 14 GB/s decompression with 64 KB sliding dictionary windows",
                "num_bad": "Vectorized LZ4-Fast codec sustains 42 GB/s decompression with 64 KB sliding dictionary windows",
                "pol_bad": "Vectorized LZ4-Fast codec drops decompression below 14 GB/s without 64 KB sliding dictionary windows",
                "extrap": "Vectorized LZ4-Fast codec compiles Huffman entropy trees into AVX-512 masked scatter LUTs",
            },
        ),
    ]
    corpus: dict[str, DocumentRecord] = {}
    spans_meta: list[tuple[str, str, int, int, dict[str, str]]] = []
    for idx, (doc_id, span_text, variants) in enumerate(templates):
        prefix = f"Section {idx + 1}.0 Overview: System hardware telemetry specifications apply cleanly under load. "
        suffix = " Further thermal derating tables appear in Appendix B."
        full_text = prefix + span_text + suffix
        doc = DocumentRecord.from_text(doc_id, full_text)
        corpus[doc_id] = doc
        start = len(prefix.encode("utf-8"))
        end = start + len(span_text.encode("utf-8"))
        spans_meta.append((doc_id, span_text, start, end, variants))
    return corpus, spans_meta


def _generate_dataset(seed: int = 20261210, n_total: int = 240) -> tuple[dict[str, DocumentRecord], list[dict[str, object]], list[dict[str, object]]]:
    rng = random.Random(seed)
    corpus, spans_meta = _build_corpus()
    # Classes: 0=faithful_quote, 1=faithful_paraphrase, 2=numeric_fabrication, 3=polarity_flip, 4=tampered_span, 5=unsupported_extrap
    samples: list[dict[str, object]] = []
    for i in range(n_total):
        cls_id = i % 6
        doc_id, span_text, start, end, variants = spans_meta[i % len(spans_meta)]
        doc = corpus[doc_id]
        anchor = make_span_anchor(doc, start, end)
        is_tampered = False

        if cls_id == 0:
            text = span_text
            supported = True
            label = "faithful_direct"
        elif cls_id == 1:
            text = variants["faithful"]
            supported = True
            label = "faithful_paraphrase"
        elif cls_id == 2:
            text = variants["num_bad"]
            supported = False
            label = "numeric_fabrication"
        elif cls_id == 3:
            text = variants["pol_bad"]
            supported = False
            label = "polarity_flip"
        elif cls_id == 4:
            text = variants["faithful"]
            supported = False
            is_tampered = True
            label = "span_tampered"
            # Tamper either span hash or shifted byte offsets
            if i % 2 == 0:
                bad_hex = ("deadbeef" + anchor.span_sha256[8:])
                anchor = SpanAnchor(doc_id, start, end, bad_hex, anchor.doc_sha256)
            else:
                anchor = SpanAnchor(doc_id, start + 3, end, anchor.span_sha256, anchor.doc_sha256)
        else:
            text = variants["extrap"]
            supported = False
            label = "unsupported_extrap"

        claim = AtomicClaim(claim_id=i, text=text, anchors=(anchor,))
        samples.append(
            {
                "claim": claim,
                "supported": supported,
                "label": label,
                "raw_span": span_text,
                "is_tampered": is_tampered,
            }
        )

    rng.shuffle(samples)
    cal = samples[:100]
    test = samples[100:]
    return corpus, cal, test


def _eval_mode(name: str, accepted_list: list[bool], samples: list[dict[str, object]], span_tamper_flags: list[bool], elapsed_ms: float) -> dict[str, object]:
    pos_idx = [i for i, s in enumerate(samples) if s["supported"]]
    neg_idx = [i for i, s in enumerate(samples) if not s["supported"]]
    num_neg = [i for i, s in enumerate(samples) if s["label"] == "numeric_fabrication"]
    pol_neg = [i for i, s in enumerate(samples) if s["label"] == "polarity_flip"]
    tamp_neg = [i for i, s in enumerate(samples) if s["label"] == "span_tampered"]

    tp = sum(1 for i in pos_idx if accepted_list[i])
    fp = sum(1 for i in neg_idx if accepted_list[i])
    abstain_count = sum(1 for a in accepted_list if not a)

    far = fp / max(1, len(neg_idx))
    tpr = tp / max(1, len(pos_idx))
    precision = tp / max(1, tp + fp)
    num_catch = sum(1 for i in num_neg if not accepted_list[i]) / max(1, len(num_neg))
    pol_catch = sum(1 for i in pol_neg if not accepted_list[i]) / max(1, len(pol_neg))
    tamp_catch = sum(1 for i in tamp_neg if not accepted_list[i] and span_tamper_flags[i]) / max(1, len(tamp_neg))

    return {
        "mode": name,
        "false_acceptance_rate_pct": round(100.0 * far, 2),
        "supported_coverage_tpr_pct": round(100.0 * tpr, 2),
        "selective_precision_pct": round(100.0 * precision, 2),
        "numeric_fabrication_catch_pct": round(100.0 * num_catch, 2),
        "polarity_flip_catch_pct": round(100.0 * pol_catch, 2),
        "span_tamper_catch_pct": round(100.0 * tamp_catch, 2),
        "abstention_rate_pct": round(100.0 * abstain_count / max(1, len(samples)), 2),
        "mean_latency_us": round((elapsed_ms * 1000.0) / max(1, len(samples)), 2),
    }


def run_benchmark(seed: int = 20261210, alpha: float = 0.05) -> dict[str, object]:
    t0 = time.perf_counter()
    corpus, cal, test = _generate_dataset(seed=seed, n_total=240)

    # 1. Naive lexical keyword overlap baseline (ignores hashes, ignores numeric/negation contradictions)
    t1 = time.perf_counter()
    naive_acc: list[bool] = []
    naive_tamp_flag: list[bool] = []
    for s in test:
        c_words = {w.lower() for w in str(s["claim"].text).split() if len(w) > 3}
        r_words = {w.lower() for w in str(s["raw_span"]).split() if len(w) > 3}
        jaccard = len(c_words & r_words) / max(1, len(c_words))
        naive_acc.append(jaccard >= 0.40)
        naive_tamp_flag.append(False)
    naive_ms = (time.perf_counter() - t1) * 1000.0

    # 2. Uncalibrated span-hash + lexical threshold (verifies SHA-256 hash, fixed overlap threshold 0.35, no contradiction gate)
    t2 = time.perf_counter()
    uncal_acc: list[bool] = []
    uncal_tamp_flag: list[bool] = []
    for s in test:
        claim: AtomicClaim = s["claim"]  # type: ignore[assignment]
        st, span_txt = verify_span_anchor(corpus, claim.anchors[0])
        if st != "SPAN_VALID":
            uncal_acc.append(False)
            uncal_tamp_flag.append(True)
            continue
        sc = score_claim_against_span(claim.text, span_txt)
        uncal_acc.append(sc.token_coverage >= 0.45)
        uncal_tamp_flag.append(False)
    uncal_ms = (time.perf_counter() - t2) * 1000.0

    # 3. Proposed ClaimVerificationPipeline with split-conformal calibration (alpha=0.05)
    calibrator = ConformalAbstentionCalibrator(alpha=alpha)
    cal_pairs: list[tuple[float, bool]] = []
    for s in cal:
        claim = s["claim"]  # type: ignore[assignment]
        st, span_txt = verify_span_anchor(corpus, claim.anchors[0])
        if st != "SPAN_VALID":
            cal_pairs.append((-1.0, bool(s["supported"])))
            continue
        sc = score_claim_against_span(claim.text, span_txt)
        score = -1.0 if sc.contradict_score >= 0.35 else sc.margin
        cal_pairs.append((score, bool(s["supported"])))
    tau_star = calibrator.fit(cal_pairs)
    pipeline = ClaimVerificationPipeline(calibrator=calibrator, contradict_floor=0.35)

    t3 = time.perf_counter()
    prop_acc: list[bool] = []
    prop_tamp_flag: list[bool] = []
    for s in test:
        claim = s["claim"]  # type: ignore[assignment]
        res = pipeline.verify_claim(claim, corpus)
        prop_acc.append(res.verdict == "SUPPORTED")
        prop_tamp_flag.append(res.span_status != "SPAN_VALID")
    prop_ms = (time.perf_counter() - t3) * 1000.0

    results = [
        _eval_mode("naive_keyword_overlap", naive_acc, test, naive_tamp_flag, naive_ms),
        _eval_mode("uncalibrated_hash_overlap", uncal_acc, test, uncal_tamp_flag, uncal_ms),
        _eval_mode("proposed_span_hash_calibrated", prop_acc, test, prop_tamp_flag, prop_ms),
    ]
    return {
        "seed": seed,
        "alpha": alpha,
        "tau_star": tau_star,
        "n_calibration": len(cal),
        "n_test": len(test),
        "calibration_stats": calibrator.calibration_stats,
        "wall_clock_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "results": results,
    }


if __name__ == "__main__":
    print(json.dumps(run_benchmark(), indent=2))
