# Copyright 2026 Ambient Chief Bridge / Open Prior Art Archive
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Deterministic unittest verification suite for ClaimVerificationPipeline."""
from __future__ import annotations

import unittest

from benchmark import run_benchmark
from claim_verifier import (
    AtomicClaim,
    ClaimVerificationPipeline,
    ConformalAbstentionCalibrator,
    DocumentRecord,
    SpanAnchor,
    decompose_claims,
    make_span_anchor,
    score_claim_against_span,
    verify_span_anchor,
)


class TestClaimVerifier(unittest.TestCase):
    def setUp(self) -> None:
        self.text = (
            "Section 1: \u03bcs timers drift below 85 ns over 40 km links; "
            "CRC32C frames stay bounded under 1.20 pu fault current."
        )
        self.doc = DocumentRecord.from_text("doc-utf8", self.text)
        self.corpus = {"doc-utf8": self.doc}

    def test_exact_utf8_span_hash_and_one_byte_tamper_detection(self) -> None:
        raw = self.doc.raw_bytes
        prefix = "Section 1: "
        span = "\u03bc" + "s timers drift below 85 ns over 40 km links"
        start = len(prefix.encode("utf-8"))
        end = start + len(span.encode("utf-8"))
        anchor = make_span_anchor(self.doc, start, end)

        status, recovered = verify_span_anchor(self.corpus, anchor)
        self.assertEqual(status, "SPAN_VALID")
        self.assertEqual(recovered, span)

        # Mid-UTF-8-codepoint slice (inside 2-byte 'mu' U+03BC) must be rejected cleanly
        mid_bad = SpanAnchor("doc-utf8", start + 1, end, anchor.span_sha256, anchor.doc_sha256)
        st_mid, _ = verify_span_anchor(self.corpus, mid_bad)
        self.assertEqual(st_mid, "SPAN_OUT_OF_BOUNDS")

        # 1-hex-char hash tamper rejected cleanly
        flipped = ("0" if anchor.span_sha256[0] != "0" else "1") + anchor.span_sha256[1:]
        bad_hash = SpanAnchor("doc-utf8", start, end, flipped, anchor.doc_sha256)
        st_hash, _ = verify_span_anchor(self.corpus, bad_hash)
        self.assertEqual(st_hash, "SPAN_HASH_MISMATCH")

        # Document content digest mismatch rejected
        wrong_doc_hash = SpanAnchor("doc-utf8", start, end, anchor.span_sha256, "f" * 64)
        st_doc, _ = verify_span_anchor(self.corpus, wrong_doc_hash)
        self.assertEqual(st_doc, "DOC_HASH_MISMATCH")

    def test_compound_draft_decomposition_preserves_anchors(self) -> None:
        raw_b = self.doc.raw_bytes
        idx_semi = raw_b.index(b"; ")
        a1 = make_span_anchor(self.doc, 11, idx_semi)
        a2 = make_span_anchor(self.doc, idx_semi + 2, len(raw_b))
        draft = (
            f"Timers hold drift below 85 ns [doc-utf8:{a1.byte_start}-{a1.byte_end}#{a1.span_sha256[:16]}]; "
            f"CRC32C frames stay bounded under 1.20 pu [doc-utf8:{a2.byte_start}-{a2.byte_end}#{a2.span_sha256[:16]}]."
        )
        claims = decompose_claims(draft, self.corpus)
        self.assertEqual(len(claims), 2)
        self.assertEqual(claims[0].anchors[0].doc_id, "doc-utf8")
        self.assertEqual(claims[1].anchors[0].byte_start, a2.byte_start)

    def test_adversarial_numeric_polarity_and_identifier_contradictions(self) -> None:
        span = "NVMe queue rings use SHA-256 commits and keep latency below 12 us."
        doc = DocumentRecord.from_text("doc-1", span)
        anchor = make_span_anchor(doc, 0, len(doc.raw_bytes))
        cal = ConformalAbstentionCalibrator(alpha=0.05)
        cal.tau_star = 0.20
        pipe = ClaimVerificationPipeline(calibrator=cal)

        faithful = AtomicClaim(0, "NVMe queue rings use SHA-256 commits holding latency below 12 us", (anchor,))
        num_fab = AtomicClaim(1, "NVMe queue rings use SHA-256 commits holding latency below 99 us", (anchor,))
        pol_flip = AtomicClaim(2, "NVMe queue rings increase latency above 12 us using SHA-256 commits", (anchor,))
        id_swap = AtomicClaim(3, "NVMe queue rings use MD5 commits holding latency below 12 us", (anchor,))

        self.assertEqual(pipe.verify_claim(faithful, {"doc-1": doc}).verdict, "SUPPORTED")
        self.assertEqual(pipe.verify_claim(num_fab, {"doc-1": doc}).verdict, "CONTRADICTED")
        self.assertEqual(pipe.verify_claim(pol_flip, {"doc-1": doc}).verdict, "CONTRADICTED")
        self.assertEqual(pipe.verify_claim(id_swap, {"doc-1": doc}).verdict, "CONTRADICTED")

    def test_missing_or_tampered_citations_trigger_abstention(self) -> None:
        pipe = ClaimVerificationPipeline()
        c_missing = AtomicClaim(0, "Unanchored claim with zero citations.", ())
        r_missing = pipe.verify_claim(c_missing, self.corpus)
        self.assertEqual(r_missing.verdict, "ABSTAIN_SPAN_INVALID")
        self.assertEqual(r_missing.span_status, "SPAN_MISSING")

        c_doc_missing = AtomicClaim(1, "Missing doc claim", (SpanAnchor("unknown-doc", 0, 5, "a" * 32),))
        r_doc = pipe.verify_claim(c_doc_missing, self.corpus)
        self.assertEqual(r_doc.verdict, "ABSTAIN_SPAN_INVALID")
        self.assertEqual(r_doc.span_status, "DOC_MISSING")

    def test_conformal_calibrator_enforces_target_far_bound(self) -> None:
        cal = ConformalAbstentionCalibrator(alpha=0.05)
        samples = [(-0.4 + 0.01 * i, False) for i in range(60)] + [(0.45 + 0.01 * i, True) for i in range(40)]
        tau = cal.fit(samples)
        self.assertGreater(tau, 0.15)
        self.assertLessEqual(cal.calibration_stats["cal_far"], 0.05)
        self.assertGreater(cal.calibration_stats["cal_tpr"], 0.90)

    def test_benchmark_determinism_and_far_dominance(self) -> None:
        r1 = run_benchmark(seed=20261210, alpha=0.05)
        r2 = run_benchmark(seed=20261210, alpha=0.05)
        self.assertEqual(r1["tau_star"], r2["tau_star"])
        clean1 = [{k: v for k, v in row.items() if k != "mean_latency_us"} for row in r1["results"]]  # type: ignore[union-attr]
        clean2 = [{k: v for k, v in row.items() if k != "mean_latency_us"} for row in r2["results"]]  # type: ignore[union-attr]
        self.assertEqual(clean1, clean2)
        naive, uncal, prop = clean1
        self.assertEqual(prop["false_acceptance_rate_pct"], 0.0)
        self.assertGreater(naive["false_acceptance_rate_pct"], 40.0)
        self.assertGreater(uncal["false_acceptance_rate_pct"], 25.0)
        self.assertEqual(prop["span_tamper_catch_pct"], 100.0)
        self.assertEqual(prop["supported_coverage_tpr_pct"], 100.0)


if __name__ == "__main__":
    unittest.main()
