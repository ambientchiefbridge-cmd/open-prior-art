import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import prior_art_scan  # noqa: E402


class TestPriorArtScan(unittest.TestCase):
    def test_overlap_distinguishes_duplicate_vs_distinct(self) -> None:
        cand = "Capability-Pinned Deterministic Tool-Call Router with Merkle Execution Receipts"
        same = "Capability-Pinned Deterministic Tool-Call Router with Merkle Execution Receipts"
        diff = "Adaptive Droop Inverter Virtual Inertia Control for Microgrids"
        self.assertGreaterEqual(prior_art_scan.compute_overlap(cand, same), 0.9)
        self.assertLess(prior_art_scan.compute_overlap(cand, diff), 0.2)

    def test_scan_prior_art_confirms_novel_delta_with_mocked_sources(self) -> None:
        fake_oa = [
            {"source": "openalex", "id": "W1", "title": "Agent tool routing survey", "year": 2024, "url": "https://doi.org/10.1000/1", "snippet": "Survey of routing."},
            {"source": "openalex", "id": "W2", "title": "Audit logs using hash chains", "year": 2023, "url": "https://doi.org/10.1000/2", "snippet": "Hash chain logs."},
        ]
        fake_arx = [
            {"source": "arxiv", "id": "2401.00001", "title": "Speculative prefetching in distributed RPC", "year": 2024, "url": "https://arxiv.org/abs/2401.00001", "snippet": "Prefetching RPC."},
        ]
        with tempfile.TemporaryDirectory() as tmp, \
             mock.patch.object(prior_art_scan, "query_openalex", return_value=fake_oa), \
             mock.patch.object(prior_art_scan, "query_arxiv", return_value=fake_arx), \
             mock.patch.object(prior_art_scan, "query_europepmc", return_value=[]), \
             mock.patch.object(prior_art_scan, "query_uspto_patentsview", return_value=([], "skipped_no_api_key")):
            out = Path(tmp) / "prior_art_report.json"
            report = prior_art_scan.scan_prior_art(
                "ai-infra-0001",
                "ai-infra",
                "Capability-Pinned Deterministic Tool-Call Router with Merkle Receipts",
                ["tool router", "merkle receipts"],
                out,
            )
            self.assertEqual(report["novelty_verdict"], "NOVEL_DELTA_CONFIRMED")
            self.assertEqual(len(report["closest_references"]), 3)
            self.assertTrue(out.is_file())
            self.assertEqual(json.loads(out.read_text(encoding="utf-8"))["source_status"]["uspto_patentsview"], "skipped_no_api_key")

    def test_scan_prior_art_flags_exact_duplicate(self) -> None:
        dup_title = "Capability-Pinned Deterministic Tool-Call Router with Merkle Execution Receipts"
        fake_oa = [
            {"source": "openalex", "id": "W9", "title": dup_title, "year": 2025, "url": "https://doi.org/10.1000/9", "snippet": dup_title},
            {"source": "openalex", "id": "W10", "title": "Other paper", "year": 2024, "url": "https://doi.org/10.1000/10", "snippet": "Other."},
            {"source": "openalex", "id": "W11", "title": "Third paper", "year": 2024, "url": "https://doi.org/10.1000/11", "snippet": "Third."},
        ]
        with tempfile.TemporaryDirectory() as tmp, \
             mock.patch.object(prior_art_scan, "query_openalex", return_value=fake_oa), \
             mock.patch.object(prior_art_scan, "query_arxiv", return_value=[]), \
             mock.patch.object(prior_art_scan, "query_europepmc", return_value=[]), \
             mock.patch.object(prior_art_scan, "query_uspto_patentsview", return_value=([], "skipped_no_api_key")):
            out = Path(tmp) / "prior_art_report.json"
            report = prior_art_scan.scan_prior_art("ai-infra-0001", "ai-infra", dup_title, ["q1"], out)
            self.assertEqual(report["novelty_verdict"], "DUPLICATE_PRIOR_ART")


if __name__ == "__main__":
    unittest.main()
