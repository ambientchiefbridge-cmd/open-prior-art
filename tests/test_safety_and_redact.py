import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

from safety_and_redact import scan_directory, scan_text  # noqa: E402


class TestSafetyAndRedact(unittest.TestCase):
    def test_clean_technical_text_passes(self) -> None:
        text = "A deterministic Merkle Mountain Range checkpointing engine with RFC 3161 proofs."
        self.assertEqual(scan_text(text, check_local_private=False), [])

    def test_blocks_confidential_and_dual_use_patterns(self) -> None:
        samples = [
            "internal note mentioning clinic operations and athenahealth schedule",
            "Patient Name: Jane Doe with ICD-10 E66.9",
            "attorney-client privileged memo for opposing counsel",
            "leaked token ghp_1234567890abcdef1234567890",
            "protocol for gain-of-function pathogen aerosol enhancement",
            "custom ransomware payload dropper",
        ]
        for s in samples:
            hits = scan_text(s, check_local_private=False)
            self.assertTrue(hits, f"Expected violation for: {s}")

    def test_local_private_terms_env_override_blocks_without_echoing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            terms_path = Path(tmp) / "terms.json"
            secret_word = "ZebraConfidentialMatter99"
            terms_path.write_text(json.dumps({"case_words": [secret_word], "personal_terms": []}), encoding="utf-8")
            work = Path(tmp) / "bundle"
            work.mkdir()
            (work / "doc.md").write_text(f"Contains {secret_word} inside.", encoding="utf-8")
            old = os.environ.get("OPEN_PRIOR_ART_REDACT_TERMS")
            os.environ["OPEN_PRIOR_ART_REDACT_TERMS"] = str(terms_path)
            try:
                violations = scan_directory(work, check_local_private=True)
            finally:
                if old is None:
                    os.environ.pop("OPEN_PRIOR_ART_REDACT_TERMS", None)
                else:
                    os.environ["OPEN_PRIOR_ART_REDACT_TERMS"] = old
            self.assertEqual(len(violations), 1)
            self.assertNotIn(secret_word, violations[0])


if __name__ == "__main__":
    unittest.main()
