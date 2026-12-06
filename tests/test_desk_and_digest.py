import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

from render_site import render_site  # noqa: E402
from weekly_digest import build_weekly_digest  # noqa: E402
from test_render_and_verify import _make_valid_disclosure  # noqa: E402


class TestDeskAndDigest(unittest.TestCase):
    def test_catalog_has_36_unique_topics_across_6_tracks(self) -> None:
        domains = json.loads((ROOT / "catalog" / "domains.json").read_text(encoding="utf-8"))
        topics = json.loads((ROOT / "catalog" / "topics.json").read_text(encoding="utf-8"))["topics"]
        track_ids = {t["id"] for t in domains["tracks"]}
        self.assertEqual(len(track_ids), 6)
        self.assertGreaterEqual(len(topics), 36)
        ids = [t["id"] for t in topics]
        self.assertEqual(len(ids), len(set(ids)))
        for tid in track_ids:
            self.assertGreaterEqual(sum(1 for t in topics if t["track"] == tid), 6)

    def test_render_site_and_weekly_digest_generate_kits(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            offload = Path(tmp) / "offload"
            (root / "catalog").mkdir(parents=True)
            (root / "catalog" / "topics.json").write_text(
                (ROOT / "catalog" / "topics.json").read_text(encoding="utf-8"),
                encoding="utf-8",
            )
            _make_valid_disclosure(root, "ai-infra-9999")
            stats = render_site(root)
            self.assertEqual(stats["published_count"], 1)
            self.assertTrue((root / "CATALOG.md").is_file())
            self.assertTrue((root / "docs" / "sitemap.xml").is_file())
            self.assertTrue((root / "docs" / "feed.xml").is_file())

            res = build_weekly_digest(root, offload_root=offload, days=30, top_n=5, force=True)
            self.assertEqual(res["status"], "generated")
            self.assertEqual(len(res["kits"]), 1)
            kit_dir = Path(res["kits"][0])
            self.assertTrue((kit_dir / "ai-infra-9999_disclosure.pdf").is_file())
            self.assertTrue((kit_dir / "TDCOMMONS_SUBMISSION_CARD.md").is_file())


if __name__ == "__main__":
    unittest.main()
