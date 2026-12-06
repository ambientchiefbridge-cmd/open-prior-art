import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

from render_disclosure import build_html_document, markdown_to_body_html, sanitize_svg  # noqa: E402
from timestamp_proof import compute_bundle_payload_sha256, sha256_file  # noqa: E402
from verify_disclosure import verify_disclosure  # noqa: E402
from test_timestamp_proof import _synthetic_tsr  # noqa: E402


def _make_valid_disclosure(root: Path, did: str = "ai-infra-9999") -> Path:
    disc = root / "disclosures" / did
    (disc / "code").mkdir(parents=True)
    (disc / "diagrams").mkdir(parents=True)
    (root / "docs" / "disclosures" / did).mkdir(parents=True)

    (disc / "code" / "engine.py").write_text("def add(a: int, b: int) -> int:\n    return a + b\n", encoding="utf-8", newline="\n")
    (disc / "code" / "test_engine.py").write_text(
        "import unittest\nfrom engine import add\n"
        "class T(unittest.TestCase):\n"
        "    def test_1(self): self.assertEqual(add(1, 2), 3)\n"
        "    def test_2(self): self.assertEqual(add(0, 0), 0)\n"
        "    def test_3(self): self.assertEqual(add(-1, 1), 0)\n"
        "if __name__ == '__main__': unittest.main()\n",
        encoding="utf-8",
        newline="\n",
    )
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 600 200">'
        '<rect x="10" y="10" width="180" height="80" fill="#eef" stroke="#222"/>'
        '<text x="30" y="55" font-size="14">Deterministic Router Core</text>'
        '<rect x="260" y="10" width="220" height="80" fill="#efe" stroke="#222"/>'
        '<text x="280" y="55" font-size="14">Merkle Execution Receipt Store</text>'
        '<line x1="190" y1="50" x2="260" y2="50" stroke="#222" stroke-width="2"/>'
        '</svg>\n'
    )
    (disc / "diagrams" / "architecture.svg").write_text(svg, encoding="utf-8", newline="\n")

    filler = " ".join(f"technical_parameter_{i} validates deterministic invariant behavior across execution epochs." for i in range(260))
    parts = filler.split()
    md = "\n".join([
        f"# Sample Defensive Disclosure ({did})",
        "",
        "CPC Classifications: G06N 20/00, G06F 9/50",
        "",
        "## Problem Statement & Closest Prior Art",
        " ".join(parts[0:220]),
        "",
        "## Detailed Technical Architecture",
        "![Architecture Diagram](diagrams/architecture.svg)",
        " ".join(parts[220:440]),
        "",
        "## Algorithms, Data Structures & Operating Parameters",
        " ".join(parts[440:660]),
        "",
        "## Worked Example & Reproducible Benchmarks",
        " ".join(parts[660:880]),
        "",
        "## Edge Cases & Failure Modes",
        " ".join(parts[880:1100]),
        "",
        "## Verification Summary",
        "All three deterministic unit tests execute cleanly in an isolated directory.",
        "",
        "## License & AI-Assistance Disclosure",
        "Disclosure text and diagrams are dedicated under CC0-1.0. Reference code is licensed under Apache-2.0. Drafted and verified with AI assistance.",
        "",
    ])
    (disc / "disclosure.md").write_text(md, encoding="utf-8", newline="\n")

    pa = {
        "schema": "open-prior-art-scan.v1",
        "disclosure_id": did,
        "novelty_verdict": "NOVEL_DELTA_CONFIRMED",
        "closest_references": [
            {"source": "openalex", "title": "Ref 1", "year": 2024, "url": "https://doi.org/10.1000/a"},
            {"source": "arxiv", "title": "Ref 2", "year": 2024, "url": "https://arxiv.org/abs/2401.0001"},
            {"source": "openalex", "title": "Ref 3", "year": 2023, "url": "https://doi.org/10.1000/b"},
        ],
    }
    (disc / "prior_art_report.json").write_text(json.dumps(pa, indent=2) + "\n", encoding="utf-8", newline="\n")

    # Minimal valid multi-page PDF built with reportlab or pypdf? Build genuine 2-page PDF via reportlab if installed, else valid 2-page raw PDF
    pdf_bytes = _build_minimal_two_page_pdf()
    (disc / "disclosure.pdf").write_bytes(pdf_bytes)

    body_html = markdown_to_body_html(md, disc)
    page_html = build_html_document(did, "Sample Title", "ai-infra", ["G06N 20/00"], "Abstract text", "2026-12-05", "Gemini 4", body_html, "0" * 64)
    html_path = root / "docs" / "disclosures" / did / "index.html"
    html_path.write_text(page_html, encoding="utf-8", newline="\n")

    payload_sha, included = compute_bundle_payload_sha256(disc)
    nonce = 0x1122334455667788
    tsr = _synthetic_tsr(bytes.fromhex(payload_sha), nonce)
    (disc / "timestamp.tsr").write_bytes(tsr)
    (disc / "timestamp_proof.json").write_text(
        json.dumps({"tsa_url": "https://freetsa.org/tsr", "payload_sha256": payload_sha, "nonce_hex": f"{nonce:x}", "included_files": included}) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    files_list = []
    for fp in sorted(disc.rglob("*")):
        if fp.is_file() and fp.name != "manifest.json":
            files_list.append({"path": fp.relative_to(root).as_posix(), "bytes": fp.stat().st_size, "sha256": sha256_file(fp)})
    files_list.append({"path": html_path.relative_to(root).as_posix(), "bytes": html_path.stat().st_size, "sha256": sha256_file(html_path)})

    manifest = {
        "schema": "open-prior-art-manifest.v1",
        "disclosure_id": did,
        "track": "ai-infra",
        "cpc": ["G06N 20/00"],
        "title": "Sample Title",
        "abstract": "Abstract text",
        "published_at_utc": "2026-12-05T20:00:00Z",
        "disclosure_license": "CC0-1.0",
        "code_license": "Apache-2.0",
        "tests_ran": 3,
        "payload_sha256": payload_sha,
        "timestamp_tsa_url": "https://freetsa.org/tsr",
        "files": files_list,
    }
    (disc / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    return disc


def _build_minimal_two_page_pdf() -> bytes:
    """Create a real, pypdf-parseable 2-page PDF >= 5500 bytes without external dependencies."""
    objs: list[bytes] = []
    objs.append(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n")
    objs.append(b"2 0 obj\n<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 >>\nendobj\n")
    objs.append(b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 5 0 R /Resources << /Font << /F1 7 0 R >> >> >>\nendobj\n")
    objs.append(b"4 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 6 0 R /Resources << /Font << /F1 7 0 R >> >> >>\nendobj\n")
    stream1 = b"BT /F1 12 Tf 72 720 Td (Open Prior Art Page 1 " + (b"X" * 2800) + b") Tj ET"
    stream2 = b"BT /F1 12 Tf 72 720 Td (Open Prior Art Page 2 " + (b"Y" * 2800) + b") Tj ET"
    objs.append(f"5 0 obj\n<< /Length {len(stream1)} >>\nstream\n".encode() + stream1 + b"\nendstream\nendobj\n")
    objs.append(f"6 0 obj\n<< /Length {len(stream2)} >>\nstream\n".encode() + stream2 + b"\nendstream\nendobj\n")
    objs.append(b"7 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n")

    out = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objs:
        offsets.append(len(out))
        out.extend(obj)
    xref_pos = len(out)
    out.extend(f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode())
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode())
    out.extend(f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode())
    return bytes(out)


class TestRenderAndVerify(unittest.TestCase):
    def test_sanitize_svg_strips_scripts(self) -> None:
        dirty = '<svg onload="alert(1)"><script>bad()</script><rect width="10" height="10"/></svg>'
        clean = sanitize_svg(dirty)
        self.assertNotIn("<script", clean)
        self.assertNotIn("onload", clean)

    def test_verify_disclosure_accepts_valid_bundle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_valid_disclosure(root)
            ok, errors, meta = verify_disclosure("ai-infra-9999", root, run_tests=True, check_local_private=False)
            self.assertTrue(ok, f"Unexpected errors: {errors}")
            self.assertEqual(meta["tests_ran"], 3)

    def test_verify_disclosure_rejects_failing_code_or_placeholder(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            disc = _make_valid_disclosure(root)
            # Inject TODO into disclosure.md
            md_path = disc / "disclosure.md"
            md_path.write_text(md_path.read_text(encoding="utf-8") + "\nTODO finish later\n", encoding="utf-8", newline="\n")
            ok, errors, _ = verify_disclosure("ai-infra-9999", root, run_tests=True, check_local_private=False)
            self.assertFalse(ok)
            self.assertTrue(any("placeholder" in e.lower() for e in errors))


if __name__ == "__main__":
    unittest.main()
