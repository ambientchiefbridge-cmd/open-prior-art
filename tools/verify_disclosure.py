#!/usr/bin/env python3
"""Deterministic 3-Stage Verification Gate for open-prior-art disclosures.

Gate A: Executable enablement (runs bundled code/ unittest suite in clean temp dir).
Gate B: Prior-art delta report, required technical sections, SVG diagram, dedup check.
Gate C: Confidentiality/safety redaction, PDF structure/page check, RFC 3161 TSR, SHA-256 manifest.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from safety_and_redact import scan_directory  # noqa: E402
from timestamp_proof import compute_bundle_payload_sha256, sha256_file, verify_tsr  # noqa: E402

REQUIRED_SECTIONS: tuple[str, ...] = (
    "Problem Statement & Closest Prior Art",
    "Detailed Technical Architecture",
    "Algorithms, Data Structures & Operating Parameters",
    "Worked Example & Reproducible Benchmarks",
    "Edge Cases & Failure Modes",
    "Verification Summary",
    "License & AI-Assistance Disclosure",
)
CPC_RE = re.compile(r"\b[A-HY]\d{2}[A-Z](?:\s*\d+/\d+)?\b")
PLACEHOLDER_RE = re.compile(r"\b(?:TODO|TBD|FIXME|lorem\s+ipsum)\b|\[(?:insert|placeholder)[^\]]*\]", re.IGNORECASE)
TEST_COUNT_RE = re.compile(r"Ran\s+(\d+)\s+tests?\s+in\s+", re.IGNORECASE)
SVG_REF_RE = re.compile(r"diagrams/[A-Za-z0-9._-]+\.svg")
MIN_PROSE_WORDS = 900
MIN_TESTS = 3
MAX_SHINGLE_SIMILARITY = 0.55


def _strip_code_fences(md_text: str) -> str:
    return re.sub(r"```.*?```", " ", md_text, flags=re.S)


def _shingles(text: str, k: int = 4) -> set[tuple[str, ...]]:
    toks = re.findall(r"[a-z0-9]+", text.lower())
    if len(toks) < k:
        return set()
    return {tuple(toks[i : i + k]) for i in range(len(toks) - k + 1)}


def _run_gate_a(code_dir: Path, timeout: int = 120) -> tuple[bool, list[str], dict[str, Any]]:
    errors: list[str] = []
    meta: dict[str, Any] = {"tests_ran": 0, "exit_code": -1, "output_tail": ""}
    if not code_dir.is_dir():
        return False, ["Gate A: missing disclosures/<id>/code/ directory"], meta
    test_files = sorted(code_dir.glob("test_*.py"))
    if not test_files:
        return False, ["Gate A: no test_*.py files found in code/"], meta

    tmp = Path(tempfile.mkdtemp(prefix="opa-gate-a-"))
    try:
        work = tmp / "code"
        shutil.copytree(code_dir, work, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        proc = subprocess.run(
            [sys.executable, "-m", "unittest", "discover", "-s", ".", "-p", "test_*.py", "-v"],
            cwd=work,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
        combined = (proc.stdout + "\n" + proc.stderr).strip()
        meta["exit_code"] = proc.returncode
        meta["output_tail"] = combined[-1500:]
        m = TEST_COUNT_RE.search(combined)
        n_tests = int(m.group(1)) if m else 0
        meta["tests_ran"] = n_tests
        if proc.returncode != 0:
            errors.append(f"Gate A: unittest failed with exit code {proc.returncode}")
        if n_tests < MIN_TESTS:
            errors.append(f"Gate A: expected at least {MIN_TESTS} passing tests, found {n_tests}")
        if "OK" not in combined.splitlines()[-3:]:
            errors.append("Gate A: unittest output did not end with OK")
    except subprocess.TimeoutExpired:
        errors.append(f"Gate A: unittest timed out after {timeout}s")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return not errors, errors, meta


def _run_gate_b(root: Path, disclosure_id: str, disc_dir: Path) -> tuple[bool, list[str]]:
    errors: list[str] = []

    # 1. Prior-art report
    pa_path = disc_dir / "prior_art_report.json"
    if not pa_path.is_file():
        errors.append("Gate B: missing prior_art_report.json")
    else:
        try:
            pa = json.loads(pa_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(f"Gate B: invalid prior_art_report.json ({exc})")
            pa = {}
        if pa.get("novelty_verdict") != "NOVEL_DELTA_CONFIRMED":
            errors.append(f"Gate B: novelty_verdict must be NOVEL_DELTA_CONFIRMED, got {pa.get('novelty_verdict')!r}")
        refs = pa.get("closest_references") or []
        valid_refs = [r for r in refs if str(r.get("url") or "").startswith(("http://", "https://")) and r.get("title")]
        if len(valid_refs) < 3:
            errors.append(f"Gate B: prior_art_report.json needs >=3 closest references with URLs, found {len(valid_refs)}")

    # 2. disclosure.md checks
    md_path = disc_dir / "disclosure.md"
    if not md_path.is_file():
        errors.append("Gate B: missing disclosure.md")
        return False, errors

    raw_bytes = md_path.read_bytes()
    if b"\r" in raw_bytes:
        errors.append("Gate B: disclosure.md contains CR (\\r) line endings; LF required")
    try:
        md_text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        errors.append(f"Gate B: disclosure.md is not valid UTF-8 ({exc})")
        return False, errors

    prose_only = _strip_code_fences(md_text)
    words = re.findall(r"[A-Za-z0-9'-]+", prose_only)
    if len(words) < MIN_PROSE_WORDS:
        errors.append(f"Gate B: disclosure.md prose word count is {len(words)}, minimum is {MIN_PROSE_WORDS}")
    if not CPC_RE.search(md_text):
        errors.append("Gate B: disclosure.md missing CPC classification codes")

    md_lower = md_text.lower()
    for heading in REQUIRED_SECTIONS:
        if heading.lower() not in md_lower:
            errors.append(f"Gate B: disclosure.md missing required section '{heading}'")

    if PLACEHOLDER_RE.search(prose_only):
        errors.append("Gate B: disclosure.md contains placeholder text (TODO/TBD/placeholder)")
    if "cc0-1.0" not in md_lower and "cc0 1.0" not in md_lower:
        errors.append("Gate B: disclosure.md must explicitly state CC0-1.0 license for text/diagrams")
    if "apache-2.0" not in md_lower and "apache 2.0" not in md_lower:
        errors.append("Gate B: disclosure.md must explicitly state Apache-2.0 license for reference code")

    # 3. SVG diagrams
    diag_dir = disc_dir / "diagrams"
    svgs = sorted(diag_dir.glob("*.svg")) if diag_dir.is_dir() else []
    if not svgs:
        errors.append("Gate B: missing SVG diagram in diagrams/*.svg")
    else:
        for svg in svgs:
            stext = svg.read_text(encoding="utf-8", errors="replace")
            if "<svg" not in stext.lower():
                errors.append(f"Gate B: {svg.name} missing <svg element")
            if "<script" in stext.lower():
                errors.append(f"Gate B: {svg.name} contains disallowed <script> tag")
            if svg.stat().st_size < 400:
                errors.append(f"Gate B: {svg.name} too small ({svg.stat().st_size} bytes)")
        referenced = set(SVG_REF_RE.findall(md_text))
        if not referenced:
            errors.append("Gate B: disclosure.md does not reference any diagrams/*.svg file")

    # 4. Cross-disclosure similarity dedup
    cur_shingles = _shingles(prose_only)
    disclosures_root = root / "disclosures"
    if cur_shingles and disclosures_root.is_dir():
        for other_dir in sorted(disclosures_root.iterdir()):
            if not other_dir.is_dir() or other_dir.name == disclosure_id:
                continue
            other_md = other_dir / "disclosure.md"
            if not other_md.is_file():
                continue
            other_shingles = _shingles(_strip_code_fences(other_md.read_text(encoding="utf-8", errors="replace")))
            if not other_shingles:
                continue
            sim = len(cur_shingles & other_shingles) / max(1, len(cur_shingles | other_shingles))
            if sim >= MAX_SHINGLE_SIMILARITY:
                errors.append(f"Gate B: too similar to existing disclosure {other_dir.name} (4-gram Jaccard {sim:.3f})")

    return not errors, errors


def _run_gate_c(
    root: Path,
    disclosure_id: str,
    disc_dir: Path,
    check_local_private: bool = True,
) -> tuple[bool, list[str]]:
    errors: list[str] = []

    # 1. Safety & redaction scan
    for target in (disc_dir, root / "docs" / "disclosures" / disclosure_id):
        if target.exists():
            hits = scan_directory(target, check_local_private=check_local_private)
            for h in hits:
                errors.append(f"Gate C: safety/redaction violation: {h}")

    # 2. PDF integrity
    pdf_path = disc_dir / "disclosure.pdf"
    if not pdf_path.is_file():
        errors.append("Gate C: missing disclosure.pdf")
    else:
        pbytes = pdf_path.read_bytes()
        if not pbytes.startswith(b"%PDF-") or b"%%EOF" not in pbytes[-1024:]:
            errors.append("Gate C: disclosure.pdf missing %PDF- header or %%EOF trailer")
        if len(pbytes) < 5000:
            errors.append(f"Gate C: disclosure.pdf too small ({len(pbytes)} bytes)")
        try:
            import pypdf  # type: ignore[import-not-found]
            reader = pypdf.PdfReader(str(pdf_path))
            if len(reader.pages) < 2:
                errors.append(f"Gate C: disclosure.pdf has only {len(reader.pages)} page(s), expected >=2")
            extracted = "\n".join((p.extract_text() or "") for p in reader.pages)
            if "$$" in extracted:
                errors.append("Gate C: disclosure.pdf contains raw unrendered '$$' marker")
        except ImportError:
            pass
        except Exception as exc:
            errors.append(f"Gate C: pypdf failed to parse disclosure.pdf ({exc})")

    # 3. RFC 3161 timestamp verification
    tsr_path = disc_dir / "timestamp.tsr"
    proof_path = disc_dir / "timestamp_proof.json"
    if not tsr_path.is_file() or not proof_path.is_file():
        errors.append("Gate C: missing timestamp.tsr or timestamp_proof.json")
    else:
        try:
            proof = json.loads(proof_path.read_text(encoding="utf-8"))
            recomputed_hex, _ = compute_bundle_payload_sha256(disc_dir)
            if proof.get("payload_sha256") != recomputed_hex:
                errors.append(
                    f"Gate C: timestamp payload_sha256 mismatch (proof={proof.get('payload_sha256')}, current={recomputed_hex})"
                )
            ok_tsr, tsr_msg = verify_tsr(tsr_path.read_bytes(), recomputed_hex, proof.get("nonce_hex"))
            if not ok_tsr:
                errors.append(f"Gate C: RFC 3161 TSR invalid ({tsr_msg})")
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(f"Gate C: invalid timestamp_proof.json ({exc})")

    # 4. Manifest verification
    manifest_path = disc_dir / "manifest.json"
    if not manifest_path.is_file():
        errors.append("Gate C: missing manifest.json")
    else:
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(f"Gate C: invalid manifest.json ({exc})")
            return False, errors

        if manifest.get("disclosure_id") != disclosure_id:
            errors.append("Gate C: manifest disclosure_id mismatch")
        if manifest.get("disclosure_license") != "CC0-1.0":
            errors.append("Gate C: manifest disclosure_license must be CC0-1.0")
        if manifest.get("code_license") != "Apache-2.0":
            errors.append("Gate C: manifest code_license must be Apache-2.0")

        expected_files: dict[str, Path] = {}
        for fp in sorted(disc_dir.rglob("*")):
            if not fp.is_file() or "__pycache__" in fp.parts or fp.suffix == ".pyc":
                continue
            rel = fp.relative_to(root).as_posix()
            if fp.name == "manifest.json":
                continue
            expected_files[rel] = fp
        html_page = root / "docs" / "disclosures" / disclosure_id / "index.html"
        if not html_page.is_file():
            errors.append(f"Gate C: missing GitHub Pages file {html_page.relative_to(root).as_posix()}")
        else:
            expected_files[html_page.relative_to(root).as_posix()] = html_page

        listed = {f["path"]: f for f in (manifest.get("files") or []) if isinstance(f, dict) and f.get("path")}
        if set(listed.keys()) != set(expected_files.keys()):
            missing = sorted(set(expected_files.keys()) - set(listed.keys()))
            extra = sorted(set(listed.keys()) - set(expected_files.keys()))
            errors.append(f"Gate C: manifest file list mismatch (missing={missing}, extra={extra})")
        for rel, fp in expected_files.items():
            entry = listed.get(rel)
            if not entry:
                continue
            actual_bytes = fp.stat().st_size
            actual_sha = sha256_file(fp)
            if entry.get("bytes") != actual_bytes or entry.get("sha256") != actual_sha:
                errors.append(f"Gate C: manifest hash/size mismatch for {rel}")

    return not errors, errors


def verify_disclosure(
    disclosure_id: str,
    root: Path,
    run_tests: bool = True,
    check_local_private: bool = True,
) -> tuple[bool, list[str], dict[str, Any]]:
    disc_dir = root / "disclosures" / disclosure_id
    if not disc_dir.is_dir():
        return False, [f"Disclosure directory not found: {disc_dir}"], {}

    all_errors: list[str] = []
    gate_a_meta: dict[str, Any] = {}
    if run_tests:
        _, errs_a, gate_a_meta = _run_gate_a(disc_dir / "code")
        all_errors.extend(errs_a)
    _, errs_b = _run_gate_b(root, disclosure_id, disc_dir)
    all_errors.extend(errs_b)
    _, errs_c = _run_gate_c(root, disclosure_id, disc_dir, check_local_private=check_local_private)
    all_errors.extend(errs_c)
    return not all_errors, all_errors, gate_a_meta


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Verify a single open-prior-art disclosure bundle.")
    ap.add_argument("disclosure_id")
    ap.add_argument("--root", default=str(TOOLS_DIR.parent))
    ap.add_argument("--ci", action="store_true", help="Disable Zachs_PC local private redact file lookup")
    ap.add_argument("--skip-tests", action="store_true", help="Skip Gate A execution (used only in non-executing judge)")
    args = ap.parse_args(argv)

    ok, errors, meta = verify_disclosure(
        args.disclosure_id,
        Path(args.root).resolve(),
        run_tests=not args.skip_tests,
        check_local_private=not args.ci,
    )
    if ok:
        tests_note = f"tests_ran={meta.get('tests_ran', 'skipped')}"
        print(f"ACCEPTED: {args.disclosure_id} ({tests_note})")
        return 0
    print(f"REJECTED: {args.disclosure_id}")
    for err in errors:
        print(f"  - {err}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
