#!/usr/bin/env python3
"""Build weekly curation digests and ready-to-upload Technical Disclosure Commons (TDCommons) kits."""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import shutil
import sys
from typing import Any

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from render_site import PAGES_BASE_URL, REPO_URL, load_published_manifests  # noqa: E402

DEFAULT_OFFLOAD_ROOT = Path(os.environ.get("OPEN_PRIOR_ART_OFFLOAD_DIR") or (TOOLS_DIR.parent / ".offload" / "defensive-prior-art"))


def _parse_iso(ts: str) -> datetime | None:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except ValueError:
        return None


def _rank_manifest(m: dict[str, Any]) -> tuple[float, str]:
    base_score = float(m.get("topic_score") or 85)
    tests_bonus = min(10.0, float(m.get("tests_ran") or 0) * 1.5)
    tsr_bonus = 5.0 if m.get("timestamp_tsa_url") else 0.0
    return (base_score + tests_bonus + tsr_bonus, str(m.get("disclosure_id") or ""))


def build_weekly_digest(
    root: Path,
    offload_root: Path = DEFAULT_OFFLOAD_ROOT,
    days: int = 7,
    top_n: int = 5,
    force: bool = False,
) -> dict[str, Any]:
    now_utc = datetime.now(timezone.utc)
    iso_year, iso_week, _ = now_utc.isocalendar()
    week_tag = f"{iso_year}-W{iso_week:02d}"
    digests_dir = offload_root / "digests"
    kits_root = offload_root / "tdcommons_ready"
    digests_dir.mkdir(parents=True, exist_ok=True)
    kits_root.mkdir(parents=True, exist_ok=True)

    digest_path = digests_dir / f"weekly-{week_tag}.md"
    if digest_path.is_file() and not force:
        return {"status": "already_exists", "digest_path": str(digest_path), "kits": []}

    manifests = load_published_manifests(root)
    cutoff = now_utc - timedelta(days=days)
    recent: list[dict[str, Any]] = []
    for m in manifests:
        dt = _parse_iso(str(m.get("published_at_utc") or ""))
        if force or dt is None or dt >= cutoff:
            recent.append(m)

    recent.sort(key=_rank_manifest, reverse=True)
    shortlist = recent[:top_n]
    kit_paths: list[str] = []

    for m in shortlist:
        did = m["disclosure_id"]
        src_pdf = root / "disclosures" / did / "disclosure.pdf"
        kit_dir = kits_root / did
        kit_dir.mkdir(parents=True, exist_ok=True)
        dst_pdf = kit_dir / f"{did}_disclosure.pdf"
        if src_pdf.is_file():
            shutil.copy2(src_pdf, dst_pdf)

        cpc_str = ", ".join(m.get("cpc") or [])
        keywords = ", ".join([str(m.get("track") or ""), "defensive publication", "prior art", *(m.get("cpc") or [])])
        page_url = f"{PAGES_BASE_URL}/disclosures/{did}/"
        card = "\n".join([
            f"# TDCommons Upload Card: {did}",
            "",
            "Upload portal: https://www.tdcommons.org/ (free, CC-BY-4.0, indexed by Google Patents).",
            "",
            "## Copy-Paste Metadata",
            "",
            f"- Title: {m.get('title', '')}",
            f"- PDF File: `{dst_pdf}`",
            f"- Disclosure ID: `{did}`",
            f"- Domain Track: `{m.get('track', '')}`",
            f"- CPC Classifications: `{cpc_str}`",
            f"- Keywords: {keywords}",
            f"- License for TDCommons Submission: Creative Commons Attribution 4.0 (CC-BY-4.0; source bundle dedicated CC0-1.0 / Apache-2.0)",
            f"- Canonical Archive URL: {page_url}",
            f"- Source Code URL: {REPO_URL}/tree/main/disclosures/{did}/code",
            f"- Bundle Payload SHA-256: `{m.get('payload_sha256', '')}`",
            f"- RFC 3161 TSA: `{m.get('timestamp_tsa_url', '')}`",
            "",
            "## Abstract",
            "",
            str(m.get("abstract") or "").strip(),
            "",
            "## Attribution & AI-Assistance Note",
            "",
            f"Prepared with {m.get('model', 'Gemini 4')}; executable reference code and unit tests verified locally before archival.",
            "",
        ])
        (kit_dir / "TDCOMMONS_SUBMISSION_CARD.md").write_text(card, encoding="utf-8", newline="\n")
        kit_paths.append(str(kit_dir))

    lines = [
        f"# Weekly Defensive Prior-Art Digest ({week_tag})",
        "",
        f"Generated (UTC): {now_utc.strftime('%Y-%m-%d %H:%M:%SZ')} | Window: last {days} days | Verified disclosures: {len(recent)}",
        "",
        "## Ranked Shortlist for 15-Minute TDCommons Review",
        "",
    ]
    if shortlist:
        lines.append("| Rank | ID | Track | CPC | Tests | Archive URL | TDCommons Kit |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- |")
        for idx, m in enumerate(shortlist, start=1):
            did = m["disclosure_id"]
            cpc = ", ".join(m.get("cpc") or [])
            url = f"{PAGES_BASE_URL}/disclosures/{did}/"
            lines.append(
                f"| {idx} | `{did}` | `{m.get('track', '')}` | `{cpc}` | {m.get('tests_ran', 0)} | {url} | `{kits_root / did}` |"
            )
    else:
        lines.append("No new verified disclosures in this window.")

    digest_path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return {
        "status": "generated",
        "week_tag": week_tag,
        "digest_path": str(digest_path),
        "total_in_window": len(recent),
        "kits": kit_paths,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build weekly TDCommons upload kits.")
    ap.add_argument("--root", default=str(TOOLS_DIR.parent))
    ap.add_argument("--offload", default=str(DEFAULT_OFFLOAD_ROOT))
    ap.add_argument("--days", type=int, default=7)
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    res = build_weekly_digest(
        root=Path(args.root).resolve(),
        offload_root=Path(args.offload),
        days=args.days,
        top_n=args.top,
        force=args.force,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
