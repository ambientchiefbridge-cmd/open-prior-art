#!/usr/bin/env python3
"""Rebuild CATALOG.md, docs/index.html, docs/sitemap.xml, docs/feed.xml, and docs/.nojekyll."""
from __future__ import annotations

from datetime import datetime, timezone
import html
import json
from pathlib import Path
import sys
from typing import Any

PAGES_BASE_URL = "https://ambientchiefbridge-cmd.github.io/open-prior-art"
REPO_URL = "https://github.com/ambientchiefbridge-cmd/open-prior-art"


def load_published_manifests(root: Path) -> list[dict[str, Any]]:
    disclosures_dir = root / "disclosures"
    items: list[dict[str, Any]] = []
    if not disclosures_dir.is_dir():
        return items
    for d in sorted(disclosures_dir.iterdir()):
        mf = d / "manifest.json"
        if d.is_dir() and mf.is_file():
            try:
                data = json.loads(mf.read_text(encoding="utf-8"))
                items.append(data)
            except (OSError, json.JSONDecodeError):
                continue
    items.sort(key=lambda m: (str(m.get("published_at_utc") or ""), str(m.get("disclosure_id") or "")), reverse=True)
    return items


def render_site(root: Path) -> dict[str, int]:
    manifests = load_published_manifests(root)
    topics_path = root / "catalog" / "topics.json"
    topics = json.loads(topics_path.read_text(encoding="utf-8")).get("topics", []) if topics_path.is_file() else []
    done_ids = {m.get("disclosure_id") for m in manifests}

    # 1. CATALOG.md
    lines = [
        "# Open Prior Art Catalog",
        "",
        f"Published machine-verified defensive disclosures: **{len(manifests)}** | Open seed topics in backlog: **{sum(1 for t in topics if t['id'] not in done_ids)}**",
        "",
        "## Published Disclosures",
        "",
    ]
    if manifests:
        lines.append("| ID | Track | CPC | Published (UTC) | Title | Links |")
        lines.append("| --- | --- | --- | --- | --- | --- |")
        for m in manifests:
            did = m["disclosure_id"]
            cpc = ", ".join(m.get("cpc") or [])
            pub = str(m.get("published_at_utc") or "")[:10]
            title = str(m.get("title") or "").replace("|", "\\|")
            page_url = f"{PAGES_BASE_URL}/disclosures/{did}/"
            pdf_rel = f"disclosures/{did}/disclosure.pdf"
            lines.append(
                f"| `{did}` | `{m.get('track', '')}` | `{cpc}` | {pub} | {title} | [Page]({page_url}) / [PDF]({pdf_rel}) |"
            )
    else:
        lines.append("_No published disclosures yet._")

    lines.extend([
        "",
        "## Open Seed Backlog",
        "",
        "| ID | Track | Score | CPC | Title |",
        "| --- | --- | --- | --- | --- |",
    ])
    for t in sorted(topics, key=lambda x: (-int(x.get("score", 0)), x["id"])):
        if t["id"] in done_ids:
            continue
        cpc = ", ".join(t.get("cpc") or [])
        lines.append(
            f"| `{t['id']}` | `{t['track']}` | {t.get('score', 0)} | `{cpc}` | {str(t['title']).replace('|', '\\|')} |"
        )
    (root / "CATALOG.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")

    # 2. docs/.nojekyll, docs/index.html, docs/sitemap.xml, docs/feed.xml
    docs_dir = root / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    (docs_dir / ".nojekyll").write_text("", encoding="utf-8", newline="\n")

    rows_html = []
    for m in manifests:
        did = html.escape(m["disclosure_id"])
        title = html.escape(str(m.get("title") or ""))
        track = html.escape(str(m.get("track") or ""))
        cpc = html.escape(", ".join(m.get("cpc") or []))
        pub = html.escape(str(m.get("published_at_utc") or "")[:10])
        rows_html.append(
            f"<tr><td><code>{did}</code></td><td><code>{track}</code></td><td>{cpc}</td>"
            f"<td>{pub}</td><td><a href=\"disclosures/{did}/\">{title}</a></td></tr>"
        )
    table_body = "\n".join(rows_html) if rows_html else '<tr><td colspan="5">No disclosures published yet.</td></tr>'
    index_html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Open Prior Art Archive</title>
<meta name="description" content="Machine-verified defensive prior-art disclosures with runnable reference code (Apache-2.0), CC0-1.0 specifications, and RFC 3161 timestamps.">
<link rel="alternate" type="application/atom+xml" title="Open Prior Art Feed" href="{PAGES_BASE_URL}/feed.xml">
<style>
body {{ font: 15px/1.55 'Segoe UI', Arial, sans-serif; color: #111; max-width: 980px; margin: 24px auto; padding: 0 16px; }}
table {{ border-collapse: collapse; width: 100%; margin-top: 16px; font-size: 14px; }}
th, td {{ border: 1px solid #ccc; padding: 8px; text-align: left; vertical-align: top; }}
th {{ background: #f3f4f6; }}
code {{ background: #f3f4f6; padding: 1px 4px; border-radius: 3px; }}
</style>
</head>
<body>
<h1>Open Prior Art Archive</h1>
<p>Machine-verified technical disclosures dedicated to the public domain (CC0-1.0) alongside runnable reference implementations (Apache-2.0) and RFC 3161 cryptographic timestamps. Source repository: <a href="{REPO_URL}">{REPO_URL}</a>.</p>
<table>
<thead><tr><th>ID</th><th>Track</th><th>CPC</th><th>Date (UTC)</th><th>Disclosure</th></tr></thead>
<tbody>
{table_body}
</tbody>
</table>
</body>
</html>
"""
    (docs_dir / "index.html").write_text(index_html, encoding="utf-8", newline="\n")

    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    url_nodes = [f"  <url><loc>{PAGES_BASE_URL}/</loc><lastmod>{now_iso}</lastmod></url>"]
    feed_entries = []
    for m in manifests:
        did = m["disclosure_id"]
        pub = str(m.get("published_at_utc") or now_iso)
        loc = f"{PAGES_BASE_URL}/disclosures/{did}/"
        url_nodes.append(f"  <url><loc>{html.escape(loc)}</loc><lastmod>{html.escape(pub)}</lastmod></url>")
        feed_entries.append(
            "  <entry>\n"
            f"    <id>{html.escape(loc)}</id>\n"
            f"    <title>{html.escape(did + ': ' + str(m.get('title') or ''))}</title>\n"
            f"    <link href=\"{html.escape(loc)}\"/>\n"
            f"    <updated>{html.escape(pub)}</updated>\n"
            f"    <summary>{html.escape(str(m.get('abstract') or ''))}</summary>\n"
            "  </entry>"
        )

    sitemap = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
        + "\n".join(url_nodes)
        + "\n</urlset>\n"
    )
    (docs_dir / "sitemap.xml").write_text(sitemap, encoding="utf-8", newline="\n")

    feed = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<feed xmlns="http://www.w3.org/2005/Atom">\n'
        f"  <id>{PAGES_BASE_URL}/feed.xml</id>\n"
        "  <title>Open Prior Art Archive</title>\n"
        f"  <updated>{now_iso}</updated>\n"
        f'  <link href="{PAGES_BASE_URL}/feed.xml" rel="self"/>\n'
        f'  <link href="{PAGES_BASE_URL}/"/>\n'
        + "\n".join(feed_entries)
        + "\n</feed>\n"
    )
    (docs_dir / "feed.xml").write_text(feed, encoding="utf-8", newline="\n")
    return {"published_count": len(manifests), "open_topics": sum(1 for t in topics if t["id"] not in done_ids)}


if __name__ == "__main__":
    root_dir = Path(__file__).resolve().parent.parent
    stats = render_site(root_dir)
    print(json.dumps(stats))
