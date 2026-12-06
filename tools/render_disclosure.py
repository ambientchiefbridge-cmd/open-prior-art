#!/usr/bin/env python3
"""Render a defensive prior-art Markdown + SVG bundle to PDF and GitHub Pages HTML.

Reuses the zero-dependency headless Edge/Chrome print pipeline (with async PDF
write-completion polling for Windows Edge) and emits crawlable HTML containing
schema.org/TechArticle JSON-LD and Google Scholar Highwire citation meta tags.
"""
from __future__ import annotations

from datetime import datetime, timezone
import glob
import hashlib
import html
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time
from typing import Any

PAGES_BASE_URL = "https://ambientchiefbridge-cmd.github.io/open-prior-art"
REPO_BLOB_BASE = "https://github.com/ambientchiefbridge-cmd/open-prior-art/blob/main"
REPO_RAW_BASE = "https://raw.githubusercontent.com/ambientchiefbridge-cmd/open-prior-art/main"

PRINT_CSS = """
@page { size: Letter; margin: 0.75in 0.75in; }
body { font: 10.5pt/1.48 Georgia, 'Times New Roman', serif; color: #111; max-width: 820px; margin: 0 auto; padding: 12px 16px; }
header.cover { border: 1pt solid #222; background: #f8f9fa; padding: 12pt 14pt; margin-bottom: 14pt; }
header.cover h1 { font-size: 16pt; margin: 0 0 8pt; font-family: 'Segoe UI', Arial, sans-serif; line-height: 1.25; }
table.meta { border-collapse: collapse; width: 100%; font-size: 9pt; font-family: 'Segoe UI', Arial, sans-serif; }
table.meta th, table.meta td { border: 0.5pt solid #bbb; padding: 3pt 6pt; text-align: left; vertical-align: top; }
table.meta th { background: #eceff1; width: 22%; }
h1, h2, h3, h4 { font-family: 'Segoe UI', Arial, Helvetica, sans-serif; line-height: 1.25; break-after: avoid; }
h2 { font-size: 13pt; margin: 16pt 0 6pt; padding-bottom: 2pt; border-bottom: 0.6pt solid #777; }
h3 { font-size: 11pt; margin: 12pt 0 4pt; }
p { margin: 0 0 7pt; orphans: 2; widows: 2; }
ul, ol { margin: 0 0 8pt; padding-left: 18pt; }
li { margin: 0 0 3pt; }
a { color: #0b4a8f; text-decoration: none; overflow-wrap: anywhere; }
blockquote { margin: 8pt 0 8pt 4pt; padding-left: 10pt; border-left: 2pt solid #888; color: #333; }
code { font: 9pt Consolas, 'Courier New', monospace; background: #f3f3f3; padding: 0 2pt; }
pre { background: #f5f5f5; border: 0.5pt solid #ddd; padding: 7pt 9pt; white-space: pre-wrap; overflow-wrap: anywhere; font-size: 8.5pt; }
pre code { padding: 0; background: none; }
table.body { border-collapse: collapse; width: 100%; margin: 8pt 0; font-size: 9.5pt; }
table.body th, table.body td { border: 0.5pt solid #999; padding: 4pt 6pt; text-align: left; vertical-align: top; }
table.body th { background: #eee; }
figure.diagram { margin: 12pt 0; padding: 8pt; border: 0.5pt solid #ccc; text-align: center; break-inside: avoid; }
figure.diagram svg { max-width: 100%; height: auto; }
figure.diagram figcaption { font: 9pt/1.3 'Segoe UI', Arial, sans-serif; color: #444; margin-top: 6pt; }
footer.doc-footer { margin-top: 18pt; padding-top: 8pt; border-top: 0.5pt solid #999; font: 8.5pt/1.4 'Segoe UI', Arial, sans-serif; color: #444; }
"""

_ITEM = re.compile(r"^(\s*)([-*+]|\d{1,9}[.)])\s+(.*)$")
_HEAD = re.compile(r"^\s{0,3}(#{1,6})\s+(.*?)\s*#*\s*$")
_RULE = re.compile(r"^\s{0,3}([-*_])(\s*\1){2,}\s*$")
_FENCE = re.compile(r"^\s{0,3}(```+|~~~+)(.*)$")
_TSEP = re.compile(r"^\s*\|?\s*:?-{1,}:?\s*(\|\s*:?-{1,}:?\s*)*\|?\s*$")
_SAFE_URL = re.compile(r"^(https?://|mailto:)", re.I)
_SVG_IMG = re.compile(r"^!\[([^\]]*)\]\((diagrams/[A-Za-z0-9._-]+\.svg)\)\s*$")


def sanitize_svg(svg_text: str) -> str:
    """Ensure local SVG contains no script tags, event handlers, or external refs."""
    if "<svg" not in svg_text.lower():
        raise ValueError("SVG file missing <svg root element")
    cleaned = re.sub(r"<script\b[^>]*>.*?</script>", "", svg_text, flags=re.I | re.S)
    cleaned = re.sub(r"\son[a-z]+\s*=\s*(?:\"[^\"]*\"|'[^']*'|[^\s>]+)", "", cleaned, flags=re.I)
    cleaned = re.sub(r"\b(?:xlink:)?href\s*=\s*\"https?://[^\"]*\"", "", cleaned, flags=re.I)
    cleaned = re.sub(r"\b(?:xlink:)?href\s*=\s*'https?://[^']*'", "", cleaned, flags=re.I)
    return cleaned.strip()


def _inline(text: str) -> str:
    keep: list[str] = []

    def stash(s: str) -> str:
        keep.append(s)
        return f"\x00{len(keep) - 1}\x00"

    text = re.sub(
        r"(`+)(.+?)\1",
        lambda m: stash("<code>" + html.escape(m.group(2).strip(), quote=False) + "</code>"),
        text,
    )
    text = re.sub(r"\\([\\`*_{}\[\]()#+\-.!|~>])", lambda m: stash(html.escape(m.group(1), quote=False)), text)

    def link(m: re.Match[str]) -> str:
        label, url = m.group(1), m.group(2)
        if not _SAFE_URL.match(url):
            return label
        return stash(f'<a href="{html.escape(url, quote=True)}">') + label + stash("</a>")

    text = re.sub(r"\[([^\]]+)\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)", link, text)
    text = re.sub(
        r"(?<![\w/\"=])(https?://[^\s<>\x00]+[^\s<>\x00.,;:!?)\]\'\"])",
        lambda m: stash(f'<a href="{html.escape(m.group(1), quote=True)}">{html.escape(m.group(1), quote=False)}</a>'),
        text,
    )
    text = html.escape(text, quote=False)
    text = re.sub(r"\*\*(?=\S)(.+?)(?<=\S)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"(?<!\w)__(?=\S)(.+?)(?<=\S)__(?!\w)", r"<strong>\1</strong>", text)
    text = re.sub(r"(?<![*\w])\*(?=[^\s*])(.+?)(?<=[^\s*])\*(?![*\w])", r"<em>\1</em>", text)
    for _ in range(3):
        text = re.sub(r"\x00(\d+)\x00", lambda m: keep[int(m.group(1))], text)
    return text


def _cells(line: str) -> list[str]:
    line = line.strip()
    if line.startswith("|"):
        line = line[1:]
    if line.endswith("|") and not line.endswith("\\|"):
        line = line[:-1]
    return [c.strip().replace("\\|", "|") for c in re.split(r"(?<!\\)\|", line)]


def markdown_to_body_html(md_text: str, disclosure_dir: Path) -> str:
    lines = md_text.replace("\r\n", "\n").split("\n")
    out: list[str] = []
    i, n = 0, len(lines)
    while i < n:
        line = lines[i]
        if not line.strip():
            i += 1
            continue
        m_img = _SVG_IMG.match(line.strip())
        if m_img:
            caption, rel = m_img.group(1), m_img.group(2)
            svg_path = (disclosure_dir / rel).resolve()
            if svg_path.is_file():
                svg_markup = sanitize_svg(svg_path.read_text(encoding="utf-8"))
                out.append(
                    f'<figure class="diagram">{svg_markup}'
                    f"<figcaption>{html.escape(caption or rel)}</figcaption></figure>"
                )
            else:
                out.append(f"<p>[Missing diagram: {html.escape(rel)}]</p>")
            i += 1
            continue
        m_fence = _FENCE.match(line)
        if m_fence:
            mark = m_fence.group(1)
            j = i + 1
            body: list[str] = []
            end_re = re.compile(r"^\s{0,3}" + re.escape(mark[0]) + "{" + str(len(mark)) + r",}\s*$")
            while j < n and not end_re.match(lines[j]):
                body.append(lines[j])
                j += 1
            out.append("<pre><code>" + html.escape("\n".join(body), quote=False) + "</code></pre>")
            i = j + 1
            continue
        m_head = _HEAD.match(line)
        if m_head:
            lvl = len(m_head.group(1))
            if lvl == 1 and not out:
                # Title already displayed in cover block; render H1 cleanly or skip duplicate
                out.append(f"<h1>{_inline(m_head.group(2))}</h1>")
            else:
                out.append(f"<h{lvl}>{_inline(m_head.group(2))}</h{lvl}>")
            i += 1
            continue
        if _RULE.match(line):
            out.append("<hr>")
            i += 1
            continue
        if line.lstrip().startswith(">"):
            q_lines: list[str] = []
            while i < n and lines[i].lstrip().startswith(">"):
                q_lines.append(re.sub(r"^\s*>\s?", "", lines[i]))
                i += 1
            out.append("<blockquote><p>" + "<br>".join(_inline(x) for x in q_lines) + "</p></blockquote>")
            continue
        if "|" in line and i + 1 < n and _TSEP.match(lines[i + 1]):
            headers = _cells(line)
            i += 2
            rows: list[list[str]] = []
            while i < n and lines[i].strip() and "|" in lines[i]:
                rows.append(_cells(lines[i]))
                i += 1
            thead = "".join(f"<th>{_inline(c)}</th>" for c in headers)
            tbody = "".join(
                "<tr>" + "".join(f"<td>{_inline(c)}</td>" for c in r) + "</tr>" for r in rows
            )
            out.append(f'<table class="body"><thead><tr>{thead}</tr></thead><tbody>{tbody}</tbody></table>')
            continue
        m_item = _ITEM.match(line)
        if m_item:
            ordered = m_item.group(2)[0].isdigit()
            tag = "ol" if ordered else "ul"
            items: list[str] = []
            while i < n:
                mi = _ITEM.match(lines[i])
                if not mi:
                    break
                if bool(mi.group(2)[0].isdigit()) != ordered:
                    break
                items.append(f"<li>{_inline(mi.group(3))}</li>")
                i += 1
            out.append(f"<{tag}>" + "".join(items) + f"</{tag}>")
            continue
        para: list[str] = []
        while (
            i < n
            and lines[i].strip()
            and not _HEAD.match(lines[i])
            and not _FENCE.match(lines[i])
            and not _ITEM.match(lines[i])
            and not _RULE.match(lines[i])
            and not _SVG_IMG.match(lines[i].strip())
            and not lines[i].lstrip().startswith(">")
        ):
            para.append(lines[i].strip())
            i += 1
        out.append("<p>" + _inline(" ".join(para)) + "</p>")
    return "\n".join(out)


def find_browsers(preferred: str | None = None) -> list[str]:
    if preferred or os.environ.get("BRIEF_PDF_BROWSER"):
        cand = preferred or os.environ["BRIEF_PDF_BROWSER"]
        return [cand] if os.path.isfile(cand) else []
    cands: list[str] = []
    if os.name == "nt":
        bases = [os.environ.get(k) for k in ("ProgramFiles(x86)", "ProgramFiles", "LOCALAPPDATA")]
        for tail in (("Microsoft", "Edge", "Application", "msedge.exe"), ("Google", "Chrome", "Application", "chrome.exe")):
            cands += [os.path.join(b, *tail) for b in bases if b]
    else:
        for name in ("microsoft-edge", "google-chrome", "google-chrome-stable", "chromium", "chromium-browser"):
            found_bin = shutil.which(name)
            if found_bin:
                cands.append(found_bin)
        cands += sorted(glob.glob("/opt/pw-browsers/chromium_headless_shell-*/chrome-headless-shell-linux*/chrome-headless-shell"), reverse=True)
    out: list[str] = []
    for c in cands:
        if c and os.path.isfile(c) and c not in out:
            out.append(c)
    return out


def is_pdf(path: Path, min_bytes: int = 800) -> bool:
    try:
        size = path.stat().st_size
        with path.open("rb") as fh:
            head = fh.read(5)
            fh.seek(max(0, size - 1024))
            tail = fh.read()
    except OSError:
        return False
    return size >= min_bytes and head == b"%PDF-" and b"%%EOF" in tail


def print_pdf(browser: str, html_path: Path, pdf_path: Path, timeout: int = 90, wait: int = 45) -> tuple[bool, str]:
    """Print local HTML to PDF with throwaway profile and async completion wait (for Windows Edge)."""
    prof = tempfile.mkdtemp(prefix="opa-pdf-profile-")
    url = "file:///" + str(html_path.resolve()).replace("\\", "/").lstrip("/")
    url = re.sub(r"[ #%?]", lambda m: f"%{ord(m.group(0)):02X}", url)
    cmd = [
        browser,
        "--headless",
        "--disable-gpu",
        "--no-first-run",
        "--no-default-browser-check",
        "--disable-extensions",
        "--disable-background-networking",
        "--disable-component-update",
        "--disable-sync",
        "--disable-default-apps",
        "--hide-scrollbars",
        f"--user-data-dir={prof}",
        "--no-pdf-header-footer",
        "--print-to-pdf-no-header",
        f"--print-to-pdf={pdf_path.resolve()}",
        url,
    ]
    if os.name != "nt":
        cmd.insert(1, "--no-sandbox")
    try:
        proc = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, timeout=timeout, check=False)
        detail = f"exit {proc.returncode}: " + ((proc.stderr or b"").decode("utf-8", "replace").strip()[-240:] or "ok")
        returned = True
    except subprocess.TimeoutExpired:
        detail, returned = f"timeout after {timeout}s", False
    except OSError as exc:
        detail, returned = f"launch error: {exc}", False

    ok = False
    last_size = -1
    deadline = time.time() + (wait if returned else 2)
    while True:
        if is_pdf(pdf_path):
            size = pdf_path.stat().st_size
            if size == last_size:
                ok = True
                break
            last_size = size
        if time.time() >= deadline:
            break
        time.sleep(0.5)

    for _ in range(6):
        shutil.rmtree(prof, ignore_errors=True)
        if not os.path.exists(prof):
            break
        time.sleep(0.3)
    return ok, detail


def _code_tree_sha256(code_dir: Path) -> str:
    entries: dict[str, str] = {}
    if code_dir.is_dir():
        for fp in sorted(code_dir.rglob("*")):
            if not fp.is_file() or "__pycache__" in fp.parts or fp.suffix == ".pyc":
                continue
            entries[fp.relative_to(code_dir).as_posix()] = hashlib.sha256(fp.read_bytes()).hexdigest()
    return hashlib.sha256(json.dumps(entries, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def build_html_document(
    disclosure_id: str,
    title: str,
    track: str,
    cpc_codes: list[str],
    abstract: str,
    published_date: str,
    model_name: str,
    body_html: str,
    code_sha256: str,
) -> str:
    pdf_url = f"{REPO_RAW_BASE}/disclosures/{disclosure_id}/disclosure.pdf"
    page_url = f"{PAGES_BASE_URL}/disclosures/{disclosure_id}/"
    code_url = f"{REPO_BLOB_BASE}/disclosures/{disclosure_id}/code"
    cpc_str = ", ".join(cpc_codes)
    keywords = ", ".join([track, "defensive publication", "prior art", *cpc_codes])
    json_ld = json.dumps(
        {
            "@context": "https://schema.org",
            "@type": "TechArticle",
            "identifier": disclosure_id,
            "headline": title,
            "description": abstract,
            "datePublished": published_date,
            "author": {"@type": "Organization", "name": "Open Prior Art Archive (ambientchiefbridge-cmd)"},
            "license": "https://creativecommons.org/publicdomain/zero/1.0/",
            "keywords": keywords,
            "url": page_url,
            "encoding": {
                "@type": "MediaObject",
                "encodingFormat": "application/pdf",
                "contentUrl": pdf_url,
            },
        },
        ensure_ascii=False,
    )
    meta_tags = "\n".join([
        f'<meta name="citation_title" content="{html.escape(title, quote=True)}">',
        '<meta name="citation_author" content="Open Prior Art Archive (ambientchiefbridge-cmd)">',
        f'<meta name="citation_publication_date" content="{html.escape(published_date, quote=True)}">',
        f'<meta name="citation_pdf_url" content="{html.escape(pdf_url, quote=True)}">',
        f'<meta name="citation_keywords" content="{html.escape(keywords, quote=True)}">',
        f'<meta name="DC.identifier" content="{html.escape(disclosure_id, quote=True)}">',
        '<meta name="DC.rights" content="CC0-1.0 (disclosure text and diagrams); Apache-2.0 (reference code)">',
        f'<meta name="description" content="{html.escape(abstract[:300], quote=True)}">',
    ])
    cover = f"""
<header class="cover">
  <h1>{html.escape(title)}</h1>
  <table class="meta">
    <tr><th>Disclosure ID</th><td><code>{html.escape(disclosure_id)}</code></td><th>Publication Date (UTC)</th><td>{html.escape(published_date)}</td></tr>
    <tr><th>Domain Track</th><td><code>{html.escape(track)}</code></td><th>CPC Classifications</th><td>{html.escape(cpc_str)}</td></tr>
    <tr><th>Disclosure License</th><td>CC0-1.0 (Public Domain Dedication)</td><th>Reference Code License</th><td>Apache-2.0 (with Patent Grant)</td></tr>
    <tr><th>Code Tree SHA-256</th><td colspan="3"><code>{html.escape(code_sha256)}</code></td></tr>
    <tr><th>Attribution &amp; AI Note</th><td colspan="3">Published by <code>ambientchiefbridge-cmd</code> (Open Prior Art Archive), drafted and machine-verified with {html.escape(model_name)}. All code and tests executed locally prior to publication.</td></tr>
  </table>
</header>
"""
    footer = f"""
<footer class="doc-footer">
  <p>Canonical archive page: <a href="{html.escape(page_url, quote=True)}">{html.escape(page_url)}</a> |
  PDF: <a href="{html.escape(pdf_url, quote=True)}">disclosure.pdf</a> |
  Reference code: <a href="{html.escape(code_url, quote=True)}">code/</a></p>
  <p>Dedicated to the public domain as defensive prior art (CC0-1.0 for text/diagrams; Apache-2.0 for code).</p>
</footer>
"""
    return (
        "<!doctype html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n"
        f"<title>{html.escape(disclosure_id)} - {html.escape(title)}</title>\n"
        f"{meta_tags}\n"
        f"<script type=\"application/ld+json\">{json_ld}</script>\n"
        f"<style>{PRINT_CSS}</style>\n"
        "</head>\n<body>\n"
        f"{cover}\n<main>\n{body_html}\n</main>\n{footer}\n"
        "</body>\n</html>\n"
    )


def render_disclosure(
    root: Path,
    disclosure_id: str,
    title: str,
    track: str,
    cpc_codes: list[str],
    abstract: str,
    model_name: str = "Gemini 4",
    published_date: str | None = None,
    html_only: bool = False,
    browser_path: str | None = None,
) -> dict[str, Any]:
    """Render disclosure.md + diagrams/*.svg to disclosure.pdf and docs/disclosures/<id>/index.html."""
    disc_dir = root / "disclosures" / disclosure_id
    md_path = disc_dir / "disclosure.md"
    if not md_path.is_file():
        raise FileNotFoundError(f"Missing {md_path}")
    pub_date = published_date or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    md_text = md_path.read_text(encoding="utf-8")
    body_html = markdown_to_body_html(md_text, disc_dir)
    code_sha = _code_tree_sha256(disc_dir / "code")
    full_html = build_html_document(
        disclosure_id=disclosure_id,
        title=title,
        track=track,
        cpc_codes=cpc_codes,
        abstract=abstract,
        published_date=pub_date,
        model_name=model_name,
        body_html=body_html,
        code_sha256=code_sha,
    )

    page_dir = root / "docs" / "disclosures" / disclosure_id
    page_dir.mkdir(parents=True, exist_ok=True)
    html_out = page_dir / "index.html"
    html_out.write_text(full_html, encoding="utf-8", newline="\n")

    pdf_out = disc_dir / "disclosure.pdf"
    used_browser = None
    if not html_only:
        browsers = find_browsers(browser_path)
        if not browsers:
            raise RuntimeError("No Edge, Chrome, or Chromium executable found for PDF rendering")
        part_pdf = disc_dir / "disclosure.pdf.part"
        tried: list[str] = []
        try:
            for b in browsers:
                if part_pdf.exists():
                    part_pdf.unlink()
                ok, detail = print_pdf(b, html_out, part_pdf)
                if ok:
                    used_browser = os.path.basename(b)
                    break
                tried.append(f"{os.path.basename(b)}: {detail}")
            if not used_browser:
                raise RuntimeError("PDF rendering failed: " + " | ".join(tried))
            os.replace(part_pdf, pdf_out)
        finally:
            if part_pdf.exists():
                try:
                    part_pdf.unlink()
                except OSError:
                    pass

    return {
        "disclosure_id": disclosure_id,
        "html_path": str(html_out),
        "pdf_path": str(pdf_out) if not html_only else None,
        "pdf_bytes": pdf_out.stat().st_size if (not html_only and pdf_out.is_file()) else 0,
        "code_tree_sha256": code_sha,
        "browser": used_browser,
        "published_date": pub_date,
    }
