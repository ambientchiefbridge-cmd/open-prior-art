#!/usr/bin/env python3
"""Multi-source read-only prior-art novelty scanner for open-prior-art.

Queries OpenAlex, arXiv, Europe PMC, and optionally USPTO PatentsView/ODP to
identify the closest published literature/patents and verify that the proposed
mechanism carries a non-duplicate technical delta.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import time
from typing import Any
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

USER_AGENT = "open-prior-art/1.0 (https://github.com/ambientchiefbridge-cmd/open-prior-art)"
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in",
    "into", "is", "it", "of", "on", "or", "that", "the", "to", "using",
    "via", "with", "method", "system", "approach", "based", "toward",
    "towards", "novel", "efficient", "fast", "open", "high", "low", "new",
}
DUPLICATE_OVERLAP_THRESHOLD = 0.75


def _tokenize(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]{3,}", (text or "").lower())
    return [w for w in words if w not in STOPWORDS]


def compute_overlap(candidate_text: str, ref_text: str) -> float:
    """Compute weighted unigram + bigram overlap against a candidate title/summary."""
    c_toks = _tokenize(candidate_text)
    r_toks = _tokenize(ref_text)
    if not c_toks or not r_toks:
        return 0.0
    c_uni, r_uni = set(c_toks), set(r_toks)
    uni_jaccard = len(c_uni & r_uni) / max(1, len(c_uni | r_uni))
    c_bi = set(zip(c_toks, c_toks[1:]))
    r_bi = set(zip(r_toks, r_toks[1:]))
    if c_bi and r_bi:
        bi_jaccard = len(c_bi & r_bi) / max(1, len(c_bi | r_bi))
    else:
        bi_jaccard = 0.0
    # Also measure how much of candidate's unique tokens are already covered
    coverage = len(c_uni & r_uni) / max(1, len(c_uni))
    return round(0.45 * uni_jaccard + 0.35 * bi_jaccard + 0.20 * coverage, 4)


def _http_get(url: str, headers: dict[str, str] | None = None, timeout: int = 20) -> bytes:
    hdrs = {"User-Agent": USER_AGENT}
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, headers=hdrs)
    last_err: Exception | None = None
    for attempt in range(2):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_err = exc
            if attempt == 0:
                time.sleep(1.0)
    assert last_err is not None
    raise last_err


def _reconstruct_openalex_abstract(inv_idx: dict[str, list[int]] | None) -> str:
    if not isinstance(inv_idx, dict) or not inv_idx:
        return ""
    pairs: list[tuple[int, str]] = []
    for word, positions in inv_idx.items():
        for pos in positions:
            pairs.append((pos, word))
    pairs.sort()
    return " ".join(w for _, w in pairs[:180])


def query_openalex(query: str, per_page: int = 8) -> list[dict[str, Any]]:
    params = urllib.parse.urlencode({
        "search": query,
        "per-page": str(per_page),
        "select": "id,doi,title,publication_year,abstract_inverted_index,primary_location",
    })
    raw = _http_get(f"https://api.openalex.org/works?{params}")
    data = json.loads(raw.decode("utf-8"))
    out: list[dict[str, Any]] = []
    for w in data.get("results") or []:
        title = (w.get("title") or "").strip()
        if not title:
            continue
        doi = w.get("doi") or ""
        loc = (w.get("primary_location") or {}).get("landing_page_url") or ""
        url = doi if doi.startswith("http") else (loc if loc.startswith("http") else (w.get("id") or ""))
        if not url.startswith("http"):
            continue
        out.append({
            "source": "openalex",
            "id": w.get("id") or url,
            "title": title,
            "year": w.get("publication_year"),
            "url": url,
            "snippet": _reconstruct_openalex_abstract(w.get("abstract_inverted_index"))[:400],
        })
    return out


def query_arxiv(query: str, max_results: int = 8) -> list[dict[str, Any]]:
    terms = _tokenize(query)[:6]
    if not terms:
        return []
    q = " AND ".join(f"all:{t}" for t in terms[:4])
    params = urllib.parse.urlencode({"search_query": q, "start": "0", "max_results": str(max_results)})
    raw = _http_get(f"http://export.arxiv.org/api/query?{params}")
    ns = {"atom": "http://www.w3.org/2005/Atom"}
    root = ET.fromstring(raw)
    out: list[dict[str, Any]] = []
    for entry in root.findall("atom:entry", ns):
        title = " ".join((entry.findtext("atom:title", "", ns) or "").split())
        url = (entry.findtext("atom:id", "", ns) or "").strip()
        summary = " ".join((entry.findtext("atom:summary", "", ns) or "").split())
        published = (entry.findtext("atom:published", "", ns) or "").strip()
        year = int(published[:4]) if len(published) >= 4 and published[:4].isdigit() else None
        if not title or not url.startswith("http"):
            continue
        out.append({
            "source": "arxiv",
            "id": url.rsplit("/", 1)[-1],
            "title": title,
            "year": year,
            "url": url,
            "snippet": summary[:400],
        })
    return out


def query_europepmc(query: str, page_size: int = 6) -> list[dict[str, Any]]:
    params = urllib.parse.urlencode({
        "query": query,
        "format": "json",
        "pageSize": str(page_size),
        "resultType": "core",
    })
    raw = _http_get(f"https://www.ebi.ac.uk/europepmc/webservices/rest/search?{params}")
    data = json.loads(raw.decode("utf-8"))
    out: list[dict[str, Any]] = []
    for r in (data.get("resultList") or {}).get("result") or []:
        title = (r.get("title") or "").strip().rstrip(".")
        doi = (r.get("doi") or "").strip()
        pmid = (r.get("pmid") or "").strip()
        pmcid = (r.get("pmcid") or "").strip()
        if doi:
            url = f"https://doi.org/{doi}"
        elif pmcid:
            url = f"https://europepmc.org/article/PMC/{pmcid}"
        elif pmid:
            url = f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"
        else:
            continue
        year_s = str(r.get("pubYear") or "")
        year = int(year_s) if year_s.isdigit() else None
        out.append({
            "source": "europepmc",
            "id": doi or pmcid or pmid,
            "title": title,
            "year": year,
            "url": url,
            "snippet": " ".join((r.get("abstractText") or "").split())[:400],
        })
    return out


def query_uspto_patentsview(query: str, size: int = 6) -> tuple[list[dict[str, Any]], str]:
    api_key = os.environ.get("PATENTSVIEW_API_KEY", "").strip()
    if not api_key:
        return [], "skipped_no_api_key"
    payload = urllib.parse.urlencode({
        "q": json.dumps({"_text_any": {"patent_abstract": query}}),
        "f": json.dumps(["patent_id", "patent_title", "patent_date", "patent_abstract"]),
        "o": json.dumps({"size": size}),
    })
    raw = _http_get(
        f"https://search.patentsview.org/api/v1/patent/?{payload}",
        headers={"X-Api-Key": api_key},
    )
    data = json.loads(raw.decode("utf-8"))
    out: list[dict[str, Any]] = []
    for p in data.get("patents") or []:
        pid = str(p.get("patent_id") or "").strip()
        title = (p.get("patent_title") or "").strip()
        pdate = str(p.get("patent_date") or "")
        year = int(pdate[:4]) if len(pdate) >= 4 and pdate[:4].isdigit() else None
        if not pid or not title:
            continue
        out.append({
            "source": "uspto_patentsview",
            "id": f"US{pid}",
            "title": title,
            "year": year,
            "url": f"https://patents.google.com/patent/US{pid}/en",
            "snippet": " ".join((p.get("patent_abstract") or "").split())[:400],
        })
    return out, "ok"


def scan_prior_art(
    disclosure_id: str,
    track: str,
    title: str,
    queries: list[str],
    out_path: Path,
    problem_summary: str = "",
) -> dict[str, Any]:
    """Run multi-source prior-art search and write prior_art_report.json."""
    clean_queries = [q.strip() for q in queries if q and q.strip()]
    if not clean_queries:
        clean_queries = [title]

    source_status: dict[str, str] = {}
    all_refs: list[dict[str, Any]] = []

    for q in clean_queries[:4]:
        for name, fn in (
            ("openalex", query_openalex),
            ("arxiv", query_arxiv),
            ("europepmc", query_europepmc),
        ):
            # Always run openalex and arxiv; run europepmc for open-bio or as fallback if <5 refs
            if name == "europepmc" and track != "open-bio" and len(all_refs) >= 6:
                continue
            try:
                refs = fn(q)
                all_refs.extend(refs)
                source_status[name] = "ok"
            except Exception as exc:  # pragma: no cover - network resilience
                source_status.setdefault(name, f"error:{type(exc).__name__}")

        try:
            pv_refs, pv_status = query_uspto_patentsview(q)
            all_refs.extend(pv_refs)
            source_status["uspto_patentsview"] = pv_status
        except Exception as exc:  # pragma: no cover - network resilience
            source_status["uspto_patentsview"] = f"error:{type(exc).__name__}"

    # Deduplicate by normalized title + URL
    dedup: dict[str, dict[str, Any]] = {}
    cand_text = f"{title} {problem_summary}"
    for ref in all_refs:
        norm_key = re.sub(r"[^a-z0-9]+", "", (ref.get("title") or "").lower())[:80]
        if not norm_key or not str(ref.get("url") or "").startswith(("http://", "https://")):
            continue
        overlap = compute_overlap(cand_text, f"{ref.get('title', '')} {ref.get('snippet', '')}")
        entry = dict(ref)
        entry["overlap_score"] = overlap
        existing = dedup.get(norm_key)
        if existing is None or overlap > existing["overlap_score"]:
            dedup[norm_key] = entry

    ranked = sorted(
        dedup.values(),
        key=lambda r: (-float(r["overlap_score"]), -(int(r["year"]) if r.get("year") else 0), r["title"]),
    )
    closest = ranked[:5]
    max_overlap = float(closest[0]["overlap_score"]) if closest else 0.0

    if max_overlap >= DUPLICATE_OVERLAP_THRESHOLD:
        verdict = "DUPLICATE_PRIOR_ART"
    elif len(closest) >= 3:
        verdict = "NOVEL_DELTA_CONFIRMED"
    else:
        verdict = "INSUFFICIENT_SEARCH_RESULTS"

    report = {
        "schema": "open-prior-art-scan.v1",
        "disclosure_id": disclosure_id,
        "track": track,
        "candidate_title": title,
        "scanned_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "queries_run": clean_queries,
        "source_status": source_status,
        "total_unique_references_screened": len(ranked),
        "max_overlap_score": max_overlap,
        "duplicate_threshold": DUPLICATE_OVERLAP_THRESHOLD,
        "novelty_verdict": verdict,
        "closest_references": closest,
        "note": (
            "Pending unpublished patent applications remain confidential for 18 months after earliest priority; "
            "this report screens public indexed literature and open patent records to confirm a concrete technical delta."
        ),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    return report
