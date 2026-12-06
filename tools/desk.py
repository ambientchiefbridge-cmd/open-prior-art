#!/usr/bin/env python3
"""Unified CLI desk for ambientchiefbridge-cmd/open-prior-art.

Handles GitHub auth pinning (personal ~/.config/gh-personal), round-robin
6-track candidate selection, prior-art scanning, PDF/HTML rendering, RFC 3161
timestamping, 3-stage verification, PR submission, Wayback archiving, and
weekly TDCommons kit generation.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from typing import Any
import urllib.error
import urllib.request

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from prior_art_scan import scan_prior_art  # noqa: E402
from render_disclosure import PAGES_BASE_URL, render_disclosure  # noqa: E402
from render_site import render_site  # noqa: E402
from timestamp_proof import compute_bundle_payload_sha256, request_timestamp, sha256_file  # noqa: E402
from verify_disclosure import verify_disclosure  # noqa: E402
from weekly_digest import DEFAULT_OFFLOAD_ROOT, build_weekly_digest  # noqa: E402

UPSTREAM_REPO = os.environ.get("OPEN_PRIOR_ART_UPSTREAM", "ambientchiefbridge-cmd/open-prior-art")
STATE_DIR = ROOT / ".desk"
GIT_USER_NAME = "ambientchiefbridge-cmd"
GIT_USER_EMAIL = "ambientchiefbridge-cmd@users.noreply.github.com"


def _tool_env() -> dict[str, str]:
    env = dict(os.environ)
    personal_gh = Path.home() / ".config" / "gh-personal"
    if personal_gh.is_dir() and not env.get("GH_CONFIG_DIR"):
        env["GH_CONFIG_DIR"] = str(personal_gh)
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def _run(cmd: list[str], cwd: Path = ROOT, check: bool = True, timeout: int = 180) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        cwd=cwd,
        env=_tool_env(),
        text=True,
        encoding="utf-8",
        errors="replace",
        capture_output=True,
        timeout=timeout,
        check=check,
    )


def _gh(args: list[str], check: bool = True) -> subprocess.CompletedProcess[str]:
    return _run(["gh", *args], cwd=ROOT, check=check)


def _now_utc_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _now_ct_iso() -> str:
    try:
        from zoneinfo import ZoneInfo
        return datetime.now(ZoneInfo("America/Chicago")).isoformat(timespec="seconds")
    except Exception:
        return datetime.now(timezone(timedelta(hours=-6))).isoformat(timespec="seconds")


def _load_topics() -> list[dict[str, Any]]:
    data = json.loads((ROOT / "catalog" / "topics.json").read_text(encoding="utf-8"))
    return list(data.get("topics", []))


def _save_topics(topics: list[dict[str, Any]]) -> None:
    payload = {"schema": "open-prior-art-topics.v1", "topics": topics}
    (ROOT / "catalog" / "topics.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _load_domains() -> list[str]:
    data = json.loads((ROOT / "catalog" / "domains.json").read_text(encoding="utf-8"))
    return [t["id"] for t in data.get("tracks", [])]


def _topic_by_id(disclosure_id: str) -> dict[str, Any]:
    for t in _load_topics():
        if t["id"] == disclosure_id:
            return t
    raise KeyError(f"Topic ID not found in catalog/topics.json: {disclosure_id}")


def _completed_ids() -> dict[str, str]:
    """Return mapping disclosure_id -> track for published disclosures on disk."""
    done: dict[str, str] = {}
    disc_root = ROOT / "disclosures"
    if not disc_root.is_dir():
        return done
    for d in sorted(disc_root.iterdir()):
        mf = d / "manifest.json"
        if d.is_dir() and mf.is_file():
            try:
                data = json.loads(mf.read_text(encoding="utf-8"))
                done[d.name] = str(data.get("track") or "")
            except (OSError, json.JSONDecodeError):
                continue
    return done


def _open_remote_claims() -> set[str]:
    claimed: set[str] = set()
    res = _gh(
        ["issue", "list", "--repo", UPSTREAM_REPO, "--state", "open", "--label", "claimed", "--limit", "100", "--json", "title"],
        check=False,
    )
    if res.returncode == 0 and res.stdout.strip():
        try:
            for iss in json.loads(res.stdout):
                m = re.search(r"\[CLAIM\]\s+([a-z0-9-]+)", iss.get("title", ""))
                if m:
                    claimed.add(m.group(1))
        except json.JSONDecodeError:
            pass
    pr_res = _gh(
        ["pr", "list", "--repo", UPSTREAM_REPO, "--state", "open", "--limit", "100", "--json", "files"],
        check=False,
    )
    if pr_res.returncode == 0 and pr_res.stdout.strip():
        try:
            for pr in json.loads(pr_res.stdout):
                for f in pr.get("files") or []:
                    m = re.match(r"^disclosures/([a-z0-9-]+)/", f.get("path", ""))
                    if m:
                        claimed.add(m.group(1))
        except json.JSONDecodeError:
            pass
    return claimed


def cmd_sync(_args: argparse.Namespace) -> int:
    _run(["git", "checkout", "main"])
    res = _run(["git", "fetch", "origin", "main"], check=False)
    if res.returncode == 0:
        _run(["git", "merge", "--ff-only", "origin/main"])
    _run(["git", "config", "--local", "user.name", GIT_USER_NAME])
    _run(["git", "config", "--local", "user.email", GIT_USER_EMAIL])
    _run(["git", "config", "--local", "core.autocrlf", "false"])
    _run(["git", "config", "--local", "credential.helper", ""])
    _run(["git", "config", "--local", "--add", "credential.helper", "!gh auth git-credential"])
    st = _run(["git", "status", "--short"])
    print(st.stdout.strip() or "SYNC_OK: clean main")
    return 0


def cmd_status(_args: argparse.Namespace) -> int:
    st = _run(["git", "status", "--short"])
    print(st.stdout.strip() or "clean")
    return 0


def cmd_list(args: argparse.Namespace) -> int:
    done = _completed_ids()
    topics = _load_topics()
    track_counts = Counter(done.values())
    rows = [t for t in topics if t["id"] not in done and (not args.track or t["track"] == args.track)]
    rows.sort(key=lambda t: (track_counts.get(t["track"], 0), -int(t.get("score", 0)), t["id"]))
    out = {
        "completed_total": len(done),
        "completed_by_track": dict(track_counts),
        "open_count": len(rows),
        "candidates": rows[: args.top],
    }
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0


def cmd_next(args: argparse.Namespace) -> int:
    done = _completed_ids()
    claimed = set() if args.no_claim_issue else _open_remote_claims()
    topics = _load_topics()
    domains = _load_domains()
    track_counts = Counter({d: 0 for d in domains})
    for tr in done.values():
        if tr:
            track_counts[tr] += 1

    eligible = [
        t for t in topics
        if t["id"] not in done
        and t["id"] not in claimed
        and (not args.track or t["track"] == args.track)
    ]
    if not eligible:
        print("NO_OPEN_TOPICS: run 'desk.py propose' to add new topics.")
        return 1

    # Round-robin across the 6 domain tracks first, then highest score
    eligible.sort(key=lambda t: (track_counts.get(t["track"], 0), -int(t.get("score", 0)), t["id"]))
    chosen = eligible[0]
    did = chosen["id"]

    issue_url = ""
    if not args.no_claim_issue:
        _gh(["label", "create", "claimed", "--repo", UPSTREAM_REPO, "--color", "fbca04", "--force"], check=False)
        res = _gh(
            [
                "issue", "create", "--repo", UPSTREAM_REPO,
                "--title", f"[CLAIM] {did}: {chosen['title'][:90]}",
                "--label", "claimed",
                "--body", f"Claimed by `{GIT_USER_NAME}` (`{args.model}`) at `{_now_utc_iso()}`.",
            ],
            check=False,
        )
        if res.returncode == 0:
            issue_url = res.stdout.strip()

    disc_dir = ROOT / "disclosures" / did
    (disc_dir / "code").mkdir(parents=True, exist_ok=True)
    (disc_dir / "diagrams").mkdir(parents=True, exist_ok=True)
    brief_dir = STATE_DIR / did
    brief_dir.mkdir(parents=True, exist_ok=True)
    brief = "\n".join([
        f"# Work Brief: {did}",
        "",
        f"- Track: `{chosen['track']}`",
        f"- CPC: `{', '.join(chosen.get('cpc') or [])}`",
        f"- Title: {chosen['title']}",
        f"- Score: {chosen.get('score')}",
        f"- Model: `{args.model}`",
        f"- Claim Issue: {issue_url or '(local only)'}",
        "",
        "## Problem Summary",
        chosen["problem_summary"],
        "",
        "## Required Executable Enablement Proof",
        chosen["required_proof"],
        "",
        "## Seed Prior-Art Queries",
        *[f"- {q}" for q in (chosen.get("search_queries") or [])],
        "",
    ])
    (brief_dir / "WORK_BRIEF.md").write_text(brief, encoding="utf-8", newline="\n")
    print(json.dumps({"claimed_id": did, "track": chosen["track"], "title": chosen["title"], "claim_issue": issue_url, "brief": str(brief_dir / "WORK_BRIEF.md")}, indent=2))
    return 0


def cmd_propose(args: argparse.Namespace) -> int:
    domains = _load_domains()
    if args.track not in domains:
        raise ValueError(f"Unknown track {args.track!r}; expected one of {domains}")
    topics = _load_topics()
    existing_nums = [
        int(m.group(1))
        for t in topics
        if t["track"] == args.track
        for m in [re.search(r"-(\d+)$", t["id"])]
        if m
    ]
    next_num = (max(existing_nums) + 1) if existing_nums else 1
    new_id = f"{args.track}-{next_num:04d}"
    entry = {
        "id": new_id,
        "track": args.track,
        "cpc": [c.strip() for c in args.cpc.split(",") if c.strip()],
        "title": args.title.strip(),
        "problem_summary": args.summary.strip(),
        "required_proof": args.proof.strip(),
        "search_queries": [q.strip() for q in args.query if q.strip()],
        "score": args.score,
    }
    topics.append(entry)
    _save_topics(topics)
    print(json.dumps(entry, indent=2, ensure_ascii=False))
    return 0


def cmd_scan_prior_art(args: argparse.Namespace) -> int:
    topic = _topic_by_id(args.disclosure_id)
    queries = args.query or topic.get("search_queries") or [topic["title"]]
    out_path = ROOT / "disclosures" / args.disclosure_id / "prior_art_report.json"
    report = scan_prior_art(
        disclosure_id=args.disclosure_id,
        track=topic["track"],
        title=topic["title"],
        queries=queries,
        out_path=out_path,
        problem_summary=topic.get("problem_summary", ""),
    )
    print(json.dumps({
        "disclosure_id": args.disclosure_id,
        "novelty_verdict": report["novelty_verdict"],
        "max_overlap_score": report["max_overlap_score"],
        "closest_count": len(report["closest_references"]),
        "source_status": report["source_status"],
        "report_path": str(out_path),
    }, indent=2))
    return 0 if report["novelty_verdict"] == "NOVEL_DELTA_CONFIRMED" else 1


def cmd_render(args: argparse.Namespace) -> int:
    topic = _topic_by_id(args.disclosure_id)
    res = render_disclosure(
        root=ROOT,
        disclosure_id=args.disclosure_id,
        title=topic["title"],
        track=topic["track"],
        cpc_codes=topic.get("cpc") or [],
        abstract=topic.get("problem_summary") or "",
        model_name=args.model,
        html_only=args.html_only,
    )
    print(json.dumps(res, indent=2))
    return 0


def cmd_timestamp(args: argparse.Namespace) -> int:
    disc_dir = ROOT / "disclosures" / args.disclosure_id
    proof = request_timestamp(disc_dir)
    print(json.dumps({
        "disclosure_id": args.disclosure_id,
        "tsa_url": proof["tsa_url"],
        "payload_sha256": proof["payload_sha256"],
        "tsr_bytes": proof["tsr_bytes"],
        "openssl_reply_summary": proof.get("openssl_reply_summary"),
    }, indent=2))
    return 0


def cmd_manifest(args: argparse.Namespace) -> int:
    topic = _topic_by_id(args.disclosure_id)
    disc_dir = ROOT / "disclosures" / args.disclosure_id
    html_page = ROOT / "docs" / "disclosures" / args.disclosure_id / "index.html"
    if not html_page.is_file():
        raise FileNotFoundError(f"Run render before manifest; missing {html_page}")

    proof_path = disc_dir / "timestamp_proof.json"
    proof = json.loads(proof_path.read_text(encoding="utf-8")) if proof_path.is_file() else {}
    payload_sha, _ = compute_bundle_payload_sha256(disc_dir)

    # Run Gate A test count summary for metadata
    ok_a, _, meta_a = verify_disclosure(args.disclosure_id, ROOT, run_tests=True, check_local_private=False)
    tests_ran = int(meta_a.get("tests_ran") or 0)

    files_list: list[dict[str, Any]] = []
    for fp in sorted(disc_dir.rglob("*")):
        if not fp.is_file() or "__pycache__" in fp.parts or fp.suffix == ".pyc" or fp.name == "manifest.json":
            continue
        files_list.append({
            "path": fp.relative_to(ROOT).as_posix(),
            "bytes": fp.stat().st_size,
            "sha256": sha256_file(fp),
        })
    files_list.append({
        "path": html_page.relative_to(ROOT).as_posix(),
        "bytes": html_page.stat().st_size,
        "sha256": sha256_file(html_page),
    })

    manifest = {
        "schema": "open-prior-art-manifest.v1",
        "disclosure_id": args.disclosure_id,
        "track": topic["track"],
        "cpc": topic.get("cpc") or [],
        "title": topic["title"],
        "abstract": topic.get("problem_summary") or "",
        "topic_score": int(topic.get("score") or 85),
        "published_at_utc": _now_utc_iso(),
        "published_at_ct": _now_ct_iso(),
        "publisher": GIT_USER_NAME,
        "model": args.model,
        "disclosure_license": "CC0-1.0",
        "code_license": "Apache-2.0",
        "tests_ran": tests_ran,
        "payload_sha256": payload_sha,
        "timestamp_tsa_url": proof.get("tsa_url", ""),
        "timestamp_requested_at_utc": proof.get("requested_at_utc", ""),
        "files": files_list,
    }
    mf_path = disc_dir / "manifest.json"
    mf_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"manifest_path": str(mf_path), "file_count": len(files_list), "tests_ran": tests_ran, "precheck_ok": ok_a}, indent=2))
    return 0


def cmd_check(args: argparse.Namespace) -> int:
    ok, errors, meta = verify_disclosure(
        args.disclosure_id,
        ROOT,
        run_tests=True,
        check_local_private=not args.ci,
    )
    if ok:
        print(f"ACCEPTED: {args.disclosure_id} (tests_ran={meta.get('tests_ran', 0)})")
        return 0
    print(f"REJECTED: {args.disclosure_id}")
    for err in errors:
        print(f"  - {err}")
    return 1


def _wayback_save(url: str) -> str:
    save_url = f"https://web.archive.org/save/{url}"
    req = urllib.request.Request(save_url, headers={"User-Agent": "open-prior-art/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=25) as resp:
            loc = resp.headers.get("Content-Location") or resp.geturl() or save_url
            if loc.startswith("/web/"):
                return "https://web.archive.org" + loc
            return loc
    except Exception as exc:
        return f"pending_or_rate_limited ({type(exc).__name__})"


def _close_claim_issues(disclosure_id: str, comment: str) -> None:
    res = _gh(
        ["issue", "list", "--repo", UPSTREAM_REPO, "--state", "open", "--label", "claimed", "--limit", "100", "--json", "number,title"],
        check=False,
    )
    if res.returncode != 0 or not res.stdout.strip():
        return
    for iss in json.loads(res.stdout):
        if f"[CLAIM] {disclosure_id}" in iss.get("title", ""):
            _gh(["issue", "close", str(iss["number"]), "--repo", UPSTREAM_REPO, "--comment", comment], check=False)


def _append_run_log(disclosure_id: str, status: str, url: str, model: str) -> Path:
    DEFAULT_OFFLOAD_ROOT.mkdir(parents=True, exist_ok=True)
    log_path = DEFAULT_OFFLOAD_ROOT / "runs.jsonl"
    entry = {
        "timestamp_ct": _now_ct_iso(),
        "timestamp_utc": _now_utc_iso(),
        "disclosure_id": disclosure_id,
        "status": status,
        "url": url,
        "model": model,
    }
    with log_path.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return log_path


def cmd_submit(args: argparse.Namespace) -> int:
    did = args.disclosure_id
    ok, errors, meta = verify_disclosure(did, ROOT, run_tests=True, check_local_private=True)
    if not ok:
        print(f"REJECTED: {did}")
        for e in errors:
            print(f"  - {e}")
        return 1

    mf = json.loads((ROOT / "disclosures" / did / "manifest.json").read_text(encoding="utf-8"))
    branch = f"disclosure/{did}"
    _run(["git", "checkout", "-B", branch, "main"])
    _run(["git", "add", f"disclosures/{did}", f"docs/disclosures/{did}/index.html"])
    diff = _run(["git", "diff", "--cached", "--name-only"]).stdout.strip()
    if not diff:
        print(f"Nothing staged for {did}")
        return 1

    _run(["git", "commit", "-m", f"Add verified defensive disclosure {did}"])
    _run(["git", "push", "-u", "origin", branch, "--force-with-lease"])

    pr_body = "\n".join([
        f"Machine-verified defensive prior-art disclosure `{did}` (`{mf['track']}`).",
        "",
        f"- Title: {mf['title']}",
        f"- CPC: `{', '.join(mf.get('cpc') or [])}`",
        f"- Executable Enablement Tests: `{meta.get('tests_ran', 0)}` passing",
        f"- Bundle Payload SHA-256: `{mf.get('payload_sha256', '')}`",
        f"- RFC 3161 TSA: `{mf.get('timestamp_tsa_url', '')}`",
        "- Licenses: `CC0-1.0` (specification/diagrams), `Apache-2.0` (reference code)",
    ])
    pr_res = _gh(
        [
            "pr", "create", "--repo", UPSTREAM_REPO,
            "--base", "main", "--head", branch,
            "--title", f"Disclosure {did}: {mf['title'][:72]}",
            "--body", pr_body,
        ],
        check=False,
    )
    if pr_res.returncode != 0:
        # Check if PR already exists for branch
        view = _gh(["pr", "view", branch, "--repo", UPSTREAM_REPO, "--json", "url,number"], check=True)
        pr_info = json.loads(view.stdout)
        pr_url = pr_info["url"]
        pr_num = str(pr_info["number"])
    else:
        pr_url = pr_res.stdout.strip().splitlines()[-1].strip()
        pr_num = pr_url.rstrip("/").rsplit("/", 1)[-1]

    merged = False
    if not args.no_wait:
        deadline = time.time() + 240
        while time.time() < deadline:
            st = _gh(["pr", "view", pr_num, "--repo", UPSTREAM_REPO, "--json", "state,statusCheckRollup"], check=False)
            if st.returncode == 0 and st.stdout.strip():
                pdata = json.loads(st.stdout)
                if pdata.get("state") == "MERGED":
                    merged = True
                    break
                checks = pdata.get("statusCheckRollup") or []
                verify_checks = [c for c in checks if "verify" in str(c.get("name", "")).lower()]
                if verify_checks:
                    concl = [str(c.get("conclusion") or "").upper() for c in verify_checks]
                    if any(c in ("FAILURE", "CANCELLED", "TIMED_OUT") for c in concl):
                        print(f"CI_FAILED for PR #{pr_num}: {concl}")
                        return 1
                    if all(c == "SUCCESS" for c in concl):
                        # Allow auto-merge 15s, else merge cleanly as repo owner
                        time.sleep(15)
                        st2 = _gh(["pr", "view", pr_num, "--repo", UPSTREAM_REPO, "--json", "state"], check=False)
                        if st2.returncode == 0 and json.loads(st2.stdout).get("state") == "MERGED":
                            merged = True
                            break
                        mres = _gh(["pr", "merge", pr_num, "--repo", UPSTREAM_REPO, "--squash", "--delete-branch"], check=False)
                        if mres.returncode == 0:
                            merged = True
                            break
            time.sleep(8)

    _run(["git", "checkout", "main"])
    _run(["git", "fetch", "origin", "main"])
    _run(["git", "merge", "--ff-only", "origin/main"])

    if merged:
        render_site(ROOT)
        st = _run(["git", "status", "--porcelain", "CATALOG.md", "docs/index.html", "docs/sitemap.xml", "docs/feed.xml", "docs/.nojekyll"]).stdout.strip()
        if st:
            _run(["git", "add", "CATALOG.md", "docs/index.html", "docs/sitemap.xml", "docs/feed.xml", "docs/.nojekyll"])
            _run(["git", "commit", "-m", f"Update catalog and Pages index for {did} [skip ci]"])
            _run(["git", "push", "origin", "main"])
        _close_claim_issues(did, f"Published and merged in {pr_url}.")

    pages_url = f"{PAGES_BASE_URL}/disclosures/{did}/"
    wayback = _wayback_save(pages_url) if merged else "skipped_unmerged"

    pub_dir = DEFAULT_OFFLOAD_ROOT / "published" / did
    pub_dir.mkdir(parents=True, exist_ok=True)
    result = {
        "disclosure_id": did,
        "track": mf["track"],
        "title": mf["title"],
        "pr_url": pr_url,
        "merged": merged,
        "pages_url": pages_url,
        "wayback_url": wayback,
        "payload_sha256": mf.get("payload_sha256", ""),
        "timestamp_tsa_url": mf.get("timestamp_tsa_url", ""),
        "published_at_ct": _now_ct_iso(),
        "published_at_utc": _now_utc_iso(),
    }
    (pub_dir / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    _append_run_log(did, "merged" if merged else "pr_opened", pr_url, mf.get("model", ""))
    print(json.dumps(result, indent=2))
    return 0


def cmd_release(args: argparse.Namespace) -> int:
    _close_claim_issues(args.disclosure_id, f"Released claim: {args.reason}")
    shutil.rmtree(STATE_DIR / args.disclosure_id, ignore_errors=True)
    _append_run_log(args.disclosure_id, f"released:{args.reason}", "", args.model)
    print(f"RELEASED: {args.disclosure_id} ({args.reason})")
    return 0


def cmd_weekly_digest(args: argparse.Namespace) -> int:
    res = build_weekly_digest(
        root=ROOT,
        offload_root=DEFAULT_OFFLOAD_ROOT,
        days=args.days,
        top_n=args.top,
        force=args.force,
    )
    print(json.dumps(res, indent=2))
    return 0


def cmd_log(args: argparse.Namespace) -> int:
    lp = _append_run_log(args.disclosure_id, args.status, args.url, args.model)
    print(f"LOGGED: {lp}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Open Prior Art Archive CLI desk.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("sync")
    sub.add_parser("status")

    p_list = sub.add_parser("list")
    p_list.add_argument("--top", type=int, default=12)
    p_list.add_argument("--track", default="")

    p_next = sub.add_parser("next")
    p_next.add_argument("--model", default="gemini-4-neon")
    p_next.add_argument("--track", default="")
    p_next.add_argument("--no-claim-issue", action="store_true")

    p_prop = sub.add_parser("propose")
    p_prop.add_argument("--track", required=True)
    p_prop.add_argument("--title", required=True)
    p_prop.add_argument("--cpc", required=True)
    p_prop.add_argument("--summary", required=True)
    p_prop.add_argument("--proof", required=True)
    p_prop.add_argument("--query", action="append", required=True)
    p_prop.add_argument("--score", type=int, default=88)

    p_scan = sub.add_parser("scan-prior-art")
    p_scan.add_argument("disclosure_id")
    p_scan.add_argument("--query", action="append")

    p_ren = sub.add_parser("render")
    p_ren.add_argument("disclosure_id")
    p_ren.add_argument("--model", default="Gemini 4")
    p_ren.add_argument("--html-only", action="store_true")

    p_ts = sub.add_parser("timestamp")
    p_ts.add_argument("disclosure_id")

    p_mf = sub.add_parser("manifest")
    p_mf.add_argument("disclosure_id")
    p_mf.add_argument("--model", default="Gemini 4")

    p_chk = sub.add_parser("check")
    p_chk.add_argument("disclosure_id")
    p_chk.add_argument("--ci", action="store_true")

    p_sub = sub.add_parser("submit")
    p_sub.add_argument("disclosure_id")
    p_sub.add_argument("--no-wait", action="store_true")

    p_rel = sub.add_parser("release")
    p_rel.add_argument("disclosure_id")
    p_rel.add_argument("reason")
    p_rel.add_argument("--model", default="gemini-4-neon")

    p_wd = sub.add_parser("weekly-digest")
    p_wd.add_argument("--days", type=int, default=7)
    p_wd.add_argument("--top", type=int, default=5)
    p_wd.add_argument("--force", action="store_true")

    p_log = sub.add_parser("log")
    p_log.add_argument("disclosure_id")
    p_log.add_argument("status")
    p_log.add_argument("url", nargs="?", default="")
    p_log.add_argument("--model", default="gemini-4-neon")

    args = ap.parse_args(argv)
    dispatch = {
        "sync": cmd_sync,
        "status": cmd_status,
        "list": cmd_list,
        "next": cmd_next,
        "propose": cmd_propose,
        "scan-prior-art": cmd_scan_prior_art,
        "render": cmd_render,
        "timestamp": cmd_timestamp,
        "manifest": cmd_manifest,
        "check": cmd_check,
        "submit": cmd_submit,
        "release": cmd_release,
        "weekly-digest": cmd_weekly_digest,
        "log": cmd_log,
    }
    return dispatch[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
