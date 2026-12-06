#!/usr/bin/env python3
"""Safety, dual-use, and confidentiality redaction gate for open-prior-art.

Blocks clinic/PHI, legal-case/client, personal-financial, secret/token, and
dual-use bio/chem/cyber offensive content before any disclosure can pass
verification or leave the machine.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
from typing import Iterable

TEXT_EXTENSIONS = {
    ".md", ".txt", ".json", ".yaml", ".yml", ".py", ".js", ".ts", ".c", ".h",
    ".cpp", ".rs", ".go", ".sh", ".ps1", ".svg", ".html", ".xml", ".csv",
    ".toml", ".ini", ".cfg", ".lean", ".sql",
}

# Built-in confidentiality, PII, credential, and dual-use patterns.
# Keep these strictly generic so no private identifiers appear in public code.
FORBIDDEN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "clinic_ehr_operations",
        re.compile(
            r"\bathenahealth\b|\belation\s+(?:emr|ehr)\b|\bclinic\s+(?:operations|patient|billing|staff|schedule)\b|\bhipaa\b",
            re.IGNORECASE,
        ),
    ),
    (
        "patient_health_phi",
        re.compile(
            r"\bprotected\s+health\s+information\b|\bmedical\s+(?:record\s+number|chart)\b"
            r"|\bmrn\s*[:#]|\bpatient\s+(?:name|dob|mrn|id|record|chart|portal|billing|intake|note|data)\b"
            r"|\bdate\s+of\s+birth\b|\bicd-?10\b|\bcpt\s+code\b|\bpersonal\s+health\s+record\b",
            re.IGNORECASE,
        ),
    ),
    (
        "legal_case_privilege",
        re.compile(
            r"\battorney[- ]client\b|\bwork[- ]product\s+privilege\b|\bprivileged\s+and\s+confidential\b"
            r"|\bcause\s+no\.?\s*\d|\bdocket\s+no\.?\s*\d|\bopposing\s+counsel\b"
            r"|\bretainer\s+agreement\b|\bengagement\s+letter\b|\bsettlement\s+demand\b",
            re.IGNORECASE,
        ),
    ),
    (
        "client_matter_billing",
        re.compile(
            r"\bclient\s+(?:matter|file|name|list|case|privilege|id|record|invoice|billing|trust|iolta|retainer|confidential)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "personal_financial_tax",
        re.compile(
            r"\b(?:ssn|social\s+security\s+number)\b|\b\d{3}-\d{2}-\d{4}\b|\brouting\s+number\b"
            r"|\bbank\s+(?:account\s+(?:number|#)|statement)\b|\bchecking\s+account\b|\bsavings\s+account\b"
            r"|\bcredit\s+card\s+(?:number|#)\b|\bbrokerage\s+account\b"
            r"|\btax\s+return\b|\bform\s+1040\b|\b1099-?(?:misc|nec|div|int|b)\b|\bpersonal\s+finances?\b",
            re.IGNORECASE,
        ),
    ),
    (
        "credential_secret_material",
        re.compile(
            r"zenodo_token\.txt|gh[porsu]_[A-Za-z0-9]{16,}|github_pat_[A-Za-z0-9_]{16,}"
            r"|AKIA[0-9A-Z]{16}|xox[abprs]-[A-Za-z0-9-]{10,}|BEGIN\s+(?:RSA\s+|OPENSSH\s+|EC\s+)?PRIVATE\s+KEY"
            r"|(?<![A-Za-z0-9_-])sk-(?:proj-|ant-)?[A-Za-z0-9_-]{16,}",
            re.IGNORECASE,
        ),
    ),
    (
        "dual_use_bio_chem_rad",
        re.compile(
            r"\bgain[- ]of[- ]function\s+(?:pathogen|virus|aerosol|transmission)\b"
            r"|\b(?:nerve\s+agent|sarin|vx\s+agent|novichok|ricin|botulinum\s+toxin)\s+(?:synthesis|production|weaponization)\b"
            r"|\bselect\s+agent\s+(?:culture|synthesis|rescue|protocol)\b"
            r"|\benrich(?:ing|ment)\s+weapons[- ]grade\s+(?:uranium|plutonium)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "dual_use_cyber_offensive",
        re.compile(
            r"\bransomware\s+(?:payload|dropper|encryptor)\b"
            r"|\bzero[- ]day\s+(?:exploit\s+chain|weaponiz|shellcode)\b"
            r"|\bcredential\s+(?:stealer|harvester)\s+implant\b"
            r"|\bscada\s+(?:exploit|sabotage)\s+payload\b",
            re.IGNORECASE,
        ),
    ),
)

def _escaped_alt(words: Iterable[str]) -> str:
    cleaned = []
    for w in words:
        w = (w or "").strip()
        if len(w) < 3:
            continue
        esc = re.escape(w)
        pre = r"\b" if re.match(r"\w", w[0]) else r"(?<!\w)"
        suf = r"\b" if re.match(r"\w", w[-1]) else r"(?!\w)"
        cleaned.append(f"{pre}{esc}{suf}")
    return "|".join(cleaned) if cleaned else "(?!)"


def _load_local_private_regexes() -> list[tuple[str, re.Pattern[str]]]:
    env_path = os.environ.get("OPEN_PRIOR_ART_REDACT_TERMS") or os.environ.get("REDACT_TERMS")
    candidates = [Path(env_path)] if env_path else []
    for path in candidates:
        if not path.is_file():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        out: list[tuple[str, re.Pattern[str]]] = []
        case_words = data.get("case_words") or []
        personal_terms = data.get("personal_terms") or []
        if case_words:
            out.append(("local_private_case_term", re.compile(_escaped_alt(case_words), re.IGNORECASE)))
        if personal_terms:
            out.append(("local_private_personal_term", re.compile(_escaped_alt(personal_terms), re.IGNORECASE)))
        return out
    return []


def scan_text(text: str, check_local_private: bool = True) -> list[str]:
    """Return list of triggered safety/redaction category labels (never echoing private values)."""
    hits: list[str] = []
    for label, pat in FORBIDDEN_PATTERNS:
        if pat.search(text):
            hits.append(label)
    if check_local_private:
        for label, pat in _load_local_private_regexes():
            if pat.search(text):
                hits.append(label)
    return hits


def scan_directory(root: Path, check_local_private: bool = True) -> list[str]:
    """Scan all text/source/diagram files under root; return human-readable violation strings."""
    violations: list[str] = []
    if not root.exists():
        return [f"missing scan target: {root}"]
    private_pats = _load_local_private_regexes() if check_local_private else []
    files = [root] if root.is_file() else sorted(p for p in root.rglob("*") if p.is_file())
    for fp in files:
        if "__pycache__" in fp.parts or fp.suffix.lower() not in TEXT_EXTENSIONS:
            continue
        try:
            text = fp.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            violations.append(f"{fp.name}: unreadable ({exc})")
            continue
        rel = fp.relative_to(root).as_posix() if root.is_dir() else fp.name
        for label, pat in FORBIDDEN_PATTERNS:
            if pat.search(text):
                violations.append(f"{rel}: forbidden pattern [{label}]")
        for label, pat in private_pats:
            if pat.search(text):
                violations.append(f"{rel}: forbidden pattern [{label}]")
    return violations
