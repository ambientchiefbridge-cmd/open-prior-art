# Copyright 2026 Ambient Chief Bridge / Open Prior Art Archive
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Claim-decomposed retrieval verification pipeline using exact UTF-8 byte-span
SHA-256 commitments, structured numeric/polarity entailment scoring, and
split-conformal abstention threshold calibration.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import hmac
import math
import re
from typing import Iterable, Sequence


SPAN_HASH_DOMAIN = b"opa-span-v1|"
SPAN_REF_RE = re.compile(r"\[([A-Za-z0-9._-]+):(\d+)-(\d+)#([0-9a-fA-F]{16,64})\]")
TOKEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
NUM_UNIT_RE = re.compile(
    r"(?<![A-Za-z0-9_])(-?\d+(?:\.\d+)?)\s*"
    r"(%|percent|ms|us|ns|s|hz|khz|mhz|ghz|kb|mb|gb|tb|bytes|byte|b|pu|mv|v|kv|ma|a|w|kw|mw|kwh|fps|rps|bps|epochs|bits|bit|x)?\b",
    re.IGNORECASE,
)
TECH_ID_RE = re.compile(r"\b(?:[A-Z]{2,}[0-9A-Z-]*|[A-Za-z]+-\d+[A-Za-z0-9-]*)\b")

STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "been", "being", "by", "for",
        "from", "has", "have", "had", "in", "into", "is", "it", "its", "of", "on",
        "or", "that", "the", "their", "then", "there", "these", "this", "to", "was",
        "were", "when", "where", "which", "while", "with", "under", "over", "each",
        "both", "using", "via", "per", "during", "across", "within", "after", "before",
    }
)

NEGATIONS = frozenset(
    {
        "not", "no", "never", "neither", "nor", "without", "cannot", "cant", "fail",
        "fails", "failed", "lack", "lacks", "lacked", "disable", "disabled", "disables",
        "absent", "omit", "omits", "omitted", "prevent", "prevents", "avoid", "avoids",
    }
)

ANTONYM_PAIRS: tuple[tuple[str, str], ...] = (
    ("increase", "decrease"),
    ("increases", "decreases"),
    ("increased", "decreased"),
    ("higher", "lower"),
    ("above", "below"),
    ("above", "within"),
    ("above", "inside"),
    ("exceed", "under"),
    ("exceed", "within"),
    ("exceed", "inside"),
    ("exceeds", "below"),
    ("enable", "disable"),
    ("enabled", "disabled"),
    ("allow", "block"),
    ("allows", "blocks"),
    ("accept", "reject"),
    ("accepted", "rejected"),
    ("encrypt", "plaintext"),
    ("encrypted", "plaintext"),
    ("bound", "unbound"),
    ("bounded", "unbounded"),
    ("synchronous", "asynchronous"),
    ("deterministic", "stochastic"),
    ("monotonic", "nonmonotonic"),
    ("preserve", "drop"),
    ("preserves", "drops"),
    ("lock", "increase"),
    ("locks", "increases"),
    ("before", "after"),
)

_ANTONYM_MAP: dict[str, set[str]] = {}


def _stem_token(tok: str) -> str:
    for suffix in ("ingly", "ings", "ing", "edly", "ies", "ied", "ed", "es", "ly", "s"):
        if len(tok) > len(suffix) + 3 and tok.endswith(suffix):
            return tok[: -len(suffix)]
    return tok


for _a, _b in ANTONYM_PAIRS:
    _sa, _sb = _stem_token(_a), _stem_token(_b)
    _ANTONYM_MAP.setdefault(_a, set()).add(_b)
    _ANTONYM_MAP.setdefault(_b, set()).add(_a)
    _ANTONYM_MAP.setdefault(_sa, set()).add(_sb)
    _ANTONYM_MAP.setdefault(_sb, set()).add(_sa)


@dataclass(frozen=True)
class DocumentRecord:
    doc_id: str
    raw_bytes: bytes
    doc_sha256: str

    @classmethod
    def from_text(cls, doc_id: str, text: str) -> "DocumentRecord":
        raw = text.encode("utf-8")
        digest = hashlib.sha256(raw).hexdigest()
        return cls(doc_id=doc_id, raw_bytes=raw, doc_sha256=digest)


@dataclass(frozen=True)
class SpanAnchor:
    doc_id: str
    byte_start: int
    byte_end: int
    span_sha256: str
    doc_sha256: str = ""


@dataclass(frozen=True)
class AtomicClaim:
    claim_id: int
    text: str
    anchors: tuple[SpanAnchor, ...]


@dataclass(frozen=True)
class EntailmentScore:
    support_score: float
    contradict_score: float
    margin: float
    token_coverage: float
    numeric_mismatch: bool
    polarity_conflict: bool
    entity_mismatch: bool


@dataclass(frozen=True)
class VerificationResult:
    claim_id: int
    text: str
    verdict: str
    span_status: str
    margin: float
    entailment: EntailmentScore | None
    selected_doc_id: str | None = None


def compute_span_hash(doc_id: str, byte_start: int, byte_end: int, span_bytes: bytes) -> str:
    """Domain-separated SHA-256 commitment binding document ID, exact UTF-8 byte offsets, and slice bytes."""
    h = hashlib.sha256()
    h.update(SPAN_HASH_DOMAIN)
    h.update(doc_id.encode("utf-8"))
    h.update(b"|")
    h.update(f"{byte_start}:{byte_end}".encode("ascii"))
    h.update(b"|")
    h.update(span_bytes)
    return h.hexdigest()


def make_span_anchor(doc: DocumentRecord, byte_start: int, byte_end: int) -> SpanAnchor:
    if byte_start < 0 or byte_end <= byte_start or byte_end > len(doc.raw_bytes):
        raise ValueError(f"Invalid UTF-8 byte slice {byte_start}:{byte_end} for {doc.doc_id}")
    slice_bytes = doc.raw_bytes[byte_start:byte_end]
    slice_bytes.decode("utf-8")  # Ensure valid UTF-8 codepoint boundaries
    return SpanAnchor(
        doc_id=doc.doc_id,
        byte_start=byte_start,
        byte_end=byte_end,
        span_sha256=compute_span_hash(doc.doc_id, byte_start, byte_end, slice_bytes),
        doc_sha256=doc.doc_sha256,
    )


def verify_span_anchor(corpus: dict[str, DocumentRecord], anchor: SpanAnchor) -> tuple[str, str]:
    """Validate document identity, byte bounds, UTF-8 alignment, and SHA-256 span commitment."""
    doc = corpus.get(anchor.doc_id)
    if doc is None:
        return "DOC_MISSING", ""
    if anchor.doc_sha256 and not hmac.compare_digest(anchor.doc_sha256.lower(), doc.doc_sha256.lower()):
        return "DOC_HASH_MISMATCH", ""
    if anchor.byte_start < 0 or anchor.byte_end <= anchor.byte_start or anchor.byte_end > len(doc.raw_bytes):
        return "SPAN_OUT_OF_BOUNDS", ""
    slice_bytes = doc.raw_bytes[anchor.byte_start:anchor.byte_end]
    try:
        span_text = slice_bytes.decode("utf-8")
    except UnicodeDecodeError:
        return "SPAN_OUT_OF_BOUNDS", ""
    expected_hex = compute_span_hash(anchor.doc_id, anchor.byte_start, anchor.byte_end, slice_bytes)
    sig = anchor.span_sha256.lower()
    if len(sig) < 16 or not hmac.compare_digest(expected_hex[: len(sig)], sig):
        return "SPAN_HASH_MISMATCH", ""
    if len(sig) == 64 and not hmac.compare_digest(expected_hex, sig):
        return "SPAN_HASH_MISMATCH", ""
    return "SPAN_VALID", span_text


def _content_tokens(text: str) -> list[str]:
    clean = SPAN_REF_RE.sub(" ", text).lower()
    toks = [t for t in TOKEN_RE.findall(clean) if t not in STOPWORDS and t not in NEGATIONS and len(t) > 1]
    return [_stem_token(t) for t in toks]


def _extract_numbers(text: str) -> list[tuple[float, str]]:
    clean = SPAN_REF_RE.sub(" ", text)
    out: list[tuple[float, str]] = []
    for num_str, unit in NUM_UNIT_RE.findall(clean):
        try:
            val = float(num_str)
        except ValueError:
            continue
        norm_u = (unit or "").lower()
        if norm_u == "percent":
            norm_u = "%"
        elif norm_u == "byte":
            norm_u = "bytes"
        elif norm_u == "bit":
            norm_u = "bits"
        out.append((val, norm_u))
    return out


def _extract_tech_ids(text: str) -> set[str]:
    clean = SPAN_REF_RE.sub(" ", text)
    return {m.upper() for m in TECH_ID_RE.findall(clean)}


def _has_negation(text: str) -> bool:
    clean = SPAN_REF_RE.sub(" ", text).lower()
    # Normalize benign double-negative phrasing ("without stalling" -> "preserving")
    clean = re.sub(
        r"\bwithout\s+(?:stalling|failing|losing|dropping|degrading|breaking|missing)\b",
        "preserving",
        clean,
    )
    toks = TOKEN_RE.findall(clean)
    return sum(1 for t in toks if t in NEGATIONS) % 2 == 1


def score_claim_against_span(claim_text: str, span_text: str) -> EntailmentScore:
    """Deterministic claim-vs-span entailment and contradiction scorer."""
    c_toks = _content_tokens(claim_text)
    s_toks = _content_tokens(span_text)
    s_set = set(s_toks)
    c_set = set(c_toks)

    if not c_set:
        return EntailmentScore(0.0, 0.5, -0.5, 0.0, False, False, False)

    overlap = len(c_set & s_set)
    token_coverage = overlap / len(c_set)

    # Numeric literal and unit mismatch check
    c_nums = _extract_numbers(claim_text)
    s_nums = _extract_numbers(span_text)
    numeric_mismatch = False
    numeric_bonus = 0.0
    if c_nums:
        matched_nums = 0
        for cv, cu in c_nums:
            exact_hit = any(abs(cv - sv) <= max(1e-6, 1e-4 * abs(sv)) and (not cu or not su or cu == su) for sv, su in s_nums)
            if exact_hit:
                matched_nums += 1
            else:
                numeric_mismatch = True
        numeric_bonus = 0.25 * (matched_nums / len(c_nums))

    # Polarity / negation parity and technical antonym conflict check
    c_raw_words = set(TOKEN_RE.findall(SPAN_REF_RE.sub(" ", claim_text).lower()))
    s_raw_words = set(TOKEN_RE.findall(SPAN_REF_RE.sub(" ", span_text).lower()))
    c_all_forms = c_raw_words | c_set
    s_all_forms = s_raw_words | s_set
    antonym_hit = False
    for w in c_all_forms:
        ants = _ANTONYM_MAP.get(w)
        if ants and (ants & s_all_forms):
            antonym_hit = True
            break

    neg_parity_flip = (_has_negation(claim_text) != _has_negation(span_text)) and (overlap >= 2 or token_coverage >= 0.35)
    polarity_conflict = antonym_hit or neg_parity_flip

    # Technical identifier mismatch (e.g., CRC16 vs CRC32C, SHA-256 vs SHA-1)
    c_ids = _extract_tech_ids(claim_text)
    s_ids = _extract_tech_ids(span_text)
    entity_mismatch = bool(c_ids - s_ids)

    support = min(1.0, 0.75 * token_coverage + numeric_bonus)
    contradict = 0.0
    if numeric_mismatch:
        contradict += 0.65
    if polarity_conflict:
        contradict += 0.70
    if entity_mismatch:
        contradict += 0.45
    if token_coverage < 0.30:
        contradict += 0.35 * (1.0 - token_coverage / 0.30)
    contradict = min(1.0, contradict)
    margin = support - contradict

    return EntailmentScore(
        support_score=round(support, 6),
        contradict_score=round(contradict, 6),
        margin=round(margin, 6),
        token_coverage=round(token_coverage, 6),
        numeric_mismatch=numeric_mismatch,
        polarity_conflict=polarity_conflict,
        entity_mismatch=entity_mismatch,
    )


def decompose_claims(draft_text: str, corpus: dict[str, DocumentRecord] | None = None) -> list[AtomicClaim]:
    """Decompose a draft paragraph with inline [doc:start-end#hash] span references into atomic claims."""
    del corpus
    # Split candidate sentences while avoiding decimals like 3.14 or 0.99
    raw_sentences = [s.strip() for s in re.split(r"(?<!\d)\.(?!\d)\s+|\n+", draft_text.strip()) if s.strip()]
    atomic_texts: list[str] = []
    for sent in raw_sentences:
        clauses = [
            c.strip()
            for c in re.split(r";\s+|,\s+(?:whereas|while|and)\s+(?=[A-Za-z0-9\[])", sent)
            if c.strip()
        ]
        if len(clauses) > 1 and all(len(_content_tokens(c)) >= 2 for c in clauses):
            atomic_texts.extend(clauses)
        else:
            atomic_texts.append(sent)

    claims: list[AtomicClaim] = []
    for cid, text in enumerate(atomic_texts):
        anchors = tuple(
            SpanAnchor(
                doc_id=m.group(1),
                byte_start=int(m.group(2)),
                byte_end=int(m.group(3)),
                span_sha256=m.group(4).lower(),
            )
            for m in SPAN_REF_RE.finditer(text)
        )
        claims.append(AtomicClaim(claim_id=cid, text=text, anchors=anchors))
    return claims


class ConformalAbstentionCalibrator:
    """Split-conformal threshold calibrator guaranteeing finite-sample FAR <= alpha
    across held-out non-supported claims while maximizing selective coverage.
    """

    def __init__(self, alpha: float = 0.05) -> None:
        if not (0.0 < alpha < 1.0):
            raise ValueError("alpha must lie strictly in (0, 1)")
        self.alpha = alpha
        self.tau_star = 0.99
        self.calibration_stats: dict[str, float] = {}

    def fit(self, scores_and_labels: Sequence[tuple[float, bool]]) -> float:
        neg_scores = sorted(s for s, supported in scores_and_labels if not supported)
        pos_scores = [s for s, supported in scores_and_labels if supported]
        n_neg = len(neg_scores)
        n_pos = len(pos_scores)
        if n_neg == 0:
            self.tau_star = 0.50
            return self.tau_star

        # Finite-sample conformal p-value guarantee: P(S_neg >= tau) <= alpha
        # Find smallest threshold tau such that (count(neg >= tau) + 1) / (n_neg + 1) <= alpha
        candidates = sorted({round(s, 6) for s, _ in scores_and_labels} | {round(s + 1e-5, 6) for s in neg_scores})
        chosen = max(neg_scores) + 1e-4
        for tau in candidates:
            fp = sum(1 for s in neg_scores if s >= tau)
            p_upper = (fp + 1.0) / (n_neg + 1.0)
            if p_upper <= self.alpha:
                chosen = tau
                break

        self.tau_star = round(chosen, 6)
        cal_fp = sum(1 for s in neg_scores if s >= self.tau_star)
        cal_tp = sum(1 for s in pos_scores if s >= self.tau_star)
        self.calibration_stats = {
            "n_neg": float(n_neg),
            "n_pos": float(n_pos),
            "tau_star": self.tau_star,
            "cal_far": round(cal_fp / max(1, n_neg), 6),
            "cal_tpr": round(cal_tp / max(1, n_pos), 6),
        }
        return self.tau_star


class ClaimVerificationPipeline:
    """Two-gate retrieval verification engine:
    Gate 1 verifies exact UTF-8 byte-span SHA-256 commitments against immutable docs.
    Gate 2 checks structured entailment margin >= tau_star and explicit contradictions.
    """

    def __init__(self, calibrator: ConformalAbstentionCalibrator | None = None, contradict_floor: float = 0.35) -> None:
        self.calibrator = calibrator or ConformalAbstentionCalibrator(alpha=0.05)
        self.contradict_floor = contradict_floor

    def verify_claim(self, claim: AtomicClaim, corpus: dict[str, DocumentRecord]) -> VerificationResult:
        if not claim.anchors:
            return VerificationResult(
                claim_id=claim.claim_id,
                text=claim.text,
                verdict="ABSTAIN_SPAN_INVALID",
                span_status="SPAN_MISSING",
                margin=-1.0,
                entailment=None,
            )

        best_entail: EntailmentScore | None = None
        best_doc: str | None = None
        last_err_status = "SPAN_MISSING"

        for anchor in claim.anchors:
            status, span_text = verify_span_anchor(corpus, anchor)
            if status != "SPAN_VALID":
                last_err_status = status
                continue
            sc = score_claim_against_span(claim.text, span_text)
            if best_entail is None or sc.margin > best_entail.margin:
                best_entail = sc
                best_doc = anchor.doc_id

        if best_entail is None:
            return VerificationResult(
                claim_id=claim.claim_id,
                text=claim.text,
                verdict="ABSTAIN_SPAN_INVALID",
                span_status=last_err_status,
                margin=-1.0,
                entailment=None,
            )

        if best_entail.contradict_score >= self.contradict_floor:
            verdict = "CONTRADICTED"
        elif best_entail.margin >= self.calibrator.tau_star:
            verdict = "SUPPORTED"
        else:
            verdict = "ABSTAIN_LOW_CONFIDENCE"

        return VerificationResult(
            claim_id=claim.claim_id,
            text=claim.text,
            verdict=verdict,
            span_status="SPAN_VALID",
            margin=best_entail.margin,
            entailment=best_entail,
            selected_doc_id=best_doc,
        )

    def verify_draft(self, draft_text: str, corpus: dict[str, DocumentRecord]) -> list[VerificationResult]:
        claims = decompose_claims(draft_text, corpus)
        return [self.verify_claim(c, corpus) for c in claims]
