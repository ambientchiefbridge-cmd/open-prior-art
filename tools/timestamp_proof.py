#!/usr/bin/env python3
"""Pure-stdlib RFC 3161 cryptographic Time-Stamp Protocol client & verifier.

Computes a deterministic SHA-256 digest over a disclosure bundle, submits an
ASN.1 DER TimeStampReq to a public RFC 3161 TSA (FreeTSA, DigiCert, Sectigo),
and validates the returned TimeStampResp (.tsr) binding to the exact digest.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import secrets
import shutil
import subprocess
from typing import Any
import urllib.error
import urllib.request

SHA256_OID_DER = bytes.fromhex("0609608648016503040201")
DEFAULT_TSA_URLS: tuple[str, ...] = (
    "https://freetsa.org/tsr",
    "http://timestamp.digicert.com",
    "http://timestamp.sectigo.com",
)
USER_AGENT = "open-prior-art/1.0 (+https://github.com/ambientchiefbridge-cmd/open-prior-art)"


def _der_len(n: int) -> bytes:
    if n < 0x80:
        return bytes([n])
    raw = n.to_bytes((n.bit_length() + 7) // 8, "big")
    return bytes([0x80 | len(raw)]) + raw


def _der_tag(tag: int, body: bytes) -> bytes:
    return bytes([tag]) + _der_len(len(body)) + body


def _der_int(val: int) -> bytes:
    if val < 0:
        raise ValueError("negative integer unsupported")
    if val == 0:
        raw = b"\x00"
    else:
        raw = val.to_bytes((val.bit_length() + 7) // 8, "big")
        if raw[0] & 0x80:
            raw = b"\x00" + raw
    return _der_tag(0x02, raw)


def build_tsq(digest_bytes: bytes, nonce: int | None = None, cert_req: bool = True) -> tuple[bytes, int]:
    """Build a valid RFC 3161 TimeStampReq DER payload for a 32-byte SHA-256 digest."""
    if len(digest_bytes) != 32:
        raise ValueError(f"Expected 32-byte SHA-256 digest, got {len(digest_bytes)}")
    if nonce is None:
        nonce = secrets.randbits(63) | (1 << 62)
    alg_id = _der_tag(0x30, SHA256_OID_DER + b"\x05\x00")
    msg_imprint = _der_tag(0x30, alg_id + _der_tag(0x04, digest_bytes))
    body = _der_int(1) + msg_imprint + _der_int(nonce)
    if cert_req:
        body += b"\x01\x01\xff"
    return _der_tag(0x30, body), nonce


def _read_der_tlv(data: bytes, offset: int) -> tuple[int, bytes, int]:
    if offset >= len(data):
        raise ValueError("unexpected EOF in DER")
    tag = data[offset]
    offset += 1
    if offset >= len(data):
        raise ValueError("missing length byte in DER")
    first = data[offset]
    offset += 1
    if first < 0x80:
        length = first
    else:
        nbytes = first & 0x7F
        if nbytes == 0 or offset + nbytes > len(data):
            raise ValueError("invalid DER length")
        length = int.from_bytes(data[offset : offset + nbytes], "big")
        offset += nbytes
    if offset + length > len(data):
        raise ValueError("DER value truncated")
    return tag, data[offset : offset + length], offset + length


def verify_tsr(
    tsr_bytes: bytes,
    expected_digest_hex: str,
    expected_nonce_hex: str | None = None,
) -> tuple[bool, str]:
    """Verify RFC 3161 TimeStampResp structure, granted PKIStatus, and bound SHA-256 digest."""
    if len(tsr_bytes) < 256:
        return False, f"TSR too small ({len(tsr_bytes)} bytes)"
    try:
        expected_digest = bytes.fromhex(expected_digest_hex)
    except ValueError:
        return False, "invalid expected_digest_hex"
    if len(expected_digest) != 32:
        return False, "expected digest must be 32 bytes"

    try:
        outer_tag, outer_body, _ = _read_der_tlv(tsr_bytes, 0)
        if outer_tag != 0x30:
            return False, f"TSR outer tag is 0x{outer_tag:02x}, expected SEQUENCE (0x30)"
        status_tag, status_body, next_off = _read_der_tlv(outer_body, 0)
        if status_tag != 0x30:
            return False, "TSR missing PKIStatusInfo SEQUENCE"
        int_tag, int_val, _ = _read_der_tlv(status_body, 0)
        if int_tag != 0x02 or not int_val:
            return False, "TSR PKIStatus is not an INTEGER"
        pki_status = int.from_bytes(int_val, "big")
        if pki_status not in (0, 1):
            return False, f"TSA rejected request with PKIStatus={pki_status}"
        if next_off >= len(outer_body):
            return False, "TSR missing timeStampToken ContentInfo"
        token_tag, token_body, _ = _read_der_tlv(outer_body, next_off)
        if token_tag != 0x30 or len(token_body) < 128:
            return False, "TSR timeStampToken ContentInfo malformed"
    except ValueError as exc:
        return False, f"DER parse error: {exc}"

    # Verify SHA-256 OID + 32-byte OCTET STRING digest appears inside signed TSTInfo
    needle_digest = b"\x04\x20" + expected_digest
    oid_pos = token_body.find(SHA256_OID_DER)
    matched_imprint = False
    search_start = 0
    while True:
        pos = token_body.find(SHA256_OID_DER, search_start)
        if pos == -1:
            break
        window = token_body[pos : pos + len(SHA256_OID_DER) + 8 + len(needle_digest)]
        if needle_digest in window:
            matched_imprint = True
            break
        search_start = pos + 1
    if not matched_imprint:
        return False, f"TSR does not contain SHA-256 MessageImprint for {expected_digest_hex}"

    if expected_nonce_hex:
        try:
            nonce_int = int(expected_nonce_hex, 16)
            nonce_der = _der_int(nonce_int)
        except ValueError:
            return False, "invalid expected_nonce_hex"
        if nonce_der not in token_body:
            return False, "TSR missing expected nonce"

    return True, f"PKIStatus={pki_status}, SHA-256 MessageImprint verified ({len(tsr_bytes)} bytes)"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def compute_bundle_payload_sha256(disclosure_dir: Path) -> tuple[str, dict[str, str]]:
    """Compute canonical SHA-256 digest over core disclosure artifacts (excluding timestamp & manifest)."""
    entries: dict[str, str] = {}
    excluded_names = {"timestamp.tsr", "timestamp_proof.json", "manifest.json"}
    for fp in sorted(disclosure_dir.rglob("*")):
        if not fp.is_file():
            continue
        if "__pycache__" in fp.parts or fp.suffix == ".pyc":
            continue
        rel = fp.relative_to(disclosure_dir).as_posix()
        if rel in excluded_names:
            continue
        entries[rel] = sha256_file(fp)
    canonical = json.dumps(entries, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest(), entries


def _openssl_summary(tsr_path: Path) -> str | None:
    candidates = [
        shutil.which("openssl"),
        r"C:\Program Files\Git\usr\bin\openssl.exe",
    ]
    exe = next((c for c in candidates if c and Path(c).is_file()), None)
    if not exe:
        return None
    proc = subprocess.run(
        [exe, "ts", "-reply", "-in", str(tsr_path), "-text"],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    if proc.returncode != 0:
        return None
    lines = [ln.strip() for ln in proc.stdout.splitlines() if any(k in ln for k in ("Status:", "Time stamp:", "Hash Algorithm:", "Message data:"))]
    return " | ".join(lines[:4]) if lines else None


def request_timestamp(
    disclosure_dir: Path,
    tsa_urls: tuple[str, ...] = DEFAULT_TSA_URLS,
    timeout: int = 25,
) -> dict[str, Any]:
    """Compute disclosure bundle digest, obtain RFC 3161 .tsr, verify it, and save metadata."""
    payload_hex, included_files = compute_bundle_payload_sha256(disclosure_dir)
    if "disclosure.md" not in included_files or "disclosure.pdf" not in included_files:
        raise RuntimeError("Both disclosure.md and disclosure.pdf must exist before timestamping")

    tsq_bytes, nonce = build_tsq(bytes.fromhex(payload_hex))
    nonce_hex = f"{nonce:x}"
    errors: list[str] = []
    used_tsa = ""
    tsr_bytes = b""

    for url in tsa_urls:
        req = urllib.request.Request(
            url,
            data=tsq_bytes,
            headers={
                "Content-Type": "application/timestamp-query",
                "Accept": "application/timestamp-reply",
                "User-Agent": USER_AGENT,
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                if getattr(resp, "status", 200) != 200:
                    errors.append(f"{url}: HTTP {resp.status}")
                    continue
                candidate = resp.read()
            ok, detail = verify_tsr(candidate, payload_hex, nonce_hex)
            if not ok:
                errors.append(f"{url}: {detail}")
                continue
            used_tsa = url
            tsr_bytes = candidate
            break
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            errors.append(f"{url}: {exc}")

    if not tsr_bytes:
        raise RuntimeError("All RFC 3161 TSAs failed: " + " ; ".join(errors))

    tsr_path = disclosure_dir / "timestamp.tsr"
    tsr_path.write_bytes(tsr_bytes)
    tsr_sha = hashlib.sha256(tsr_bytes).hexdigest()
    openssl_info = _openssl_summary(tsr_path)

    proof = {
        "schema": "open-prior-art-rfc3161.v1",
        "tsa_url": used_tsa,
        "hash_algorithm": "sha256",
        "payload_sha256": payload_hex,
        "nonce_hex": nonce_hex,
        "requested_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "tsr_file": "timestamp.tsr",
        "tsr_bytes": len(tsr_bytes),
        "tsr_sha256": tsr_sha,
        "included_files": included_files,
        "openssl_reply_summary": openssl_info,
    }
    proof_path = disclosure_dir / "timestamp_proof.json"
    proof_path.write_text(json.dumps(proof, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    return proof
