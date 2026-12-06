import hashlib
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

from timestamp_proof import (  # noqa: E402
    SHA256_OID_DER,
    _der_int,
    _der_tag,
    build_tsq,
    compute_bundle_payload_sha256,
    verify_tsr,
)


def _synthetic_tsr(digest_bytes: bytes, nonce: int, status: int = 0) -> bytes:
    status_info = _der_tag(0x30, _der_int(status))
    alg_id = _der_tag(0x30, SHA256_OID_DER + b"\x05\x00")
    msg_imprint = _der_tag(0x30, alg_id + _der_tag(0x04, digest_bytes))
    # Pad mock CMS SignedData wrapper to realistic DER length (>= 256 bytes)
    tst_info = _der_tag(0x30, _der_int(1) + msg_imprint + _der_int(nonce) + _der_tag(0x04, b"S" * 240))
    content_info = _der_tag(0x30, tst_info)
    return _der_tag(0x30, status_info + content_info)


class TestTimestampProof(unittest.TestCase):
    def test_build_tsq_encodes_sha256_and_nonce(self) -> None:
        digest = hashlib.sha256(b"hello defensive prior art").digest()
        tsq, nonce = build_tsq(digest, nonce=0x123456789ABCDEF)
        self.assertEqual(tsq[0], 0x30)
        self.assertIn(SHA256_OID_DER, tsq)
        self.assertIn(digest, tsq)
        self.assertEqual(nonce, 0x123456789ABCDEF)

    def test_verify_tsr_accepts_valid_and_rejects_tampered(self) -> None:
        digest = hashlib.sha256(b"bundle-payload").digest()
        nonce = 0x5A5A5A5A12345678
        tsr = _synthetic_tsr(digest, nonce, status=0)
        ok, msg = verify_tsr(tsr, digest.hex(), f"{nonce:x}")
        self.assertTrue(ok, msg)

        wrong_digest = hashlib.sha256(b"tampered-payload").hexdigest()
        ok_bad, _ = verify_tsr(tsr, wrong_digest, f"{nonce:x}")
        self.assertFalse(ok_bad)

        rejected_tsr = _synthetic_tsr(digest, nonce, status=2)
        ok_rej, _ = verify_tsr(rejected_tsr, digest.hex(), f"{nonce:x}")
        self.assertFalse(ok_rej)

    def test_bundle_payload_sha256_ignores_manifest_and_timestamp(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "disclosure.md").write_text("spec", encoding="utf-8")
            (d / "disclosure.pdf").write_bytes(b"%PDF-1.4\n%%EOF")
            h1, _ = compute_bundle_payload_sha256(d)
            (d / "manifest.json").write_text("{}", encoding="utf-8")
            (d / "timestamp.tsr").write_bytes(b"abc")
            (d / "timestamp_proof.json").write_text("{}", encoding="utf-8")
            h2, _ = compute_bundle_payload_sha256(d)
            self.assertEqual(h1, h2)


if __name__ == "__main__":
    unittest.main()
