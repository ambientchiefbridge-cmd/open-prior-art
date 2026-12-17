# Copyright 2026 Open Prior Art Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Stateless epoch-rotated capability tokens with delta Bloom revocation filters.

Provides:
1. EpochKeySchedule & VerifierKeyWindow: HMAC-SHA256 epoch key derivation
   supporting both direct keyed derivation and forward one-way ratcheting,
   restricting verifier memory to an active sliding window of epochs.
2. CapabilityToken: canonical serialized token with 128-bit HMAC-SHA256 MAC tag
   verified in constant time.
3. DeltaBloomFilter & RevocationWindowStore: compact epoch-scoped Bloom
   revocation filters using Kirsch-Mitzenmacher double hashing, associative
   bitwise-OR delta merges, wire encoding, and automatic expired-epoch GC.
4. EpochCapabilityVerifier: offline verifier enforcing epoch bounds with a
   non-overlapping clock-skew grace window, TTL bounds, required scopes, MAC
   authenticity, and epoch-scoped delta Bloom revocation checks.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import hmac
import math
import re
import struct
from typing import Iterable, Sequence

TOKEN_VERSION = 1
HEADER_MAGIC = b"OBLF"
HEX16_RE = re.compile(r"^[0-9a-f]{16}$")
HEX32_RE = re.compile(r"^[0-9a-f]{32}$")
SAFE_FIELD_RE = re.compile(r"^[A-Za-z0-9._:/-]+$")


def _len_prefixed(data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + data


def _canonical_token_preimage(
    version: int,
    epoch_id: int,
    token_id: str,
    subject_id: str,
    scopes: tuple[str, ...],
    issued_at_s: int,
    expires_at_s: int,
) -> bytes:
    if epoch_id < 0:
        raise ValueError("epoch_id must be non-negative")
    if not HEX16_RE.match(token_id):
        raise ValueError(f"token_id must be 16 lowercase hex chars, got {token_id!r}")
    if not subject_id or not SAFE_FIELD_RE.match(subject_id):
        raise ValueError(f"invalid subject_id: {subject_id!r}")
    if not scopes:
        raise ValueError("scopes must be non-empty")
    for sc in scopes:
        if not SAFE_FIELD_RE.match(sc):
            raise ValueError(f"invalid scope {sc!r}")
    if expires_at_s < issued_at_s:
        raise ValueError("expires_at_s must be >= issued_at_s")

    return b"".join(
        [
            b"OPA-CAP-TOKEN-V1\x00",
            struct.pack(">BQ", version, epoch_id),
            _len_prefixed(token_id.encode("ascii")),
            _len_prefixed(subject_id.encode("utf-8")),
            _len_prefixed(",".join(scopes).encode("utf-8")),
            struct.pack(">qq", issued_at_s, expires_at_s),
        ]
    )


class EpochKeySchedule:
    """Manages epoch keys on the issuer side with bounded verifier export.

    Supports two deterministic key derivation modes:
    - 'ratchet': derives an anchor key at base_epoch and steps forward through
      one-way HMAC-SHA256 compression K_e = HMAC(K_{e-1}, 'OPA-CAP-RATCHET|e').
    - 'direct_kdf': derives K_e = HMAC(root_material, 'OPA-CAP-EPOCH-V1|e') in O(1).
    """

    def __init__(
        self,
        root_material: bytes,
        mode: str = "ratchet",
        base_epoch: int = 0,
    ) -> None:
        if len(root_material) < 16:
            raise ValueError("root_material must be at least 16 bytes")
        if mode not in ("ratchet", "direct_kdf"):
            raise ValueError(f"unsupported mode: {mode!r}")
        if base_epoch < 0:
            raise ValueError("base_epoch must be non-negative")
        self._root_material = root_material
        self.mode = mode
        self.base_epoch = base_epoch
        self._keys: dict[int, bytes] = {}
        if mode == "ratchet":
            anchor = hmac.new(
                root_material,
                b"OPA-CAP-RATCHET-INIT-V1|" + struct.pack(">Q", base_epoch),
                hashlib.sha256,
            ).digest()
            self._keys[base_epoch] = anchor
            self._highest_ratchet_epoch = base_epoch
        else:
            self._highest_ratchet_epoch = -1

    def key_for_epoch(self, epoch_id: int) -> bytes:
        if epoch_id < 0:
            raise ValueError("epoch_id must be non-negative")
        if self.mode == "direct_kdf":
            key = self._keys.get(epoch_id)
            if key is None:
                key = hmac.new(
                    self._root_material,
                    b"OPA-CAP-EPOCH-V1|" + struct.pack(">Q", epoch_id),
                    hashlib.sha256,
                ).digest()
                self._keys[epoch_id] = key
            return key

        if epoch_id < self.base_epoch:
            raise ValueError(f"epoch {epoch_id} precedes ratchet base_epoch {self.base_epoch}")
        if epoch_id in self._keys:
            return self._keys[epoch_id]
        if epoch_id < self._highest_ratchet_epoch:
            raise KeyError(f"ratchet key for expired epoch {epoch_id} was pruned")

        cur = self._highest_ratchet_epoch
        cur_key = self._keys[cur]
        while cur < epoch_id:
            cur += 1
            cur_key = hmac.new(
                cur_key,
                b"OPA-CAP-RATCHET-STEP-V1|" + struct.pack(">Q", cur),
                hashlib.sha256,
            ).digest()
            self._keys[cur] = cur_key
        self._highest_ratchet_epoch = cur
        return cur_key

    def prune_before(self, min_epoch: int) -> int:
        """Remove epoch keys strictly below min_epoch from memory."""
        stale = [ep for ep in self._keys if ep < min_epoch]
        for ep in stale:
            del self._keys[ep]
        return len(stale)

    def export_verifier_window(
        self,
        center_epoch: int,
        back: int = 1,
        forward: int = 1,
    ) -> "VerifierKeyWindow":
        """Export only [center_epoch - back, center_epoch + forward] for stateless verifiers."""
        lo = max(self.base_epoch if self.mode == "ratchet" else 0, center_epoch - back)
        hi = center_epoch + forward
        window = VerifierKeyWindow()
        for ep in range(lo, hi + 1):
            try:
                window.put_key(ep, self.key_for_epoch(ep))
            except KeyError:
                continue
        return window


class VerifierKeyWindow:
    """Stateless verifier key store holding only currently permitted epoch keys."""

    def __init__(self) -> None:
        self._epoch_keys: dict[int, bytes] = {}

    def put_key(self, epoch_id: int, key_bytes: bytes) -> None:
        if len(key_bytes) != 32:
            raise ValueError("epoch key must be 32 bytes")
        self._epoch_keys[epoch_id] = key_bytes

    def get_key(self, epoch_id: int) -> bytes | None:
        return self._epoch_keys.get(epoch_id)

    def gc_before(self, min_epoch: int) -> int:
        stale = [ep for ep in self._epoch_keys if ep < min_epoch]
        for ep in stale:
            del self._epoch_keys[ep]
        return len(stale)

    @property
    def active_epochs(self) -> tuple[int, ...]:
        return tuple(sorted(self._epoch_keys))


@dataclass(frozen=True)
class CapabilityToken:
    """Canonical HMAC-authenticated stateless capability token."""

    version: int
    epoch_id: int
    token_id: str
    subject_id: str
    scopes: tuple[str, ...]
    issued_at_s: int
    expires_at_s: int
    mac_hex: str

    def preimage(self) -> bytes:
        return _canonical_token_preimage(
            self.version,
            self.epoch_id,
            self.token_id,
            self.subject_id,
            self.scopes,
            self.issued_at_s,
            self.expires_at_s,
        )

    def encode(self) -> str:
        scopes_str = ",".join(self.scopes)
        return (
            f"capv{self.version}|{self.epoch_id}|{self.token_id}|"
            f"{self.subject_id}|{scopes_str}|{self.issued_at_s}|"
            f"{self.expires_at_s}|{self.mac_hex}"
        )

    @classmethod
    def decode(cls, encoded: str) -> "CapabilityToken":
        parts = encoded.split("|")
        if len(parts) != 8 or not parts[0].startswith("capv"):
            raise ValueError("malformed capability token framing")
        version = int(parts[0][4:])
        if version != TOKEN_VERSION:
            raise ValueError(f"unsupported token version {version}")
        epoch_id = int(parts[1])
        token_id = parts[2]
        subject_id = parts[3]
        scopes = tuple(sorted({s for s in parts[4].split(",") if s}))
        issued_at_s = int(parts[5])
        expires_at_s = int(parts[6])
        mac_hex = parts[7]
        if not HEX32_RE.match(mac_hex):
            raise ValueError("malformed mac_hex field")
        _canonical_token_preimage(
            version, epoch_id, token_id, subject_id, scopes, issued_at_s, expires_at_s
        )
        return cls(
            version=version,
            epoch_id=epoch_id,
            token_id=token_id,
            subject_id=subject_id,
            scopes=scopes,
            issued_at_s=issued_at_s,
            expires_at_s=expires_at_s,
            mac_hex=mac_hex,
        )


class CapabilityIssuer:
    """Issues stateless capability tokens bound to current wall-clock epochs."""

    def __init__(
        self,
        key_schedule: EpochKeySchedule,
        epoch_len_s: int = 300,
    ) -> None:
        if epoch_len_s <= 0:
            raise ValueError("epoch_len_s must be positive")
        self.key_schedule = key_schedule
        self.epoch_len_s = epoch_len_s

    def issue(
        self,
        token_id: str,
        subject_id: str,
        scopes: Iterable[str],
        issued_at_s: int,
        ttl_s: int,
    ) -> CapabilityToken:
        if ttl_s <= 0:
            raise ValueError("ttl_s must be positive")
        epoch_id = issued_at_s // self.epoch_len_s
        norm_scopes = tuple(sorted({s.strip() for s in scopes if s.strip()}))
        expires_at_s = issued_at_s + ttl_s
        preimage = _canonical_token_preimage(
            TOKEN_VERSION,
            epoch_id,
            token_id,
            subject_id,
            norm_scopes,
            issued_at_s,
            expires_at_s,
        )
        epoch_key = self.key_schedule.key_for_epoch(epoch_id)
        mac_hex = hmac.new(epoch_key, preimage, hashlib.sha256).hexdigest()[:32]
        return CapabilityToken(
            version=TOKEN_VERSION,
            epoch_id=epoch_id,
            token_id=token_id,
            subject_id=subject_id,
            scopes=norm_scopes,
            issued_at_s=issued_at_s,
            expires_at_s=expires_at_s,
            mac_hex=mac_hex,
        )


class DeltaBloomFilter:
    """Compact epoch-scoped Bloom revocation filter supporting associative deltas."""

    def __init__(
        self,
        epoch_id: int,
        num_bits: int,
        num_hashes: int,
        bits: bytearray | None = None,
        inserted_count: int = 0,
    ) -> None:
        if epoch_id < 0:
            raise ValueError("epoch_id must be non-negative")
        if num_bits <= 0 or num_bits % 8 != 0:
            raise ValueError("num_bits must be a positive multiple of 8")
        if num_hashes <= 0:
            raise ValueError("num_hashes must be positive")
        byte_len = num_bits // 8
        if bits is None:
            self.bits = bytearray(byte_len)
        else:
            if len(bits) != byte_len:
                raise ValueError(f"expected {byte_len} bytes, got {len(bits)}")
            self.bits = bytearray(bits)
        self.epoch_id = epoch_id
        self.num_bits = num_bits
        self.num_hashes = num_hashes
        self.inserted_count = inserted_count

    @classmethod
    def for_capacity(
        cls,
        epoch_id: int,
        expected_revocations: int,
        target_fp: float = 0.005,
    ) -> "DeltaBloomFilter":
        if expected_revocations <= 0:
            raise ValueError("expected_revocations must be positive")
        if not (0.0 < target_fp < 1.0):
            raise ValueError("target_fp must lie strictly in (0, 1)")
        ln2_sq = math.log(2.0) ** 2
        m_raw = max(64, math.ceil(-(expected_revocations * math.log(target_fp)) / ln2_sq))
        num_bits = ((m_raw + 7) // 8) * 8
        num_hashes = max(1, round((num_bits / expected_revocations) * math.log(2.0)))
        return cls(epoch_id=epoch_id, num_bits=num_bits, num_hashes=num_hashes)

    def _positions(self, token_id: str) -> list[int]:
        pre = b"OPA-CAP-BLOOM-V1|" + struct.pack(">Q", self.epoch_id) + b"|" + token_id.encode("ascii")
        digest = hashlib.sha256(pre).digest()
        h1, h2 = struct.unpack(">QQ", digest[:16])
        if h2 % self.num_bits == 0:
            h2 |= 1
        m = self.num_bits
        return [((h1 + i * h2 + i * i) % m) for i in range(self.num_hashes)]

    def add(self, token_id: str) -> None:
        if not HEX16_RE.match(token_id):
            raise ValueError(f"token_id must be 16 lowercase hex chars, got {token_id!r}")
        for pos in self._positions(token_id):
            self.bits[pos >> 3] |= 1 << (pos & 7)
        self.inserted_count += 1

    def contains(self, token_id: str) -> bool:
        for pos in self._positions(token_id):
            if not (self.bits[pos >> 3] & (1 << (pos & 7))):
                return False
        return True

    def merge(self, other: "DeltaBloomFilter") -> "DeltaBloomFilter":
        """Return associative, commutative union of two compatible epoch deltas."""
        if (self.epoch_id, self.num_bits, self.num_hashes) != (
            other.epoch_id,
            other.num_bits,
            other.num_hashes,
        ):
            raise ValueError("cannot merge incompatible DeltaBloomFilter parameters")
        merged = bytearray(a | b for a, b in zip(self.bits, other.bits))
        return DeltaBloomFilter(
            epoch_id=self.epoch_id,
            num_bits=self.num_bits,
            num_hashes=self.num_hashes,
            bits=merged,
            inserted_count=self.inserted_count + other.inserted_count,
        )

    def set_bits_count(self) -> int:
        return sum(b.bit_count() for b in self.bits)

    def estimated_unique_count(self) -> float:
        x = self.set_bits_count()
        if x >= self.num_bits:
            return float(self.num_bits)
        if x == 0:
            return 0.0
        return -(self.num_bits / self.num_hashes) * math.log(1.0 - (x / self.num_bits))

    def theoretical_fp_rate(self, item_count: int | None = None) -> float:
        n = self.inserted_count if item_count is None else item_count
        if n <= 0:
            return 0.0
        return (1.0 - math.exp(-(self.num_hashes * n) / self.num_bits)) ** self.num_hashes

    def to_bytes(self) -> bytes:
        header = struct.pack(
            ">4sQIII",
            HEADER_MAGIC,
            self.epoch_id,
            self.num_bits,
            self.num_hashes,
            self.inserted_count,
        )
        return header + bytes(self.bits)

    @classmethod
    def from_bytes(cls, payload: bytes) -> "DeltaBloomFilter":
        hdr_size = struct.calcsize(">4sQIII")
        if len(payload) < hdr_size:
            raise ValueError("truncated DeltaBloomFilter payload")
        magic, epoch_id, num_bits, num_hashes, inserted_count = struct.unpack(
            ">4sQIII", payload[:hdr_size]
        )
        if magic != HEADER_MAGIC:
            raise ValueError("invalid DeltaBloomFilter magic header")
        bits_payload = payload[hdr_size:]
        if len(bits_payload) != num_bits // 8:
            raise ValueError("DeltaBloomFilter byte length mismatch")
        return cls(
            epoch_id=epoch_id,
            num_bits=num_bits,
            num_hashes=num_hashes,
            bits=bytearray(bits_payload),
            inserted_count=inserted_count,
        )


class RevocationWindowStore:
    """Epoch-indexed revocation delta manager with bounded-memory GC."""

    def __init__(self) -> None:
        self._filters: dict[int, DeltaBloomFilter] = {}

    def ingest_delta(self, delta: DeltaBloomFilter) -> None:
        existing = self._filters.get(delta.epoch_id)
        if existing is None:
            self._filters[delta.epoch_id] = DeltaBloomFilter(
                epoch_id=delta.epoch_id,
                num_bits=delta.num_bits,
                num_hashes=delta.num_hashes,
                bits=bytearray(delta.bits),
                inserted_count=delta.inserted_count,
            )
        else:
            self._filters[delta.epoch_id] = existing.merge(delta)

    def is_revoked(self, epoch_id: int, token_id: str) -> bool:
        flt = self._filters.get(epoch_id)
        if flt is None:
            return False
        return flt.contains(token_id)

    def gc_expired(self, current_epoch: int, max_retained_back: int = 1) -> int:
        min_keep = current_epoch - max_retained_back
        stale = [ep for ep in self._filters if ep < min_keep]
        for ep in stale:
            del self._filters[ep]
        return len(stale)

    def total_bytes(self) -> int:
        return sum(len(f.bits) for f in self._filters.values())

    @property
    def retained_epochs(self) -> tuple[int, ...]:
        return tuple(sorted(self._filters))


@dataclass(frozen=True)
class VerificationResult:
    ok: bool
    reason: str
    epoch_relation: str


class EpochCapabilityVerifier:
    """Stateless verifier with epoch windowing, skew grace, and Bloom revocation."""

    def __init__(
        self,
        key_window: VerifierKeyWindow,
        revocation_store: RevocationWindowStore,
        epoch_len_s: int = 300,
        skew_grace_s: int = 15,
    ) -> None:
        if epoch_len_s <= 0:
            raise ValueError("epoch_len_s must be positive")
        if skew_grace_s < 0 or skew_grace_s >= (epoch_len_s // 2):
            raise ValueError(
                "skew_grace_s must satisfy 0 <= skew_grace_s < epoch_len_s // 2 to keep adjacent grace windows disjoint"
            )
        self.key_window = key_window
        self.revocation_store = revocation_store
        self.epoch_len_s = epoch_len_s
        self.skew_grace_s = skew_grace_s

    def classify_epoch(self, token_epoch: int, now_s: int) -> tuple[bool, str]:
        cur_epoch = now_s // self.epoch_len_s
        offset = now_s % self.epoch_len_s
        if token_epoch == cur_epoch:
            return True, "current"
        if token_epoch == cur_epoch - 1:
            if offset <= self.skew_grace_s:
                return True, "prev_grace"
            return False, "epoch_outside_grace"
        if token_epoch == cur_epoch + 1:
            if (self.epoch_len_s - offset) <= self.skew_grace_s:
                return True, "next_grace"
            return False, "epoch_outside_grace"
        return False, "epoch_outside_grace"

    def verify(
        self,
        token: CapabilityToken | str,
        now_s: int,
        required_scope: str,
    ) -> VerificationResult:
        if isinstance(token, str):
            try:
                tok = CapabilityToken.decode(token)
            except ValueError:
                return VerificationResult(False, "malformed_token", "invalid")
        else:
            tok = token

        allowed_epoch, relation = self.classify_epoch(tok.epoch_id, now_s)
        if not allowed_epoch:
            return VerificationResult(False, "epoch_outside_grace", relation)

        if tok.issued_at_s // self.epoch_len_s != tok.epoch_id:
            return VerificationResult(False, "epoch_mismatch", relation)

        if (now_s + self.skew_grace_s) < tok.issued_at_s:
            return VerificationResult(False, "not_yet_valid", relation)
        if (now_s - self.skew_grace_s) > tok.expires_at_s:
            return VerificationResult(False, "expired", relation)

        if required_scope not in tok.scopes:
            return VerificationResult(False, "missing_scope", relation)

        epoch_key = self.key_window.get_key(tok.epoch_id)
        if epoch_key is None:
            return VerificationResult(False, "missing_epoch_key", relation)

        expected_mac = hmac.new(epoch_key, tok.preimage(), hashlib.sha256).hexdigest()[:32]
        if not hmac.compare_digest(expected_mac, tok.mac_hex):
            return VerificationResult(False, "invalid_mac", relation)

        if self.revocation_store.is_revoked(tok.epoch_id, tok.token_id):
            return VerificationResult(False, "revoked_in_bloom", relation)

        return VerificationResult(True, "ok", relation)
