# Copyright 2027 Open Prior Art Contributors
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
"""Reference multi-tenant SimHash embedding cache with monotonic model-version epochs."""
from __future__ import annotations

from collections import OrderedDict, defaultdict
from dataclasses import dataclass, field
import hashlib
import math
import random
import re
import unicodedata
from typing import Callable, Optional

_CTRL_RE = re.compile(r"[\x00-\x1f\x7f]")
_PUNCT_RE = re.compile(r"[^a-z0-9'\s]+")
_WS_RE = re.compile(r"\s+")
_QUOTE_MAP = str.maketrans({
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u2010": " ",
    "\u2011": " ",
    "\u2012": " ",
    "\u2013": " ",
    "\u2014": " ",
    "\u2015": " ",
    "\u2212": " ",
    "-": " ",
    "_": " ",
})


@dataclass(frozen=True)
class CacheConfig:
    """Operating bounds for the epoch-pinned multi-tenant SimHash embedding cache."""

    dim: int = 256
    num_bands: int = 8
    max_hamming_dist: int = 10
    max_cosine_error: float = 0.14
    min_feature_cosine: float = 0.72
    max_entries_per_tenant: int = 256
    max_total_entries: int = 768
    lipschitz_init: float = 1.05
    safety_margin: float = 1.12
    audit_rate: float = 0.05
    seed: int = 20270102
    encode_latency_ms: float = 12.0
    exact_hit_latency_ms: float = 0.08
    semantic_hit_latency_ms: float = 0.25

    def __post_init__(self) -> None:
        if self.dim < 16:
            raise ValueError("dim must be >= 16")
        if self.num_bands not in (2, 4, 8, 16) or 64 % self.num_bands != 0:
            raise ValueError("num_bands must be one of (2, 4, 8, 16) dividing 64")
        if not (0 <= self.max_hamming_dist <= 64):
            raise ValueError("max_hamming_dist must be in [0, 64]")
        if not (0.0 < self.max_cosine_error < 1.0):
            raise ValueError("max_cosine_error must be in (0, 1)")
        if not (0.0 < self.min_feature_cosine <= 1.0):
            raise ValueError("min_feature_cosine must be in (0, 1]")
        if self.max_entries_per_tenant < 1:
            raise ValueError("max_entries_per_tenant must be >= 1")
        if self.max_total_entries < self.max_entries_per_tenant:
            raise ValueError("max_total_entries must be >= max_entries_per_tenant")
        if self.lipschitz_init <= 0.0:
            raise ValueError("lipschitz_init must be > 0")
        if self.safety_margin < 1.0:
            raise ValueError("safety_margin must be >= 1.0")
        if not (0.0 <= self.audit_rate <= 1.0):
            raise ValueError("audit_rate must be in [0, 1]")
        if self.encode_latency_ms <= 0.0:
            raise ValueError("encode_latency_ms must be > 0")


def canonicalize_text(text: str) -> str:
    """Normalize Unicode, strip zero-width/control chars, fold quotes/dashes, collapse spaces."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    norm = unicodedata.normalize("NFKC", text)
    cleaned_chars: list[str] = []
    for ch in norm:
        cat = unicodedata.category(ch)
        if cat == "Cf":
            continue
        if cat == "Cc":
            cleaned_chars.append(" ")
        else:
            cleaned_chars.append(ch)
    folded = "".join(cleaned_chars).translate(_QUOTE_MAP).lower()
    folded = _CTRL_RE.sub(" ", folded)
    folded = _PUNCT_RE.sub(" ", folded)
    # Strip stray leading/trailing apostrophes on tokens while preserving contractions.
    tokens = [tok.strip("'") for tok in _WS_RE.sub(" ", folded).strip().split()]
    return " ".join(tok for tok in tokens if tok)


def extract_feature_vector(canonical: str) -> dict[str, float]:
    """Build deterministic L2-normalized sparse feature map (unigrams, bigrams, 4-char shingles)."""
    if not canonical:
        return {"u:__empty__": 1.0}
    tokens = canonical.split()
    weights: dict[str, float] = defaultdict(float)
    for tok in tokens:
        weights[f"u:{tok}"] += 1.0
        padded = f" {tok} "
        if len(padded) >= 4:
            for idx in range(len(padded) - 3):
                weights[f"c:{padded[idx : idx + 4]}"] += 0.45
        else:
            weights[f"c:{padded}"] += 0.45
    for idx in range(len(tokens) - 1):
        weights[f"b:{tokens[idx]} {tokens[idx + 1]}"] += 1.25
    norm_sq = sum(val * val for val in weights.values())
    if norm_sq <= 0.0:
        return {"u:__empty__": 1.0}
    inv_norm = 1.0 / math.sqrt(norm_sq)
    return {k: v * inv_norm for k, v in weights.items()}


def sparse_cosine(vec_a: dict[str, float], vec_b: dict[str, float]) -> float:
    """Compute exact cosine similarity between two L2-normalized sparse feature vectors."""
    if len(vec_a) > len(vec_b):
        vec_a, vec_b = vec_b, vec_a
    dot = 0.0
    for key, val in vec_a.items():
        other = vec_b.get(key)
        if other is not None:
            dot += val * other
    if dot < -1.0:
        return -1.0
    if dot > 1.0:
        return 1.0
    return dot


def dense_cosine(vec_a: tuple[float, ...], vec_b: tuple[float, ...]) -> float:
    """Compute exact cosine similarity between two unit-L2 dense vectors."""
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    if dot < -1.0:
        return -1.0
    if dot > 1.0:
        return 1.0
    return dot


def compute_simhash64(features: dict[str, float]) -> int:
    """Compute deterministic 64-bit weighted SimHash using domain-separated BLAKE2b."""
    accum = [0.0] * 64
    for feat, weight in sorted(features.items()):
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8, person=b"opa-simh").digest()
        bits = int.from_bytes(digest, "big")
        for pos in range(64):
            if (bits >> pos) & 1:
                accum[pos] += weight
            else:
                accum[pos] -= weight
    sig = 0
    for pos in range(64):
        if accum[pos] >= 0.0:
            sig |= 1 << pos
    return sig


def hamming_distance(sig_a: int, sig_b: int) -> int:
    """Return Hamming distance between two 64-bit SimHash integers."""
    return (sig_a ^ sig_b).bit_count()


def simhash_bands(sig: int, num_bands: int) -> tuple[tuple[int, int], ...]:
    """Slice a 64-bit SimHash signature into deterministic (band_index, band_value) keys."""
    width = 64 // num_bands
    mask = (1 << width) - 1
    return tuple((idx, (sig >> (idx * width)) & mask) for idx in range(num_bands))


def namespace_digest(tenant_id: str, model_id: str, model_epoch: int) -> str:
    """Domain-separated namespace tag preventing cross-tenant or cross-epoch key collision."""
    payload = f"{tenant_id}\0{model_id}\0{model_epoch}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def canonical_digest(canonical: str) -> str:
    """SHA-256 hex digest of canonicalized query text."""
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:32]


class SyntheticDenseEncoder:
    """Deterministic unit-L2 embedding encoder keyed strictly by (model_id, model_epoch).

    Within one epoch, dense embeddings track sparse lexical/character geometry with bounded
    smooth nonlinearity; advancing model_epoch rotates the projection basis orthogonally so
    vectors from an obsolete epoch become near-orthogonal to current-epoch vectors.
    """

    def __init__(self, dim: int = 256, nonlinearity: float = 0.04) -> None:
        if dim < 16:
            raise ValueError("dim must be >= 16")
        self.dim = dim
        self.nonlinearity = nonlinearity
        self._basis_cache: dict[tuple[str, int, str], tuple[float, ...]] = {}
        self.call_count = 0

    def _feature_basis(self, model_id: str, model_epoch: int, feature: str) -> tuple[float, ...]:
        key = (model_id, model_epoch, feature)
        cached = self._basis_cache.get(key)
        if cached is not None:
            return cached
        person = f"ep{model_epoch:06d}".encode("ascii")[:16]
        seed_msg = f"{model_id}\0{model_epoch}\0{feature}".encode("utf-8")
        needed = self.dim * 2
        buf = bytearray()
        counter = 0
        while len(buf) < needed:
            blk = hashlib.blake2b(
                seed_msg + counter.to_bytes(2, "big"),
                digest_size=64,
                person=person,
            ).digest()
            buf.extend(blk)
            counter += 1
        scale = 1.0 / math.sqrt(self.dim)
        # Difference of two independent byte draws yields symmetric zero-mean projection weights.
        vec = tuple(((buf[2 * i] - buf[2 * i + 1]) / 104.0) * scale for i in range(self.dim))
        self._basis_cache[key] = vec
        return vec

    def encode(self, canonical: str, model_id: str, model_epoch: int, count_call: bool = True) -> tuple[float, ...]:
        if count_call:
            self.call_count += 1
        feats = extract_feature_vector(canonical)
        acc = [0.0] * self.dim
        for feat, weight in feats.items():
            basis = self._feature_basis(model_id, model_epoch, feat)
            for idx in range(self.dim):
                acc[idx] += weight * basis[idx]
        if self.nonlinearity > 0.0:
            nl = self.nonlinearity
            for idx in range(self.dim):
                acc[idx] += nl * math.tanh(4.0 * acc[idx])
        norm = math.sqrt(sum(v * v for v in acc))
        if norm <= 1e-12:
            out = [0.0] * self.dim
            out[0] = 1.0
            return tuple(out)
        inv = 1.0 / norm
        return tuple(v * inv for v in acc)


@dataclass
class EpochState:
    """Monotonic model-version epoch record for a single tenant."""

    active_epoch: int
    model_id: str
    activated_at_s: float
    grace_window_s: float = 0.0
    prev_epoch: Optional[int] = None
    prev_model_id: Optional[str] = None


class EpochRegistry:
    """Per-tenant monotonic epoch registry enforcing immediate or grace-bounded invalidation."""

    def __init__(self, default_model_id: str = "embed-v1") -> None:
        if not default_model_id:
            raise ValueError("default_model_id must be non-empty")
        self.default_model_id = default_model_id
        self._states: dict[str, EpochState] = {}

    def get_or_init(self, tenant_id: str, now_s: float = 0.0) -> EpochState:
        if not tenant_id:
            raise ValueError("tenant_id must be non-empty")
        st = self._states.get(tenant_id)
        if st is None:
            st = EpochState(active_epoch=1, model_id=self.default_model_id, activated_at_s=now_s)
            self._states[tenant_id] = st
        return st

    def advance_epoch(
        self,
        tenant_id: str,
        new_model_id: str,
        now_s: float,
        grace_window_s: float = 0.0,
    ) -> EpochState:
        if not tenant_id or not new_model_id:
            raise ValueError("tenant_id and new_model_id must be non-empty")
        if grace_window_s < 0.0:
            raise ValueError("grace_window_s must be >= 0.0")
        st = self.get_or_init(tenant_id, now_s=now_s)
        updated = EpochState(
            active_epoch=st.active_epoch + 1,
            model_id=new_model_id,
            activated_at_s=now_s,
            grace_window_s=grace_window_s,
            prev_epoch=st.active_epoch,
            prev_model_id=st.model_id,
        )
        self._states[tenant_id] = updated
        return updated

    def valid_epochs(self, tenant_id: str, now_s: float) -> list[tuple[int, str]]:
        st = self.get_or_init(tenant_id, now_s=now_s)
        valid = [(st.active_epoch, st.model_id)]
        if (
            st.prev_epoch is not None
            and st.prev_model_id is not None
            and st.grace_window_s > 0.0
            and now_s < st.activated_at_s + st.grace_window_s
        ):
            valid.append((st.prev_epoch, st.prev_model_id))
        return valid

    def resolve_target(
        self,
        tenant_id: str,
        now_s: float,
        requested_epoch: Optional[int] = None,
    ) -> tuple[int, str, bool]:
        st = self.get_or_init(tenant_id, now_s=now_s)
        if (
            requested_epoch is not None
            and st.prev_epoch == requested_epoch
            and st.prev_model_id is not None
            and st.grace_window_s > 0.0
            and now_s < st.activated_at_s + st.grace_window_s
        ):
            return st.prev_epoch, st.prev_model_id, True
        return st.active_epoch, st.model_id, False


@dataclass
class TenantBucketEntry:
    """Stored embedding record bound strictly to one tenant and model-version epoch."""

    entry_key: str
    ns_tag: str
    tenant_id: str
    model_id: str
    model_epoch: int
    canonical_hash: str
    simhash: int
    features: dict[str, float]
    embedding: tuple[float, ...]
    created_at_s: float
    last_access_s: float
    bands: tuple[tuple[int, int], ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class CacheLookupResult:
    """Outcome of a single cache lookup with provenance and hit classification."""

    embedding: tuple[float, ...]
    hit_kind: str  # "exact", "semantic", or "miss"
    served_tenant_id: str
    served_model_id: str
    served_epoch: int
    feature_cosine: float
    hamming_dist: int
    grace_hit: bool = False
    effective_tau_feat: float = 0.0


class EpochSimHashEmbeddingCache:
    """Tenant-isolated, epoch-prefixed SimHash embedding cache with online Lipschitz calibration."""

    def __init__(self, config: CacheConfig, registry: EpochRegistry) -> None:
        self.config = config
        self.registry = registry
        self._tenant_lru: dict[str, OrderedDict[str, TenantBucketEntry]] = {}
        self._exact_index: dict[tuple[str, str], str] = {}
        self._band_index: dict[tuple[str, int, int], set[str]] = defaultdict(set)
        self._entries: dict[str, TenantBucketEntry] = {}
        self._lipschitz_est: dict[str, float] = {}
        self._audit_rng = random.Random(config.seed + 991)
        self.stale_sweeps_evicted = 0
        self.audit_checks = 0
        self.calibration_updates = 0

    def total_entries(self) -> int:
        return len(self._entries)

    def tenant_entry_count(self, tenant_id: str) -> int:
        lru = self._tenant_lru.get(tenant_id)
        return len(lru) if lru is not None else 0

    def lipschitz_estimate(self, tenant_id: str, model_id: str, model_epoch: int) -> float:
        ns = namespace_digest(tenant_id, model_id, model_epoch)
        return self._lipschitz_est.get(ns, self.config.lipschitz_init)

    def effective_feature_threshold(self, ns_tag: str) -> float:
        lip = self._lipschitz_est.get(ns_tag, self.config.lipschitz_init)
        bound = 1.0 - (self.config.max_cosine_error / (lip * lip))
        return min(1.0, max(self.config.min_feature_cosine, bound))

    def _remove_entry(self, entry_key: str) -> None:
        entry = self._entries.pop(entry_key, None)
        if entry is None:
            return
        self._exact_index.pop((entry.ns_tag, entry.canonical_hash), None)
        for b_idx, b_val in entry.bands:
            bkey = (entry.ns_tag, b_idx, b_val)
            bucket = self._band_index.get(bkey)
            if bucket is not None:
                bucket.discard(entry_key)
                if not bucket:
                    del self._band_index[bkey]
        lru = self._tenant_lru.get(entry.tenant_id)
        if lru is not None:
            lru.pop(entry_key, None)

    def _evict_for_insert(self, tenant_id: str) -> None:
        lru = self._tenant_lru.setdefault(tenant_id, OrderedDict())
        while len(lru) >= self.config.max_entries_per_tenant:
            oldest_key, _ = next(iter(lru.items()))
            self._remove_entry(oldest_key)
        while len(self._entries) >= self.config.max_total_entries:
            # Evict from the largest tenant pool first so a burst tenant cannot starve peers.
            largest_tenant = max(
                (tid for tid, od in self._tenant_lru.items() if od),
                key=lambda tid: (
                    len(self._tenant_lru[tid]),
                    -next(iter(self._tenant_lru[tid].values())).last_access_s,
                    tid,
                ),
            )
            victim_key, _ = next(iter(self._tenant_lru[largest_tenant].items()))
            self._remove_entry(victim_key)

    def _insert_entry(
        self,
        ns_tag: str,
        tenant_id: str,
        model_id: str,
        model_epoch: int,
        c_hash: str,
        sig: int,
        feats: dict[str, float],
        vec: tuple[float, ...],
        now_s: float,
    ) -> None:
        entry_key = f"{ns_tag}:{c_hash}"
        if entry_key in self._entries:
            self._entries[entry_key].last_access_s = now_s
            self._tenant_lru[tenant_id].move_to_end(entry_key)
            return
        self._evict_for_insert(tenant_id)
        bands = simhash_bands(sig, self.config.num_bands)
        entry = TenantBucketEntry(
            entry_key=entry_key,
            ns_tag=ns_tag,
            tenant_id=tenant_id,
            model_id=model_id,
            model_epoch=model_epoch,
            canonical_hash=c_hash,
            simhash=sig,
            features=feats,
            embedding=vec,
            created_at_s=now_s,
            last_access_s=now_s,
            bands=bands,
        )
        self._entries[entry_key] = entry
        self._exact_index[(ns_tag, c_hash)] = entry_key
        for b_idx, b_val in bands:
            self._band_index[(ns_tag, b_idx, b_val)].add(entry_key)
        lru = self._tenant_lru.setdefault(tenant_id, OrderedDict())
        lru[entry_key] = entry
        lru.move_to_end(entry_key)

    def _update_lipschitz(
        self,
        ns_tag: str,
        true_vec: tuple[float, ...],
        cand_vec: tuple[float, ...],
        feat_cos: float,
    ) -> None:
        feat_gap = 1.0 - feat_cos
        if feat_gap < 0.01:
            return
        actual_err = max(0.0, 1.0 - dense_cosine(true_vec, cand_vec))
        l_obs = math.sqrt(actual_err / feat_gap) * self.config.safety_margin
        cur = self._lipschitz_est.get(ns_tag, self.config.lipschitz_init)
        updated = min(4.0, max(cur, l_obs))
        if updated > cur + 1e-9:
            self._lipschitz_est[ns_tag] = updated
            self.calibration_updates += 1

    def observe_calibration(
        self,
        tenant_id: str,
        model_id: str,
        model_epoch: int,
        true_vec: tuple[float, ...],
        cand_vec: tuple[float, ...],
        feat_cos: float,
    ) -> float:
        """Directly feed an out-of-band dense-vs-feature error sample for Lipschitz tightening."""
        ns_tag = namespace_digest(tenant_id, model_id, model_epoch)
        self._update_lipschitz(ns_tag, true_vec, cand_vec, feat_cos)
        return self._lipschitz_est.get(ns_tag, self.config.lipschitz_init)

    def query(
        self,
        tenant_id: str,
        text: str,
        now_s: float,
        encoder_fn: Callable[[str, str, int], tuple[float, ...]],
        requested_epoch: Optional[int] = None,
    ) -> CacheLookupResult:
        epoch, model_id, grace_hit = self.registry.resolve_target(tenant_id, now_s, requested_epoch)
        ns_tag = namespace_digest(tenant_id, model_id, epoch)
        canonical = canonicalize_text(text)
        c_hash = canonical_digest(canonical)
        tau_feat = self.effective_feature_threshold(ns_tag)

        # Tier-1: O(1) exact canonical hit within (tenant, model, epoch) namespace.
        exact_key = self._exact_index.get((ns_tag, c_hash))
        if exact_key is not None:
            entry = self._entries[exact_key]
            entry.last_access_s = now_s
            self._tenant_lru[tenant_id].move_to_end(exact_key)
            return CacheLookupResult(
                embedding=entry.embedding,
                hit_kind="exact",
                served_tenant_id=entry.tenant_id,
                served_model_id=entry.model_id,
                served_epoch=entry.model_epoch,
                feature_cosine=1.0,
                hamming_dist=0,
                grace_hit=grace_hit,
                effective_tau_feat=tau_feat,
            )

        # Tier-2: Banded 64-bit SimHash locality lookup + verified feature-cosine gate.
        feats = extract_feature_vector(canonical)
        sig = compute_simhash64(feats)
        bands = simhash_bands(sig, self.config.num_bands)

        cand_keys: set[str] = set()
        for b_idx, b_val in bands:
            bucket = self._band_index.get((ns_tag, b_idx, b_val))
            if bucket:
                cand_keys.update(bucket)

        best_entry: Optional[TenantBucketEntry] = None
        best_feat_cos = -1.0
        best_hdist = 65
        near_miss_entry: Optional[TenantBucketEntry] = None
        near_miss_feat_cos = -1.0

        for ck in sorted(cand_keys):
            cand = self._entries[ck]
            hdist = hamming_distance(sig, cand.simhash)
            if hdist > self.config.max_hamming_dist:
                continue
            fcos = sparse_cosine(feats, cand.features)
            if fcos > near_miss_feat_cos:
                near_miss_feat_cos = fcos
                near_miss_entry = cand
            if fcos >= tau_feat and (
                fcos > best_feat_cos or (fcos == best_feat_cos and hdist < best_hdist)
            ):
                best_feat_cos = fcos
                best_hdist = hdist
                best_entry = cand

        if best_entry is not None:
            best_entry.last_access_s = now_s
            self._tenant_lru[tenant_id].move_to_end(best_entry.entry_key)
            # Sampled shadow audit tightens Lipschitz constant if empirical drift grows.
            if self.config.audit_rate > 0.0 and self._audit_rng.random() < self.config.audit_rate:
                self.audit_checks += 1
                true_vec = encoder_fn(canonical, model_id, epoch)
                self._update_lipschitz(ns_tag, true_vec, best_entry.embedding, best_feat_cos)
                self._insert_entry(ns_tag, tenant_id, model_id, epoch, c_hash, sig, feats, true_vec, now_s)
                if 1.0 - dense_cosine(true_vec, best_entry.embedding) > self.config.max_cosine_error:
                    return CacheLookupResult(
                        embedding=true_vec,
                        hit_kind="miss",
                        served_tenant_id=tenant_id,
                        served_model_id=model_id,
                        served_epoch=epoch,
                        feature_cosine=1.0,
                        hamming_dist=0,
                        grace_hit=grace_hit,
                        effective_tau_feat=self.effective_feature_threshold(ns_tag),
                    )
            return CacheLookupResult(
                embedding=best_entry.embedding,
                hit_kind="semantic",
                served_tenant_id=best_entry.tenant_id,
                served_model_id=best_entry.model_id,
                served_epoch=best_entry.model_epoch,
                feature_cosine=best_feat_cos,
                hamming_dist=best_hdist,
                grace_hit=grace_hit,
                effective_tau_feat=tau_feat,
            )

        # Cache miss: compute authoritative vector and calibrate against nearest bucket candidate.
        vec = encoder_fn(canonical, model_id, epoch)
        if near_miss_entry is not None:
            self._update_lipschitz(ns_tag, vec, near_miss_entry.embedding, near_miss_feat_cos)
        self._insert_entry(ns_tag, tenant_id, model_id, epoch, c_hash, sig, feats, vec, now_s)
        return CacheLookupResult(
            embedding=vec,
            hit_kind="miss",
            served_tenant_id=tenant_id,
            served_model_id=model_id,
            served_epoch=epoch,
            feature_cosine=1.0,
            hamming_dist=0,
            grace_hit=grace_hit,
            effective_tau_feat=tau_feat,
        )

    def sweep_stale_epochs(self, now_s: float) -> int:
        """Evict all entries whose (tenant_id, model_epoch) is outside valid epoch windows."""
        valid_cache: dict[str, set[tuple[int, str]]] = {}
        stale_keys: list[str] = []
        for entry_key, entry in self._entries.items():
            allowed = valid_cache.get(entry.tenant_id)
            if allowed is None:
                allowed = set(self.registry.valid_epochs(entry.tenant_id, now_s))
                valid_cache[entry.tenant_id] = allowed
            if (entry.model_epoch, entry.model_id) not in allowed:
                stale_keys.append(entry_key)
        for key in stale_keys:
            self._remove_entry(key)
        self.stale_sweeps_evicted += len(stale_keys)
        return len(stale_keys)


class ExactLRUCache:
    """Baseline raw-string LRU cache (optionally tenant/epoch-scoped, no canonicalization or LSH)."""

    def __init__(self, capacity: int, scoped: bool = False) -> None:
        self.capacity = capacity
        self.scoped = scoped
        self._store: OrderedDict[object, tuple[tuple[float, ...], str, str, int]] = OrderedDict()

    def query(
        self,
        tenant_id: str,
        text: str,
        model_id: str,
        model_epoch: int,
        encoder_fn: Callable[[str, str, int], tuple[float, ...]],
    ) -> CacheLookupResult:
        key: object = (tenant_id, model_id, model_epoch, text) if self.scoped else text
        hit = self._store.get(key)
        if hit is not None:
            self._store.move_to_end(key)
            vec, s_tenant, s_model, s_epoch = hit
            return CacheLookupResult(vec, "exact", s_tenant, s_model, s_epoch, 1.0, 0)
        canonical = canonicalize_text(text)
        vec = encoder_fn(canonical, model_id, model_epoch)
        if len(self._store) >= self.capacity:
            self._store.popitem(last=False)
        self._store[key] = (vec, tenant_id, model_id, model_epoch)
        return CacheLookupResult(vec, "miss", tenant_id, model_id, model_epoch, 1.0, 0)


class NaiveLSHCache:
    """Baseline shared un-prefixed SimHash cache lacking epoch isolation or cosine verification."""

    def __init__(self, capacity: int, num_bands: int = 8, max_hamming_dist: int = 16) -> None:
        self.capacity = capacity
        self.num_bands = num_bands
        self.max_hamming_dist = max_hamming_dist
        self._order: OrderedDict[int, tuple[int, tuple[float, ...], str, str, int, dict[str, float]]] = OrderedDict()
        self._bands: dict[tuple[int, int], set[int]] = defaultdict(set)
        self._next_id = 1

    def _evict_oldest(self) -> None:
        oid, (sig, *_rest) = self._order.popitem(last=False)
        for b_idx, b_val in simhash_bands(sig, self.num_bands):
            bset = self._bands.get((b_idx, b_val))
            if bset is not None:
                bset.discard(oid)
                if not bset:
                    del self._bands[(b_idx, b_val)]

    def query(
        self,
        tenant_id: str,
        text: str,
        model_id: str,
        model_epoch: int,
        encoder_fn: Callable[[str, str, int], tuple[float, ...]],
    ) -> CacheLookupResult:
        canonical = canonicalize_text(text)
        feats = extract_feature_vector(canonical)
        sig = compute_simhash64(feats)
        bands = simhash_bands(sig, self.num_bands)

        cands: set[int] = set()
        for b_idx, b_val in bands:
            bset = self._bands.get((b_idx, b_val))
            if bset:
                cands.update(bset)

        best_id: Optional[int] = None
        best_h = 65
        for oid in sorted(cands):
            c_sig, _c_vec, _c_t, _c_m, _c_e, _c_f = self._order[oid]
            hdist = hamming_distance(sig, c_sig)
            if hdist <= self.max_hamming_dist and hdist < best_h:
                best_h = hdist
                best_id = oid

        if best_id is not None:
            self._order.move_to_end(best_id)
            c_sig, c_vec, c_t, c_m, c_e, c_f = self._order[best_id]
            return CacheLookupResult(c_vec, "semantic", c_t, c_m, c_e, sparse_cosine(feats, c_f), best_h)

        vec = encoder_fn(canonical, model_id, model_epoch)
        if len(self._order) >= self.capacity:
            self._evict_oldest()
        oid = self._next_id
        self._next_id += 1
        self._order[oid] = (sig, vec, tenant_id, model_id, model_epoch, feats)
        for b_idx, b_val in bands:
            self._bands[(b_idx, b_val)].add(oid)
        return CacheLookupResult(vec, "miss", tenant_id, model_id, model_epoch, 1.0, 0)
