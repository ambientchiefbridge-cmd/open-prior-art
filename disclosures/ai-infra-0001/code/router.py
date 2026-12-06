# Copyright 2026 ambientchiefbridge-cmd
# Licensed under the Apache License, Version 2.0 (see repository LICENSE).
"""Capability-Pinned Deterministic Tool-Call Router with Speculative Prefetch & Merkle Receipts."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import hashlib
import json
from typing import Any, Callable


class EffectClass(str, Enum):
    PURE_LOCAL_READ = "pure_local_read"
    EXTERNAL_READ = "external_read"
    SIDE_EFFECT = "side_effect"


class PolicyViolationError(PermissionError):
    """Raised when a tool invocation exceeds its pinned capability or egress rules."""


@dataclass(frozen=True)
class CapabilityGrant:
    tool_name: str
    allowed_effects: frozenset[EffectClass]
    allowed_namespaces: frozenset[str]
    max_calls: int = 100
    allow_speculative_prefetch: bool = False

    def canonical_dict(self) -> dict[str, Any]:
        return {
            "tool_name": self.tool_name,
            "allowed_effects": sorted(e.value for e in self.allowed_effects),
            "allowed_namespaces": sorted(self.allowed_namespaces),
            "max_calls": self.max_calls,
            "allow_speculative_prefetch": self.allow_speculative_prefetch,
        }


@dataclass(frozen=True)
class ToolSpec:
    name: str
    effect_class: EffectClass
    handler: Callable[[dict[str, Any]], Any]
    estimated_cost: float = 1.0
    ttl_epochs: int = 1


@dataclass(frozen=True)
class ExecutionReceipt:
    index: int
    epoch_before: int
    epoch_after: int
    tool_name: str
    effect_class: str
    namespace: str
    args_sha256: str
    result_sha256: str
    policy_sha256: str
    served_from_prefetch: bool
    leaf_sha256: str


@dataclass
class PrefetchEntry:
    cache_key: str
    namespace: str
    created_epoch: int
    ttl_epochs: int
    value: Any
    result_sha256: str
    cost: float


def canonical_sha256(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def merkle_leaf_hash(payload: bytes) -> bytes:
    return hashlib.sha256(b"\x00" + payload).digest()


def merkle_node_hash(left: bytes, right: bytes) -> bytes:
    return hashlib.sha256(b"\x01" + left + right).digest()


class MerkleReceiptLog:
    """Append-only domain-separated binary Merkle tree over committed execution receipts."""

    def __init__(self) -> None:
        self._leaves: list[bytes] = []
        self._receipts: list[ExecutionReceipt] = []

    @property
    def receipts(self) -> tuple[ExecutionReceipt, ...]:
        return tuple(self._receipts)

    def append(self, receipt: ExecutionReceipt) -> bytes:
        leaf = bytes.fromhex(receipt.leaf_sha256)
        self._leaves.append(leaf)
        self._receipts.append(receipt)
        return self.root()

    def root(self) -> bytes:
        if not self._leaves:
            return hashlib.sha256(b"OPEN_PRIOR_ART_EMPTY_TREE_V1").digest()
        level = list(self._leaves)
        while len(level) > 1:
            nxt: list[bytes] = []
            for i in range(0, len(level), 2):
                left = level[i]
                right = level[i + 1] if i + 1 < len(level) else left
                nxt.append(merkle_node_hash(left, right))
            level = nxt
        return level[0]

    def inclusion_proof(self, index: int) -> list[tuple[str, str]]:
        if index < 0 or index >= len(self._leaves):
            raise IndexError(f"Receipt index out of range: {index}")
        proof: list[tuple[str, str]] = []
        idx = index
        level = list(self._leaves)
        while len(level) > 1:
            if idx % 2 == 0:
                sibling = level[idx + 1] if idx + 1 < len(level) else level[idx]
                proof.append(("R", sibling.hex()))
            else:
                sibling = level[idx - 1]
                proof.append(("L", sibling.hex()))
            nxt: list[bytes] = []
            for i in range(0, len(level), 2):
                left = level[i]
                right = level[i + 1] if i + 1 < len(level) else left
                nxt.append(merkle_node_hash(left, right))
            level = nxt
            idx //= 2
        return proof

    @staticmethod
    def verify_inclusion(leaf_hex: str, proof: list[tuple[str, str]], expected_root_hex: str) -> bool:
        cur = bytes.fromhex(leaf_hex)
        for side, sib_hex in proof:
            sib = bytes.fromhex(sib_hex)
            if side == "R":
                cur = merkle_node_hash(cur, sib)
            elif side == "L":
                cur = merkle_node_hash(sib, cur)
            else:
                return False
        return cur.hex() == expected_root_hex


@dataclass
class RouterMetrics:
    committed_calls: int = 0
    prefetch_attempts: int = 0
    prefetch_blocked_egress: int = 0
    prefetch_blocked_budget: int = 0
    prefetch_hits: int = 0
    prefetch_invalidations: int = 0
    prefetch_cost_spent: float = 0.0


class CapabilityPinnedRouter:
    """Deterministic router enforcing capability pinning, local-only prefetch, epoch barriers, and Merkle receipts."""

    def __init__(
        self,
        grants: list[CapabilityGrant],
        prefetch_budget: float = 10.0,
        max_prefetch_entries: int = 64,
    ) -> None:
        self._grants: dict[str, CapabilityGrant] = {g.tool_name: g for g in grants}
        self._policy_sha256 = canonical_sha256([g.canonical_dict() for g in sorted(grants, key=lambda x: x.tool_name)])
        self._tools: dict[str, ToolSpec] = {}
        self._call_counts: dict[str, int] = {}
        self._prefetch_cache: dict[str, PrefetchEntry] = {}
        self._prefetch_budget = float(prefetch_budget)
        self._max_prefetch_entries = int(max_prefetch_entries)
        self._epoch = 0
        self.log = MerkleReceiptLog()
        self.metrics = RouterMetrics()

    @property
    def epoch(self) -> int:
        return self._epoch

    @property
    def policy_sha256(self) -> str:
        return self._policy_sha256

    def register_tool(self, spec: ToolSpec) -> None:
        self._tools[spec.name] = spec

    def _validate_grant(self, spec: ToolSpec, namespace: str) -> CapabilityGrant:
        grant = self._grants.get(spec.name)
        if grant is None:
            raise PolicyViolationError(f"Tool '{spec.name}' has no pinned capability grant")
        if spec.effect_class not in grant.allowed_effects:
            raise PolicyViolationError(
                f"Tool '{spec.name}' effect '{spec.effect_class.value}' denied by pinned capability"
            )
        if not any(namespace == ns or namespace.startswith(ns.rstrip("/") + "/") for ns in grant.allowed_namespaces):
            raise PolicyViolationError(f"Namespace '{namespace}' outside pinned grant for '{spec.name}'")
        used = self._call_counts.get(spec.name, 0)
        if used >= grant.max_calls:
            raise PolicyViolationError(f"Tool '{spec.name}' exceeded max_calls ({grant.max_calls})")
        return grant

    def _cache_key(self, tool_name: str, namespace: str, args: dict[str, Any]) -> str:
        return canonical_sha256({
            "policy": self._policy_sha256,
            "tool": tool_name,
            "namespace": namespace,
            "args": args,
        })

    def _evict_expired(self) -> int:
        expired = [
            k for k, entry in self._prefetch_cache.items()
            if (self._epoch - entry.created_epoch) > entry.ttl_epochs
        ]
        for k in expired:
            del self._prefetch_cache[k]
        return len(expired)

    def _invalidate_namespace(self, namespace: str) -> int:
        prefix = namespace.rstrip("/")
        victims = [
            k for k, entry in self._prefetch_cache.items()
            if entry.namespace == namespace
            or entry.namespace.startswith(prefix + "/")
            or prefix.startswith(entry.namespace.rstrip("/") + "/")
        ]
        for k in victims:
            del self._prefetch_cache[k]
        self.metrics.prefetch_invalidations += len(victims)
        return len(victims)

    def speculative_prefetch(self, tool_name: str, namespace: str, args: dict[str, Any]) -> bool:
        """Issue a speculative prefetch strictly for PURE_LOCAL_READ tools within budget.

        Blocks EXTERNAL_READ and SIDE_EFFECT tools unconditionally to prevent
        issue-time intent leakage to external observers on abandoned branches.
        """
        self.metrics.prefetch_attempts += 1
        spec = self._tools.get(tool_name)
        if spec is None:
            raise KeyError(f"Unknown tool: {tool_name}")
        grant = self._validate_grant(spec, namespace)

        # Hard issue-time egress barrier: never speculate across external or mutating boundaries
        if spec.effect_class != EffectClass.PURE_LOCAL_READ or not grant.allow_speculative_prefetch:
            self.metrics.prefetch_blocked_egress += 1
            return False

        self._evict_expired()
        key = self._cache_key(tool_name, namespace, args)
        if key in self._prefetch_cache:
            return True

        if (self.metrics.prefetch_cost_spent + spec.estimated_cost) > self._prefetch_budget:
            self.metrics.prefetch_blocked_budget += 1
            return False

        if len(self._prefetch_cache) >= self._max_prefetch_entries:
            oldest_key = min(self._prefetch_cache, key=lambda k: self._prefetch_cache[k].created_epoch)
            del self._prefetch_cache[oldest_key]

        value = spec.handler(dict(args))
        entry = PrefetchEntry(
            cache_key=key,
            namespace=namespace,
            created_epoch=self._epoch,
            ttl_epochs=spec.ttl_epochs,
            value=value,
            result_sha256=canonical_sha256(value),
            cost=spec.estimated_cost,
        )
        self._prefetch_cache[key] = entry
        self.metrics.prefetch_cost_spent += spec.estimated_cost
        return True

    def execute_committed(self, tool_name: str, namespace: str, args: dict[str, Any]) -> tuple[Any, ExecutionReceipt]:
        """Commit a tool call, enforce epoch invalidation on side effects, and append a Merkle receipt."""
        spec = self._tools.get(tool_name)
        if spec is None:
            raise KeyError(f"Unknown tool: {tool_name}")
        self._validate_grant(spec, namespace)
        self._evict_expired()

        epoch_before = self._epoch
        key = self._cache_key(tool_name, namespace, args)
        served_from_prefetch = False

        if spec.effect_class == EffectClass.PURE_LOCAL_READ and key in self._prefetch_cache:
            entry = self._prefetch_cache.pop(key)
            value = entry.value
            res_sha = entry.result_sha256
            served_from_prefetch = True
            self.metrics.prefetch_hits += 1
        else:
            value = spec.handler(dict(args))
            res_sha = canonical_sha256(value)

        if spec.effect_class == EffectClass.SIDE_EFFECT:
            self._epoch += 1
            self._invalidate_namespace(namespace)

        epoch_after = self._epoch
        self._call_counts[tool_name] = self._call_counts.get(tool_name, 0) + 1
        self.metrics.committed_calls += 1

        args_sha = canonical_sha256(args)
        idx = len(self.log.receipts)
        leaf_payload = json.dumps(
            {
                "index": idx,
                "epoch_before": epoch_before,
                "epoch_after": epoch_after,
                "tool_name": tool_name,
                "effect_class": spec.effect_class.value,
                "namespace": namespace,
                "args_sha256": args_sha,
                "result_sha256": res_sha,
                "policy_sha256": self._policy_sha256,
                "served_from_prefetch": served_from_prefetch,
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        leaf_hex = merkle_leaf_hash(leaf_payload).hex()
        receipt = ExecutionReceipt(
            index=idx,
            epoch_before=epoch_before,
            epoch_after=epoch_after,
            tool_name=tool_name,
            effect_class=spec.effect_class.value,
            namespace=namespace,
            args_sha256=args_sha,
            result_sha256=res_sha,
            policy_sha256=self._policy_sha256,
            served_from_prefetch=served_from_prefetch,
            leaf_sha256=leaf_hex,
        )
        self.log.append(receipt)
        return value, receipt
