# Copyright 2026 Ambient Chief Bridge / Open Prior Art Archive
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Selective-disclosure redactable JSON document commitments using RFC 6901
canonical path-keyed salted Merkle leaves, typed container metadata anchors,
no-duplication odd-node promotion, and deduplicated multi-path proofs.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import hmac
import json
import math
import struct
from typing import Any, Sequence


TAG_NULL = 0x00
TAG_BOOL = 0x01
TAG_INT = 0x02
TAG_FLOAT = 0x03
TAG_STR = 0x04
TAG_OBJ_META = 0x05
TAG_ARR_META = 0x06

DOMAIN_SALT = b"OPA-JSON-SALT-V1|"
DOMAIN_LEAF = b"\x00JSON-LEAF-V1"
DOMAIN_NODE = b"\x01JSON-NODE-V1"
DOMAIN_ROOT = b"\x02JSON-ROOT-V1"


def escape_pointer_token(token: str) -> str:
    return token.replace("~", "~0").replace("/", "~1")


def unescape_pointer_token(token: str) -> str:
    return token.replace("~1", "/").replace("~0", "~")


def join_pointer(parent: str, token: str) -> str:
    return f"{parent}/{escape_pointer_token(token)}"


def split_pointer(pointer: str) -> list[str]:
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise ValueError(f"Invalid RFC 6901 JSON Pointer: {pointer!r}")
    return [unescape_pointer_token(tok) for tok in pointer[1:].split("/")]


def encode_value(value: Any) -> tuple[int, bytes]:
    if value is None:
        return TAG_NULL, b""
    if isinstance(value, bool):
        return TAG_BOOL, b"\x01" if value else b"\x00"
    if isinstance(value, int):
        return TAG_INT, str(value).encode("utf-8")
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"Non-finite float not permitted in canonical JSON: {value!r}")
        norm = 0.0 if value == 0.0 else value
        return TAG_FLOAT, struct.pack(">d", norm)
    if isinstance(value, str):
        return TAG_STR, value.encode("utf-8")
    raise TypeError(f"Unsupported scalar type: {type(value).__name__}")


def decode_value(type_tag: int, raw: bytes) -> Any:
    if type_tag == TAG_NULL:
        if raw != b"":
            raise ValueError("Invalid TAG_NULL payload")
        return None
    if type_tag == TAG_BOOL:
        if raw == b"\x01":
            return True
        if raw == b"\x00":
            return False
        raise ValueError("Invalid TAG_BOOL payload")
    if type_tag == TAG_INT:
        return int(raw.decode("utf-8"))
    if type_tag == TAG_FLOAT:
        if len(raw) != 8:
            raise ValueError("Invalid TAG_FLOAT byte length")
        val = struct.unpack(">d", raw)[0]
        if not math.isfinite(val):
            raise ValueError("Non-finite float in proof payload")
        return val
    if type_tag == TAG_STR:
        return raw.decode("utf-8")
    if type_tag in (TAG_OBJ_META, TAG_ARR_META):
        if len(raw) != 4:
            raise ValueError("Invalid container metadata payload length")
        return struct.unpack(">I", raw)[0]
    raise ValueError(f"Unknown type_tag: {type_tag}")


@dataclass(frozen=True)
class CanonicalLeaf:
    pointer: str
    type_tag: int
    value_bytes: bytes

    def decoded_value(self) -> Any:
        return decode_value(self.type_tag, self.value_bytes)


def canonicalize_json_leaves(doc: Any) -> list[CanonicalLeaf]:
    """Flatten JSON document into canonical sorted path-keyed leaves + container anchors."""
    leaves: list[CanonicalLeaf] = []

    def visit(node: Any, ptr: str) -> None:
        if isinstance(node, dict):
            leaves.append(CanonicalLeaf(ptr, TAG_OBJ_META, struct.pack(">I", len(node))))
            for key in sorted(node.keys()):
                if not isinstance(key, str):
                    raise TypeError("JSON object keys must be strings")
                visit(node[key], join_pointer(ptr, key))
        elif isinstance(node, list):
            leaves.append(CanonicalLeaf(ptr, TAG_ARR_META, struct.pack(">I", len(node))))
            for idx, item in enumerate(node):
                visit(item, join_pointer(ptr, str(idx)))
        else:
            tag, vbytes = encode_value(node)
            leaves.append(CanonicalLeaf(ptr, tag, vbytes))

    visit(doc, "")
    leaves.sort(key=lambda lf: (lf.pointer.encode("utf-8"), lf.type_tag))
    return leaves


def _derive_leaf_salt(doc_seed: bytes, index: int, pointer: str) -> bytes:
    msg = DOMAIN_SALT + struct.pack(">I", index) + pointer.encode("utf-8")
    return hmac.new(doc_seed, msg, hashlib.sha256).digest()[:16]


def hash_leaf(index: int, pointer: str, type_tag: int, value_bytes: bytes, salt: bytes) -> bytes:
    ptr_b = pointer.encode("utf-8")
    payload = (
        DOMAIN_LEAF
        + struct.pack(">II", index, len(ptr_b))
        + ptr_b
        + bytes([type_tag])
        + struct.pack(">I", len(value_bytes))
        + value_bytes
        + struct.pack(">I", len(salt))
        + salt
    )
    return hashlib.sha256(payload).digest()


def hash_node(left: bytes, right: bytes) -> bytes:
    return hashlib.sha256(DOMAIN_NODE + left + right).digest()


def hash_root(leaf_count: int, merkle_root: bytes) -> bytes:
    return hashlib.sha256(DOMAIN_ROOT + struct.pack(">I", leaf_count) + merkle_root).digest()


@dataclass(frozen=True)
class DisclosedLeaf:
    index: int
    pointer: str
    type_tag: int
    value_hex: str
    salt_hex: str


@dataclass(frozen=True)
class SelectiveDisclosureProof:
    leaf_count: int
    disclosed: tuple[DisclosedLeaf, ...]
    co_path_hashes: tuple[str, ...]

    def byte_size(self) -> int:
        payload = {
            "leaf_count": self.leaf_count,
            "disclosed": [
                {
                    "i": d.index,
                    "p": d.pointer,
                    "t": d.type_tag,
                    "v": d.value_hex,
                    "s": d.salt_hex,
                }
                for d in self.disclosed
            ],
            "co": list(self.co_path_hashes),
        }
        return len(json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))


class JSONMerkleCommitter:
    """Commits canonical JSON documents and emits minimal multi-path redaction proofs."""

    def __init__(self, doc: Any, doc_seed: bytes) -> None:
        if len(doc_seed) < 16:
            raise ValueError("doc_seed must be at least 16 bytes")
        self.leaves: list[CanonicalLeaf] = canonicalize_json_leaves(doc)
        self.salts: list[bytes] = [
            _derive_leaf_salt(doc_seed, idx, lf.pointer)
            for idx, lf in enumerate(self.leaves)
        ]
        self.ptr_to_idx: dict[str, int] = {lf.pointer: idx for idx, lf in enumerate(self.leaves)}
        self.levels: list[list[bytes]] = []
        self._build_tree()

    def _build_tree(self) -> None:
        lvl0 = [
            hash_leaf(idx, lf.pointer, lf.type_tag, lf.value_bytes, self.salts[idx])
            for idx, lf in enumerate(self.leaves)
        ]
        self.levels = [lvl0]
        cur = lvl0
        while len(cur) > 1:
            nxt: list[bytes] = []
            for p in range(0, len(cur), 2):
                if p + 1 == len(cur):
                    nxt.append(cur[p])  # Direct lone-node promotion prevents duplicate-tail second preimages
                else:
                    nxt.append(hash_node(cur[p], cur[p + 1]))
            self.levels.append(nxt)
            cur = nxt
        self.doc_root = hash_root(len(self.leaves), self.levels[-1][0])

    @property
    def doc_root_hex(self) -> str:
        return self.doc_root.hex()

    def prove_paths(self, pointers: Sequence[str], include_container_meta: bool = False) -> SelectiveDisclosureProof:
        if not pointers:
            raise ValueError("At least one JSON pointer must be disclosed")
        selected: set[int] = set()
        for ptr in pointers:
            if ptr not in self.ptr_to_idx:
                raise KeyError(f"Pointer not present in committed JSON document: {ptr!r}")
            selected.add(self.ptr_to_idx[ptr])
            if include_container_meta:
                parts = split_pointer(ptr)
                cur = ""
                if "" in self.ptr_to_idx and self.leaves[self.ptr_to_idx[""]].type_tag in (TAG_OBJ_META, TAG_ARR_META):
                    selected.add(self.ptr_to_idx[""])
                for tok in parts[:-1]:
                    cur = join_pointer(cur, tok)
                    if cur in self.ptr_to_idx and self.leaves[self.ptr_to_idx[cur]].type_tag in (TAG_OBJ_META, TAG_ARR_META):
                        selected.add(self.ptr_to_idx[cur])

        ordered_idx = sorted(selected)
        disclosed = tuple(
            DisclosedLeaf(
                index=idx,
                pointer=self.leaves[idx].pointer,
                type_tag=self.leaves[idx].type_tag,
                value_hex=self.leaves[idx].value_bytes.hex(),
                salt_hex=self.salts[idx].hex(),
            )
            for idx in ordered_idx
        )

        co_hashes: list[str] = []
        known = set(ordered_idx)
        for cur_lvl in self.levels[:-1]:
            nxt_known: set[int] = set()
            for p in range(0, len(cur_lvl), 2):
                if p + 1 == len(cur_lvl):
                    if p in known:
                        nxt_known.add(p // 2)
                else:
                    has_l = p in known
                    has_r = (p + 1) in known
                    if has_l and has_r:
                        nxt_known.add(p // 2)
                    elif has_l:
                        co_hashes.append(cur_lvl[p + 1].hex())
                        nxt_known.add(p // 2)
                    elif has_r:
                        co_hashes.append(cur_lvl[p].hex())
                        nxt_known.add(p // 2)
            known = nxt_known

        return SelectiveDisclosureProof(
            leaf_count=len(self.leaves),
            disclosed=disclosed,
            co_path_hashes=tuple(co_hashes),
        )

    def prove_paths_naive_per_leaf(self, pointers: Sequence[str]) -> list[SelectiveDisclosureProof]:
        """Baseline: independent single-path Merkle proofs without sibling deduplication."""
        return [self.prove_paths([ptr], include_container_meta=False) for ptr in pointers]


def _validate_structural_metadata(disclosed: Sequence[DisclosedLeaf]) -> bool:
    by_ptr: dict[str, DisclosedLeaf] = {}
    for d in disclosed:
        if d.pointer in by_ptr:
            return False
        by_ptr[d.pointer] = d
    for d in disclosed:
        parts = split_pointer(d.pointer)
        if not parts:
            continue
        parent_ptr = "" if len(parts) == 1 else "/" + "/".join(escape_pointer_token(t) for t in parts[:-1])
        parent_leaf = by_ptr.get(parent_ptr)
        if parent_leaf is not None:
            if parent_leaf.type_tag == TAG_ARR_META:
                try:
                    arr_len = decode_value(TAG_ARR_META, bytes.fromhex(parent_leaf.value_hex))
                    elem_idx = int(parts[-1])
                except ValueError:
                    return False
                if elem_idx < 0 or elem_idx >= arr_len or str(elem_idx) != parts[-1]:
                    return False
            elif parent_leaf.type_tag != TAG_OBJ_META:
                return False
    return True


def verify_proof(proof: SelectiveDisclosureProof, expected_doc_root_hex: str) -> tuple[bool, dict[str, Any]]:
    """Verify selective-disclosure multi-proof against committed root; return (ok, values)."""
    if proof.leaf_count <= 0 or not proof.disclosed:
        return False, {}

    try:
        expected_root = bytes.fromhex(expected_doc_root_hex)
        if len(expected_root) != 32:
            return False, {}
    except ValueError:
        return False, {}

    if not _validate_structural_metadata(proof.disclosed):
        return False, {}

    known_map: dict[int, bytes] = {}
    recovered: dict[str, Any] = {}
    prev_idx = -1
    for item in proof.disclosed:
        if item.index <= prev_idx or item.index >= proof.leaf_count:
            return False, {}
        prev_idx = item.index
        try:
            split_pointer(item.pointer)
            val_b = bytes.fromhex(item.value_hex)
            salt_b = bytes.fromhex(item.salt_hex)
            if len(salt_b) != 16:
                return False, {}
            decoded = decode_value(item.type_tag, val_b)
        except (ValueError, UnicodeDecodeError):
            return False, {}
        known_map[item.index] = hash_leaf(item.index, item.pointer, item.type_tag, val_b, salt_b)
        recovered[item.pointer] = decoded

    try:
        co_bytes = [bytes.fromhex(h) for h in proof.co_path_hashes]
        if any(len(h) != 32 for h in co_bytes):
            return False, {}
    except ValueError:
        return False, {}

    co_idx = 0
    level_len = proof.leaf_count
    while level_len > 1:
        groups = sorted({k // 2 for k in known_map})
        next_map: dict[int, bytes] = {}
        for grp in groups:
            p = 2 * grp
            if p + 1 == level_len:
                next_map[grp] = known_map[p]
            else:
                has_l = p in known_map
                has_r = (p + 1) in known_map
                if has_l and has_r:
                    left_h, right_h = known_map[p], known_map[p + 1]
                elif has_l:
                    if co_idx >= len(co_bytes):
                        return False, {}
                    left_h, right_h = known_map[p], co_bytes[co_idx]
                    co_idx += 1
                else:
                    if co_idx >= len(co_bytes):
                        return False, {}
                    left_h, right_h = co_bytes[co_idx], known_map[p + 1]
                    co_idx += 1
                next_map[grp] = hash_node(left_h, right_h)
        known_map = next_map
        level_len = (level_len + 1) // 2

    if co_idx != len(co_bytes) or 0 not in known_map:
        return False, {}

    cand_root = hash_root(proof.leaf_count, known_map[0])
    if not hmac.compare_digest(cand_root, expected_root):
        return False, {}
    return True, recovered
