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
"""Profile-guided budgeted e-graph rewrite scheduler for tensor and SQL IR fusion.

Provides:
1. Expr AST and exact deterministic evaluator across arithmetic/tensor kernels
   (matmul, relu, fma, fused_matmul_bias_relu, scale_add) and relational/SQL
   filter-project pipelines (scan, filter, and_pred, project, fused_filter_project).
2. Deterministic EGraph with smaller-ID canonical union-find, hash-consed ENode
   memoization, and worklist-driven congruence closure rebuild().
3. Positive-cost bottom-up fixed-point extractor with lexicographic tie-breaking.
4. ProfileGuidedScheduler tracking per-rule cost-drop-per-node utility and
   exponential backoff under strict global (max_enodes, max_rule_apps, max_iters)
   caps, plus a NaiveRoundRobinScheduler baseline sharing the same budget envelope.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Callable, Iterable, Mapping, Sequence

PRED_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)\s*(<=|>=|!=|==|<|>)\s*(.+)$")


@dataclass(frozen=True)
class Expr:
    """Immutable domain-specific IR expression node."""

    op: str
    args: tuple["Expr", ...] = ()
    value: str = ""

    def size(self) -> int:
        return 1 + sum(a.size() for a in self.args)

    def pretty(self) -> str:
        if not self.args:
            return f"{self.op}({self.value})" if self.value else self.op
        inner = ", ".join(a.pretty() for a in self.args)
        if self.value:
            return f"{self.op}[{self.value}]({inner})"
        return f"{self.op}({inner})"


# Helper constructors
def var(name: str) -> Expr:
    return Expr("var", (), name)


def const(num: float | int) -> Expr:
    if isinstance(num, int) or (isinstance(num, float) and num.is_integer()):
        return Expr("const", (), str(int(num)))
    return Expr("const", (), repr(float(num)))


def add(a: Expr, b: Expr) -> Expr:
    return Expr("add", (a, b))


def sub(a: Expr, b: Expr) -> Expr:
    return Expr("sub", (a, b))


def mul(a: Expr, b: Expr) -> Expr:
    return Expr("mul", (a, b))


def relu(a: Expr) -> Expr:
    return Expr("relu", (a,))


def matmul(a: Expr, b: Expr) -> Expr:
    return Expr("matmul", (a, b))


def fma(a: Expr, b: Expr, c: Expr) -> Expr:
    return Expr("fma", (a, b, c))


def fused_matmul_bias_relu(a: Expr, b: Expr, bias: Expr) -> Expr:
    return Expr("fused_matmul_bias_relu", (a, b, bias))


def scan(table: str) -> Expr:
    return Expr("scan", (), table)


def pred(expr_str: str) -> Expr:
    return Expr("pred", (), expr_str)


def and_pred(p1: Expr, p2: Expr) -> Expr:
    return Expr("and_pred", (p1, p2))


def rel_filter(rel: Expr, predicate: Expr) -> Expr:
    return Expr("filter", (rel, predicate))


def rel_project(rel: Expr, cols: str) -> Expr:
    return Expr("project", (rel,), cols)


def fused_filter_project(rel: Expr, predicate: Expr, cols: str) -> Expr:
    return Expr("fused_filter_project", (rel, predicate), cols)


# Numerical and relational reference evaluators
def _elem_binop(a: object, b: object, fn: Callable[[float, float], float]) -> object:
    if isinstance(a, (tuple, list)) and isinstance(b, (tuple, list)):
        return tuple(_elem_binop(x, y, fn) for x, y in zip(a, b))
    if isinstance(a, (tuple, list)):
        return tuple(_elem_binop(x, b, fn) for x in a)
    if isinstance(b, (tuple, list)):
        return tuple(_elem_binop(a, y, fn) for y in b)
    return fn(float(a), float(b))


def _elem_relu(x: object) -> object:
    if isinstance(x, (tuple, list)):
        return tuple(_elem_relu(v) for v in x)
    v = float(x)
    return v if v > 0.0 else 0.0


def _eval_matmul(a: object, b: object) -> object:
    if isinstance(a, (tuple, list)) and isinstance(b, (tuple, list)):
        if isinstance(a[0], (tuple, list)) and isinstance(b[0], (tuple, list)):
            rows = len(a)
            cols = len(b[0])
            inner = len(b)
            return tuple(
                tuple(sum(float(a[i][k]) * float(b[k][j]) for k in range(inner)) for j in range(cols))
                for i in range(rows)
            )
    return _elem_binop(a, b, lambda x, y: x * y)


def _eval_predicate(pred_expr: Expr, row: Mapping[str, object]) -> bool:
    if pred_expr.op == "and_pred":
        return _eval_predicate(pred_expr.args[0], row) and _eval_predicate(pred_expr.args[1], row)
    if pred_expr.op != "pred":
        raise ValueError(f"expected predicate node, got {pred_expr.op!r}")
    m = PRED_RE.match(pred_expr.value.strip())
    if not m:
        raise ValueError(f"invalid predicate string: {pred_expr.value!r}")
    col, op, rhs_raw = m.group(1), m.group(2), m.group(3).strip()
    lhs = row[col]
    if rhs_raw.startswith(("'", '"')) and rhs_raw.endswith(("'", '"')) and len(rhs_raw) >= 2:
        rhs: object = rhs_raw[1:-1]
    elif re.match(r"^-?\d+$", rhs_raw):
        rhs = int(rhs_raw)
    else:
        try:
            rhs = float(rhs_raw)
        except ValueError:
            rhs = rhs_raw
    if op == "==":
        return lhs == rhs
    if op == "!=":
        return lhs != rhs
    if op == "<":
        return lhs < rhs  # type: ignore[operator]
    if op == "<=":
        return lhs <= rhs  # type: ignore[operator]
    if op == ">":
        return lhs > rhs  # type: ignore[operator]
    if op == ">=":
        return lhs >= rhs  # type: ignore[operator]
    raise ValueError(f"unsupported predicate op: {op!r}")


def eval_expr(expr: Expr, env: Mapping[str, object]) -> object:
    """Exact deterministic semantic evaluator for tensor/scalar and SQL IR expressions."""
    op = expr.op
    if op == "var":
        return env[expr.value]
    if op == "const":
        return float(expr.value)
    if op == "add":
        return _elem_binop(eval_expr(expr.args[0], env), eval_expr(expr.args[1], env), lambda x, y: x + y)
    if op == "sub":
        return _elem_binop(eval_expr(expr.args[0], env), eval_expr(expr.args[1], env), lambda x, y: x - y)
    if op == "mul":
        return _elem_binop(eval_expr(expr.args[0], env), eval_expr(expr.args[1], env), lambda x, y: x * y)
    if op == "relu":
        return _elem_relu(eval_expr(expr.args[0], env))
    if op == "matmul":
        return _eval_matmul(eval_expr(expr.args[0], env), eval_expr(expr.args[1], env))
    if op == "fma":
        prod = _elem_binop(eval_expr(expr.args[0], env), eval_expr(expr.args[1], env), lambda x, y: x * y)
        return _elem_binop(prod, eval_expr(expr.args[2], env), lambda x, y: x + y)
    if op == "fused_matmul_bias_relu":
        mm = _eval_matmul(eval_expr(expr.args[0], env), eval_expr(expr.args[1], env))
        biased = _elem_binop(mm, eval_expr(expr.args[2], env), lambda x, y: x + y)
        return _elem_relu(biased)
    if op == "scan":
        rows = env[expr.value]
        assert isinstance(rows, (list, tuple))
        return tuple(dict(r) for r in rows)
    if op == "filter":
        rows = eval_expr(expr.args[0], env)
        assert isinstance(rows, (list, tuple))
        return tuple(r for r in rows if _eval_predicate(expr.args[1], r))
    if op == "project":
        rows = eval_expr(expr.args[0], env)
        assert isinstance(rows, (list, tuple))
        cols = [c.strip() for c in expr.value.split(",") if c.strip()]
        return tuple({c: r[c] for c in cols} for r in rows)
    if op == "fused_filter_project":
        rows = eval_expr(expr.args[0], env)
        assert isinstance(rows, (list, tuple))
        cols = [c.strip() for c in expr.value.split(",") if c.strip()]
        return tuple({c: r[c] for c in cols} for r in rows if _eval_predicate(expr.args[1], r))
    raise ValueError(f"unsupported op {op!r}")


# E-Graph core data structures
@dataclass(frozen=True)
class ENode:
    op: str
    children: tuple[int, ...] = ()
    value: str = ""


class EGraph:
    """Hash-consed equality graph with smaller-ID canonical union-find and congruence rebuild."""

    def __init__(self) -> None:
        self._parent: dict[int, int] = {}
        self.classes: dict[int, set[ENode]] = {}
        self.memo: dict[ENode, int] = {}
        self._parents: dict[int, set[tuple[ENode, int]]] = {}
        self._pending: list[int] = []
        self._next_id: int = 0
        self.merges_total: int = 0

    def find(self, eid: int) -> int:
        root = eid
        while self._parent[root] != root:
            root = self._parent[root]
        while self._parent[eid] != root:
            nxt = self._parent[eid]
            self._parent[eid] = root
            eid = nxt
        return root

    def canonicalize(self, node: ENode) -> ENode:
        return ENode(node.op, tuple(self.find(c) for c in node.children), node.value)

    def enode_count(self) -> int:
        return len(self.memo)

    def eclass_count(self) -> int:
        return len(self.classes)

    def add_enode(self, node: ENode, max_enodes: int | None = None) -> int | None:
        cnode = self.canonicalize(node)
        existing = self.memo.get(cnode)
        if existing is not None:
            return self.find(existing)
        if max_enodes is not None and self.enode_count() >= max_enodes:
            return None
        eid = self._next_id
        self._next_id += 1
        self._parent[eid] = eid
        self.classes[eid] = {cnode}
        self.memo[cnode] = eid
        self._parents[eid] = set()
        for ch in cnode.children:
            self._parents.setdefault(ch, set()).add((cnode, eid))
        return eid

    def add_expr(self, expr: Expr, max_enodes: int | None = None) -> int | None:
        child_ids: list[int] = []
        for a in expr.args:
            cid = self.add_expr(a, max_enodes=max_enodes)
            if cid is None:
                return None
            child_ids.append(cid)
        return self.add_enode(ENode(expr.op, tuple(child_ids), expr.value), max_enodes=max_enodes)

    def union(self, id_a: int, id_b: int) -> int:
        ra = self.find(id_a)
        rb = self.find(id_b)
        if ra == rb:
            return ra
        # Deterministic canonical leader = smaller ID
        if rb < ra:
            ra, rb = rb, ra
        self._parent[rb] = ra
        nodes_b = self.classes.pop(rb, set())
        self.classes[ra].update(nodes_b)
        p_b = self._parents.pop(rb, set())
        self._parents.setdefault(ra, set()).update(p_b)
        self._pending.append(ra)
        self.merges_total += 1
        return ra

    def rebuild(self) -> None:
        while self._pending:
            todo = sorted({self.find(cid) for cid in self._pending})
            self._pending.clear()
            for cid in todo:
                self._repair(cid)
        # Re-canonicalize node sets per class and refresh memo cleanly
        new_classes: dict[int, set[ENode]] = {}
        new_memo: dict[ENode, int] = {}
        for cid, nodes in list(self.classes.items()):
            rc = self.find(cid)
            bucket = new_classes.setdefault(rc, set())
            for node in nodes:
                cn = self.canonicalize(node)
                bucket.add(cn)
                new_memo[cn] = rc
        self.classes = new_classes
        self.memo = new_memo
        new_parents: dict[int, set[tuple[ENode, int]]] = {rc: set() for rc in new_classes}
        for cn, rc in new_memo.items():
            for ch in cn.children:
                new_parents.setdefault(ch, set()).add((cn, rc))
        self._parents = new_parents

    def _repair(self, cid: int) -> None:
        old_parents = self._parents.get(cid, set())
        self._parents[cid] = set()
        for p_node, p_eclass in list(old_parents):
            self.memo.pop(p_node, None)
            c_node = self.canonicalize(p_node)
            p_root = self.find(p_eclass)
            prev = self.memo.get(c_node)
            if prev is not None:
                self.union(prev, p_root)
            else:
                self.memo[c_node] = p_root
        new_parents: dict[ENode, int] = {}
        for p_node, p_eclass in list(old_parents):
            c_node = self.canonicalize(p_node)
            p_root = self.find(p_eclass)
            existing = new_parents.get(c_node)
            if existing is not None:
                self.union(existing, p_root)
                new_parents[c_node] = self.find(p_root)
            else:
                new_parents[c_node] = p_root
        self._parents[cid] = {(node, ec) for node, ec in new_parents.items()}


# Operator cost model and deterministic bottom-up extractor
DEFAULT_OP_COSTS: dict[str, int] = {
    "var": 1,
    "const": 1,
    "scan": 2,
    "pred": 1,
    "and_pred": 2,
    "add": 4,
    "sub": 4,
    "mul": 5,
    "relu": 4,
    "matmul": 12,
    # Fused tensor/scalar kernels eliminate intermediate launch and memory materialization
    "fma": 6,  # replaces mul(5) + add(4) = 9
    "fused_matmul_bias_relu": 13,  # replaces matmul(12) + add(4) + relu(4) = 20
    # SQL relational ops: fused filter+project skips materialized filtered row buffer
    "filter": 6,
    "project": 5,
    "fused_filter_project": 7,  # replaces filter(6) + project(5) = 11
}


@dataclass
class CostModel:
    """Strictly positive per-operator cost table guaranteeing acyclic fixed-point extraction."""

    op_costs: dict[str, int] = field(default_factory=lambda: dict(DEFAULT_OP_COSTS))

    def cost_of(self, node: ENode) -> int:
        c = self.op_costs.get(node.op, 5)
        if c < 1:
            raise ValueError(f"operator cost must be >= 1 for cycle-free extraction, got {c} for {node.op!r}")
        return c


def _sort_enode_key(node: ENode) -> tuple[str, str, tuple[int, ...]]:
    return (node.op, node.value, node.children)


def extract_best(egraph: EGraph, root_id: int, cost_model: CostModel | None = None) -> tuple[int, Expr]:
    """Deterministic Bellman-Ford bottom-up fixed-point extractor with lexicographic tie-breaks."""
    cm = cost_model or CostModel()
    INF = 10**15
    cids = sorted(egraph.classes.keys())
    best: dict[int, tuple[int, ENode | None]] = {cid: (INF, None) for cid in cids}

    max_sweeps = len(cids) + 2
    for _ in range(max_sweeps):
        changed = False
        for cid in cids:
            nodes = sorted(egraph.classes[cid], key=_sort_enode_key)
            for node in nodes:
                child_costs = [best[egraph.find(ch)][0] for ch in node.children]
                if any(c >= INF for c in child_costs):
                    continue
                cand_cost = cm.cost_of(node) + sum(child_costs)
                cur_cost, cur_node = best[cid]
                if cand_cost < cur_cost or (
                    cand_cost == cur_cost
                    and (cur_node is None or _sort_enode_key(node) < _sort_enode_key(cur_node))
                ):
                    best[cid] = (cand_cost, node)
                    changed = True
        if not changed:
            break

    root = egraph.find(root_id)
    root_cost, _ = best[root]
    if root_cost >= INF:
        raise ValueError(f"no extractable expression found for eclass {root}")

    def materialize(cid: int) -> Expr:
        rc = egraph.find(cid)
        _, bnode = best[rc]
        assert bnode is not None
        return Expr(bnode.op, tuple(materialize(ch) for ch in bnode.children), bnode.value)

    return root_cost, materialize(root)


# Rewrite Rules
@dataclass(frozen=True)
class RewriteRule:
    """Typed rewrite rule over an EGraph class."""

    name: str
    is_expansive: bool
    prior_bonus: float
    # Returns count of successful rule applications (matches/unions attempted within cap)
    apply_fn: Callable[[EGraph, int | None, int], int]
    batch_limit: int = 8


def _const_val(egraph: EGraph, cid: int) -> float | None:
    rc = egraph.find(cid)
    for n in sorted(egraph.classes[rc], key=_sort_enode_key):
        if n.op == "const":
            return float(n.value)
    return None


def _fmt_num(v: float) -> str:
    return str(int(v)) if v.is_integer() else repr(v)


def _safe_union_new(
    eg: EGraph,
    target_cid: int,
    new_node: ENode,
    max_enodes: int | None,
) -> int:
    nid = eg.add_enode(new_node, max_enodes=max_enodes)
    if nid is None:
        return 0
    r_target = eg.find(target_cid)
    r_new = eg.find(nid)
    if r_target == r_new:
        return 0
    eg.union(r_target, r_new)
    return 1


def _rule_mul_add_to_fma(eg: EGraph, max_enodes: int | None, remaining_apps: int) -> int:
    matches: list[tuple[int, int, int, int]] = []
    for cid in sorted(eg.classes):
        for n in sorted(eg.classes[cid], key=_sort_enode_key):
            if n.op != "add" or len(n.children) != 2:
                continue
            left_c, right_c = eg.find(n.children[0]), eg.find(n.children[1])
            for mnode in sorted(eg.classes.get(left_c, ()), key=_sort_enode_key):
                if mnode.op == "mul" and len(mnode.children) == 2:
                    matches.append((cid, eg.find(mnode.children[0]), eg.find(mnode.children[1]), right_c))
    apps = 0
    for cid, a_c, b_c, c_c in matches:
        if apps >= remaining_apps:
            break
        apps += _safe_union_new(
            eg, cid, ENode("fma", (eg.find(a_c), eg.find(b_c), eg.find(c_c))), max_enodes
        )
    return apps


def _rule_matmul_bias_relu_fuse(eg: EGraph, max_enodes: int | None, remaining_apps: int) -> int:
    matches: list[tuple[int, int, int, int]] = []
    for cid in sorted(eg.classes):
        for rnode in sorted(eg.classes[cid], key=_sort_enode_key):
            if rnode.op != "relu" or len(rnode.children) != 1:
                continue
            add_c = eg.find(rnode.children[0])
            for anode in sorted(eg.classes.get(add_c, ()), key=_sort_enode_key):
                if anode.op != "add" or len(anode.children) != 2:
                    continue
                mm_c, bias_c = eg.find(anode.children[0]), eg.find(anode.children[1])
                for mnode in sorted(eg.classes.get(mm_c, ()), key=_sort_enode_key):
                    if mnode.op == "matmul" and len(mnode.children) == 2:
                        matches.append((cid, eg.find(mnode.children[0]), eg.find(mnode.children[1]), bias_c))
    apps = 0
    for cid, a_c, b_c, bias_c in matches:
        if apps >= remaining_apps:
            break
        apps += _safe_union_new(
            eg,
            cid,
            ENode("fused_matmul_bias_relu", (eg.find(a_c), eg.find(b_c), eg.find(bias_c))),
            max_enodes,
        )
    return apps


def _rule_filter_merge(eg: EGraph, max_enodes: int | None, remaining_apps: int) -> int:
    matches: list[tuple[str, int, int, int, int, str]] = []
    for cid in sorted(eg.classes):
        for fn in sorted(eg.classes[cid], key=_sort_enode_key):
            if fn.op not in ("filter", "fused_filter_project") or len(fn.children) != 2:
                continue
            inner_rel_c, p2_c = eg.find(fn.children[0]), eg.find(fn.children[1])
            for fn_in in sorted(eg.classes.get(inner_rel_c, ()), key=_sort_enode_key):
                if fn_in.op == "filter" and len(fn_in.children) == 2:
                    matches.append(
                        (fn.op, cid, eg.find(fn_in.children[0]), eg.find(fn_in.children[1]), p2_c, fn.value)
                    )
    apps = 0
    for outer_op, cid, base_c, p1_c, p2_c, meta_val in matches:
        if apps >= remaining_apps:
            break
        and_id = eg.add_enode(ENode("and_pred", (eg.find(p1_c), eg.find(p2_c))), max_enodes=max_enodes)
        if and_id is None:
            break
        apps += _safe_union_new(
            eg, cid, ENode(outer_op, (eg.find(base_c), eg.find(and_id)), meta_val), max_enodes
        )
    return apps


def _rule_filter_project_fuse(eg: EGraph, max_enodes: int | None, remaining_apps: int) -> int:
    matches: list[tuple[int, int, int, str]] = []
    for cid in sorted(eg.classes):
        for pn in sorted(eg.classes[cid], key=_sort_enode_key):
            if pn.op != "project" or len(pn.children) != 1:
                continue
            flt_c = eg.find(pn.children[0])
            for fn in sorted(eg.classes.get(flt_c, ()), key=_sort_enode_key):
                if fn.op == "filter" and len(fn.children) == 2:
                    matches.append((cid, eg.find(fn.children[0]), eg.find(fn.children[1]), pn.value))
    apps = 0
    for cid, base_c, pred_c, cols in matches:
        if apps >= remaining_apps:
            break
        apps += _safe_union_new(
            eg, cid, ENode("fused_filter_project", (eg.find(base_c), eg.find(pred_c)), cols), max_enodes
        )
    return apps


def _rule_dist_factor_mul(eg: EGraph, max_enodes: int | None, remaining_apps: int) -> int:
    """Factor add(mul(a, c), mul(b, c)) -> mul(add(a, b), c)."""
    matches: list[tuple[int, int, int, int]] = []
    for cid in sorted(eg.classes):
        for anode in sorted(eg.classes[cid], key=_sort_enode_key):
            if anode.op != "add" or len(anode.children) != 2:
                continue
            lc, rc = eg.find(anode.children[0]), eg.find(anode.children[1])
            for ln in sorted(eg.classes.get(lc, ()), key=_sort_enode_key):
                if ln.op != "mul":
                    continue
                a_c, c1_c = eg.find(ln.children[0]), eg.find(ln.children[1])
                for rn in sorted(eg.classes.get(rc, ()), key=_sort_enode_key):
                    if rn.op == "mul" and eg.find(rn.children[1]) == c1_c:
                        matches.append((cid, a_c, eg.find(rn.children[0]), c1_c))
    apps = 0
    for cid, a_c, b_c, c_c in matches:
        if apps >= remaining_apps:
            break
        sum_id = eg.add_enode(ENode("add", (eg.find(a_c), eg.find(b_c))), max_enodes=max_enodes)
        if sum_id is None:
            break
        apps += _safe_union_new(eg, cid, ENode("mul", (eg.find(sum_id), eg.find(c_c))), max_enodes)
    return apps


def _rule_algebraic_simplify(eg: EGraph, max_enodes: int | None, remaining_apps: int) -> int:
    """Constant fold add/mul and eliminate +0, *1, *0."""
    matches: list[tuple[int, str, object]] = []
    for cid in sorted(eg.classes):
        for n in sorted(eg.classes[cid], key=_sort_enode_key):
            if len(n.children) != 2:
                continue
            lc, rc = eg.find(n.children[0]), eg.find(n.children[1])
            lv, rv = _const_val(eg, lc), _const_val(eg, rc)
            if n.op == "add":
                if lv is not None and rv is not None:
                    matches.append((cid, "const", _fmt_num(lv + rv)))
                elif rv == 0.0 and cid != lc:
                    matches.append((cid, "alias", lc))
                elif lv == 0.0 and cid != rc:
                    matches.append((cid, "alias", rc))
            elif n.op == "mul":
                if lv is not None and rv is not None:
                    matches.append((cid, "const", _fmt_num(lv * rv)))
                elif rv == 0.0 or lv == 0.0:
                    matches.append((cid, "const", "0"))
                elif rv == 1.0 and cid != lc:
                    matches.append((cid, "alias", lc))
                elif lv == 1.0 and cid != rc:
                    matches.append((cid, "alias", rc))
    apps = 0
    for cid, kind, payload in matches:
        if apps >= remaining_apps:
            break
        if kind == "const":
            apps += _safe_union_new(eg, cid, ENode("const", (), str(payload)), max_enodes)
        else:
            r_c = eg.find(cid)
            r_t = eg.find(int(payload))  # type: ignore[arg-type]
            if r_c != r_t:
                eg.union(r_c, r_t)
                apps += 1
    return apps


def _make_comm_rule(op_name: str, prior_bonus: float = 0.0) -> RewriteRule:
    def _fn(eg: EGraph, max_enodes: int | None, remaining_apps: int) -> int:
        matches: list[tuple[int, ENode]] = []
        for cid in sorted(eg.classes):
            for n in sorted(eg.classes[cid], key=_sort_enode_key):
                if n.op != op_name or len(n.children) != 2:
                    continue
                lc, rc = eg.find(n.children[0]), eg.find(n.children[1])
                if lc == rc:
                    continue
                swapped = ENode(op_name, (rc, lc), n.value)
                if swapped in eg.memo and eg.find(eg.memo[swapped]) == eg.find(cid):
                    continue
                matches.append((cid, swapped))
        apps = 0
        for cid, swapped in matches:
            if apps >= remaining_apps:
                break
            cnode = eg.canonicalize(swapped)
            nid = eg.add_enode(cnode, max_enodes=max_enodes)
            if nid is None:
                break
            if eg.find(cid) != eg.find(nid):
                eg.union(cid, nid)
                apps += 1
        return apps

    return RewriteRule(
        name=f"{op_name}_comm",
        is_expansive=True,
        prior_bonus=prior_bonus,
        apply_fn=_fn,
        batch_limit=4,
    )


def _make_assoc_rule(op_name: str, lr_to_rl: bool = True) -> RewriteRule:
    direction = "lr" if lr_to_rl else "rl"

    def _fn(eg: EGraph, max_enodes: int | None, remaining_apps: int) -> int:
        matches: list[tuple[int, int, int, int]] = []
        for cid in sorted(eg.classes):
            for outer in sorted(eg.classes[cid], key=_sort_enode_key):
                if outer.op != op_name or len(outer.children) != 2:
                    continue
                if lr_to_rl:
                    inner_c, c_c = eg.find(outer.children[0]), eg.find(outer.children[1])
                    for inner in sorted(eg.classes.get(inner_c, ()), key=_sort_enode_key):
                        if inner.op == op_name and len(inner.children) == 2:
                            matches.append((cid, eg.find(inner.children[0]), eg.find(inner.children[1]), c_c))
                else:
                    a_c, inner_c = eg.find(outer.children[0]), eg.find(outer.children[1])
                    for inner in sorted(eg.classes.get(inner_c, ()), key=_sort_enode_key):
                        if inner.op == op_name and len(inner.children) == 2:
                            matches.append((cid, a_c, eg.find(inner.children[0]), eg.find(inner.children[1])))
        apps = 0
        for cid, a_c, b_c, c_c in matches:
            if apps >= remaining_apps:
                break
            a_r, b_r, c_r = eg.find(a_c), eg.find(b_c), eg.find(c_c)
            if lr_to_rl:
                bc_id = eg.add_enode(ENode(op_name, (b_r, c_r)), max_enodes=max_enodes)
                if bc_id is None:
                    break
                apps += _safe_union_new(eg, cid, ENode(op_name, (eg.find(a_r), eg.find(bc_id))), max_enodes)
            else:
                ab_id = eg.add_enode(ENode(op_name, (a_r, b_r)), max_enodes=max_enodes)
                if ab_id is None:
                    break
                apps += _safe_union_new(eg, cid, ENode(op_name, (eg.find(ab_id), eg.find(c_r))), max_enodes)
        return apps

    return RewriteRule(
        name=f"{op_name}_assoc_{direction}",
        is_expansive=True,
        prior_bonus=0.0,
        apply_fn=_fn,
        batch_limit=2,
    )


def _rule_dist_expand(eg: EGraph, max_enodes: int | None, remaining_apps: int) -> int:
    """Expand mul(add(a, b), c) -> add(mul(a, c), mul(b, c))."""
    matches: list[tuple[int, int, int, int]] = []
    for cid in sorted(eg.classes):
        for mn in sorted(eg.classes[cid], key=_sort_enode_key):
            if mn.op != "mul" or len(mn.children) != 2:
                continue
            sum_c, c_c = eg.find(mn.children[0]), eg.find(mn.children[1])
            for an in sorted(eg.classes.get(sum_c, ()), key=_sort_enode_key):
                if an.op == "add" and len(an.children) == 2:
                    matches.append((cid, eg.find(an.children[0]), eg.find(an.children[1]), c_c))
    apps = 0
    for cid, a_c, b_c, c_c in matches:
        if apps >= remaining_apps:
            break
        a_r, b_r, c_r = eg.find(a_c), eg.find(b_c), eg.find(c_c)
        ac_id = eg.add_enode(ENode("mul", (a_r, c_r)), max_enodes=max_enodes)
        bc_id = eg.add_enode(ENode("mul", (eg.find(b_r), eg.find(c_r))), max_enodes=max_enodes)
        if ac_id is None or bc_id is None:
            break
        apps += _safe_union_new(eg, cid, ENode("add", (eg.find(ac_id), eg.find(bc_id))), max_enodes)
    return apps


def default_rule_suite() -> list[RewriteRule]:
    """Mixed structural and fusion rules covering arithmetic, tensor, and SQL pipelines."""
    return [
        # Expansive structural rules listed first so naive round-robin cannot rely on lucky order
        _make_assoc_rule("add", lr_to_rl=True),
        _make_assoc_rule("add", lr_to_rl=False),
        _make_assoc_rule("mul", lr_to_rl=True),
        _make_assoc_rule("mul", lr_to_rl=False),
        _make_comm_rule("add", prior_bonus=0.6),
        _make_comm_rule("mul", prior_bonus=0.5),
        RewriteRule("dist_expand", True, 0.0, _rule_dist_expand, batch_limit=2),
        # Productive simplification & kernel-fusion rules
        RewriteRule("algebraic_simplify", False, 1.5, _rule_algebraic_simplify),
        RewriteRule("dist_factor_mul", False, 2.0, _rule_dist_factor_mul),
        RewriteRule("mul_add_to_fma", False, 2.5, _rule_mul_add_to_fma),
        RewriteRule("matmul_bias_relu_fuse", False, 3.0, _rule_matmul_bias_relu_fuse),
        RewriteRule("filter_merge", False, 2.5, _rule_filter_merge),
        RewriteRule("filter_project_fuse", False, 3.0, _rule_filter_project_fuse),
    ]


@dataclass
class RuleStats:
    apps: int = 0
    nodes_added: int = 0
    cost_drop_total: float = 0.0
    zero_gain_streak: int = 0
    cooldown_stride: int = 1
    next_eligible_iter: int = 0
    skipped_backoff: int = 0


@dataclass
class ScheduleResult:
    best_cost: int
    initial_cost: int
    extracted_expr: Expr
    enodes_used: int
    eclasses_used: int
    rule_apps_used: int
    iterations: int
    rule_stats: dict[str, RuleStats]
    cost_history: list[int]


class ProfileGuidedScheduler:
    """Budgeted e-graph scheduler prioritizing observed fusion gain per allocated node."""

    def __init__(
        self,
        rules: Sequence[RewriteRule] | None = None,
        cost_model: CostModel | None = None,
        max_enodes: int = 120,
        max_rule_apps: int = 160,
        max_iters: int = 24,
        max_backoff_stride: int = 8,
        apps_per_rule_cap: int = 8,
    ) -> None:
        if max_enodes <= 0 or max_rule_apps <= 0 or max_iters <= 0:
            raise ValueError("budget limits must be positive")
        self.rules = list(rules) if rules is not None else default_rule_suite()
        self.cost_model = cost_model or CostModel()
        self.max_enodes = max_enodes
        self.max_rule_apps = max_rule_apps
        self.max_iters = max_iters
        self.max_backoff_stride = max_backoff_stride
        self.apps_per_rule_cap = apps_per_rule_cap

    def _utility(self, rule: RewriteRule, st: RuleStats) -> float:
        # Bayesian smoothed gain-per-allocated-node score plus structural fusion prior
        prior_gain = rule.prior_bonus if not rule.is_expansive else 0.1 + 0.1 * rule.prior_bonus
        prior_nodes = 1.0 if not rule.is_expansive else 4.0
        gain_per_node = (prior_gain + st.cost_drop_total) / (prior_nodes + st.nodes_added)
        return gain_per_node - (0.25 * st.zero_gain_streak if rule.is_expansive else 0.0)

    def run(self, expr: Expr) -> ScheduleResult:
        eg = EGraph()
        root_id = eg.add_expr(expr)
        assert root_id is not None
        initial_cost, _ = extract_best(eg, root_id, self.cost_model)
        cur_cost = initial_cost
        stats: dict[str, RuleStats] = {r.name: RuleStats() for r in self.rules}
        history = [initial_cost]
        apps_used = 0
        iters_done = 0

        for it in range(self.max_iters):
            if apps_used >= self.max_rule_apps or eg.enode_count() >= self.max_enodes:
                break
            iters_done = it + 1
            eligible = []
            for r in self.rules:
                st = stats[r.name]
                if it < st.next_eligible_iter:
                    st.skipped_backoff += 1
                    continue
                eligible.append(r)

            if not eligible:
                # Advance past backoff deadzone only if rule budget remains
                eligible = list(self.rules)

            eligible.sort(key=lambda r: (-self._utility(r, stats[r.name]), r.name))

            iter_apps = 0
            for r in eligible:
                rem = self.max_rule_apps - apps_used
                if rem <= 0 or eg.enode_count() >= self.max_enodes:
                    break
                st = stats[r.name]
                before_nodes = eg.enode_count()
                cap = min(rem, r.batch_limit, self.apps_per_rule_cap)
                applied = r.apply_fn(eg, self.max_enodes, cap)
                if applied > 0:
                    eg.rebuild()
                    new_cost, _ = extract_best(eg, root_id, self.cost_model)
                else:
                    new_cost = cur_cost
                after_nodes = eg.enode_count()
                delta_nodes = max(0, after_nodes - before_nodes)
                cost_drop = max(0, cur_cost - new_cost)

                st.apps += applied
                st.nodes_added += delta_nodes
                st.cost_drop_total += float(cost_drop)
                apps_used += applied
                iter_apps += applied
                cur_cost = new_cost

                if cost_drop > 0:
                    st.zero_gain_streak = 0
                    st.cooldown_stride = 1
                    st.next_eligible_iter = it + 1
                elif applied > 0 and (r.is_expansive or delta_nodes > 0):
                    st.zero_gain_streak += 1
                    st.cooldown_stride = min(
                        self.max_backoff_stride,
                        max(2, st.cooldown_stride * 2),
                    )
                    st.next_eligible_iter = it + st.cooldown_stride
                elif applied == 0 and it > 0:
                    st.next_eligible_iter = it + 1

            history.append(cur_cost)
            if iter_apps == 0:
                # Stop only if all non-backed-off rules matched nothing AND no backed-off rule exists
                if all(stats[r.name].next_eligible_iter <= it + 1 for r in self.rules):
                    break

        best_cost, best_expr = extract_best(eg, root_id, self.cost_model)
        return ScheduleResult(
            best_cost=best_cost,
            initial_cost=initial_cost,
            extracted_expr=best_expr,
            enodes_used=eg.enode_count(),
            eclasses_used=eg.eclass_count(),
            rule_apps_used=apps_used,
            iterations=iters_done,
            rule_stats=stats,
            cost_history=history,
        )


class NaiveRoundRobinScheduler:
    """Baseline unprioritized equality-saturation loop sharing identical global budgets."""

    def __init__(
        self,
        rules: Sequence[RewriteRule] | None = None,
        cost_model: CostModel | None = None,
        max_enodes: int = 120,
        max_rule_apps: int = 160,
        max_iters: int = 24,
    ) -> None:
        self.rules = list(rules) if rules is not None else default_rule_suite()
        self.cost_model = cost_model or CostModel()
        self.max_enodes = max_enodes
        self.max_rule_apps = max_rule_apps
        self.max_iters = max_iters

    def run(self, expr: Expr) -> ScheduleResult:
        eg = EGraph()
        root_id = eg.add_expr(expr)
        assert root_id is not None
        initial_cost, _ = extract_best(eg, root_id, self.cost_model)
        stats: dict[str, RuleStats] = {r.name: RuleStats() for r in self.rules}
        history = [initial_cost]
        apps_used = 0
        iters_done = 0

        for it in range(self.max_iters):
            if apps_used >= self.max_rule_apps or eg.enode_count() >= self.max_enodes:
                break
            iters_done = it + 1
            iter_apps = 0
            for r in self.rules:
                rem = self.max_rule_apps - apps_used
                if rem <= 0 or eg.enode_count() >= self.max_enodes:
                    break
                before_nodes = eg.enode_count()
                applied = r.apply_fn(eg, self.max_enodes, min(rem, 8))
                after_nodes = eg.enode_count()
                stats[r.name].apps += applied
                stats[r.name].nodes_added += max(0, after_nodes - before_nodes)
                apps_used += applied
                iter_apps += applied
            eg.rebuild()
            c_now, _ = extract_best(eg, root_id, self.cost_model)
            history.append(c_now)
            if iter_apps == 0:
                break

        best_cost, best_expr = extract_best(eg, root_id, self.cost_model)
        return ScheduleResult(
            best_cost=best_cost,
            initial_cost=initial_cost,
            extracted_expr=best_expr,
            enodes_used=eg.enode_count(),
            eclasses_used=eg.eclass_count(),
            rule_apps_used=apps_used,
            iterations=iters_done,
            rule_stats=stats,
            cost_history=history,
        )
