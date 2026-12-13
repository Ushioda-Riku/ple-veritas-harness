"""Iteration 2 Advanced Solver Primitives:
1. QuickXplain recursive IIS minimizer (Junker 2004)
2. Piecewise-linear SOS2 / convex-combination Hazen-Williams head-loss MILP
3. Continuous NLP polish (SLSQP -> trust-constr) with strict exact-physics rollback
4. Flowsheet tearing (Tarjan SCC + bounded Wegstein fixed-point acceleration)
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Callable, Literal, Mapping, Sequence

import numpy as np
from ortools.linear_solver import pywraplp
from scipy.optimize import Bounds, NonlinearConstraint, minimize

ConsistencyOracle = Callable[[frozenset[str]], bool]
VectorFn = Callable[[np.ndarray], np.ndarray]
ScalarFn = Callable[[np.ndarray], float]

HW_EXPONENT = 1.852
HW_COEFF_SI = 10.67


@dataclass(frozen=True)
class QuickXplainResult:
    iis_ids: tuple[str, ...]
    oracle_calls: int
    cache_hits: int
    background_infeasible: bool
    problem_feasible: bool


class QuickXplainMinimizer:
    """Junker (2004) QuickXplain IIS/MUS minimizer with subset memoization."""

    def __init__(self, is_consistent: ConsistencyOracle, max_oracle_calls: int = 256) -> None:
        self._oracle = is_consistent
        self._max_calls = max_oracle_calls
        self._cache: dict[frozenset[str], bool] = {}
        self._calls = 0
        self._hits = 0

    def _check(self, active_ids: frozenset[str]) -> bool:
        if active_ids in self._cache:
            self._hits += 1
            return self._cache[active_ids]
        if self._calls >= self._max_calls:
            raise RuntimeError(f"QuickXplain exceeded max_oracle_calls={self._max_calls}")
        self._calls += 1
        res = bool(self._oracle(active_ids))
        self._cache[active_ids] = res
        return res

    def minimize(self, background_ids: Sequence[str], candidate_ids: Sequence[str]) -> QuickXplainResult:
        self._cache.clear()
        self._calls = 0
        self._hits = 0
        bg = frozenset(background_ids)
        cands = [cid for cid in candidate_ids if cid not in bg]
        if not self._check(bg):
            return QuickXplainResult((), self._calls, self._hits, True, False)
        if not cands or self._check(bg | frozenset(cands)):
            return QuickXplainResult((), self._calls, self._hits, False, True)
        iis = self._qx(delta=(), bg=bg, cands=cands)
        return QuickXplainResult(tuple(iis), self._calls, self._hits, False, False)

    def _qx(self, delta: Sequence[str], bg: frozenset[str], cands: Sequence[str]) -> list[str]:
        if delta and not self._check(bg):
            return []
        if len(cands) == 1:
            return [cands[0]]
        mid = len(cands) // 2
        c1, c2 = cands[:mid], cands[mid:]
        d2 = self._qx(delta=c1, bg=bg | frozenset(c1), cands=c2)
        d1 = self._qx(delta=d2, bg=bg | frozenset(d2), cands=c1)
        return d1 + d2


@dataclass(frozen=True)
class PipeCatalogEntry:
    item_id: str
    inner_diameter_m: float
    c_hw: float
    max_velocity_m_s: float
    unit_cost_per_m: float

    @property
    def q_max_m3_s(self) -> float:
        return self.max_velocity_m_s * (0.25 * np.pi * self.inner_diameter_m ** 2)

    def resistance_k(self, length_m: float) -> float:
        return HW_COEFF_SI * length_m / ((self.c_hw ** HW_EXPONENT) * (self.inner_diameter_m ** 4.8704))


@dataclass(frozen=True)
class PWLPipeHandle:
    pipe_id: str
    z_vars: dict[str, pywraplp.Variable]
    q_var: pywraplp.Variable
    hf_var: pywraplp.Variable
    max_linearization_error_m: float


def compute_pwl_breakpoints(
    k_coeff: float,
    q_max: float,
    num_segments: int = 8,
    grid_power: float = 0.85,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Generates P+1 breakpoints on [0, q_max] and analytical max secant error for k * q^1.852."""
    u = np.linspace(0.0, 1.0, num_segments + 1)
    q_pts = q_max * (u ** grid_power)
    h_pts = k_coeff * (q_pts ** HW_EXPONENT)
    max_err = 0.0
    for p in range(num_segments):
        q0, q1 = q_pts[p], q_pts[p + 1]
        h0, h1 = h_pts[p], h_pts[p + 1]
        slope = (h1 - h0) / (q1 - q0)
        q_star = float(np.clip((slope / (k_coeff * HW_EXPONENT)) ** (1.0 / (HW_EXPONENT - 1.0)), q0, q1))
        h_secant = h0 + slope * (q_star - q0)
        h_exact = k_coeff * (q_star ** HW_EXPONENT)
        max_err = max(max_err, abs(h_secant - h_exact))
    return q_pts, h_pts, max_err


def add_pwl_pipe_headloss(
    solver: pywraplp.Solver,
    pipe_id: str,
    length_m: float,
    catalog: Sequence[PipeCatalogEntry],
    num_segments: int = 8,
    exact_equality: bool = True,
) -> PWLPipeHandle:
    """Adds one-hot discrete pipe sizing + SOS2 Hazen-Williams head loss to an OR-Tools MPSolver."""
    inf = solver.infinity()
    q_global_max = max(c.q_max_m3_s for c in catalog)
    q_var = solver.NumVar(0.0, q_global_max, f"q_{pipe_id}")
    hf_var = solver.NumVar(0.0, inf, f"hf_{pipe_id}")

    z_vars: dict[str, pywraplp.Variable] = {}
    q_terms = []
    hf_terms = []
    worst_err = 0.0

    for item in catalog:
        z_k = solver.BoolVar(f"z_{pipe_id}_{item.item_id}")
        z_vars[item.item_id] = z_k
        k_coeff = item.resistance_k(length_m)
        q_pts, h_pts, err_k = compute_pwl_breakpoints(k_coeff, item.q_max_m3_s, num_segments=num_segments)
        worst_err = max(worst_err, err_k)

        lam = [solver.NumVar(0.0, 1.0, f"lam_{pipe_id}_{item.item_id}_{p}") for p in range(num_segments + 1)]
        solver.Add(sum(lam) == z_k)

        if exact_equality:
            seg = [solver.BoolVar(f"seg_{pipe_id}_{item.item_id}_{p}") for p in range(num_segments)]
            solver.Add(sum(seg) == z_k)
            solver.Add(lam[0] <= seg[0])
            for p in range(1, num_segments):
                solver.Add(lam[p] <= seg[p - 1] + seg[p])
            solver.Add(lam[num_segments] <= seg[num_segments - 1])

        q_terms.extend(float(q_pts[p]) * lam[p] for p in range(num_segments + 1))
        hf_terms.extend(float(h_pts[p]) * lam[p] for p in range(num_segments + 1))

    solver.Add(sum(z_vars.values()) == 1)
    solver.Add(q_var == sum(q_terms))
    if exact_equality:
        solver.Add(hf_var == sum(hf_terms))
    else:
        solver.Add(hf_var >= sum(hf_terms))

    return PWLPipeHandle(pipe_id, z_vars, q_var, hf_var, worst_err)


@dataclass(frozen=True)
class PolishResult:
    x: np.ndarray
    cost: float
    max_residual: float
    accepted: bool
    method_used: Literal["SLSQP", "trust-constr", "rollback_milp"]
    reason: str


def exact_physics_residual(
    x: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
    eq_fn: VectorFn | None,
    ineq_le_fn: VectorFn | None,
) -> float:
    if not np.all(np.isfinite(x)):
        return float("inf")
    residuals = [
        float(np.max(np.maximum(0.0, lb - x))),
        float(np.max(np.maximum(0.0, x - ub))),
    ]
    if eq_fn is not None:
        eq_val = np.asarray(eq_fn(x), dtype=float)
        residuals.append(float(np.max(np.abs(eq_val))) if eq_val.size else 0.0)
    if ineq_le_fn is not None:
        ineq_val = np.asarray(ineq_le_fn(x), dtype=float)
        residuals.append(float(np.max(np.maximum(0.0, ineq_val))) if ineq_val.size else 0.0)
    return max(residuals)


def polish_continuous_setpoints(
    x_milp: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
    cost_fn: ScalarFn,
    eq_fn: VectorFn | None = None,
    ineq_le_fn: VectorFn | None = None,
    residual_tol: float = 1e-6,
    maxiter: int = 200,
) -> PolishResult:
    """Polishes continuous setpoints after discrete catalog lock with strict rollback."""
    x0 = np.clip(np.asarray(x_milp, dtype=float), lb, ub)
    base_cost = float(cost_fn(x0))
    base_res = exact_physics_residual(x0, lb, ub, eq_fn, ineq_le_fn)
    bounds = Bounds(lb, ub)

    slsqp_cons: list[dict] = []
    if eq_fn is not None:
        slsqp_cons.append({"type": "eq", "fun": eq_fn})
    if ineq_le_fn is not None:
        slsqp_cons.append({"type": "ineq", "fun": lambda x: -np.asarray(ineq_le_fn(x))})

    try:
        res_slsqp = minimize(
            cost_fn, x0, method="SLSQP", bounds=bounds, constraints=slsqp_cons,
            options={"ftol": 1e-9, "maxiter": maxiter},
        )
        x_cand = np.asarray(res_slsqp.x, dtype=float)
        cand_res = exact_physics_residual(x_cand, lb, ub, eq_fn, ineq_le_fn)
        cand_cost = float(cost_fn(x_cand)) if np.isfinite(cand_res) else float("inf")
        if (base_res > residual_tol and cand_res <= residual_tol) or (
            cand_res <= residual_tol and cand_cost <= base_cost + 1e-9
        ):
            return PolishResult(x_cand, cand_cost, cand_res, True, "SLSQP", "verified")
    except Exception:
        pass

    tc_cons = []
    if eq_fn is not None:
        tc_cons.append(NonlinearConstraint(eq_fn, 0.0, 0.0))
    if ineq_le_fn is not None:
        tc_cons.append(NonlinearConstraint(ineq_le_fn, -np.inf, 0.0))

    try:
        res_tc = minimize(
            cost_fn, x0, method="trust-constr", bounds=bounds, constraints=tc_cons,
            options={"gtol": 1e-8, "xtol": 1e-9, "maxiter": maxiter},
        )
        x_tc = np.asarray(res_tc.x, dtype=float)
        tc_res = exact_physics_residual(x_tc, lb, ub, eq_fn, ineq_le_fn)
        tc_cost = float(cost_fn(x_tc)) if np.isfinite(tc_res) else float("inf")
        if (base_res > residual_tol and tc_res <= residual_tol) or (
            tc_res <= residual_tol and tc_cost <= base_cost + 1e-9
        ):
            return PolishResult(x_tc, tc_cost, tc_res, True, "trust-constr", "verified")
        reason = f"rollback: trust-constr residual={tc_res:.2e}, cost={tc_cost:.6g}"
    except Exception as exc:
        reason = f"rollback: trust-constr exception ({exc})"

    return PolishResult(x0, base_cost, base_res, False, "rollback_milp", reason)


@dataclass(frozen=True)
class SCCBlock:
    nodes: tuple[str, ...]
    is_cyclic: bool
    tear_edges: tuple[tuple[str, str], ...]
    execution_order: tuple[str, ...]


@dataclass(frozen=True)
class WegsteinResult:
    x: np.ndarray
    residual_inf: float
    iterations: int
    converged: bool


def tarjan_scc_topological(adj: Mapping[str, Sequence[str]]) -> list[list[str]]:
    nodes = set(adj.keys())
    for dsts in adj.values():
        nodes.update(dsts)

    index = 0
    indices: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    stack: list[str] = []
    on_stack: set[str] = set()
    sccs_rev: list[list[str]] = []

    def strongconnect(v: str) -> None:
        nonlocal index
        indices[v] = lowlink[v] = index
        index += 1
        stack.append(v)
        on_stack.add(v)
        for w in adj.get(v, ()):
            if w not in indices:
                strongconnect(w)
                lowlink[v] = min(lowlink[v], lowlink[w])
            elif w in on_stack:
                lowlink[v] = min(lowlink[v], indices[w])
        if lowlink[v] == indices[v]:
            comp: list[str] = []
            while True:
                w = stack.pop()
                on_stack.remove(w)
                comp.append(w)
                if w == v:
                    break
            sccs_rev.append(comp)

    for node in sorted(nodes):
        if node not in indices:
            strongconnect(node)
    return list(reversed(sccs_rev))


def _kahn_topo_order(nodes: set[str], edges: set[tuple[str, str]]) -> list[str] | None:
    indeg = {u: 0 for u in nodes}
    out_adj: dict[str, list[str]] = {u: [] for u in nodes}
    for u, v in edges:
        out_adj[u].append(v)
        indeg[v] += 1
    q = deque(sorted(u for u, d in indeg.items() if d == 0))
    order: list[str] = []
    while q:
        u = q.popleft()
        order.append(u)
        for v in out_adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    return order if len(order) == len(nodes) else None


def partition_and_tear_flowsheet(
    adj: Mapping[str, Sequence[str]],
    edge_weights: Mapping[tuple[str, str], float] | None = None,
) -> list[SCCBlock]:
    weights = edge_weights or {}
    blocks: list[SCCBlock] = []
    for comp in tarjan_scc_topological(adj):
        node_set = set(comp)
        sub_edges = {(u, v) for u in comp for v in adj.get(u, ()) if v in node_set}
        has_self_loop = any(u == v for u, v in sub_edges)
        is_cyclic = len(comp) > 1 or has_self_loop
        if not is_cyclic:
            blocks.append(SCCBlock(tuple(comp), False, (), tuple(comp)))
            continue

        remaining = set(sub_edges)
        tears: list[tuple[str, str]] = []
        for u, v in sorted(list(remaining)):
            if u == v:
                remaining.remove((u, v))
                tears.append((u, v))

        while True:
            order = _kahn_topo_order(node_set, remaining)
            if order is not None:
                break
            in_deg = {u: 0 for u in node_set}
            out_deg = {u: 0 for u in node_set}
            for u, v in remaining:
                out_deg[u] += 1
                in_deg[v] += 1
            best_edge = min(
                remaining,
                key=lambda e: (weights.get(e, 1.0) / max(1, in_deg[e[0]] * out_deg[e[1]]), e),
            )
            remaining.remove(best_edge)
            tears.append(best_edge)

        blocks.append(SCCBlock(tuple(comp), True, tuple(tears), tuple(order)))
    return blocks


def wegstein_accelerate(
    eval_tear_fn: Callable[[np.ndarray], np.ndarray],
    x0: np.ndarray,
    tol: float = 1e-6,
    max_iter: int = 100,
    q_min: float = -5.0,
    q_max: float = 0.5,
    lb: np.ndarray | None = None,
    ub: np.ndarray | None = None,
    delay_steps: int = 1,
) -> WegsteinResult:
    x_prev = np.asarray(x0, dtype=float).copy()
    if lb is not None or ub is not None:
        x_prev = np.clip(x_prev, lb, ub)
    g_prev = np.asarray(eval_tear_fn(x_prev), dtype=float)
    res = float(np.max(np.abs(g_prev - x_prev)))
    if res <= tol:
        return WegsteinResult(g_prev, res, 1, True)

    x_curr = g_prev.copy()
    if lb is not None or ub is not None:
        x_curr = np.clip(x_curr, lb, ub)

    for it in range(2, max_iter + 1):
        g_curr = np.asarray(eval_tear_fn(x_curr), dtype=float)
        res = float(np.max(np.abs(g_curr - x_curr)))
        if res <= tol:
            return WegsteinResult(g_curr, res, it, True)
        if it <= delay_steps + 1:
            x_next = g_curr.copy()
        else:
            dx = x_curr - x_prev
            dg = g_curr - g_prev
            q = np.zeros_like(x_curr)
            active = np.abs(dx) > 1e-12
            if np.any(active):
                slope = np.zeros_like(x_curr)
                slope[active] = dg[active] / dx[active]
                denom = slope - 1.0
                safe = active & (np.abs(denom) > 1e-9)
                q[safe] = np.clip(slope[safe] / denom[safe], q_min, q_max)
            x_next = q * x_curr + (1.0 - q) * g_curr
        if lb is not None or ub is not None:
            x_next = np.clip(x_next, lb, ub)
        x_prev, g_prev = x_curr, g_curr
        x_curr = x_next

    return WegsteinResult(x_curr, res, max_iter, False)
