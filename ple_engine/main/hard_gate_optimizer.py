"""Hard-Gate Constrained Optimizer: HC4Revise Interval Contractor, Elastic Nonlinear IIS, MaxFS & Exact-Penalty Solver.

Pure-Python core (zero mandatory third-party dependencies) with optional NumPy/SciPy
acceleration when installed inside the container. Designed for PLE's multiplicative
hard-gate scoring (G = 1 iff all hard constraints are satisfied, else total score = 0).

Core components:
1. Interval & HC4Revise: Sound interval arithmetic and forward-backward DAG contraction
   to prune variable domains or prove infeasibility immediately before numerical search.
2. Elastic-Filtered Nonlinear IIS Diagnoser: Identifies a minimal Irreducible Inconsistent
   Subsystem (IIS) from an infeasible constraint set via L1 elastic relaxation + deletion filter.
3. Reweighted-L1 MaxFS Fallback: Iteratively reweighted L1 approximation of L0 minimization
   to identify a Maximum Feasible Subsystem (MaxFS) when all constraints cannot hold together.
4. HardGateOptimizer: Phase-I (hard-gate feasibility unlock, G=1) -> Phase-II (exact L1
   penalty objective minimization preserving G=1) with bounded evaluations and wall-clock guards.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Callable, Mapping, Sequence

try:  # Optional acceleration if SciPy is available in container
    from scipy.optimize import minimize as _scipy_minimize  # type: ignore
except Exception:  # pragma: no cover - pure-Python fallback path
    _scipy_minimize = None

INF = math.inf
_EPS = 1e-12


@dataclass(frozen=True, slots=True)
class Interval:
    """Closed real interval [lo, hi] supporting extended reals and empty sets."""

    lo: float
    hi: float

    @property
    def is_empty(self) -> bool:
        return math.isnan(self.lo) or math.isnan(self.hi) or self.lo > self.hi + 1e-15

    @property
    def width(self) -> float:
        if self.is_empty:
            return 0.0
        if math.isinf(self.lo) or math.isinf(self.hi):
            return INF
        return max(0.0, self.hi - self.lo)

    @property
    def midpoint(self) -> float:
        if self.is_empty:
            return math.nan
        if math.isinf(self.lo) and math.isinf(self.hi):
            return 0.0
        if math.isinf(self.lo):
            return self.hi - 1.0
        if math.isinf(self.hi):
            return self.lo + 1.0
        return 0.5 * (self.lo + self.hi)

    def contains(self, x: float) -> bool:
        return (not self.is_empty) and (self.lo - 1e-15 <= x <= self.hi + 1e-15)

    def intersect(self, other: Interval) -> Interval:
        if self.is_empty or other.is_empty:
            return EMPTY_INTERVAL
        lo = max(self.lo, other.lo)
        hi = min(self.hi, other.hi)
        if lo > hi + 1e-15:
            return EMPTY_INTERVAL
        if lo > hi:
            mid = 0.5 * (lo + hi)
            return Interval(mid, mid)
        return Interval(lo, hi)

    def hull(self, other: Interval) -> Interval:
        if self.is_empty:
            return other
        if other.is_empty:
            return self
        return Interval(min(self.lo, other.lo), max(self.hi, other.hi))

    def __add__(self, other: Interval) -> Interval:
        if self.is_empty or other.is_empty:
            return EMPTY_INTERVAL
        return Interval(self.lo + other.lo, self.hi + other.hi)

    def __sub__(self, other: Interval) -> Interval:
        if self.is_empty or other.is_empty:
            return EMPTY_INTERVAL
        return Interval(self.lo - other.hi, self.hi - other.lo)

    def __neg__(self) -> Interval:
        if self.is_empty:
            return EMPTY_INTERVAL
        return Interval(-self.hi, -self.lo)

    def __mul__(self, other: Interval) -> Interval:
        if self.is_empty or other.is_empty:
            return EMPTY_INTERVAL

        def _safe_mul(a: float, b: float) -> float:
            if a == 0.0 or b == 0.0:
                return 0.0
            return a * b

        prods = (
            _safe_mul(self.lo, other.lo),
            _safe_mul(self.lo, other.hi),
            _safe_mul(self.hi, other.lo),
            _safe_mul(self.hi, other.hi),
        )
        return Interval(min(prods), max(prods))

    def __truediv__(self, other: Interval) -> Interval:
        if self.is_empty or other.is_empty:
            return EMPTY_INTERVAL
        if other.lo <= 0.0 <= other.hi:
            # Zero lies inside divisor interval
            if other.lo == 0.0 and other.hi == 0.0:
                return EMPTY_INTERVAL
            if other.lo == 0.0:
                inv = Interval(1.0 / other.hi, INF)
                return self * inv
            if other.hi == 0.0:
                inv = Interval(-INF, 1.0 / other.lo)
                return self * inv
            return Interval(-INF, INF)
        inv = Interval(1.0 / other.hi, 1.0 / other.lo)
        return self * inv

    def pow_int(self, n: int) -> Interval:
        if self.is_empty:
            return EMPTY_INTERVAL
        if n == 0:
            return Interval(1.0, 1.0)
        if n < 0:
            return Interval(1.0, 1.0) / self.pow_int(-n)
        if n % 2 == 1:
            return Interval(self.lo ** n, self.hi ** n)
        # Even positive power
        a, b = self.lo ** n, self.hi ** n
        if self.lo <= 0.0 <= self.hi:
            return Interval(0.0, max(a, b))
        return Interval(min(a, b), max(a, b))

    def sqrt(self) -> Interval:
        if self.is_empty or self.hi < 0.0:
            return EMPTY_INTERVAL
        lo = math.sqrt(max(0.0, self.lo))
        hi = math.sqrt(self.hi) if not math.isinf(self.hi) else INF
        return Interval(lo, hi)

    def abs_iv(self) -> Interval:
        if self.is_empty:
            return EMPTY_INTERVAL
        if self.lo <= 0.0 <= self.hi:
            return Interval(0.0, max(abs(self.lo), abs(self.hi)))
        return Interval(min(abs(self.lo), abs(self.hi)), max(abs(self.lo), abs(self.hi)))


EMPTY_INTERVAL = Interval(1.0, -1.0)
ALL_REALS = Interval(-INF, INF)


# ---------------------------------------------------------------------------
# Expression DAG for HC4Revise
# ---------------------------------------------------------------------------


@dataclass
class ExprNode:
    """Expression AST node for sound interval forward/backward propagation."""

    op: str  # 'var', 'const', 'add', 'sub', 'mul', 'div', 'pow', 'sqrt', 'abs'
    value: str | float | int | None = None
    left: ExprNode | None = None
    right: ExprNode | None = None

    @staticmethod
    def var(name: str) -> ExprNode:
        return ExprNode("var", value=name)

    @staticmethod
    def const(val: float) -> ExprNode:
        return ExprNode("const", value=float(val))

    def __add__(self, other: ExprNode | float) -> ExprNode:
        rhs = other if isinstance(other, ExprNode) else ExprNode.const(other)
        return ExprNode("add", left=self, right=rhs)

    def __radd__(self, other: float) -> ExprNode:
        return ExprNode.const(other) + self

    def __sub__(self, other: ExprNode | float) -> ExprNode:
        rhs = other if isinstance(other, ExprNode) else ExprNode.const(other)
        return ExprNode("sub", left=self, right=rhs)

    def __rsub__(self, other: float) -> ExprNode:
        return ExprNode.const(other) - self

    def __mul__(self, other: ExprNode | float) -> ExprNode:
        rhs = other if isinstance(other, ExprNode) else ExprNode.const(other)
        return ExprNode("mul", left=self, right=rhs)

    def __rmul__(self, other: float) -> ExprNode:
        return ExprNode.const(other) * self

    def __truediv__(self, other: ExprNode | float) -> ExprNode:
        rhs = other if isinstance(other, ExprNode) else ExprNode.const(other)
        return ExprNode("div", left=self, right=rhs)

    def __pow__(self, exponent: int) -> ExprNode:
        if not isinstance(exponent, int):
            raise TypeError("HC4Revise pow requires an integer exponent")
        return ExprNode("pow", value=exponent, left=self)

    def sqrt(self) -> ExprNode:
        return ExprNode("sqrt", left=self)

    def abs(self) -> ExprNode:
        return ExprNode("abs", left=self)


@dataclass(frozen=True, slots=True)
class IntervalConstraint:
    """Constraint enforcing target.lo <= expr(x) <= target.hi."""

    name: str
    expr: ExprNode
    target: Interval


@dataclass(slots=True)
class HC4Result:
    domains: dict[str, Interval]
    feasible: bool
    proven_infeasible_by: str | None = None
    iterations: int = 0
    contractions: int = 0


def _eval_forward(
    node: ExprNode,
    domains: Mapping[str, Interval],
    cache: dict[int, Interval],
) -> Interval:
    nid = id(node)
    op = node.op
    if op == "var":
        iv = domains[str(node.value)]
    elif op == "const":
        v = float(node.value)  # type: ignore[arg-type]
        iv = Interval(v, v)
    elif op == "add":
        iv = _eval_forward(node.left, domains, cache) + _eval_forward(node.right, domains, cache)  # type: ignore[arg-type]
    elif op == "sub":
        iv = _eval_forward(node.left, domains, cache) - _eval_forward(node.right, domains, cache)  # type: ignore[arg-type]
    elif op == "mul":
        iv = _eval_forward(node.left, domains, cache) * _eval_forward(node.right, domains, cache)  # type: ignore[arg-type]
    elif op == "div":
        iv = _eval_forward(node.left, domains, cache) / _eval_forward(node.right, domains, cache)  # type: ignore[arg-type]
    elif op == "pow":
        iv = _eval_forward(node.left, domains, cache).pow_int(int(node.value))  # type: ignore[arg-type]
    elif op == "sqrt":
        iv = _eval_forward(node.left, domains, cache).sqrt()  # type: ignore[arg-type]
    elif op == "abs":
        iv = _eval_forward(node.left, domains, cache).abs_iv()  # type: ignore[arg-type]
    else:
        raise ValueError(f"Unsupported ExprNode op: {op}")
    cache[nid] = iv
    return iv


def _backward_project(
    node: ExprNode,
    target: Interval,
    domains: dict[str, Interval],
    cache: dict[int, Interval],
) -> tuple[bool, bool]:
    """Propagate target interval downward. Returns (feasible, changed)."""
    cur = cache[id(node)].intersect(target)
    if cur.is_empty:
        return False, True
    cache[id(node)] = cur
    op = node.op
    if op == "var":
        vname = str(node.value)
        old = domains[vname]
        new_iv = old.intersect(cur)
        if new_iv.is_empty:
            domains[vname] = EMPTY_INTERVAL
            return False, True
        changed = (new_iv.lo > old.lo + 1e-12) or (new_iv.hi < old.hi - 1e-12)
        domains[vname] = new_iv
        return True, changed
    if op == "const":
        return True, False

    if op == "add":
        l_iv, r_iv = cache[id(node.left)], cache[id(node.right)]  # type: ignore[arg-type]
        ok1, c1 = _backward_project(node.left, cur - r_iv, domains, cache)  # type: ignore[arg-type]
        if not ok1:
            return False, True
        ok2, c2 = _backward_project(node.right, cur - l_iv, domains, cache)  # type: ignore[arg-type]
        return ok2, c1 or c2

    if op == "sub":
        l_iv, r_iv = cache[id(node.left)], cache[id(node.right)]  # type: ignore[arg-type]
        ok1, c1 = _backward_project(node.left, cur + r_iv, domains, cache)  # type: ignore[arg-type]
        if not ok1:
            return False, True
        ok2, c2 = _backward_project(node.right, l_iv - cur, domains, cache)  # type: ignore[arg-type]
        return ok2, c1 or c2

    if op == "mul":
        l_iv, r_iv = cache[id(node.left)], cache[id(node.right)]  # type: ignore[arg-type]
        ok1, c1 = _backward_project(node.left, cur / r_iv, domains, cache)  # type: ignore[arg-type]
        if not ok1:
            return False, True
        ok2, c2 = _backward_project(node.right, cur / l_iv, domains, cache)  # type: ignore[arg-type]
        return ok2, c1 or c2

    if op == "div":
        l_iv, r_iv = cache[id(node.left)], cache[id(node.right)]  # type: ignore[arg-type]
        ok1, c1 = _backward_project(node.left, cur * r_iv, domains, cache)  # type: ignore[arg-type]
        if not ok1:
            return False, True
        ok2, c2 = _backward_project(node.right, l_iv / cur, domains, cache)  # type: ignore[arg-type]
        return ok2, c1 or c2

    if op == "pow":
        n = int(node.value)  # type: ignore[arg-type]
        child_iv = cache[id(node.left)]  # type: ignore[arg-type]
        if n == 0:
            return cur.contains(1.0), False
        if n < 0:
            inv_cur = Interval(1.0, 1.0) / cur
            # Project x^(-n) in inv_cur
            pos_n = -n
            if pos_n % 2 == 1:
                def _odd_root(v: float) -> float:
                    return math.copysign(abs(v) ** (1.0 / pos_n), v) if not math.isinf(v) else v
                proj = Interval(_odd_root(inv_cur.lo), _odd_root(inv_cur.hi))
            else:
                nonneg = inv_cur.intersect(Interval(0.0, INF))
                if nonneg.is_empty:
                    return False, True
                r_lo = nonneg.lo ** (1.0 / pos_n)
                r_hi = nonneg.hi ** (1.0 / pos_n) if not math.isinf(nonneg.hi) else INF
                pos_branch = child_iv.intersect(Interval(r_lo, r_hi))
                neg_branch = child_iv.intersect(Interval(-r_hi, -r_lo))
                proj = pos_branch.hull(neg_branch)
            return _backward_project(node.left, proj, domains, cache)  # type: ignore[arg-type]

        if n % 2 == 1:
            def _odd_root(v: float) -> float:
                return math.copysign(abs(v) ** (1.0 / n), v) if not math.isinf(v) else v
            proj = Interval(_odd_root(cur.lo), _odd_root(cur.hi))
        else:
            nonneg = cur.intersect(Interval(0.0, INF))
            if nonneg.is_empty:
                return False, True
            r_lo = nonneg.lo ** (1.0 / n)
            r_hi = nonneg.hi ** (1.0 / n) if not math.isinf(nonneg.hi) else INF
            pos_branch = child_iv.intersect(Interval(r_lo, r_hi))
            neg_branch = child_iv.intersect(Interval(-r_hi, -r_lo))
            proj = pos_branch.hull(neg_branch)
        return _backward_project(node.left, proj, domains, cache)  # type: ignore[arg-type]

    if op == "sqrt":
        nonneg = cur.intersect(Interval(0.0, INF))
        if nonneg.is_empty:
            return False, True
        proj = Interval(nonneg.lo * nonneg.lo, nonneg.hi * nonneg.hi if not math.isinf(nonneg.hi) else INF)
        return _backward_project(node.left, proj, domains, cache)  # type: ignore[arg-type]

    if op == "abs":
        child_iv = cache[id(node.left)]  # type: ignore[arg-type]
        nonneg = cur.intersect(Interval(0.0, INF))
        if nonneg.is_empty:
            return False, True
        pos_branch = child_iv.intersect(nonneg)
        neg_branch = child_iv.intersect(-nonneg)
        proj = pos_branch.hull(neg_branch)
        return _backward_project(node.left, proj, domains, cache)  # type: ignore[arg-type]

    return True, False


def hc4_revise(
    domains: Mapping[str, Interval],
    constraints: Sequence[IntervalConstraint],
    max_iters: int = 50,
    min_rel_shrink: float = 1e-6,
) -> HC4Result:
    """Run HC4Revise fixed-point interval contraction over constraints."""
    dom = dict(domains)
    for k, iv in dom.items():
        if iv.is_empty:
            return HC4Result(dom, False, proven_infeasible_by=f"initial_domain:{k}")

    contractions = 0
    iters = 0
    for it in range(1, max_iters + 1):
        iters = it
        any_significant = False
        for c in constraints:
            before_widths = {k: v.width for k, v in dom.items()}
            cache: dict[int, Interval] = {}
            fwd = _eval_forward(c.expr, dom, cache)
            if fwd.intersect(c.target).is_empty:
                return HC4Result(dom, False, proven_infeasible_by=c.name, iterations=iters, contractions=contractions)
            ok, changed = _backward_project(c.expr, c.target, dom, cache)
            if not ok:
                return HC4Result(dom, False, proven_infeasible_by=c.name, iterations=iters, contractions=contractions)
            if changed:
                contractions += 1
                for k, old_w in before_widths.items():
                    new_w = dom[k].width
                    if math.isinf(old_w) and not math.isinf(new_w):
                        any_significant = True
                    elif old_w > 0.0 and not math.isinf(old_w):
                        if (old_w - new_w) / max(1.0, old_w) > min_rel_shrink:
                            any_significant = True
        if not any_significant:
            break
    return HC4Result(dom, True, proven_infeasible_by=None, iterations=iters, contractions=contractions)


# ---------------------------------------------------------------------------
# Nonlinear Constraint Evaluation, Elastic IIS, Reweighted-L1 MaxFS, Phase-II
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class HardConstraint:
    """Constraint g(x) <= 0 (or |g(x)| <= eq_tol if equality=True)."""

    name: str
    fn: Callable[[Mapping[str, float]], float]
    equality: bool = False
    eq_tol: float = 1e-6
    scale: float = 1.0

    def violation(self, x: Mapping[str, float]) -> float:
        val = float(self.fn(x))
        if math.isnan(val) or math.isinf(val):
            return 1e12
        sc = max(1e-12, abs(self.scale))
        if self.equality:
            return max(0.0, abs(val) - self.eq_tol) / sc
        return max(0.0, val) / sc


def _clamp_point(
    x: Mapping[str, float],
    bounds: Mapping[str, tuple[float, float]],
) -> dict[str, float]:
    out: dict[str, float] = {}
    for k, (lo, hi) in bounds.items():
        v = float(x.get(k, 0.5 * (lo + hi)))
        if v < lo:
            v = lo
        elif v > hi:
            v = hi
        out[k] = v
    return out


def _pattern_search_minimize(
    obj_fn: Callable[[dict[str, float]], float],
    bounds: Mapping[str, tuple[float, float]],
    x0: Mapping[str, float] | None = None,
    max_evals: int = 800,
    tol: float = 1e-8,
    time_limit_sec: float = 5.0,
) -> tuple[dict[str, float], float, int]:
    """Bounded derivative-free coordinate pattern search with optional SciPy polish."""
    keys = list(bounds.keys())
    if not keys:
        val = float(obj_fn({}))
        return {}, val, 1

    start_t = time.monotonic()
    cur = _clamp_point(x0 or {k: 0.5 * (bounds[k][0] + bounds[k][1]) for k in keys}, bounds)
    best_x = dict(cur)
    best_val = float(obj_fn(best_x))
    evals = 1

    if _scipy_minimize is not None and len(keys) <= 32:
        try:
            bnds = [bounds[k] for k in keys]
            x0_vec = [best_x[k] for k in keys]

            def _vec_obj(vec: Sequence[float]) -> float:
                nonlocal evals
                evals += 1
                return float(obj_fn({k: float(v) for k, v in zip(keys, vec)}))

            res = _scipy_minimize(
                _vec_obj,
                x0_vec,
                method="Powell",
                bounds=bnds,
                options={"maxfev": max(50, max_evals // 2), "ftol": tol, "xtol": tol},
            )
            cand = _clamp_point({k: float(v) for k, v in zip(keys, res.x)}, bounds)
            cand_val = float(obj_fn(cand))
            evals += 1
            if cand_val < best_val:
                best_x, best_val = cand, cand_val
        except Exception:
            pass

    steps = {k: max(1e-6, 0.25 * (bounds[k][1] - bounds[k][0])) for k in keys}
    while evals < max_evals and (time.monotonic() - start_t) < time_limit_sec:
        improved = False
        for k in keys:
            lo, hi = bounds[k]
            st = steps[k]
            if st <= tol * max(1.0, hi - lo):
                continue
            for direction in (1.0, -1.0):
                if evals >= max_evals or (time.monotonic() - start_t) >= time_limit_sec:
                    break
                cand_v = min(hi, max(lo, best_x[k] + direction * st))
                if abs(cand_v - best_x[k]) <= 1e-15:
                    continue
                trial = dict(best_x)
                trial[k] = cand_v
                val = float(obj_fn(trial))
                evals += 1
                if val + 1e-12 < best_val:
                    best_x = trial
                    best_val = val
                    improved = True
                    break
        if not improved:
            max_step = 0.0
            for k in keys:
                steps[k] *= 0.5
                max_step = max(max_step, steps[k] / max(1.0, bounds[k][1] - bounds[k][0]))
            if max_step < tol:
                break
    return best_x, best_val, evals


def _solve_elastic_feasibility(
    bounds: Mapping[str, tuple[float, float]],
    constraints: Sequence[HardConstraint],
    weights: Sequence[float] | None = None,
    x0: Mapping[str, float] | None = None,
    max_evals: int = 600,
    time_limit_sec: float = 3.0,
) -> tuple[dict[str, float], dict[str, float], float]:
    """Minimize weighted L1 elastic violation sum_i w_i * violation_i(x)."""
    w = list(weights) if weights is not None else [1.0] * len(constraints)

    def _elastic_obj(x: dict[str, float]) -> float:
        return sum(wi * c.violation(x) for wi, c in zip(w, constraints))

    best_x, best_val, _ = _pattern_search_minimize(
        _elastic_obj, bounds, x0=x0, max_evals=max_evals, time_limit_sec=time_limit_sec
    )
    viols = {c.name: c.violation(best_x) for c in constraints}
    return best_x, viols, best_val


@dataclass(slots=True)
class IISDiagnosis:
    feasible: bool
    iis_names: list[str]
    residual_violations: dict[str, float]
    best_point: dict[str, float]


def diagnose_iis(
    bounds: Mapping[str, tuple[float, float]],
    constraints: Sequence[HardConstraint],
    x0: Mapping[str, float] | None = None,
    feas_tol: float = 1e-6,
    max_evals_per_check: int = 400,
    time_limit_sec: float = 10.0,
) -> IISDiagnosis:
    """Elastic-Filtered Nonlinear IIS Diagnoser (deletion filter over infeasible set)."""
    start_t = time.monotonic()
    best_x, viols, total_v = _solve_elastic_feasibility(
        bounds, constraints, x0=x0, max_evals=max_evals_per_check, time_limit_sec=min(2.0, time_limit_sec)
    )
    if max(viols.values(), default=0.0) <= feas_tol:
        return IISDiagnosis(True, [], viols, best_x)

    active = list(constraints)
    # Deletion filter: remove constraint c if remaining set is still infeasible
    for c in list(constraints):
        if (time.monotonic() - start_t) >= time_limit_sec or len(active) <= 1:
            break
        subset = [item for item in active if item.name != c.name]
        _, sub_viols, _ = _solve_elastic_feasibility(
            bounds, subset, x0=best_x, max_evals=max_evals_per_check, time_limit_sec=1.0
        )
        if max(sub_viols.values(), default=0.0) > feas_tol:
            active = subset

    return IISDiagnosis(
        feasible=False,
        iis_names=[c.name for c in active],
        residual_violations=viols,
        best_point=best_x,
    )


@dataclass(slots=True)
class MaxFSResult:
    satisfied_names: list[str]
    violated_names: list[str]
    point: dict[str, float]
    violations: dict[str, float]


def solve_maxfs(
    bounds: Mapping[str, tuple[float, float]],
    constraints: Sequence[HardConstraint],
    x0: Mapping[str, float] | None = None,
    feas_tol: float = 1e-6,
    reweight_rounds: int = 4,
    eps: float = 1e-3,
    max_evals_per_round: int = 400,
) -> MaxFSResult:
    """Reweighted-L1 MaxFS fallback approximating L0 minimization of violated constraints."""
    weights = [1.0] * len(constraints)
    best_sat: list[str] = []
    best_viol: list[str] = [c.name for c in constraints]
    best_x = _clamp_point(x0 or {}, bounds)
    best_viols: dict[str, float] = {c.name: c.violation(best_x) for c in constraints}
    cur_x = best_x

    for _ in range(max(1, reweight_rounds)):
        cur_x, viols, _ = _solve_elastic_feasibility(
            bounds, constraints, weights=weights, x0=cur_x, max_evals=max_evals_per_round
        )
        sat = [c.name for c in constraints if viols[c.name] <= feas_tol]
        unsat = [c.name for c in constraints if viols[c.name] > feas_tol]
        if len(sat) > len(best_sat):
            best_sat, best_viol, best_x, best_viols = sat, unsat, dict(cur_x), dict(viols)
        if not unsat:
            break
        weights = [1.0 / (viols[c.name] + eps) for c in constraints]

    return MaxFSResult(best_sat, best_viol, best_x, best_viols)


@dataclass(slots=True)
class OptimizationResult:
    feasible: bool
    hard_gate_g: int  # 1 iff all hard constraints pass, else 0
    point: dict[str, float]
    objective_value: float
    max_violation: float
    violations: dict[str, float]
    evals: int
    iis: IISDiagnosis | None = None
    maxfs: MaxFSResult | None = None
    hc4: HC4Result | None = None
    notes: list[str] = field(default_factory=list)


class HardGateOptimizer:
    """Phase-I (G=1 feasibility unlock) -> Phase-II (exact L1 penalty optimization)."""

    def __init__(
        self,
        feas_tol: float = 1e-6,
        penalty_schedule: Sequence[float] = (10.0, 100.0, 1_000.0, 10_000.0),
        max_evals_per_phase: int = 800,
        time_limit_sec: float = 15.0,
    ) -> None:
        self.feas_tol = feas_tol
        self.penalty_schedule = tuple(penalty_schedule)
        self.max_evals_per_phase = max_evals_per_phase
        self.time_limit_sec = time_limit_sec

    def solve(
        self,
        bounds: Mapping[str, tuple[float, float]],
        objective: Callable[[Mapping[str, float]], float],
        constraints: Sequence[HardConstraint],
        interval_constraints: Sequence[IntervalConstraint] | None = None,
        x0: Mapping[str, float] | None = None,
    ) -> OptimizationResult:
        start_t = time.monotonic()
        notes: list[str] = []
        work_bounds = dict(bounds)
        hc4_res: HC4Result | None = None

        # Step 0: Optional HC4Revise sound domain contraction / infeasibility certificate
        if interval_constraints:
            iv_dom = {k: Interval(lo, hi) for k, (lo, hi) in work_bounds.items()}
            hc4_res = hc4_revise(iv_dom, interval_constraints)
            if not hc4_res.feasible:
                pt = _clamp_point(x0 or {}, work_bounds)
                viols = {c.name: c.violation(pt) for c in constraints}
                notes.append(f"HC4Revise proved infeasibility via {hc4_res.proven_infeasible_by}")
                return OptimizationResult(
                    feasible=False,
                    hard_gate_g=0,
                    point=pt,
                    objective_value=float(objective(pt)),
                    max_violation=max(viols.values(), default=INF),
                    violations=viols,
                    evals=0,
                    hc4=hc4_res,
                    notes=notes,
                )
            for k, iv in hc4_res.domains.items():
                if k in work_bounds and not math.isinf(iv.lo) and not math.isinf(iv.hi):
                    work_bounds[k] = (iv.lo, iv.hi)

        # Step 1 (Phase I): Unlock hard gate G=1 via pure L1 elastic feasibility
        cur_x, viols, _ = _solve_elastic_feasibility(
            work_bounds,
            constraints,
            x0=x0,
            max_evals=self.max_evals_per_phase,
            time_limit_sec=max(1.0, self.time_limit_sec * 0.35),
        )
        total_evals = self.max_evals_per_phase
        max_v = max(viols.values(), default=0.0)

        if max_v > self.feas_tol:
            iis = diagnose_iis(work_bounds, constraints, x0=cur_x, feas_tol=self.feas_tol, time_limit_sec=3.0)
            maxfs = solve_maxfs(work_bounds, constraints, x0=cur_x, feas_tol=self.feas_tol)
            notes.append(f"Phase I infeasible (max_violation={max_v:.3e}); IIS={iis.iis_names}")
            return OptimizationResult(
                feasible=False,
                hard_gate_g=0,
                point=cur_x,
                objective_value=float(objective(cur_x)),
                max_violation=max_v,
                violations=viols,
                evals=total_evals,
                iis=iis,
                maxfs=maxfs,
                hc4=hc4_res,
                notes=notes,
            )

        # Step 2 (Phase II): Exact L1 penalty minimization preserving G=1
        best_feasible_x = dict(cur_x)
        best_feasible_obj = float(objective(best_feasible_x))
        best_feasible_viols = dict(viols)

        for rho in self.penalty_schedule:
            rem_t = self.time_limit_sec - (time.monotonic() - start_t)
            if rem_t <= 0.2:
                break

            def _penalized(x: dict[str, float], _rho: float = rho) -> float:
                pen = sum(c.violation(x) for c in constraints)
                return float(objective(x)) + _rho * pen

            cand_x, _, ev = _pattern_search_minimize(
                _penalized,
                work_bounds,
                x0=best_feasible_x,
                max_evals=self.max_evals_per_phase,
                time_limit_sec=min(rem_t, 3.0),
            )
            total_evals += ev
            cand_viols = {c.name: c.violation(cand_x) for c in constraints}
            cand_max_v = max(cand_viols.values(), default=0.0)
            cand_obj = float(objective(cand_x))
            if cand_max_v <= self.feas_tol and cand_obj < best_feasible_obj:
                best_feasible_x = cand_x
                best_feasible_obj = cand_obj
                best_feasible_viols = cand_viols

        return OptimizationResult(
            feasible=True,
            hard_gate_g=1,
            point=best_feasible_x,
            objective_value=best_feasible_obj,
            max_violation=max(best_feasible_viols.values(), default=0.0),
            violations=best_feasible_viols,
            evals=total_evals,
            hc4=hc4_res,
            notes=notes,
        )
