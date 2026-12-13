"""MARCO-Lite Cost-Weighted Hitting-Set MCS Master + Perspective Cuts & Trust-Region KKT Polish."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping, Sequence
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, lsq_linear, milp, minimize

ConsistencyOracle = Callable[[frozenset[str]], bool]
MUSExtractor = Callable[[Sequence[str], Sequence[str]], Sequence[str]]
HW_EXP = 1.852
ScalarFn = Callable[[np.ndarray], float]
VectorFn = Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True)
class MCSRepairPlan:
    repair_ids: tuple[str, ...]
    total_cost: float
    discovered_mus_count: int
    master_solves: int


def enumerate_mcs_repair_plans(
    candidate_costs: Mapping[str, float],
    background_ids: Sequence[str],
    is_consistent: ConsistencyOracle,
    extract_mus: MUSExtractor,
    top_k: int = 3,
    max_iterations: int = 32,
) -> list[MCSRepairPlan]:
    """MARCO-Lite implicit hitting-set master returning top-K minimum-cost global feasibility MCS plans."""
    bg_set = frozenset(background_ids)
    cands = sorted(cid for cid in candidate_costs if cid not in bg_set)
    if not cands:
        return []
    if any(candidate_costs[cid] <= 0.0 for cid in cands):
        raise ValueError("All candidate expansion costs must be strictly positive.")
    if is_consistent(bg_set | frozenset(cands)) or not is_consistent(bg_set):
        return []

    idx = {cid: i for i, cid in enumerate(cands)}
    n = len(cands)
    c_vec = np.array([float(candidate_costs[cid]) for cid in cands], dtype=float)
    integrality = np.ones(n, dtype=int)
    bounds = Bounds(np.zeros(n), np.ones(n))

    initial_mus = tuple(extract_mus(background_ids, cands))
    if not initial_mus:
        return []

    muses: list[tuple[str, ...]] = [initial_mus]
    no_goods: list[tuple[str, ...]] = []
    plans: list[MCSRepairPlan] = []
    master_solves = 0

    for _ in range(max_iterations):
        if len(plans) >= top_k:
            break
        num_rows = len(muses) + len(no_goods)
        a_mat = np.zeros((num_rows, n), dtype=float)
        lb = np.empty(num_rows, dtype=float)
        ub = np.empty(num_rows, dtype=float)
        row = 0
        for mus in muses:
            for cid in mus:
                if cid in idx:
                    a_mat[row, idx[cid]] = 1.0
            lb[row], ub[row] = 1.0, np.inf
            row += 1
        for mcs in no_goods:
            for cid in mcs:
                a_mat[row, idx[cid]] = 1.0
            lb[row], ub[row] = -np.inf, float(len(mcs) - 1)
            row += 1

        master_solves += 1
        res = milp(c=c_vec, integrality=integrality, bounds=bounds, constraints=LinearConstraint(a_mat, lb, ub))
        if not res.success or res.x is None:
            break

        chosen = tuple(cands[i] for i in range(n) if res.x[i] > 0.5)
        chosen_set = frozenset(chosen)
        remaining = [cid for cid in cands if cid not in chosen_set]

        if is_consistent(bg_set | frozenset(remaining)):
            plans.append(MCSRepairPlan(chosen, float(res.fun), len(muses), master_solves))
            no_goods.append(chosen)
        else:
            new_mus = tuple(extract_mus(background_ids, remaining))
            if not new_mus or new_mus in muses:
                break
            muses.append(new_mus)

    return plans


@dataclass(frozen=True)
class PerspectiveCut:
    pipe_id: str
    item_id: str
    q_star_m3_s: float
    exact_hf_m: float
    slope_q: float
    intercept_z: float

    def as_milp_row(self, n_vars: int, idx_hf: int, idx_q: int, idx_z: int) -> tuple[np.ndarray, float, float]:
        row = np.zeros(n_vars, dtype=float)
        row[idx_hf] = -1.0
        row[idx_q] = self.slope_q
        row[idx_z] = self.intercept_z
        return row, -np.inf, 0.0


@dataclass(frozen=True)
class KKTSensitivity:
    constraint_name: str
    raw_multiplier: float
    tolerance_scale: float
    normalized_shadow_price: float
    residual_at_opt: float


@dataclass(frozen=True)
class TrustRegionPolishResult:
    x: np.ndarray
    cost: float
    max_residual: float
    accepted: bool
    shrinks_used: int
    top_kkt_drivers: tuple[KKTSensitivity, ...]
    reason: str


def perspective_hazen_williams_cut(pipe_id: str, item_id: str, k_coeff: float, q_star_m3_s: float) -> PerspectiveCut:
    """Zero-binary supporting perspective hyperplane at q_star >= 0 for convex Hazen-Williams head loss."""
    q_s = max(0.0, float(q_star_m3_s))
    if q_s == 0.0:
        return PerspectiveCut(pipe_id, item_id, 0.0, 0.0, 0.0, 0.0)
    hf_exact = k_coeff * (q_s**HW_EXP)
    slope_q = HW_EXP * k_coeff * (q_s ** (HW_EXP - 1.0))
    intercept_z = -(HW_EXP - 1.0) * hf_exact
    return PerspectiveCut(pipe_id, item_id, q_s, hf_exact, slope_q, intercept_z)


def _finite_diff_grad(fn: ScalarFn, x: np.ndarray, eps: float = 1e-7) -> np.ndarray:
    grad = np.zeros(x.size, dtype=float)
    for j in range(x.size):
        h = eps * max(1.0, abs(x[j]))
        xp, xm = x.copy(), x.copy()
        xp[j] += h
        xm[j] -= h
        grad[j] = (fn(xp) - fn(xm)) / (2.0 * h)
    return grad


def _finite_diff_jac(fn: VectorFn, x: np.ndarray, eps: float = 1e-7) -> np.ndarray:
    f0 = np.asarray(fn(x), dtype=float)
    jac = np.zeros((f0.size, x.size), dtype=float)
    for j in range(x.size):
        h = eps * max(1.0, abs(x[j]))
        xp, xm = x.copy(), x.copy()
        xp[j] += h
        xm[j] -= h
        jac[:, j] = (np.asarray(fn(xp), dtype=float) - np.asarray(fn(xm), dtype=float)) / (2.0 * h)
    return jac


def _exact_residual(x: np.ndarray, lb: np.ndarray, ub: np.ndarray, eq_fn: VectorFn | None, ineq_le_fn: VectorFn | None) -> float:
    if not np.all(np.isfinite(x)):
        return float("inf")
    vals = [float(np.max(np.maximum(0.0, lb - x))), float(np.max(np.maximum(0.0, x - ub)))]
    if eq_fn is not None:
        ev = np.asarray(eq_fn(x), dtype=float)
        vals.append(float(np.max(np.abs(ev))) if ev.size else 0.0)
    if ineq_le_fn is not None:
        iv = np.asarray(ineq_le_fn(x), dtype=float)
        vals.append(float(np.max(np.maximum(0.0, iv))) if iv.size else 0.0)
    return max(vals)


def _estimate_kkt_sensitivities(
    x: np.ndarray, lb: np.ndarray, ub: np.ndarray, cost_fn: ScalarFn,
    eq_fn: VectorFn | None, ineq_le_fn: VectorFn | None,
    ineq_names: Sequence[str], ineq_scales: Sequence[float],
    active_tol: float = 1e-4, top_n: int = 3,
) -> tuple[KKTSensitivity, ...]:
    if ineq_le_fn is None or not ineq_names:
        return ()
    ineq_vals = np.asarray(ineq_le_fn(x), dtype=float)
    active_idx = [i for i, v in enumerate(ineq_vals) if abs(v) <= active_tol or v > 0.0]
    if not active_idx:
        return ()
    grad_f = _finite_diff_grad(cost_fn, x)
    cols: list[np.ndarray] = []
    lb_m: list[float] = []
    ub_m: list[float] = []
    if eq_fn is not None:
        j_eq = _finite_diff_jac(eq_fn, x)
        for r in range(j_eq.shape[0]):
            cols.append(j_eq[r])
            lb_m.append(-np.inf)
            ub_m.append(np.inf)
    mu_start = len(cols)
    j_ineq = _finite_diff_jac(ineq_le_fn, x)
    for i in active_idx:
        cols.append(j_ineq[i])
        lb_m.append(0.0)
        ub_m.append(np.inf)
    for j in range(x.size):
        if ub[j] - x[j] <= active_tol:
            e_j = np.zeros(x.size)
            e_j[j] = 1.0
            cols.append(e_j)
            lb_m.append(0.0)
            ub_m.append(np.inf)
        if x[j] - lb[j] <= active_tol:
            e_j = np.zeros(x.size)
            e_j[j] = -1.0
            cols.append(e_j)
            lb_m.append(0.0)
            ub_m.append(np.inf)
    sol = lsq_linear(np.column_stack(cols), -grad_f, bounds=(np.array(lb_m), np.array(ub_m)))
    mu_vals = sol.x[mu_start : mu_start + len(active_idx)]
    ranked = [
        KKTSensitivity(ineq_names[i], float(mu), float(ineq_scales[i]), float(abs(mu) * ineq_scales[i]), float(ineq_vals[i]))
        for i, mu in zip(active_idx, mu_vals)
    ]
    ranked.sort(key=lambda s: s.normalized_shadow_price, reverse=True)
    return tuple(ranked[:top_n])


def trust_region_nlp_polish_with_kkt(
    x_milp: np.ndarray, lb: np.ndarray, ub: np.ndarray, cost_fn: ScalarFn,
    eq_fn: VectorFn | None = None, ineq_le_fn: VectorFn | None = None,
    ineq_names: Sequence[str] = (), ineq_scales: Sequence[float] = (),
    initial_radius_frac: float = 0.25, max_shrinks: int = 3,
    residual_tol: float = 1e-6, maxiter: int = 150,
) -> TrustRegionPolishResult:
    """Shrinking trust-region SLSQP polish around MILP incumbent with KKT shadow-price ranking."""
    x0 = np.clip(np.asarray(x_milp, dtype=float), lb, ub)
    base_cost = float(cost_fn(x0))
    base_res = _exact_residual(x0, lb, ub, eq_fn, ineq_le_fn)
    span = np.where(np.isfinite(ub - lb), ub - lb, np.maximum(1.0, np.abs(x0)))
    radius = initial_radius_frac * np.maximum(span, 1e-6)
    slsqp_cons: list[dict] = []
    if eq_fn is not None:
        slsqp_cons.append({"type": "eq", "fun": eq_fn})
    if ineq_le_fn is not None:
        slsqp_cons.append({"type": "ineq", "fun": lambda x: -np.asarray(ineq_le_fn(x), dtype=float)})

    last_reason = "no_step_evaluated"
    for shrink in range(max_shrinks + 1):
        tr_lb = np.maximum(lb, x0 - radius)
        tr_ub = np.minimum(ub, x0 + radius)
        try:
            res = minimize(cost_fn, x0, method="SLSQP", bounds=Bounds(tr_lb, tr_ub), constraints=slsqp_cons, options={"ftol": 1e-9, "maxiter": maxiter})
            x_cand = np.asarray(res.x, dtype=float)
            cand_res = _exact_residual(x_cand, lb, ub, eq_fn, ineq_le_fn)
            cand_cost = float(cost_fn(x_cand)) if np.isfinite(cand_res) else float("inf")
            if (base_res > residual_tol and cand_res <= residual_tol) or (cand_res <= residual_tol and cand_cost <= base_cost + 1e-9):
                drivers = _estimate_kkt_sensitivities(x_cand, lb, ub, cost_fn, eq_fn, ineq_le_fn, ineq_names, ineq_scales)
                return TrustRegionPolishResult(x_cand, cand_cost, cand_res, True, shrink, drivers, "accepted_within_trust_region")
            last_reason = f"shrink={shrink}: residual={cand_res:.2e}, cost={cand_cost:.6g}"
        except Exception as exc:
            last_reason = f"shrink={shrink}: slsqp_exception ({exc})"
        radius *= 0.5

    drivers = _estimate_kkt_sensitivities(x0, lb, ub, cost_fn, eq_fn, ineq_le_fn, ineq_names, ineq_scales) if base_res <= residual_tol else ()
    return TrustRegionPolishResult(x0, base_cost, base_res, False, max_shrinks, drivers, f"rollback_milp ({last_reason})")


@dataclass(frozen=True)
class Interval:
    """Moore interval enclosure [lo, hi] with 1-ULP outward rounding for soundness."""
    lo: float
    hi: float

    def __post_init__(self) -> None:
        if not (np.isfinite(self.lo) and np.isfinite(self.hi)) or self.lo > self.hi:
            raise ValueError(f"Invalid interval [{self.lo}, {self.hi}]")

    @staticmethod
    def _widen(lo: float, hi: float) -> Interval:
        return Interval(float(np.nextafter(lo, -np.inf)), float(np.nextafter(hi, np.inf)))

    def __add__(self, other: Interval | float) -> Interval:
        o = other if isinstance(other, Interval) else Interval(float(other), float(other))
        return self._widen(self.lo + o.lo, self.hi + o.hi)

    def __sub__(self, other: Interval | float) -> Interval:
        o = other if isinstance(other, Interval) else Interval(float(other), float(other))
        return self._widen(self.lo - o.hi, self.hi - o.lo)

    def __mul__(self, other: Interval | float) -> Interval:
        o = other if isinstance(other, Interval) else Interval(float(other), float(other))
        p = (self.lo * o.lo, self.lo * o.hi, self.hi * o.lo, self.hi * o.hi)
        return self._widen(min(p), max(p))

    def __truediv__(self, other: Interval | float) -> Interval:
        o = other if isinstance(other, Interval) else Interval(float(other), float(other))
        if o.lo <= 0.0 <= o.hi:
            raise ZeroDivisionError(f"Interval division spans zero: [{o.lo}, {o.hi}]")
        return self * Interval(1.0 / o.hi, 1.0 / o.lo)

    def pow_monotone(self, exp: float) -> Interval:
        """Exact monotone power enclosure on [lo, hi] >= 0 (e.g. Q^1.852, D^-4.8704)."""
        if self.lo < 0.0 or (exp < 0.0 and self.lo == 0.0):
            raise ValueError(f"Non-positive base [{self.lo}, {self.hi}] for exp={exp}")
        a, b = self.lo**exp, self.hi**exp
        return self._widen(min(a, b), max(a, b))


ConstraintIntervalFn = Callable[[Mapping[str, object]], Interval | tuple[float, float]]


def interval_feasibility_presolve(
    candidates: Sequence[Mapping[str, object]],
    constraint_fns: Mapping[str, ConstraintIntervalFn],
    tol: float = 1e-9,
) -> tuple[list[Mapping[str, object]], dict[str, list[str]], dict[str, object]]:
    """O(N) Moore-interval pre-screen over discrete engineering catalog candidates."""
    feasible: list[Mapping[str, object]] = []
    pruned_reasons: dict[str, list[str]] = {}
    strictly_certified: list[str] = []

    for idx, cand in enumerate(candidates):
        cid = str(cand.get("id", f"cand_{idx}"))
        reasons: list[str] = []
        all_strictly_safe = True

        for cname, fn in constraint_fns.items():
            raw = fn(cand)
            iv = raw if isinstance(raw, Interval) else Interval(float(raw[0]), float(raw[1]))
            if iv.lo > tol:
                reasons.append(f"{cname}: inf(g)={iv.lo:.6g} > {tol:.1e}")
                all_strictly_safe = False
            elif iv.hi > tol:
                all_strictly_safe = False

        if reasons:
            pruned_reasons[cid] = reasons
        else:
            feasible.append(cand)
            if all_strictly_safe:
                strictly_certified.append(cid)

    n_total = len(candidates)
    n_pruned = len(pruned_reasons)
    certificate = {
        "status": "ALL_PRUNED_INFEASIBLE" if n_total > 0 and not feasible else "FEASIBLE_SUBSET_RETAINED",
        "total_candidates": n_total,
        "surviving_count": len(feasible),
        "pruned_count": n_pruned,
        "pruning_ratio": (n_pruned / n_total) if n_total else 0.0,
        "strictly_certified_ids": strictly_certified,
        "tol": float(tol),
    }
    return feasible, pruned_reasons, certificate
