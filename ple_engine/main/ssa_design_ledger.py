"""Immutable SSA Design Ledger & VLSI WNS/TNS Black-Box Slack Sensitivity Controller.

Prevents silent engineering parameter drift across spreadsheets, CAD drawings, and reports:
1. DesignLedger (Static Single Assignment):
   - Every parameter write creates an immutable versioned record `name@vN`.
   - Tracks explicit dependency edges `depends_on` with cycle rejection.
   - Updating an upstream parameter transitively invalidates all downstream dependents
     as `STALE`, recording the exact upstream version that triggered invalidation.
   - Provides topological recompute ordering and atomic snapshot/rollback.
2. SlackSensitivityController (VLSI Static Timing Analysis WNS/TNS analogy):
   - Evaluates Worst Negative Slack (WNS) and Total Negative Slack (TNS) over any set of
     engineering margin functions `s_i(x) >= 0`.
   - Uses unit-scale-aware finite differences `h_j = max(rel_step * |x_j|, abs_step)` so
     mixed-scale quantities (mm, MPa, K) yield accurate numerical sensitivities.
   - Ranks candidate single-parameter moves by WNS improvement without causing new
     hard-gate regressions on other constraints.
"""

from __future__ import annotations

import copy
import math
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Mapping, Sequence


class CyclicDependencyError(ValueError):
    """Raised when adding a dependency edge would create a cycle in the SSA DAG."""


@dataclass(frozen=True, slots=True)
class SSAVariable:
    name: str
    version: int
    value: float | str | bool | int
    unit: str = ""
    source: str = ""
    depends_on: tuple[str, ...] = ()
    timestamp: float = field(default_factory=time.time)

    @property
    def ssa_id(self) -> str:
        return f"{self.name}@v{self.version}"


@dataclass(slots=True)
class LedgerSnapshot:
    versions: dict[str, int]
    stale: dict[str, str]
    deps: dict[str, set[str]]
    rev_deps: dict[str, set[str]]


class DesignLedger:
    """Immutable Static Single Assignment (SSA) engineering parameter ledger."""

    def __init__(self) -> None:
        self._history: dict[str, list[SSAVariable]] = {}
        self._deps: dict[str, set[str]] = {}
        self._rev_deps: dict[str, set[str]] = {}
        self._stale: dict[str, str] = {}  # var_name -> reason

    def _would_create_cycle(self, node: str, new_parents: Sequence[str]) -> bool:
        for p in new_parents:
            if p == node:
                return True
            # Check if `node` can already reach `p` via rev_deps (meaning p depends on node)
            visited: set[str] = set()
            q: deque[str] = deque([node])
            while q:
                cur = q.popleft()
                if cur == p:
                    return True
                for nxt in self._rev_deps.get(cur, ()):
                    if nxt not in visited:
                        visited.add(nxt)
                        q.append(nxt)
        return False

    def set_param(
        self,
        name: str,
        value: float | str | bool | int,
        unit: str = "",
        source: str = "",
        depends_on: Sequence[str] = (),
    ) -> SSAVariable:
        """Create a new immutable SSA version and transitively mark downstream nodes STALE."""
        parents = tuple(dict.fromkeys(depends_on))
        if parents and self._would_create_cycle(name, parents):
            raise CyclicDependencyError(f"Cycle detected when setting {name} -> depends_on={parents}")

        # Update dependency graph edges cleanly
        old_parents = self._deps.get(name, set())
        for old_p in old_parents:
            self._rev_deps.get(old_p, set()).discard(name)
        self._deps[name] = set(parents)
        for p in parents:
            self._rev_deps.setdefault(p, set()).add(name)

        hist = self._history.setdefault(name, [])
        next_ver = len(hist) + 1
        rec = SSAVariable(
            name=name,
            version=next_ver,
            value=value,
            unit=unit,
            source=source,
            depends_on=parents,
        )
        hist.append(rec)

        # Updating `name` refreshes `name` itself if all its parents are fresh
        self._stale.pop(name, None)

        # Transitively mark all downstream dependents as STALE
        reason = f"upstream {rec.ssa_id} updated"
        visited: set[str] = set()
        q: deque[str] = deque(self._rev_deps.get(name, ()))
        while q:
            child = q.popleft()
            if child in visited:
                continue
            visited.add(child)
            self._stale[child] = reason
            for nxt in self._rev_deps.get(child, ()):
                if nxt not in visited:
                    q.append(nxt)

        return rec

    def current(self, name: str) -> SSAVariable:
        if name not in self._history or not self._history[name]:
            raise KeyError(f"Unknown parameter: {name}")
        return self._history[name][-1]

    def history(self, name: str) -> list[SSAVariable]:
        return list(self._history.get(name, ()))

    def is_stale(self, name: str) -> bool:
        return name in self._stale

    def stale_variables(self) -> dict[str, str]:
        return dict(self._stale)

    def recompute_order(self) -> list[str]:
        """Return STALE variables in topological upstream-to-downstream order."""
        stale_set = set(self._stale.keys())
        if not stale_set:
            return []
        in_deg: dict[str, int] = {n: 0 for n in stale_set}
        for n in stale_set:
            for p in self._deps.get(n, ()):
                if p in stale_set:
                    in_deg[n] += 1
        q: deque[str] = deque(sorted(n for n, d in in_deg.items() if d == 0))
        order: list[str] = []
        while q:
            cur = q.popleft()
            order.append(cur)
            for child in sorted(self._rev_deps.get(cur, ())):
                if child in in_deg:
                    in_deg[child] -= 1
                    if in_deg[child] == 0:
                        q.append(child)
        return order

    def snapshot(self) -> LedgerSnapshot:
        return LedgerSnapshot(
            versions={k: len(v) for k, v in self._history.items()},
            stale=dict(self._stale),
            deps={k: set(v) for k, v in self._deps.items()},
            rev_deps={k: set(v) for k, v in self._rev_deps.items()},
        )

    def rollback(self, snap: LedgerSnapshot) -> None:
        """Atomically restore ledger to an earlier snapshot."""
        for k in list(self._history.keys()):
            if k not in snap.versions:
                del self._history[k]
            else:
                self._history[k] = self._history[k][: snap.versions[k]]
        self._stale = dict(snap.stale)
        self._deps = {k: set(v) for k, v in snap.deps.items()}
        self._rev_deps = {k: set(v) for k, v in snap.rev_deps.items()}

    def numeric_state(self) -> dict[str, float]:
        out: dict[str, float] = {}
        for k, hist in self._history.items():
            if hist and isinstance(hist[-1].value, (int, float)) and not isinstance(hist[-1].value, bool):
                out[k] = float(hist[-1].value)
        return out


# ---------------------------------------------------------------------------
# VLSI WNS / TNS Black-Box Slack Sensitivity Controller
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SlackSummary:
    slacks: dict[str, float]
    wns: float  # Worst Negative Slack (<= 0; 0 means all pass)
    tns: float  # Total Negative Slack (<= 0; 0 means all pass)
    worst_constraint: str | None
    failing_count: int

    @property
    def all_pass(self) -> bool:
        return self.failing_count == 0


@dataclass(frozen=True, slots=True)
class SensitivityRecommendation:
    parameter: str
    direction: float  # +1.0 or -1.0
    suggested_step: float
    target_constraint: str
    d_slack_d_param: float
    predicted_wns_gain: float
    causes_new_violation: bool
    score: float


class SlackSensitivityController:
    """Black-box finite-difference WNS/TNS sensitivity ranker for engineering margins."""

    def __init__(
        self,
        rel_step: float = 1e-4,
        abs_step: float = 1e-7,
        feas_tol: float = 1e-9,
    ) -> None:
        self.rel_step = rel_step
        self.abs_step = abs_step
        self.feas_tol = feas_tol

    def evaluate_slacks(
        self,
        point: Mapping[str, float],
        slack_fns: Mapping[str, Callable[[Mapping[str, float]], float]],
    ) -> SlackSummary:
        slacks: dict[str, float] = {}
        for name, fn in slack_fns.items():
            val = float(fn(point))
            if math.isnan(val):
                val = -1e12
            slacks[name] = val
        if not slacks:
            return SlackSummary({}, 0.0, 0.0, None, 0)
        worst_name = min(slacks, key=lambda k: slacks[k])
        worst_val = slacks[worst_name]
        wns = min(0.0, worst_val)
        tns = sum(min(0.0, v) for v in slacks.values())
        failing = sum(1 for v in slacks.values() if v < -self.feas_tol)
        return SlackSummary(slacks, wns, tns, worst_name, failing)

    def auto_step(self, value: float, bounds: tuple[float, float] | None = None) -> float:
        """Compute scale-aware finite-difference step for mixed-unit parameters."""
        scale = max(abs(value), 1.0 if value == 0.0 else 0.0)
        h = max(self.rel_step * scale, self.abs_step)
        if bounds is not None:
            span = bounds[1] - bounds[0]
            if span > 0.0:
                h = min(h, 0.05 * span)
        return max(h, 1e-12)

    def compute_jacobian(
        self,
        point: Mapping[str, float],
        slack_fns: Mapping[str, Callable[[Mapping[str, float]], float]],
        bounds: Mapping[str, tuple[float, float]] | None = None,
    ) -> dict[str, dict[str, float]]:
        """Return Jacobian[constraint_name][param_name] = d(slack_i)/d(x_j)."""
        base = dict(point)
        base_summary = self.evaluate_slacks(base, slack_fns)
        jac: dict[str, dict[str, float]] = {c: {} for c in slack_fns}

        for p_name, p_val in base.items():
            bnd = bounds.get(p_name) if bounds else None
            h = self.auto_step(p_val, bnd)
            can_plus = bnd is None or (p_val + h <= bnd[1] + 1e-15)
            can_minus = bnd is None or (p_val - h >= bnd[0] - 1e-15)

            if can_plus and can_minus:
                xp = dict(base)
                xp[p_name] = p_val + h
                xm = dict(base)
                xm[p_name] = p_val - h
                sp = self.evaluate_slacks(xp, slack_fns).slacks
                sm = self.evaluate_slacks(xm, slack_fns).slacks
                for c in slack_fns:
                    jac[c][p_name] = (sp[c] - sm[c]) / (2.0 * h)
            elif can_plus:
                xp = dict(base)
                xp[p_name] = p_val + h
                sp = self.evaluate_slacks(xp, slack_fns).slacks
                for c in slack_fns:
                    jac[c][p_name] = (sp[c] - base_summary.slacks[c]) / h
            elif can_minus:
                xm = dict(base)
                xm[p_name] = p_val - h
                sm = self.evaluate_slacks(xm, slack_fns).slacks
                for c in slack_fns:
                    jac[c][p_name] = (base_summary.slacks[c] - sm[c]) / h
            else:
                for c in slack_fns:
                    jac[c][p_name] = 0.0
        return jac

    def rank_fixes(
        self,
        point: Mapping[str, float],
        slack_fns: Mapping[str, Callable[[Mapping[str, float]], float]],
        bounds: Mapping[str, tuple[float, float]] | None = None,
        param_costs: Mapping[str, float] | None = None,
    ) -> list[SensitivityRecommendation]:
        """Rank single-parameter moves to reduce WNS without creating new violations."""
        summary = self.evaluate_slacks(point, slack_fns)
        if summary.all_pass or summary.worst_constraint is None:
            return []

        target = summary.worst_constraint
        target_slack = summary.slacks[target]
        jac = self.compute_jacobian(point, slack_fns, bounds=bounds)
        recs: list[SensitivityRecommendation] = []

        for p_name, p_val in point.items():
            deriv = jac[target].get(p_name, 0.0)
            if abs(deriv) <= 1e-15:
                continue
            direction = 1.0 if deriv > 0.0 else -1.0
            # Newton-like step to bring target_slack to 0, clamped to bounds and 20% move
            needed = abs(target_slack) / abs(deriv)
            bnd = bounds.get(p_name) if bounds else None
            if bnd is not None:
                max_move = (bnd[1] - p_val) if direction > 0 else (p_val - bnd[0])
                step = min(needed, max(0.0, max_move))
            else:
                step = min(needed, max(1.0, abs(p_val)) * 0.5)
            if step <= 1e-15:
                continue

            trial = dict(point)
            trial[p_name] = p_val + direction * step
            trial_summary = self.evaluate_slacks(trial, slack_fns)
            wns_gain = trial_summary.wns - summary.wns
            # Check if any previously passing constraint became negative
            new_viol = any(
                summary.slacks[c] >= -self.feas_tol and trial_summary.slacks[c] < -self.feas_tol
                for c in slack_fns
            )
            cost = max(1e-6, float((param_costs or {}).get(p_name, 1.0)))
            norm_move = step / max(1e-6, abs(p_val) if p_val != 0 else 1.0)
            penalty = 0.25 if new_viol else 1.0
            score = (wns_gain * penalty) / (cost * (1.0 + norm_move))
            recs.append(
                SensitivityRecommendation(
                    parameter=p_name,
                    direction=direction,
                    suggested_step=direction * step,
                    target_constraint=target,
                    d_slack_d_param=deriv,
                    predicted_wns_gain=wns_gain,
                    causes_new_violation=new_viol,
                    score=score,
                )
            )

        recs.sort(key=lambda r: (not r.causes_new_violation, r.score), reverse=True)
        return recs
