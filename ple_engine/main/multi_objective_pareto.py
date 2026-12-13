"""Feasibility-locked Multi-Objective Pareto Explorer & Sensitivity Tornado Engine.

Supports:
  1. Exact non-dominated Pareto frontier extraction under locked G=1 feasibility.
  2. Deterministic one-at-a-time +/- sensitivity tornado ranking for engineering
     reports and design margin justification.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence


@dataclass(frozen=True)
class ParetoPoint:
    candidate_id: str
    obj1: float
    obj2: float
    metadata: dict[str, Any]


@dataclass(frozen=True)
class SensitivityDriver:
    param: str
    base_value: float
    low_output: float
    high_output: float
    swing: float
    elasticity: float


def extract_feasible_pareto_2d(
    candidates: Sequence[Mapping[str, Any]],
    *,
    id_key: str = "id",
    obj1_key: str = "capex",
    obj2_key: str = "lcc_npv",
    feasible_key: str = "feasible",
) -> list[ParetoPoint]:
    """Filter strictly to G=1 feasible designs and return the 2D min-min Pareto frontier."""
    feas = [
        ParetoPoint(
            candidate_id=str(c[id_key]),
            obj1=float(c[obj1_key]),
            obj2=float(c[obj2_key]),
            metadata=dict(c),
        )
        for c in candidates
        if bool(c.get(feasible_key, False))
    ]
    feas.sort(key=lambda p: (p.obj1, p.obj2))
    frontier: list[ParetoPoint] = []
    best_obj2 = float("inf")
    for pt in feas:
        if pt.obj2 < best_obj2 - 1e-12:
            frontier.append(pt)
            best_obj2 = pt.obj2
    return frontier


def compute_sensitivity_tornado(
    eval_fn: Callable[[dict[str, float]], float],
    base_params: Mapping[str, float],
    rel_step: float = 0.10,
) -> list[SensitivityDriver]:
    """Compute one-at-a-time +/- rel_step sensitivity drivers sorted by output swing."""
    base_dict = {k: float(v) for k, v in base_params.items()}
    y0 = float(eval_fn(dict(base_dict)))
    drivers: list[SensitivityDriver] = []
    for k, v0 in base_dict.items():
        if abs(v0) < 1e-12:
            continue
        p_lo = dict(base_dict)
        p_hi = dict(base_dict)
        p_lo[k] = v0 * (1.0 - rel_step)
        p_hi[k] = v0 * (1.0 + rel_step)
        y_lo = float(eval_fn(p_lo))
        y_hi = float(eval_fn(p_hi))
        swing = abs(y_hi - y_lo)
        elast = ((y_hi - y_lo) / (2.0 * rel_step)) / max(abs(y0), 1e-12)
        drivers.append(
            SensitivityDriver(
                param=k,
                base_value=v0,
                low_output=y_lo,
                high_output=y_hi,
                swing=swing,
                elasticity=elast,
            )
        )
    drivers.sort(key=lambda d: -d.swing)
    return drivers
