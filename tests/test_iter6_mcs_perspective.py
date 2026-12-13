from __future__ import annotations
from typing import Sequence
import numpy as np
import pytest

from ple_engine.main.mcs_perspective import (
    enumerate_mcs_repair_plans,
    perspective_hazen_williams_cut,
    trust_region_nlp_polish_with_kkt,
)


def _dual_mus_oracle(active_ids: frozenset[str]) -> bool:
    x_lb = 5.0 if "c1" in active_ids else -np.inf
    x_ub = 3.0 if "c2" in active_ids else np.inf
    y_lb = 10.0 if "c3" in active_ids else -np.inf
    y_ub = 6.0 if "c4" in active_ids else np.inf
    return (x_lb <= x_ub) and (y_lb <= y_ub)


def _deletion_mus_extractor(
    background_ids: Sequence[str], candidate_ids: Sequence[str]
) -> list[str]:
    bg = frozenset(background_ids)
    kept = list(candidate_ids)
    for cid in list(candidate_ids):
        trial = [x for x in kept if x != cid]
        if not _dual_mus_oracle(bg | frozenset(trial)):
            kept = trial
    return kept


def test_enumerate_mcs_repair_plans_dual_mus_top_k() -> None:
    costs = {"c1": 1.0, "c2": 4.0, "c3": 2.0, "c4": 7.0}
    plans = enumerate_mcs_repair_plans(
        candidate_costs=costs,
        background_ids=("bg_physics",),
        is_consistent=_dual_mus_oracle,
        extract_mus=_deletion_mus_extractor,
        top_k=3,
    )

    assert len(plans) == 3
    assert [set(p.repair_ids) for p in plans] == [
        {"c1", "c3"},
        {"c2", "c3"},
        {"c1", "c4"},
    ]
    assert [p.total_cost for p in plans] == pytest.approx([3.0, 6.0, 8.0])
    assert plans[0].discovered_mus_count == 2

    all_cands = set(costs)
    for i, plan in enumerate(plans):
        remaining = frozenset({"bg_physics"} | (all_cands - set(plan.repair_ids)))
        assert _dual_mus_oracle(remaining)
        for j in range(i):
            assert not set(plans[j].repair_ids).issubset(set(plan.repair_ids))


def test_perspective_hazen_williams_cut_tangency_convexity_and_zero() -> None:
    k_coeff = 42.5
    q_star = 0.08
    cut = perspective_hazen_williams_cut("P1", "DN150", k_coeff, q_star)

    exact_at_star = k_coeff * (q_star**1.852)
    tangent_at_star = cut.slope_q * q_star + cut.intercept_z * 1.0
    assert cut.exact_hf_m == pytest.approx(exact_at_star, rel=1e-12)
    assert tangent_at_star == pytest.approx(exact_at_star, rel=1e-12)

    q_grid = np.linspace(0.0, 0.25, 51)
    hf_exact = k_coeff * (q_grid**1.852)
    hf_cut = cut.slope_q * q_grid + cut.intercept_z
    assert np.all(hf_cut <= hf_exact + 1e-12)
    away = np.abs(q_grid - q_star) > 1e-2
    assert np.all(hf_cut[away] < hf_exact[away])

    row, lb, ub = cut.as_milp_row(n_vars=4, idx_hf=0, idx_q=1, idx_z=2)
    assert lb == -np.inf and ub == 0.0
    assert float(row @ np.array([0.0, 0.0, 0.0, 99.0])) == pytest.approx(0.0)
    assert float(row @ np.array([exact_at_star, q_star, 1.0, 0.0])) == pytest.approx(0.0, abs=1e-12)

    zero_cut = perspective_hazen_williams_cut("P1", "DN150", k_coeff, 0.0)
    assert zero_cut.slope_q == 0.0
    assert zero_cut.intercept_z == 0.0
    assert zero_cut.exact_hf_m == 0.0


def test_trust_region_nlp_polish_improves_cost_and_ranks_kkt() -> None:
    def cost_fn(x: np.ndarray) -> float:
        return float(10.0 * x[0] + 2.0 * x[1] + 0.5 * (x[0] ** 2 + x[1] ** 2))

    def ineq_le_fn(x: np.ndarray) -> np.ndarray:
        return np.array([3.0 - x[0], 2.0 - x[1]], dtype=float)

    x_milp = np.array([3.6, 2.5], dtype=float)
    res = trust_region_nlp_polish_with_kkt(
        x_milp=x_milp,
        lb=np.array([0.0, 0.0]),
        ub=np.array([10.0, 10.0]),
        cost_fn=cost_fn,
        ineq_le_fn=ineq_le_fn,
        ineq_names=("pipe_vel_cap", "feeder_vd_cap"),
        ineq_scales=(1.0, 0.5),
        initial_radius_frac=0.25,
    )

    assert res.accepted is True
    assert res.max_residual <= 1e-6
    assert res.cost < cost_fn(x_milp)
    assert np.allclose(res.x, [3.0, 2.0], atol=1e-4)

    assert len(res.top_kkt_drivers) == 2
    assert res.top_kkt_drivers[0].constraint_name == "pipe_vel_cap"
    assert res.top_kkt_drivers[0].normalized_shadow_price == pytest.approx(13.0, rel=1e-3)
    assert res.top_kkt_drivers[1].constraint_name == "feeder_vd_cap"
    assert res.top_kkt_drivers[1].normalized_shadow_price == pytest.approx(2.0, rel=1e-3)


def test_trust_region_nlp_polish_strict_rollback_on_infeasible_step() -> None:
    def cost_fn(x: np.ndarray) -> float:
        return float(x[0] ** 2 + x[1] ** 2)

    def impossible_eq(x: np.ndarray) -> np.ndarray:
        return np.array([x[0] + x[1] - 100.0], dtype=float)

    x_milp = np.array([2.0, 2.0], dtype=float)
    res = trust_region_nlp_polish_with_kkt(
        x_milp=x_milp,
        lb=np.array([0.0, 0.0]),
        ub=np.array([5.0, 5.0]),
        cost_fn=cost_fn,
        eq_fn=impossible_eq,
        max_shrinks=3,
        residual_tol=1e-6,
    )

    assert res.accepted is False
    assert res.shrinks_used == 3
    assert np.allclose(res.x, x_milp)
    assert res.max_residual > 1e-6
    assert "rollback_milp" in res.reason
