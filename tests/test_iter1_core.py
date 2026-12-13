"""Iteration 1 comprehensive test suite for ple_engine core modules (zero mocks)."""

from __future__ import annotations

import json
import math
import zipfile
from pathlib import Path

import numpy as np
import pytest

from ple_engine.main.physics_bvh import (
    AABB,
    Capsule3D,
    aggregate_residuals,
    check_darcy_weisbach,
    check_mass_energy_balance,
    check_nec_cable,
    check_static_equilibrium,
    colebrook_white_f,
    verify_2d_setbacks,
    capsule_clearance_check,
)
from ple_engine.main.solver import CatalogOption, CatalogSlot, TwoPhaseEngineeringSolver
from ple_engine.post.auditor import BestSnapshotRegistry, PreFlightGate
from ple_engine.pre.constraints import ConstraintLedger, normalize_quantity
from ple_engine.pre.manifest import build_corpus_manifest


def test_manifest_quarantines_superseded_files(tmp_path: Path) -> None:
    (tmp_path / "hvac_spec_rev1.txt").write_text("Chilled water supply temp: 45 F\nDate: 2025-01-10\n", encoding="utf-8")
    (tmp_path / "hvac_spec_rev2.txt").write_text("Chilled water supply temp: 42 F\nDate: 2025-03-15\n", encoding="utf-8")
    (tmp_path / "old_structural_superseded.md").write_text("SUPERSEDED BY Addendum 1\n", encoding="utf-8")
    (tmp_path / "addendum_1.md").write_text("Signed Addendum 1: Max velocity 2.5 m/s\n", encoding="utf-8")

    manifest = build_corpus_manifest(tmp_path)
    assert manifest.total_files == 4
    active_names = {Path(d.rel_path).name for d in manifest.active_files}
    sup_names = {Path(d.rel_path).name for d in manifest.superseded_files}
    assert "hvac_spec_rev2.txt" in active_names
    assert "addendum_1.md" in active_names
    assert "hvac_spec_rev1.txt" in sup_names
    assert "old_structural_superseded.md" in sup_names


def test_constraints_pint_normalization_and_ssa_enforcement(tmp_path: Path) -> None:
    si_val, si_unit, dim = normalize_quantity(100.0, "gpm")
    assert math.isclose(si_val, 0.00630901964, rel_tol=1e-4)
    assert dim == "[length] ** 3 / [time]"

    ledger = ConstraintLedger()
    ledger.register_superseded_sources(["hvac_spec_rev1.txt"])

    with pytest.raises(ValueError, match="SUPERSEDED"):
        ledger.set_variable("flow_rate", 100.0, "gpm", "hvac_spec_rev1.txt")

    v1 = ledger.set_variable("flow_rate", 100.0, "gpm", "hvac_spec_rev2.txt", "Sec 2.1")
    v2 = ledger.set_variable("flow_rate", 0.008, "m**3/s", "addendum_1.md", "Item 3")
    assert v1.ssa_id == "flow_rate_v1"
    assert v2.ssa_id == "flow_rate_v2"
    assert v2.supersedes == "flow_rate_v1"
    assert ledger.get_latest("flow_rate").ssa_id == "flow_rate_v2"

    with pytest.raises(ValueError, match="dimensionality mismatch"):
        ledger.set_variable("flow_rate", 10.0, "kPa", "addendum_1.md")

    ledger.add_constraint(
        constraint_id="C-VEL-1",
        description="Max pipe velocity",
        domain="mechanical",
        kind="hard_code",
        operator="<=",
        limit_value=2.5,
        limit_unit="m/s",
        source_file="addendum_1.md",
        source_clause="Item 3",
    )
    res_ok = ledger.evaluate_all({"C-VEL-1": (7.0, "ft/s")})  # 2.1336 m/s <= 2.5
    assert res_ok["all_hard_passed"] is True

    res_fail = ledger.evaluate_all({"C-VEL-1": (10.0, "ft/s")})  # 3.048 m/s > 2.5
    assert res_fail["all_hard_passed"] is False
    assert res_fail["failed_count"] == 1

    saved = ledger.save(tmp_path / "constraints.json")
    reloaded = ConstraintLedger.load(saved)
    assert reloaded.get_latest("flow_rate").ssa_id == "flow_rate_v2"
    assert "C-VEL-1" in reloaded.constraints


def test_two_phase_solver_infeasible_iis_auto_parallel_expansion_and_cost_min() -> None:
    # Single pump max capacity is 0.06 m^3/s, demand is 0.10 m^3/s -> requires parallel split to 2 pumps!
    options = [
        CatalogOption("PUMP-S", cost=5000.0, capacity=0.04, resistance=100.0, opex_per_unit_load=1000.0, tier=0),
        CatalogOption("PUMP-M", cost=8000.0, capacity=0.06, resistance=60.0, opex_per_unit_load=800.0, tier=0),
        CatalogOption("PUMP-L", cost=15000.0, capacity=0.06, resistance=40.0, opex_per_unit_load=600.0, tier=1),
    ]
    slot = CatalogSlot(
        slot_id="CHW-PUMP",
        domain="hydraulic",
        demand=0.10,
        max_loss_or_drop=5.0,
        options=options,
        parallel_count=1,
        max_parallel=4,
        active_tier_cap=0,
    )
    solver = TwoPhaseEngineeringSolver(time_limit_sec=10.0)
    result = solver.solve([slot])
    assert result.status in ("OPTIMAL", "FEASIBLE")
    assert result.verified_safe is True
    assert result.parallel_counts["CHW-PUMP"] == 2
    assert len(result.expansion_history) >= 1
    assert math.isclose(sum(result.branch_loads["CHW-PUMP"]), 0.10, abs_tol=1e-5)
    # Global optimum is PUMP-M (cap 0.06, $8k) + PUMP-S (cap 0.04, $5k) = $13k < 2x PUMP-M ($16k)
    assert result.selection["CHW-PUMP"] == ["PUMP-M", "PUMP-S"]


def test_physics_conservation_hydraulics_nec_equilibrium_3d_bvh_2d_setbacks() -> None:
    # 1. Mass & energy conservation
    me_ok = check_mass_energy_balance("HX-1", [2.0], [2.0], [100_000.0], [80_000.0], q_in_w=-40_000.0)
    assert all(r.passed for r in me_ok)
    me_bad = check_mass_energy_balance("HX-1", [2.0], [1.5])
    assert not me_bad[0].passed

    # 2. Colebrook-White Darcy-Weisbach
    f_lam = colebrook_white_f(1000.0, 0.001)
    assert math.isclose(f_lam, 0.064, rel_tol=1e-9)
    f_turb = colebrook_white_f(1e5, 0.0002)
    assert 0.017 < f_turb < 0.021
    metrics, hyd_items = check_darcy_weisbach(
        "PIPE-1", flow_m3s=0.02, length_m=50.0, diameter_m=0.10, roughness_m=4.5e-5,
        rho_kg_m3=998.0, mu_pa_s=0.001, max_velocity_m_s=2.0,
    )
    assert metrics["velocity_m_s"] > 2.5
    assert not hyd_items[0].passed

    # 3. NEC cable check
    nec_m, nec_items = check_nec_cable(
        "FEEDER-1", design_amps=120.0, v_ll_volts=480.0, phases=3, length_ft=200.0,
        pf=0.85, r_ohm_per_kft=0.12, xl_ohm_per_kft=0.055,
        base_ampacity_ins=170.0, base_ampacity_term=150.0, max_vd_pct=3.0,
    )
    assert all(r.passed for r in nec_items)
    assert nec_m["voltage_drop_pct"] < 3.0

    # 4. 3D static equilibrium
    eq_items = check_static_equilibrium(
        "BEAM-1",
        forces_n=[(0.0, 0.0, -1000.0), (0.0, 0.0, 500.0), (0.0, 0.0, 500.0)],
        positions_m=[(2.0, 0.0, 0.0), (0.0, 0.0, 0.0), (4.0, 0.0, 0.0)],
    )
    assert all(r.passed for r in eq_items)

    # 5. 3D capsule-capsule and capsule-obstacle clash
    c1 = Capsule3D("PIPE-A", (0.0, 0.0, 1.0), (10.0, 0.0, 1.0), radius=0.1)
    c2 = Capsule3D("PIPE-B", (5.0, -2.0, 1.05), (5.0, 2.0, 1.05), radius=0.1)
    obs = AABB("BEAM-1", (2.0, -0.5, 0.8), (2.5, 0.5, 1.2))
    clashes = capsule_clearance_check([c1, c2], [obs], required_clearance_m=0.05)
    assert len(clashes) == 2
    agg = aggregate_residuals(clashes)
    assert agg["feasible"] is False

    # 6. 2D setback containment
    parcel = [(0, 0), (100, 0), (100, 100), (0, 100)]
    sb = verify_2d_setbacks(
        parcel,
        setback_m=10.0,
        footprints={
            "BLDG-OK": [(20, 20), (80, 20), (80, 80), (20, 80)],
            "BLDG-BAD": [(5, 20), (50, 20), (50, 80), (5, 80)],
        },
    )
    by_id = {r.check_id: r for r in sb}
    assert by_id["setback2d:BLDG-OK"].passed is True
    assert by_id["setback2d:BLDG-BAD"].passed is False
    assert math.isclose(by_id["setback2d:BLDG-BAD"].raw_residual, 5.0, abs_tol=1e-6)


def test_preflight_gate_lvs_snapshot_and_oscillation_breaker(tmp_path: Path) -> None:
    good_json = tmp_path / "design.json"
    good_json.write_text(json.dumps({"flow_rate": 0.008, "cost": 16000.0}), encoding="utf-8")

    bad_md = tmp_path / "report.md"
    bad_md.write_text("Per hvac_spec_rev1.txt, pressure is [TBD] Pa.\n", encoding="utf-8")

    gate = PreFlightGate(superseded_filenames=["hvac_spec_rev1.txt"])
    rep = gate.check_deliverables(
        [good_json, bad_md, tmp_path / "missing.csv"],
        expected_ssa_values={"flow_rate": 0.010},
    )
    assert rep.passed is False
    cats = {t.category for t in rep.tickets}
    assert "MISSING_FILE" in cats
    assert "NAN_OR_PLACEHOLDER" in cats
    assert "SUPERSEDED_CITATION" in cats
    assert "LVS_MISMATCH" in cats

    # Snapshot registry & rollback
    reg = BestSnapshotRegistry(tmp_path / "snaps")
    assert reg.record_snapshot(1, 0.80, [good_json]) is True
    good_json.write_text(json.dumps({"flow_rate": 999.0}), encoding="utf-8")
    assert reg.record_snapshot(2, 0.40, [good_json]) is False
    restored = reg.restore_best()
    assert restored == 1
    assert json.loads(good_json.read_text(encoding="utf-8"))["flow_rate"] == 0.008

    # Oscillation circuit breaker
    assert reg.check_oscillation(rep.tickets) is False
    assert reg.check_oscillation(rep.tickets) is True
