"""tests/test_iter12_new_kernels.py — Zero-mock pytest suite for Campaign 2 Iter 12 modules."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from ple_engine.main.exact_mep_router import RouteResult, route_orthogonal_3d
from ple_engine.main.mep_corner_overlap import OBB, capsule_obb_distance, segment_aabb_distance
from ple_engine.post.budgeted_auditor import (
    ContextCompactor,
    SufficientStatisticProjector,
    TokenSlices,
    est_messages_tokens,
    est_tokens,
)
from ple_engine.pre.constraint_ir import CompiledIR, compile_constraint_ir, estimate_ir_tokens
from ple_engine.pre.pipeline import PrePipelineBundle
from ple_engine.pre.stage0_audit import Stage0BaselineSnapshot


def _rot_z(deg: float) -> np.ndarray:
    th = np.deg2rad(deg)
    c, s = np.cos(th), np.sin(th)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _assert_orthogonal_polyline(waypoints: list[list[float]], start: np.ndarray, goal: np.ndarray) -> None:
    pts = np.asarray(waypoints, dtype=np.float64)
    assert len(pts) >= 2
    assert np.allclose(pts[0], start, atol=1e-6)
    assert np.allclose(pts[-1], goal, atol=1e-6)
    for a, b in zip(pts[:-1], pts[1:]):
        delta = np.abs(b - a)
        assert int(np.sum(delta > 1e-6)) == 1, f"Non-orthogonal leg: {a} -> {b}"


def test_straight_line_unobstructed_route() -> None:
    start = np.array([0.0, 0.0, 2.5])
    goal = np.array([10.0, 0.0, 2.5])
    res: RouteResult = route_orthogonal_3d(
        start=start, goal=goal, radius=0.05, clearance_req=0.05,
        obstacles_aabb=[], bounds=(np.array([-1.0, -5.0, 0.0]), np.array([11.0, 5.0, 4.0])),
    )
    assert res.feasible is True
    assert res.n_bends == 0
    assert len(res.waypoints) == 2
    assert res.total_length_m == pytest.approx(10.0, abs=1e-6)
    assert res.runtime_ms >= 0.0
    _assert_orthogonal_polyline(res.waypoints, start, goal)


def test_multi_obstacle_3d_clash_free_detour() -> None:
    start = np.array([0.0, 0.0, 2.5])
    goal = np.array([10.0, 0.0, 2.5])
    radius, clearance_req = 0.05, 0.05
    obstacles = [
        (np.array([4.0, -2.0, 2.3]), np.array([4.4, 2.0, 2.8])),
        (np.array([-1.0, -5.0, 2.90]), np.array([11.0, 5.0, 3.2])),
        (np.array([7.0, -2.0, 2.2]), np.array([7.6, 2.0, 2.7])),
    ]
    bounds = (np.array([-1.0, -5.0, 0.5]), np.array([11.0, 5.0, 3.5]))
    res = route_orthogonal_3d(start=start, goal=goal, radius=radius, clearance_req=clearance_req, obstacles_aabb=obstacles, bounds=bounds)
    assert res.feasible is True
    assert res.n_bends >= 2
    assert res.min_clearance_m >= clearance_req - 1e-6
    _assert_orthogonal_polyline(res.waypoints, start, goal)
    pts = np.asarray(res.waypoints, dtype=np.float64)
    for a, b in zip(pts[:-1], pts[1:]):
        for bmin, bmax in obstacles:
            seg_res = segment_aabb_distance(a, b, bmin, bmax)
            assert float(seg_res.distance) - radius >= clearance_req - 1e-6


def test_bend_penalty_optimality_vs_shorter_zigzag() -> None:
    start = np.array([0.0, 0.0, 2.5])
    goal = np.array([10.0, 0.0, 2.5])
    obstacles = [
        (np.array([3.0, -0.4, 2.0]), np.array([3.4, 2.0, 3.0])),
        (np.array([6.0, -2.0, 2.0]), np.array([6.4, 0.4, 3.0])),
    ]
    bounds = (np.array([-1.0, -4.0, 2.35]), np.array([11.0, 4.0, 2.65]))
    res_low = route_orthogonal_3d(start=start, goal=goal, radius=0.05, clearance_req=0.05, obstacles_aabb=obstacles, bounds=bounds, bend_penalty_m=0.05)
    res_high = route_orthogonal_3d(start=start, goal=goal, radius=0.05, clearance_req=0.05, obstacles_aabb=obstacles, bounds=bounds, bend_penalty_m=3.0)
    assert res_low.feasible is True and res_high.feasible is True
    assert res_low.total_length_m < res_high.total_length_m
    assert res_high.n_bends < res_low.n_bends
    assert (res_high.total_length_m + 3.0 * res_high.n_bends) < (res_low.total_length_m + 3.0 * res_low.n_bends)


def test_infeasible_enclosed_start_or_goal_returns_false() -> None:
    enclosure = (np.array([4.0, -1.0, 1.5]), np.array([6.0, 1.0, 3.5]))
    bounds = (np.array([-1.0, -5.0, 0.0]), np.array([11.0, 5.0, 4.0]))
    r1 = route_orthogonal_3d(np.array([0.0, 0.0, 2.5]), np.array([5.0, 0.0, 2.5]), 0.05, 0.05, [enclosure], bounds=bounds)
    r2 = route_orthogonal_3d(np.array([5.0, 0.0, 2.5]), np.array([10.0, 0.0, 2.5]), 0.05, 0.05, [enclosure], bounds=bounds)
    assert r1.feasible is False and r1.waypoints == []
    assert r2.feasible is False and r2.waypoints == []


def test_obb_rotated_obstacle_avoidance() -> None:
    start = np.array([0.0, 0.0, 2.5])
    goal = np.array([10.0, 0.0, 2.5])
    radius, clearance_req = 0.05, 0.05
    rotated_brace = OBB(center=np.array([5.0, 0.0, 2.5]), axes=_rot_z(45.0), half_extents=np.array([1.2, 0.15, 0.30]))
    bounds = (np.array([-1.0, -5.0, 0.5]), np.array([11.0, 5.0, 4.5]))
    res = route_orthogonal_3d(start=start, goal=goal, radius=radius, clearance_req=clearance_req, obstacles_aabb=[], obstacles_obb=[rotated_brace], bounds=bounds)
    assert res.feasible is True
    assert res.n_bends >= 2
    assert res.min_clearance_m >= clearance_req - 1e-6
    _assert_orthogonal_polyline(res.waypoints, start, goal)
    pts = np.asarray(res.waypoints, dtype=np.float64)
    for a, b in zip(pts[:-1], pts[1:]):
        cap_res = capsule_obb_distance(a, b, radius=radius, obb=rotated_brace)
        assert float(cap_res.signed_clearance) >= clearance_req - 1e-6


def _make_atom(atom_id: str, target_key: str, slot: str, op: str, si_val: float, si_unit: str, file_path: str, locator: str, *, status: str = "ACTIVE", classification: str = "HARD", penalty_weight: float | None = None) -> dict:
    c = {"classification": classification, "operator": op, "si_value": si_val, "si_unit": si_unit, "raw_value": si_val, "raw_unit": si_unit}
    if penalty_weight is not None:
        c["penalty_weight"] = penalty_weight
    return {"atom_id": atom_id, "target_key": target_key, "attribute_slot": slot, "status": status, "provenance": {"file_path": file_path, "locator": locator}, "payload": {"constraint": c}}


def _make_bundle(tmp_path: Path, atoms: list[dict], corpus_files: dict[str, str] | None = None, deliverables: list[dict] | None = None, dim_traps: list[str] | None = None) -> PrePipelineBundle:
    cfiles = corpus_files or {}
    snap = Stage0BaselineSnapshot.capture(tmp_path)
    quarantined = [a["atom_id"] for a in atoms if a.get("status") == "SUPERSEDED"]
    return PrePipelineBundle(
        workspace_root=tmp_path.as_posix(), generated_at="2026-12-14T00:00:00+00:00",
        manifest={"corpus_files": cfiles, "atoms": atoms},
        deliverable_spec={"deliverables": deliverables or [], "metrics": [], "global_units": []},
        stage0_snapshot=snap, dim_traps=dim_traps or [], quarantined_ids=quarantined, blocking_conflicts=[],
    )


def test_superseded_atoms_omitted_with_exact_drop_count(tmp_path: Path) -> None:
    atoms = [
        _make_atom("A1", "M-201", "clearance", ">=", 0.05, "m", "spec_rev0.pdf", "p3", status="SUPERSEDED"),
        _make_atom("A2", "V-101", "max_temp", "<=", 353.15, "K", "spec_rev0.pdf", "p8", status="SUPERSEDED"),
        _make_atom("A3", "M-201", "clearance", ">=", 0.10, "m", "addendum_1.pdf", "p1", status="ACTIVE"),
    ]
    ir = compile_constraint_ir(_make_bundle(tmp_path, atoms), max_tokens=350)
    assert isinstance(ir, CompiledIR)
    assert "DROP:2" in ir.text
    assert "spec_rev0.pdf" not in ir.text
    assert "0.05" not in ir.text
    assert "M-201.clearance" in ir.text


def test_bound_tightening_max_for_ge_and_min_for_le(tmp_path: Path) -> None:
    atoms = [
        _make_atom("G1", "B-101", "capacity", ">=", 50.0, "kN", "spec.pdf", "p2"),
        _make_atom("G2", "B-101", "capacity", ">=", 120.0, "kN", "rfi_04.pdf", "p1"),
        _make_atom("L1", "P-202", "pressure", "<=", 400.0, "kPa", "spec.pdf", "p9"),
        _make_atom("L2", "P-202", "pressure", "<=", 250.0, "kPa", "addendum_2.pdf", "p4"),
    ]
    ir = compile_constraint_ir(_make_bundle(tmp_path, atoms), max_tokens=350)
    hard_lines = [ln for ln in ir.text.splitlines() if ln.startswith("HARD ")]
    cap_lines = [ln for ln in hard_lines if "B-101.capacity" in ln]
    pres_lines = [ln for ln in hard_lines if "P-202.pressure" in ln]
    assert len(cap_lines) == 1 and "120" in cap_lines[0] and "50" not in cap_lines[0]
    assert len(pres_lines) == 1 and "250" in pres_lines[0] and "400" not in pres_lines[0]


def test_token_budget_cap_and_spill_file_written(tmp_path: Path) -> None:
    atoms = [
        _make_atom("H1", "B-101", "fos", ">=", 1.5, "dimensionless", "spec.pdf", "p1", classification="HARD"),
        *[_make_atom(f"S{i}", f"TAG-{i:02d}", "target_mass", "<=", float(100 + i), "kg", "schedule.xlsx", f"R{i}", classification="SOFT", penalty_weight=1.0) for i in range(1, 26)],
    ]
    bundle = _make_bundle(tmp_path, atoms, deliverables=[{"path": "/app/output/report.pdf", "ext": "pdf", "mode": "CREATE"}], dim_traps=["GAUGE_VS_ABS:V-101"])
    ir = compile_constraint_ir(bundle, max_tokens=120, spill_dir=tmp_path)
    assert ir.estimated_tokens <= 120
    assert estimate_ir_tokens(ir.text) <= 120
    assert "DELIV /app/output/report.pdf" in ir.text
    assert "#SPILL:" in ir.text
    spill_file = tmp_path / "constraints_full.json"
    assert spill_file.is_file() and len(json.loads(spill_file.read_text(encoding="utf-8"))) >= 1


def test_doc_aliasing_excludes_unreferenced_files(tmp_path: Path) -> None:
    cfiles = {"active_spec.pdf": "aaa", "calc_sheet.xlsx": "bbb", "unused_brochure.pdf": "ccc"}
    atoms = [
        _make_atom("A1", "B-101", "span", "<=", 12.0, "m", "active_spec.pdf", "p4"),
        _make_atom("A2", "B-101", "load", ">=", 45.0, "kN", "calc_sheet.xlsx", "Loads!C4"),
    ]
    ir = compile_constraint_ir(_make_bundle(tmp_path, atoms, corpus_files=cfiles), max_tokens=350)
    header = ir.text.splitlines()[0]
    assert "D1=" in header and "D2=" in header and "D3=" not in header
    assert "unused_brochure.pdf" not in ir.text


def test_i2_i4_projector_enforces_audit_in_cap_under_huge_noise(tmp_path: Path) -> None:
    ws = tmp_path / "ws_noise"
    ws.mkdir()
    (ws / "calc_memo.md").write_text("# Calc\nM_u = 249.6 kN*m\n", encoding="utf-8")
    (ws / "beam_schedule.csv").write_text("beam,depth_mm,util\nB-14,350,0.96\n", encoding="utf-8")
    slices = TokenSlices(ctx_limit=12288, audit_in_cap=2560)
    proj = SufficientStatisticProjector(slices=slices).project(
        workspace_dir=ws, required_files=("calc_memo.md", "beam_schedule.csv"),
        slack_map={**{f"passing_gate_{i:02d}": 0.35 + 0.01 * i for i in range(50)}, "critical_flexure_B14": -0.04},
        raw_stdout="\n".join(f"[INFO] solver step {i}: residual={1e-6 * i:.8f} OK" for i in range(600)),
        soft_warnings=[f"Minor note #{i}" for i in range(40)],
        eco_patch_files=("beam_schedule.csv",),
    )
    assert proj.used_deterministic_fallback is False
    assert est_tokens(proj.payload) <= slices.audit_in_cap
    assert proj.token_count <= slices.audit_in_cap
    assert "solver step 599" not in proj.payload


def test_i4_projector_never_evicts_wns_or_missing_file_blockers(tmp_path: Path) -> None:
    ws = tmp_path / "ws_missing"
    ws.mkdir()
    (ws / "calc_memo.md").write_text("# Calc\n", encoding="utf-8")
    slices = TokenSlices(ctx_limit=12288, audit_in_cap=600)
    proj = SufficientStatisticProjector(slices=slices).project(
        workspace_dir=ws, required_files=("calc_memo.md", "required_framing.dxf"),
        slack_map={**{f"safe_margin_{i}": 0.50 for i in range(30)}, "uplift_anchor_C02": -0.18},
        raw_stdout="X" * 20000, soft_warnings=["W" * 500 for _ in range(15)],
        eco_patch_files=("required_framing.dxf", "calc_memo.md"),
    )
    assert est_tokens(proj.payload) <= slices.audit_in_cap
    assert "-0.18" in proj.payload and "MISSING_FILE" in proj.payload and "required_framing.dxf" in proj.payload


def test_i1_i3_context_compactor_folds_above_trigger_and_respects_max_prompt() -> None:
    slices = TokenSlices(ctx_limit=12288)
    compactor = ContextCompactor(slices=slices)
    messages = [
        {"role": "system", "content": "You are a PLE physical engineering solver."},
        {"role": "user", "content": "Design steel girder B-14 per AISC 360-22 and ASCE 7-22."},
    ]
    for turn in range(16):
        messages.append({"role": "assistant", "content": f"Turn {turn} scratchpad: " + ("calc " * 320)})
        messages.append({"role": "tool", "content": f"Turn {turn} stdout: " + ("row,val\n" * 220)})
    before = est_messages_tokens(messages)
    assert before > slices.fold_trigger_tokens
    folded = compactor.fold(messages=messages, ssa_snapshot={"beam_depth_v2": "350 mm"}, open_eco_ticket={"ticket_id": "ECO-001", "patch_files": ["beam_schedule.csv"]})
    after = est_messages_tokens(folded)
    assert after <= slices.max_prompt_tokens and after < before
    assert folded[0]["role"] == "system" and "AISC 360-22" in folded[1]["content"]
    assert any("ECO-001" in m["content"] and "beam_depth_v2" in m["content"] for m in folded)


def test_i5_deterministic_fallback_when_audit_in_cap_is_tiny(tmp_path: Path) -> None:
    ws = tmp_path / "ws_tiny"
    ws.mkdir()
    (ws / "calc_memo.md").write_text("# Calc\n", encoding="utf-8")
    proj = SufficientStatisticProjector(slices=TokenSlices(ctx_limit=12288, audit_in_cap=32)).project(
        workspace_dir=ws, required_files=("calc_memo.md", "missing_plan.dxf"),
        slack_map={"shear_wall_W1": -0.09, "footing_bearing": 0.22},
        raw_stdout="long trace " * 500, soft_warnings=["check footnote"],
        eco_patch_files=("missing_plan.dxf",),
    )
    assert proj.used_deterministic_fallback is True
    assert proj.deterministic_verdict in ("FAIL", "BLOCKED")
    assert proj.wns == pytest.approx(-0.09)
