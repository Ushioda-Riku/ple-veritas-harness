"""Iteration 2 comprehensive test suite covering all upgraded modules (zero mocks)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import ezdxf
import numpy as np
import openpyxl
from ortools.linear_solver import pywraplp

from ple_engine.artifact_ledger import ArtifactLedger, ConstraintRecord
from ple_engine.budget_controller import EngineeringPhase, LagrangianBudgetController
from ple_engine.domains import elec_civil as ec
from ple_engine.domains import mech_struct as ms
from ple_engine.main.advanced_solver import (
    PipeCatalogEntry,
    QuickXplainMinimizer,
    add_pwl_pipe_headloss,
    partition_and_tear_flowsheet,
    polish_continuous_setpoints,
    wegstein_accelerate,
)
from ple_engine.main.geom_exact import (
    OBB,
    extract_dxf_polygons,
    obb_obb_sat_clearance,
    segment_aabb_distance,
)
from ple_engine.paradigm.dof_hazop_eco import (
    ECOPatcher,
    audit_degrees_of_freedom,
    run_hazop_probe,
)
from ple_engine.post.lvs_checker import LVSIsomorphismChecker, LVSSSAVariable
from ple_engine.pre.extract_cad_excel import extract_dxf_deterministic, extract_excel_cells


def test_excel_dual_open_and_dxf_block_expansion(tmp_path: Path) -> None:
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Summary"
    ws.merge_cells("A1:B1")
    ws["A1"] = "Design Flow"
    ws["C1"] = "=SUM(A2:A3)"  # Uncomputed formula when written by openpyxl
    wb_path = tmp_path / "calc.xlsx"
    wb.save(wb_path)

    recs = extract_excel_cells(wb_path)
    by_coord = {r.coord: r for r in recs}
    assert by_coord["B1"].value == "Design Flow"
    assert "MERGED_CELL_EXPANDED" in by_coord["B1"].flags
    assert "UNCOMPUTED_FORMULA" in by_coord["C1"].flags

    # DXF with nested block + $INSUNITS=4 (mm)
    doc = ezdxf.new("R2010")
    doc.header["$INSUNITS"] = 4
    blk = doc.blocks.new(name="TAG_BLK")
    blk.add_text("FLOW = 120 GPM", dxfattribs={"insert": (1000.0, 2000.0), "layer": "0"})
    doc.modelspace().add_blockref("TAG_BLK", insert=(0.0, 0.0), dxfattribs={"layer": "0"})
    dxf_path = tmp_path / "plan.dxf"
    doc.saveas(dxf_path)

    dxf_res = extract_dxf_deterministic(dxf_path)
    assert dxf_res.unit_scale_to_m == 0.001
    assert any("FLOW = 120 GPM" in t["text"] for t in dxf_res.texts)


def test_quickxplain_pwl_hydraulics_nlp_polish_and_wegstein() -> None:
    # 1. QuickXplain on synthetic conflict {c2, c4}
    def oracle(active: frozenset[str]) -> bool:
        return not ({"c2", "c4"} <= active)

    qx = QuickXplainMinimizer(oracle).minimize(["bg1"], ["c1", "c2", "c3", "c4", "c5"])
    assert set(qx.iis_ids) == {"c2", "c4"}

    # 2. SOS2 Hazen-Williams PWL MILP
    solver = pywraplp.Solver.CreateSolver("SCIP")
    assert solver is not None
    cat = [
        PipeCatalogEntry("DN100", 0.10, 130.0, 3.0, 40.0),
        PipeCatalogEntry("DN150", 0.15, 130.0, 3.0, 70.0),
    ]
    h = add_pwl_pipe_headloss(solver, "P1", length_m=100.0, catalog=cat, num_segments=8, exact_equality=True)
    solver.Add(h.q_var == 0.02)
    solver.Add(h.hf_var <= 3.0)
    solver.Minimize(sum(c.unit_cost_per_m * 100.0 * h.z_vars[c.item_id] for c in cat))
    assert solver.Solve() == pywraplp.Solver.OPTIMAL
    assert h.z_vars["DN150"].solution_value() > 0.9

    # 3. Continuous NLP polish
    pol = polish_continuous_setpoints(
        x_milp=np.array([2.5, 2.5]),
        lb=np.array([0.0, 0.0]),
        ub=np.array([10.0, 10.0]),
        cost_fn=lambda x: float((x[0] - 1.0) ** 2 + (x[1] - 3.0) ** 2),
        eq_fn=lambda x: np.array([x[0] + x[1] - 4.0]),
    )
    assert pol.accepted is True
    assert np.allclose(pol.x, [1.0, 3.0], atol=1e-4)

    # 4. Tarjan SCC + Wegstein fixed-point acceleration
    blocks = partition_and_tear_flowsheet({"A": ["B"], "B": ["C"], "C": ["B", "D"], "D": []})
    cyclic = [b for b in blocks if b.is_cyclic]
    assert len(cyclic) == 1 and set(cyclic[0].nodes) == {"B", "C"}

    # Fixed point x = 0.5*x + 2.0 -> x* = 4.0
    wres = wegstein_accelerate(lambda x: 0.5 * x + 2.0, np.array([0.0]), tol=1e-8)
    assert wres.converged is True
    assert math.isclose(float(wres.x[0]), 4.0, abs_tol=1e-6)


def test_exact_3d_segment_aabb_obb_sat_and_dxf_polygons(tmp_path: Path) -> None:
    # Thin flange AABB missed by coarse sampling if segment crosses at t=0.503
    res = segment_aabb_distance(
        np.array([0.0, 0.0, 0.0]),
        np.array([10.0, 0.0, 0.0]),
        np.array([5.02, -0.5, -0.5]),
        np.array([5.04, 0.5, 0.5]),
        radius=0.05,
    )
    assert res.distance == 0.0
    assert res.signed_clearance < -0.05

    # Rotated OBB SAT clearance
    ang = math.radians(45.0)
    R = np.array([[math.cos(ang), -math.sin(ang), 0.0], [math.sin(ang), math.cos(ang), 0.0], [0.0, 0.0, 1.0]])
    obb_a = OBB(np.array([0.0, 0.0, 0.0]), np.eye(3), np.array([1.0, 1.0, 1.0]))
    obb_b = OBB(np.array([3.0, 0.0, 0.0]), R, np.array([0.5, 0.5, 0.5]))
    sat = obb_obb_sat_clearance(obb_a, obb_b, clearance_req=2.0, exact_when_beyond_req=True)
    assert sat.colliding is False
    expected_dist = 3.0 - 1.0 - math.sqrt(0.5)
    assert math.isclose(sat.signed_distance, expected_dist, abs_tol=1e-5)

    # DXF polygon extraction in mm -> meters
    doc = ezdxf.new("R2010")
    doc.header["$INSUNITS"] = 4
    doc.modelspace().add_lwpolyline([(0, 0), (10000, 0), (10000, 5000), (0, 5000)], close=True, dxfattribs={"layer": "PARCEL"})
    dxf_p = tmp_path / "site.dxf"
    doc.saveas(dxf_p)
    polys, meta = extract_dxf_polygons(dxf_p)
    assert meta["unit_scale_to_m"] == 0.001
    assert math.isclose(polys["PARCEL"][0].area, 50.0, rel_tol=1e-6)


def test_lvs_multi_format_artifact_ledger_budget_and_paradigm(tmp_path: Path) -> None:
    out_dir = tmp_path / "deliverables"
    out_dir.mkdir()
    (out_dir / "summary.json").write_text(json.dumps({"total_cost": 13000.0}), encoding="utf-8")
    (out_dir / "report.md").write_text("- Total Cost (USD): 16000.0\n", encoding="utf-8")

    checker = LVSIsomorphismChecker([
        LVSSSAVariable("total_cost", 2, 13000.0, aliases=("total cost",), unit="USD", superseded_values=(16000.0,))
    ])
    lvs_res = checker.check_directory(out_dir)
    assert lvs_res["passed"] is False
    assert any(v.category == "SUPERSEDED_SSA_LEAK" for v in lvs_res["violations"])

    # ArtifactLedger externalization + APEC compaction
    ledger = ArtifactLedger(root_dir=tmp_path / "ledger", externalize_threshold_chars=200, compact_at_tokens=50, keep_recent_turns=2)
    ledger.upsert_constraint(ConstraintRecord("C-1", "spec.pdf", "Sec 2", "<= 2.5", "m/s", "verified", 1))
    stub, rec = ledger.ingest_tool_output("bash", "ERROR: INFEASIBLE\n" + ("line data\n" * 40), step=1)
    assert rec is not None and "[EXTERNALIZED_OBSERVATION]" in stub
    sl = ledger.read_ledger_slice(rec.obs_id, regex="INFEASIBLE")
    assert "INFEASIBLE" in sl

    msgs = [{"role": "system", "content": "sys"}]
    ledger.freeze_zone3(msgs)
    for i in range(6):
        msgs.append({"role": "user", "content": f"turn {i} " + ("x" * 100)})
    compacted, did_compact = ledger.maybe_compact(msgs)
    assert did_compact is True
    assert len(compacted) < len(msgs)

    # Budget controller
    bc = LagrangianBudgetController("google-cloud/gemini-4-neon")
    assert bc.select_effort(EngineeringPhase.IIS_RESOLVE) in ("low", "medium", "high")
    bc_claude = LagrangianBudgetController("google-cloud/claude-opus-5-5")
    cached_msgs = bc_claude.apply_cache_control([{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}])
    assert isinstance(cached_msgs[0]["content"], list)

    # Paradigm modules: DoF, HAZOP, ECO
    dof = audit_degrees_of_freedom(["Q", "D", "v"], ["Q"], {"e1": ["Q", "D", "v"]})
    assert dof.status == "UNDER_CONSTRAINED" and dof.dof == 1

    haz = run_hazop_probe(
        calc_fn=lambda p: {"stress": p["load"] / p["area"]},
        nominal_params={"load": 90.0, "area": 1.0},
        limits={"stress": ("<=", 100.0)},
        perturb_scale=0.20,
    )
    assert haz.n_inversions >= 1

    eco = ECOPatcher()
    eco.add_dependency("load", "stress")
    eco.bind_file("stress", "calc.xlsx")
    eco.bind_file("other_var", "unrelated.md")
    ticket = eco.generate_ticket(["load"])
    assert ticket.patch_files == ("calc.xlsx",)
    assert ticket.frozen_files == ("unrelated.md",)


def test_domain_kernels_mech_struct_and_elec_civil() -> None:
    # Mechanical & Structural
    les = ms.les_fire_mesh_check(q_dot_kw=1000.0, dx_m=0.10, u_max_ms=5.0, dt_s=0.01)
    assert les.status == "PASS"
    hx = ms.hx_lmtd_ntu(2.0, 4180.0, 80.0, 2.0, 4180.0, 20.0, ua_w_k=8360.0)
    assert math.isclose(hx["Q_W"], hx["Q_lmtd_check_W"], rel_tol=1e-9)
    lcc = ms.nist_hb135_lcc_npv(100_000.0, 10_000.0, 2_000.0, 5000.0, 5.0, 2.0, 3.0, 20, 0.05, energy_esc_rate=0.05)
    assert math.isfinite(lcc["NPV_LCC"])
    asce = ms.asce7_22_load_combos(D=20.0, L=40.0, S=30.0, W=25.0, Eh=15.0, s_ds=1.0)
    assert asce["max_val"] > 80.0

    # Electrical & Civil
    nec = ec.nec_ampacity_ocpd_vd("3/0", design_amps=180.0, system_voltage_ll=480.0, phases=3, length_ft=150.0)
    assert nec.passed is True
    pv = ec.nec_705_12_solar_busbar(200.0, 200.0, 32.0, opposite_end_fed=True)
    assert pv.passed is True
    bc = ec.bearing_capacity(6.0, 6.0, 3.0, 0.0, 32.0, 120.0, 130.0, Dw=2.0, applied_q_gross=2500.0)
    assert bc.metrics["gwt_case"] == 1
    cpm = ec.solve_cpm({"A": (4.0, []), "B": (6.0, [("A", "FS", 0.0)]), "C": (3.0, [("A", "FS", 0.0)])})
    assert cpm.metrics["project_duration"] == 10.0
    assert cpm.metrics["critical_path"] == ["A", "B"]
