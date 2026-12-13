"""Iteration 4 Module Tests: PDF Table/Title-Block Extractor, Pareto/Tornado Engine,
and Audit-Clean DXF Deliverable Generator (verified with LVSIsomorphismChecker)."""
from __future__ import annotations

from pathlib import Path

import pymupdf

from ple_engine.main.cad_export import export_engineering_dxf
from ple_engine.main.multi_objective_pareto import (
    compute_sensitivity_tornado,
    extract_feasible_pareto_2d,
)
from ple_engine.post.lvs_checker import LVSIsomorphismChecker, LVSSSAVariable
from ple_engine.pre.pdf_table_extractor import extract_pdf_engineering_data


def test_pdf_title_block_and_superseded_stamp_extraction(tmp_path: Path) -> None:
    pdf_path = tmp_path / "sheet_M101.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "SHEET M-101  REV B  2026-11-15  SUPERSEDED")
    page.insert_text((72, 110), "Design Flow: 0.085 m3/s")
    doc.save(str(pdf_path))
    doc.close()

    rep = extract_pdf_engineering_data(pdf_path)
    assert rep.page_count == 1
    meta = rep.pages[0]
    assert "M-101" in meta.sheet_numbers
    assert "B" in meta.revisions
    assert "2026-11-15" in meta.dates
    assert meta.is_superseded


def test_pareto_frontier_and_sensitivity_tornado() -> None:
    cands = [
        {"id": "A", "capex": 10000, "lcc_npv": 90000, "feasible": False},  # infeasible -> excluded
        {"id": "B", "capex": 14000, "lcc_npv": 85000, "feasible": True},
        {"id": "C", "capex": 18000, "lcc_npv": 72000, "feasible": True},
        {"id": "D", "capex": 20000, "lcc_npv": 75000, "feasible": True},   # dominated by C
        {"id": "E", "capex": 26000, "lcc_npv": 68000, "feasible": True},
    ]
    frontier = extract_feasible_pareto_2d(cands)
    assert [p.candidate_id for p in frontier] == ["B", "C", "E"]

    drivers = compute_sensitivity_tornado(
        lambda p: p["capex"] + 12.0 * p["energy_kw"] * p["rate"],
        {"capex": 20000.0, "energy_kw": 50.0, "rate": 100.0},
        rel_step=0.10,
    )
    assert drivers[0].param in ("energy_kw", "rate")
    assert drivers[-1].param == "capex"


def test_cad_export_passes_audit_and_lvs_isomorphism(tmp_path: Path) -> None:
    dxf_path = export_engineering_dxf(
        tmp_path / "plant_layout.dxf",
        title="Cooling Plant Pipe Routing",
        revision="Rev 2",
        equipment_boxes=[("PUMP-S1", 0.0, 0.0, 2.0, 1.2)],
        pipe_routes=[("CHW-SUPPLY", [(0.0, 2.0, 3.0), (4.0, 2.0, 3.0), (4.0, 2.0, 2.4), (10.0, 2.0, 2.4)])],
        key_metrics={"total_flow_m3s": 0.09, "lcc_npv_usd": 310800.0},
    )
    assert dxf_path.is_file() and dxf_path.stat().st_size > 1000

    lvs = LVSIsomorphismChecker(
        [
            LVSSSAVariable("total_flow_m3s", 1, 0.09, ("total_flow_m3s",), "m3/s"),
            LVSSSAVariable("lcc_npv_usd", 1, 310800.0, ("lcc_npv_usd",), "USD"),
        ]
    )
    res = lvs.check_directory(tmp_path)
    assert res["passed"], f"LVS failed: {res['violations']}"
