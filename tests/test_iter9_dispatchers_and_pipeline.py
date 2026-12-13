"""Zero-mock Iteration 9 pytest suite for Pre-Pipeline and Domain Dispatchers."""
from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from ple_engine.domains.elec_civil_dispatch import run_elec_civil_check
from ple_engine.domains.mech_struct_dispatch import run_mech_struct_check
from ple_engine.pre.pipeline import PrePipelineBundle, run_pre_pipeline


def test_run_pre_pipeline_empty_workspace_no_crash(tmp_path: Path) -> None:
    prompt = "Generate /app/output/summary.json with key `safety_factor` and total load (kN)."
    bundle = run_pre_pipeline(tmp_path, prompt)

    assert isinstance(bundle, PrePipelineBundle)
    assert bundle.stage0_snapshot.files == {}
    assert bundle.quarantined_ids == []
    assert bundle.blocking_conflicts == []
    assert bundle.dim_traps == []

    block = bundle.to_prompt_block()
    assert "/app/output/summary.json" in block
    assert "Stage-0 Baseline Files: 0" in block


def test_run_pre_pipeline_superseded_quarantine_and_active_retention(tmp_path: Path) -> None:
    (tmp_path / "spec_23_31_00_rev0.md").write_text(
        "# Section 23 31 00 Rev 0\nDate: 2026-01-10\nBeam clearance >= 50 mm.\n",
        encoding="utf-8",
    )
    (tmp_path / "spec_23_31_00_rev1_addendum.md").write_text(
        "# Section 23 31 00 Rev 1 (Addendum 1)\nDate: 2026-02-15\n"
        "Supersedes spec_23_31_00_rev0.md.\nBeam clearance >= 100 mm.\n",
        encoding="utf-8",
    )
    (tmp_path / "loads_schedule.csv").write_text("member,axial_load_kN\nB-101,125.0\n", encoding="utf-8")

    prompt = (
        "Read the active specs and loads_schedule.csv, then save the final report to "
        "/app/output/compliance_report.pdf and /app/output/results.csv with columns `member`, `clearance` (mm)."
    )
    bundle = run_pre_pipeline(tmp_path, prompt)
    assert len(bundle.stage0_snapshot.files) == 3
    deliv_paths = {d["path"] for d in bundle.deliverable_spec["deliverables"]}
    assert "/app/output/compliance_report.pdf" in deliv_paths
    assert "/app/output/results.csv" in deliv_paths


def test_run_pre_pipeline_strict_json_round_trip(tmp_path: Path) -> None:
    (tmp_path / "notes.md").write_text("Design pressure: 150 psig\n", encoding="utf-8")
    out_dir = tmp_path / "_pre_artifacts"

    bundle = run_pre_pipeline(
        tmp_path,
        "Export results to output/metrics.json with keys `max_stress`, `pressure` (Pa).",
        out_dir=out_dir,
    )
    parsed = json.loads(bundle.to_json())
    assert parsed == bundle.to_dict()
    assert "notes.md" in parsed["stage0_snapshot"]["files"]
    assert json.loads((out_dir / "pre_bundle.json").read_text(encoding="utf-8")) == parsed


def test_dispatch_valid_asme_b31_3() -> None:
    out = run_mech_struct_check(
        "asme_b31_3_wall_thickness",
        {
            "P_design": 500.0,
            "D_od": 6.625,
            "S_allow": 20000.0,
            "corrosion_allow": 0.0625,
            "t_nom_selected": 0.280,
            "nps_in": 6.0,
        },
    )
    assert out["check_name"] == "asme_b31_3_wall_thickness"
    assert out["passed"] is True
    assert out["errors"] == []


def test_dispatch_strict_validation_errors() -> None:
    with pytest.raises(ValueError, match="Unknown check_name"):
        run_mech_struct_check("unknown_kernel", {})

    with pytest.raises(ValueError, match="unknown keys"):
        run_mech_struct_check(
            "asme_b31_3_wall_thickness",
            {"P_design": 500.0, "D_od": 6.625, "S_allow": 20000.0, "bad_param": 1},
        )

    with pytest.raises(ValueError, match="missing required keys"):
        run_mech_struct_check("asme_b31_3_wall_thickness", {"P_design": 500.0})


def test_dispatch_json_serializable_with_inf_deflection_ratio() -> None:
    out = run_mech_struct_check(
        "serviceability_deflection_check",
        {
            "span_ft": 20.0,
            "E_ksi": 29000.0,
            "I_eff_in4": 500.0,
            "w_dead_klf": 0.8,
            "w_live_klf": 0.0,
        },
    )
    assert out["passed"] is True
    assert out["metrics"]["delta_live_in"] == 0.0
    assert out["metrics"]["actual_L_over_delta_live"] == "Infinity"
    serialized = json.dumps(out, allow_nan=False)
    assert json.loads(serialized)["metrics"]["actual_L_over_delta_live"] == "Infinity"


def test_dispatch_hardy_cross_with_dict_pipes() -> None:
    res = run_elec_civil_check(
        "hardy_cross_network",
        {
            "pipes": [
                {"pipe_id": "P1", "length_m": 500.0, "diameter_m": 0.30, "q_init_m3s": 0.08, "c_hw": 120.0},
                {"pipe_id": "P2", "length_m": 500.0, "diameter_m": 0.30, "q_init_m3s": 0.02, "c_hw": 120.0},
            ],
            "loops": [[[0, 1], [1, -1]]],
        },
    )
    assert res["check_name"] == "hardy_cross_network"
    assert res["converged"] is True
    assert math.isclose(res["flows_m3s"]["P1"], 0.05, abs_tol=1e-5)
    assert math.isclose(res["flows_m3s"]["P2"], 0.05, abs_tol=1e-5)


def test_dispatch_rejects_unknown_key_and_malformed_loop_pair() -> None:
    with pytest.raises(ValueError, match="unexpected parameter"):
        run_elec_civil_check("stormwater_runoff", {"method": "rational", "c_coef": 0.6})

    with pytest.raises(ValueError, match="sign in"):
        run_elec_civil_check(
            "hardy_cross_network",
            {
                "pipes": [{"pipe_id": "P1", "length_m": 100.0, "diameter_m": 0.2, "q_init_m3s": 0.05}],
                "loops": [[[0, 2]]],
            },
        )


def test_dispatch_radial_vd_tree_strict_json_serializable() -> None:
    res = run_elec_civil_check(
        "cumulative_radial_vd_tree",
        {
            "segments": [
                {"node_id": "MDP", "parent_id": None, "seg_type": "feeder", "current_a": 200.0, "v_nom_v": 480.0, "length_m": 100.0, "r_ohm_km": 0.35, "x_ohm_km": 0.14, "pf": 0.90, "phases": 3},
                {"node_id": "SUB1", "parent_id": "MDP", "seg_type": "feeder", "current_a": 80.0, "v_nom_v": 208.0, "length_m": 50.0, "r_ohm_km": 0.55, "x_ohm_km": 0.15, "pf": 0.90, "phases": 3},
                {"node_id": "BR1", "parent_id": "SUB1", "seg_type": "branch", "current_a": 16.0, "v_nom_v": 120.0, "length_m": 30.0, "r_ohm_km": 2.50, "x_ohm_km": 0.18, "pf": 0.95, "phases": 1},
            ]
        },
    )
    payload = json.dumps(res, allow_nan=False)
    decoded = json.loads(payload)
    assert decoded["status"] == "FAIL"
    assert decoded["governing_mode"] == "cumulative_vd:BR1"
    assert decoded["intermediates"]["worst_path"] == ["MDP", "SUB1", "BR1"]
