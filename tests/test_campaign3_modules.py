"""Comprehensive unit & edge-case tests for Campaign 3 (Loops 1-8) modules."""
from __future__ import annotations

import math
import zlib
from pathlib import Path

import pytest

# Loop 1: ZBSO Lattice
from ple_engine.pre.zbso_lattice import (
    DocClass,
    LifecycleStatus,
    Opacity,
    SpanRecord,
    canonicalize_scope_keys,
    normalize_rev,
    run_zbso,
)

# Loop 2: CAD/BIM Extractor
from ple_engine.pre.cad_bim_extractor import (
    StreamingIFCIndex,
    convert_unit,
    decode_dxf_text,
    parse_arch_length_inches,
    resolve_header_tree,
)

# Loop 3: Hard-Gate Constrained Optimizer
from ple_engine.main.hard_gate_optimizer import (
    ExprNode,
    HardConstraint,
    HardGateOptimizer,
    Interval,
    IntervalConstraint,
    diagnose_iis,
    hc4_revise,
    solve_maxfs,
)

# Loop 4: SSA Design Ledger & WNS/TNS Sensitivity
from ple_engine.main.ssa_design_ledger import (
    CyclicDependencyError,
    DesignLedger,
    SlackSensitivityController,
)

# Loop 5: V1 Commit Gate
from ple_engine.main.v1_commit_gate import (
    BudgetState,
    CandidateMetrics,
    FlightPhase,
    V1CommitGate,
)

# Loop 6: Gemini 4 Neon EOQ, CliffCompaction & MemTrace SHA-256
from ple_engine.artifact_ledger import ArtifactLedger
from ple_engine.llm_client import VeritasLLMClient

# Loop 7: Post-Processing LVS Parity, DXF/IFC/PDF Inspectors, SQLite WAL MCP Ledger & Pareto Arbitrator
from ple_engine.post.preflight_lvs_mcp import (
    MCPLedger,
    MonotonicParetoArbitrator,
    check_numeric_parity,
    inspect_dxf_dimensions,
    inspect_ifc_integrity,
    inspect_pdf_integrity,
)

# Loop 8: Chow-Robbins VoI Stopping & Fail-Safe High Reasoning Effort
from ple_engine.post.voi_stopping import ReasoningEffortScheduler, VoIAuditController


# ---------------------------------------------------------------------------
# Loop 1 Tests: ZBSO Lattice
# ---------------------------------------------------------------------------


def test_zbso_opaque_full_and_delta_resolution() -> None:
    base = SpanRecord(
        span_id="e1",
        doc_id="DWG:S-101",
        file_path="S-101.pdf",
        doc_class=DocClass.BASE_SPEC,
        status=LifecycleStatus.IFC,
        rev_tuple=normalize_rev("Rev 0"),
        effective_ts=20260105,
        opacity=Opacity.OPAQUE_FULL,
        scope_keys=frozenset({"S-101", "1/S-101", "2/S-101"}),
    )
    delta = SpanRecord(
        span_id="e2",
        doc_id="DWG:SK-S01",
        file_path="SK-S01.pdf",
        doc_class=DocClass.ADDENDUM,
        status=LifecycleStatus.IFC,
        rev_tuple=normalize_rev("Rev 1"),
        effective_ts=20260310,
        opacity=Opacity.OPAQUE_DELTA,
        scope_keys=frozenset({"2/S-101"}),
    )
    res = run_zbso([base, delta])
    assert any(s.span_id == "e2" for s in res.zbuffer["2/S-101"].frontier)
    assert any(s.span_id == "e1" for s in res.zbuffer["1/S-101"].frontier)
    assert len(canonicalize_scope_keys("Section 03 30 00")) >= 1


def test_zbso_tarjan_scc_cycle_quarantine() -> None:
    s1 = SpanRecord(
        "a", "DOC:A", "a.pdf", DocClass.RFI_OFFICIAL, LifecycleStatus.IFC, (1, 0), 20260201,
        Opacity.OPAQUE_DELTA, frozenset({"X"}), explicit_targets=frozenset({"b"}),
    )
    s2 = SpanRecord(
        "b", "DOC:B", "b.pdf", DocClass.RFI_OFFICIAL, LifecycleStatus.IFC, (2, 0), 20260202,
        Opacity.OPAQUE_DELTA, frozenset({"X"}), explicit_targets=frozenset({"a"}),
    )
    res = run_zbso([s1, s2])
    assert len(res.circular_anomalies) >= 1


# ---------------------------------------------------------------------------
# Loop 2 Tests: CAD/BIM Extractor
# ---------------------------------------------------------------------------


def test_arch_feet_inches_and_units_and_dxf_glyphs() -> None:
    val_in = parse_arch_length_inches("12'-6 1/2\"")
    assert val_in is not None
    assert math.isclose(val_in, 12 * 12 + 6.5, rel_tol=1e-6)
    assert math.isclose(convert_unit(10.0, "kW", "W"), 10_000.0, rel_tol=1e-9)
    decoded = decode_dxf_text("2x %%c12.5 %%p0.1 @ 45%%d")
    assert "Ø" in decoded or "12.5" in decoded
    assert "±" in decoded and "°" in decoded


def test_streaming_ifc_and_header_tree(tmp_path: Path) -> None:
    ifc = tmp_path / "sample.ifc"
    ifc.write_text(
        "ISO-10303-21;\nDATA;\n"
        "#1=IFCPROJECT('id',$,'Proj',$,$,$,$,$,#2);\n"
        "#2=IFCUNITASSIGNMENT((#3));\n"
        "#3=IFCSIUNIT(*,.LENGTHUNIT.,$,.METRE.);\n"
        "ENDSEC;\nEND-ISO-10303-21;\n",
        encoding="utf-8",
    )
    idx = StreamingIFCIndex(ifc)
    assert idx.raw(1) is not None
    assert idx.find_dangling_refs() == []
    cols, data_rows = resolve_header_tree([["Load", "Load", "Temp"], ["Dead", "Live", "Max"]])
    assert len(cols) == 3
    assert cols[0].key == "Load" and cols[2].key == "Temp"
    assert len(data_rows) == 1


# ---------------------------------------------------------------------------
# Loop 3 Tests: Hard-Gate Constrained Optimizer
# ---------------------------------------------------------------------------


def test_hc4_revise_zero_div_even_power_and_infeasibility() -> None:
    x = ExprNode.var("x")
    # 1 / x <= -1 over [-2, 2] -> safely contracts without crash
    c_div = IntervalConstraint("inv", ExprNode.const(1.0) / x, Interval(-math.inf, -1.0))
    r_div = hc4_revise({"x": Interval(-2.0, 2.0)}, [c_div])
    assert r_div.feasible

    # x^2 <= -0.1 -> immediately proven infeasible
    c_infeas = IntervalConstraint("sq_neg", x ** 2, Interval(-math.inf, -0.1))
    r_infeas = hc4_revise({"x": Interval(-2.0, 2.0)}, [c_infeas])
    assert not r_infeas.feasible
    assert r_infeas.proven_infeasible_by == "sq_neg"

    # x^2 in [1, 4] over [-2, 2] retains symmetric hull containing +-1.5
    c_even = IntervalConstraint("sq_band", x ** 2, Interval(1.0, 4.0))
    r_even = hc4_revise({"x": Interval(-2.0, 2.0)}, [c_even])
    assert r_even.feasible and r_even.domains["x"].contains(1.5) and r_even.domains["x"].contains(-1.5)


def test_nonlinear_iis_maxfs_and_phase2_hard_gate() -> None:
    # Infeasible 3-constraint core + 2 irrelevant constraints
    bounds = {"x": (0.0, 2.0), "y": (0.0, 2.0)}
    constraints = [
        HardConstraint("circle", lambda p: p["x"] ** 2 + p["y"] ** 2 - 1.0),
        HardConstraint("x_min", lambda p: 0.8 - p["x"]),
        HardConstraint("y_min", lambda p: 0.8 - p["y"]),
        HardConstraint("irrel1", lambda p: p["x"] - 10.0),
        HardConstraint("irrel2", lambda p: p["y"] - 10.0),
    ]
    iis = diagnose_iis(bounds, constraints)
    assert not iis.feasible
    assert set(iis.iis_names) == {"circle", "x_min", "y_min"}

    maxfs = solve_maxfs(bounds, constraints)
    assert len(maxfs.satisfied_names) >= 4

    # Feasible Phase-II optimization: min x + y s.t. x + y >= 1.5
    opt = HardGateOptimizer(max_evals_per_phase=300)
    res = opt.solve(
        bounds={"x": (0.0, 3.0), "y": (0.0, 3.0)},
        objective=lambda p: p["x"] + p["y"],
        constraints=[HardConstraint("sum_ge_1.5", lambda p: 1.5 - (p["x"] + p["y"]))],
    )
    assert res.feasible and res.hard_gate_g == 1
    assert math.isclose(res.objective_value, 1.5, abs_tol=1e-3)


# ---------------------------------------------------------------------------
# Loop 4 Tests: SSA Design Ledger & WNS/TNS Sensitivity
# ---------------------------------------------------------------------------


def test_ssa_design_ledger_diamond_stale_cycle_and_rollback() -> None:
    ledger = DesignLedger()
    ledger.set_param("A", 10.0, unit="kW")
    ledger.set_param("B", 20.0, unit="kW", depends_on=["A"])
    ledger.set_param("C", 30.0, unit="kW", depends_on=["A"])
    ledger.set_param("D", 50.0, unit="kW", depends_on=["B", "C"])
    snap = ledger.snapshot()

    # Cycle must raise and leave state uncorrupted
    with pytest.raises(CyclicDependencyError):
        ledger.set_param("A", 11.0, depends_on=["D"])
    assert ledger.current("A").value == 10.0

    # Updating A marks B, C, D transitively STALE in topological order
    ledger.set_param("A", 12.0, unit="kW")
    assert set(ledger.stale_variables().keys()) == {"B", "C", "D"}
    order = ledger.recompute_order()
    assert order.index("B") < order.index("D") and order.index("C") < order.index("D")

    # Rollback restores clean snapshot
    ledger.rollback(snap)
    assert ledger.current("A").value == 10.0
    assert ledger.stale_variables() == {}


def test_wns_tns_mixed_unit_sensitivity_and_short_circuit() -> None:
    ctrl = SlackSensitivityController()
    # Mixed 18-order-of-magnitude scales: x1 ~ 1e-9, x2 ~ 1e9, x3 = 0
    pt = {"x1": 1e-9, "x2": 1e9, "x3": 0.0}
    bnds = {"x1": (0.0, 1e-8), "x2": (0.0, 1e10), "x3": (-1.0, 1.0)}
    slacks = {
        "margin": lambda p: -0.5 + (p["x1"] / 1e-9) * 0.1 + (p["x2"] / 1e9) * 0.2 + p["x3"] * 0.1,
    }
    summary = ctrl.evaluate_slacks(pt, slacks)
    assert summary.wns < 0.0 and summary.failing_count == 1
    recs = ctrl.rank_fixes(pt, slacks, bounds=bnds)
    assert len(recs) == 3
    assert all(not math.isnan(r.d_slack_d_param) for r in recs)
    # Passing state short-circuits cleanly
    assert ctrl.rank_fixes({"x1": 10.0}, {"ok": lambda p: p["x1"]}) == []


# ---------------------------------------------------------------------------
# Loop 5 Tests: V1 Commit Gate
# ---------------------------------------------------------------------------


def test_v1_commit_gate_monotonic_phases_bvi_and_rollback(tmp_path: Path) -> None:
    gate = V1CommitGate(snapshot_root=tmp_path / "bvi")
    report = tmp_path / "report.md"
    report.write_text("baseline v1", encoding="utf-8")

    # Unidirectional phase progression
    assert gate.update_phase(BudgetState(100, 1000, 10, 100)) == FlightPhase.EXPLORE
    assert gate.update_phase(BudgetState(600, 1000, 10, 100)) == FlightPhase.V1_COMMIT
    # Never goes backward even if budget estimate relaxes
    assert gate.update_phase(BudgetState(100, 1000, 10, 100)) == FlightPhase.V1_COMMIT
    assert gate.update_phase(BudgetState(850, 1000, 10, 100)) == FlightPhase.FINAL_APPROACH
    assert not gate.allow_mutation("exploratory_rewrite")[0]
    assert gate.allow_mutation("preflight")[0]

    # Strict lexicographic promotion and atomic rollback
    ok1, _ = gate.try_promote([report], CandidateMetrics(True, 0, 1, 0.80, 1.0))
    assert ok1
    report.write_text("corrupted draft", encoding="utf-8")
    ok2, _ = gate.try_promote([report], CandidateMetrics(False, 2, 0, 0.90, 1.2))
    assert not ok2
    restored_ok, restored_files = gate.rollback_to_incumbent()
    assert restored_ok and str(report.resolve()) in restored_files
    assert report.read_text(encoding="utf-8") == "baseline v1"


# ---------------------------------------------------------------------------
# Loop 6 Tests: EOQ Epoch, Idle Compaction, CliffCompaction & MemTrace SHA-256
# ---------------------------------------------------------------------------


def test_llm_eoq_idle_compaction_and_cliff_compaction() -> None:
    client = VeritasLLMClient(model="google-cloud/gemini-4-neon", api_key="test_key")
    client._ema_cache_miss_rate = 0.0
    k_low_miss = client.compute_eoq_epoch_turns()
    client._ema_cache_miss_rate = 0.25
    k_high_miss = client.compute_eoq_epoch_turns()
    assert 4 <= k_high_miss <= k_low_miss <= 20

    big_msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "x" * 240_000}]
    client._last_call_monotonic = 1000.0
    assert not client.should_opportunistic_compact(big_msgs, now_monotonic=1269.0)
    assert client.should_opportunistic_compact(big_msgs, now_monotonic=1271.0)

    raw_turns = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "task"},
        {"role": "tool", "content": "A" * 1200},
        {"role": "assistant", "content": "ok"},
        {"role": "tool", "content": "B" * 1200},
        {"role": "assistant", "content": "recent1"},
        {"role": "user", "content": "recent2"},
        {"role": "assistant", "content": "recent3"},
    ]
    c1 = client.cliff_compact_from_canonical(raw_turns, prefix_len=2, keep_last=3, max_obs_chars=500)
    c2 = client.cliff_compact_from_canonical(raw_turns, prefix_len=2, keep_last=3, max_obs_chars=500)
    assert c1 == c2
    assert "[CLIFF_COMPACTED" in c1[2]["content"]
    assert c1[-1]["content"] == "recent3"


def test_memtrace_sha256_stale_evidence(tmp_path: Path) -> None:
    ledger = ArtifactLedger(root_dir=tmp_path / "ledger")
    data_file = tmp_path / "calc.py"
    data_file.write_text("x = 42\n", encoding="utf-8")
    _, rec = ledger.ingest_tool_output("run_bash", "output=42", step=1, bound_file_paths=[data_file])
    assert rec is not None
    assert ledger.restore_trace(rec.obs_id).status == "VALID"

    # Mutating 1 byte invalidates trace
    data_file.write_text("x = 43\n", encoding="utf-8")
    res_mut = ledger.restore_trace(rec.obs_id)
    assert res_mut.status == "STALE_EVIDENCE" and res_mut.body is None

    # Deleting file invalidates cleanly without raising
    data_file.unlink()
    res_del = ledger.restore_trace(rec.obs_id)
    assert res_del.status == "STALE_EVIDENCE" and "DELETED" in str(res_del.reasons)


# ---------------------------------------------------------------------------
# Loop 7 Tests: LVS Parity, DXF/IFC/PDF Inspectors, MCP Ledger & Pareto Arbitrator
# ---------------------------------------------------------------------------


def test_exact_numeric_parity_and_scale_traps() -> None:
    assert check_numeric_parity("1.2450", "1.25").status == "PASS"
    assert check_numeric_parity("1.2450", "1.3").status == "CHAIN_ROUNDING_WARN"
    assert check_numeric_parity("12340", "1.23e4").status == "PASS"
    assert check_numeric_parity("1.5", "1500", unit="kW").status == "UNIT_SCALE_DRIFT"
    assert check_numeric_parity("2.5", "250", unit="bar").status == "UNIT_SCALE_DRIFT"
    assert check_numeric_parity("-0.0", "0.00").status == "PASS"


def test_dxf_ifc_pdf_inspectors_and_mcp_pareto_arbitrator(tmp_path: Path) -> None:
    # DXF override vs <> placeholder
    dxf = tmp_path / "plan.dxf"
    dxf.write_text("0\nDIMENSION\n1\n<> mm\n42\n150.0\n0\nDIMENSION\n1\n200.0\n42\n150.0\n0\nEOF\n", encoding="utf-8")
    dxf_res = inspect_dxf_dimensions(dxf)
    assert dxf_res.status == "FAIL" and dxf_res.metrics["override_mismatches"] == 1

    # IFC dangling ref
    ifc = tmp_path / "bad.ifc"
    ifc.write_text("#1=IFCPROJECT('a',$,'P',$,$,$,$,$,#99);\n", encoding="utf-8")
    ifc_res = inspect_ifc_integrity(ifc)
    assert ifc_res.status == "FAIL" and ifc_res.metrics["dangling_count"] == 1

    # Valid minimal PDF with FlateDecode stream
    pdf = tmp_path / "ok.pdf"
    comp = zlib.compress(b"BT (Hello) Tj ET")
    pdf.write_bytes(b"%PDF-1.4\n1 0 obj << /Filter /FlateDecode >> stream\n" + comp + b"\nendstream\n%%EOF\n")
    assert inspect_pdf_integrity(pdf).status == "PASS"

    # SQLite WAL MCPLedger RAW pinning + Phase-Split Arbitrator
    art = tmp_path / "bom.csv"
    art.write_text("item,qty\npump,2\n", encoding="utf-8")
    mcp = MCPLedger(tmp_path / "mcp.sqlite3")
    ok, _, _ = mcp.plan_action("order-001", "submit_po", {"qty": 2}, [art])
    assert ok
    mcp.mark_verified("order-001", "PO#123")
    assert mcp.check_raw_parity()[0]
    # Duplicate verified action blocked
    assert not mcp.plan_action("order-001", "submit_po", {"qty": 2}, [art])[0]
    # Mutating artifact after VERIFIED triggers RAW_STALE_EXTERNAL_REF
    art.write_text("item,qty\npump,3\n", encoding="utf-8")
    assert not mcp.check_raw_parity()[0]

    arb = MonotonicParetoArbitrator(mcp_ledger=mcp)
    assert arb.evaluate_candidate(0, [1.0, 0.8]).action == "ACCEPT"
    # Regression after VERIFIED external MCP action -> HELD_COMPENSATION_REQUIRED
    assert arb.evaluate_candidate(2, [0.0, 0.5]).action == "HELD_COMPENSATION_REQUIRED"


# ---------------------------------------------------------------------------
# Loop 8 Tests: Chow-Robbins VoI Stopping & Fail-Safe High Effort Ratchet
# ---------------------------------------------------------------------------


def test_voi_stopping_and_effort_ratchet() -> None:
    voi = VoIAuditController()
    # Critical violations always force audit
    d1 = voi.decide_next_audit(critical_violations=2, delta_cost_audit_usd=0.25, current_det_score=0.4)
    assert d1.should_audit and d1.p_defect == 1.0

    # Two consecutive non-updating rounds trigger Pareto stop when critical_violations == 0
    voi.observe_round(checks_failed=0, checks_passed=10, llm_defect_found=False, bvi_improved=False)
    voi.observe_round(checks_failed=0, checks_passed=10, llm_defect_found=False, bvi_improved=False)
    d2 = voi.decide_next_audit(critical_violations=0, delta_cost_audit_usd=0.25, current_det_score=0.95)
    assert not d2.should_audit

    sched = ReasoningEffortScheduler(p_safe_ucb=0.20)
    # Mechanical phase with all 5 conditions satisfied -> medium
    assert sched.select_effort(
        phase_tag="io_format", critical_violations=0, ucb_90_defect=0.10, hard_problem_flag=False, has_verified_bvi=True
    ) == "medium"
    # Formulation phase -> always high
    assert sched.select_effort(
        phase_tag="formulation", critical_violations=0, ucb_90_defect=0.05, hard_problem_flag=False, has_verified_bvi=True
    ) == "high"
    # Ratchet locks high permanently for io_format after any failure
    sched.record_failure_in_phase("io_format")
    assert sched.select_effort(
        phase_tag="io_format", critical_violations=0, ucb_90_defect=0.05, hard_problem_flag=False, has_verified_bvi=True
    ) == "high"
