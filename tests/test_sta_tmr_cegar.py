import zipfile
import pytest

from ple_engine.paradigm.sta_tmr_cegar import (
    ChannelEvaluators,
    CornerSpec,
    Counterexample,
    DeliverableManifest,
    MultiCornerSTASignoff,
    Predicate,
    STAConstraint,
    SurgicalCEGARGate,
    SurgicalGateError,
    SurgicalState,
)


def test_selective_tmr_fires_only_below_tau_guard_and_isolates_dissenter():
    clean_calls, art_calls = [], []
    constraints = [
        STAConstraint("deflection_mm", limit=20.0, sense="<="),
        STAConstraint("stress_mpa", limit=250.0, sense="<="),
    ]
    corners = [CornerSpec("nominal", {"f": 1.0}), CornerSpec("lrfd_peak", {"f": 1.2})]

    def primary(s, c, k):
        return 10.0 * k.overrides["f"] if c.name == "deflection_mm" else 205.0 * k.overrides["f"]

    def cleanroom(s, c, k):
        clean_calls.append((c.name, k.name))
        return 246.0

    def artifact(s, c, k):
        art_calls.append((c.name, k.name))
        return 190.0

    rep = MultiCornerSTASignoff(
        constraints, corners, ChannelEvaluators(primary, cleanroom, artifact), tau_guard=0.10
    ).run({})

    assert rep.tmr_triggered_count == 1
    assert clean_calls == [("stress_mpa", "lrfd_peak")]
    assert art_calls == [("stress_mpa", "lrfd_peak")]
    assert rep.tmr_faults[0].v_median == pytest.approx(246.0)
    assert rep.tmr_faults[0].dissenting_channels == ("deliverable_readback",)
    assert not rep.all_hard_gates_passed


def test_surgical_cegar_fsm_refinement_and_atomic_rollback(tmp_path):
    ws = tmp_path / "workspace"
    ws.mkdir()
    gate = SurgicalCEGARGate(checkpoint_root=tmp_path / "ckpts")

    with pytest.raises(SurgicalGateError):
        gate.time_out({"beam_depth": 350}, lambda c, m: True)

    gate.sign_in(
        DeliverableManifest(required_files=("calc.csv", "design.dxf")),
        initial_predicates=[Predicate("p_depth", "depth>=300", lambda c: c["beam_depth"] >= 300)],
    )
    cand = {"beam_depth": 350, "clearance": 240}
    assert gate.time_out(cand, lambda c, m: True)

    (ws / "calc.csv").write_text("beam_depth,350\n", encoding="utf-8")
    (ws / "design.dxf").write_text("0\nSECTION\n0\nEOF\n", encoding="utf-8")
    ckpt = gate.snapshot_if_improved(ws, score=0.78, cost=120000.0, wns=0.05)
    assert ckpt is not None

    ce = Counterexample("p_clr", "clr>=250", Predicate("p_clr", "clr>=250", lambda c: c["clearance"] >= 250))
    assert gate.refine_from_counterexample(ce) == 2
    assert gate.state == SurgicalState.SIGN_IN
    assert gate.check_abstract(cand) == (False, ("p_clr",))

    (ws / "calc.csv").write_text("beam_depth,#REF!\n", encoding="utf-8")
    out = gate.sign_out(ws, current_score=0.0, current_wns=-0.1, deadline_triggered=True)
    assert out.rolled_back and out.state == SurgicalState.ROLLED_BACK
    assert out.submitted_score == pytest.approx(0.78)
    assert "#REF!" not in (ws / "calc.csv").read_text(encoding="utf-8")


def test_integrity_scanner_catches_xlsx_formula_error(tmp_path):
    ws = tmp_path / "ws_xlsx"
    ws.mkdir()
    with zipfile.ZipFile(ws / "schedule.xlsx", "w") as zf:
        zf.writestr("xl/worksheets/sheet1.xml", "<worksheet><c t='e'><v>#DIV/0!</v></c></worksheet>")

    gate = SurgicalCEGARGate(checkpoint_root=tmp_path / "ckpts")
    gate.sign_in(DeliverableManifest(required_files=("schedule.xlsx",)))
    integ = gate.verify_workspace_integrity(ws)
    assert not integ.passed
    assert "#DIV/0!" in integ.corrupt_files["schedule.xlsx"]
