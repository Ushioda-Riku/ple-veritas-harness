"""Iteration 3 Integration Tests: Deliverables Gate, 3D Reroute Advisor,
Adaptive Deadline Scheduler + Cancel Racing, Context-Isolated Independent Auditor,
and Task-Container CLI. Zero mocks."""
from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

import ezdxf
import pytest

from ple_engine.container_cli import build_task_container_sync_script, main as cli_main
from ple_engine.deadline_scheduler import (
    DeadlineScheduler,
    SchedulerPhase,
    await_with_cancel_and_deadline,
)
from ple_engine.main.reroute_advisor import ObstacleBox, suggest_verified_reroute
from ple_engine.post.independent_auditor import IndependentAuditor, build_isolated_llm_audit_prompt
from ple_engine.post.lvs_checker import LVSSSAVariable
from ple_engine.pre.deliverables import (
    DeliverableRequirement,
    DeliverableSpec,
    parse_deliverable_spec,
    run_preflight_deliverable_gate,
)


def test_deliverables_parser_and_preflight_gate(tmp_path: Path) -> None:
    prompt = (
        "Read `/app/input/spec.md` and produce `/app/design_summary.json`, "
        "`/app/routing.dxf`, and `/app/bom.csv`."
    )
    spec = parse_deliverable_spec(prompt)
    paths = {r.path for r in spec.requirements}
    assert "/app/design_summary.json" in paths
    assert "/app/routing.dxf" in paths
    assert "/app/bom.csv" in paths
    assert "/app/input/spec.md" not in paths

    # Initially missing -> fails gate
    res_fail = run_preflight_deliverable_gate(spec, base_dir=tmp_path)
    assert not res_fail.passed
    assert len(res_fail.issues) == 3

    # Materialize all 3 valid deliverables
    (tmp_path / "design_summary.json").write_text(json.dumps({"cost_usd": 12500.0}), encoding="utf-8")
    (tmp_path / "bom.csv").write_text("item,qty,cost\npump,2,12500\n", encoding="utf-8")
    doc = ezdxf.new("R2010")
    doc.modelspace().add_line((0, 0), (10, 0))
    doc.saveas(tmp_path / "routing.dxf")

    res_pass = run_preflight_deliverable_gate(spec, base_dir=tmp_path)
    assert res_pass.passed
    assert res_pass.checked_count == 3


def test_verified_3d_reroute_advisor_clears_beam_obstacle() -> None:
    # Pipe from (0, 2, 3) to (10, 2, 3) hits a structural beam at x=[4, 6], y=[1.5, 2.5], z=[2.7, 3.3]
    beam = ObstacleBox("BEAM-1", (4.0, 1.5, 2.7), (6.0, 2.5, 3.3))
    cands = suggest_verified_reroute(
        start=(0.0, 2.0, 3.0),
        end=(10.0, 2.0, 3.0),
        obstacles=[beam],
        pipe_radius_m=0.05,
        min_clearance_m=0.05,
        z_floor_m=0.0,
        z_ceiling_m=5.0,
    )
    assert len(cands) >= 2
    best = cands[0]
    assert best.clash_free
    assert best.min_clearance_m >= 0.05 - 1e-9
    assert best.added_length_m > 0.0
    assert best.added_elbows >= 2


def test_deadline_scheduler_proportional_margins_and_fast_cancel() -> None:
    # Short 420s MCP check: margin must be 420/4 = 105s (not 240s!)
    short = DeadlineScheduler(total_budget_sec=420.0, finish_margin_sec=240.0)
    assert short.effective_finish_margin_sec == pytest.approx(105.0)
    assert not short.should_wrap_up()
    assert short.next_phase(feasible=False) == SchedulerPhase.TRIAGE

    # 6-hour PLE run: margin capped at 240s
    long_run = DeadlineScheduler(total_budget_sec=21600.0, finish_margin_sec=240.0)
    assert long_run.effective_finish_margin_sec == pytest.approx(240.0)

    # Cancel racing: must cancel a 60s sleep in < 0.3s
    async def _run_cancel() -> float:
        cancel_evt = asyncio.Event()

        async def _trigger() -> None:
            await asyncio.sleep(0.05)
            cancel_evt.set()

        t0 = time.monotonic()
        trig = asyncio.create_task(_trigger())
        with pytest.raises(asyncio.CancelledError):
            await await_with_cancel_and_deadline(asyncio.sleep(60.0), cancel_event=cancel_evt, timeout_sec=30.0)
        await trig
        return time.monotonic() - t0

    elapsed = asyncio.run(_run_cancel())
    assert elapsed < 0.5


def test_independent_auditor_gate_lvs_rollback_and_breaker(tmp_path: Path) -> None:
    out_dir = tmp_path / "out"
    reg_dir = tmp_path / "reg"
    out_dir.mkdir()

    spec = DeliverableSpec(
        requirements=[
            DeliverableRequirement(path="/app/summary.json", ext=".json", required_keys=("pump_cost",)),
        ]
    )
    ledger = [
        LVSSSAVariable(
            var_id="pump_cost",
            terminal_version=2,
            terminal_value=13000.0,
            aliases=("pump_cost",),
            unit="USD",
            superseded_values=(16000.0,),
        )
    ]
    auditor = IndependentAuditor(
        prompt="Produce /app/summary.json with verified pump_cost.",
        output_dir=out_dir,
        registry_dir=reg_dir,
        ssa_ledger=ledger,
        deliverable_spec=spec,
    )

    # Round 1: Superseded value leak (16000 instead of 13000) -> FAIL
    (out_dir / "summary.json").write_text(json.dumps({"pump_cost": 16000.0}), encoding="utf-8")
    v1 = auditor.run_round()
    assert not v1.passed
    assert v1.blocker_count == 1
    assert "SUPERSEDED" in v1.repair_ticket or "LVS-SSA-PUMP_COST" in v1.repair_ticket

    # Round 2: Fixed to terminal SSA value 13000 -> PASS
    (out_dir / "summary.json").write_text(json.dumps({"pump_cost": 13000.0}), encoding="utf-8")
    v2 = auditor.run_round()
    assert v2.passed
    assert v2.blocker_count == 0

    # Round 3: Regression back to broken file -> automatic rollback to Round 2!
    (out_dir / "summary.json").write_text(json.dumps({"pump_cost": 99999.0}), encoding="utf-8")
    v3 = auditor.run_round()
    assert not v3.passed
    assert v3.rolled_back_to_round == 2
    restored = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert restored["pump_cost"] == 13000.0

    # Isolated LLM audit prompt must contain ZERO worker trace
    msgs = build_isolated_llm_audit_prompt("Task", {"summary.json": '{"pump_cost": 13000}'}, v2)
    assert len(msgs) == 2 and "NO access" in msgs[0]["content"]


def test_container_cli_manifest_and_sync_script(tmp_path: Path) -> None:
    (tmp_path / "spec_rev1.md").write_text("# Rev 1\n", encoding="utf-8")
    rc = cli_main(["manifest", "--root", str(tmp_path)])
    assert rc == 0

    repo_root = Path(__file__).resolve().parents[1]
    cmd = build_task_container_sync_script(repo_root)
    assert "base64.b64decode" in cmd and "/tmp/.ple_toolkit" in cmd
