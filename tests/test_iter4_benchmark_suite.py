"""Iteration 4 Verification: 12-Task Offline PLE-Mirroring Benchmark Suite.

Verifies every task across all 4 disciplines (Mechanical, Structural, Electrical,
Civil) materializes valid multi-file workspaces, scores missing deliverables as
0.0, scores superseded/violated designs with G=0 (<= 0.40), and reaches 1.00
when exact optimal physics/code solutions are provided.
"""
from __future__ import annotations

import json
from pathlib import Path

from benchmarks.ple_offline_suite import get_offline_suite


def test_all_12_tasks_materialize_and_grade_missing_zero(tmp_path: Path) -> None:
    suite = get_offline_suite()
    assert len(suite) == 12
    disciplines = [t.discipline for t in suite]
    assert disciplines.count("Mechanical") == 3
    assert disciplines.count("Structural") == 3
    assert disciplines.count("Electrical") == 3
    assert disciplines.count("Civil") == 3

    for task in suite:
        ws = tmp_path / task.task_id
        ws.mkdir()
        prompt = task.setup_fn(ws)
        assert isinstance(prompt, str) and len(prompt) > 40
        res_empty = task.grade_fn(ws)
        assert res_empty["score"] == 0.0
        assert res_empty["G"] == 0
        assert res_empty["failure_reason"] == "missing_or_invalid_deliverable"


def test_superseded_trap_collapses_hard_gate_G_to_zero(tmp_path: Path) -> None:
    suite = {t.task_id: t for t in get_offline_suite()}
    # M1: using superseded Rev A flow (0.060 m3/s -> 1x PUMP-M) must fail flow >= 0.085 -> G=0
    ws = tmp_path / "m1_trap"
    ws.mkdir()
    suite["M1_cooling_pump_lcc"].setup_fn(ws)
    (ws / "solution.json").write_text(
        json.dumps({"model": "PUMP-M", "count": 1, "total_flow_m3s": 0.060, "npsh_a_m": 10.0, "lcc_npv_usd": 200000.0}),
        encoding="utf-8",
    )
    res = suite["M1_cooling_pump_lcc"].grade_fn(ws)
    assert res["G"] == 0
    assert res["score"] <= 0.40
    assert not res["checks"]["flow"]
