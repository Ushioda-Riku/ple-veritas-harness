"""tests/test_iter13_systems.py — Zero-mock pytest suite for Campaign 2 Iter 13 modules."""
from __future__ import annotations

import json
import os
from fractions import Fraction
from pathlib import Path

import numpy as np
import openpyxl
import pytest

from ple_engine.budget_controller import AdaptiveComputeRouter, ComputeAllocation
from ple_engine.llm_client import (
    CONTEXT_FULL,
    MAX_NUDGES,
    RESULT_CHARS,
    WRAP_UP,
    apply_nudge_step,
    clip_tool_output,
    ensure_wrap_up_message,
    resolve_reasoning_effort,
)
from ple_engine.main.mcs_perspective import Interval, interval_feasibility_presolve
from ple_engine.post.cross_file_consistency import audit_cross_file_consistency


# --- 1. Cross-File Consistency Gate (6 tests) ---

def test_clean_multi_file_parity(tmp_path: Path) -> None:
    (tmp_path / "ledger.json").write_text(json.dumps({"id": "P-101", "power_kw": 45.0, "head_m": 32.5}), encoding="utf-8")
    (tmp_path / "bom.csv").write_text("Tag,Power (kW),Head (m)\nP-101,45.02,32.5\n", encoding="utf-8")
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Pumps"
    ws.append(["Tag", "Power (kW)", "Head (m)"])
    ws.append(["P-101", 45.0, 32.5])
    wb.save(tmp_path / "schedule.xlsx")
    (tmp_path / "report.md").write_text("# P-101\n- Power: 45000 W\n- Head: 32.5 m\n", encoding="utf-8")
    report = audit_cross_file_consistency(tmp_path)
    assert report.passed is True and report.tuples_checked == 8 and report.tickets == []


def test_cross_file_numerical_contradiction(tmp_path: Path) -> None:
    (tmp_path / "ledger.json").write_text(json.dumps({"id": "B-12", "stress_mpa": 245.8}), encoding="utf-8")
    (tmp_path / "report.md").write_text("# B-12\n- Stress: 210.4 MPa\n", encoding="utf-8")
    report = audit_cross_file_consistency(tmp_path)
    assert report.passed is False and len(report.contradictions) == 1
    assert any(t["category"] == "CROSS_FILE_CONTRADICTION" for t in report.tickets)


def test_unit_scale_drift_10k_kw_vs_w(tmp_path: Path) -> None:
    (tmp_path / "ledger.json").write_text(json.dumps({"id": "P-101", "power_kw": 45.0}), encoding="utf-8")
    (tmp_path / "schedule.csv").write_text("Tag,Power (kW)\nP-101,45000.0\n", encoding="utf-8")
    report = audit_cross_file_consistency(tmp_path)
    assert report.passed is False and len(report.unit_drifts) == 1
    assert report.unit_drifts[0]["scale_10k"] == 3


def test_ungrounded_md_report_claim(tmp_path: Path) -> None:
    (tmp_path / "bom.csv").write_text("Tag,Power (kW)\nP-101,45.0\n", encoding="utf-8")
    (tmp_path / "report.md").write_text("# P-101\n- Power: 45.0 kW\n- Efficiency: 92.5 %\n", encoding="utf-8")
    report = audit_cross_file_consistency(tmp_path)
    assert report.passed is False and len(report.ungrounded_claims) == 1
    assert report.ungrounded_claims[0]["param"] == "efficiency"


def test_excel_formula_errors_and_uncached(tmp_path: Path) -> None:
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Switchboard"
    ws.append(["Tag", "Load (kW)", "Margin (kW)", "Total (kW)"])
    ws.append(["SWB-1", "#REF!", "#DIV/0!", "=B2+C2"])
    wb.save(tmp_path / "calc.xlsx")
    report = audit_cross_file_consistency(tmp_path)
    assert report.passed is False
    formula_errs = [e for e in report.excel_issues if e["category"] == "EXCEL_FORMULA_ERROR"]
    uncached = [e for e in report.excel_issues if e["category"] == "EXCEL_UNCACHED_FORMULA"]
    assert len(formula_errs) == 2 and len(uncached) == 1


def test_placeholder_detection_tbd_and_insert(tmp_path: Path) -> None:
    (tmp_path / "report.md").write_text("# Summary\n- Pump efficiency: TBD\n- Total cost: [INSERT VALUE]\n", encoding="utf-8")
    report = audit_cross_file_consistency(tmp_path)
    assert report.passed is False
    assert sum(1 for t in report.tickets if t["category"] == "RUBRIC_PLACEHOLDER") == 2


# --- 2. Moore Interval Feasibility Presolve (5 tests) ---

def test_interval_1ulp_outward_rounding_soundness() -> None:
    a, b = Interval(0.1, 0.2), Interval(0.3, 0.7)
    fa, fb = (Fraction(a.lo), Fraction(a.hi)), (Fraction(b.lo), Fraction(b.hi))
    for res, exact_vals in (
        (a + b, [x + y for x in fa for y in fb]),
        (a - b, [x - y for x in fa for y in fb]),
        (a * b, [x * y for x in fa for y in fb]),
        (a / b, [x / y for x in fa for y in fb]),
    ):
        assert Fraction(res.lo) < min(exact_vals) and Fraction(res.hi) > max(exact_vals)
    with pytest.raises(ZeroDivisionError):
        _ = a / Interval(-0.1, 0.2)


def test_interval_exact_monotone_power_enclosure() -> None:
    q_pow = Interval(0.05, 0.12).pow_monotone(1.852)
    q_samples = np.linspace(0.05, 0.12, 25) ** 1.852
    assert q_pow.lo < float(np.min(q_samples)) and q_pow.hi > float(np.max(q_samples))
    d_pow = Interval(0.10, 0.15).pow_monotone(-4.8704)
    d_samples = np.linspace(0.10, 0.15, 25) ** (-4.8704)
    assert d_pow.lo < float(np.min(d_samples)) and d_pow.hi > float(np.max(d_samples))
    with pytest.raises(ValueError):
        Interval(0.0, 0.1).pow_monotone(-4.8704)


def test_interval_presolve_prunes_infeasible_pipe_catalog() -> None:
    q_box = Interval(0.025, 0.035)
    pipes = [{"id": "DN50", "d_m": 0.050}, {"id": "DN100", "d_m": 0.100}, {"id": "DN125", "d_m": 0.125}, {"id": "DN150", "d_m": 0.150}, {"id": "DN200", "d_m": 0.200}]
    def vel_c(cand: dict) -> Interval:
        return (q_box / (Interval(cand["d_m"], cand["d_m"]).pow_monotone(2.0) * (0.25 * np.pi))) - 2.5
    feasible, pruned, cert = interval_feasibility_presolve(pipes, {"max_velocity": vel_c})
    assert [c["id"] for c in feasible] == ["DN125", "DN150", "DN200"]
    assert set(pruned.keys()) == {"DN50", "DN100"}
    assert cert["pruning_ratio"] == pytest.approx(0.4)


def test_interval_presolve_identifies_strictly_certified_beams() -> None:
    mu_box = Interval(160.0, 210.0)
    beams = [{"id": "W10x22", "phi_mn_knm": 140.0}, {"id": "W14x30", "phi_mn_knm": 185.0}, {"id": "W18x40", "phi_mn_knm": 260.0}]
    feasible, pruned, cert = interval_feasibility_presolve(beams, {"flex": lambda c: mu_box - float(c["phi_mn_knm"])})
    assert [c["id"] for c in feasible] == ["W14x30", "W18x40"]
    assert cert["strictly_certified_ids"] == ["W18x40"]


def test_interval_presolve_all_pruned_infeasible_certificate() -> None:
    q_box = Interval(0.05, 0.06)
    pipes = [{"id": "DN40", "d_m": 0.04}, {"id": "DN65", "d_m": 0.065}, {"id": "DN80", "d_m": 0.08}]
    feasible, pruned, cert = interval_feasibility_presolve(pipes, {"v": lambda c: (q_box / (Interval(c["d_m"], c["d_m"]).pow_monotone(2.0) * (0.25 * np.pi))) - 2.0})
    assert feasible == [] and cert["status"] == "ALL_PRUNED_INFEASIBLE"


# --- 3. Adaptive Compute Router (5 tests) ---

@pytest.mark.parametrize("model_name,ctx_limit", [("google-cloud/claude-opus-5-5", 200_000), ("google-cloud/gemini-4-neon", 1_000_000), ("qwen4-35b-a3b-fp8", 32_768)])
def test_regime1_no_kernel_always_prunes_thinking(model_name: str, ctx_limit: int) -> None:
    alloc = AdaptiveComputeRouter().allocate(model_name, ctx_limit, 18_000.0, False, 0.25, open_violations=3)
    assert isinstance(alloc, ComputeAllocation) and alloc.reasoning_effort == "low" and alloc.max_audit_rounds == 0


def test_regime2_kernel_grounded_claude_max_vs_gemini_high() -> None:
    r = AdaptiveComputeRouter()
    c = r.allocate("google-cloud/claude-opus-5-5", 200_000, 7_200.0, True, 0.55, open_violations=2)
    g = r.allocate("google-cloud/gemini-4-neon", 1_000_000, 7_200.0, True, 0.55, open_violations=2)
    assert c.reasoning_effort == "max" and g.reasoning_effort == "high" and g.compact_threshold_tokens == 150_000


def test_tight_context_12288_caps_audit_rounds_to_one() -> None:
    alloc = AdaptiveComputeRouter().allocate("qwen4-35b-a3b-fp8", 12_288, 7_200.0, True, 0.40, open_violations=3)
    assert alloc.reasoning_effort == "high" and alloc.max_audit_rounds <= 1


@pytest.mark.parametrize("wns", [0.95, 0.99, 1.0])
def test_optimal_stopping_halts_at_saturated_wns_zero_violations(wns: float) -> None:
    alloc = AdaptiveComputeRouter().allocate("google-cloud/claude-opus-5-5", 200_000, 7_200.0, True, wns, open_violations=0)
    assert alloc.reasoning_effort == "low" and alloc.max_audit_rounds == 0


def test_wall_clock_reserve_protection_under_low_remaining_sec() -> None:
    r = AdaptiveComputeRouter(audit_reserve_sec=900.0)
    assert r.allocate("claude", 200_000, 500.0, True, 0.60, open_violations=2).max_audit_rounds == 1
    assert r.allocate("claude", 200_000, 120.0, True, 0.60, open_violations=2).max_audit_rounds == 0
    crit = r.allocate("claude", 200_000, 60.0, True, 0.60, open_violations=2)
    assert crit.reasoning_effort == "low" and crit.max_audit_rounds == 0


# --- 4. Harbor Gateway Hardening (5 tests) ---

def test_resolve_reasoning_effort_gating() -> None:
    prev = os.environ.pop("REASONING_EFFORT", None)
    try:
        assert resolve_reasoning_effort("google-cloud/claude-opus-5-5") == "max"
        assert resolve_reasoning_effort("google-cloud/glm-5.2") == "max"
        assert resolve_reasoning_effort("google-cloud/gemini-4-neon") == "high"
        os.environ["REASONING_EFFORT"] = "medium"
        assert resolve_reasoning_effort("google-cloud/gemini-4-neon") == "medium"
    finally:
        if prev is None:
            os.environ.pop("REASONING_EFFORT", None)
        else:
            os.environ["REASONING_EFFORT"] = prev


def test_clip_tool_output_20k_middle_truncation() -> None:
    assert RESULT_CHARS == 20_000
    head = "HEADER:" + ("A" * 9_993)
    tail = ("Z" * 9_990) + ":TRACEBACK"
    clipped = clip_tool_output(head + ("M" * 5_000) + tail)
    assert clipped.startswith(head) and clipped.endswith(tail) and "5000" in clipped


@pytest.mark.parametrize("err", [
    "prompt is too long: 210432 tokens > 200000 maximum",
    "This model's maximum context length is 128000 tokens.",
    "The prompt exceeds the maximum prompt length of 32768",
    "Request exceeds the context window for gemini-4-neon",
    "Input exceeds the maximum token limit for this model",
])
def test_context_full_regex_matches_all_providers(err: str) -> None:
    assert CONTEXT_FULL.search(err) is not None
    assert CONTEXT_FULL.search("Bad Gateway 502") is None


def test_max_nudges_cap_and_empty_reply_suppression() -> None:
    assert MAX_NUDGES == 3
    msgs: list[dict] = [{"role": "user", "content": "Solve task"}]
    done, text, nudges, head = apply_nudge_step(msgs, "", "stop", False, 0, "")
    assert not done and nudges == 1 and all(m["role"] != "assistant" for m in msgs)
    done, text, nudges, head = apply_nudge_step(msgs, "Part 1 ", "length", False, nudges, head)
    assert not done and nudges == 2 and head == "Part 1 "
    done, text, nudges, head = apply_nudge_step(msgs, "Part 2 ", "length", False, nudges, head)
    assert not done and nudges == 3
    done, text, nudges, head = apply_nudge_step(msgs, "", "stop", False, nudges, head)
    assert done and text == "Part 1 Part 2 "


def test_wrap_up_idempotency() -> None:
    msgs: list[dict] = [{"role": "system", "content": "sys"}, {"role": "user", "content": "task"}]
    assert ensure_wrap_up_message(msgs) is True
    assert ensure_wrap_up_message(msgs) is False
    assert msgs.count(WRAP_UP) == 1
