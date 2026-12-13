"""Stage 2 readiness tests: model-aware compaction, XLSX preflight, full-effort loop, Rubric/MCP prompts."""

from __future__ import annotations

import json
import subprocess
import sys
import zipfile
from pathlib import Path

import yaml

import harness
from ple_engine.llm_client import VeritasLLMClient, resolve_compact_at_tokens


def _make_minimal_xlsx(path: Path, sheet_xml: str) -> None:
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("xl/worksheets/sheet1.xml", sheet_xml)


def test_model_aware_compact_at_tokens() -> None:
    assert resolve_compact_at_tokens("google-cloud/gemini-4-neon", "auto") == 320_000
    assert resolve_compact_at_tokens("google-cloud/claude-opus-5-5", "auto") == 150_000
    assert resolve_compact_at_tokens("openai/gpt-6-astra", "auto") == 200_000
    assert resolve_compact_at_tokens("openai-compatible/qwen4-35b", "auto") == 96_000
    assert resolve_compact_at_tokens("google-cloud/gemini-4-neon", "180000") == 180_000


def test_soft_vs_forced_compaction_preserves_more_context() -> None:
    client = VeritasLLMClient(
        model="google-cloud/gemini-4-neon",
        base_url="http://127.0.0.1:9/v1",
        api_key="test",
        compact_at_tokens=100,
    )
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "brief"},
    ]
    for i in range(12):
        msgs.append({"role": "tool", "tool_call_id": f"c{i}", "content": f"HEAD_{i}_" + ("x" * 2000) + f"_TAIL_{i}"})

    # Soft compaction keeps 10 most recent tool outputs untouched and preserves 800+500 chars on older ones
    assert client.compact_messages(msgs, force=False) is True
    assert "compacted at epoch boundary" in msgs[2]["content"]
    assert "compacted at epoch boundary" in msgs[3]["content"]
    assert len(msgs[2]["content"]) > 1300
    assert "compacted at epoch boundary" not in msgs[4]["content"]

    # Forced compaction compacts recent turns too for emergency overflow recovery
    assert client.compact_messages(msgs, force=True) is True
    assert "compacted at epoch boundary" in msgs[-1]["content"]


def test_preflight_detects_xlsx_formula_error_and_uncached(tmp_path: Path) -> None:
    out_dir = tmp_path / "deliverables"
    out_dir.mkdir()
    bad_xlsx = out_dir / "cost_schedule.xlsx"
    _make_minimal_xlsx(
        bad_xlsx,
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        '<sheetData>'
        '<row r="1">'
        '<c r="A1" t="e"><f>1/0</f><v>#DIV/0!</v></c>'
        '<c r="B1"><f>SUM(A1:A10)</f></c>'
        '</row>'
        '</sheetData>'
        '</worksheet>',
    )
    script = tmp_path / "_preflight.py"
    script.write_text(harness.CONTAINER_PREFLIGHT_SCRIPT, encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, str(script), str(tmp_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads(proc.stdout.strip().splitlines()[-1])
    cats = {iss["category"] for iss in data["issues"]}
    assert "XLSX_FORMULA_ERROR" in cats
    assert "XLSX_UNCACHED_FORMULA" in cats


def test_preflight_passes_clean_cached_xlsx(tmp_path: Path) -> None:
    out_dir = tmp_path / "deliverables"
    out_dir.mkdir()
    ok_xlsx = out_dir / "clean_schedule.xlsx"
    _make_minimal_xlsx(
        ok_xlsx,
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        '<sheetData>'
        '<row r="1"><c r="A1"><f>2+2</f><v>4</v></c></row>'
        '</sheetData>'
        '</worksheet>',
    )
    script = tmp_path / "_preflight.py"
    script.write_text(harness.CONTAINER_PREFLIGHT_SCRIPT, encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, str(script), str(tmp_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads(proc.stdout.strip().splitlines()[-1])
    assert data["checked_count"] == 1
    assert data["issues"] == []


def test_rubric_and_submission_yaml_config() -> None:
    assert "Go/No-Go or Pass/Fail" in harness.WORKER_SYSTEM
    assert "disposition matrix" in harness.WORKER_SYSTEM
    assert "Go/No-Go or Pass/Fail" in harness.AUDITOR_SYSTEM
    assert harness.WRAP_UP_SEC == 240.0
    assert harness.OBS_CLIP_CHARS == 20_000
    assert harness.EFFORT_SCHEDULE == "full"

    sub = yaml.safe_load(Path("submission.yaml").read_text(encoding="utf-8"))
    assert sub["model_api"] == "google-cloud/gemini-4-neon"
    assert sub["env"]["COMPACT_AT_TOKENS"] == "auto"
