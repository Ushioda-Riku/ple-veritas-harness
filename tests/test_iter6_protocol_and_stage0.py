"""Zero-mock pytest suite for Iteration 6 protocol guards and Stage-0 audit."""

from __future__ import annotations

import asyncio
from pathlib import Path
import zipfile

import pytest

from ple_engine.pre.stage0_audit import Stage0BaselineSnapshot
from ple_engine.protocol_guards import (
    HarborToolGate,
    HarnessState,
    append_assistant_turn,
    can_start_model_request,
    canonicalize_tool_arguments,
    finalize_with_reverify,
    parse_verifier_verdict,
)


class _DummySession:
    """Minimal in-memory session object (zero unittest.mock)."""

    def __init__(self, remaining_sec: float | None = 300.0) -> None:
        self._remaining_sec = remaining_sec
        self.cancelled = asyncio.Event()
        self.final_message = ""
        self.logs: list[str] = []

    def time_left(self) -> float | None:
        return self._remaining_sec

    async def log(self, text: str) -> None:
        self.logs.append(text)


def _write_xlsx(path: Path, sheet_xml: str) -> None:
    """Creates a real OOXML .xlsx archive on disk using stdlib zipfile."""
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(
            "[Content_Types].xml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
            '<Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
            "</Types>",
        )
        zf.writestr(
            "xl/workbook.xml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            '<sheets><sheet name="Sheet1" sheetId="1" r:id="rId1" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"/></sheets>'
            "</workbook>",
        )
        zf.writestr("xl/worksheets/sheet1.xml", sheet_xml)


def test_harbor_tool_gate_caps_concurrency_at_8() -> None:
    async def _run() -> tuple[int, int]:
        gate = HarborToolGate(limit=8)
        active = 0
        peak = 0

        async def _executor(name: str, args: dict[str, object]) -> str:
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(0.02)
            active -= 1
            return f"{name}:{args['idx']}"

        calls = [
            {
                "id": f"call_{i}",
                "function": {"name": "read_file", "arguments": f'{{"idx": {i}}}'},
            }
            for i in range(20)
        ]
        results = await gate.run_batch(calls, _executor)
        return peak, len(results)

    peak, count = asyncio.run(_run())
    assert count == 20
    assert peak <= 8
    assert peak == 8


@pytest.mark.parametrize(
    "raw_args",
    [
        '{"x": NaN}',
        '{"x": Infinity}',
        '{"x": -Infinity}',
        '["not", "an", "object"]',
        '{"unterminated": 1',
    ],
)
def test_canonicalize_tool_arguments_rejects_invalid_and_non_standard_json(
    raw_args: str,
) -> None:
    fn = {"name": "bash", "arguments": raw_args}
    args, err = canonicalize_tool_arguments(fn)
    assert args is None
    assert err is not None
    assert fn["arguments"] == "{}"


def test_canonicalize_tool_arguments_accepts_valid_json() -> None:
    fn = {"name": "write_file", "arguments": '{"path": "/app/out.txt", "n": 42}'}
    args, err = canonicalize_tool_arguments(fn)
    assert err is None
    assert args == {"path": "/app/out.txt", "n": 42}
    assert fn["arguments"] == '{"path": "/app/out.txt", "n": 42}'


def test_append_assistant_turn_rejects_empty_turns() -> None:
    messages: list[dict[str, object]] = []
    assert append_assistant_turn(messages, {"role": "assistant", "content": None}) is False
    assert append_assistant_turn(messages, {"role": "assistant", "content": "   \n"}) is False
    assert append_assistant_turn(
        messages, {"role": "assistant", "content": "", "tool_calls": []}
    ) is False
    assert messages == []

    assert append_assistant_turn(messages, {"role": "assistant", "content": "Done."}) is True
    assert append_assistant_turn(
        messages,
        {"role": "assistant", "content": None, "tool_calls": [{"id": "1"}]},
    ) is True
    assert len(messages) == 2


def test_parse_verifier_verdict_empty_is_fail() -> None:
    for empty in ("", "   ", "\n\t", None):
        verdict = parse_verifier_verdict(empty)
        assert verdict.passed is False
        assert "FAIL" in verdict.feedback

    assert parse_verifier_verdict("PASS").passed is True
    assert parse_verifier_verdict("**PASS**.").passed is True
    assert parse_verifier_verdict("1. Missing table in report.docx").passed is False


def test_can_start_model_request_reserve_gate() -> None:
    assert can_start_model_request(10.0, 15.0) is False
    assert can_start_model_request(15.0, 15.0) is False
    assert can_start_model_request(15.01, 15.0) is True
    assert can_start_model_request(None, 15.0) is True


def test_finalize_with_reverify_fires_after_mutation() -> None:
    async def _run() -> tuple[int, bool, str]:
        session = _DummySession(remaining_sec=120.0)
        state = HarnessState()
        calls = 0

        async def _deterministic_verify(_sess: _DummySession) -> tuple[bool, str]:
            nonlocal calls
            calls += 1
            return True, "all deliverables verified"

        out_clean = await finalize_with_reverify(
            session, state, "initial summary", _deterministic_verify
        )
        assert calls == 0
        assert out_clean == "initial summary"

        state.mark_mutated()
        out_mutated = await finalize_with_reverify(
            session, state, "updated summary", _deterministic_verify
        )
        return calls, state.mutated_since_verify, out_mutated

    calls, still_dirty, summary = asyncio.run(_run())
    assert calls == 1
    assert still_dirty is False
    assert summary == "updated summary"


def test_stage0_baseline_excludes_untouched_legacy_ref_and_catches_new_defects(
    tmp_path: Path,
) -> None:
    legacy_xlsx = tmp_path / "legacy_input.xlsx"
    _write_xlsx(
        legacy_xlsx,
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        '<sheetData><row r="1">'
        '<c r="A1" t="e"><f>SUM(#REF!)</f><v>#REF!</v></c>'
        "</row></sheetData></worksheet>",
    )

    baseline = Stage0BaselineSnapshot.capture(tmp_path)

    worker_xlsx = tmp_path / "deliverable_calc.xlsx"
    _write_xlsx(
        worker_xlsx,
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        '<sheetData><row r="1">'
        '<c r="A1"><v>10</v></c>'
        '<c r="A2"><v>20</v></c>'
        '<c r="A3"><f>SUM(A1:A2)</f></c>'
        "</row></sheetData></worksheet>",
    )

    bad_dxf = tmp_path / "layout_bad.dxf"
    bad_dxf.write_text("NOT_A_DXF_HEADER\n0\nGARBAGE\n", encoding="utf-8")

    bad_ifc = tmp_path / "model_bad.ifc"
    bad_ifc.write_text("CORRUPT_IFC_WITHOUT_ISO_10303_21;\n", encoding="utf-8")

    report = baseline.audit(tmp_path)
    findings_text = "\n".join(str(f) for f in report.findings)

    assert "legacy_input.xlsx" not in findings_text
    assert "deliverable_calc.xlsx" in findings_text
    assert "layout_bad.dxf" in findings_text
    assert "model_bad.ifc" in findings_text
    assert report.passed is False
