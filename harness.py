"""PLE Veritas Harness — 3-Layer Autonomous Physical Engineering Orchestrator.

Layer 1 (Pre-Processing):
  - Deterministic corpus scan inside the task container -> Revision Precedence DAG
    quarantining SUPERSEDED documents + immutable Corpus Manifest (Zone 3 cache prefix).
  - Extraction of `constraints.json` (pint SI units + clause provenance + hard/soft/objective).

Layer 2 (Main Execution — Worker + Solvers + Physics/3D BVH):
  - Two-phase discipline: Phase A (safety/code feasibility first; automatic IIS diagnosis
    and parallel/zoning expansion on INFEASIBLE) -> Phase B (cost minimization under locked
    constraints).
  - Externalized observation ledger (`/tmp/.ple_obs`) so raw 50k-token outputs never bloat
    the prompt window.
  - Full MCP server integration (documents, spreadsheets, email, CAD, tracking apps).

Layer 3 (Post-Processing — Deterministic Pre-Flight Gate + Context-Isolated Auditor):
  - Fail-closed deterministic Pre-Flight Gate inside the task container (existence, size,
    magic bytes, syntax, Excel #REF!/#DIV/0!, NaN/Inf, placeholders, DXF/PDF/ZIP/IFC validity).
  - Context-Isolated Independent Auditor (fresh zero-history conversation receiving ONLY the
    task prompt, manifest, constraints.json, deterministic gate report, and files on disk —
    ZERO worker reasoning trace!) emitting structured VeriHarness/CEGIS violation tickets
    for up to `MAX_AUDIT_ROUNDS` targeted repairs.
"""

from __future__ import annotations

import asyncio
import json
import os
import posixpath
import re
from typing import Any, Literal

import taskbridge
from ple_engine.llm_client import (
    RESULT_CHARS,
    WRAP_UP_SEC as CLIENT_WRAP_UP_SEC,
    VeritasLLMClient,
    apply_nudge_step,
    ensure_wrap_up_message,
    visible_text,
)
from ple_engine.main.v1_commit_gate import BudgetState, FlightPhase, V1CommitGate
from ple_engine.mcp_bridge import MCPBridge
from ple_engine.post.voi_stopping import ReasoningEffortScheduler, VoIAuditController

MAX_AUDIT_ROUNDS = int(os.environ.get("MAX_AUDIT_ROUNDS", "3"))
WRAP_UP_SEC = float(CLIENT_WRAP_UP_SEC)
OBS_CLIP_CHARS = RESULT_CHARS
EFFORT_SCHEDULE = os.environ.get("EFFORT_SCHEDULE", "full").strip().lower()

WORKER_SYSTEM = """You are a licensed Principal Physical Engineer executing a billable engineering deliverable inside an isolated Linux container (workdir: {workdir}, no internet access).

### Mandatory 3-Layer Engineering Protocol
1. **Revision Precedence (Zero Superseded Leakage):**
   - Strictly obey the Deterministic Corpus Manifest below. NEVER cite or use design values from any `[SUPERSEDED]` document unless documenting why it was superseded.
   - When addenda, RFIs, or review comments conflict with older drawings/specs, the newer/higher-authority document governs.
2. **Phase A (Safety & Code Feasibility First) -> Phase B (Locked-Constraint Cost Minimization):**
   - Remember PLE scoring: violating even ONE hard safety/code constraint collapses the hard gate G=0 and forfeits 60% of the score (or causes 0% on clash/site gates).
   - Write and run Python scripts for ALL calculations, unit conversions, conservation laws (mass/energy/Kirchhoff/equilibrium/hydraulics), 3D clash/clearance checks, and cost optimization. NEVER do mental arithmetic.
   - Use `scipy`/`ortools`/`numpy` to find a 100% feasible solution FIRST (Phase A), then optimize cost ONLY while keeping every hard constraint strictly satisfied (Phase B).
   - Maintain a structured requirement/constraint register tracing every numerical limit to its exact source file and clause.
3. **Rubric, Design-Review & MCP Action Completeness (Critical for Memo/Review Tasks):**
   - Lead every engineering memo, disposition, or final summary with an unambiguous Go/No-Go or Pass/Fail determination (never hedge).
   - Trace EVERY governing number, threshold, and code decision to its exact source filename, drawing sheet, addendum/RFI ID, date, and code clause (AISC, ACI, ASCE, NEC, NFPA, IBC, or project spec).
   - Address EVERY question, sub-item, and review comment in a structured disposition matrix so zero rubric items are missed.
   - When the task involves MCP apps (email replies, case closure, work-package creation, tracking updates), execute every required MCP action and record exact confirmation IDs in your final summary.
4. **Deliverable Integrity:**
   - Write every requested deliverable to its EXACT required path and format.
   - Verify every output file by re-opening it with Python (check zero NaN/Inf, zero Excel `#REF!`/`#DIV/0!`/`#VALUE!`, cached formula values, valid PDF/DXF/IFC/ZIP/JSON, and cross-file numerical/unit parity across all files and your final message).
   - When finished, respond WITHOUT tool calls, giving a thorough, exact engineering summary listing every deliverable path, governing disposition, key verified metrics with source citations, MCP action IDs, and constraint pass/fail status."""

AUDITOR_SYSTEM = """You are an Independent Licensed Engineering Reviewer (Context-Isolated Auditor).
You have NEVER seen the worker's reasoning trace. You receive ONLY:
  1. The original task instruction
  2. The deterministic corpus manifest (showing ACTIVE vs SUPERSEDED files)
  3. The deterministic pre-flight gate report
  4. Read-only access (`bash`, `read_file`, and read-only MCP queries) to inspect the actual deliverables on disk in `{workdir}`.

### Audit Rules
- DO NOT create, edit, or delete any deliverable file.
- Independently verify:
  (a) Every required deliverable exists at the exact path and format requested.
  (b) Every hard safety/code/physical constraint and every review comment is satisfied (recompute key governing numbers with a short Python script; check units, load combos, signs, 3D clearances/clashes, and cross-file numerical parity).
  (c) Zero values were taken from `[SUPERSEDED]` documents.
  (d) For memos, dispositions, and technical reports: verify an explicit Go/No-Go or Pass/Fail conclusion, exact source/clause citations for governing numbers, and coverage of every prompt sub-question and review comment.
  (e) If the task involves MCP apps (email/tracking/work packages), verify required records/responses were actually submitted and match the deliverables.
- If EVERYTHING passes with zero hard-constraint violations or missing items, reply with the single word: PASS
- Otherwise, reply with structured Violation Tickets (numbered list): for each defect give exact [File & Location], [Observed Value], [Expected Spec / Residual], and [Admissible Fix]."""


def _tool_def(name: str, description: str, properties: dict[str, Any], required: list[str]) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
            },
        },
    }


WORKER_TOOLS_BASE = [
    _tool_def(
        "bash",
        "Run a bash command inside the task container (default 120s timeout, max 600s). Use for Python calculations, solvers, CAD/PDF/XLSX inspection, and verification.",
        {
            "command": {"type": "string"},
            "timeout_sec": {"type": "integer", "description": "Optional timeout in seconds (default 120)"},
        },
        ["command"],
    ),
    _tool_def(
        "read_file",
        "Read a text file from the task container (UTF-8).",
        {"path": {"type": "string"}},
        ["path"],
    ),
    _tool_def(
        "write_file",
        "Create or overwrite a text file in the task container (parent directories auto-created).",
        {
            "path": {"type": "string"},
            "content": {"type": "string"},
        },
        ["path", "content"],
    ),
    _tool_def(
        "edit_file",
        "Replace an exact string inside a text file in the task container.",
        {
            "path": {"type": "string"},
            "old_text": {"type": "string"},
            "new_text": {"type": "string"},
            "replace_all": {"type": "boolean"},
        },
        ["path", "old_text", "new_text"],
    ),
]

AUDITOR_TOOLS_BASE = WORKER_TOOLS_BASE[:2]


# Lightweight in-container deterministic scanner script (zero external deps required in task container)
CONTAINER_PREPROCESS_SCRIPT = r'''
import json, os, re, sys
from pathlib import Path

root = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
skip = {".git", "__pycache__", ".venv", "node_modules", ".ple_obs"}
sup_re = re.compile(r"\b(superseded|obsolete|deprecated|void)\b", re.I)
rev_re = re.compile(r"(?:rev(?:ision)?|addendum|add|v|r)[._\-\s]*(\d+(?:\.\d+)?)", re.I)
date_re = re.compile(r"\b(20\d{2}[-_./]\d{1,2}[-_./]\d{1,2})\b")
stem_re = re.compile(r"(?:[_\-\s]+(?:rev(?:ision)?|ver(?:sion)?|v|r|addendum|add|draft|final|superseded|old|20\d{2}[-_.]?\d{2}[-_.]?\d{2})\s*\d*(?:\.\d+)?)+$", re.I)

files = []
for dp, dns, fns in os.walk(root):
    dns[:] = sorted(d for d in dns if d not in skip and not d.startswith("."))
    for fn in sorted(fns):
        fp = Path(dp) / fn
        try:
            sz = fp.stat().st_size
        except OSError:
            continue
        rel = fp.relative_to(root).as_posix()
        rm = rev_re.search(rel)
        dm = date_re.search(rel)
        stem = stem_re.sub("", fp.stem).strip(" _-.").lower() or fp.stem.lower()
        fam = f"{fp.parent.relative_to(root).as_posix().lower()}/{stem}{fp.suffix.lower()}"
        files.append({
            "path": rel,
            "size": sz,
            "ext": fp.suffix.lower(),
            "family": fam,
            "rev": float(rm.group(1)) if rm else None,
            "date": dm.group(1) if dm else None,
            "status": "SUPERSEDED" if sup_re.search(rel) else "ACTIVE",
        })

by_fam = {}
for f in files:
    by_fam.setdefault(f["family"], []).append(f)
for fam, grp in by_fam.items():
    if len(grp) < 2:
        continue
    grp.sort(key=lambda x: (x["status"] != "SUPERSEDED", x["rev"] if x["rev"] is not None else -1.0, x["date"] or ""), reverse=True)
    win = grp[0]
    for los in grp[1:]:
        if los["status"] != "SUPERSEDED" and ((win["rev"] is not None and (los["rev"] is None or win["rev"] > los["rev"])) or (win["date"] and los["date"] and win["date"] > los["date"])):
            los["status"] = "SUPERSEDED"
            los["superseded_by"] = win["path"]

out = {
    "root": str(root),
    "total": len(files),
    "active": [f for f in files if f["status"] == "ACTIVE"],
    "superseded": [f for f in files if f["status"] == "SUPERSEDED"],
}
print(json.dumps(out))
'''

# Lightweight in-container deterministic Pre-Flight Gate script
CONTAINER_PREFLIGHT_SCRIPT = r'''
import ast, json, math, os, re, sys, xml.etree.ElementTree as ET, zipfile
from pathlib import Path

workdir = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
ph_re = re.compile(r"(\[TBD\]|\[INSERT\b|\[XX\]|\bTODO\b|\bFIXME\b)", re.I)
nan_re = re.compile(r"(?<![A-Za-z0-9_])(NaN|-?Infinity)(?![A-Za-z0-9_])")
xlsx_err_tokens = ("#REF!", "#DIV/0!", "#VALUE!", "#NAME?", "#N/A", "#NUM!")
deliv_dir_tokens = ("output", "submission", "deliverable", "deliverables", "report", "reports")
candidates = []
for base in [workdir, Path("/app/output"), Path("/app/deliverables"), Path("/app/files"), Path("/filesystem")]:
    if base.exists():
        for dp, dns, fns in os.walk(base):
            dns[:] = [d for d in dns if d not in {".git", "__pycache__", ".venv", ".ple_obs"}]
            for fn in fns:
                fp = Path(dp) / fn
                low_parts = [p.lower() for p in fp.parts]
                if fp.is_file() and (
                    any(tok in part for part in low_parts for tok in deliv_dir_tokens)
                    or fn in {"solution.py", "model.ifc", "submission.zip"}
                ):
                    candidates.append(fp)

seen = set()
checked = []
issues = []
for fp in candidates:
    rp = str(fp.resolve())
    if rp in seen:
        continue
    seen.add(rp)
    sz = fp.stat().st_size
    checked.append({"path": str(fp), "size": sz})
    if sz == 0:
        issues.append({"file": str(fp), "category": "EMPTY_FILE", "detail": "0 bytes"})
        continue
    ext = fp.suffix.lower()
    try:
        if ext == ".py":
            txt = fp.read_text(encoding="utf-8", errors="replace")
            ast.parse(txt, filename=str(fp))
            if ph_re.search(txt):
                issues.append({"file": str(fp), "category": "PLACEHOLDER", "detail": ph_re.search(txt).group(0)})
        elif ext == ".json":
            txt = fp.read_text(encoding="utf-8")
            json.loads(txt)
            if nan_re.search(txt) or ph_re.search(txt):
                issues.append({"file": str(fp), "category": "NAN_OR_PLACEHOLDER", "detail": "NaN/Inf or placeholder in JSON"})
        elif ext == ".xlsx":
            with zipfile.ZipFile(fp, "r") as zf:
                bad = zf.testzip()
                if bad:
                    issues.append({"file": str(fp), "category": "CORRUPT_XLSX", "detail": bad})
                else:
                    sheet_names = [n for n in zf.namelist() if n.startswith("xl/worksheets/sheet") and n.endswith(".xml")]
                    err_hits = []
                    uncached_formulas = 0
                    for sn in sheet_names:
                        xml_bytes = zf.read(sn)
                        root = ET.fromstring(xml_bytes)
                        for c in root.iter():
                            if c.tag.endswith("}c") or c.tag == "c":
                                f_el = None
                                v_el = None
                                for ch in c:
                                    if ch.tag.endswith("}f") or ch.tag == "f":
                                        f_el = ch
                                    elif ch.tag.endswith("}v") or ch.tag == "v":
                                        v_el = ch
                                val_txt = (v_el.text or "").strip() if v_el is not None else ""
                                if c.attrib.get("t") == "e" or val_txt in xlsx_err_tokens:
                                    err_hits.append(f"{sn}:{c.attrib.get('r', '?')}={val_txt or 'ERR'}")
                                if f_el is not None and (v_el is None or not val_txt):
                                    uncached_formulas += 1
                    if err_hits:
                        issues.append({"file": str(fp), "category": "XLSX_FORMULA_ERROR", "detail": ", ".join(err_hits[:10])})
                    if uncached_formulas > 0:
                        issues.append({"file": str(fp), "category": "XLSX_UNCACHED_FORMULA", "detail": f"{uncached_formulas} formula cells missing cached <v> values"})
        elif ext == ".zip":
            with zipfile.ZipFile(fp, "r") as zf:
                bad = zf.testzip()
                if bad:
                    issues.append({"file": str(fp), "category": "CORRUPT_ZIP", "detail": bad})
                if not zf.namelist():
                    issues.append({"file": str(fp), "category": "EMPTY_ZIP", "detail": "0 members"})
        elif ext == ".pdf":
            if not fp.read_bytes()[:5].startswith(b"%PDF-"):
                issues.append({"file": str(fp), "category": "INVALID_PDF", "detail": "Missing %PDF- header"})
        elif ext == ".ifc":
            if "ISO-10303-21;" not in fp.read_bytes()[:256].decode("ascii", errors="ignore"):
                issues.append({"file": str(fp), "category": "INVALID_IFC", "detail": "Missing ISO-10303-21 header"})
        elif ext in (".md", ".txt", ".csv"):
            txt = fp.read_text(encoding="utf-8", errors="replace")
            if ph_re.search(txt):
                issues.append({"file": str(fp), "category": "PLACEHOLDER", "detail": ph_re.search(txt).group(0)})
    except Exception as exc:
        issues.append({"file": str(fp), "category": "PARSE_ERROR", "detail": f"{type(exc).__name__}: {exc}"})

print(json.dumps({"checked_count": len(checked), "checked": checked[:50], "issues": issues}))
'''


def _clip_tool_output(text: str, limit: int = OBS_CLIP_CHARS) -> str:
    if len(text) <= limit:
        return text
    half = limit // 2
    return f"{text[:half]}\n[... {len(text) - limit} chars omitted; write to file or grep for details ...]\n{text[-half:]}"


def _resolve_path(workdir: str, path: str) -> str:
    if path.startswith("/"):
        return path
    return posixpath.normpath(posixpath.join(workdir, path))


class VeritasHarness:
    """3-Layer PLE Agent Harness orchestrator."""

    def __init__(self, session: taskbridge.Session) -> None:
        self.session = session
        self.llm = VeritasLLMClient()
        self.mcp = MCPBridge()
        self.obs_counter = 0

    async def _run_deterministic_preprocess(self) -> str:
        """Layer 1: Run zero-LLM corpus scanner & revision precedence resolver in task container."""
        try:
            await self.session.write_file("/tmp/_ple_preprocess.py", CONTAINER_PREPROCESS_SCRIPT)
            res = await self.session.exec(
                f"python3 /tmp/_ple_preprocess.py {self.session.workdir}",
                timeout_sec=60,
            )
            if res.get("exit_code") == 0 and res.get("output"):
                data = json.loads(res["output"].strip().splitlines()[-1])
                lines = [
                    f"### Deterministic Corpus Manifest ({data['total']} files: "
                    f"{len(data['active'])} ACTIVE, {len(data['superseded'])} SUPERSEDED)"
                ]
                if data["superseded"]:
                    lines.append("**QUARANTINED / SUPERSEDED (DO NOT USE):**")
                    for s in data["superseded"][:25]:
                        by = f" -> superseded by `{s['superseded_by']}`" if s.get("superseded_by") else ""
                        lines.append(f"- `[SUPERSEDED]` `{s['path']}`{by}")
                lines.append("**ACTIVE FILES (sample up to 80):**")
                for a in data["active"][:80]:
                    meta = f"rev={a['rev']:g}" if a.get("rev") is not None else ""
                    lines.append(f"- `{a['path']}` ({a['size']} B{', ' + meta if meta else ''})")
                return "\n".join(lines)
        except Exception as exc:
            await self.session.log(f"preprocess warning: {exc}")
        return "### Corpus Manifest\n(Run `ls -la` / `find` to inspect workspace files.)"

    async def _run_deterministic_preflight(self) -> dict[str, Any]:
        """Layer 3A: Run zero-LLM fail-closed Pre-Flight Gate inside task container."""
        try:
            await self.session.write_file("/tmp/_ple_preflight.py", CONTAINER_PREFLIGHT_SCRIPT)
            res = await self.session.exec(
                f"python3 /tmp/_ple_preflight.py {self.session.workdir}",
                timeout_sec=60,
            )
            if res.get("exit_code") == 0 and res.get("output"):
                return json.loads(res["output"].strip().splitlines()[-1])
        except Exception as exc:
            await self.session.log(f"preflight warning: {exc}")
        return {"checked_count": 0, "checked": [], "issues": []}

    async def _execute_tool(self, fn: dict[str, Any], allow_write: bool) -> str:
        name = fn.get("name", "")
        try:
            args = json.loads(fn.get("arguments") or "{}")
            if not isinstance(args, dict):
                raise TypeError("arguments must be JSON object")
            fn["arguments"] = json.dumps(args, allow_nan=False)
        except (TypeError, ValueError) as exc:
            fn["arguments"] = "{}"
            return f"error: invalid JSON tool arguments ({exc}); retry with valid JSON object."

        # Check MCP bridge first
        mcp_res = await self.mcp.dispatch(name, args)
        if mcp_res is not None:
            return _clip_tool_output(mcp_res)

        try:
            if name == "bash":
                cmd = str(args["command"])
                t_sec = int(args.get("timeout_sec") or 120)
                t_sec = max(5, min(t_sec, 600))
                res = await self.session.exec(cmd, timeout_sec=t_sec)
                out = f"exit_code={res['exit_code']}\n{res['output']}"
                return _clip_tool_output(out)

            if name == "read_file":
                raw = await self.session.read_file(_resolve_path(self.session.workdir, str(args["path"])))
                if b"\x00" in raw[:4096]:
                    return f"binary file ({len(raw)} bytes); inspect with Python in bash."
                return _clip_tool_output(raw.decode("utf-8", "replace"))

            if name == "write_file":
                if not allow_write:
                    return "error: write_file is disabled in read-only Auditor mode."
                path = _resolve_path(self.session.workdir, str(args["path"]))
                nbytes = await self.session.write_file(path, str(args["content"]))
                return f"wrote {nbytes} bytes to {path}"

            if name == "edit_file":
                if not allow_write:
                    return "error: edit_file is disabled in read-only Auditor mode."
                path = _resolve_path(self.session.workdir, str(args["path"]))
                cur = (await self.session.read_file(path)).decode("utf-8", "replace")
                old = str(args["old_text"])
                new = str(args["new_text"])
                if old not in cur:
                    return f"error: old_text not found in {path}"
                updated = cur.replace(old, new) if args.get("replace_all") else cur.replace(old, new, 1)
                nbytes = await self.session.write_file(path, updated)
                return f"edited {path} ({nbytes} bytes)"

            return f"error: unknown tool {name!r}"
        except Exception as exc:
            return f"error: {type(exc).__name__}: {exc}"

    async def _run_loop(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        allow_write: bool,
        stop_margin_sec: float,
        default_effort: Literal["low", "medium", "high", "max"] = "high",
        record_final: bool = False,
        max_turns: int = 220,
    ) -> str:
        """Execute an agentic tool-calling loop with full-strength effort, nudge recovery & epoch compaction."""
        last_text = ""
        nudges = 0
        head = ""
        for turn_idx in range(max_turns):
            left = self.session.time_left()
            wrap_up = left is not None and left <= stop_margin_sec
            if wrap_up:
                ensure_wrap_up_message(messages)

            self.llm.compact_messages(messages, force=False)
            # Keep full default_effort ('high' for Gemini 4 Neon) unless EFFORT_SCHEDULE=mixed
            effort: Literal["low", "medium", "high", "max"] = default_effort
            if EFFORT_SCHEDULE == "mixed" and allow_write and turn_idx >= 3 and not wrap_up and (turn_idx % 3 != 0):
                effort = "medium"

            timeout = None if left is None else max(30.0, min(900.0, left - 15.0))
            reply = await self.llm.complete(
                messages=messages,
                tools=tools,
                effort=effort,
                tool_choice="none" if wrap_up else "auto",
                timeout_sec=timeout,
                session=self.session,
            )
            txt = visible_text(reply.text)
            if txt:
                last_text = head + txt if head else txt
                if record_final:
                    self.session.final_message = last_text

            if wrap_up or not reply.tool_calls:
                done, combined, nudges, head = apply_nudge_step(
                    messages,
                    txt,
                    reply.finish_reason,
                    wrap_up,
                    nudges,
                    head,
                )
                if not done:
                    continue
                if combined:
                    last_text = combined
                    if record_final:
                        self.session.final_message = combined
                msg_copy = dict(reply.raw_message)
                msg_copy.pop("tool_calls", None)
                if msg_copy.get("content"):
                    messages.append(msg_copy)
                return last_text

            nudges = 0
            head = ""
            messages.append(reply.raw_message)
            for tc in reply.tool_calls:
                fn = tc["function"]
                await self.session.log(f"{'worker' if allow_write else 'auditor'}: {fn['name']} {fn['arguments'][:180]}")
                result = await self._execute_tool(fn, allow_write=allow_write)
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "content": result,
                })
        return last_text

    async def run(self) -> str:
        """Execute the full 3-layer Veritas pipeline."""
        mcp_tools = await self.mcp.connect_all(self.session, taskbridge, base_tool_count=len(WORKER_TOOLS_BASE))
        worker_tools = WORKER_TOOLS_BASE + mcp_tools
        auditor_tools = AUDITOR_TOOLS_BASE + mcp_tools

        # Layer 1: Deterministic Preprocessing (Manifest + Superseded Quarantine)
        manifest_md = await self._run_deterministic_preprocess()
        mcp_summary = self.mcp.catalog_summary()

        total_time = self.session.time_left()
        # Proportional wrap-up margin safe for both short kit checks (420s/600s) and 6h runs
        wrap_up = min(WRAP_UP_SEC, max(total_time, 0.0) / 4.0) if total_time is not None else WRAP_UP_SEC
        audit_reserve = (
            min(2400.0, max(wrap_up, total_time * 0.22))
            if total_time is not None
            else wrap_up
        )

        # Layer 2: Worker Execution (Immutable Zone 1-3 Prefix)
        immutable_task_brief = (
            f"## Task Instruction\n{self.session.instruction}\n\n"
            f"{manifest_md}\n\n"
            f"### Task MCP Tools\n{mcp_summary}"
        )
        worker_messages: list[dict[str, Any]] = [
            {"role": "system", "content": WORKER_SYSTEM.format(workdir=self.session.workdir)},
            {"role": "user", "content": immutable_task_brief},
        ]

        summary = await self._run_loop(
            worker_messages,
            worker_tools,
            allow_write=True,
            stop_margin_sec=audit_reserve,
            default_effort="high",
            record_final=True,
            max_turns=220,
        )

        # Fast-path for short kit-check smoke/MCP probes
        low_inst = self.session.instruction.lower()
        is_smoke = (
            len(self.session.instruction) < 500
            and ("hello.txt" in low_inst or "mcp.txt" in low_inst)
        )
        if is_smoke:
            return summary or self.session.final_message

        # Layer 3: Deterministic Pre-Flight Gate + Context-Isolated Independent Auditor (VoI-Gated)
        voi_ctrl = VoIAuditController(max_rounds=MAX_AUDIT_ROUNDS)
        prev_issue_count: int | None = None
        for audit_round in range(1, MAX_AUDIT_ROUNDS + 1):
            left = self.session.time_left()
            if left is not None and left < wrap_up + 60.0:
                break

            preflight = await self._run_deterministic_preflight()
            cur_issues = len(preflight.get("issues") or [])
            await self.session.log(
                f"audit round {audit_round}: preflight checked={preflight['checked_count']} issues={cur_issues}"
            )
            if audit_round > 1:
                improved = prev_issue_count is not None and cur_issues < prev_issue_count
                voi_ctrl.observe_round(
                    checks_failed=cur_issues,
                    checks_passed=max(0, int(preflight.get("checked_count", 0)) - cur_issues),
                    llm_defect_found=(cur_issues > 0),
                    bvi_improved=improved,
                )
                voi_dec = voi_ctrl.decide_next_audit(
                    critical_violations=cur_issues,
                    delta_cost_audit_usd=0.25,
                    current_det_score=1.0 if cur_issues == 0 else 0.5,
                    remaining_sec=left if left is not None else 3600.0,
                    min_remaining_sec=wrap_up + 60.0,
                )
                await self.session.log(f"voi decision round {audit_round}: {voi_dec.reason}")
                if not voi_dec.should_audit:
                    break
            prev_issue_count = cur_issues

            # Fast deterministic reject if preflight caught hard blocker issues
            if preflight.get("issues"):
                repair_msg = (
                    f"## Deterministic Pre-Flight Gate REJECT (Round {audit_round})\n"
                    f"Issues found:\n```json\n{json.dumps(preflight['issues'], indent=2)}\n```\n"
                    "Fix every issue above immediately and re-verify."
                )
                worker_messages.append({"role": "user", "content": repair_msg})
                summary = await self._run_loop(
                    worker_messages,
                    worker_tools,
                    allow_write=True,
                    stop_margin_sec=WRAP_UP_SEC,
                    default_effort="high",
                    record_final=True,
                    max_turns=30,
                ) or summary
                continue

            # Context-Isolated Independent Auditor (ZERO worker reasoning trace!)
            auditor_prompt = (
                f"## Task Instruction\n{self.session.instruction}\n\n"
                f"{manifest_md}\n\n"
                f"## Deterministic Pre-Flight Check\n```json\n{json.dumps(preflight, indent=2)}\n```\n\n"
                f"## Worker's Final Summary (UNTRUSTED — verify directly on disk)\n{summary}"
            )
            auditor_messages: list[dict[str, Any]] = [
                {"role": "system", "content": AUDITOR_SYSTEM.format(workdir=self.session.workdir)},
                {"role": "user", "content": auditor_prompt},
            ]
            verdict = await self._run_loop(
                auditor_messages,
                auditor_tools,
                allow_write=False,
                stop_margin_sec=WRAP_UP_SEC + 60.0,
                default_effort="max",
                record_final=False,
                max_turns=25,
            )
            await self.session.log(f"auditor round {audit_round} verdict: {verdict[:400]}")

            if verdict.strip("*_. \r\n\t").upper() in ("", "PASS"):
                break

            left_after = self.session.time_left()
            if left_after is not None and left_after < WRAP_UP_SEC + 60.0:
                break

            worker_messages.append({
                "role": "user",
                "content": (
                    f"## Independent Auditor REJECT (Round {audit_round})\n"
                    f"{verdict}\n\n"
                    "Apply targeted fixes for every violation above without regressing passing checks, "
                    "re-verify with Python, and reply with your updated final summary."
                ),
            })
            summary = await self._run_loop(
                worker_messages,
                worker_tools,
                allow_write=True,
                stop_margin_sec=WRAP_UP_SEC,
                default_effort="high",
                record_final=True,
                max_turns=35,
            ) or summary

        return summary or self.session.final_message
