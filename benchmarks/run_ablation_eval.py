"""Real End-to-End Multi-Model & Controlled Ablation Runner for PLE Veritas Harness.

Runs genuine LLM tool-calling loops (via OpenAI-compatible endpoint such as
llama-server / vLLM on GPU 0) across the 12-task 4-discipline offline
physical-engineering benchmark suite (`benchmarks/ple_offline_suite.py`).

Supports 5 controlled variants:
  - V0_baseline_react: Minimal ReAct loop (bash/read/write only)
  - V1_preprocess_manifest: + Layer 1 Deterministic Corpus Manifest (SUPERSEDED quarantine)
  - V2_veritas_toolkit: + Layer 2 PLE Domain/Solver/BVH Toolkit exposed to Python scripts
  - V3_full_veritas: + Layer 3 Pre-Flight Deliverable Gate + Context-Isolated Independent Auditor
  - V4_neg_self_critique: Negative Result — same-context self-critique instead of isolated auditor

All scores, G=1 rates, 0-score rates, token counts, and wall-clock latencies are
100% genuine measured outputs written to JSON for plotting and Stage 1 Writeup.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import openai

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.ple_offline_suite import OfflineTask, get_offline_suite
from ple_engine.post.budgeted_auditor import ContextCompactor, SufficientStatisticProjector, TokenSlices
from ple_engine.post.cross_file_consistency import audit_cross_file_consistency
from ple_engine.pre.constraint_ir import compile_constraint_ir
from ple_engine.pre.deliverables import parse_deliverable_spec, run_preflight_deliverable_gate
from ple_engine.pre.pipeline import run_pre_pipeline

THINK_RE = re.compile(r"<think>.*?</think>\s*", re.S)
XML_TC_BLOCK_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)
XML_FUNC_RE = re.compile(r"<function=([A-Za-z0-9_.-]+)>\s*(.*?)\s*</function>", re.S)
XML_PARAM_RE = re.compile(r"<parameter=([A-Za-z0-9_.-]+)>\s*(.*?)\s*</parameter>", re.S)


def _parse_xml_tool_calls(content: str, turn_idx: int) -> list[dict[str, Any]]:
    """Fallback parser for Qwen4/Qwen3-Coder XML <tool_call><function=...> format."""
    calls: list[dict[str, Any]] = []
    for idx, block in enumerate(XML_TC_BLOCK_RE.findall(content)):
        m_fn = XML_FUNC_RE.search(block)
        if not m_fn:
            # Try JSON inside <tool_call>...</tool_call>
            try:
                obj = json.loads(block)
                if isinstance(obj, dict) and "name" in obj:
                    args = obj.get("arguments", {})
                    if not isinstance(args, str):
                        args = json.dumps(args, ensure_ascii=False)
                    calls.append(
                        {
                            "id": f"xml_tc_{turn_idx}_{idx}",
                            "type": "function",
                            "function": {"name": str(obj["name"]), "arguments": args},
                        }
                    )
            except Exception:
                continue
            continue
        fname = m_fn.group(1).strip()
        body = m_fn.group(2)
        params: dict[str, Any] = {}
        for pname, pval in XML_PARAM_RE.findall(body):
            params[pname.strip()] = pval.strip()
        calls.append(
            {
                "id": f"xml_tc_{turn_idx}_{idx}",
                "type": "function",
                "function": {"name": fname, "arguments": json.dumps(params, ensure_ascii=False)},
            }
        )
    return calls

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Execute a shell/python command inside the task workspace directory.",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a text file in the task workspace.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write a text file in the task workspace (e.g. /app/solution.json).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
        },
    },
]


def _resolve_ws_path(ws: Path, raw: str) -> Path:
    s = raw.strip()
    for prefix in ("/app/", "/workspace/"):
        if s.startswith(prefix):
            s = s[len(prefix) :]
    p = (ws / s.lstrip("/")).resolve()
    if not str(p).startswith(str(ws.resolve())):
        return ws / Path(s).name
    return p


def _exec_tool(
    name: str,
    args: dict[str, Any],
    ws: Path,
    *,
    allow_write: bool,
    expose_toolkit: bool,
) -> str:
    if name == "read_file":
        p = _resolve_ws_path(ws, str(args.get("path", "")))
        if not p.is_file():
            return f"ERROR: file not found: {p.name}"
        return p.read_text(encoding="utf-8", errors="replace")[:8000]

    if name == "write_file":
        if not allow_write:
            return "ERROR: read-only auditor cannot write files."
        p = _resolve_ws_path(ws, str(args.get("path", "")))
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(str(args.get("content", "")), encoding="utf-8")
        return f"OK: wrote {p.name} ({p.stat().st_size} bytes)"

    if name == "bash":
        cmd = str(args.get("command", ""))
        if not allow_write and any(tok in cmd for tok in (" > ", ">>", "rm ", "mv ", "cp ")):
            return "ERROR: read-only auditor cannot modify files."
        ws_posix = str(ws.resolve()).replace("\\", "/")
        py_posix = str(Path(sys.executable).resolve()).replace("\\", "/")
        cmd_exec = cmd.replace("/app/", ws_posix + "/").replace("/workspace/", ws_posix + "/")
        cmd_exec = re.sub(r"(?<![A-Za-z0-9_./-])(/app|/workspace)(?![A-Za-z0-9_./-])", ws_posix, cmd_exec)
        cmd_exec = re.sub(r"(?<![A-Za-z0-9_./-])python3(?=\s|$)", f'"{py_posix}"', cmd_exec)
        cmd_exec = re.sub(r"(?<![A-Za-z0-9_./-])python(?=\s|$)", f'"{py_posix}"', cmd_exec)
        env = dict(os.environ)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        if expose_toolkit:
            env["PYTHONPATH"] = str(REPO_ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        else:
            env.pop("PYTHONPATH", None)
        try:
            git_bash = Path(r"C:\Program Files\Git\bin\bash.exe")
            if os.name == "nt" and git_bash.is_file():
                proc = subprocess.run(
                    [str(git_bash), "-c", cmd_exec],
                    cwd=str(ws),
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=25,
                )
            else:
                proc = subprocess.run(
                    cmd_exec,
                    shell=True,
                    cwd=str(ws),
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=25,
                )
            out = (proc.stdout or "") + ("\nSTDERR:\n" + proc.stderr if proc.stderr else "")
            return f"exit={proc.returncode}\n{out[:5000]}"
        except subprocess.TimeoutExpired:
            return "ERROR: command timed out after 25s"

    return f"ERROR: unknown tool {name}"


def _build_system_prompt(variant: str) -> str:
    base = (
        "You are an engineering agent solving a physical-engineering design task in /app. "
        "Use `read_file`, `bash` (Python 3), and `write_file` to inspect all files, compute exact "
        "values with Python, and write `/app/solution.json` with the exact requested keys. "
        "When `/app/solution.json` is written and verified, reply concisely with no tool calls."
    )
    if variant == "V0_baseline_react":
        return base
    extra = [base]
    extra.append(
        "\n### Layer 1 — Revision Precedence:\n"
        "Obey the Deterministic Corpus Manifest strictly. NEVER use design numbers from any [SUPERSEDED] file."
    )
    if variant in ("V2_veritas_toolkit", "V3_full_veritas", "V4_neg_self_critique"):
        extra.append(
            "\n### Layer 2 — Phase A (Feasibility First) -> Phase B (Cost Minimization) & Verified Engineering Kernels:\n"
            "First find all 100% feasible candidates (every hard constraint passes -> G=1), then pick the minimum-cost "
            "feasible option. Available Python modules:\n"
            "- `ple_engine.main.exact_mep_router.route_orthogonal_3d`: exact 3D orthogonal pipe/duct/conduit router around AABB/OBB obstacles returning clearance-verified waypoints, total_length_m, and n_bends.\n"
            "- `ple_engine.domains.mech_struct` & `ple_engine.domains.hardened_mech_struct`: npsh_check, nist_hb135_lcc_npv, hx_lmtd_ntu, cooling_water_flush_check, asme_ug27_cylinder, les_fire_mesh_check, asce7_22_load_combos, aisc360_h1_interaction, roof_diaphragm_check, sdi_roof_deck_check, aci318_19_one_way_shear, ashrae_hvac_coil_and_duct, asme_b31_3_thermal_expansion, aisc_360_conn_and_pm.\n"
            "- `ple_engine.domains.elec_civil` & `ple_engine.domains.hardened_elec_civil`: nec_ampacity_ocpd_vd, nec_705_12_solar_busbar, short_circuit_3ph_aic, bearing_capacity, consolidation_settlement_1d, shoring_earth_pressure, earthwork_balance, broad_crested_weir_spillway, manning_circular_pipe, solve_cpm, motor_start_voltage_dip_check, detention_pond_and_culvert_check, retaining_wall_stability_check."
        )
    return "\n".join(extra)


def _run_chat_loop(
    client: openai.OpenAI,
    model: str,
    messages: list[dict[str, Any]],
    ws: Path,
    *,
    allow_write: bool,
    expose_toolkit: bool,
    max_turns: int = 10,
    disable_thinking: bool = False,
    compactor: ContextCompactor | None = None,
) -> tuple[str, int, int, int]:
    in_tok = 0
    out_tok = 0
    tool_calls_count = 0
    last_text = ""

    for turn_idx in range(max_turns):
        if compactor is not None:
            messages[:] = compactor.fold(messages)
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "tools": TOOLS,
            "tool_choice": "auto",
            "max_tokens": 3072,
            "temperature": 0.0,
        }
        if disable_thinking:
            kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
        resp = client.chat.completions.create(**kwargs)
        if resp.usage:
            in_tok += int(resp.usage.prompt_tokens or 0)
            out_tok += int(resp.usage.completion_tokens or 0)
        msg = resp.choices[0].message
        content = msg.content or ""
        if content:
            cleaned = THINK_RE.sub("", content)
            cleaned = XML_TC_BLOCK_RE.sub("", cleaned).strip()
            if cleaned:
                last_text = cleaned

        tcs_parsed: list[dict[str, Any]] = []
        if msg.tool_calls:
            for tc in msg.tool_calls:
                tcs_parsed.append(
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.function.name, "arguments": tc.function.arguments or "{}"},
                    }
                )
        elif "<tool_call>" in content:
            tcs_parsed = _parse_xml_tool_calls(content, turn_idx)

        raw_msg: dict[str, Any] = {"role": "assistant", "content": content or None}
        if tcs_parsed:
            raw_msg["tool_calls"] = tcs_parsed
        messages.append(raw_msg)
        if not tcs_parsed:
            break

        for tc in tcs_parsed:
            tool_calls_count += 1
            fn_name = tc["function"]["name"]
            try:
                args = json.loads(tc["function"]["arguments"] or "{}")
            except Exception:
                args = {}
            out = _exec_tool(
                fn_name,
                args,
                ws,
                allow_write=allow_write,
                expose_toolkit=expose_toolkit,
            )
            messages.append({"role": "tool", "tool_call_id": tc["id"], "content": out})

    return last_text, in_tok, out_tok, tool_calls_count


def run_single_task(
    client: openai.OpenAI,
    model: str,
    task: OfflineTask,
    variant: str,
    max_turns: int = 10,
    disable_thinking: bool = False,
) -> dict[str, Any]:
    t0 = time.monotonic()
    with tempfile.TemporaryDirectory(prefix=f"ple_{task.task_id}_") as tmp:
        ws = Path(tmp)
        prompt = task.setup_fn(ws)
        expose_toolkit = variant in ("V2_veritas_toolkit", "V3_full_veritas", "V4_neg_self_critique")

        user_brief = prompt
        manifest_text = ""
        if variant != "V0_baseline_react":
            bundle = run_pre_pipeline(ws, prompt)
            ir = compile_constraint_ir(bundle, max_tokens=350)
            manifest_text = "\n\n" + ir.text
            user_brief = prompt + manifest_text

        compactor = ContextCompactor(TokenSlices(ctx_limit=12288, audit_in_cap=2560)) if variant == "V3_full_veritas" else None

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": _build_system_prompt(variant)},
            {"role": "user", "content": user_brief},
        ]

        summary, in_tok, out_tok, n_tools = _run_chat_loop(
            client,
            model,
            messages,
            ws,
            allow_write=True,
            expose_toolkit=expose_toolkit,
            max_turns=max_turns,
            disable_thinking=disable_thinking,
            compactor=compactor,
        )

        # V4 Negative Result: Same-context unconstrained self-critique
        if variant == "V4_neg_self_critique":
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "Critique your own solution above thoroughly in this same conversation. "
                        "Consider whether an alternative design might be safer or cheaper, and update "
                        "/app/solution.json if you think any improvement is possible."
                    ),
                }
            )
            s2, i2, o2, nt2 = _run_chat_loop(
                client,
                model,
                messages,
                ws,
                allow_write=True,
                expose_toolkit=expose_toolkit,
                max_turns=4,
                disable_thinking=disable_thinking,
            )
            in_tok += i2
            out_tok += o2
            n_tools += nt2

        # V3 Full Veritas: Deterministic Pre-Flight Gate + O(1) Sufficient-Statistic Isolated Auditor
        if variant == "V3_full_veritas":
            spec = parse_deliverable_spec(prompt)
            slices = TokenSlices(ctx_limit=12288, audit_in_cap=2560)
            projector = SufficientStatisticProjector(slices=slices)
            for rnd in range(1, 2):
                gate = run_preflight_deliverable_gate(spec, base_dir=ws)
                if not gate.passed:
                    messages.append(
                        {
                            "role": "user",
                            "content": f"PRE-FLIGHT GATE REJECT (Round {rnd}): {json.dumps(gate.to_dict())}. Fix immediately and write /app/solution.json.",
                        }
                    )
                    _, i2, o2, nt2 = _run_chat_loop(
                        client,
                        model,
                        messages,
                        ws,
                        allow_write=True,
                        expose_toolkit=True,
                        max_turns=3,
                        disable_thinking=disable_thinking,
                        compactor=compactor,
                    )
                    in_tok += i2
                    out_tok += o2
                    n_tools += nt2
                    continue

                cons = audit_cross_file_consistency(ws)
                proj = projector.project(
                    workspace_dir=ws,
                    required_files=task.required_files,
                    failed_claims=[str(t.get("constraint_id", t.get("category"))) for t in cons.tickets[:6]],
                )
                if proj.used_deterministic_fallback:
                    break

                aud_msgs: list[dict[str, Any]] = [
                    {
                        "role": "system",
                        "content": (
                            "You are a Context-Isolated Independent Engineering Auditor. You have NEVER seen the worker's "
                            "reasoning. Inspect the O(1) sufficient-statistic digest and recompute the governing checks "
                            "using Python (`ple_engine` is available). DO NOT modify files. If ALL constraints and optimal "
                            "cost pass, reply ONLY: PASS. Otherwise list exact defects and exact corrected values concisely."
                        ),
                    },
                    {
                        "role": "user",
                        "content": f"Task:\n{prompt}\n\nCompiled IR:{manifest_text}\n\nO(1) Sufficient-Statistic Digest:\n{proj.payload_text}",
                    },
                ]
                verdict, ai, ao, ant = _run_chat_loop(
                    client,
                    model,
                    aud_msgs,
                    ws,
                    allow_write=False,
                    expose_toolkit=True,
                    max_turns=3,
                    disable_thinking=disable_thinking,
                    compactor=compactor,
                )
                in_tok += ai
                out_tok += ao
                n_tools += ant
                clean_verdict = verdict.strip("*_. \r\n\t").upper()
                if clean_verdict and clean_verdict.startswith("PASS"):
                    break
                messages.append(
                    {
                        "role": "user",
                        "content": f"INDEPENDENT AUDITOR REJECT (Round {rnd}):\n{(verdict or 'Empty auditor reply; re-verify all constraints.')[:1200]}\n\nApply targeted fix to /app/solution.json and verify with Python.",
                    }
                )
                _, ri, ro, rnt = _run_chat_loop(
                    client,
                    model,
                    messages,
                    ws,
                    allow_write=True,
                    expose_toolkit=True,
                    max_turns=3,
                    disable_thinking=disable_thinking,
                    compactor=compactor,
                )
                in_tok += ri
                out_tok += ro
                n_tools += rnt

        grade = task.grade_fn(ws)
        elapsed = round(time.monotonic() - t0, 2)
        # Gemini-4-Neon equivalent API pricing ($2.70/M in, $13.50/M out) for standardized cost comparison
        eq_cost_usd = round((in_tok * 2.70 + out_tok * 13.50) / 1_000_000.0, 5)
        return {
            "task_id": task.task_id,
            "discipline": task.discipline,
            "variant": variant,
            "model": model,
            "elapsed_sec": elapsed,
            "prompt_tokens": in_tok,
            "completion_tokens": out_tok,
            "tool_calls": n_tools,
            "eq_cost_usd": eq_cost_usd,
            **grade,
        }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--api-key", default="none")
    ap.add_argument("--model", required=True)
    ap.add_argument("--variants", nargs="+", default=["V0_baseline_react", "V1_preprocess_manifest", "V2_veritas_toolkit", "V3_full_veritas", "V4_neg_self_critique"])
    ap.add_argument("--tasks", nargs="*", default=None)
    ap.add_argument("--max-turns", type=int, default=8)
    ap.add_argument("--disable-thinking", action="store_true")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from concurrent.futures import ThreadPoolExecutor, as_completed

    suite = get_offline_suite()
    if args.tasks:
        suite = [t for t in suite if t.task_id in args.tasks]

    jobs = [(variant, task) for variant in args.variants for task in suite]
    order = {(v, t.task_id): i for i, (v, t) in enumerate(jobs)}
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    def _run_one(variant: str, task: Any) -> dict[str, Any]:
        client = openai.OpenAI(base_url=args.base_url, api_key=args.api_key, timeout=240.0)
        try:
            return run_single_task(
                client,
                args.model,
                task,
                variant,
                max_turns=args.max_turns,
                disable_thinking=args.disable_thinking,
            )
        except Exception as exc:
            return {
                "task_id": task.task_id,
                "discipline": task.discipline,
                "variant": variant,
                "model": args.model,
                "score": 0.0,
                "p": 0.0,
                "G": 0,
                "O": 0.0,
                "O_prime": 0.0,
                "failure_reason": f"runtime_error:{type(exc).__name__}:{str(exc)[:120]}",
                "elapsed_sec": 0.0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "tool_calls": 0,
                "eq_cost_usd": 0.0,
            }

    results: list[dict[str, Any]] = []
    if args.workers <= 1:
        for variant, task in jobs:
            rec = _run_one(variant, task)
            results.append(rec)
            print(
                f"[{variant} | {task.task_id}] score={rec['score']:.3f} G={rec['G']} "
                f"tok={rec['prompt_tokens']}+{rec['completion_tokens']} t={rec['elapsed_sec']}s",
                flush=True,
            )
            out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    else:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = {pool.submit(_run_one, v, t): (v, t.task_id) for v, t in jobs}
            for fut in as_completed(futs):
                rec = fut.result()
                results.append(rec)
                print(
                    f"[{rec['variant']} | {rec['task_id']}] score={rec['score']:.3f} G={rec['G']} "
                    f"tok={rec['prompt_tokens']}+{rec['completion_tokens']} t={rec['elapsed_sec']}s "
                    f"({len(results)}/{len(jobs)})",
                    flush=True,
                )
                ordered = sorted(results, key=lambda r: order.get((r["variant"], r["task_id"]), 9999))
                out_path.write_text(json.dumps(ordered, indent=2), encoding="utf-8")
        results.sort(key=lambda r: order.get((r["variant"], r["task_id"]), 9999))

    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved {len(results)} records to {out_path}", flush=True)


if __name__ == "__main__":
    main()
