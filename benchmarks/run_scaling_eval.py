#!/usr/bin/env python3
"""Compute-budget scaling sweep over `max_turns` for V3_full_veritas using real
evaluations from `benchmarks.run_ablation_eval`. Outputs JSON directly
compatible with `benchmarks/generate_figures.py --scaling`.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import openai

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from benchmarks.ple_offline_suite import get_offline_suite
from benchmarks.run_ablation_eval import run_single_task

DEFAULT_SUBSET_IDS: tuple[str, ...] = (
    "M1_cooling_pump_lcc",
    "S1_aisc_beam_column",
    "E1_nec_feeder_800a",
    "C1_meyerhof_consolidation",
)


def _atomic_write_json(target: Path, payload: dict[str, Any]) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=target.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target)
    except Exception:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise


def _aggregate_point(max_turns: int, records: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(records)
    scores = [float(r["score"]) for r in records]
    unit_scale = max(scores) <= 1.0 if scores else True
    mean_score_pct = sum(s * 100.0 if unit_scale else s for s in scores) / max(n, 1)
    g1_rate_pct = (sum(1 for r in records if float(r["G"]) >= 1.0) / max(n, 1)) * 100.0
    mean_cost = sum(float(r.get("eq_cost_usd", 0.0)) for r in records) / max(n, 1)
    mean_elapsed = sum(float(r.get("elapsed_sec", 0.0)) for r in records) / max(n, 1)
    mean_prompt = sum(int(r.get("prompt_tokens", 0)) for r in records) / max(n, 1)
    mean_comp = sum(int(r.get("completion_tokens", 0)) for r in records) / max(n, 1)
    return {
        "max_turns": int(max_turns),
        "score": round(mean_score_pct, 3),
        "g1_rate": round(g1_rate_pct, 3),
        "equiv_cost_usd": round(mean_cost, 4),
        "mean_elapsed_sec": round(mean_elapsed, 2),
        "mean_prompt_tokens": round(mean_prompt, 1),
        "mean_completion_tokens": round(mean_comp, 1),
        "n_tasks": n,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute-budget scaling sweep over max_turns.")
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--api-key", default="none")
    parser.add_argument("--model", required=True)
    parser.add_argument("--turns", type=int, nargs="+", default=[2, 4, 6, 8])
    parser.add_argument("--variant", type=str, default="V3_full_veritas")
    parser.add_argument("--all-tasks", action="store_true")
    parser.add_argument("--task-ids", type=str, nargs="+", default=list(DEFAULT_SUBSET_IDS))
    parser.add_argument("--disable-thinking", action="store_true")
    parser.add_argument("--output", "-o", type=Path, default=Path("benchmarks/scaling_qwen4.json"))
    args = parser.parse_args()

    client = openai.OpenAI(base_url=args.base_url, api_key=args.api_key, timeout=180.0)
    suite = list(get_offline_suite())
    if args.all_tasks:
        tasks = suite
    else:
        by_id = {t.task_id: t for t in suite}
        tasks = [by_id[tid] for tid in args.task_ids]

    selected_ids = [t.task_id for t in tasks]
    turn_budgets = sorted(set(args.turns))
    points: list[dict[str, Any]] = []
    all_raw_records: list[dict[str, Any]] = []

    for budget in turn_budgets:
        t0 = time.perf_counter()
        budget_records: list[dict[str, Any]] = []
        for task in tasks:
            try:
                rec = run_single_task(
                    client,
                    args.model,
                    task,
                    args.variant,
                    max_turns=budget,
                    disable_thinking=args.disable_thinking,
                )
            except Exception as exc:
                rec = {
                    "task_id": task.task_id,
                    "discipline": task.discipline,
                    "variant": args.variant,
                    "model": args.model,
                    "score": 0.0,
                    "G": 0,
                    "eq_cost_usd": 0.0,
                    "elapsed_sec": 0.0,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "failure_reason": f"runtime_error:{type(exc).__name__}",
                }
            rec["max_turns"] = budget
            budget_records.append(rec)
            all_raw_records.append(rec)
            print(
                f"  turns={budget:2d} | {task.task_id:<28s} | score={float(rec['score']):.3f} "
                f"| G={rec['G']} | cost=${float(rec.get('eq_cost_usd', 0.0)):.4f}",
                flush=True,
            )

        pt = _aggregate_point(budget, budget_records)
        points.append(pt)
        print(
            f"[scaling] turns={budget:2d} SUMMARY -> score={pt['score']:.2f}% "
            f"| G=1={pt['g1_rate']:.2f}% | equiv_cost=${pt['equiv_cost_usd']:.4f} "
            f"| wall={time.perf_counter() - t0:.1f}s",
            flush=True,
        )
        _atomic_write_json(
            args.output,
            {
                "schema_version": "veritas_scaling_v1",
                "variant": args.variant,
                "model": args.model,
                "task_ids": selected_ids,
                "points": points,
                "raw_records": all_raw_records,
            },
        )
    print(f"[scaling] Complete -> {args.output}", flush=True)


if __name__ == "__main__":
    main()
