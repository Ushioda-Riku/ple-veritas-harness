#!/usr/bin/env python3
"""Adapts raw list-of-task-dicts JSON from `run_ablation_eval.py` into the exact
JSON schema consumed by `benchmarks/generate_figures.py`.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


PLE_DISCIPLINE_WEIGHTS: dict[str, float] = {
    "Mechanical": 23.0 / 56.0,   # 41.1%
    "Electrical": 18.0 / 56.0,   # 32.1%
    "Civil": 9.0 / 56.0,         # 16.1%
    "Structural": 6.0 / 56.0,    # 10.7%
}

_DISCIPLINE_ALIASES: dict[str, str] = {
    "mech": "Mechanical",
    "mechanical": "Mechanical",
    "civil": "Civil",
    "struct": "Structural",
    "structural": "Structural",
    "elec": "Electrical",
    "electrical": "Electrical",
}

PLE_BASELINE_ZERO_SCORE_PCT: float = 23.2
PLE_BASELINE_FAILURE_SPLIT: dict[str, float] = {
    "no_gradable_deliverable": round(23.2 * 0.253, 2),
    "timeout_or_agent_error": round(23.2 * 0.043, 2),
    "graded_zero_constraint_fail": round(23.2 * 0.704, 2),
}

OFFICIAL_ANCHORS: dict[str, list[dict[str, Any]]] = {
    "test56": [
        {"name": "Gemini 4 Neon", "harness": "hermes", "score": 52.5, "equiv_cost_usd": 18.13},
        {"name": "Claude Opus 5.5", "harness": "claude-code", "score": 48.3, "equiv_cost_usd": 17.12},
        {"name": "Gemini 4 Carbon", "harness": "agy", "score": 46.8, "equiv_cost_usd": 7.16},
    ],
    "dev29": [
        {"name": "Gemini 4 Neon", "harness": "hermes", "score": 59.9, "equiv_cost_usd": 13.01},
        {"name": "Claude Opus 5.5", "harness": "claude-code", "score": 55.1, "equiv_cost_usd": 17.30},
        {"name": "Gemini 4 Carbon", "harness": "agy", "score": 53.8, "equiv_cost_usd": 5.10},
    ],
}

VARIANT_LABELS: dict[str, str] = {
    "V0": "V0 Baseline",
    "V1": "V1 + Manifest",
    "V2": "V2 + Kernels",
    "V3": "V3 Full Veritas",
    "V4": "V4 Neg Self-Critique",
}


def normalize_discipline(raw: str) -> str:
    key = raw.strip().lower().replace(" engineering", "")
    if key not in _DISCIPLINE_ALIASES:
        raise ValueError(f"Unknown discipline '{raw}'; expected one of {list(PLE_DISCIPLINE_WEIGHTS)}")
    return _DISCIPLINE_ALIASES[key]


def classify_failure_reason(reason: Any) -> str:
    txt = str(reason or "").strip().lower()
    if any(tok in txt for tok in ("missing", "no_deliverable", "empty", "no_file", "not_found", "unwritten", "wrong_path")):
        return "no_gradable_deliverable"
    if any(tok in txt for tok in ("timeout", "time_limit", "crash", "context", "oom", "exception", "error", "output_limit")):
        return "timeout_or_agent_error"
    return "graded_zero_constraint_fail"


def _to_pct(val: float, is_unit_scale: bool) -> float:
    return val * 100.0 if is_unit_scale else val


def adapt_records(
    records: list[dict[str, Any]],
    anchor_set: str = "test56",
    use_reweighted_primary: bool = False,
    custom_anchors: list[dict[str, Any]] | None = None,
    carbon_cost_usd: float | None = None,
) -> dict[str, Any]:
    if not records:
        raise ValueError("Input evaluation JSON contains zero task records.")

    required = ("task_id", "discipline", "variant", "score", "G", "eq_cost_usd")
    for idx, rec in enumerate(records):
        for field in required:
            if field not in rec:
                raise KeyError(f"Record #{idx} missing required field '{field}'")

    max_raw_score = max(float(r["score"]) for r in records)
    unit_scale = max_raw_score <= 1.0

    by_variant: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        by_variant[str(rec["variant"])].append(rec)

    adapted_variants: list[dict[str, Any]] = []
    order_rank = {"V0": 0, "V1": 1, "V2": 2, "V3": 3, "V4": 4}

    for variant_id in sorted(by_variant.keys(), key=lambda v: (order_rank.get(v.split("_")[0].upper(), 99), v)):
        rows = by_variant[variant_id]
        n = len(rows)

        unweighted_score = sum(_to_pct(float(r["score"]), unit_scale) for r in rows) / n
        g1_rate = (sum(1 for r in rows if float(r["G"]) >= 1.0) / n) * 100.0
        mean_cost = sum(float(r["eq_cost_usd"]) for r in rows) / n
        mean_prompt_toks = sum(int(r.get("prompt_tokens", 0)) for r in rows) / n
        mean_comp_toks = sum(int(r.get("completion_tokens", 0)) for r in rows) / n
        mean_elapsed = sum(float(r.get("elapsed_sec", 0.0)) for r in rows) / n

        by_disc: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in rows:
            by_disc[normalize_discipline(str(r["discipline"]))].append(r)

        disciplines_out: dict[str, dict[str, float]] = {}
        weighted_score_num = 0.0
        weighted_g1_num = 0.0
        weight_den = 0.0

        for disc_name, w in PLE_DISCIPLINE_WEIGHTS.items():
            d_rows = by_disc.get(disc_name, [])
            if d_rows:
                d_score = sum(_to_pct(float(r["score"]), unit_scale) for r in d_rows) / len(d_rows)
                d_g1 = (sum(1 for r in d_rows if float(r["G"]) >= 1.0) / len(d_rows)) * 100.0
                weighted_score_num += w * d_score
                weighted_g1_num += w * d_g1
                weight_den += w
            else:
                d_score = 0.0
                d_g1 = 0.0
            disciplines_out[disc_name] = {
                "score": round(d_score, 3),
                "g1_rate": round(d_g1, 3),
                "n_tasks": len(d_rows),
            }

        reweighted_score = (weighted_score_num / weight_den) if weight_den > 0 else unweighted_score
        reweighted_g1 = (weighted_g1_num / weight_den) if weight_den > 0 else g1_rate

        fm_counts: dict[str, int] = {
            "no_gradable_deliverable": 0,
            "timeout_or_agent_error": 0,
            "graded_zero_constraint_fail": 0,
        }
        zero_count = 0
        for r in rows:
            if float(r["score"]) <= 0.0:
                zero_count += 1
                bucket = classify_failure_reason(r.get("failure_reason"))
                fm_counts[bucket] += 1

        failure_modes_pct = {k: round((cnt / n) * 100.0, 3) for k, cnt in fm_counts.items()}
        short_id = variant_id.split("_")[0].upper()

        adapted_variants.append({
            "id": variant_id,
            "label": VARIANT_LABELS.get(short_id, variant_id),
            "n_tasks": n,
            "score": round(reweighted_score if use_reweighted_primary else unweighted_score, 3),
            "unweighted_score": round(unweighted_score, 3),
            "ple_reweighted_score": round(reweighted_score, 3),
            "g1_rate": round(reweighted_g1 if use_reweighted_primary else g1_rate, 3),
            "unweighted_g1_rate": round(g1_rate, 3),
            "ple_reweighted_g1_rate": round(reweighted_g1, 3),
            "equiv_cost_usd": round(mean_cost, 4),
            "zero_score_rate": round((zero_count / n) * 100.0, 3),
            "mean_prompt_tokens": round(mean_prompt_toks, 1),
            "mean_completion_tokens": round(mean_comp_toks, 1),
            "mean_elapsed_sec": round(mean_elapsed, 2),
            "disciplines": disciplines_out,
            "failure_modes": failure_modes_pct,
        })

    raw_anchors = custom_anchors if custom_anchors is not None else [dict(a) for a in OFFICIAL_ANCHORS[anchor_set]]
    if carbon_cost_usd is not None:
        for a in raw_anchors:
            if "carbon" in str(a.get("name", "")).lower():
                a["equiv_cost_usd"] = float(carbon_cost_usd)

    plottable_anchors = [a for a in raw_anchors if a.get("equiv_cost_usd") is not None]

    return {
        "schema_version": "veritas_figures_v1",
        "primary_score_mode": "ple_56_reweighted" if use_reweighted_primary else "unweighted",
        "ple_discipline_weights": PLE_DISCIPLINE_WEIGHTS,
        "ple_baseline_zero_score_pct": PLE_BASELINE_ZERO_SCORE_PCT,
        "ple_baseline_failure_split": PLE_BASELINE_FAILURE_SPLIT,
        "leaderboard_anchor_set": anchor_set,
        "leaderboard_anchors": plottable_anchors,
        "leaderboard_anchors_all": raw_anchors,
        "variants": adapted_variants,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert raw run_ablation_eval.py task records into generate_figures.py JSON."
    )
    parser.add_argument("--input", "-i", type=Path, required=True)
    parser.add_argument("--output", "-o", type=Path, required=True)
    parser.add_argument("--anchor-set", choices=("test56", "dev29"), default="test56")
    parser.add_argument("--anchors", type=Path, default=None)
    parser.add_argument("--carbon-cost", type=float, default=None)
    parser.add_argument("--use-reweighted-primary", action="store_true")
    args = parser.parse_args()

    raw_payload = json.loads(args.input.read_text(encoding="utf-8"))
    if isinstance(raw_payload, dict) and isinstance(raw_payload.get("records"), list):
        records = raw_payload["records"]
    elif isinstance(raw_payload, list):
        records = raw_payload
    else:
        raise ValueError(f"Expected list of task dicts in {args.input}")

    custom_anchors = json.loads(args.anchors.read_text(encoding="utf-8")) if args.anchors else None
    adapted = adapt_records(
        records=records,
        anchor_set=args.anchor_set,
        use_reweighted_primary=args.use_reweighted_primary,
        custom_anchors=custom_anchors,
        carbon_cost_usd=args.carbon_cost,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(adapted, indent=2), encoding="utf-8")
    print(f"Wrote {len(adapted['variants'])} variants -> {args.output}")


if __name__ == "__main__":
    main()
