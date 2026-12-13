"""Paired Campaign 1 vs Campaign 2 statistical analysis for PLE Veritas Harness.

Computes exact paired before-vs-after statistics on the 12 shared offline tasks,
full 16-task Campaign 2 ablation statistics, and 4-task new holdout discipline
generalization metrics across Thinking and Fast inference modes.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import binomtest, wilcoxon

SHARED_12 = [
    "M1_cooling_pump_lcc",
    "M2_pressure_vessel_asme",
    "M3_fire_les_reroute",
    "S1_composite_beam_aisc",
    "S2_column_buckling_seismic",
    "S3_footing_aci318",
    "E1_feeder_nec_vd_ampacity",
    "E2_arc_flash_ieee1584",
    "E3_transformer_pf_harmonic",
    "C1_stormwater_manning_pipe",
    "C2_geotech_bearing_settlement",
    "C3_vertical_curve_ssd",
]

HOLDOUT_4 = [
    "M4_hvac_coil_duct_asme",
    "S4_aisc_conn_pm_column",
    "E4_motor_start_dip_feeder",
    "C4_retaining_wall_detention",
]

VARIANTS = [
    "V0_baseline_react",
    "V1_preprocess_manifest",
    "V2_veritas_toolkit",
    "V3_full_veritas",
]


def _is_ctx_overflow(rec: dict[str, Any]) -> bool:
    fr = str(rec.get("failure_reason") or "").lower()
    return "context" in fr or "maximum context length" in fr or "badrequesterror" in fr


def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"n": 0}
    scores = [float(r["score"]) * 100.0 for r in rows]
    gs = [int(r.get("G", 0)) for r in rows]
    zeros = [1 if float(r["score"]) <= 1e-9 else 0 for r in rows]
    ovf = [1 if _is_ctx_overflow(r) else 0 for r in rows]
    costs = [float(r.get("eq_cost_usd", 0.0)) for r in rows]
    in_tok = [int(r.get("prompt_tokens", 0)) for r in rows]
    out_tok = [int(r.get("completion_tokens", 0)) for r in rows]
    return {
        "n": n,
        "mean_score_pct": round(float(np.mean(scores)), 2),
        "std_score_pct": round(float(np.std(scores, ddof=1)) if n > 1 else 0.0, 2),
        "g_pass_count": int(sum(gs)),
        "g_pass_pct": round(100.0 * sum(gs) / n, 1),
        "zero_count": int(sum(zeros)),
        "zero_pct": round(100.0 * sum(zeros) / n, 1),
        "ctx_overflow_count": int(sum(ovf)),
        "mean_cost_usd": round(float(np.mean(costs)), 4),
        "mean_prompt_tokens": int(round(float(np.mean(in_tok)))),
        "mean_completion_tokens": int(round(float(np.mean(out_tok)))),
    }


def _paired_stats(
    before_map: dict[str, dict[str, Any]],
    after_map: dict[str, dict[str, Any]],
    task_ids: list[str],
    seed: int = 20261214,
) -> dict[str, Any]:
    b_scores = np.array([float(before_map[t]["score"]) * 100.0 for t in task_ids], dtype=float)
    a_scores = np.array([float(after_map[t]["score"]) * 100.0 for t in task_ids], dtype=float)
    diffs = a_scores - b_scores
    mean_diff = float(np.mean(diffs))

    rng = np.random.default_rng(seed)
    n = len(task_ids)
    idx = rng.integers(0, n, size=(10_000, n))
    boot_means = diffs[idx].mean(axis=1)
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])
    boot_p = float(2.0 * min(np.mean(boot_means <= 0.0), np.mean(boot_means >= 0.0)))

    nz = diffs[np.abs(diffs) > 1e-9]
    if len(nz) > 0:
        w_stat, w_p = wilcoxon(nz, zero_method="wilcox", alternative="two-sided")
        ranks = np.argsort(np.argsort(np.abs(nz))) + 1.0
        w_plus = float(ranks[nz > 0].sum())
        w_minus = float(ranks[nz < 0].sum())
        r_rb = (w_plus - w_minus) / (w_plus + w_minus) if (w_plus + w_minus) > 0 else 0.0
    else:
        w_stat, w_p, r_rb = 0.0, 1.0, 0.0

    b_g = [int(before_map[t].get("G", 0)) for t in task_ids]
    a_g = [int(after_map[t].get("G", 0)) for t in task_ids]
    n10 = sum(1 for bg, ag in zip(b_g, a_g) if bg == 0 and ag == 1)
    n01 = sum(1 for bg, ag in zip(b_g, a_g) if bg == 1 and ag == 0)
    mcnemar_p = float(binomtest(n10, n10 + n01, 0.5).pvalue) if (n10 + n01) > 0 else 1.0

    return {
        "n_paired": n,
        "before_mean_pct": round(float(np.mean(b_scores)), 2),
        "after_mean_pct": round(float(np.mean(a_scores)), 2),
        "delta_pts": round(mean_diff, 2),
        "boot_ci95": [round(float(ci_lo), 2), round(float(ci_hi), 2)],
        "boot_p": round(boot_p, 4),
        "wilcoxon_p": round(float(w_p), 4),
        "rank_biserial_r": round(float(r_rb), 3),
        "mcnemar_n10": n10,
        "mcnemar_n01": n01,
        "mcnemar_p": round(mcnemar_p, 5),
        "per_task_delta": {
            t: {
                "before": round(float(before_map[t]["score"]) * 100.0, 2),
                "after": round(float(after_map[t]["score"]) * 100.0, 2),
                "before_G": int(before_map[t].get("G", 0)),
                "after_G": int(after_map[t].get("G", 0)),
            }
            for t in task_ids
        },
    }


def _index(records: list[dict[str, Any]]) -> dict[str, dict[str, dict[str, Any]]]:
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for r in records:
        out.setdefault(r["variant"], {})[r["task_id"]] = r
    return out


def analyze(root: Path) -> dict[str, Any]:
    bdir = root / "benchmarks"
    c1_think = _index(json.loads((bdir / "results_qwen4_thinking.json").read_text(encoding="utf-8")))
    c1_fast = _index(json.loads((bdir / "results_qwen4_fast.json").read_text(encoding="utf-8")))
    c2_think = _index(json.loads((bdir / "results_c2_thinking.json").read_text(encoding="utf-8")))
    c2_fast = _index(json.loads((bdir / "results_c2_fast.json").read_text(encoding="utf-8")))

    shared_12 = sorted(c1_think["V0_baseline_react"].keys())
    all_16 = sorted(c2_think["V0_baseline_react"].keys())
    holdout_4 = [t for t in all_16 if t not in shared_12]

    summary: dict[str, Any] = {"shared_12": shared_12, "holdout_4": holdout_4}
    for mode_name, c1, c2 in [("thinking", c1_think, c2_think), ("fast", c1_fast, c2_fast)]:
        mode_out: dict[str, Any] = {
            "shared12_c1": {},
            "shared12_c2": {},
            "shared12_paired_c2_vs_c1": {},
            "full16_c2": {},
            "holdout4_c2": {},
            "full16_paired_vs_v0": {},
        }
        for v in VARIANTS:
            if v in c1:
                mode_out["shared12_c1"][v] = _summarize([c1[v][t] for t in shared_12 if t in c1[v]])
            if v in c2:
                mode_out["shared12_c2"][v] = _summarize([c2[v][t] for t in shared_12 if t in c2[v]])
                mode_out["full16_c2"][v] = _summarize([c2[v][t] for t in all_16 if t in c2[v]])
                mode_out["holdout4_c2"][v] = _summarize([c2[v][t] for t in holdout_4 if t in c2[v]])
            if v in c1 and v in c2:
                shared = [t for t in shared_12 if t in c1[v] and t in c2[v]]
                mode_out["shared12_paired_c2_vs_c1"][v] = _paired_stats(c1[v], c2[v], shared)
            if v != "V0_baseline_react" and "V0_baseline_react" in c2 and v in c2:
                all16_ok = [t for t in all_16 if t in c2["V0_baseline_react"] and t in c2[v]]
                mode_out["full16_paired_vs_v0"][v] = _paired_stats(c2["V0_baseline_react"], c2[v], all16_ok)
        summary[mode_name] = mode_out

    out_path = bdir / "campaign2_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    summary = analyze(root)
    for mode in ("thinking", "fast"):
        print(f"\n================ {mode.upper()} MODE ================")
        m = summary[mode]
        print("--- Shared 12 Tasks: Campaign 1 -> Campaign 2 ---")
        for v in VARIANTS:
            s1 = m["shared12_c1"].get(v, {})
            s2 = m["shared12_c2"].get(v, {})
            p = m["shared12_paired_c2_vs_c1"].get(v, {})
            print(
                f"{v:24s} | C1={s1.get('mean_score_pct', 0):6.2f}% (G={s1.get('g_pass_count',0)}/12, ovf={s1.get('ctx_overflow_count',0)}) "
                f"-> C2={s2.get('mean_score_pct', 0):6.2f}% (G={s2.get('g_pass_count',0)}/12, ovf={s2.get('ctx_overflow_count',0)}) "
                f"| delta={p.get('delta_pts', 0):+6.2f} CI={p.get('boot_ci95')} McNemar p={p.get('mcnemar_p')}"
            )
        print("--- Full 16 Tasks (Campaign 2) ---")
        for v in VARIANTS:
            s16 = m["full16_c2"].get(v, {})
            s4 = m["holdout4_c2"].get(v, {})
            pv0 = m["full16_paired_vs_v0"].get(v, {})
            extra = f"vs V0: {pv0.get('delta_pts', 0):+6.2f} CI={pv0.get('boot_ci95')} McNemar p={pv0.get('mcnemar_p')}" if pv0 else "baseline"
            print(
                f"{v:24s} | All16={s16.get('mean_score_pct', 0):6.2f}% (G={s16.get('g_pass_count',0)}/16, ovf={s16.get('ctx_overflow_count',0)}, ${s16.get('mean_cost_usd',0):.4f}) "
                f"| New4={s4.get('mean_score_pct', 0):6.2f}% (G={s4.get('g_pass_count',0)}/4) | {extra}"
            )


if __name__ == "__main__":
    main()
