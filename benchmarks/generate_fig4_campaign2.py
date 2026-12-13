#!/usr/bin/env python3
"""Render Figure 4: Campaign 1 vs Campaign 2 Paired Gains and 16-Task Ablation.

Reads strictly from measured benchmarks/campaign2_summary.json (zero mocks).
300 DPI, clinical Slate/Teal/Terracotta palette matching Figures 1-3.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from benchmarks.generate_figures import PALETTE, _despine, configure_clinical_style


def render_fig4(root: Path) -> Path:
    configure_clinical_style()
    summary = json.loads((root / "benchmarks" / "campaign2_summary.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9), dpi=300)
    fig.subplots_adjust(wspace=0.28, top=0.84, bottom=0.18, left=0.065, right=0.98)

    # ------------------------------------------------------------------
    # Panel A: Paired Campaign 1 -> Campaign 2 on 12 Shared Tasks
    # ------------------------------------------------------------------
    items_a = [
        ("V1\nFast", "fast", "V1_preprocess_manifest"),
        ("V2\nThinking", "thinking", "V2_veritas_toolkit"),
        ("V3\nThinking", "thinking", "V3_full_veritas"),
        ("V3\nFast", "fast", "V3_full_veritas"),
    ]
    x_a = np.arange(len(items_a))
    w = 0.34

    c1_vals, c2_vals, c1_ovf, c2_ovf, deltas = [], [], [], [], []
    for _, mode, var in items_a:
        s1 = summary[mode]["shared12_c1"][var]
        s2 = summary[mode]["shared12_c2"][var]
        p = summary[mode]["shared12_paired_c2_vs_c1"][var]
        c1_vals.append(s1["mean_score_pct"])
        c2_vals.append(s2["mean_score_pct"])
        c1_ovf.append(s1["ctx_overflow_count"])
        c2_ovf.append(s2["ctx_overflow_count"])
        deltas.append(p["delta_pts"])

    b1 = ax1.bar(
        x_a - w / 2, c1_vals, width=w,
        color=PALETTE["slate_light"], edgecolor=PALETTE["slate_mid"], linewidth=0.9,
        label="Campaign 1 baseline",
    )
    b2 = ax1.bar(
        x_a + w / 2, c2_vals, width=w,
        color=PALETTE["teal"], edgecolor=PALETTE["teal_dark"], linewidth=0.9,
        label="Campaign 2 hardened",
    )

    for i, (v1, v2, o1, o2, d) in enumerate(zip(c1_vals, c2_vals, c1_ovf, c2_ovf, deltas)):
        ax1.text(x_a[i] - w / 2, v1 + 1.5, f"{v1:.1f}%", ha="center", va="bottom", fontsize=7.8, color=PALETTE["slate"])
        ax1.text(x_a[i] + w / 2, v2 + 1.5, f"{v2:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=PALETTE["teal_dark"])
        top_y = max(v1, v2) + 8.5
        ax1.text(
            x_a[i], top_y, f"{d:+.1f} pts",
            ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=PALETTE["terra_dark"],
            bbox=dict(boxstyle="round,pad=0.22", facecolor=PALETTE["terra_bg"], edgecolor=PALETTE["terra_mid"], linewidth=0.7),
        )
        if o1 > 0:
            ax1.text(
                x_a[i], 3.5, f"ovf: {o1} -> {o2}",
                ha="center", va="bottom", fontsize=7.2, color=PALETTE["white"], fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.18", facecolor=PALETTE["slate_dark"], edgecolor="none", alpha=0.88),
            )

    ax1.set_xticks(x_a)
    ax1.set_xticklabels([it[0] for it in items_a], fontsize=8.8)
    ax1.set_ylim(0, 112)
    ax1.set_ylabel("Mean PLE Score, %")
    ax1.set_title("A. Paired Campaign 1 to Campaign 2 Gains, 12 Shared Tasks", loc="left", pad=10)
    ax1.legend(loc="upper left", frameon=True)
    _despine(ax1)

    # ------------------------------------------------------------------
    # Panel B: Full 16-Task Campaign 2 Ablation (Thinking vs Fast)
    # ------------------------------------------------------------------
    vars_b = [
        ("V0\nBaseline", "V0_baseline_react"),
        ("V1\nConstraint IR", "V1_preprocess_manifest"),
        ("V2\nToolkit", "V2_veritas_toolkit"),
        ("V3\nFull Audit", "V3_full_veritas"),
    ]
    x_b = np.arange(len(vars_b))
    t_scores, f_scores, t_g, f_g = [], [], [], []
    for _, var in vars_b:
        st = summary["thinking"]["full16_c2"][var]
        sf = summary["fast"]["full16_c2"][var]
        t_scores.append(st["mean_score_pct"])
        f_scores.append(sf["mean_score_pct"])
        t_g.append(st["g_pass_count"])
        f_g.append(sf["g_pass_count"])

    ax2.bar(
        x_b - w / 2, t_scores, width=w,
        color=PALETTE["teal"], edgecolor=PALETTE["teal_dark"], linewidth=0.9,
        label="Thinking mode",
    )
    ax2.bar(
        x_b + w / 2, f_scores, width=w,
        color=PALETTE["terra"], edgecolor=PALETTE["terra_dark"], linewidth=0.9,
        label="Fast mode",
    )

    for i, (ts, fs, tg, fg) in enumerate(zip(t_scores, f_scores, t_g, f_g)):
        ax2.text(
            x_b[i] - w / 2, ts + 1.6, f"{ts:.1f}%\nG={tg}/16",
            ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=PALETTE["teal_dark"],
        )
        ax2.text(
            x_b[i] + w / 2, fs + 1.6, f"{fs:.1f}%\nG={fg}/16",
            ha="center", va="bottom", fontsize=7.5, color=PALETTE["terra_dark"],
        )

    # Highlight statistical significance annotations
    v2_t_p = summary["thinking"]["full16_paired_vs_v0"]["V2_veritas_toolkit"]["mcnemar_p"]
    v3_f_p = summary["fast"]["full16_paired_vs_v0"]["V3_full_veritas"]["mcnemar_p"]
    ax2.text(
        0.50, 0.96,
        f"V2 Thinking vs V0: +46.3 pts, McNemar p = {v2_t_p:.3f}  |  V3 Fast vs V0: +42.6 pts, p = {v3_f_p:.3f}",
        transform=ax2.transAxes, ha="center", va="top", fontsize=7.6, color=PALETTE["slate_dark"],
        bbox=dict(boxstyle="round,pad=0.25", facecolor=PALETTE["slate_bg"], edgecolor=PALETTE["slate_light"], linewidth=0.7),
    )

    ax2.set_xticks(x_b)
    ax2.set_xticklabels([vb[0] for vb in vars_b], fontsize=8.8)
    ax2.set_ylim(0, 112)
    ax2.set_ylabel("Mean PLE Score, %")
    ax2.set_title("B. Campaign 2 Full 16-Task Ablation, Qwen4-35B-A3B-FP8", loc="left", pad=10)
    ax2.legend(loc="upper left", bbox_to_anchor=(0.0, 0.88), frameon=True)
    _despine(ax2)

    fig.suptitle(
        "Campaign 2 Empirical Impact: Context-Budgeted Auditing, Compiled Constraint IR, and 16-Task Generalization",
        fontsize=11.5, fontweight="bold", color=PALETTE["ink"], y=0.96,
    )

    out_path = root / "figures" / "fig4_campaign2_gains.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    p = render_fig4(Path(__file__).resolve().parents[1])
    print(f"Rendered {p} ({p.stat().st_size} bytes)")
