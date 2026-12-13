#!/usr/bin/env python3
"""Render Figure 4: Campaign 1 vs Campaign 2 Paired Gains and 16-Task Ablation.

Reads strictly from measured benchmarks/campaign2_summary.json.
Minimalist clinical style: white background, thin spines, no decorative boxes,
zero parentheses or brackets in labels, 300 DPI.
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
    plt.rcParams.update({
        "axes.titleweight": "bold",
        "legend.frameon": False,
    })
    summary = json.loads((root / "benchmarks" / "campaign2_summary.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.4), dpi=300)
    fig.subplots_adjust(wspace=0.26, top=0.84, bottom=0.16, left=0.065, right=0.985)

    # Panel A: Paired Campaign 1 -> Campaign 2 on 12 Shared Tasks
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

    ax1.bar(
        x_a - w / 2, c1_vals, width=w,
        color=PALETTE["slate_light"], edgecolor="none",
        label="Campaign 1",
    )
    ax1.bar(
        x_a + w / 2, c2_vals, width=w,
        color=PALETTE["teal"], edgecolor="none",
        label="Campaign 2",
    )

    for i, (v1, v2, o1, o2, d) in enumerate(zip(c1_vals, c2_vals, c1_ovf, c2_ovf, deltas)):
        ax1.text(x_a[i] - w / 2, v1 + 1.6, f"{v1:.1f}", ha="center", va="bottom", fontsize=8.0, color=PALETTE["slate_mid"])
        ax1.text(x_a[i] + w / 2, v2 + 1.6, f"{v2:.1f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=PALETTE["teal_dark"])
        top_y = max(v1, v2) + 7.5
        ax1.text(x_a[i], top_y, f"{d:+.1f} pts", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=PALETTE["ink"])

    x_labels_a = [
        f"{it[0]}\novf {o1} to {o2}" if o1 > 0 else it[0]
        for it, o1, o2 in zip(items_a, c1_ovf, c2_ovf)
    ]
    ax1.set_xticks(x_a)
    ax1.set_xticklabels(x_labels_a, fontsize=8.4)
    ax1.set_ylim(0, 110)
    ax1.set_ylabel("Mean PLE Score, %")
    ax1.set_title("A. Paired Campaign 1 to Campaign 2, 12 Shared Tasks", loc="left", pad=10, fontsize=10.0)
    ax1.legend(loc="upper left")
    _despine(ax1)

    # Panel B: Full 16-Task Campaign 2 Ablation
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
        color=PALETTE["teal"], edgecolor="none",
        label="Thinking",
    )
    ax2.bar(
        x_b + w / 2, f_scores, width=w,
        color=PALETTE["slate"], edgecolor="none",
        label="Fast",
    )

    for i, (ts, fs, tg, fg) in enumerate(zip(t_scores, f_scores, t_g, f_g)):
        ax2.text(x_b[i] - w / 2, ts + 1.6, f"{ts:.1f}\n{tg}/16", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=PALETTE["teal_dark"])
        ax2.text(x_b[i] + w / 2, fs + 1.6, f"{fs:.1f}\n{fg}/16", ha="center", va="bottom", fontsize=7.6, color=PALETTE["slate"])

    ax2.set_xticks(x_b)
    ax2.set_xticklabels([vb[0] for vb in vars_b], fontsize=8.8)
    ax2.set_ylim(0, 110)
    ax2.set_ylabel("Mean PLE Score, %")
    ax2.set_title("B. Campaign 2 Full 16-Task Suite, Mean and G=1 Count", loc="left", pad=10, fontsize=10.0)
    ax2.legend(loc="upper left")
    _despine(ax2)

    out_path = root / "figures" / "fig4_campaign2_gains.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    p = render_fig4(Path(__file__).resolve().parents[1])
    print(f"Rendered {p} ({p.stat().st_size} bytes)")
