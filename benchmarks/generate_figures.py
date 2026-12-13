#!/usr/bin/env python3
"""Minimalist clinical 300-DPI figure generator for Veritas Harness.

Reads measured JSON outputs strictly from disk. White background, thin spines,
no legend frames, no hatching, no overlapping labels, zero parentheses.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle
import numpy as np


PALETTE = {
    "slate_dark": "#1E293B",
    "slate": "#334155",
    "slate_mid": "#64748B",
    "slate_light": "#CBD5E1",
    "slate_bg": "#F8FAFC",
    "teal_dark": "#115E59",
    "teal": "#0F766E",
    "teal_mid": "#14B8A6",
    "teal_bg": "#F0FDFA",
    "terra_dark": "#9A3412",
    "terra": "#C2410C",
    "terra_mid": "#D97706",
    "terra_bg": "#FFF7ED",
    "ink": "#0F172A",
    "grid": "#E2E8F0",
    "white": "#FFFFFF",
}

VARIANT_COLORS = {
    "V0": "#CBD5E1",
    "V1": "#94A3B8",
    "V2": "#0F766E",
    "V3": "#334155",
    "V4": "#C2410C",
}

FAILURE_MODE_COLORS = [
    "#334155",
    "#0F766E",
    "#C2410C",
    "#64748B",
]


def configure_clinical_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 9.2,
        "axes.titlesize": 10.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.2,
        "axes.labelcolor": PALETTE["ink"],
        "axes.edgecolor": PALETTE["slate_mid"],
        "axes.linewidth": 0.8,
        "xtick.labelsize": 8.4,
        "ytick.labelsize": 8.4,
        "xtick.color": PALETTE["slate"],
        "ytick.color": PALETTE["slate"],
        "legend.fontsize": 8.0,
        "legend.frameon": False,
        "figure.facecolor": PALETTE["white"],
        "axes.facecolor": PALETTE["white"],
        "savefig.dpi": 300,
        "savefig.facecolor": PALETTE["white"],
    })


def _despine(ax: plt.Axes, keep_right: bool = False) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(keep_right)
    ax.grid(axis="y", linestyle="-", linewidth=0.5, color=PALETTE["grid"], alpha=0.9)
    ax.set_axisbelow(True)


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Required measured results file not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected top-level JSON object in {path}")
    return data


def normalize_variants(payload: dict[str, Any], source_name: str) -> list[dict[str, Any]]:
    raw = payload.get("variants")
    if raw is None:
        raise KeyError(f"Missing 'variants' key in {source_name}")
    items = [{"id": k, **v} for k, v in raw.items()] if isinstance(raw, dict) else list(raw)
    for item in items:
        for req in ("id", "score", "g1_rate", "equiv_cost_usd"):
            if req not in item:
                raise KeyError(f"Variant {item.get('id', '?')} in {source_name} missing '{req}'")
    return items


def _variant_short_key(vid: str) -> str:
    prefix = vid.split("_")[0].upper()
    return prefix if prefix in VARIANT_COLORS else vid


def compute_pareto_frontier(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    sorted_pts = sorted(points, key=lambda p: (p[0], -p[1]))
    frontier: list[tuple[float, float]] = []
    best_score = -float("inf")
    for cost, score in sorted_pts:
        if score > best_score:
            frontier.append((cost, score))
            best_score = score
    return frontier


def _draw_rect(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    subtitle: str,
    edgecolor: str,
    facecolor: str = "#FFFFFF",
    lw: float = 0.9,
) -> None:
    ax.add_patch(Rectangle((x, y), w, h, linewidth=lw, edgecolor=edgecolor, facecolor=facecolor, zorder=3))
    ax.text(x + w / 2.0, y + h * 0.63, title, ha="center", va="center", fontsize=8.8, fontweight="bold", color=PALETTE["ink"], zorder=4)
    ax.text(x + w / 2.0, y + h * 0.30, subtitle, ha="center", va="center", fontsize=7.6, color=PALETTE["slate_mid"], zorder=4)


def _arrow(ax: plt.Axes, start: tuple[float, float], end: tuple[float, float], color: str, rad: float = 0.0, ls: str = "-") -> None:
    ax.add_patch(
        FancyArrowPatch(
            start, end,
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>,head_length=5,head_width=3",
            linewidth=1.1, linestyle=ls, color=color, zorder=5,
        )
    )


def render_fig1_architecture(outdir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(10.6, 4.4), dpi=300)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # Top bulkhead spec feed above all layer headers (zero text overlap)
    ax.text(
        0.50, 0.965,
        "Read-only specification feed: prompt, 350-token constraint IR, and SSA ledger; zero worker trace crosses bulkhead",
        ha="center", va="center", fontsize=7.8, color=PALETTE["slate"],
    )
    _arrow(ax, (0.165, 0.925), (0.835, 0.925), PALETTE["slate_mid"], rad=0.0, ls="--")

    layers = [
        (0.02, "LAYER 1  PRE-PROCESSING", PALETTE["slate_mid"], PALETTE["slate_bg"]),
        (0.355, "LAYER 2  MAIN EXECUTION", PALETTE["teal"], PALETTE["teal_bg"]),
        (0.69, "LAYER 3  BUDGETED AUDIT GATE", PALETTE["slate_dark"], PALETTE["slate_bg"]),
    ]
    for lx, heading, ec, fc in layers:
        ax.add_patch(Rectangle((lx, 0.16), 0.29, 0.72, linewidth=1.0, edgecolor=ec, facecolor=fc, zorder=1))
        ax.text(lx + 0.145, 0.845, heading, ha="center", va="center", fontsize=8.4, fontweight="bold", color=ec, zorder=2)

    # Layer 1 boxes
    _draw_rect(ax, 0.04, 0.65, 0.25, 0.15, "Revision Quarantine", "Active vs superseded specs", PALETTE["slate_mid"])
    _draw_rect(ax, 0.04, 0.43, 0.25, 0.15, "Compiled Constraint IR", "Horn lattice, <= 350 tokens", PALETTE["slate_mid"])
    _draw_rect(ax, 0.04, 0.21, 0.25, 0.15, "Dimensional SSA Ledger", "Canonical typed unit lineage", PALETTE["slate_mid"])
    _arrow(ax, (0.165, 0.65), (0.165, 0.58), PALETTE["slate_mid"])
    _arrow(ax, (0.165, 0.43), (0.165, 0.36), PALETTE["slate_mid"])

    # Layer 2 boxes
    _draw_rect(ax, 0.375, 0.65, 0.25, 0.15, "Phase A: Feasibility First", "Interval presolve and G=1 gate", PALETTE["teal"])
    _draw_rect(ax, 0.375, 0.43, 0.25, 0.15, "Phase B: Domain Kernels", "PE code checks and 3D A* MEP", PALETTE["teal"])
    _draw_rect(ax, 0.375, 0.21, 0.25, 0.15, "Deliverable Emission", "JSON, CSV, XLSX, and MD output", PALETTE["teal"])
    _arrow(ax, (0.50, 0.65), (0.50, 0.58), PALETTE["teal"])
    _arrow(ax, (0.50, 0.43), (0.50, 0.36), PALETTE["teal"])

    # Layer 3 boxes
    _draw_rect(ax, 0.71, 0.65, 0.25, 0.15, "Cross-File Parity Gate", "1e-3 parity and cached XLSX", PALETTE["slate_dark"])
    _draw_rect(ax, 0.71, 0.43, 0.25, 0.15, "Sufficient-Statistic Audit", "O(1) slack map, 65% fold", PALETTE["slate_dark"])
    _draw_rect(ax, 0.71, 0.21, 0.25, 0.15, "Atomic Best-Snapshot Gate", "Monotonic rollback on regression", PALETTE["slate_dark"])
    _arrow(ax, (0.835, 0.65), (0.835, 0.58), PALETTE["slate_dark"])
    _arrow(ax, (0.835, 0.43), (0.835, 0.36), PALETTE["slate_dark"])

    # Inter-layer forward arrows
    _arrow(ax, (0.29, 0.725), (0.375, 0.725), PALETTE["slate_dark"])
    _arrow(ax, (0.29, 0.505), (0.375, 0.505), PALETTE["slate_dark"])
    _arrow(ax, (0.625, 0.285), (0.71, 0.725), PALETTE["teal"], rad=-0.12)

    # Bottom clean feedback & verified release row (zero overlap)
    _arrow(ax, (0.76, 0.16), (0.50, 0.16), PALETTE["terra"], rad=-0.16)
    ax.text(0.47, 0.055, "Bounded repair feedback on G=0 violation", ha="center", va="center", fontsize=7.8, color=PALETTE["terra_dark"])

    _arrow(ax, (0.86, 0.16), (0.86, 0.115), PALETTE["teal"])
    _draw_rect(ax, 0.73, 0.015, 0.25, 0.10, "Verified Release", "Monotonic best snapshot", PALETTE["teal"], PALETTE["teal_bg"], lw=1.1)

    out_path = outdir / "fig1_architecture.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    return out_path


def render_fig2_score_vs_cost(
    fast_payload: dict[str, Any],
    thinking_payload: dict[str, Any],
    scaling_payload: dict[str, Any],
    outdir: Path,
) -> Path:
    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(11.6, 4.4), dpi=300)
    fig.subplots_adjust(wspace=0.28, top=0.88, bottom=0.15, left=0.065, right=0.935)

    fast_vars = normalize_variants(fast_payload, "fast.json")
    think_vars = normalize_variants(thinking_payload, "thinking.json")

    # Explicit non-overlapping label offsets for Panel A
    fast_offsets = {"V0": (7, -2), "V1": (7, -3), "V2": (-18, 5), "V3": (7, 4), "V4": (-4, 8)}
    think_offsets = {"V0": (-20, -10), "V1": (7, -10), "V2": (8, 2), "V3": (8, -8), "V4": (8, -4)}

    think_pts: list[tuple[float, float]] = []
    for idx, v in enumerate(fast_vars):
        key = _variant_short_key(v["id"])
        is_v4 = key == "V4"
        ax_left.scatter(
            float(v["equiv_cost_usd"]), float(v["score"]),
            s=46, marker="x" if is_v4 else "o",
            color=PALETTE["terra"] if is_v4 else PALETTE["slate"],
            linewidths=1.6 if is_v4 else 0.7,
            label="Fast mode" if idx == 0 else None,
            zorder=4,
        )
        dx, dy = fast_offsets.get(key, (6, 3))
        ax_left.annotate(key, (float(v["equiv_cost_usd"]), float(v["score"])), xytext=(dx, dy), textcoords="offset points", fontsize=7.6, color=PALETTE["slate"])

    for idx, v in enumerate(think_vars):
        key = _variant_short_key(v["id"])
        c, s = float(v["equiv_cost_usd"]), float(v["score"])
        think_pts.append((c, s))
        is_v4 = key == "V4"
        ax_left.scatter(
            c, s, s=50, marker="x" if is_v4 else "s",
            color=PALETTE["terra"] if is_v4 else PALETTE["teal"],
            linewidths=1.8 if is_v4 else 0.7,
            label=("V4 self-critique" if is_v4 else ("Thinking mode" if idx == 0 else None)),
            zorder=5,
        )
        dx, dy = think_offsets.get(key, (6, 3))
        ax_left.annotate(key, (c, s), xytext=(dx, dy), textcoords="offset points", fontsize=7.8, fontweight="bold", color=PALETTE["terra_dark"] if is_v4 else PALETTE["teal_dark"])

    frontier = compute_pareto_frontier(think_pts)
    if len(frontier) >= 2:
        ax_left.plot([p[0] for p in frontier], [p[1] for p in frontier], linestyle="--", linewidth=1.2, color=PALETTE["teal_dark"], label="Thinking frontier", zorder=3)

    anchors = thinking_payload.get("ple_leaderboard_anchors") or fast_payload.get("ple_leaderboard_anchors") or []
    anchor_offsets = {
        "Gemini 4 Neon": (-78, 8),
        "Claude Opus 5.5": (-84, -14),
        "Gemini 4 Carbon": (-78, -14),
    }
    for idx, anc in enumerate(anchors):
        ax_left.scatter(
            float(anc["cost_usd"]), float(anc["score"]),
            s=64, marker="D", color=PALETTE["terra_mid"], edgecolors=PALETTE["ink"], linewidths=0.7,
            label="PLE reference" if idx == 0 else None, zorder=6,
        )
        dx, dy = anchor_offsets.get(anc["label"], (-60, 6))
        ax_left.annotate(anc["label"], (float(anc["cost_usd"]), float(anc["score"])), xytext=(dx, dy), textcoords="offset points", fontsize=7.6, color=PALETTE["slate_dark"])

    ax_left.set_xscale("log")
    if anchors:
        ax_left.set_xlim(0.03, 35.0)
    else:
        ax_left.set_xlim(0.035, 0.26)
    ax_left.set_ylim(0, 105)
    ax_left.set_xlabel("Equivalent Cost per Task, USD")
    ax_left.set_ylabel("Mean PLE Score, %")
    ax_left.set_title("A. Campaign 1 Score vs Cost, 12 Tasks", loc="left", pad=10)
    _despine(ax_left)
    ax_left.legend(loc="lower right")

    # Panel B: Compute-Budget Scaling
    points = scaling_payload.get("points") or []
    xs = np.array([float(p["max_turns"]) for p in points], dtype=float)
    scores = np.array([float(p["score"]) for p in points], dtype=float)
    g1s = np.array([float(p["g1_rate"]) for p in points], dtype=float)

    l1 = ax_right.plot(xs, scores, marker="o", markersize=5.5, linewidth=1.8, color=PALETTE["teal"], label="Mean score, %", zorder=4)
    ax_right.set_xlabel("Compute Budget, max turns")
    ax_right.set_ylabel("Mean PLE Score, %", color=PALETTE["teal_dark"])
    ax_right.tick_params(axis="y", labelcolor=PALETTE["teal_dark"])
    ax_right.set_ylim(0, 105)
    ax_right.set_xticks(xs)

    ax_r2 = ax_right.twinx()
    ax_r2.spines["top"].set_visible(False)
    ax_r2.spines["right"].set_color(PALETTE["slate_mid"])
    l2 = ax_r2.plot(xs, g1s, marker="s", markersize=5.0, linestyle="--", linewidth=1.5, color=PALETTE["slate"], label="G=1 pass rate, %", zorder=4)
    ax_r2.set_ylabel("G=1 Pass Rate, %", color=PALETTE["slate"])
    ax_r2.tick_params(axis="y", labelcolor=PALETTE["slate"])
    ax_r2.set_ylim(0, 105)

    for xv, sv in zip(xs, scores):
        ax_right.text(xv, sv + 4.0, f"{sv:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=PALETTE["teal_dark"])

    ax_right.set_title("B. Unbounded V3 Fast Scaling, Campaign 1", loc="left", pad=10)
    _despine(ax_right, keep_right=True)
    lines = l1 + l2
    ax_right.legend(lines, [ln.get_label() for ln in lines], loc="upper right")

    out_path = outdir / "fig2_score_vs_cost.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    return out_path


def render_fig3_failure_breakdown(primary_payload: dict[str, Any], outdir: Path) -> Path:
    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(11.6, 4.5), dpi=300)
    fig.subplots_adjust(wspace=0.26, top=0.80, bottom=0.15, left=0.065, right=0.985)

    variants = normalize_variants(primary_payload, "thinking.json")
    disciplines = ["Mechanical", "Electrical", "Civil", "Structural"]
    categories = disciplines + ["Overall"]
    n_vars = len(variants)
    x = np.arange(len(categories))
    bar_w = 0.74 / max(n_vars, 1)

    for idx, v in enumerate(variants):
        key = _variant_short_key(v["id"])
        col = VARIANT_COLORS.get(key, PALETTE["slate"])
        offset = (idx - (n_vars - 1) / 2.0) * bar_w
        disc_map = v.get("disciplines") or {}
        vals = [float(disc_map[d]["score"]) for d in disciplines] + [float(v["score"])]
        g1s = [float(disc_map[d]["g1_rate"]) for d in disciplines] + [float(v["g1_rate"])]
        ax_left.bar(x + offset, vals, width=bar_w * 0.90, color=col, edgecolor="none", label=key, zorder=3)
        ax_left.scatter(
            x + offset, g1s, s=16, marker="o", color=PALETTE["white"],
            edgecolors=PALETTE["ink"], linewidth=0.8, zorder=5,
            label="G=1 rate" if idx == 0 else None,
        )

    ax_left.set_xticks(x)
    ax_left.set_xticklabels(categories)
    ax_left.set_ylabel("Score and G=1 Rate, %")
    ax_left.set_ylim(0, 110)
    ax_left.set_title("A. Campaign 1 Discipline Performance, V0 to V4", loc="left", pad=24)
    _despine(ax_left)
    ax_left.legend(loc="upper left", bbox_to_anchor=(0.0, 1.13), ncol=6, handlelength=1.2, columnspacing=0.9)

    # Panel B: Zero-Score Failure Mode Breakdown
    v0_to_v3 = [v for v in variants if _variant_short_key(v["id"]) in {"V0", "V1", "V2", "V3"}]
    ple_baseline_pct = float(primary_payload.get("ple_baseline_zero_score_pct", 23.2))
    ple_split = primary_payload.get("ple_baseline_failure_split")

    bar_labels: list[str] = []
    mode_dicts: list[dict[str, float]] = []
    if isinstance(ple_split, dict) and ple_split:
        bar_labels.append("PLE Ref")
        mode_dicts.append({k: float(val) for k, val in ple_split.items()})
    for v in v0_to_v3:
        bar_labels.append(_variant_short_key(v["id"]))
        mode_dicts.append({k: float(val) for k, val in v["failure_modes"].items()})

    mode_keys: list[str] = []
    for md in mode_dicts:
        for k in md.keys():
            if k not in mode_keys:
                mode_keys.append(k)

    rx = np.arange(len(bar_labels))
    bottoms = np.zeros(len(bar_labels), dtype=float)
    for m_idx, mkey in enumerate(mode_keys):
        vals = np.array([md.get(mkey, 0.0) for md in mode_dicts], dtype=float)
        col = FAILURE_MODE_COLORS[m_idx % len(FAILURE_MODE_COLORS)]
        clean_name = mkey.replace("_", " ").title()
        ax_right.bar(rx, vals, bottom=bottoms, width=0.52, color=col, edgecolor="none", label=clean_name, zorder=3)
        bottoms += vals

    for idx, total in enumerate(bottoms):
        ax_right.text(rx[idx], total + 1.2, f"{total:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=PALETTE["ink"])

    ax_right.axhline(ple_baseline_pct, color=PALETTE["terra"], linestyle="--", linewidth=1.1, zorder=4)
    # Place PLE baseline label cleanly in the white space above V2 (x=3) so it never touches any bar
    ax_right.text(3.0, ple_baseline_pct + 1.5, f"PLE ref {ple_baseline_pct:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=PALETTE["terra_dark"])

    ax_right.set_xticks(rx)
    ax_right.set_xticklabels(bar_labels)
    ax_right.set_ylabel("Zero-Score Failure Rate, %")
    ax_right.set_ylim(0, max(float(bottoms.max()), ple_baseline_pct) * 1.25 + 2.0)
    ax_right.set_title("B. Campaign 1 Zero-Score Failure Modes", loc="left", pad=24)
    _despine(ax_right)
    ax_right.legend(loc="upper left", bbox_to_anchor=(0.0, 1.13), ncol=3, handlelength=1.1, columnspacing=0.8, fontsize=7.5)

    out_path = outdir / "fig3_failure_breakdown.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Render 300-DPI clinical Veritas Harness figures.")
    parser.add_argument("--fast", type=Path, required=True)
    parser.add_argument("--thinking", type=Path, required=True)
    parser.add_argument("--scaling", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, default=Path("figures"))
    args = parser.parse_args()

    configure_clinical_style()
    args.outdir.mkdir(parents=True, exist_ok=True)
    fast_data = load_json(args.fast)
    thinking_data = load_json(args.thinking)
    scaling_data = load_json(args.scaling)

    p1 = render_fig1_architecture(args.outdir)
    p2 = render_fig2_score_vs_cost(fast_data, thinking_data, scaling_data, args.outdir)
    p3 = render_fig3_failure_breakdown(thinking_data, args.outdir)
    print(f"Rendered: {p1}, {p2}, {p3}")


if __name__ == "__main__":
    main()
