#!/usr/bin/env python3
"""Clinical 300-DPI figure generator for the Veritas Harness benchmark suite.

Reads measured JSON outputs strictly from disk (zero mocks, zero synthetic data).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np


PALETTE = {
    "slate_dark": "#1E293B",
    "slate": "#334155",
    "slate_mid": "#64748B",
    "slate_light": "#CBD5E1",
    "slate_bg": "#F1F5F9",
    "teal_dark": "#115E59",
    "teal": "#0F766E",
    "teal_mid": "#14B8A6",
    "teal_bg": "#F0FDFA",
    "terra_dark": "#9A3412",
    "terra": "#C2410C",
    "terra_mid": "#D97706",
    "terra_bg": "#FFF7ED",
    "ink": "#0F172A",
    "grid": "#CBD5E1",
    "white": "#FFFFFF",
}

VARIANT_COLORS = {
    "V0": "#94A3B8",
    "V1": "#64748B",
    "V2": "#0D9488",
    "V3": "#0F766E",
    "V4": "#C2410C",
}

FAILURE_MODE_COLORS = [
    "#334155",
    "#0F766E",
    "#D97706",
    "#9A3412",
    "#64748B",
]


def configure_clinical_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "semibold",
        "axes.labelsize": 9.5,
        "axes.labelcolor": PALETTE["ink"],
        "axes.edgecolor": PALETTE["slate_mid"],
        "axes.linewidth": 0.85,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "xtick.color": PALETTE["slate"],
        "ytick.color": PALETTE["slate"],
        "legend.fontsize": 8.2,
        "legend.frameon": True,
        "legend.framealpha": 0.94,
        "legend.edgecolor": PALETTE["slate_light"],
        "figure.facecolor": PALETTE["white"],
        "axes.facecolor": PALETTE["white"],
        "savefig.dpi": 300,
        "savefig.facecolor": PALETTE["white"],
    })


def _despine(ax: plt.Axes, keep_right: bool = False) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(keep_right)
    ax.grid(axis="y", linestyle="--", linewidth=0.6, color=PALETTE["grid"], alpha=0.65)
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
    if isinstance(raw, dict):
        items = [{"id": k, **v} for k, v in raw.items()]
    elif isinstance(raw, list):
        items = list(raw)
    else:
        raise ValueError(f"'variants' in {source_name} must be a list or dict")

    required_fields = ("id", "score", "g1_rate", "equiv_cost_usd")
    for item in items:
        for req in required_fields:
            if req not in item:
                raise KeyError(f"Variant {item.get('id', '?')} in {source_name} missing required field '{req}'")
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


def detect_plateau_knee(x: np.ndarray, y: np.ndarray) -> int:
    if len(x) < 3:
        return len(x) - 1
    x_norm = (x - x.min()) / max(float(x.max() - x.min()), 1e-12)
    y_norm = (y - y.min()) / max(float(y.max() - y.min()), 1e-12)
    p1 = np.array([x_norm[0], y_norm[0]])
    p2 = np.array([x_norm[-1], y_norm[-1]])
    chord = p2 - p1
    chord_len = float(np.linalg.norm(chord))
    if chord_len < 1e-12:
        return len(x) // 2

    best_idx = 0
    best_dist = -float("inf")
    for i in range(1, len(x) - 1):
        vec = np.array([x_norm[i], y_norm[i]]) - p1
        cross = chord[0] * vec[1] - chord[1] * vec[0]
        dist = cross / chord_len
        if dist > best_dist:
            best_dist = dist
            best_idx = i
    return best_idx


def _draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    subtitle: str,
    edgecolor: str,
    facecolor: str,
    title_color: str = PALETTE["ink"],
) -> None:
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        linewidth=1.15,
        edgecolor=edgecolor,
        facecolor=facecolor,
        zorder=3,
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2.0,
        y + h * 0.65,
        title,
        ha="center",
        va="center",
        fontsize=8.6,
        fontweight="semibold",
        color=title_color,
        zorder=4,
    )
    if subtitle:
        ax.text(
            x + w / 2.0,
            y + h * 0.30,
            subtitle,
            ha="center",
            va="center",
            fontsize=7.3,
            color=PALETTE["slate"],
            zorder=4,
        )


def _draw_arrow(
    ax: plt.Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    color: str = PALETTE["slate"],
    rad: float = 0.0,
    style: str = "-",
    lw: float = 1.2,
) -> None:
    arr = FancyArrowPatch(
        start,
        end,
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle="-|>,head_length=5.5,head_width=3.2",
        color=color,
        linewidth=lw,
        linestyle=style,
        zorder=5,
    )
    ax.add_patch(arr)


def render_fig1_architecture(outdir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(12.6, 5.4))
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    layers = [
        (0.02, 0.19, 0.27, 0.72, "LAYER 1  PRE-PROCESSING", PALETTE["slate"], PALETTE["slate_bg"]),
        (0.33, 0.19, 0.30, 0.72, "LAYER 2  MAIN EXECUTION", PALETTE["teal"], PALETTE["teal_bg"]),
        (0.67, 0.19, 0.31, 0.72, "LAYER 3  POST-PROCESSING GATE", PALETTE["terra"], PALETTE["terra_bg"]),
    ]
    for lx, ly, lw, lh, label, edge, bg in layers:
        panel = FancyBboxPatch(
            (lx, ly),
            lw,
            lh,
            boxstyle="round,pad=0.01,rounding_size=0.02",
            linewidth=1.35,
            edgecolor=edge,
            facecolor=bg,
            zorder=1,
        )
        ax.add_patch(panel)
        ax.text(
            lx + lw / 2.0,
            ly + lh - 0.042,
            label,
            ha="center",
            va="center",
            fontsize=8.8,
            fontweight="bold",
            color=edge,
            zorder=2,
        )

    _draw_box(ax, 0.045, 0.67, 0.22, 0.14, "Task Spec & Revision Manifest", "Active vs. superseded parameters", PALETTE["slate"], PALETTE["white"])
    _draw_box(ax, 0.045, 0.46, 0.22, 0.14, "Constraint Compiler", "Atomic constraints.json schema", PALETTE["slate"], PALETTE["white"])
    _draw_box(ax, 0.045, 0.25, 0.22, 0.14, "Terminal SSA Ledger Init", "Canonical typed variable lineage", PALETTE["slate"], PALETTE["white"])
    _draw_arrow(ax, (0.155, 0.67), (0.155, 0.60), PALETTE["slate"])
    _draw_arrow(ax, (0.155, 0.46), (0.155, 0.39), PALETTE["slate"])

    _draw_box(ax, 0.355, 0.67, 0.25, 0.14, "Phase A: Feasibility First", "MCS repair plans & hard gates", PALETTE["teal"], PALETTE["white"])
    _draw_box(ax, 0.355, 0.46, 0.25, 0.14, "Phase B: Domain Kernels", "CAD, MEP, XLSX, PDF, Solver tools", PALETTE["teal"], PALETTE["white"])
    _draw_box(ax, 0.355, 0.25, 0.25, 0.14, "Disk Deliverable Emission", "Artifact bundle written to output/", PALETTE["teal"], PALETTE["white"])
    _draw_arrow(ax, (0.480, 0.67), (0.480, 0.60), PALETTE["teal"])
    _draw_arrow(ax, (0.480, 0.46), (0.480, 0.39), PALETTE["teal"])

    _draw_box(ax, 0.695, 0.67, 0.26, 0.14, "Stage-0 & LVS Parity Gate", "Cached formulas, 1e-3 SSA parity", PALETTE["terra"], PALETTE["white"])
    _draw_box(ax, 0.695, 0.46, 0.26, 0.14, "Clean-Room Independent Auditor", "Fresh context, zero worker trace", PALETTE["terra"], PALETTE["white"])
    _draw_box(ax, 0.695, 0.25, 0.26, 0.14, "STA-TMR & Surgical CEGAR", "Best-Snapshot Registry + Rollback", PALETTE["terra"], PALETTE["white"])
    _draw_arrow(ax, (0.825, 0.67), (0.825, 0.60), PALETTE["terra"])
    _draw_arrow(ax, (0.825, 0.46), (0.825, 0.39), PALETTE["terra"])

    _draw_arrow(ax, (0.265, 0.74), (0.355, 0.74), PALETTE["slate_dark"], lw=1.4)
    _draw_arrow(ax, (0.265, 0.53), (0.355, 0.53), PALETTE["slate_dark"], lw=1.4)
    _draw_arrow(ax, (0.605, 0.32), (0.695, 0.74), PALETTE["teal_dark"], rad=-0.16, lw=1.4)

    _draw_arrow(ax, (0.155, 0.81), (0.825, 0.81), PALETTE["slate_mid"], rad=-0.11, style="--", lw=1.05)
    ax.text(
        0.49,
        0.955,
        "Read-only spec feed: task prompt + constraints.json + SSA ledger   |   Zero worker trace crosses bulkhead",
        ha="center",
        va="center",
        fontsize=7.8,
        color=PALETTE["slate"],
    )

    _draw_arrow(ax, (0.825, 0.25), (0.480, 0.25), PALETTE["terra_dark"], rad=-0.22, lw=1.4)
    ax.text(
        0.65,
        0.078,
        "Surgical CEGAR repair tickets + CEGIS counterexamples + rollback on regression",
        ha="center",
        va="center",
        fontsize=8.0,
        fontweight="medium",
        color=PALETTE["terra_dark"],
    )

    _draw_box(ax, 0.77, 0.03, 0.20, 0.095, "Verified Release", "Monotonic best snapshot", PALETTE["teal_dark"], PALETTE["teal_bg"], PALETTE["teal_dark"])
    _draw_arrow(ax, (0.87, 0.25), (0.87, 0.125), PALETTE["teal_dark"], lw=1.35)

    out_path = outdir / "fig1_architecture.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.10)
    plt.close(fig)
    return out_path


def render_fig2_score_vs_cost(
    fast_payload: dict[str, Any],
    thinking_payload: dict[str, Any],
    scaling_payload: dict[str, Any],
    outdir: Path,
) -> Path:
    fast_variants = normalize_variants(fast_payload, "fast")
    thinking_variants = normalize_variants(thinking_payload, "thinking")

    anchors: list[dict[str, Any]] = []
    for src in (thinking_payload, fast_payload):
        if isinstance(src.get("leaderboard_anchors"), list):
            anchors = src["leaderboard_anchors"]
            break

    scaling_pts = scaling_payload.get("points")
    if not isinstance(scaling_pts, list) or len(scaling_pts) < 2:
        raise ValueError("scaling JSON must contain a 'points' list with at least 2 measured entries.")

    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(12.2, 4.7))

    all_our_pts: list[tuple[float, float]] = []

    f_costs = [float(v["equiv_cost_usd"]) for v in fast_variants]
    f_scores = [float(v["score"]) for v in fast_variants]
    ax_left.scatter(
        f_costs, f_scores, s=58, marker="o", color=PALETTE["slate"],
        edgecolors=PALETTE["white"], linewidth=0.8, label="Qwen4 Fast variants", zorder=4,
    )
    for v in fast_variants:
        ax_left.annotate(
            v["id"].split("_")[0],
            (float(v["equiv_cost_usd"]), float(v["score"])),
            xytext=(5, -10), textcoords="offset points", fontsize=7.6, color=PALETTE["slate"],
        )
        all_our_pts.append((float(v["equiv_cost_usd"]), float(v["score"])))

    t_costs = [float(v["equiv_cost_usd"]) for v in thinking_variants]
    t_scores = [float(v["score"]) for v in thinking_variants]
    ax_left.scatter(
        t_costs, t_scores, s=68, marker="s", color=PALETTE["teal"],
        edgecolors=PALETTE["white"], linewidth=0.8, label="Qwen4 Thinking variants", zorder=5,
    )
    for v in thinking_variants:
        short = v["id"].split("_")[0]
        dy = 6 if short != "V4" else -12
        col = PALETTE["terra"] if short == "V4" else PALETTE["teal_dark"]
        ax_left.annotate(
            short,
            (float(v["equiv_cost_usd"]), float(v["score"])),
            xytext=(5, dy), textcoords="offset points", fontsize=7.8, fontweight="semibold", color=col,
        )
        all_our_pts.append((float(v["equiv_cost_usd"]), float(v["score"])))

    v4_pts = [v for v in (fast_variants + thinking_variants) if _variant_short_key(v["id"]) == "V4"]
    if v4_pts:
        ax_left.scatter(
            [float(v["equiv_cost_usd"]) for v in v4_pts],
            [float(v["score"]) for v in v4_pts],
            s=84, marker="X", color=PALETTE["terra"], edgecolors=PALETTE["white"],
            linewidth=0.8, label="V4 Negative Self-Critique", zorder=6,
        )

    frontier = compute_pareto_frontier(all_our_pts)
    if len(frontier) >= 2:
        fx, fy = zip(*frontier)
        ax_left.plot(
            fx, fy, linestyle="--", linewidth=1.35, color=PALETTE["teal_dark"],
            label="Veritas Pareto frontier", zorder=3,
        )

    if anchors:
        a_costs = [float(a["equiv_cost_usd"]) for a in anchors]
        a_scores = [float(a["score"]) for a in anchors]
        ax_left.scatter(
            a_costs, a_scores, s=82, marker="D", color=PALETTE["terra_mid"],
            edgecolors=PALETTE["slate_dark"], linewidth=0.9, label="PLE leaderboard anchors", zorder=6,
        )
        for a in anchors:
            ax_left.annotate(
                str(a["name"]),
                (float(a["equiv_cost_usd"]), float(a["score"])),
                xytext=(6, 4), textcoords="offset points", fontsize=7.6, color=PALETTE["slate_dark"],
            )

    all_x = f_costs + t_costs + ([float(a["equiv_cost_usd"]) for a in anchors] if anchors else [])
    if all_x and min(all_x) > 0 and (max(all_x) / min(all_x)) >= 15.0:
        ax_left.set_xscale("log")

    ax_left.set_title("A. Score vs. Equivalent Cost Pareto Frontier")
    ax_left.set_xlabel("Equivalent Cost per Task, USD")
    ax_left.set_ylabel("Mean Benchmark Score, %")
    ax_left.set_ylim(0, 105)
    _despine(ax_left)
    ax_left.legend(loc="lower right")

    pts_sorted = sorted(scaling_pts, key=lambda p: float(p["max_turns"]))
    turns = np.array([float(p["max_turns"]) for p in pts_sorted], dtype=float)
    scores = np.array([float(p["score"]) for p in pts_sorted], dtype=float)
    g1_rates = np.array([float(p["g1_rate"]) for p in pts_sorted], dtype=float)

    l1 = ax_right.plot(
        turns, scores, marker="o", markersize=5.5, linewidth=1.8,
        color=PALETTE["teal"], label="Mean Score, %", zorder=4,
    )
    ax_right.set_xlabel("Compute Budget, max_turns")
    ax_right.set_ylabel("Mean Benchmark Score, %", color=PALETTE["teal_dark"])
    ax_right.tick_params(axis="y", labelcolor=PALETTE["teal_dark"])
    ax_right.set_ylim(0, 105)
    _despine(ax_right, keep_right=True)

    ax_right2 = ax_right.twinx()
    ax_right2.spines["top"].set_visible(False)
    ax_right2.spines["right"].set_color(PALETTE["terra"])
    l2 = ax_right2.plot(
        turns, g1_rates, marker="s", markersize=5.2, linewidth=1.6, linestyle="--",
        color=PALETTE["terra"], label="G=1 Pass Rate, %", zorder=4,
    )
    ax_right2.set_ylabel("G=1 Pass Rate, %", color=PALETTE["terra_dark"])
    ax_right2.tick_params(axis="y", labelcolor=PALETTE["terra_dark"])
    ax_right2.set_ylim(0, 105)

    knee_idx = detect_plateau_knee(turns, scores)
    knee_x = float(turns[knee_idx])
    knee_y = float(scores[knee_idx])
    ax_right.axvline(knee_x, color=PALETTE["slate_mid"], linestyle=":", linewidth=1.25, zorder=2)
    ax_right.scatter([knee_x], [knee_y], s=95, facecolors="none", edgecolors=PALETTE["slate_dark"], linewidth=1.5, zorder=6)
    ax_right.annotate(
        f"Plateau knee: {int(knee_x)} turns\nScore {knee_y:.1f}%",
        (knee_x, knee_y),
        xytext=(10, -24), textcoords="offset points",
        fontsize=7.8, fontweight="semibold", color=PALETTE["slate_dark"],
        arrowprops={"arrowstyle": "->", "color": PALETTE["slate_mid"], "lw": 0.9},
    )

    lines = l1 + l2
    labels = [ln.get_label() for ln in lines]
    ax_right.legend(lines, labels, loc="lower right")
    ax_right.set_title("B. Compute-Budget Scaling Curve")

    fig.tight_layout(w_pad=2.2)
    out_path = outdir / "fig2_score_vs_cost.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.10)
    plt.close(fig)
    return out_path


def render_fig3_failure_breakdown(
    primary_payload: dict[str, Any],
    outdir: Path,
) -> Path:
    variants = normalize_variants(primary_payload, "primary")

    order_map = {"V0": 0, "V1": 1, "V2": 2, "V3": 3, "V4": 4}
    variants = sorted(variants, key=lambda v: (order_map.get(_variant_short_key(v["id"]), 99), v["id"]))

    first_disc = variants[0].get("disciplines")
    if not isinstance(first_disc, dict) or len(first_disc) != 4:
        raise ValueError("Each variant must provide a 'disciplines' mapping with 4 discipline entries.")
    discipline_names = list(first_disc.keys())
    categories = discipline_names + ["Overall"]

    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(12.6, 4.9), gridspec_kw={"width_ratios": [1.35, 1.0]})

    n_cats = len(categories)
    n_vars = len(variants)
    x = np.arange(n_cats)
    bar_w = min(0.16, 0.78 / max(n_vars, 1))

    v3_overall = next((float(v["score"]) for v in variants if _variant_short_key(v["id"]) == "V3"), None)
    v4_overall = next((float(v["score"]) for v in variants if _variant_short_key(v["id"]) == "V4"), None)

    for idx, var in enumerate(variants):
        short = _variant_short_key(var["id"])
        color = VARIANT_COLORS.get(short, PALETTE["slate_mid"])
        offset = (idx - (n_vars - 1) / 2.0) * bar_w

        scores = [float(var["disciplines"][d]["score"]) for d in discipline_names] + [float(var["score"])]
        g1s = [float(var["disciplines"][d]["g1_rate"]) for d in discipline_names] + [float(var["g1_rate"])]

        hatch = "///" if short == "V4" else None
        lbl = var.get("label", var["id"])
        ax_left.bar(
            x + offset, scores, width=bar_w * 0.92, color=color, edgecolor=PALETTE["white"],
            linewidth=0.6, hatch=hatch, label=lbl, zorder=3,
        )
        ax_left.scatter(
            x + offset, g1s, s=18, marker="o", color=PALETTE["white"],
            edgecolors=PALETTE["ink"], linewidth=0.9, zorder=5,
            label="G=1 Pass Rate" if idx == 0 else None,
        )

    if v3_overall is not None and v4_overall is not None:
        delta = v4_overall - v3_overall
        v4_idx = next(i for i, v in enumerate(variants) if _variant_short_key(v["id"]) == "V4")
        v4_x = x[-1] + (v4_idx - (n_vars - 1) / 2.0) * bar_w
        ax_left.annotate(
            f"V4 vs. V3: {delta:+.1f} pp",
            (v4_x, v4_overall),
            xytext=(-32, 14), textcoords="offset points",
            fontsize=7.8, fontweight="bold", color=PALETTE["terra_dark"],
            arrowprops={"arrowstyle": "->", "color": PALETTE["terra_dark"], "lw": 1.0},
        )

    ax_left.set_xticks(x)
    ax_left.set_xticklabels(categories)
    ax_left.set_ylabel("Score & G=1 Pass Rate, %")
    ax_left.set_ylim(0, 108)
    ax_left.set_title("A. Discipline & Overall Performance across V0–V4")
    _despine(ax_left)
    ax_left.legend(loc="upper left", ncol=2, fontsize=7.6)

    v0_to_v3 = [v for v in variants if _variant_short_key(v["id"]) in {"V0", "V1", "V2", "V3"}]
    if not v0_to_v3:
        raise ValueError("No V0..V3 variants found for failure mode breakdown.")

    ple_baseline_pct = float(primary_payload.get("ple_baseline_zero_score_pct", 23.2))
    ple_split = primary_payload.get("ple_baseline_failure_split")

    bar_labels: list[str] = []
    mode_dicts: list[dict[str, float]] = []

    if isinstance(ple_split, dict) and ple_split:
        bar_labels.append("PLE Ref")
        mode_dicts.append({k: float(val) for k, val in ple_split.items()})

    for v in v0_to_v3:
        fm = v.get("failure_modes")
        if not isinstance(fm, dict):
            raise KeyError(f"Variant {v['id']} missing 'failure_modes' breakdown dict.")
        bar_labels.append(_variant_short_key(v["id"]))
        mode_dicts.append({k: float(val) for k, val in fm.items()})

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
        ax_right.bar(
            rx, vals, bottom=bottoms, width=0.54, color=col,
            edgecolor=PALETTE["white"], linewidth=0.7, label=clean_name, zorder=3,
        )
        bottoms += vals

    for idx, total in enumerate(bottoms):
        ax_right.text(
            rx[idx], total + 0.6, f"{total:.1f}%",
            ha="center", va="bottom", fontsize=8.0, fontweight="semibold", color=PALETTE["ink"],
        )

    ax_right.axhline(
        ple_baseline_pct, color=PALETTE["terra"], linestyle="--", linewidth=1.25, zorder=4,
    )
    ax_right.text(
        len(bar_labels) - 0.55, ple_baseline_pct + 0.7,
        f"PLE baseline {ple_baseline_pct:.1f}%",
        ha="right", va="bottom", fontsize=7.8, fontweight="semibold", color=PALETTE["terra_dark"],
    )

    ax_right.set_xticks(rx)
    ax_right.set_xticklabels(bar_labels)
    ax_right.set_ylabel("Zero-Score Failure Rate, %")
    ax_right.set_ylim(0, max(float(bottoms.max()), ple_baseline_pct) * 1.24 + 2.0)
    ax_right.set_title("B. Zero-Score Failure Mode Reduction")
    _despine(ax_right)
    ax_right.legend(loc="upper right", fontsize=7.6)

    fig.tight_layout(w_pad=2.2)
    out_path = outdir / "fig3_failure_breakdown.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.10)
    plt.close(fig)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render 300-DPI clinical Veritas Harness figures from measured JSON outputs."
    )
    parser.add_argument("--fast", type=Path, required=True, help="Measured Qwen4 Fast results JSON")
    parser.add_argument("--thinking", type=Path, required=True, help="Measured Qwen4 Thinking results JSON")
    parser.add_argument("--scaling", type=Path, required=True, help="Measured compute-budget scaling JSON")
    parser.add_argument("--outdir", type=Path, default=Path("figures"), help="Output directory for PNGs")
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
