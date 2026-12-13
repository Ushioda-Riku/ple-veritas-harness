"""Verified 3D orthogonal reroute advisor for pipe/conduit collision mitigation.

Uses exact analytical 3D segment-vs-AABB clearance from `geom_exact.py` to
generate and verify clash-free orthogonal detours (Z-drop/rise and XY-offset)
that satisfy minimum clearance margins while minimizing added length and bends.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from ple_engine.main.geom_exact import segment_aabb_distance

Point3D = tuple[float, float, float]


@dataclass(frozen=True)
class ObstacleBox:
    obs_id: str
    min_pt: Point3D
    max_pt: Point3D


@dataclass(frozen=True)
class RerouteCandidate:
    strategy: str
    waypoints: tuple[Point3D, ...]
    min_clearance_m: float
    total_length_m: float
    added_length_m: float
    added_elbows: int
    clash_free: bool


def _polyline_length(pts: Sequence[Point3D]) -> float:
    return sum(math.dist(a, b) for a, b in zip(pts[:-1], pts[1:]))


def _polyline_min_clearance(
    pts: Sequence[Point3D],
    obstacles: Sequence[ObstacleBox],
    pipe_radius_m: float,
) -> float:
    best = float("inf")
    for a, b in zip(pts[:-1], pts[1:]):
        pa, pb = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        for obs in obstacles:
            res = segment_aabb_distance(
                pa, pb,
                np.asarray(obs.min_pt, dtype=float),
                np.asarray(obs.max_pt, dtype=float),
                radius=pipe_radius_m,
            )
            if res.signed_clearance < best:
                best = res.signed_clearance
    return best


def _find_blocking_boxes(
    start: Point3D,
    end: Point3D,
    obstacles: Sequence[ObstacleBox],
    required_clearance_m: float,
    pipe_radius_m: float = 0.0,
) -> list[ObstacleBox]:
    pa, pb = np.asarray(start, dtype=float), np.asarray(end, dtype=float)
    hits: list[ObstacleBox] = []
    for obs in obstacles:
        res = segment_aabb_distance(
            pa, pb,
            np.asarray(obs.min_pt, dtype=float),
            np.asarray(obs.max_pt, dtype=float),
            radius=pipe_radius_m,
        )
        if res.signed_clearance < required_clearance_m:
            hits.append(obs)
    return hits


def suggest_verified_reroute(
    start: Point3D,
    end: Point3D,
    obstacles: Sequence[ObstacleBox],
    pipe_radius_m: float = 0.05,
    min_clearance_m: float = 0.05,
    z_floor_m: float = 0.0,
    z_ceiling_m: float = 10.0,
) -> list[RerouteCandidate]:
    """Generate and exactly verify orthogonal 3D detours around colliding AABBs.

    Returns candidates sorted by (clash_free DESC, added_length_m ASC, added_elbows ASC).
    """
    req = pipe_radius_m + min_clearance_m
    direct_len = math.dist(start, end)
    direct_clr = _polyline_min_clearance((start, end), obstacles, pipe_radius_m)

    if direct_clr >= min_clearance_m:
        return [
            RerouteCandidate(
                strategy="direct_unobstructed",
                waypoints=(start, end),
                min_clearance_m=direct_clr,
                total_length_m=direct_len,
                added_length_m=0.0,
                added_elbows=0,
                clash_free=True,
            )
        ]

    hits = _find_blocking_boxes(start, end, obstacles, min_clearance_m, pipe_radius_m=pipe_radius_m)
    # Bounding union of colliding obstacles
    u_min = (
        min(b.min_pt[0] for b in hits),
        min(b.min_pt[1] for b in hits),
        min(b.min_pt[2] for b in hits),
    )
    u_max = (
        max(b.max_pt[0] for b in hits),
        max(b.max_pt[1] for b in hits),
        max(b.max_pt[2] for b in hits),
    )
    pad = req + 0.05  # 50 mm construction buffer beyond required clearance

    dx, dy = abs(end[0] - start[0]), abs(end[1] - start[1])
    x_first = dx >= dy

    # Entry/exit standoff planes along primary travel axis
    candidates_raw: list[tuple[str, tuple[Point3D, ...]]] = []

    def _make_z_detour(z_target: float, label: str) -> None:
        if not (z_floor_m + pipe_radius_m <= z_target <= z_ceiling_m - pipe_radius_m):
            return
        if x_first:
            x1 = min(start[0], u_min[0] - pad) if start[0] <= end[0] else max(start[0], u_max[0] + pad)
            x2 = max(end[0], u_max[0] + pad) if start[0] <= end[0] else min(end[0], u_min[0] - pad)
            # Clamp standoff inside segment span when endpoints already clear box
            lo_x, hi_x = min(start[0], end[0]), max(start[0], end[0])
            x_enter = max(lo_x, min(hi_x, u_min[0] - pad if start[0] <= end[0] else u_max[0] + pad))
            x_exit = max(lo_x, min(hi_x, u_max[0] + pad if start[0] <= end[0] else u_min[0] - pad))
            pts = (
                start,
                (x_enter, start[1], start[2]),
                (x_enter, start[1], z_target),
                (x_exit, end[1], z_target),
                (x_exit, end[1], end[2]),
                end,
            )
            _ = (x1, x2)
        else:
            lo_y, hi_y = min(start[1], end[1]), max(start[1], end[1])
            y_enter = max(lo_y, min(hi_y, u_min[1] - pad if start[1] <= end[1] else u_max[1] + pad))
            y_exit = max(lo_y, min(hi_y, u_max[1] + pad if start[1] <= end[1] else u_min[1] - pad))
            pts = (
                start,
                (start[0], y_enter, start[2]),
                (start[0], y_enter, z_target),
                (end[0], y_exit, z_target),
                (end[0], y_exit, end[2]),
                end,
            )
        candidates_raw.append((label, _dedup_pts(pts)))

    _make_z_detour(u_min[2] - pad, "z_drop_under")
    _make_z_detour(u_max[2] + pad, "z_rise_over")

    # Lateral XY detours at constant elevation
    if x_first:
        lo_x, hi_x = min(start[0], end[0]), max(start[0], end[0])
        x_enter = max(lo_x, min(hi_x, u_min[0] - pad if start[0] <= end[0] else u_max[0] + pad))
        x_exit = max(lo_x, min(hi_x, u_max[0] + pad if start[0] <= end[0] else u_min[0] - pad))
        for y_tgt, lbl in ((u_min[1] - pad, "xy_offset_neg_y"), (u_max[1] + pad, "xy_offset_pos_y")):
            pts = _dedup_pts(
                (
                    start,
                    (x_enter, start[1], start[2]),
                    (x_enter, y_tgt, start[2]),
                    (x_exit, y_tgt, end[2]),
                    (x_exit, end[1], end[2]),
                    end,
                )
            )
            candidates_raw.append((lbl, pts))
    else:
        lo_y, hi_y = min(start[1], end[1]), max(start[1], end[1])
        y_enter = max(lo_y, min(hi_y, u_min[1] - pad if start[1] <= end[1] else u_max[1] + pad))
        y_exit = max(lo_y, min(hi_y, u_max[1] + pad if start[1] <= end[1] else u_min[1] - pad))
        for x_tgt, lbl in ((u_min[0] - pad, "xy_offset_neg_x"), (u_max[0] + pad, "xy_offset_pos_x")):
            pts = _dedup_pts(
                (
                    start,
                    (start[0], y_enter, start[2]),
                    (x_tgt, y_enter, start[2]),
                    (x_tgt, y_exit, end[2]),
                    (end[0], y_exit, end[2]),
                    end,
                )
            )
            candidates_raw.append((lbl, pts))

    verified: list[RerouteCandidate] = []
    for label, pts in candidates_raw:
        clr = _polyline_min_clearance(pts, obstacles, pipe_radius_m)
        tlen = _polyline_length(pts)
        verified.append(
            RerouteCandidate(
                strategy=label,
                waypoints=pts,
                min_clearance_m=clr,
                total_length_m=tlen,
                added_length_m=max(0.0, tlen - direct_len),
                added_elbows=max(0, len(pts) - 2),
                clash_free=clr >= min_clearance_m - 1e-9,
            )
        )

    verified.sort(key=lambda c: (not c.clash_free, c.added_length_m, c.added_elbows))
    return verified


def _dedup_pts(pts: Sequence[Point3D], tol: float = 1e-6) -> tuple[Point3D, ...]:
    out: list[Point3D] = []
    for p in pts:
        if not out or math.dist(out[-1], p) > tol:
            out.append(p)
    return tuple(out)
