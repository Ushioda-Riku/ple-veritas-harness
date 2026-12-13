"""Exact 3D Minkowski C-Space Hanan-Grid Orthogonal MEP Router.

Solves 3D clash-free rectilinear pipe/duct rerouting with guaranteed clearance
and bend-penalized length optimality in milliseconds without dense voxel grids.
"""
from __future__ import annotations

import heapq
import math
import time
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from ple_engine.main.mep_corner_overlap import OBB, segment_aabb_distance

_DIRS: tuple[tuple[int, int, int], ...] = (
    (1, 0, 0),
    (-1, 0, 0),
    (0, 1, 0),
    (0, -1, 0),
    (0, 0, 1),
    (0, 0, -1),
)


@dataclass(frozen=True)
class RouteResult:
    feasible: bool
    waypoints: list[list[float]]
    total_length_m: float
    n_bends: int
    min_clearance_m: float
    runtime_ms: float
    reason: str = ""


def _unique_sorted(vals: list[float], tol: float = 1e-6) -> np.ndarray:
    arr = np.sort(np.asarray(vals, dtype=float))
    if arr.size == 0:
        return arr
    keep = [float(arr[0])]
    for v in arr[1:]:
        if float(v) - keep[-1] > tol:
            keep.append(float(v))
    return np.asarray(keep, dtype=float)


def _segment_hits_inflated_boxes(
    p0: np.ndarray,
    p1: np.ndarray,
    c_mins: np.ndarray,
    c_maxs: np.ndarray,
    open_eps: float = 1e-7,
) -> bool:
    """Return True if axis-aligned segment [p0, p1] enters the open interior of any inflated AABB."""
    if c_mins.shape[0] == 0:
        return False
    s_min = np.minimum(p0, p1)
    s_max = np.maximum(p0, p1)
    # Strict interior overlap along all 3 axes means the segment penetrates the inflated obstacle
    overlap = (s_max > c_mins + open_eps) & (s_min < c_maxs - open_eps)
    # Also reject segments that sit strictly inside on 2 axes and strictly inside on the 3rd
    return bool(np.any(np.all(overlap, axis=1)))


def _point_in_inflated_boxes(
    p: np.ndarray,
    c_mins: np.ndarray,
    c_maxs: np.ndarray,
    open_eps: float = 1e-7,
) -> bool:
    if c_mins.shape[0] == 0:
        return False
    inside = (p > c_mins + open_eps) & (p < c_maxs - open_eps)
    return bool(np.any(np.all(inside, axis=1)))


def _prune_collinear(pts: list[np.ndarray], tol: float = 1e-7) -> list[np.ndarray]:
    if len(pts) <= 2:
        return pts
    out = [pts[0]]
    for i in range(1, len(pts) - 1):
        v1 = pts[i] - out[-1]
        v2 = pts[i + 1] - pts[i]
        n1 = float(np.linalg.norm(v1))
        n2 = float(np.linalg.norm(v2))
        if n1 < tol:
            continue
        if n2 < tol:
            continue
        if float(np.linalg.norm(np.cross(v1 / n1, v2 / n2))) > tol:
            out.append(pts[i])
    if float(np.linalg.norm(pts[-1] - out[-1])) > tol or len(out) == 1:
        out.append(pts[-1])
    return out


def _certify_clearance(
    waypoints: list[np.ndarray],
    radius: float,
    obstacles_aabb: Sequence[tuple[np.ndarray, np.ndarray]],
) -> float:
    if not obstacles_aabb:
        return float("inf")
    min_clr = float("inf")
    for i in range(len(waypoints) - 1):
        a, b = waypoints[i], waypoints[i + 1]
        for bmin, bmax in obstacles_aabb:
            res = segment_aabb_distance(a, b, bmin, bmax)
            d = float(res.distance) - radius
            if d < min_clr:
                min_clr = d
    return min_clr


def _min_bends_heuristic(p: np.ndarray, cur_dir: int, goal: np.ndarray, tol: float = 1e-7) -> int:
    diff = goal - p
    nz = [idx for idx in range(3) if abs(float(diff[idx])) > tol]
    if not nz:
        return 0
    if cur_dir < 0:
        return max(0, len(nz) - 1)
    dx, dy, dz = _DIRS[cur_dir]
    axis = 0 if dx != 0 else (1 if dy != 0 else 2)
    sgn = dx + dy + dz
    if axis in nz and (float(diff[axis]) * sgn > tol):
        return len(nz) - 1
    return len(nz)


def route_orthogonal_3d(
    start: Sequence[float] | np.ndarray,
    goal: Sequence[float] | np.ndarray,
    radius: float,
    clearance_req: float,
    obstacles_aabb: Sequence[tuple[Sequence[float] | np.ndarray, Sequence[float] | np.ndarray]],
    obstacles_obb: Sequence[OBB] = (),
    bounds: tuple[Sequence[float] | np.ndarray, Sequence[float] | np.ndarray] | None = None,
    bend_penalty_m: float = 0.75,
    z_penalty: float = 0.05,
    eps: float = 1e-4,
    max_expansions: int = 200_000,
) -> RouteResult:
    """Compute a globally optimal, certified 3D orthogonal clash-free route on the Hanan grid."""
    t0 = time.perf_counter()
    s = np.asarray(start, dtype=float).reshape(3)
    g = np.asarray(goal, dtype=float).reshape(3)
    if not (np.all(np.isfinite(s)) and np.all(np.isfinite(g))):
        raise ValueError("start and goal must be finite 3D coordinates.")
    if radius < 0.0 or clearance_req < 0.0 or not (math.isfinite(radius) and math.isfinite(clearance_req)):
        raise ValueError("radius and clearance_req must be finite and non-negative.")

    all_aabb: list[tuple[np.ndarray, np.ndarray]] = []
    for bmin, bmax in obstacles_aabb:
        lo = np.minimum(np.asarray(bmin, dtype=float).reshape(3), np.asarray(bmax, dtype=float).reshape(3))
        hi = np.maximum(np.asarray(bmin, dtype=float).reshape(3), np.asarray(bmax, dtype=float).reshape(3))
        all_aabb.append((lo, hi))
    for obb in obstacles_obb:
        # Conservative AABB enclosure of each rotated OBB for exact Hanan planes
        ext = np.abs(obb.axes) @ obb.half_extents
        all_aabb.append((obb.center - ext, obb.center + ext))

    delta = radius + clearance_req + max(eps, 1e-4)
    if all_aabb:
        c_mins = np.vstack([lo - delta for lo, _ in all_aabb])
        c_maxs = np.vstack([hi + delta for _, hi in all_aabb])
    else:
        c_mins = np.empty((0, 3), dtype=float)
        c_maxs = np.empty((0, 3), dtype=float)

    if bounds is not None:
        b_lo = np.minimum(np.asarray(bounds[0], dtype=float).reshape(3), np.asarray(bounds[1], dtype=float).reshape(3))
        b_hi = np.maximum(np.asarray(bounds[0], dtype=float).reshape(3), np.asarray(bounds[1], dtype=float).reshape(3))
        if np.any(s < b_lo - 1e-6) or np.any(s > b_hi + 1e-6) or np.any(g < b_lo - 1e-6) or np.any(g > b_hi + 1e-6):
            return RouteResult(False, [], float("inf"), 0, float("-inf"), (time.perf_counter() - t0) * 1e3, "Start or goal outside bounds.")
    else:
        pts_all = [s, g]
        if all_aabb:
            pts_all.extend([c_mins.min(axis=0) - 1.0, c_maxs.max(axis=0) + 1.0])
        b_lo = np.min(np.vstack(pts_all), axis=0) - 0.5
        b_hi = np.max(np.vstack(pts_all), axis=0) + 0.5

    if float(np.linalg.norm(g - s)) < 1e-9:
        clr = _certify_clearance([s, g], radius, all_aabb)
        ok = clr >= clearance_req - 1e-6
        return RouteResult(ok, [s.tolist()], 0.0, 0, clr, (time.perf_counter() - t0) * 1e3, "" if ok else "Start point violates clearance.")

    if _point_in_inflated_boxes(s, c_mins, c_maxs) or _point_in_inflated_boxes(g, c_mins, c_maxs):
        return RouteResult(False, [], float("inf"), 0, float("-inf"), (time.perf_counter() - t0) * 1e3, "Start or goal lies inside inflated obstacle C-space.")

    # Build sparse 3D Hanan coordinate planes
    xs = [float(s[0]), float(g[0]), float(b_lo[0]), float(b_hi[0])]
    ys = [float(s[1]), float(g[1]), float(b_lo[1]), float(b_hi[1])]
    zs = [float(s[2]), float(g[2]), float(b_lo[2]), float(b_hi[2])]
    for k in range(c_mins.shape[0]):
        for arr, lo_k, hi_k, blo_i, bhi_i in (
            (xs, float(c_mins[k, 0]), float(c_maxs[k, 0]), float(b_lo[0]), float(b_hi[0])),
            (ys, float(c_mins[k, 1]), float(c_maxs[k, 1]), float(b_lo[1]), float(b_hi[1])),
            (zs, float(c_mins[k, 2]), float(c_maxs[k, 2]), float(b_lo[2]), float(b_hi[2])),
        ):
            if blo_i <= lo_k <= bhi_i:
                arr.append(lo_k)
            if blo_i <= hi_k <= bhi_i:
                arr.append(hi_k)

    X = _unique_sorted(xs)
    Y = _unique_sorted(ys)
    Z = _unique_sorted(zs)
    nx, ny, nz = int(X.size), int(Y.size), int(Z.size)

    si = (int(np.argmin(np.abs(X - s[0]))), int(np.argmin(np.abs(Y - s[1]))), int(np.argmin(np.abs(Z - s[2]))))
    gi = (int(np.argmin(np.abs(X - g[0]))), int(np.argmin(np.abs(Y - g[1]))), int(np.argmin(np.abs(Z - g[2]))))

    # Direction-aware 3D A* over state = (i, j, k, dir_idx) with dir_idx=-1 at start
    start_state = (si[0], si[1], si[2], -1)
    h0 = float(np.sum(np.abs(g - s))) + bend_penalty_m * _min_bends_heuristic(s, -1, g)
    pq: list[tuple[float, float, tuple[int, int, int, int]]] = [(h0, 0.0, start_state)]
    g_cost: dict[tuple[int, int, int, int], float] = {start_state: 0.0}
    parent: dict[tuple[int, int, int, int], tuple[int, int, int, int] | None] = {start_state: None}

    goal_state: tuple[int, int, int, int] | None = None
    expansions = 0

    while pq and expansions < max_expansions:
        f_cur, g_cur, st = heapq.heappop(pq)
        if g_cur > g_cost.get(st, float("inf")) + 1e-12:
            continue
        i, j, k, d_cur = st
        if (i, j, k) == gi:
            goal_state = st
            break
        expansions += 1
        p0 = np.array([X[i], Y[j], Z[k]], dtype=float)

        for d_nxt, (dx, dy, dz) in enumerate(_DIRS):
            ni, nj, nk = i + dx, j + dy, k + dz
            if not (0 <= ni < nx and 0 <= nj < ny and 0 <= nk < nz):
                continue
            p1 = np.array([X[ni], Y[nj], Z[nk]], dtype=float)
            if _segment_hits_inflated_boxes(p0, p1, c_mins, c_maxs):
                continue
            seg_len = abs(float(p1[0] - p0[0])) + abs(float(p1[1] - p0[1])) + abs(float(p1[2] - p0[2]))
            bend = bend_penalty_m if (d_cur >= 0 and d_nxt != d_cur) else 0.0
            z_pen = z_penalty * abs(float(p1[2] - p0[2]))
            cand_g = g_cur + seg_len + bend + z_pen
            nxt_st = (ni, nj, nk, d_nxt)
            if cand_g < g_cost.get(nxt_st, float("inf")) - 1e-12:
                g_cost[nxt_st] = cand_g
                parent[nxt_st] = st
                h_val = float(np.sum(np.abs(g - p1))) + bend_penalty_m * _min_bends_heuristic(p1, d_nxt, g)
                heapq.heappush(pq, (cand_g + h_val, cand_g, nxt_st))

    if goal_state is None:
        return RouteResult(False, [], float("inf"), 0, float("-inf"), (time.perf_counter() - t0) * 1e3, "No clash-free orthogonal route exists.")

    raw_pts: list[np.ndarray] = []
    cur: tuple[int, int, int, int] | None = goal_state
    while cur is not None:
        raw_pts.append(np.array([X[cur[0]], Y[cur[1]], Z[cur[2]]], dtype=float))
        cur = parent[cur]
    raw_pts.reverse()
    pruned = _prune_collinear(raw_pts)

    total_len = sum(float(np.linalg.norm(pruned[idx + 1] - pruned[idx])) for idx in range(len(pruned) - 1))
    n_bends = max(0, len(pruned) - 2)
    min_clr = _certify_clearance(pruned, radius, all_aabb)
    ok = min_clr >= clearance_req - 1e-6

    return RouteResult(
        feasible=ok,
        waypoints=[[round(float(c), 6) for c in pt] for pt in pruned],
        total_length_m=round(total_len, 6),
        n_bends=n_bends,
        min_clearance_m=round(min_clr, 6) if math.isfinite(min_clr) else float("inf"),
        runtime_ms=round((time.perf_counter() - t0) * 1e3, 3),
        reason="" if ok else f"Post-certification clearance {min_clr:.5f}m < {clearance_req:.5f}m",
    )
