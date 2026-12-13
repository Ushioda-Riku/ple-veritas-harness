"""Exact isometric capsule-vs-OBB distance, same-service MEP corner trim, and shallow IFC overlap."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal
import numpy as np


@dataclass(frozen=True)
class OBB:
    center: np.ndarray
    axes: np.ndarray        # 3x3 orthonormal columns [u, v, w]
    half_extents: np.ndarray  # [hx, hy, hz] >= 0


@dataclass(frozen=True)
class Capsule:
    p0: np.ndarray
    p1: np.ndarray
    radius: float


@dataclass(frozen=True)
class SegmentAABBResult:
    distance: float
    signed_clearance: float
    t_opt: float
    point_seg: np.ndarray
    point_aabb: np.ndarray


@dataclass(frozen=True)
class OBBOBBResult:
    signed_distance: float
    passed: bool


@dataclass(frozen=True)
class CapsuleOBBResult:
    distance: float
    signed_clearance: float
    t_opt: float
    point_capsule: np.ndarray
    point_obb: np.ndarray


@dataclass(frozen=True)
class CornerTrimResult:
    trimmed: bool
    trimmed_end: Literal["start", "end"]
    new_p0: np.ndarray
    new_p1: np.ndarray
    trim_distance_m: float
    resulting_gap_m: float
    within_joint_tolerance: bool
    remaining_length_m: float


@dataclass(frozen=True)
class ShallowOverlapResult:
    passed: bool
    status: Literal["clear", "touching_disallowed", "shallow_overlap"]
    signed_distance_m: float
    overlap_mm: float
    tol_mm: float
    raw_residual_m: float


def segment_aabb_distance(
    p0: np.ndarray,
    p1: np.ndarray,
    bmin: np.ndarray,
    bmax: np.ndarray,
    radius: float = 0.0,
) -> SegmentAABBResult:
    """Exact 3D segment-to-AABB Euclidean distance via convex piecewise-quadratic minimization."""
    p0 = np.asarray(p0, dtype=np.float64)
    p1 = np.asarray(p1, dtype=np.float64)
    bmin = np.asarray(bmin, dtype=np.float64)
    bmax = np.asarray(bmax, dtype=np.float64)
    d = p1 - p0

    # Breakpoints where each coordinate enters/exits [bmin[k], bmax[k]]
    ts = {0.0, 1.0}
    for k in range(3):
        if abs(d[k]) > 1e-15:
            for bound in (bmin[k], bmax[k]):
                t = (bound - p0[k]) / d[k]
                if 0.0 < t < 1.0:
                    ts.add(float(t))
    knots = sorted(ts)

    best_d2 = float("inf")
    best_t = 0.0
    best_ps = p0.copy()
    best_pb = np.clip(p0, bmin, bmax)

    def _eval(t_val: float) -> None:
        nonlocal best_d2, best_t, best_ps, best_pb
        ps = p0 + t_val * d
        pb = np.clip(ps, bmin, bmax)
        diff = ps - pb
        d2 = float(diff @ diff)
        if d2 < best_d2:
            best_d2, best_t, best_ps, best_pb = d2, t_val, ps, pb

    for t in knots:
        _eval(t)

    # On each open interval (knots[i], knots[i+1]), active clamped faces are constant -> exact quadratic min
    for i in range(len(knots) - 1):
        t_a, t_b = knots[i], knots[i + 1]
        t_mid = 0.5 * (t_a + t_b)
        p_mid = p0 + t_mid * d
        num = 0.0
        den = 0.0
        for k in range(3):
            if p_mid[k] < bmin[k]:
                num += (p0[k] - bmin[k]) * d[k]
                den += d[k] * d[k]
            elif p_mid[k] > bmax[k]:
                num += (p0[k] - bmax[k]) * d[k]
                den += d[k] * d[k]
        if den > 1e-18:
            t_star = max(t_a, min(t_b, -num / den))
            _eval(t_star)
        else:
            _eval(t_mid)

    dist = float(np.sqrt(max(0.0, best_d2)))
    return SegmentAABBResult(dist, dist - float(radius), best_t, best_ps, best_pb)


def obb_obb_sat_clearance(
    a: OBB,
    b: OBB,
    clearance_req: float = 0.0,
    exact_when_beyond_req: bool = True,
) -> OBBOBBResult:
    """15-axis Separating Axis Theorem signed separation/penetration between two 3D OBBs."""
    ca, Ra, ea = np.asarray(a.center, float), np.asarray(a.axes, float), np.asarray(a.half_extents, float)
    cb, Rb, eb = np.asarray(b.center, float), np.asarray(b.axes, float), np.asarray(b.half_extents, float)
    delta = cb - ca

    axes_list: list[np.ndarray] = [Ra[:, i] for i in range(3)] + [Rb[:, j] for j in range(3)]
    for i in range(3):
        for j in range(3):
            cr = np.cross(Ra[:, i], Rb[:, j])
            n = float(np.linalg.norm(cr))
            if n > 1e-12:
                axes_list.append(cr / n)

    max_sep = -float("inf")
    for ax in axes_list:
        proj_c = abs(float(delta @ ax))
        rad_a = sum(float(ea[i]) * abs(float(Ra[:, i] @ ax)) for i in range(3))
        rad_b = sum(float(eb[j]) * abs(float(Rb[:, j] @ ax)) for j in range(3))
        sep = proj_c - (rad_a + rad_b)
        if sep > max_sep:
            max_sep = sep

    return OBBOBBResult(signed_distance=float(max_sep), passed=(max_sep >= clearance_req))


def capsule_obb_distance(p0: np.ndarray, p1: np.ndarray, radius: float, obb: OBB) -> CapsuleOBBResult:
    """Exact O(1) 3D capsule-to-rotated-OBB distance via isometric frame reduction."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    c, R, e = np.asarray(obb.center, float), np.asarray(obb.axes, float), np.asarray(obb.half_extents, float)
    res: SegmentAABBResult = segment_aabb_distance(R.T @ (p0 - c), R.T @ (p1 - c), -e, e, radius=radius)
    return CapsuleOBBResult(
        res.distance, res.signed_clearance, res.t_opt, c + R @ res.point_seg, c + R @ res.point_aabb,
    )


def segment_segment_distance(p0: np.ndarray, p1: np.ndarray, q0: np.ndarray, q1: np.ndarray) -> float:
    """Exact analytical 3D segment-to-segment Euclidean distance."""
    u, v, w = p1 - p0, q1 - q0, p0 - q0
    a, b, c = float(u @ u), float(u @ v), float(v @ v)
    d, e = float(u @ w), float(v @ w)
    D = a * c - b * b
    sN, sD = (0.0, 1.0) if D < 1e-15 else (b * e - c * d, D)
    tN, tD = (e, c) if D < 1e-15 else (a * e - b * d, D)
    if sN < 0.0:
        sN, tN, tD = 0.0, e, c
    elif sN > sD:
        sN, tN, tD = sD, e + b, c
    if tN < 0.0:
        tN = 0.0
        sN, sD = (0.0, 1.0) if -d < 0.0 else ((1.0, 1.0) if -d > a else (-d, a))
    elif tN > tD:
        tN = tD
        sN, sD = (0.0, 1.0) if (-d + b) < 0.0 else ((1.0, 1.0) if (-d + b) > a else (-d + b, a))
    sc = 0.0 if abs(sN) < 1e-15 else sN / sD
    tc = 0.0 if abs(tN) < 1e-15 else tN / tD
    return float(np.linalg.norm(w + sc * u - tc * v))


def _ray_aabb_exit_s(origin: np.ndarray, direction: np.ndarray, bmin: np.ndarray, bmax: np.ndarray) -> float | None:
    t_enter, t_exit = -np.inf, np.inf
    for k in range(3):
        if abs(direction[k]) < 1e-15:
            if origin[k] < bmin[k] or origin[k] > bmax[k]:
                return None
        else:
            t1, t2 = (bmin[k] - origin[k]) / direction[k], (bmax[k] - origin[k]) / direction[k]
            t_enter, t_exit = max(t_enter, min(t1, t2)), min(t_exit, max(t1, t2))
            if t_enter > t_exit:
                return None
    return float(t_exit) if t_exit >= 0.0 else None


def trim_same_service_corner(
    primary: OBB | Capsule,
    secondary_p0: np.ndarray,
    secondary_p1: np.ndarray,
    secondary_radius: float = 0.0,
    flange_gap_m: float = 0.015,
    joint_tol_min_m: float = 0.002,
    joint_tol_max_m: float = 0.250,
    include_endcap_radius: bool = False,
) -> CornerTrimResult:
    """Trim secondary same-service tray/pipe run back by half_width + flange_gap_m (default 15 mm)."""
    p0, p1 = np.asarray(secondary_p0, float), np.asarray(secondary_p1, float)
    L = float(np.linalg.norm(p1 - p0))
    if L < 1e-9:
        raise ValueError("Secondary run has zero length.")

    if isinstance(primary, OBB):
        d0 = capsule_obb_distance(p0, p0, 0.0, primary).distance
        d1 = capsule_obb_distance(p1, p1, 0.0, primary).distance
    else:
        d0 = segment_segment_distance(p0, p0, primary.p0, primary.p1)
        d1 = segment_segment_distance(p1, p1, primary.p0, primary.p1)

    end: Literal["start", "end"] = "start" if d0 <= d1 else "end"
    p_end = p0 if end == "start" else p1
    u_away = (p1 - p0) / L if end == "start" else (p0 - p1) / L

    if isinstance(primary, OBB):
        c, R, e = np.asarray(primary.center, float), np.asarray(primary.axes, float), np.asarray(primary.half_extents, float)
        s_exit = _ray_aabb_exit_s(R.T @ (p_end - c), R.T @ u_away, -e, e)
    else:
        a0, a1 = np.asarray(primary.p0, float), np.asarray(primary.p1, float)
        ua = (a1 - a0) / max(float(np.linalg.norm(a1 - a0)), 1e-12)
        dp = p_end - a0
        w0 = dp - (dp @ ua) * ua
        du = u_away - (u_away @ ua) * ua
        A, B, C = float(du @ du), float(w0 @ du), float(w0 @ w0 - primary.radius ** 2)
        disc = B * B - A * C
        s_exit = float((-B + np.sqrt(max(0.0, disc))) / A) if (A > 1e-15 and disc >= 0.0) else None

    if s_exit is None:
        return CornerTrimResult(False, end, p0.copy(), p1.copy(), 0.0, d0 if end == "start" else d1, True, L)

    endcap = secondary_radius if include_endcap_radius else 0.0
    trim_dist = s_exit + endcap + flange_gap_m
    if trim_dist >= L - 1e-6:
        raise ValueError(f"Trim distance {trim_dist:.4f} m exceeds secondary run length {L:.4f} m.")

    new_p0 = p0 + trim_dist * u_away if end == "start" else p0.copy()
    new_p1 = p1 + trim_dist * u_away if end == "end" else p1.copy()
    rem_len = float(np.linalg.norm(new_p1 - new_p0))

    check_r = secondary_radius if include_endcap_radius else 0.0
    if isinstance(primary, OBB):
        gap = capsule_obb_distance(new_p0, new_p1, check_r, primary).signed_clearance
    else:
        gap = segment_segment_distance(new_p0, new_p1, primary.p0, primary.p1) - primary.radius - check_r

    in_tol = (joint_tol_min_m <= gap <= joint_tol_max_m)
    return CornerTrimResult(True, end, new_p0, new_p1, float(trim_dist), float(gap), in_tol, rem_len)


def check_shallow_overlap(
    geom_a: OBB | Capsule,
    geom_b: OBB | Capsule,
    tol_mm: float = 0.2,
    allow_touching: bool = False,
) -> ShallowOverlapResult:
    """Detect shallow > tol_mm overlaps (and touching when allow_touching=False)."""
    if isinstance(geom_a, OBB) and isinstance(geom_b, OBB):
        sd = obb_obb_sat_clearance(geom_a, geom_b, clearance_req=tol_mm * 1e-3, exact_when_beyond_req=True).signed_distance
    elif isinstance(geom_a, Capsule) and isinstance(geom_b, OBB):
        sd = capsule_obb_distance(geom_a.p0, geom_a.p1, geom_a.radius, geom_b).signed_clearance
    elif isinstance(geom_a, OBB) and isinstance(geom_b, Capsule):
        sd = capsule_obb_distance(geom_b.p0, geom_b.p1, geom_b.radius, geom_a).signed_clearance
    else:
        sd = segment_segment_distance(geom_a.p0, geom_a.p1, geom_b.p0, geom_b.p1) - (geom_a.radius + geom_b.radius)

    tol_m = tol_mm * 1e-3
    overlap_mm = max(0.0, -sd * 1000.0)
    if overlap_mm > tol_mm:
        return ShallowOverlapResult(False, "shallow_overlap", sd, overlap_mm, tol_mm, -sd - tol_m)
    if not allow_touching and sd <= 1e-9:
        return ShallowOverlapResult(False, "touching_disallowed", sd, overlap_mm, tol_mm, max(1e-9, -sd))
    return ShallowOverlapResult(True, "clear", sd, overlap_mm, tol_mm, -sd if not allow_touching else (-sd - tol_m))
