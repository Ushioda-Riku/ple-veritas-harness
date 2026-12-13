"""Iteration 2 Exact 3D/2D Computational Geometry:
1. Analytical closed-form 3D segment-to-AABB signed distance (zero thin-beam blind spots)
2. Exact 15-axis 3D OBB-to-OBB SAT + 6-DOF box-QP signed clearance
3. Exact 2D DXF-to-Shapely polygon extractor ($INSUNITS, virtual_entities, OCS->WCS, polygonize)
4. IFC4 IfcLocalPlacement chain & world AABB verification (graceful fallback if ifcopenshell absent)
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import ezdxf
import numpy as np
from ezdxf import path as ezpath
from scipy.optimize import lsq_linear
from shapely.geometry import LineString, Polygon
from shapely.ops import polygonize
from shapely.validation import make_valid

try:
    import ifcopenshell
    import ifcopenshell.geom as ifc_geom
    import ifcopenshell.util.placement as ifc_placement
    import ifcopenshell.util.unit as ifc_unit
    _HAS_IFC = True
except ImportError:
    _HAS_IFC = False


@dataclass(frozen=True)
class SegmentAABBResult:
    distance: float
    signed_clearance: float
    t_opt: float
    point_seg: np.ndarray
    point_aabb: np.ndarray


def segment_aabb_distance(
    p0: np.ndarray,
    p1: np.ndarray,
    bmin: np.ndarray,
    bmax: np.ndarray,
    radius: float = 0.0,
) -> SegmentAABBResult:
    """Exact closed-form 3D segment (or capsule) to AABB signed distance."""
    p0 = np.asarray(p0, dtype=np.float64)
    p1 = np.asarray(p1, dtype=np.float64)
    bmin = np.asarray(bmin, dtype=np.float64)
    bmax = np.asarray(bmax, dtype=np.float64)
    d = p1 - p0

    ts = [0.0, 1.0]
    for k in range(3):
        if abs(d[k]) > 1e-15:
            for bound in (bmin[k], bmax[k]):
                t_cross = (bound - p0[k]) / d[k]
                if 0.0 < t_cross < 1.0:
                    ts.append(float(t_cross))
    ts_arr = np.unique(np.asarray(ts, dtype=np.float64))

    best_d2 = np.inf
    best_t = 0.0
    intersecting = False

    if len(ts_arr) == 1:
        q = np.clip(p0, bmin, bmax)
        dist = float(np.linalg.norm(p0 - q))
        intersecting = dist == 0.0
        best_d2, best_t = dist * dist, 0.0
    else:
        for r in range(len(ts_arr) - 1):
            ta, tb = ts_arr[r], ts_arr[r + 1]
            t_mid = 0.5 * (ta + tb)
            p_mid = p0 + t_mid * d
            low = p_mid < bmin
            high = p_mid > bmax
            active = low | high
            if not np.any(active):
                intersecting = True
                best_d2, best_t = 0.0, float(t_mid)
                break
            c = np.where(low, bmin, bmax)
            A = float(np.dot(d[active], d[active]))
            B = float(np.dot(d[active], p0[active] - c[active]))
            t_opt = float(np.clip(-B / A, ta, tb)) if A > 1e-30 else ta
            p_opt = p0 + t_opt * d
            q_opt = np.clip(p_opt, bmin, bmax)
            diff = p_opt - q_opt
            d2 = float(np.dot(diff, diff))
            if d2 < best_d2:
                best_d2, best_t = d2, t_opt

    p_best = p0 + best_t * d
    q_best = np.clip(p_best, bmin, bmax)
    dist = 0.0 if intersecting else float(np.sqrt(max(0.0, best_d2)))

    if intersecting:
        t_enter, t_exit = 0.0, 1.0
        for k in range(3):
            if abs(d[k]) > 1e-15:
                t1, t2 = (bmin[k] - p0[k]) / d[k], (bmax[k] - p0[k]) / d[k]
                t_enter = max(t_enter, min(t1, t2))
                t_exit = min(t_exit, max(t1, t2))
        t_mid_in = 0.5 * (t_enter + t_exit)
        p_in = p0 + t_mid_in * d
        depth = float(np.min(np.minimum(p_in - bmin, bmax - p_in)))
        signed_clearance = -(radius + max(0.0, depth))
        return SegmentAABBResult(0.0, signed_clearance, float(t_mid_in), p_in, p_in.copy())

    return SegmentAABBResult(dist, dist - radius, best_t, p_best, q_best)


@dataclass(frozen=True)
class OBB:
    center: np.ndarray
    axes: np.ndarray
    half_extents: np.ndarray

    def to_aabb(self) -> tuple[np.ndarray, np.ndarray]:
        ext = np.abs(self.axes) @ self.half_extents
        return self.center - ext, self.center + ext


@dataclass(frozen=True)
class OBBCollisionResult:
    colliding: bool
    signed_distance: float
    sat_lower_bound: float
    mtv_axis: np.ndarray
    closest_a: np.ndarray | None
    closest_b: np.ndarray | None


def obb_obb_sat_clearance(
    a: OBB,
    b: OBB,
    clearance_req: float = 0.0,
    exact_when_beyond_req: bool = False,
) -> OBBCollisionResult:
    """Exact 15-axis SAT collision + exact Euclidean clearance via 6-DOF box QP."""
    R_a, e_a = np.asarray(a.axes, float), np.asarray(a.half_extents, float)
    R_b, e_b = np.asarray(b.axes, float), np.asarray(b.half_extents, float)
    t_vec = np.asarray(b.center, float) - np.asarray(a.center, float)

    cand = [R_a[:, 0], R_a[:, 1], R_a[:, 2], R_b[:, 0], R_b[:, 1], R_b[:, 2]]
    for i in range(3):
        for j in range(3):
            cross = np.cross(R_a[:, i], R_b[:, j])
            nrm = float(np.linalg.norm(cross))
            if nrm > 1e-9:
                cand.append(cross / nrm)
    A = np.vstack(cand)

    sep = np.abs(A @ t_vec) - (np.abs(A @ R_a) @ e_a + np.abs(A @ R_b) @ e_b)
    idx = int(np.argmax(sep))
    max_sep = float(sep[idx])
    axis = A[idx] if float(np.dot(A[idx], t_vec)) >= 0.0 else -A[idx]

    if max_sep <= 0.0:
        return OBBCollisionResult(True, max_sep, max_sep, axis, None, None)

    if not exact_when_beyond_req and max_sep >= clearance_req:
        return OBBCollisionResult(False, max_sep, max_sep, axis, None, None)

    M = np.hstack([R_a, -R_b])
    lb = np.concatenate([-e_a, -e_b])
    ub = np.concatenate([e_a, e_b])
    res = lsq_linear(M, t_vec, bounds=(lb, ub), tol=1e-12)
    p_a = a.center + R_a @ res.x[:3]
    p_b = b.center + R_b @ res.x[3:]
    diff = p_b - p_a
    dist = float(np.linalg.norm(diff))
    normal = diff / dist if dist > 1e-15 else axis
    return OBBCollisionResult(False, dist, max_sep, normal, p_a, p_b)


_INSUNITS_TO_M: dict[int, float] = {
    0: 1.0, 1: 0.0254, 2: 0.3048, 4: 0.001, 5: 0.01, 6: 1.0, 7: 1000.0, 10: 0.9144,
}


def _iter_expanded_entities(entities: Iterable) -> Iterable:
    for ent in entities:
        if ent.dxftype() == "INSERT":
            yield from _iter_expanded_entities(ent.virtual_entities())
        else:
            yield ent


def extract_dxf_polygons(
    dxf_path: str | Path,
    layers: set[str] | None = None,
    chord_tol_m: float = 0.002,
    fallback_unit_scale: float = 1.0,
) -> tuple[dict[str, list[Polygon]], dict[str, Any]]:
    """Extract valid SI-meter 2D Shapely polygons grouped by DXF layer."""
    doc = ezdxf.readfile(str(dxf_path))
    insunits = int(doc.header.get("$INSUNITS", 0))
    scale = _INSUNITS_TO_M.get(insunits, fallback_unit_scale)
    if insunits == 0:
        scale = fallback_unit_scale
    chord_native = max(chord_tol_m / scale, 1e-6)

    polys_by_layer: dict[str, list[Polygon]] = defaultdict(list)
    open_lines_by_layer: dict[str, list[LineString]] = defaultdict(list)
    skipped: list[str] = []

    for ent in _iter_expanded_entities(doc.modelspace()):
        layer = ent.dxf.get("layer", "0")
        if layers is not None and layer not in layers:
            continue
        dxftype = ent.dxftype()
        if dxftype in {"TEXT", "MTEXT", "DIMENSION", "LEADER", "POINT", "VIEWPORT"}:
            continue
        try:
            paths = list(ezpath.from_hatch(ent)) if dxftype == "HATCH" else [ezpath.make_path(ent)]
        except Exception:
            skipped.append(dxftype)
            continue

        for p in paths:
            pts = [(v.x * scale, v.y * scale) for v in p.flattening(distance=chord_native)]
            if len(pts) < 2:
                continue
            is_closed = (
                dxftype in {"CIRCLE", "ELLIPSE", "HATCH", "SOLID", "TRACE"}
                or (dxftype in {"LWPOLYLINE", "POLYLINE"} and bool(getattr(ent, "closed", False)))
                or (len(pts) >= 4 and np.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) <= chord_tol_m)
            )
            if is_closed and len(pts) >= 3:
                poly = make_valid(Polygon(pts))
                if poly.geom_type == "Polygon" and poly.area > 1e-10:
                    polys_by_layer[layer].append(poly)
                elif poly.geom_type == "MultiPolygon":
                    polys_by_layer[layer].extend(g for g in poly.geoms if g.area > 1e-10)
            else:
                open_lines_by_layer[layer].append(LineString(pts))

    for layer, lines in open_lines_by_layer.items():
        if lines:
            for poly in polygonize(lines):
                if poly.area > 1e-10:
                    polys_by_layer[layer].append(poly)

    meta = {
        "insunits": insunits,
        "unit_scale_to_m": scale,
        "unitless_warning": insunits == 0,
        "skipped_entity_types": sorted(set(skipped)),
    }
    return dict(polys_by_layer), meta


@dataclass(frozen=True)
class IFCElementBBox:
    global_id: str
    ifc_class: str
    name: str
    placement_matrix: np.ndarray
    aabb_min: np.ndarray
    aabb_max: np.ndarray
    placement_chain_depth: int
    placement_origin_drift_m: float


def _axis2placement3d_to_matrix(rel_placement: Any, unit_scale: float) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    if rel_placement is None:
        return T
    loc = np.array(rel_placement.Location.Coordinates, dtype=np.float64)
    if loc.size == 2:
        loc = np.array([loc[0], loc[1], 0.0], dtype=np.float64)
    T[:3, 3] = loc * unit_scale
    z = np.array(rel_placement.Axis.DirectionRatios, dtype=np.float64) if getattr(rel_placement, "Axis", None) else np.array([0.0, 0.0, 1.0])
    z /= np.linalg.norm(z)
    ref = np.array(rel_placement.RefDirection.DirectionRatios, dtype=np.float64) if getattr(rel_placement, "RefDirection", None) else np.array([1.0, 0.0, 0.0])
    x = ref - np.dot(ref, z) * z
    x_norm = np.linalg.norm(x)
    x = x / x_norm if x_norm > 1e-12 else np.array([1.0, 0.0, 0.0])
    y = np.cross(z, x)
    T[:3, 0], T[:3, 1], T[:3, 2] = x, y, z
    return T


def compose_ifc_placement_chain(obj_placement: Any, unit_scale: float) -> tuple[np.ndarray, int]:
    chain: list[np.ndarray] = []
    cur = obj_placement
    visited: set[int] = set()
    while cur is not None:
        eid = cur.id()
        if eid in visited:
            raise ValueError(f"Cyclic IfcLocalPlacement detected at #{eid}")
        visited.add(eid)
        chain.append(_axis2placement3d_to_matrix(cur.RelativePlacement, unit_scale))
        cur = cur.PlacementRelTo
    T = np.eye(4, dtype=np.float64)
    for local_T in reversed(chain):
        T = T @ local_T
    return T, len(chain)


def verify_ifc4_placements_and_bboxes(
    ifc_path: str | Path,
    ifc_classes: tuple[str, ...] = ("IfcBeam", "IfcColumn", "IfcPipeSegment", "IfcDuctSegment", "IfcWall", "IfcSlab"),
    max_origin_drift_m: float = 50.0,
) -> dict[str, Any]:
    if not _HAS_IFC:
        return {
            "available": False,
            "error": "ifcopenshell not installed in this container.",
            "elements": [],
            "residuals": [],
        }
    model = ifcopenshell.open(str(ifc_path))
    unit_scale = float(ifc_unit.calculate_unit_scale(model))
    map_convs = model.by_type("IfcMapConversion") if model.schema.startswith("IFC4") else []
    settings = ifc_geom.settings()
    settings.set(settings.USE_WORLD_COORDS, True)
    elements: list[IFCElementBBox] = []
    residuals: list[dict[str, Any]] = []

    for cls in ifc_classes:
        for prod in model.by_type(cls):
            if prod.ObjectPlacement is None or prod.Representation is None:
                continue
            T_chain, depth = compose_ifc_placement_chain(prod.ObjectPlacement, unit_scale)
            T_ref = np.asarray(ifc_placement.get_local_placement(prod.ObjectPlacement), dtype=np.float64)
            T_ref[:3, 3] *= unit_scale
            chain_err = float(np.max(np.abs(T_chain - T_ref)))
            shape = ifc_geom.create_shape(settings, prod)
            verts = np.asarray(shape.geometry.verts, dtype=np.float64).reshape(-1, 3)
            if verts.size == 0:
                continue
            bmin, bmax = verts.min(axis=0), verts.max(axis=0)
            origin = T_chain[:3, 3]
            drift = float(np.linalg.norm(origin - np.clip(origin, bmin, bmax)))
            elements.append(IFCElementBBox(
                global_id=prod.GlobalId, ifc_class=prod.is_a(), name=prod.Name or "",
                placement_matrix=T_chain, aabb_min=bmin, aabb_max=bmax,
                placement_chain_depth=depth, placement_origin_drift_m=drift,
            ))
            if chain_err > 1e-6:
                residuals.append({"check_id": f"ifc_placement_chain:{prod.GlobalId}", "raw_residual": chain_err - 1e-6})
            if drift > max_origin_drift_m:
                residuals.append({"check_id": f"ifc_origin_drift:{prod.GlobalId}", "raw_residual": drift - max_origin_drift_m})

    return {
        "available": True,
        "schema": model.schema,
        "unit_scale_to_m": unit_scale,
        "has_map_conversion": len(map_convs) > 0,
        "elements": elements,
        "residuals": residuals,
    }
