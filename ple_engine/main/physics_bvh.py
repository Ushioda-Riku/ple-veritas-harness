"""Layer 2B: Deterministic Physical Conservation & 3D BVH / 2D Spatial Verification Engine.

Expresses all multi-physics checks (mass/energy balance, Darcy-Weisbach hydraulics,
NEC ampacity/voltage drop, static equilibrium, 3D capsule/AABB clash & clearance,
2D setback containment) as a unified dimensionless residual vector r_i(x) <= 0.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any, Literal, Sequence

import numpy as np
from shapely.geometry import Polygon
from shapely.strtree import STRtree

G_ACCEL = 9.80665


@dataclasses.dataclass(frozen=True)
class ResidualItem:
    check_id: str
    domain: Literal["thermo", "hydraulic", "electrical", "structural", "civil", "geom2d", "geom3d"]
    raw_residual: float  # <= 0 means satisfied
    tol: float  # positive normalization scale
    signed_value: float
    limit: float
    unit: str
    entities: tuple[str, ...]
    hint: str

    @property
    def normalized(self) -> float:
        return self.raw_residual / max(self.tol, 1e-12)

    @property
    def passed(self) -> bool:
        return self.raw_residual <= 0.0


def aggregate_residuals(items: Sequence[ResidualItem]) -> dict[str, Any]:
    norm_vals = [it.normalized for it in items]
    worst = max(norm_vals) if norm_vals else 0.0
    v_inf = max(0.0, worst)
    failed = sorted([it for it in items if not it.passed], key=lambda x: -x.normalized)
    return {
        "feasible": v_inf == 0.0,
        "v_inf": round(v_inf, 6),
        "worst_signed_margin": round(worst, 6),
        "n_checks": len(items),
        "n_failed": len(failed),
        "top_violations": [
            {**dataclasses.asdict(it), "normalized": round(it.normalized, 6)}
            for it in failed[:15]
        ],
    }


def check_mass_energy_balance(
    node_id: str,
    m_in: Sequence[float],
    m_out: Sequence[float],
    h_in: Sequence[float] | None = None,
    h_out: Sequence[float] | None = None,
    q_in_w: float = 0.0,
    w_shaft_out_w: float = 0.0,
    rel_tol: float = 1e-4,
) -> list[ResidualItem]:
    """Verify steady-state mass & first-law energy conservation (SI: kg/s, J/kg, W)."""
    items: list[ResidualItem] = []
    sum_in = float(sum(m_in))
    sum_out = float(sum(m_out))
    imb_m = sum_in - sum_out
    tol_m = 1e-9 + rel_tol * max(sum_in, sum_out, 1.0)
    items.append(
        ResidualItem(
            check_id=f"mass_balance:{node_id}",
            domain="thermo",
            raw_residual=abs(imb_m) - tol_m,
            tol=tol_m,
            signed_value=imb_m,
            limit=0.0,
            unit="kg/s",
            entities=(node_id,),
            hint=f"Mass imbalance {imb_m:+.4g} kg/s at {node_id}",
        )
    )
    if h_in is not None and h_out is not None:
        e_in = float(sum(m * h for m, h in zip(m_in, h_in))) + q_in_w
        e_out = float(sum(m * h for m, h in zip(m_out, h_out))) + w_shaft_out_w
        imb_e = e_in - e_out
        tol_e = 1e-3 + rel_tol * max(abs(e_in), abs(e_out), 1.0)
        items.append(
            ResidualItem(
                check_id=f"energy_balance:{node_id}",
                domain="thermo",
                raw_residual=abs(imb_e) - tol_e,
                tol=tol_e,
                signed_value=imb_e,
                limit=0.0,
                unit="W",
                entities=(node_id,),
                hint=f"Energy imbalance {imb_e:+.4g} W at {node_id}",
            )
        )
    return items


def colebrook_white_f(reynolds: float, rel_roughness: float) -> float:
    """Exact Darcy friction factor (laminar <2300, Colebrook-White Newton >=2300)."""
    if reynolds <= 0:
        return 0.0
    if reynolds < 2300.0:
        return 64.0 / reynolds
    # Haaland explicit seed
    inv_sqrt_f = -1.8 * math.log10((rel_roughness / 3.7) ** 1.11 + 6.9 / reynolds)
    f = 1.0 / (inv_sqrt_f * inv_sqrt_f)
    for _ in range(8):
        s = math.sqrt(f)
        arg = rel_roughness / 3.7 + 2.51 / (reynolds * s)
        g_val = 1.0 / s + 2.0 * math.log10(arg)
        dg_ds = -1.0 / (s * s) - (2.0 / math.log(10.0)) * (2.51 / (reynolds * s * s)) / arg
        s_new = s - g_val / dg_ds
        f = max(1e-5, s_new * s_new)
    return f


def check_darcy_weisbach(
    pipe_id: str,
    flow_m3s: float,
    length_m: float,
    diameter_m: float,
    roughness_m: float,
    rho_kg_m3: float,
    mu_pa_s: float,
    k_minor: float = 0.0,
    max_velocity_m_s: float | None = None,
    max_head_loss_m: float | None = None,
) -> tuple[dict[str, float], list[ResidualItem]]:
    """Compute exact Darcy-Weisbach head loss & check velocity/head-loss limits."""
    area = math.pi * (diameter_m ** 2) / 4.0
    vel = abs(flow_m3s) / area
    re_num = rho_kg_m3 * vel * diameter_m / mu_pa_s
    f_darcy = colebrook_white_f(re_num, roughness_m / diameter_m)
    dyn_head = (vel ** 2) / (2.0 * G_ACCEL)
    hf = f_darcy * (length_m / diameter_m) * dyn_head
    hm = k_minor * dyn_head
    h_tot = hf + hm
    dp_pa = rho_kg_m3 * G_ACCEL * h_tot
    metrics = {
        "velocity_m_s": vel,
        "reynolds": re_num,
        "f_darcy": f_darcy,
        "hf_m": hf,
        "hm_m": hm,
        "h_total_m": h_tot,
        "dp_pa": dp_pa,
    }
    items: list[ResidualItem] = []
    if max_velocity_m_s is not None:
        items.append(
            ResidualItem(
                check_id=f"velocity:{pipe_id}",
                domain="hydraulic",
                raw_residual=vel - max_velocity_m_s,
                tol=max(0.05 * max_velocity_m_s, 0.05),
                signed_value=vel,
                limit=max_velocity_m_s,
                unit="m/s",
                entities=(pipe_id,),
                hint=f"Pipe {pipe_id} velocity {vel:.3f} m/s vs limit {max_velocity_m_s:.3f} m/s",
            )
        )
    if max_head_loss_m is not None:
        items.append(
            ResidualItem(
                check_id=f"head_loss:{pipe_id}",
                domain="hydraulic",
                raw_residual=h_tot - max_head_loss_m,
                tol=max(0.02 * max_head_loss_m, 0.05),
                signed_value=h_tot,
                limit=max_head_loss_m,
                unit="m",
                entities=(pipe_id,),
                hint=f"Pipe {pipe_id} head loss {h_tot:.3f} m vs limit {max_head_loss_m:.3f} m",
            )
        )
    return metrics, items


def check_nec_cable(
    circuit_id: str,
    design_amps: float,
    v_ll_volts: float,
    phases: Literal[1, 3],
    length_ft: float,
    pf: float,
    r_ohm_per_kft: float,
    xl_ohm_per_kft: float,
    base_ampacity_ins: float,
    base_ampacity_term: float,
    f_temp: float = 1.0,
    f_fill: float = 1.0,
    parallel_sets: int = 1,
    max_vd_pct: float = 3.0,
) -> tuple[dict[str, float], list[ResidualItem]]:
    """Verify NEC 110.14(C) terminal-capped ampacity & NEC Ch.9 Table 9 AC voltage drop."""
    allow_per_set = min(base_ampacity_term, base_ampacity_ins * f_temp * f_fill)
    allow_total = parallel_sets * allow_per_set
    sin_phi = math.sqrt(max(0.0, 1.0 - pf * pf))
    z_eff = r_ohm_per_kft * pf + xl_ohm_per_kft * sin_phi
    mult = math.sqrt(3.0) if phases == 3 else 2.0
    dv = mult * design_amps * length_ft * z_eff / (parallel_sets * 1000.0)
    vd_pct = 100.0 * dv / v_ll_volts
    metrics = {
        "allowable_amps": allow_total,
        "z_eff_ohm_per_kft": z_eff,
        "voltage_drop_v": dv,
        "voltage_drop_pct": vd_pct,
    }
    items = [
        ResidualItem(
            check_id=f"ampacity:{circuit_id}",
            domain="electrical",
            raw_residual=design_amps - allow_total,
            tol=max(0.01 * allow_total, 1.0),
            signed_value=design_amps,
            limit=allow_total,
            unit="A",
            entities=(circuit_id,),
            hint=f"Circuit {circuit_id}: {design_amps:.1f} A vs allowable {allow_total:.1f} A",
        ),
        ResidualItem(
            check_id=f"vdrop:{circuit_id}",
            domain="electrical",
            raw_residual=vd_pct - max_vd_pct,
            tol=0.05,
            signed_value=vd_pct,
            limit=max_vd_pct,
            unit="%",
            entities=(circuit_id,),
            hint=f"Circuit {circuit_id}: voltage drop {vd_pct:.2f}% vs limit {max_vd_pct:.2f}%",
        ),
    ]
    return metrics, items


def check_static_equilibrium(
    body_id: str,
    forces_n: np.ndarray,
    positions_m: np.ndarray,
    moments_nm: np.ndarray | None = None,
    rel_tol: float = 1e-4,
) -> list[ResidualItem]:
    """Verify 3D static equilibrium sum(F)=0 and sum(r x F + M)=0."""
    f_arr = np.asarray(forces_n, dtype=float).reshape(-1, 3)
    r_arr = np.asarray(positions_m, dtype=float).reshape(-1, 3)
    f_sum = f_arr.sum(axis=0)
    m_sum = np.cross(r_arr, f_arr).sum(axis=0)
    if moments_nm is not None:
        m_sum = m_sum + np.asarray(moments_nm, dtype=float).reshape(-1, 3).sum(axis=0)

    f_mag = float(np.linalg.norm(f_sum))
    f_scale = float(np.sum(np.linalg.norm(f_arr, axis=1)))
    tol_f = 1e-6 + rel_tol * max(f_scale, 1.0)

    m_mag = float(np.linalg.norm(m_sum))
    m_scale = float(np.sum(np.linalg.norm(np.cross(r_arr, f_arr), axis=1)))
    tol_m = 1e-6 + rel_tol * max(m_scale, 1.0)

    return [
        ResidualItem(
            check_id=f"eq_force:{body_id}",
            domain="structural",
            raw_residual=f_mag - tol_f,
            tol=tol_f,
            signed_value=f_mag,
            limit=0.0,
            unit="N",
            entities=(body_id,),
            hint=f"Force residual ||sum F|| = {f_mag:.4g} N at {body_id}",
        ),
        ResidualItem(
            check_id=f"eq_moment:{body_id}",
            domain="structural",
            raw_residual=m_mag - tol_m,
            tol=tol_m,
            signed_value=m_mag,
            limit=0.0,
            unit="N*m",
            entities=(body_id,),
            hint=f"Moment residual ||sum M|| = {m_mag:.4g} N*m at {body_id}",
        ),
    ]


@dataclasses.dataclass(frozen=True)
class AABB:
    entity_id: str
    bmin: tuple[float, float, float]
    bmax: tuple[float, float, float]


@dataclasses.dataclass(frozen=True)
class Capsule3D:
    entity_id: str
    p0: tuple[float, float, float]
    p1: tuple[float, float, float]
    radius: float  # OD/2 + insulation thickness (m)


def aabb_clearance_pairs(
    mins_a: np.ndarray,
    maxs_a: np.ndarray,
    mins_b: np.ndarray,
    maxs_b: np.ndarray,
    clearance: float = 0.0,
    same_set: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized X-axis sweep-and-prune AABB broad-phase with Minkowski clearance inflation."""
    if len(mins_a) == 0 or len(mins_b) == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    half = 0.5 * clearance
    a0, a1 = mins_a - half, maxs_a + half
    b0, b1 = mins_b - half, maxs_b + half
    order = np.argsort(b0[:, 0])
    b0_s, b1_s = b0[order], b1[order]
    b1_prefix_max = np.maximum.accumulate(b1_s[:, 0])

    idx_a: list[np.ndarray] = []
    idx_b: list[np.ndarray] = []
    for i in range(len(a0)):
        hi = int(np.searchsorted(b0_s[:, 0], a1[i, 0], side="right"))
        lo = int(np.searchsorted(b1_prefix_max[:hi], a0[i, 0], side="left"))
        if lo >= hi:
            continue
        cand = np.arange(lo, hi)
        mask = (
            (a0[i, 1] <= b1_s[cand, 1])
            & (a1[i, 1] >= b0_s[cand, 1])
            & (a0[i, 2] <= b1_s[cand, 2])
            & (a1[i, 2] >= b0_s[cand, 2])
        )
        hits = order[cand[mask]]
        if same_set:
            hits = hits[hits > i]
        if hits.size:
            idx_a.append(np.full(hits.size, i, dtype=np.int64))
            idx_b.append(hits)
    if not idx_a:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    return np.concatenate(idx_a), np.concatenate(idx_b)


def _segment_segment_distance(p0: np.ndarray, p1: np.ndarray, q0: np.ndarray, q1: np.ndarray) -> float:
    """Exact closed-form Euclidean distance between two 3D line segments."""
    u = p1 - p0
    v = q1 - q0
    w = p0 - q0
    a = float(np.dot(u, u))
    b = float(np.dot(u, v))
    c = float(np.dot(v, v))
    d = float(np.dot(u, w))
    e = float(np.dot(v, w))
    D = a * c - b * b
    eps = 1e-12

    if D < eps:
        sN, sD = 0.0, 1.0
        tN, tD = e, c
    else:
        sN = b * e - c * d
        tN = a * e - b * d
        sD = D
        tD = D
        if sN < 0.0:
            sN = 0.0
            tN = e
            tD = c
        elif sN > sD:
            sN = sD
            tN = e + b
            tD = c

    if tN < 0.0:
        tN = 0.0
        if -d < 0.0:
            sN = 0.0
        elif -d > a:
            sN = sD
        else:
            sN = -d
            sD = a
    elif tN > tD:
        tN = tD
        if (-d + b) < 0.0:
            sN = 0.0
        elif (-d + b) > a:
            sN = sD
        else:
            sN = -d + b
            sD = a

    sc = 0.0 if abs(sN) < eps else sN / max(sD, eps)
    tc = 0.0 if abs(tN) < eps else tN / max(tD, eps)
    dP = w + sc * u - tc * v
    return float(np.linalg.norm(dP))


def capsule_clearance_check(
    capsules: Sequence[Capsule3D],
    obstacles: Sequence[AABB] = (),
    required_clearance_m: float = 0.05,
    ignore_pairs: set[tuple[str, str]] | None = None,
) -> list[ResidualItem]:
    """Two-phase BVH + exact 3D capsule/AABB clash & clearance check."""
    items: list[ResidualItem] = []
    skip = ignore_pairs or set()
    tol_g = max(0.005, 0.05 * required_clearance_m)

    if capsules:
        mins_c = np.array(
            [[min(c.p0[k], c.p1[k]) - c.radius for k in range(3)] for c in capsules],
            dtype=float,
        )
        maxs_c = np.array(
            [[max(c.p0[k], c.p1[k]) + c.radius for k in range(3)] for c in capsules],
            dtype=float,
        )
        ia, ib = aabb_clearance_pairs(
            mins_c, maxs_c, mins_c, maxs_c, clearance=required_clearance_m, same_set=True
        )
        for i, j in zip(ia, ib):
            ca, cb = capsules[int(i)], capsules[int(j)]
            if (ca.entity_id, cb.entity_id) in skip or (cb.entity_id, ca.entity_id) in skip:
                continue
            d_seg = _segment_segment_distance(
                np.array(ca.p0), np.array(ca.p1), np.array(cb.p0), np.array(cb.p1)
            )
            d_signed = d_seg - (ca.radius + cb.radius)
            res = required_clearance_m - d_signed
            if res > 0.0:
                items.append(
                    ResidualItem(
                        check_id=f"clash3d:{ca.entity_id}__{cb.entity_id}",
                        domain="geom3d",
                        raw_residual=res,
                        tol=tol_g,
                        signed_value=d_signed,
                        limit=required_clearance_m,
                        unit="m",
                        entities=(ca.entity_id, cb.entity_id),
                        hint=(
                            f"3D clearance violation between {ca.entity_id} and {cb.entity_id}: "
                            f"signed_gap={d_signed:.4f} m < required {required_clearance_m:.4f} m"
                        ),
                    )
                )

        if obstacles:
            from .geom_exact import segment_aabb_distance

            mins_o = np.array([o.bmin for o in obstacles], dtype=float)
            maxs_o = np.array([o.bmax for o in obstacles], dtype=float)
            ic, io = aabb_clearance_pairs(
                mins_c, maxs_c, mins_o, maxs_o, clearance=required_clearance_m, same_set=False
            )
            for i, j in zip(ic, io):
                ca, ob = capsules[int(i)], obstacles[int(j)]
                seg_res = segment_aabb_distance(
                    np.array(ca.p0), np.array(ca.p1),
                    np.array(ob.bmin), np.array(ob.bmax),
                    radius=ca.radius,
                )
                d_signed = seg_res.signed_clearance
                res = required_clearance_m - d_signed
                if res > 0.0:
                    items.append(
                        ResidualItem(
                            check_id=f"clash3d:{ca.entity_id}__{ob.entity_id}",
                            domain="geom3d",
                            raw_residual=res,
                            tol=tol_g,
                            signed_value=d_signed,
                            limit=required_clearance_m,
                            unit="m",
                            entities=(ca.entity_id, ob.entity_id),
                            hint=(
                                f"3D obstacle clash between {ca.entity_id} and {ob.entity_id}: "
                                f"signed_gap={d_signed:.4f} m < required {required_clearance_m:.4f} m"
                            ),
                        )
                    )
    return items


def verify_2d_setbacks(
    parcel_coords: Sequence[tuple[float, float]],
    setback_m: float,
    footprints: dict[str, Sequence[tuple[float, float]]],
) -> list[ResidualItem]:
    """Verify building/equipment footprints lie strictly inside inward-buffered parcel envelope."""
    parcel = Polygon(parcel_coords)
    buildable = parcel.buffer(-setback_m)
    items: list[ResidualItem] = []
    tol_g = max(0.01, 0.02 * setback_m)
    for fid, coords in footprints.items():
        fp = Polygon(coords)
        if buildable.covers(fp):
            d_protrude = 0.0
        else:
            diff = fp.difference(buildable)
            # Maximum distance of protruding vertices to buildable boundary
            d_protrude = max(
                (buildable.boundary.distance(Polygon([pt, pt, pt]).centroid) for pt in fp.exterior.coords if not buildable.covers(Polygon([pt, pt, pt]).centroid)),
                default=math.sqrt(max(diff.area, 0.0)),
            )
            if d_protrude == 0.0 and diff.area > 1e-9:
                d_protrude = math.sqrt(diff.area)
        items.append(
            ResidualItem(
                check_id=f"setback2d:{fid}",
                domain="geom2d",
                raw_residual=d_protrude,
                tol=tol_g,
                signed_value=d_protrude,
                limit=0.0,
                unit="m",
                entities=(fid,),
                hint=f"Footprint {fid} protrudes {d_protrude:.4f} m outside {setback_m:.2f} m setback envelope",
            )
        )
    return items
