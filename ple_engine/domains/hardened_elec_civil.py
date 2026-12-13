"""Hardened Electrical & Civil kernels (Hardy-Cross, Stormwater, NEC 450.3/250.122, Radial VD Tree)."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal

G_STD = 9.80665

NEC_STANDARD_OCPD_A: tuple[int, ...] = (
    15, 20, 25, 30, 35, 40, 45, 50, 60, 70, 80, 90, 100, 110, 125, 150, 175, 200,
    225, 250, 300, 350, 400, 450, 500, 600, 700, 800, 1000, 1200, 1600, 2000,
    2500, 3000, 4000, 5000, 6000,
)


@dataclass(frozen=True)
class HardenedECResult:
    check_name: str
    code_ref: str
    demand: float
    capacity: float
    unit: str
    dcr: float
    status: Literal["PASS", "FAIL", "INVALID_REGIME"]
    governing_mode: str
    intermediates: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class PipeEdge:
    pipe_id: str
    length_m: float
    diameter_m: float
    q_init_m3s: float
    c_hw: float = 130.0
    roughness_m: float = 0.00015
    k_minor: float = 0.0


def _colebrook_f(re: float, rel_rough: float) -> float:
    if re <= 0.0:
        return 0.0
    if re < 2300.0:
        return 64.0 / re
    inv_sqrt_f = -1.8 * math.log10((rel_rough / 3.7) ** 1.11 + 6.9 / re)
    for _ in range(6):
        inv_sqrt_f = -2.0 * math.log10(rel_rough / 3.7 + 2.51 * inv_sqrt_f / re)
    return 1.0 / (inv_sqrt_f ** 2)


def _pipe_head_loss_and_deriv(
    pipe: PipeEdge, q_m3s: float, method: Literal["hazen_williams", "darcy_weisbach"],
    rho_kg_m3: float, mu_pa_s: float,
) -> tuple[float, float]:
    q_abs = abs(q_m3s)
    if q_abs < 1e-12:
        return 0.0, 0.0
    sgn = 1.0 if q_m3s >= 0.0 else -1.0
    if method == "hazen_williams":
        k_hw = 10.67 * pipe.length_m / ((pipe.c_hw ** 1.852) * (pipe.diameter_m ** 4.8704))
        hf_mag = k_hw * (q_abs ** 1.852)
        return sgn * hf_mag, 1.852 * hf_mag / max(q_abs, 1e-9)
    if method == "darcy_weisbach":
        area = 0.25 * math.pi * (pipe.diameter_m ** 2)
        vel = q_abs / area
        re = (rho_kg_m3 * vel * pipe.diameter_m) / mu_pa_s
        f_d = _colebrook_f(re, pipe.roughness_m / pipe.diameter_m)
        hf_mag = (f_d * (pipe.length_m / pipe.diameter_m) + pipe.k_minor) * (vel ** 2) / (2.0 * G_STD)
        exp_n = 1.0 if re < 2300.0 else 2.0
        return sgn * hf_mag, exp_n * hf_mag / max(q_abs, 1e-9)
    raise ValueError(f"Unsupported hydraulic method: {method}")


def hardy_cross_network(
    pipes: list[PipeEdge], loops: list[list[tuple[int, int]]], *,
    method: Literal["hazen_williams", "darcy_weisbach"] = "hazen_williams",
    rho_kg_m3: float = 998.2, mu_pa_s: float = 1.002e-3,
    tol_m3s: float = 1e-6, max_iter: int = 200,
) -> dict[str, Any]:
    """Solve looped pipe network flows via Hardy-Cross (SI: m, m3/s) with Q_i==0 guard."""
    if not pipes or not loops:
        raise ValueError("pipes and loops must be non-empty.")
    flows = [float(p.q_init_m3s) for p in pipes]
    converged = False
    max_dq = math.inf
    max_imbalance_m = math.inf
    iters = 0
    for it in range(1, max_iter + 1):
        iters = it
        max_dq = 0.0
        max_imbalance_m = 0.0
        for loop in loops:
            sum_hf = 0.0
            sum_dhf = 0.0
            for idx, orient in loop:
                hf_signed, dhf_dq = _pipe_head_loss_and_deriv(pipes[idx], flows[idx], method, rho_kg_m3, mu_pa_s)
                sum_hf += orient * hf_signed
                sum_dhf += dhf_dq
            max_imbalance_m = max(max_imbalance_m, abs(sum_hf))
            dq = 0.0 if sum_dhf < 1e-12 else (-sum_hf / sum_dhf)
            for idx, orient in loop:
                flows[idx] += orient * dq
            max_dq = max(max_dq, abs(dq))
        if max_dq <= tol_m3s:
            converged = True
            break

    flows_out, head_losses_m, velocities_ms = {}, {}, {}
    for idx, p in enumerate(pipes):
        hf_signed, _ = _pipe_head_loss_and_deriv(p, flows[idx], method, rho_kg_m3, mu_pa_s)
        area = 0.25 * math.pi * (p.diameter_m ** 2)
        flows_out[p.pipe_id] = flows[idx]
        head_losses_m[p.pipe_id] = hf_signed
        velocities_ms[p.pipe_id] = abs(flows[idx]) / area
    return {
        "converged": converged, "iterations": iters, "max_abs_dq_m3s": max_dq,
        "max_loop_head_imbalance_m": max_imbalance_m,
        "flows_m3s": flows_out, "head_losses_m": head_losses_m, "velocities_ms": velocities_ms,
    }


def stormwater_runoff(
    *, method: Literal["rational", "scs_cn"], units: Literal["SI", "USCS"] = "SI",
    c_coeff: float | None = None, intensity: float | None = None, area: float | None = None,
    precip: float | None = None, cn: float | None = None, ia_ratio: float = 0.2,
) -> dict[str, Any]:
    """Deterministic Rational & SCS-CN runoff with explicit SI/USCS constants and P<=Ia gate."""
    if method == "rational":
        assert c_coeff is not None and intensity is not None and area is not None
        q_peak = (c_coeff * intensity * area / 360.0) if units == "SI" else (c_coeff * intensity * area)
        return {"method": "rational", "units": units, "Q_peak": q_peak, "Q_peak_unit": "m3/s" if units == "SI" else "cfs"}
    if method == "scs_cn":
        assert precip is not None and cn is not None
        s_ret = (25400.0 / cn - 254.0) if units == "SI" else (1000.0 / cn - 10.0)
        ia = ia_ratio * s_ret
        if precip <= ia:
            q_depth, gate_triggered = 0.0, True
        else:
            q_depth, gate_triggered = ((precip - ia) ** 2) / (precip - ia + s_ret), False
        out: dict[str, Any] = {
            "method": "scs_cn", "units": units, "S_retention": s_ret,
            "Ia_initial_abstraction": ia, "Q_depth": q_depth,
            "depth_unit": "mm" if units == "SI" else "in", "ia_zero_gate_triggered": gate_triggered,
        }
        if area is not None:
            out["runoff_volume"] = (10.0 * q_depth * area) if units == "SI" else ((q_depth / 12.0) * area * 43560.0)
            out["volume_unit"] = "m3" if units == "SI" else "ft3"
        return out
    raise ValueError(f"Unsupported runoff method: {method}")


def _next_std_ocpd(amps: float) -> float:
    for rating in NEC_STANDARD_OCPD_A:
        if rating >= amps - 1e-9:
            return float(rating)
    return amps


def transformer_and_grounding_check(
    load_kva: float, xfmr_kva: float, v_pri_ll_v: float, v_sec_ll_v: float,
    ocpd_pri_a: float, ocpd_sec_a: float | None = None, *,
    phases: Literal[1, 3] = 3, growth_margin: float = 0.0,
    phase_kcmil_orig: float | None = None, phase_kcmil_actual: float | None = None,
    egc_kcmil_table: float | None = None, egc_kcmil_actual: float | None = None,
) -> HardenedECResult:
    """Verify transformer kVA, NEC 450.3(B) pri/sec OCPD, and NEC 250.122(B) EGC upsizing."""
    denom = math.sqrt(3.0) if phases == 3 else 1.0
    i_pri_fla = (xfmr_kva * 1000.0) / (denom * v_pri_ll_v)
    i_sec_fla = (xfmr_kva * 1000.0) / (denom * v_sec_ll_v)
    dcr_kva = (load_kva * (1.0 + growth_margin)) / xfmr_kva
    warnings: list[str] = []

    if ocpd_sec_a is None:
        max_pri_a = _next_std_ocpd(1.25 * i_pri_fla) if i_pri_fla >= 9.0 else (1.67 * i_pri_fla if i_pri_fla >= 2.0 else 3.0 * i_pri_fla)
        max_sec_a, dcr_sec = None, 0.0
    else:
        max_pri_a = 2.50 * i_pri_fla
        max_sec_a = _next_std_ocpd(1.25 * i_sec_fla) if i_sec_fla >= 9.0 else 1.67 * i_sec_fla
        dcr_sec = ocpd_sec_a / max_sec_a
    dcr_pri = ocpd_pri_a / max_pri_a

    egc_kcmil_req = None
    dcr_egc = 0.0
    if egc_kcmil_table is not None and egc_kcmil_actual is not None:
        if phase_kcmil_orig and phase_kcmil_actual and phase_kcmil_actual > phase_kcmil_orig:
            upsize_ratio = phase_kcmil_actual / phase_kcmil_orig
            egc_kcmil_req = egc_kcmil_table * upsize_ratio
            if egc_kcmil_actual < egc_kcmil_req:
                warnings.append(f"NEC 250.122(B) violation: phase upsized {upsize_ratio:.2f}x -> EGC >= {egc_kcmil_req:.2f} kcmil.")
        else:
            egc_kcmil_req = egc_kcmil_table
        dcr_egc = egc_kcmil_req / egc_kcmil_actual if egc_kcmil_actual > 0 else math.inf

    modes = {"transformer_kva": dcr_kva, "primary_ocpd_450_3B": dcr_pri, "secondary_ocpd_450_3B": dcr_sec, "egc_upsizing_250_122B": dcr_egc}
    gov_mode = max(modes, key=modes.get)  # type: ignore[arg-type]
    gov_dcr = modes[gov_mode]
    return HardenedECResult(
        "Transformer OCPD & Grounding", "NEC Table 450.3(B) & §250.122(B)", gov_dcr, 1.0, "ratio", gov_dcr,
        "PASS" if gov_dcr <= 1.0 else "FAIL", gov_mode,
        {"I_pri_FLA_A": i_pri_fla, "I_sec_FLA_A": i_sec_fla, "max_pri_OCPD_A": max_pri_a, "max_sec_OCPD_A": max_sec_a, "EGC_kcmil_req": egc_kcmil_req, "dcrs": modes},
        warnings,
    )


@dataclass(frozen=True)
class RadialSegment:
    node_id: str
    parent_id: str | None
    seg_type: Literal["feeder", "branch"]
    current_a: float
    v_nom_v: float
    length_m: float
    r_ohm_km: float
    x_ohm_km: float
    pf: float
    phases: Literal[1, 3] = 3
    n_parallel: int = 1


def cumulative_radial_vd_tree(
    segments: list[RadialSegment], *,
    max_feeder_pct: float = 3.0, max_branch_pct: float = 3.0, max_total_pct: float = 5.0,
) -> HardenedECResult:
    """Audit cumulative voltage drop across a panelboard tree without resetting at subpanels."""
    by_id = {s.node_id: s for s in segments}
    seg_vd_pct: dict[str, float] = {}
    for nid, s in by_id.items():
        k_phi = math.sqrt(3.0) if s.phases == 3 else 2.0
        sin_phi = math.sqrt(max(0.0, 1.0 - s.pf ** 2))
        vd_v = (k_phi * s.current_a * (s.length_m / 1000.0) * (s.r_ohm_km * s.pf + s.x_ohm_km * sin_phi)) / s.n_parallel
        seg_vd_pct[nid] = (vd_v / s.v_nom_v) * 100.0

    cum_vd_pct: dict[str, float] = {}
    paths: dict[str, list[str]] = {}
    for nid in by_id:
        visited: set[str] = set()
        chain: list[str] = []
        curr: str | None = nid
        total = 0.0
        while curr is not None:
            if curr in visited:
                raise ValueError(f"Cycle detected at {curr}")
            if curr not in seg_vd_pct:
                raise ValueError(f"Missing parent_id: {curr}")
            visited.add(curr)
            chain.append(curr)
            total += seg_vd_pct[curr]
            curr = by_id[curr].parent_id
        cum_vd_pct[nid] = total
        paths[nid] = list(reversed(chain))

    warnings: list[str] = []
    worst_dcr, worst_mode, worst_node, worst_demand, worst_cap = 0.0, "ok", "", 0.0, max_total_pct
    for nid, s in by_id.items():
        seg_lim = max_feeder_pct if s.seg_type == "feeder" else max_branch_pct
        dcr_seg = seg_vd_pct[nid] / seg_lim
        dcr_cum = cum_vd_pct[nid] / max_total_pct
        if dcr_seg <= 1.0 and dcr_cum > 1.0:
            warnings.append(f"Subpanel-reset trap caught at '{nid}': segment VD={seg_vd_pct[nid]:.2f}%, cumulative VD={cum_vd_pct[nid]:.2f}% > {max_total_pct:.1f}%.")
        if dcr_cum >= worst_dcr:
            worst_dcr, worst_mode, worst_node, worst_demand, worst_cap = dcr_cum, f"cumulative_vd:{nid}", nid, cum_vd_pct[nid], max_total_pct
        if dcr_seg > worst_dcr:
            worst_dcr, worst_mode, worst_node, worst_demand, worst_cap = dcr_seg, f"segment_vd:{nid}", nid, seg_vd_pct[nid], seg_lim

    return HardenedECResult(
        "Cumulative Radial Voltage Drop Tree", "NEC §210.19 / §215.2 IN (3%/5% Rule)",
        worst_demand, worst_cap, "%", worst_dcr, "PASS" if worst_dcr <= 1.0 else "FAIL", worst_mode,
        {"worst_node": worst_node, "worst_path": paths[worst_node], "segment_vd_pct": seg_vd_pct, "cumulative_vd_pct": cum_vd_pct},
        warnings,
    )
