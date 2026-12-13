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


GAMMA_W_KN_M3 = 9.81


def _require_finite(**named_values: float | None) -> None:
    """Reject NaN, +/-Inf, or bool values disguised as ints."""
    for name, val in named_values.items():
        if val is None:
            continue
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
            raise ValueError(f"Parameter '{name}' must be a finite real number (got {val!r}).")


def motor_start_voltage_dip_check(
    xfmr_kva: float,
    v_ll_v: float,
    z_xfmr_pu: float,
    motor_lr_kva: float,
    *,
    util_sc_mva: float | None = None,
    cable_len_m: float = 0.0,
    r_ohm_km: float = 0.0,
    x_ohm_km: float = 0.0,
    xfmr_xr: float = 5.0,
    util_xr: float = 10.0,
    starter_mult: float = 1.0,
    max_dip_pct: float = 15.0,
    lr_torque_pu: float = 1.5,
    load_torque_pu: float = 0.8,
) -> HardenedECResult:
    """IEEE 399 / NEC Art. 430 motor starting voltage dip & locked-rotor torque check."""
    _require_finite(
        xfmr_kva=xfmr_kva, v_ll_v=v_ll_v, z_xfmr_pu=z_xfmr_pu, motor_lr_kva=motor_lr_kva,
        util_sc_mva=util_sc_mva, cable_len_m=cable_len_m, r_ohm_km=r_ohm_km, x_ohm_km=x_ohm_km,
        xfmr_xr=xfmr_xr, util_xr=util_xr, starter_mult=starter_mult, max_dip_pct=max_dip_pct,
        lr_torque_pu=lr_torque_pu, load_torque_pu=load_torque_pu,
    )
    if min(xfmr_kva, v_ll_v, z_xfmr_pu, motor_lr_kva, xfmr_xr, util_xr, lr_torque_pu) <= 0.0:
        raise ValueError("xfmr_kva, v_ll_v, z_xfmr_pu, motor_lr_kva, X/R, and lr_torque_pu must be > 0.")
    if min(cable_len_m, r_ohm_km, x_ohm_km, load_torque_pu) < 0.0:
        raise ValueError("cable_len_m, r_ohm_km, x_ohm_km, and load_torque_pu must be >= 0.")
    if not (0.0 < starter_mult <= 1.0) or not (0.0 < max_dip_pct < 100.0):
        raise ValueError("Require 0 < starter_mult <= 1.0 and 0 < max_dip_pct < 100.")
    if util_sc_mva is not None and util_sc_mva <= 0.0:
        raise ValueError("util_sc_mva must be > 0 when provided.")

    z_base_ohm = (v_ll_v ** 2) / (1000.0 * xfmr_kva)
    z_t = z_xfmr_pu * z_base_ohm
    r_t = z_t / math.sqrt(1.0 + xfmr_xr ** 2)
    x_t = r_t * xfmr_xr

    if util_sc_mva is not None:
        z_u = (v_ll_v ** 2) / (1e6 * util_sc_mva)
        r_u = z_u / math.sqrt(1.0 + util_xr ** 2)
        x_u = r_u * util_xr
    else:
        r_u, x_u = 0.0, 0.0

    r_c = r_ohm_km * (cable_len_m / 1000.0)
    x_c = x_ohm_km * (cable_len_m / 1000.0)
    z_sys_ohm = math.hypot(r_u + r_t + r_c, x_u + x_t + x_c)

    s_sc_bus_kva = (v_ll_v ** 2) / (1000.0 * z_sys_ohm)
    s_lr_eff_kva = motor_lr_kva * starter_mult
    dip_pu = s_lr_eff_kva / (s_sc_bus_kva + s_lr_eff_kva)
    dip_pct = 100.0 * dip_pu
    t_start_pu = lr_torque_pu * ((1.0 - dip_pu) ** 2)

    dcr_dip = dip_pct / max_dip_pct
    dcr_torque = (load_torque_pu / t_start_pu) if t_start_pu > 0.0 else math.inf
    modes = {"voltage_dip": dcr_dip, "starting_torque": dcr_torque}
    gov_mode = max(modes, key=modes.get)  # type: ignore[arg-type]
    gov_dcr = modes[gov_mode]

    warnings: list[str] = []
    if dcr_dip > 1.0:
        warnings.append(f"Voltage dip {dip_pct:.2f}% exceeds {max_dip_pct:.1f}% limit.")
    if dcr_torque > 1.0:
        warnings.append(f"Reduced starting torque {t_start_pu:.3f} pu < load torque {load_torque_pu:.3f} pu.")

    return HardenedECResult(
        check_name="Motor Starting Voltage Dip",
        code_ref="IEEE 399 / NEC Art. 430",
        demand=dip_pct if gov_mode == "voltage_dip" else load_torque_pu,
        capacity=max_dip_pct if gov_mode == "voltage_dip" else t_start_pu,
        unit="%" if gov_mode == "voltage_dip" else "pu",
        dcr=gov_dcr,
        status="PASS" if gov_dcr <= 1.0 else "FAIL",
        governing_mode=gov_mode,
        intermediates={
            "details": {
                "Z_sys_ohm": z_sys_ohm,
                "S_sc_bus_kVA": s_sc_bus_kva,
                "S_lr_eff_kVA": s_lr_eff_kva,
                "voltage_dip_pct": dip_pct,
                "starting_torque_pu": t_start_pu,
                "dip_margin_pct": max_dip_pct - dip_pct,
                "torque_margin_pu": t_start_pu - load_torque_pu,
                "governing_ratios": modes,
                "units": {"Z_sys": "ohm", "S_sc": "kVA", "dip": "%", "torque": "pu"},
            }
        },
        warnings=warnings,
    )


def detention_pond_and_culvert_check(
    inflow_m3s: list[float],
    dt_s: float,
    stage_storage_m_m3: list[tuple[float, float]],
    orifice_a_m2: float,
    orifice_cd: float,
    weir_l_m: float,
    weir_cw: float,
    weir_crest_m: float,
    q_pre_max_m3s: float,
    hw_max_m: float,
    *,
    orifice_invert_m: float | None = None,
    culvert_len_m: float = 0.0,
    culvert_d_m: float = 0.0,
    n_manning: float = 0.013,
    ke: float = 0.5,
    slope: float = 0.01,
    tailwater_m: float = 0.0,
) -> HardenedECResult:
    """Modified Puls reservoir routing + FHWA HDS-5 outlet-control culvert check (strict SI)."""
    _require_finite(
        dt_s=dt_s, orifice_a_m2=orifice_a_m2, orifice_cd=orifice_cd, weir_l_m=weir_l_m,
        weir_cw=weir_cw, weir_crest_m=weir_crest_m, q_pre_max_m3s=q_pre_max_m3s, hw_max_m=hw_max_m,
        orifice_invert_m=orifice_invert_m, culvert_len_m=culvert_len_m, culvert_d_m=culvert_d_m,
        n_manning=n_manning, ke=ke, slope=slope, tailwater_m=tailwater_m,
    )
    if not inflow_m3s or len(inflow_m3s) < 2:
        raise ValueError("inflow_m3s must contain at least 2 hydrograph ordinates.")
    for i, q in enumerate(inflow_m3s):
        _require_finite(**{f"inflow_m3s[{i}]": q})
        if q < 0.0:
            raise ValueError("inflow_m3s values must be >= 0.")
    if len(stage_storage_m_m3) < 2 or dt_s <= 0.0 or q_pre_max_m3s <= 0.0 or hw_max_m <= 0.0:
        raise ValueError("Need >=2 stage-storage pairs and positive dt_s, q_pre_max_m3s, hw_max_m.")
    if min(orifice_a_m2, orifice_cd, weir_l_m, weir_cw, culvert_len_m, culvert_d_m, ke, tailwater_m) < 0.0 or n_manning <= 0.0:
        raise ValueError("Hydraulic coefficients and dimensions must be non-negative (n_manning > 0).")

    stages = [float(pt[0]) for pt in stage_storage_m_m3]
    storages = [float(pt[1]) for pt in stage_storage_m_m3]
    for i in range(len(stages)):
        _require_finite(**{f"stage[{i}]": stages[i], f"storage[{i}]": storages[i]})
        if storages[i] < 0.0:
            raise ValueError("Storage volumes must be >= 0.")
        if i > 0 and (stages[i] <= stages[i - 1] or storages[i] < storages[i - 1]):
            raise ValueError("stage_storage_m_m3 must have strictly increasing stages and non-decreasing storages.")

    h_inv = stages[0] if orifice_invert_m is None else orifice_invert_m

    def storage_at(h: float) -> float:
        if h <= stages[0]:
            return storages[0]
        if h >= stages[-1]:
            slope_top = (storages[-1] - storages[-2]) / (stages[-1] - stages[-2])
            return storages[-1] + slope_top * (h - stages[-1])
        for i in range(1, len(stages)):
            if h <= stages[i]:
                frac = (h - stages[i - 1]) / (stages[i] - stages[i - 1])
                return storages[i - 1] + frac * (storages[i] - storages[i - 1])
        return storages[-1]

    def outflow_at(h: float) -> float:
        q_o = orifice_cd * orifice_a_m2 * math.sqrt(2.0 * G_STD * max(h - h_inv, 0.0))
        q_w = weir_cw * weir_l_m * (max(h - weir_crest_m, 0.0) ** 1.5)
        return q_o + q_w

    def puls_lhs(h: float) -> float:
        return (2.0 * storage_at(h) / dt_s) + outflow_at(h)

    h_curr = stages[0]
    s_curr, o_curr = storage_at(h_curr), outflow_at(h_curr)
    q_out_peak, max_stage, max_storage = o_curr, h_curr, s_curr

    for i in range(len(inflow_m3s) - 1):
        rhs = (inflow_m3s[i] + inflow_m3s[i + 1]) + (2.0 * s_curr / dt_s - o_curr)
        if rhs <= puls_lhs(stages[0]):
            h_next = stages[0]
        else:
            lo, hi = stages[0], max(stages[-1], hw_max_m)
            while puls_lhs(hi) < rhs:
                hi *= 2.0
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                if puls_lhs(mid) < rhs:
                    lo = mid
                else:
                    hi = mid
            h_next = 0.5 * (lo + hi)
        h_curr, s_curr, o_curr = h_next, storage_at(h_next), outflow_at(h_next)
        q_out_peak = max(q_out_peak, o_curr)
        max_stage = max(max_stage, h_curr)
        max_storage = max(max_storage, s_curr)

    hw_culvert = 0.0
    if culvert_len_m > 0.0 and culvert_d_m > 0.0:
        area_c = 0.25 * math.pi * (culvert_d_m ** 2)
        rh_c = culvert_d_m / 4.0
        vel_c = q_out_peak / area_c
        ho_c = max(tailwater_m, 0.75 * culvert_d_m)
        hf_loss = (1.0 + ke + (19.63 * (n_manning ** 2) * culvert_len_m) / (rh_c ** (4.0 / 3.0))) * (vel_c ** 2) / (2.0 * G_STD)
        hw_culvert = max(ho_c + hf_loss - culvert_len_m * slope, 0.0)

    hw_gov = max(max_stage, hw_culvert)
    dcr_q = q_out_peak / q_pre_max_m3s
    dcr_hw = hw_gov / hw_max_m
    modes = {"peak_outflow": dcr_q, "headwater": dcr_hw}
    gov_mode = max(modes, key=modes.get)  # type: ignore[arg-type]
    gov_dcr = modes[gov_mode]

    warnings: list[str] = []
    if max_stage > stages[-1]:
        warnings.append(f"Pond overtopped stage-storage table ({max_stage:.3f} m > {stages[-1]:.3f} m).")
    if dcr_q > 1.0:
        warnings.append(f"Peak outflow {q_out_peak:.3f} m3/s exceeds pre-dev limit {q_pre_max_m3s:.3f} m3/s.")
    if dcr_hw > 1.0:
        warnings.append(f"Governing headwater {hw_gov:.3f} m exceeds limit {hw_max_m:.3f} m.")

    return HardenedECResult(
        check_name="Detention Pond & Culvert Hydraulics",
        code_ref="Modified Puls / FHWA HDS-5",
        demand=q_out_peak if gov_mode == "peak_outflow" else hw_gov,
        capacity=q_pre_max_m3s if gov_mode == "peak_outflow" else hw_max_m,
        unit="m3/s" if gov_mode == "peak_outflow" else "m",
        dcr=gov_dcr,
        status="PASS" if gov_dcr <= 1.0 else "FAIL",
        governing_mode=gov_mode,
        intermediates={
            "details": {
                "Q_out_peak_m3s": q_out_peak,
                "max_pond_stage_m": max_stage,
                "max_storage_m3": max_storage,
                "culvert_hw_m": hw_culvert,
                "hw_gov_m": hw_gov,
                "q_margin_m3s": q_pre_max_m3s - q_out_peak,
                "hw_margin_m": hw_max_m - hw_gov,
                "governing_ratios": modes,
                "units": {"Q": "m3/s", "stage_hw": "m", "storage": "m3"},
            }
        },
        warnings=warnings,
    )


def retaining_wall_stability_check(
    wall_h_m: float,
    base_b_m: float,
    sum_v_kn_m: float,
    sum_mr_knm_m: float,
    phi_deg: float,
    gamma_kn_m3: float,
    mu_base: float,
    q_allow_kpa: float,
    *,
    surcharge_kpa: float = 0.0,
    hw_m: float = 0.0,
    gamma_sat_kn_m3: float | None = None,
    passive_pp_kn_m: float = 0.0,
    method: Literal["rankine", "coulomb"] = "rankine",
    delta_deg: float = 0.0,
    backfill_slope_deg: float = 0.0,
    fs_ot_req: float = 2.0,
    fs_sl_req: float = 1.5,
) -> HardenedECResult:
    """Rankine/Coulomb retaining wall overturning, sliding, eccentricity, and bearing check (SI)."""
    _require_finite(
        wall_h_m=wall_h_m, base_b_m=base_b_m, sum_v_kn_m=sum_v_kn_m, sum_mr_knm_m=sum_mr_knm_m,
        phi_deg=phi_deg, gamma_kn_m3=gamma_kn_m3, mu_base=mu_base, q_allow_kpa=q_allow_kpa,
        surcharge_kpa=surcharge_kpa, hw_m=hw_m, gamma_sat_kn_m3=gamma_sat_kn_m3,
        passive_pp_kn_m=passive_pp_kn_m, delta_deg=delta_deg, backfill_slope_deg=backfill_slope_deg,
        fs_ot_req=fs_ot_req, fs_sl_req=fs_sl_req,
    )
    if min(wall_h_m, base_b_m, sum_v_kn_m, gamma_kn_m3, mu_base, q_allow_kpa, fs_ot_req, fs_sl_req) <= 0.0:
        raise ValueError("Geometry, vertical load, unit weight, friction, bearing capacity, and FS must be > 0.")
    if sum_mr_knm_m < 0.0 or surcharge_kpa < 0.0 or passive_pp_kn_m < 0.0 or not (0.0 <= hw_m <= wall_h_m):
        raise ValueError("Require sum_mr >= 0, surcharge >= 0, passive_pp >= 0, and 0 <= hw_m <= wall_h_m.")
    if not (0.0 < phi_deg < 60.0) or not (0.0 <= backfill_slope_deg < phi_deg) or not (0.0 <= delta_deg <= phi_deg):
        raise ValueError("Require 0 < phi_deg < 60, 0 <= backfill_slope_deg < phi_deg, 0 <= delta_deg <= phi_deg.")

    phi, beta, delta = math.radians(phi_deg), math.radians(backfill_slope_deg), math.radians(delta_deg)

    if method == "rankine":
        if backfill_slope_deg == 0.0:
            ka = math.tan(math.radians(45.0) - 0.5 * phi) ** 2
        else:
            rad = math.sqrt(max(math.cos(beta) ** 2 - math.cos(phi) ** 2, 0.0))
            ka = math.cos(beta) * (math.cos(beta) - rad) / (math.cos(beta) + rad)
        psi = beta
    elif method == "coulomb":
        rad = math.sqrt((math.sin(phi + delta) * math.sin(phi - beta)) / (math.cos(delta) * math.cos(beta)))
        ka = (math.cos(phi) ** 2) / (math.cos(delta) * ((1.0 + rad) ** 2))
        psi = delta
    else:
        raise ValueError("method must be 'rankine' or 'coulomb'.")

    hd = wall_h_m - hw_m
    gamma_sat = gamma_sat_kn_m3 if gamma_sat_kn_m3 is not None else gamma_kn_m3
    if gamma_sat <= GAMMA_W_KN_M3 and hw_m > 0.0:
        raise ValueError("gamma_sat_kn_m3 must exceed 9.81 kN/m3 when groundwater is present.")
    gamma_eff = gamma_sat - GAMMA_W_KN_M3

    p_dry = 0.5 * ka * gamma_kn_m3 * (hd ** 2)
    p_q = ka * surcharge_kpa * wall_h_m
    p_rect = ka * gamma_kn_m3 * hd * hw_m
    p_sub = 0.5 * ka * gamma_eff * (hw_m ** 2)
    p_w = 0.5 * GAMMA_W_KN_M3 * (hw_m ** 2)

    pa_soil = p_dry + p_q + p_rect + p_sub
    sum_h = pa_soil * math.cos(psi) + p_w
    pv_soil = pa_soil * math.sin(psi)

    mo_soil = (p_dry * (hw_m + hd / 3.0) + p_q * (wall_h_m / 2.0) + p_rect * (hw_m / 2.0) + p_sub * (hw_m / 3.0)) * math.cos(psi)
    sum_mo = mo_soil + p_w * (hw_m / 3.0)
    sum_v_tot = sum_v_kn_m + pv_soil
    sum_mr_tot = sum_mr_knm_m + pv_soil * base_b_m

    fs_ot = sum_mr_tot / sum_mo if sum_mo > 0.0 else math.inf
    fs_sl = (mu_base * sum_v_tot + passive_pp_kn_m) / sum_h if sum_h > 0.0 else math.inf

    x_res = (sum_mr_tot - sum_mo) / sum_v_tot
    ecc_m = 0.5 * base_b_m - x_res
    ecc_limit_m = base_b_m / 6.0

    if abs(ecc_m) <= ecc_limit_m:
        q_max = (sum_v_tot / base_b_m) * (1.0 + 6.0 * abs(ecc_m) / base_b_m)
    elif abs(ecc_m) < 0.5 * base_b_m:
        q_max = (2.0 * sum_v_tot) / (3.0 * (0.5 * base_b_m - abs(ecc_m)))
    else:
        q_max = math.inf

    dcr_ot = fs_ot_req / fs_ot if fs_ot > 0.0 else math.inf
    dcr_sl = fs_sl_req / fs_sl if fs_sl > 0.0 else math.inf
    dcr_ecc = abs(ecc_m) / ecc_limit_m
    dcr_brg = q_max / q_allow_kpa

    modes = {"overturning": dcr_ot, "sliding": dcr_sl, "eccentricity": dcr_ecc, "bearing": dcr_brg}
    gov_mode = max(modes, key=modes.get)  # type: ignore[arg-type]
    gov_dcr = modes[gov_mode]

    warnings: list[str] = []
    if dcr_ecc > 1.0:
        warnings.append(f"Resultant outside middle third: |e|={abs(ecc_m):.3f} m > B/6={ecc_limit_m:.3f} m.")
    if dcr_ot > 1.0:
        warnings.append(f"Overturning FS={fs_ot:.2f} < {fs_ot_req:.2f}.")
    if dcr_sl > 1.0:
        warnings.append(f"Sliding FS={fs_sl:.2f} < {fs_sl_req:.2f}.")
    if dcr_brg > 1.0:
        warnings.append(f"Max bearing pressure {q_max:.1f} kPa > allowable {q_allow_kpa:.1f} kPa.")

    return HardenedECResult(
        check_name=f"Retaining Wall Stability ({method.title()})",
        code_ref="Rankine / Coulomb Earth Pressure",
        demand=gov_dcr,
        capacity=1.0,
        unit="ratio",
        dcr=gov_dcr,
        status="PASS" if gov_dcr <= 1.0 else "FAIL",
        governing_mode=gov_mode,
        intermediates={
            "details": {
                "Ka": ka,
                "sum_H_kN_m": sum_h,
                "sum_V_tot_kN_m": sum_v_tot,
                "sum_Mo_kNm_m": sum_mo,
                "sum_Mr_tot_kNm_m": sum_mr_tot,
                "FS_overturning": fs_ot,
                "FS_sliding": fs_sl,
                "eccentricity_m": ecc_m,
                "q_max_kPa": q_max,
                "ot_fs_margin": fs_ot - fs_ot_req,
                "sl_fs_margin": fs_sl - fs_sl_req,
                "bearing_margin_kPa": q_allow_kpa - q_max,
                "governing_ratios": modes,
                "units": {"force": "kN/m", "moment": "kN*m/m", "pressure": "kPa", "length": "m"},
            }
        },
        warnings=warnings,
    )
