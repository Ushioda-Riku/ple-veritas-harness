"""Hardened Mechanical & Structural verification kernels (ASME B31.3, Goodman, ACI 318-19, Deflection)."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional


@dataclass
class HardenedCheckResult:
    passed: bool
    metrics: Dict[str, float] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    reference: str = ""


NPS_TO_OD_IN: Dict[float, float] = {
    0.5: 0.840, 0.75: 1.050, 1.0: 1.315, 1.25: 1.660, 1.5: 1.900,
    2.0: 2.375, 2.5: 2.875, 3.0: 3.500, 3.5: 4.000, 4.0: 4.500,
    5.0: 5.563, 6.0: 6.625, 8.0: 8.625, 10.0: 10.750, 12.0: 12.750,
}


def asme_b31_3_wall_thickness(
    P_design: float,
    D_od: float,
    S_allow: float,
    E_joint: float = 1.0,
    W_weld: float = 1.0,
    Y_coeff: float = 0.4,
    corrosion_allow: float = 0.0,
    mech_allow: float = 0.0,
    mill_tol: float = 0.125,
    t_nom_selected: Optional[float] = None,
    nps_in: Optional[float] = None,
) -> HardenedCheckResult:
    """ASME B31.3 Sec. 304.1.2 Eq. (3a) with mill tolerance (t+c)/(1-tol), NPS-vs-OD guard, and t < D/6."""
    errors: List[str] = []
    warnings: List[str] = []
    if P_design < 0 or D_od <= 0 or S_allow <= 0:
        raise ValueError("P_design >= 0, D_od > 0, and S_allow > 0 are required.")
    if not (0.0 <= mill_tol < 1.0):
        raise ValueError("mill_tol must be in [0, 1).")

    if nps_in is not None and nps_in in NPS_TO_OD_IN:
        expected_od = NPS_TO_OD_IN[nps_in]
        if abs(D_od - expected_od) > 1e-3:
            errors.append(f"NPS-vs-OD mismatch: NPS {nps_in} has true OD={expected_od:.3f} in (got D_od={D_od:.3f} in).")
    elif D_od in NPS_TO_OD_IN and D_od <= 12.0:
        warnings.append(f"D_od={D_od} matches an NPS <= 12; verify true OD (NPS {D_od} -> {NPS_TO_OD_IN[D_od]} in).")

    t_pressure = (P_design * D_od) / (2.0 * (S_allow * E_joint * W_weld + P_design * Y_coeff))
    c_total = corrosion_allow + mech_allow
    t_m = t_pressure + c_total
    t_nom_req = t_m / (1.0 - mill_tol)

    if t_pressure >= D_od / 6.0 or (P_design / (S_allow * E_joint)) >= 0.385:
        errors.append(f"Thick-wall regime (t={t_pressure:.4f} >= D/6={D_od/6.0:.4f} or P/(SE)>=0.385): Eq. (3a) invalid.")
    if t_nom_selected is not None and t_nom_selected < t_nom_req - 1e-9:
        errors.append(f"Selected t_nom={t_nom_selected:.4f} < required t_nom_req={t_nom_req:.4f} (mill_tol={mill_tol*100:.1f}%).")

    return HardenedCheckResult(
        passed=len(errors) == 0,
        metrics={
            "t_pressure": round(t_pressure, 5), "c_total": round(c_total, 5),
            "t_m": round(t_m, 5), "t_nom_req": round(t_nom_req, 5),
            "d_over_6": round(D_od / 6.0, 5), "p_over_se": round(P_design / (S_allow * E_joint), 5),
        },
        warnings=warnings, errors=errors, reference="ASME B31.3 Sec. 304.1.2 Eq. (3a)",
    )


def shaft_goodman_fatigue(
    d_outer: float, M_a: float, M_m: float, T_a: float, T_m: float,
    Sy: float, Sut: float, Se: float, d_inner: float = 0.0,
    Kf: float = 1.0, Kfs: float = 1.0, F_a: float = 0.0, F_m: float = 0.0,
    n_f_req: float = 1.5, n_y_req: float = 1.5,
) -> HardenedCheckResult:
    """Von Mises alternating/mean stresses + Modified Goodman fatigue n_f + Langer yield n_y."""
    if d_outer <= 0 or d_inner < 0 or d_inner >= d_outer:
        raise ValueError("Require d_outer > d_inner >= 0.")
    if min(Sy, Sut, Se) <= 0:
        raise ValueError("Material strengths Sy, Sut, Se must be positive.")

    z_bend = math.pi * (d_outer**4 - d_inner**4) / (32.0 * d_outer)
    z_tors = math.pi * (d_outer**4 - d_inner**4) / (16.0 * d_outer)
    area = math.pi * (d_outer**2 - d_inner**2) / 4.0

    sig_ba, sig_bm = M_a / z_bend, M_m / z_bend
    tau_ta, tau_tm = T_a / z_tors, T_m / z_tors
    sig_aa, sig_am = F_a / area, F_m / area

    sig_a_vm = math.sqrt((Kf * sig_ba + Kf * sig_aa / 0.85) ** 2 + 3.0 * (Kfs * tau_ta) ** 2)
    sig_m_norm = Kf * (sig_bm + sig_am)
    sig_m_vm = math.sqrt(sig_m_norm**2 + 3.0 * (Kfs * tau_tm) ** 2)
    sig_m_goodman = math.sqrt(max(0.0, sig_m_norm) ** 2 + 3.0 * (Kfs * tau_tm) ** 2)

    inv_nf = (sig_a_vm / Se) + (sig_m_goodman / Sut)
    n_f = (1.0 / inv_nf) if inv_nf > 0 else float("inf")
    n_y = (Sy / (sig_a_vm + sig_m_vm)) if (sig_a_vm + sig_m_vm) > 0 else float("inf")

    errors: List[str] = []
    if n_f < n_f_req:
        errors.append(f"Modified Goodman n_f={n_f:.3f} < required {n_f_req:.2f}.")
    if n_y < n_y_req:
        errors.append(f"Langer first-cycle yield n_y={n_y:.3f} < required {n_y_req:.2f}.")

    return HardenedCheckResult(
        passed=len(errors) == 0,
        metrics={"sigma_a_vm": round(sig_a_vm, 3), "sigma_m_vm": round(sig_m_vm, 3), "n_f": round(n_f, 4), "n_y": round(n_y, 4)},
        errors=errors, reference="Shigley Von Mises / Modified Goodman & Langer",
    )


def aci_318_rc_beam_flexure_and_ld(
    b_in: float, d_in: float, fc_psi: float, fy_psi: float, As_in2: float, Mu_kip_ft: float,
    dt_in: Optional[float] = None, db_in: float = 0.75, cb_in: float = 1.5, Ktr_in: float = 0.0,
    lam: float = 1.0, psi_t: float = 1.0, psi_e: float = 1.0, psi_s: float = 1.0, psi_g: float = 1.0,
    l_d_provided_in: Optional[float] = None,
) -> HardenedCheckResult:
    """ACI 318-19 RC beam flexure (psi-only sqrt(fc'), Table 21.2.2 phi, As_min) + Sec. 25.4.2.4 l_d."""
    if fc_psi < 1000.0 or fy_psi < 20000.0:
        raise ValueError("ACI 318 empirical equations require fc_psi and fy_psi in psi (not ksi).")
    if min(b_in, d_in, As_in2, db_in) <= 0:
        raise ValueError("b_in, d_in, As_in2, and db_in must be positive.")

    dt = dt_in if dt_in is not None else d_in
    Es_psi = 29_000_000.0
    beta1 = max(0.65, min(0.85, 0.85 - 0.05 * (fc_psi - 4000.0) / 1000.0))
    a_in = (As_in2 * fy_psi) / (0.85 * fc_psi * b_in)
    c_in = a_in / beta1
    eps_t = 0.003 * (dt - c_in) / c_in
    eps_ty = fy_psi / Es_psi

    phi = max(0.65, min(0.90, 0.65 + 0.25 * (eps_t - eps_ty) / 0.003))
    Mn_kip_ft = As_in2 * fy_psi * (d_in - 0.5 * a_in) / 12000.0
    phi_Mn_kip_ft = phi * Mn_kip_ft
    As_min = max((3.0 * math.sqrt(fc_psi)) / fy_psi, 200.0 / fy_psi) * b_in * d_in

    sqrt_fc_ld = min(100.0, math.sqrt(fc_psi))
    conf = min(2.5, (cb_in + Ktr_in) / db_in)
    if conf <= 0:
        raise ValueError("(cb_in + Ktr_in) / db_in must be positive.")
    psi_te = min(1.7, psi_t * psi_e)
    l_d_req_in = max(12.0, (3.0 / 40.0) * (fy_psi / (lam * sqrt_fc_ld)) * ((psi_te * psi_s * psi_g) / conf) * db_in)

    errors: List[str] = []
    if phi_Mn_kip_ft < Mu_kip_ft - 1e-9:
        errors.append(f"Flexural capacity phi*Mn={phi_Mn_kip_ft:.2f} kip-ft < Mu={Mu_kip_ft:.2f} kip-ft.")
    if As_in2 < As_min - 1e-9:
        errors.append(f"As={As_in2:.3f} in^2 < As_min={As_min:.3f} in^2.")
    if eps_t < eps_ty + 0.003 - 1e-9:
        errors.append(f"Net tensile strain eps_t={eps_t:.5f} < tension-controlled limit {eps_ty + 0.003:.5f}.")
    if l_d_provided_in is not None and l_d_provided_in < l_d_req_in - 1e-9:
        errors.append(f"Provided l_d={l_d_provided_in:.2f} in < required l_d={l_d_req_in:.2f} in.")

    return HardenedCheckResult(
        passed=len(errors) == 0,
        metrics={
            "beta1": round(beta1, 4), "a_in": round(a_in, 4), "c_in": round(c_in, 4),
            "eps_t": round(eps_t, 5), "phi": round(phi, 4), "Mn_kip_ft": round(Mn_kip_ft, 2),
            "phi_Mn_kip_ft": round(phi_Mn_kip_ft, 2), "As_min_in2": round(As_min, 3), "l_d_req_in": round(l_d_req_in, 2),
        },
        errors=errors, reference="ACI 318-19 Sec. 9.3.3.1, 9.6.1.2, Table 21.2.2, Ch. 22, Sec. 25.4.2.4",
    )


def serviceability_deflection_check(
    span_ft: float, E_ksi: float, I_eff_in4: float,
    w_dead_klf: float = 0.0, w_live_klf: float = 0.0, P_dead_kip: float = 0.0, P_live_kip: float = 0.0,
    support: Literal["simply_supported", "cantilever", "fixed_fixed"] = "simply_supported",
    live_limit_ratio: float = 360.0, total_limit_ratio: float = 240.0, creep_lambda: float = 0.0,
) -> HardenedCheckResult:
    """Unfactored serviceability deflection check with strict 12^3 = 1728 USCS unit conversion."""
    if min(span_ft, E_ksi, I_eff_in4) <= 0:
        raise ValueError("span_ft, E_ksi, and I_eff_in4 must be positive.")

    c_udl = {"simply_supported": 5.0 / 384.0, "cantilever": 1.0 / 8.0, "fixed_fixed": 1.0 / 384.0}[support]
    c_pt = {"simply_supported": 1.0 / 48.0, "cantilever": 1.0 / 3.0, "fixed_fixed": 1.0 / 192.0}[support]

    def _delta_in(w_klf: float, p_kip: float) -> float:
        return (c_udl * w_klf * (span_ft**4) + c_pt * p_kip * (span_ft**3)) * 1728.0 / (E_ksi * I_eff_in4)

    L_in = span_ft * 12.0
    delta_dead = _delta_in(w_dead_klf, P_dead_kip)
    delta_live = _delta_in(w_live_klf, P_live_kip)
    delta_total = delta_dead * (1.0 + creep_lambda) + delta_live
    limit_live = L_in / live_limit_ratio
    limit_total = L_in / total_limit_ratio

    errors: List[str] = []
    if delta_live > limit_live + 1e-9:
        errors.append(f"Live deflection {delta_live:.4f} in > L/{int(live_limit_ratio)} ({limit_live:.4f} in).")
    if delta_total > limit_total + 1e-9:
        errors.append(f"Total deflection {delta_total:.4f} in > L/{int(total_limit_ratio)} ({limit_total:.4f} in).")

    return HardenedCheckResult(
        passed=len(errors) == 0,
        metrics={
            "delta_dead_in": round(delta_dead, 4), "delta_live_in": round(delta_live, 4),
            "delta_total_in": round(delta_total, 4), "limit_live_in": round(limit_live, 4),
            "limit_total_in": round(limit_total, 4),
            "actual_L_over_delta_live": round(L_in / delta_live, 1) if delta_live > 0 else float("inf"),
        },
        errors=errors, reference="IBC Table 1604.3 / ASCE 7 Serviceability (Unfactored Service Loads)",
    )


def _check_finite(**vals: float) -> None:
    for k, v in vals.items():
        if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v):
            raise ValueError(f"{k} must be a finite number (got {v!r}).")


def _check_pos(**vals: float) -> None:
    _check_finite(**vals)
    for k, v in vals.items():
        if v <= 0.0:
            raise ValueError(f"{k} must be > 0 (got {v}).")


def _check_nonneg(**vals: float) -> None:
    _check_finite(**vals)
    for k, v in vals.items():
        if v < 0.0:
            raise ValueError(f"{k} must be >= 0 (got {v}).")


def _colebrook_darcy(re: float, rel_rough: float) -> float:
    if re < 2300.0:
        return 64.0 / max(re, 1e-9)
    f = 0.25 / (math.log10(rel_rough / 3.7 + 5.74 / (re ** 0.9)) ** 2)
    for _ in range(12):
        f = (-2.0 * math.log10(rel_rough / 3.7 + 2.51 / (re * math.sqrt(f)))) ** -2
    return f


def ashrae_hvac_coil_and_duct(
    cfm: float,
    dh_btu_lb: float,
    dt_db_f: float,
    gpm: float,
    dt_w_f: float,
    duct_w_in: float,
    duct_h_in: float,
    length_ft: float,
    roughness_ft: float = 0.0005,
    sum_k: float = 0.0,
    max_dp_iwg: float = 1.0,
    max_vel_fpm: float = 2000.0,
    rho_ratio: float = 1.0,
    balance_tol: float = 0.05,
) -> HardenedCheckResult:
    """ASHRAE air/water coil balance + Huebscher equivalent diameter & Darcy duct dP."""
    _check_pos(
        cfm=cfm, dh_btu_lb=dh_btu_lb, gpm=gpm, dt_w_f=dt_w_f,
        duct_w_in=duct_w_in, duct_h_in=duct_h_in, length_ft=length_ft,
        max_dp_iwg=max_dp_iwg, max_vel_fpm=max_vel_fpm, rho_ratio=rho_ratio,
    )
    _check_nonneg(dt_db_f=dt_db_f, roughness_ft=roughness_ft, sum_k=sum_k, balance_tol=balance_tol)

    q_air_tot = 4.5 * rho_ratio * cfm * dh_btu_lb
    q_air_sen = 1.08 * rho_ratio * cfm * dt_db_f
    shr = q_air_sen / q_air_tot
    q_water = 500.0 * gpm * dt_w_f
    bal_err = abs(q_air_tot - q_water) / max(q_air_tot, q_water)

    area_ft2 = (duct_w_in * duct_h_in) / 144.0
    vel_fpm = cfm / area_ft2
    vel_fps = vel_fpm / 60.0
    de_in = 1.30 * ((duct_w_in * duct_h_in) ** 0.625) / ((duct_w_in + duct_h_in) ** 0.25)
    de_ft = de_in / 12.0

    rho_air = 0.075 * rho_ratio
    nu_air = 1.63e-4 / rho_ratio
    re = (vel_fps * de_ft) / nu_air
    f_d = _colebrook_darcy(re, roughness_ft / de_ft)
    vp_iwg = (rho_air * (vel_fps ** 2)) / (2.0 * 32.174 * 5.202)
    dp_iwg = (f_d * (length_ft / de_ft) + sum_k) * vp_iwg

    gov_ratio = max(dp_iwg / max_dp_iwg, vel_fpm / max_vel_fpm)
    errors: List[str] = []
    if shr > 1.0 + 1e-6:
        errors.append(f"Unphysical SHR={shr:.3f} > 1.0 (sensible Q exceeds total Q).")
    if bal_err > balance_tol:
        errors.append(f"Coil energy imbalance {bal_err*100:.2f}% > {balance_tol*100:.1f}%.")
    if dp_iwg > max_dp_iwg + 1e-9:
        errors.append(f"Duct dP={dp_iwg:.4f} in.w.g. > max {max_dp_iwg:.4f} in.w.g.")
    if vel_fpm > max_vel_fpm + 1e-9:
        errors.append(f"Duct velocity {vel_fpm:.1f} fpm > max {max_vel_fpm:.1f} fpm.")

    details: Dict[str, object] = {
        "q_air_tot_btuh": round(q_air_tot, 1),
        "q_air_sen_btuh": round(q_air_sen, 1),
        "q_water_btuh": round(q_water, 1),
        "shr": round(shr, 4),
        "balance_err_pct": round(bal_err * 100.0, 2),
        "de_in": round(de_in, 3),
        "vel_fpm": round(vel_fpm, 1),
        "re": round(re, 1),
        "f_darcy": round(f_d, 5),
        "dp_iwg": round(dp_iwg, 4),
        "governing_ratio": round(gov_ratio, 4),
        "margin": round(1.0 - gov_ratio, 4),
        "units": {"Q": "BTU/hr", "De": "in", "V": "fpm", "dP": "in. w.g.", "margin": "ratio"},
    }
    return HardenedCheckResult(
        passed=len(errors) == 0,
        metrics={"details": details, **details},  # type: ignore[arg-type]
        errors=errors,
        reference="ASHRAE Fundamentals Ch. 1 & Ch. 21",
    )


def asme_b31_3_thermal_expansion(
    D_od_in: float,
    L_run_ft: float,
    L_leg_ft: float,
    dT_f: float,
    alpha_in_in_f: float,
    Ec_psi: float,
    Sc_psi: float,
    Sh_psi: float,
    SL_psi: float = 0.0,
    f_cycle: float = 1.0,
    sif_i: float = 1.0,
    nps_in: Optional[float] = None,
) -> HardenedCheckResult:
    """ASME B31.3 Sec. 302.3.5 (Eq. 1a/1b) & 319.4.4 guided-cantilever thermal expansion check."""
    _check_pos(
        D_od_in=D_od_in, L_run_ft=L_run_ft, L_leg_ft=L_leg_ft,
        alpha_in_in_f=alpha_in_in_f, Ec_psi=Ec_psi, Sc_psi=Sc_psi,
        Sh_psi=Sh_psi, f_cycle=f_cycle, sif_i=sif_i,
    )
    _check_finite(dT_f=dT_f)
    _check_nonneg(SL_psi=SL_psi)

    errors: List[str] = []
    if nps_in is not None and nps_in in NPS_TO_OD_IN and abs(D_od_in - NPS_TO_OD_IN[nps_in]) > 1e-3:
        errors.append(
            f"NPS-vs-OD mismatch: NPS {nps_in} has OD={NPS_TO_OD_IN[nps_in]:.3f} in (got {D_od_in:.3f} in)."
        )

    delta_in = alpha_in_in_f * (L_run_ft * 12.0) * abs(dT_f)
    if SL_psi > Sh_psi:
        errors.append(f"Sustained stress SL={SL_psi:.1f} psi > Sh={Sh_psi:.1f} psi (ASME B31.3 302.3.5(c)).")
        sa_psi, sa_eq = f_cycle * (1.25 * Sc_psi + 0.25 * Sh_psi), "1a"
    elif SL_psi > 0.0:
        sa_psi, sa_eq = f_cycle * (1.25 * (Sc_psi + Sh_psi) - SL_psi), "1b"
    else:
        sa_psi, sa_eq = f_cycle * (1.25 * Sc_psi + 0.25 * Sh_psi), "1a"

    l_leg_in = L_leg_ft * 12.0
    se_psi = sif_i * (3.0 * Ec_psi * D_od_in * delta_in) / (l_leg_in ** 2)
    l_leg_min_ft = math.sqrt((3.0 * Ec_psi * D_od_in * delta_in * sif_i) / sa_psi) / 12.0
    gov_ratio = se_psi / sa_psi
    margin_psi = sa_psi - se_psi
    if se_psi > sa_psi + 1e-9:
        errors.append(f"Expansion stress SE={se_psi:.1f} psi > SA={sa_psi:.1f} psi (min L_leg={l_leg_min_ft:.2f} ft).")

    details: Dict[str, object] = {
        "delta_in": round(delta_in, 4),
        "sa_psi": round(sa_psi, 1),
        "sa_eq": sa_eq,
        "se_psi": round(se_psi, 1),
        "l_leg_min_ft": round(l_leg_min_ft, 3),
        "governing_ratio": round(gov_ratio, 4),
        "margin": round(margin_psi, 1),
        "units": {"delta": "in", "stress": "psi", "L_leg": "ft", "margin": "psi"},
    }
    return HardenedCheckResult(
        passed=len(errors) == 0,
        metrics={"details": details, **details},  # type: ignore[arg-type]
        errors=errors,
        reference="ASME B31.3 Sec. 302.3.5 & 319.4.4",
    )


def aisc_360_conn_and_pm(
    Pr_kip: float,
    Pc_kip: float,
    Mrx_kft: float,
    Mcx_kft: float,
    Mry_kft: float = 0.0,
    Mcy_kft: float = 1.0,
    bolt_vu_kip: float = 0.0,
    n_bolts: int = 0,
    db_in: float = 0.75,
    Fnv_ksi: float = 54.0,
    n_shear_planes: int = 1,
    Lc_in: float = 1.25,
    t_pl_in: float = 0.5,
    Fu_ksi: float = 65.0,
    weld_vu_kip: float = 0.0,
    weld_w_in: float = 0.0,
    weld_L_in: float = 0.0,
    Fexx_ksi: float = 70.0,
) -> HardenedCheckResult:
    """AISC 360 Ch. H1-1a/b P-M interaction + Ch. J3 bolt shear/bearing & Ch. J2.4 fillet weld."""
    _check_pos(Pc_kip=Pc_kip, Mcx_kft=Mcx_kft, Mcy_kft=Mcy_kft)
    _check_finite(
        Pr_kip=Pr_kip, Mrx_kft=Mrx_kft, Mry_kft=Mry_kft,
        bolt_vu_kip=bolt_vu_kip, weld_vu_kip=weld_vu_kip,
    )
    errors: List[str] = []

    rp = abs(Pr_kip) / Pc_kip
    rm = abs(Mrx_kft) / Mcx_kft + abs(Mry_kft) / Mcy_kft
    if rp >= 0.2:
        pm_ir, pm_eq = rp + (8.0 / 9.0) * rm, "H1-1a"
    else:
        pm_ir, pm_eq = 0.5 * rp + rm, "H1-1b"
    if pm_ir > 1.0 + 1e-9:
        errors.append(f"AISC {pm_eq} P-M interaction {pm_ir:.4f} > 1.0.")

    bolt_cap_kip, bolt_ir = 0.0, 0.0
    if n_bolts > 0 or abs(bolt_vu_kip) > 0:
        _check_pos(
            n_bolts=n_bolts, db_in=db_in, Fnv_ksi=Fnv_ksi,
            n_shear_planes=n_shear_planes, Lc_in=Lc_in, t_pl_in=t_pl_in, Fu_ksi=Fu_ksi,
        )
        ab = 0.25 * math.pi * (db_in ** 2)
        phi_rn_shear = 0.75 * Fnv_ksi * ab * n_shear_planes
        phi_rn_brg = 0.75 * min(1.2 * Lc_in * t_pl_in * Fu_ksi, 2.4 * db_in * t_pl_in * Fu_ksi)
        bolt_cap_kip = n_bolts * min(phi_rn_shear, phi_rn_brg)
        bolt_ir = abs(bolt_vu_kip) / bolt_cap_kip
        if bolt_ir > 1.0 + 1e-9:
            errors.append(f"Bolt demand {abs(bolt_vu_kip):.2f} kip > capacity {bolt_cap_kip:.2f} kip (IR={bolt_ir:.3f}).")

    weld_cap_kip, weld_ir = 0.0, 0.0
    if weld_L_in > 0 or abs(weld_vu_kip) > 0:
        _check_pos(weld_w_in=weld_w_in, weld_L_in=weld_L_in, Fexx_ksi=Fexx_ksi)
        weld_cap_kip = 0.75 * (0.60 * Fexx_ksi) * (0.707 * weld_w_in * weld_L_in)
        weld_ir = abs(weld_vu_kip) / weld_cap_kip
        if weld_ir > 1.0 + 1e-9:
            errors.append(f"Weld demand {abs(weld_vu_kip):.2f} kip > capacity {weld_cap_kip:.2f} kip (IR={weld_ir:.3f}).")

    gov_ratio = max(pm_ir, bolt_ir, weld_ir)
    details: Dict[str, object] = {
        "pm_eq": pm_eq,
        "pm_ir": round(pm_ir, 4),
        "bolt_cap_kip": round(bolt_cap_kip, 2),
        "bolt_ir": round(bolt_ir, 4),
        "weld_cap_kip": round(weld_cap_kip, 2),
        "weld_ir": round(weld_ir, 4),
        "governing_ratio": round(gov_ratio, 4),
        "margin": round(1.0 - gov_ratio, 4),
        "units": {"force": "kip", "moment": "kip-ft", "stress": "ksi", "length": "in", "margin": "ratio"},
    }
    return HardenedCheckResult(
        passed=len(errors) == 0,
        metrics={"details": details, **details},  # type: ignore[arg-type]
        errors=errors,
        reference="AISC 360 Ch. H1-1, J2.4, J3.6, J3.10",
    )
