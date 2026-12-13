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
