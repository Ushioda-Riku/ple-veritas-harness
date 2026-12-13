"""Zero-mock, textbook-grounded Mechanical & Structural engineering checks.

Designed for PLE verification workflows: strict unit boundaries, explicit code
clauses, regime guards, and safe mathematical limits (Cr -> 1, d -> e, dT1 -> dT2).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal

G_STD = 9.80665  # m/s^2


@dataclass(frozen=True)
class CheckResult:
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


# 1. FIRE SIMULATION / LES MESH & THERMAL TRANSIENT VALIDATION

def les_fire_mesh_check(
    q_dot_kw: float,
    dx_m: float,
    u_max_ms: float,
    dt_s: float,
    *,
    rho_inf: float = 1.204,
    cp_kj_kgk: float = 1.005,
    t_inf_k: float = 293.15,
    g: float = 9.81,
    d_burner_m: float | None = None,
    cfl_limit: float = 0.8,
) -> CheckResult:
    """Validate FDS/LES characteristic fire diameter D*, D*/dx in [4, 16], and CFL."""
    if q_dot_kw <= 0 or dx_m <= 0 or dt_s <= 0 or u_max_ms < 0:
        raise ValueError("q_dot_kw, dx_m, dt_s must be > 0 and u_max_ms >= 0.")

    d_star = (q_dot_kw / (rho_inf * cp_kj_kgk * t_inf_k * math.sqrt(g))) ** 0.4
    ratio = d_star / dx_m
    cfl = u_max_ms * dt_s / dx_m
    dt_max_stable = cfl_limit * dx_m / u_max_ms if u_max_ms > 0 else math.inf

    warnings: list[str] = []
    q_star = (d_star / d_burner_m) ** 2.5 if (d_burner_m and d_burner_m > 0) else None

    mesh_ok = 4.0 <= ratio <= 16.0
    cfl_ok = cfl <= cfl_limit
    if ratio < 4.0:
        warnings.append(f"Under-resolved LES mesh: D*/dx={ratio:.2f} < 4 (NUREG-1824 coarse floor).")
    elif ratio > 16.0:
        warnings.append(f"Over-resolved LES mesh: D*/dx={ratio:.2f} > 16 (exceeds NUREG-1824 fine bound).")
    if not cfl_ok:
        warnings.append(f"CFL instability: CFL={cfl:.3f} > {cfl_limit:.2f} (dt must be <= {dt_max_stable:.4f} s).")

    status: Literal["PASS", "FAIL"] = "PASS" if (mesh_ok and cfl_ok) else "FAIL"
    governing = "cfl_stability" if not cfl_ok else ("mesh_resolution" if not mesh_ok else "ok")
    dcr = max(cfl / cfl_limit, 4.0 / ratio if ratio < 4.0 else (ratio / 16.0 if ratio > 16.0 else 0.0))

    return CheckResult(
        check_name="LES Fire Mesh & CFL",
        code_ref="NUREG-1824 / FDS User Guide",
        demand=cfl,
        capacity=cfl_limit,
        unit="dimensionless",
        dcr=dcr,
        status=status,
        governing_mode=governing,
        intermediates={
            "D_star_m": d_star,
            "D_star_over_dx": ratio,
            "CFL": cfl,
            "dt_max_stable_s": dt_max_stable,
            "Q_star": q_star,
        },
        warnings=warnings,
    )


def iso834_furnace_temp_c(time_min: float, t0_c: float = 20.0) -> float:
    """ISO 834 cellulosic standard fire curve (time strictly in minutes)."""
    if time_min < 0:
        raise ValueError("time_min must be >= 0.")
    return t0_c + 345.0 * math.log10(8.0 * time_min + 1.0)


def fire_barrier_unexposed_check(
    t_initial_c: float,
    sensor_temps_c: list[float],
    *,
    duration_min: float = 60.0,
    avg_limit_delta_c: float = 140.0,
    max_limit_delta_c: float = 180.0,
) -> CheckResult:
    """ISO 834 / ASTM E119 unexposed-face insulation criteria (both avg and single-point)."""
    if not sensor_temps_c:
        raise ValueError("sensor_temps_c must be non-empty.")

    deltas = [t - t_initial_c for t in sensor_temps_c]
    dt_avg = sum(deltas) / len(deltas)
    dt_max = max(deltas)

    dcr_avg = dt_avg / avg_limit_delta_c
    dcr_max = dt_max / max_limit_delta_c
    governing = "single_point_max" if dcr_max >= dcr_avg else "average_rise"
    dcr = max(dcr_avg, dcr_max)

    return CheckResult(
        check_name="Fire Barrier Unexposed Face",
        code_ref="ISO 834 / ASTM E119",
        demand=dt_max if governing == "single_point_max" else dt_avg,
        capacity=max_limit_delta_c if governing == "single_point_max" else avg_limit_delta_c,
        unit="degC",
        dcr=dcr,
        status="PASS" if dcr <= 1.0 else "FAIL",
        governing_mode=governing,
        intermediates={
            "delta_T_avg_C": dt_avg,
            "delta_T_max_C": dt_max,
            "dcr_avg": dcr_avg,
            "dcr_max": dcr_max,
            "iso834_furnace_C": iso834_furnace_temp_c(duration_min, t_initial_c),
        },
    )


# 2. COOLING WATER, HEAT EXCHANGERS, NPSH, TANKS/VESSELS & NIST HB 135 LCC

def cooling_water_flush_check(
    flow_m3s: float,
    inner_diameter_m: float,
    min_velocity_ms: float = 1.5,
) -> CheckResult:
    """Verify cooling-water pipe flushing velocity >= 1.5 m/s using actual ID."""
    if flow_m3s < 0 or inner_diameter_m <= 0 or min_velocity_ms <= 0:
        raise ValueError("flow_m3s >= 0 and inner_diameter_m, min_velocity_ms > 0 required.")
    area = 0.25 * math.pi * inner_diameter_m ** 2
    vel = flow_m3s / area
    dcr = min_velocity_ms / vel if vel > 0 else math.inf
    return CheckResult(
        check_name="Cooling-Water Flushing Velocity",
        code_ref="ASHRAE / Industrial Flushing Practice",
        demand=min_velocity_ms,
        capacity=vel,
        unit="m/s",
        dcr=dcr,
        status="PASS" if vel >= min_velocity_ms else "FAIL",
        governing_mode="minimum_scour_velocity",
        intermediates={"velocity_ms": vel, "area_m2": area, "q_min_m3s": min_velocity_ms * area},
    )


def hx_lmtd_ntu(
    m_dot_h: float,
    cp_h: float,
    t_h_in: float,
    m_dot_c: float,
    cp_c: float,
    t_c_in: float,
    ua_w_k: float,
    arrangement: Literal["counterflow", "parallel"] = "counterflow",
    f_corr: float = 1.0,
) -> dict[str, float]:
    """Solve heat exchanger via e-NTU (safe Cr -> 1 limit) and LMTD cross-check."""
    if min(m_dot_h, cp_h, m_dot_c, cp_c, ua_w_k) <= 0 or not (0.0 < f_corr <= 1.0):
        raise ValueError("Positive thermal/flow inputs and 0 < f_corr <= 1 required.")
    if t_h_in <= t_c_in:
        raise ValueError("Hot inlet must exceed cold inlet (t_h_in > t_c_in).")

    c_h, c_c = m_dot_h * cp_h, m_dot_c * cp_c
    c_min, c_max = min(c_h, c_c), max(c_h, c_c)
    c_r = c_min / c_max
    ntu = (ua_w_k * f_corr) / c_min

    if arrangement == "counterflow":
        if abs(1.0 - c_r) < 1e-9:
            eps = ntu / (1.0 + ntu)
        else:
            exp_term = math.exp(-ntu * (1.0 - c_r))
            eps = (1.0 - exp_term) / (1.0 - c_r * exp_term)
    elif arrangement == "parallel":
        eps = (1.0 - math.exp(-ntu * (1.0 + c_r))) / (1.0 + c_r)
    else:
        raise ValueError(f"Unsupported arrangement: {arrangement}")

    q_w = eps * c_min * (t_h_in - t_c_in)
    t_h_out = t_h_in - q_w / c_h
    t_c_out = t_c_in + q_w / c_c

    dt1, dt2 = (t_h_in - t_c_out, t_h_out - t_c_in) if arrangement == "counterflow" else (t_h_in - t_c_in, t_h_out - t_c_out)
    if dt1 <= 0 or dt2 <= 0:
        raise ValueError("Temperature cross detected (non-positive terminal delta-T).")
    lmtd = dt1 if abs(dt1 - dt2) / max(dt1, dt2) < 1e-9 else (dt1 - dt2) / math.log(dt1 / dt2)

    return {
        "Q_W": q_w,
        "Q_lmtd_check_W": ua_w_k * f_corr * lmtd,
        "T_h_out": t_h_out,
        "T_c_out": t_c_out,
        "C_min": c_min,
        "C_r": c_r,
        "NTU": ntu,
        "effectiveness": eps,
        "LMTD": lmtd,
    }


def npsh_check(
    p_surf_pa: float,
    p_vapor_pa: float,
    z_surf_m: float,
    z_pump_m: float,
    h_loss_suction_m: float,
    rho_kg_m3: float,
    npsh_r_m: float,
    margin_m: float = 0.5,
) -> CheckResult:
    """Evaluate NPSHa vs NPSHr + margin (flooded: z_surf > z_pump; lift: z_surf < z_pump)."""
    if rho_kg_m3 <= 0 or npsh_r_m < 0 or h_loss_suction_m < 0:
        raise ValueError("rho > 0 and npsh_r, h_loss_suction >= 0 required.")
    npsh_a = (p_surf_pa - p_vapor_pa) / (rho_kg_m3 * G_STD) + (z_surf_m - z_pump_m) - h_loss_suction_m
    req = npsh_r_m + margin_m
    dcr = req / npsh_a if npsh_a > 0 else math.inf
    return CheckResult(
        check_name="Pump NPSH Cavitation Margin",
        code_ref="HI 9.6.1 / Pump Hydraulics",
        demand=req,
        capacity=npsh_a,
        unit="m",
        dcr=dcr,
        status="PASS" if npsh_a >= req else "FAIL",
        governing_mode="cavitation_margin",
        intermediates={"NPSHa_m": npsh_a, "NPSHr_m": npsh_r_m, "static_suction_m": z_surf_m - z_pump_m},
    )


def api653_shell_check(
    d_m: float,
    h_m: float,
    sg: float,
    s_mpa: float,
    e_joint: float,
    t_act_mm: float,
    t_prev_mm: float,
    dt_years: float,
    *,
    mode: Literal["course", "local"] = "course",
    t_init_mm: float | None = None,
    age_years: float | None = None,
) -> CheckResult:
    """API 653 4.3.3.1 SI shell minimum thickness, corrosion rate, and remaining life."""
    if min(d_m, h_m, sg, s_mpa, e_joint, dt_years) <= 0:
        raise ValueError("Positive geometry, stress, efficiency, and time delta required.")
    if d_m > 61.0:
        return CheckResult(
            "API 653 Shell Thickness", "API 653 4.3.3.1", 0.0, t_act_mm, "mm",
            math.inf, "INVALID_REGIME", "diameter_exceeds_61m_200ft",
            warnings=["API 653 4.3.3.1 1-foot method is limited to D <= 200 ft (61 m)."],
        )

    h_eff = max(h_m - 0.3, 0.0) if mode == "course" else h_m
    t_calc = (4.9 * h_eff * d_m * sg) / (s_mpa * e_joint)
    t_min = max(t_calc, 2.5)

    cr_st = max((t_prev_mm - t_act_mm) / dt_years, 0.0)
    cr_lt = max((t_init_mm - t_act_mm) / age_years, 0.0) if (t_init_mm and age_years and age_years > 0) else 0.0
    cr = max(cr_st, cr_lt)
    rem_life = (t_act_mm - t_min) / cr if cr > 0 else math.inf
    next_ut_yr = min(rem_life / 4.0, 15.0) if math.isfinite(rem_life) else 15.0
    dcr = t_min / t_act_mm if t_act_mm > 0 else math.inf

    return CheckResult(
        check_name=f"API 653 Shell ({mode})",
        code_ref="API 653 4.3.3.1(a)" if mode == "course" else "API 653 4.3.3.1(b)",
        demand=t_min,
        capacity=t_act_mm,
        unit="mm",
        dcr=dcr,
        status="PASS" if t_act_mm >= t_min else "FAIL",
        governing_mode="shell_hoop_retirement",
        intermediates={
            "t_calc_mm": t_calc,
            "t_min_mm": t_min,
            "CR_st_mm_yr": cr_st,
            "CR_lt_mm_yr": cr_lt,
            "CR_gov_mm_yr": cr,
            "remaining_life_yr": rem_life,
            "max_ut_interval_yr": max(next_ut_yr, 0.0),
        },
    )


def asme_ug27_cylinder(
    p_mpa: float,
    r_nom_mm: float,
    s_mpa: float,
    e_joint: float,
    t_nom_mm: float,
    ca_mm: float,
    liquid_head_mpa: float = 0.0,
) -> CheckResult:
    """ASME BPVC Sec. VIII Div. 1 UG-27(c)(1) cylindrical shell thickness & MAWP."""
    p_tot = p_mpa + liquid_head_mpa
    r_corr = r_nom_mm + ca_mm
    t_net = t_nom_mm - ca_mm
    if p_tot <= 0 or r_corr <= 0 or s_mpa <= 0 or e_joint <= 0:
        raise ValueError("Invalid pressure/geometry/stress inputs.")

    if p_tot > 0.385 * s_mpa * e_joint or t_net > 0.5 * r_corr:
        return CheckResult(
            "ASME VIII UG-27 Cylinder", "ASME VIII Div.1 UG-27(c)(1)", p_tot, 0.385 * s_mpa * e_joint,
            "MPa", math.inf, "INVALID_REGIME", "thick_wall_appendix_1_2_required",
            warnings=["Exceeds thin-wall limit (P > 0.385*S*E or t_net > 0.5*R); use Mandatory App. 1-2."],
        )

    t_min = (p_tot * r_corr) / (s_mpa * e_joint - 0.6 * p_tot)
    mawp = (s_mpa * e_joint * t_net) / (r_corr + 0.6 * t_net) if t_net > 0 else 0.0
    dcr = t_min / t_net if t_net > 0 else math.inf

    return CheckResult(
        check_name="ASME VIII UG-27 Cylinder",
        code_ref="ASME VIII Div.1 UG-27(c)(1)",
        demand=t_min,
        capacity=max(t_net, 0.0),
        unit="mm",
        dcr=dcr,
        status="PASS" if t_net >= t_min else "FAIL",
        governing_mode="circumferential_hoop_stress",
        intermediates={"P_total_MPa": p_tot, "R_corroded_mm": r_corr, "t_net_mm": t_net, "MAWP_MPa": mawp},
    )


def upw_star(years: int, discount_rate: float, escalation_rate: float = 0.0) -> float:
    """NIST Handbook 135 Modified Uniform Present Worth factor UPW* (safe d == e limit)."""
    if years <= 0:
        raise ValueError("years must be >= 1.")
    if abs(discount_rate - escalation_rate) < 1e-12:
        return float(years)
    ratio = (1.0 + escalation_rate) / (1.0 + discount_rate)
    return ((1.0 + escalation_rate) / (discount_rate - escalation_rate)) * (1.0 - ratio ** years)


def nist_hb135_lcc_npv(
    capex: float,
    annual_energy_cost: float,
    annual_om_cost: float,
    evap_m3_yr: float,
    coc: float,
    water_unit_cost: float,
    sewer_unit_cost: float,
    study_years: int,
    discount_rate: float,
    *,
    energy_esc_rate: float = 0.0,
    water_esc_rate: float = 0.0,
    om_esc_rate: float = 0.0,
    drift_m3_yr: float = 0.0,
    salvage_value: float = 0.0,
) -> dict[str, float]:
    """NIST Handbook 135 LCC NPV including cooling-tower CoC blowdown & makeup."""
    if coc <= 1.0:
        raise ValueError("Cycles of concentration (coc) must be > 1.0.")
    if evap_m3_yr < 0 or drift_m3_yr < 0:
        raise ValueError("evap_m3_yr and drift_m3_yr must be >= 0.")

    blowdown_m3 = max((evap_m3_yr - (coc - 1.0) * drift_m3_yr) / (coc - 1.0), 0.0)
    makeup_m3 = evap_m3_yr + blowdown_m3 + drift_m3_yr
    annual_water_sewer_cost = makeup_m3 * water_unit_cost + blowdown_m3 * sewer_unit_cost

    pv_energy = annual_energy_cost * upw_star(study_years, discount_rate, energy_esc_rate)
    pv_water = annual_water_sewer_cost * upw_star(study_years, discount_rate, water_esc_rate)
    pv_om = annual_om_cost * upw_star(study_years, discount_rate, om_esc_rate)
    pv_salvage = salvage_value / ((1.0 + discount_rate) ** study_years)
    npv_lcc = capex + pv_energy + pv_water + pv_om - pv_salvage

    return {
        "NPV_LCC": npv_lcc,
        "PV_CapEx": capex,
        "PV_Energy": pv_energy,
        "PV_Water_Sewer": pv_water,
        "PV_OM": pv_om,
        "PV_Salvage": pv_salvage,
        "blowdown_m3_yr": blowdown_m3,
        "makeup_m3_yr": makeup_m3,
        "annual_water_sewer_cost": annual_water_sewer_cost,
    }


# 3. STRUCTURAL: ASCE 7-22, DIAPHRAGMS, AISC 360-22, ACI 318-19 & SDI DECK

def asce7_22_load_combos(
    D: float = 0.0,
    L: float = 0.0,
    Lr: float = 0.0,
    S: float = 0.0,
    R: float = 0.0,
    W: float = 0.0,
    Eh: float = 0.0,
    *,
    s_ds: float = 0.0,
    method: Literal["LRFD", "ASD"] = "LRFD",
    live_gt_100psf: bool = False,
) -> dict[str, Any]:
    """Generate ASCE 7-22 LRFD (2.3.1/2.3.6) or ASD (2.4.1/2.4.5) combos with +/- W, Eh, Ev."""
    f1 = 1.0 if live_gt_100psf else 0.5
    Ev = 0.2 * s_ds * D
    combos: dict[str, float] = {}

    if method == "LRFD":
        roof_c = max(0.5 * Lr, 0.3 * S, 0.5 * R)
        roof_p = max(1.6 * Lr, 1.0 * S, 1.6 * R)
        combos["LC1: 1.4D"] = 1.4 * D
        combos["LC2: 1.2D+1.6L+roof"] = 1.2 * D + 1.6 * L + roof_c
        combos["LC3a: 1.2D+roof+f1L"] = 1.2 * D + roof_p + f1 * L
        for sgn, lbl in ((1.0, "+"), (-1.0, "-")):
            combos[f"LC3b({lbl}W): 1.2D+roof{lbl}0.5W"] = 1.2 * D + roof_p + sgn * 0.5 * W
            combos[f"LC4({lbl}W): 1.2D{lbl}1.0W+f1L+roof"] = 1.2 * D + sgn * W + f1 * L + roof_c
            combos[f"LC5({lbl}W): 0.9D{lbl}1.0W"] = 0.9 * D + sgn * W
            combos[f"LC6({lbl}Eh): 1.2D+Ev{lbl}Eh+f1L+0.15S"] = 1.2 * D + Ev + sgn * Eh + f1 * L + 0.15 * S
            combos[f"LC7({lbl}Eh): 0.9D-Ev{lbl}Eh"] = 0.9 * D - Ev + sgn * Eh
    elif method == "ASD":
        roof_p = max(Lr, 0.7 * S, R)
        combos["ASD1: D"] = D
        combos["ASD2: D+L"] = D + L
        combos["ASD3: D+roof"] = D + roof_p
        combos["ASD4: D+0.75L+0.75roof"] = D + 0.75 * L + 0.75 * roof_p
        for sgn, lbl in ((1.0, "+"), (-1.0, "-")):
            combos[f"ASD5({lbl}W): D{lbl}0.6W"] = D + sgn * 0.6 * W
            combos[f"ASD6({lbl}W): D+0.75L{lbl}0.45W+0.75roof"] = D + 0.75 * L + sgn * 0.45 * W + 0.75 * roof_p
            combos[f"ASD7({lbl}W): 0.6D{lbl}0.6W"] = 0.6 * D + sgn * 0.6 * W
            combos[f"ASD8({lbl}Eh): D+0.7Ev{lbl}0.7Eh"] = D + 0.7 * Ev + sgn * 0.7 * Eh
            combos[f"ASD9({lbl}Eh): D+0.525Ev{lbl}0.525Eh+0.75L+0.1S"] = (
                D + 0.525 * Ev + sgn * 0.525 * Eh + 0.75 * L + 0.1 * S
            )
            combos[f"ASD10({lbl}Eh): 0.6D-0.7Ev{lbl}0.7Eh"] = 0.6 * D - 0.7 * Ev + sgn * 0.7 * Eh
    else:
        raise ValueError("method must be 'LRFD' or 'ASD'.")

    gov_max = max(combos.items(), key=lambda kv: kv[1])
    gov_min = min(combos.items(), key=lambda kv: kv[1])
    return {"combos": combos, "max_combo": gov_max[0], "max_val": gov_max[1], "min_combo": gov_min[0], "min_val": gov_min[1]}


def roof_diaphragm_check(
    span_l: float,
    depth_d: float,
    *,
    f_total_wind: float | None = None,
    s_ds: float | None = None,
    ie: float = 1.0,
    w_px: float | None = None,
    f_px_calc: float | None = None,
    unit_shear_cap: float | None = None,
    chord_cap: float | None = None,
) -> dict[str, Any]:
    """Wind/seismic roof-diaphragm unit shear v=V/D, chord T=M/D, and ASCE 7-22 12.10.1.1 Fpx bounds."""
    if span_l <= 0 or depth_d <= 0:
        raise ValueError("span_l and depth_d must be > 0.")

    f_design = 0.0
    f_px_min = f_px_max = f_px_gov = None
    clamped = "none"

    if s_ds is not None and w_px is not None:
        f_px_min = 0.2 * s_ds * ie * w_px
        f_px_max = 0.4 * s_ds * ie * w_px
        raw = f_px_calc if f_px_calc is not None else f_px_min
        if raw < f_px_min:
            f_px_gov, clamped = f_px_min, "clamped_to_min_0.2SdsIeWpx"
        elif raw > f_px_max:
            f_px_gov, clamped = f_px_max, "clamped_to_max_0.4SdsIeWpx"
        else:
            f_px_gov = raw
        f_design = max(f_design, f_px_gov)

    if f_total_wind is not None:
        f_design = max(f_design, f_total_wind)

    v_end = 0.5 * f_design
    unit_shear = v_end / depth_d
    m_max = (f_design * span_l) / 8.0
    chord_force = m_max / depth_d

    return {
        "F_design": f_design,
        "F_px_min": f_px_min,
        "F_px_max": f_px_max,
        "F_px_gov": f_px_gov,
        "F_px_clamp_status": clamped,
        "V_end": v_end,
        "unit_shear_v": unit_shear,
        "M_max": m_max,
        "chord_force_T": chord_force,
        "shear_dcr": unit_shear / unit_shear_cap if unit_shear_cap else None,
        "chord_dcr": chord_force / chord_cap if chord_cap else None,
    }


def aisc360_h1_interaction(
    p_r: float,
    p_c: float,
    m_rx: float,
    m_cx: float,
    m_ry: float = 0.0,
    m_cy: float = 1.0,
) -> CheckResult:
    """AISC 360-22 Eqs. H1-1a & H1-1b axial-flexure interaction."""
    if p_c <= 0 or m_cx <= 0 or m_cy <= 0:
        raise ValueError("Capacities p_c, m_cx, m_cy must be > 0.")
    axial_ratio = abs(p_r) / p_c
    flex_ratio = abs(m_rx) / m_cx + abs(m_ry) / m_cy
    if axial_ratio >= 0.2:
        dcr, eq = axial_ratio + (8.0 / 9.0) * flex_ratio, "H1-1a"
    else:
        dcr, eq = 0.5 * axial_ratio + flex_ratio, "H1-1b"
    return CheckResult(
        check_name="AISC 360-22 Interaction",
        code_ref=f"AISC 360-22 Eq. {eq}",
        demand=dcr,
        capacity=1.0,
        unit="ratio",
        dcr=dcr,
        status="PASS" if dcr <= 1.0 else "FAIL",
        governing_mode=eq,
        intermediates={"Pr_over_Pc": axial_ratio, "moment_ratio": flex_ratio},
    )


def aci318_19_one_way_shear(
    bw_in: float,
    d_in: float,
    fc_psi: float,
    vu_lb: float,
    *,
    av_provided: float = 0.0,
    av_min: float = 0.0,
    rho_w: float = 0.01,
    nu_lb: float = 0.0,
    ag_in2: float | None = None,
    lam: float = 1.0,
    phi: float = 0.75,
) -> CheckResult:
    """ACI 318-19 Table 22.5.5.1 one-way concrete shear Vc with size effect lambda_s."""
    if min(bw_in, d_in, fc_psi) <= 0:
        raise ValueError("bw_in, d_in, fc_psi must be > 0.")
    ag = ag_in2 if (ag_in2 and ag_in2 > 0) else bw_in * d_in
    axial_term = min(nu_lb / (6.0 * ag), 0.05 * fc_psi)
    sqrt_fc = math.sqrt(fc_psi)

    if av_provided >= av_min and av_min > 0:
        lam_s = 1.0
        vc_raw = (2.0 * lam * sqrt_fc + axial_term) * bw_in * d_in
        eq = "Table 22.5.5.1(a)"
    else:
        lam_s = min(math.sqrt(2.0 / (1.0 + d_in / 10.0)), 1.0)
        vc_raw = (8.0 * lam_s * lam * (rho_w ** (1.0 / 3.0)) * sqrt_fc + axial_term) * bw_in * d_in
        eq = "Table 22.5.5.1(c)"

    vc = max(min(vc_raw, 5.0 * lam * sqrt_fc * bw_in * d_in), 0.0)
    phi_vc = phi * vc
    dcr = abs(vu_lb) / phi_vc if phi_vc > 0 else math.inf

    return CheckResult(
        check_name="ACI 318-19 One-Way Shear",
        code_ref=f"ACI 318-19 {eq}",
        demand=abs(vu_lb),
        capacity=phi_vc,
        unit="lb",
        dcr=dcr,
        status="PASS" if dcr <= 1.0 else "FAIL",
        governing_mode=eq,
        intermediates={"lambda_s": lam_s, "Vc_lb": vc, "phi_Vc_lb": phi_vc, "axial_term_psi": axial_term},
    )


def sdi_roof_deck_check(
    w_strength_psf: float,
    w_service_psf: float,
    span_ft: float,
    num_spans: int,
    e_psi: float,
    i_d_in4_ft: float,
    phi_mn_lbft_ft: float,
    *,
    defl_limit_ratio: float = 240.0,
    shear_demand_plf: float | None = None,
    phi_qn_plf: float | None = None,
) -> CheckResult:
    """SDI steel roof deck flexure, multi-span serviceability deflection, and diaphragm shear."""
    if span_ft <= 0 or num_spans < 1 or e_psi <= 0 or i_d_in4_ft <= 0 or phi_mn_lbft_ft <= 0:
        raise ValueError("Positive span, num_spans >= 1, E, Id, and phi_Mn required.")

    m_u = w_strength_psf * (span_ft ** 2) / (8.0 if num_spans <= 2 else 10.0)
    dcr_flex = m_u / phi_mn_lbft_ft

    w_lb_in = w_service_psf / 12.0
    l_in = span_ft * 12.0
    if num_spans == 1:
        delta_in = (5.0 * w_lb_in * (l_in ** 4)) / (384.0 * e_psi * i_d_in4_ft)
    elif num_spans == 2:
        delta_in = (w_lb_in * (l_in ** 4)) / (185.0 * e_psi * i_d_in4_ft)
    else:
        delta_in = (w_lb_in * (l_in ** 4)) / (145.0 * e_psi * i_d_in4_ft)

    delta_allow = l_in / defl_limit_ratio
    dcr_defl = delta_in / delta_allow
    dcr_shear = (shear_demand_plf / phi_qn_plf) if (shear_demand_plf is not None and phi_qn_plf) else 0.0

    modes = {"flexure": dcr_flex, "deflection": dcr_defl, "diaphragm_shear": dcr_shear}
    gov_mode = max(modes, key=modes.get)  # type: ignore[arg-type]
    gov_dcr = modes[gov_mode]

    return CheckResult(
        check_name="SDI Steel Roof Deck",
        code_ref="ANSI/SDI RD / AISI S310",
        demand=gov_dcr,
        capacity=1.0,
        unit="ratio",
        dcr=gov_dcr,
        status="PASS" if gov_dcr <= 1.0 else "FAIL",
        governing_mode=gov_mode,
        intermediates={
            "Mu_lbft_ft": m_u,
            "delta_in": delta_in,
            "delta_allow_in": delta_allow,
            "dcr_flexure": dcr_flex,
            "dcr_deflection": dcr_defl,
            "dcr_diaphragm_shear": dcr_shear,
        },
    )
