"""Textbook-grounded Electrical & Civil engineering verification utilities for PLE."""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Literal, Mapping, Optional, Sequence, Tuple

UnitSystem = Literal["US", "SI"]
Material = Literal["Cu", "Al"]
ConduitType = Literal["PVC", "Al", "Steel"]
TempRating = Literal[60, 75, 90]


@dataclass(frozen=True)
class CheckResult:
    passed: bool
    metrics: Dict[str, float | str | bool | List[str]]
    warnings: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    reference: str = ""


# =============================================================================
# 1. FROZEN NEC 2023 LOOKUP TABLES
# =============================================================================

NEC_310_16: Dict[Material, Dict[str, Tuple[int, int, int]]] = {
    "Cu": {
        "14": (15, 20, 25), "12": (20, 25, 30), "10": (30, 35, 40),
        "8": (40, 50, 55), "6": (55, 65, 75), "4": (70, 85, 95),
        "3": (85, 100, 115), "2": (95, 115, 130), "1": (110, 130, 145),
        "1/0": (125, 150, 170), "2/0": (145, 175, 195), "3/0": (165, 200, 225),
        "4/0": (195, 230, 260), "250": (215, 255, 290), "300": (240, 285, 320),
        "350": (260, 310, 350), "400": (280, 335, 380), "500": (320, 380, 430),
        "600": (350, 420, 475), "750": (400, 475, 535), "1000": (455, 545, 615),
    },
    "Al": {
        "12": (15, 20, 25), "10": (25, 30, 35), "8": (35, 40, 45),
        "6": (40, 50, 55), "4": (55, 65, 75), "3": (65, 75, 85),
        "2": (75, 90, 100), "1": (85, 100, 115), "1/0": (100, 120, 135),
        "2/0": (115, 135, 150), "3/0": (130, 155, 175), "4/0": (150, 180, 205),
        "250": (170, 205, 230), "300": (195, 230, 260), "350": (210, 250, 280),
        "400": (225, 270, 305), "500": (260, 310, 350), "600": (285, 340, 385),
        "750": (320, 385, 435), "1000": (375, 445, 500),
    },
}

NEC_310_15_C1: Tuple[Tuple[int, int, float], ...] = (
    (1, 3, 1.00), (4, 6, 0.80), (7, 9, 0.70), (10, 20, 0.50),
    (21, 30, 0.45), (31, 40, 0.40), (41, 10**6, 0.35),
)

NEC_240_6_A: Tuple[int, ...] = (
    15, 20, 25, 30, 35, 40, 45, 50, 60, 70, 80, 90, 100, 110, 125, 150, 175,
    200, 225, 250, 300, 350, 400, 450, 500, 600, 700, 800, 1000, 1200, 1600,
    2000, 2500, 3000, 4000, 5000, 6000,
)

NEC_240_4_D: Dict[Material, Dict[str, int]] = {
    "Cu": {"14": 15, "12": 20, "10": 30},
    "Al": {"12": 15, "10": 25},
}

NEC_CH9_TABLE9: Dict[str, Tuple[float, ...]] = {
    "14":   (0.058, 0.073, 3.100, 3.100, 3.100, math.nan, math.nan, math.nan),
    "12":   (0.054, 0.068, 2.000, 2.000, 2.000, 3.200, 3.200, 3.200),
    "10":   (0.050, 0.063, 1.200, 1.200, 1.200, 2.000, 2.000, 2.000),
    "8":    (0.052, 0.065, 0.780, 0.780, 0.780, 1.300, 1.300, 1.300),
    "6":    (0.051, 0.064, 0.490, 0.490, 0.490, 0.810, 0.810, 0.810),
    "4":    (0.048, 0.060, 0.310, 0.310, 0.310, 0.510, 0.510, 0.510),
    "3":    (0.047, 0.059, 0.250, 0.250, 0.250, 0.400, 0.410, 0.400),
    "2":    (0.045, 0.057, 0.190, 0.200, 0.200, 0.320, 0.320, 0.320),
    "1":    (0.046, 0.057, 0.150, 0.160, 0.160, 0.250, 0.260, 0.250),
    "1/0":  (0.044, 0.055, 0.120, 0.130, 0.120, 0.200, 0.210, 0.200),
    "2/0":  (0.043, 0.054, 0.100, 0.100, 0.100, 0.160, 0.160, 0.160),
    "3/0":  (0.042, 0.052, 0.077, 0.082, 0.079, 0.130, 0.130, 0.130),
    "4/0":  (0.041, 0.051, 0.062, 0.067, 0.063, 0.100, 0.110, 0.100),
    "250":  (0.041, 0.052, 0.052, 0.057, 0.054, 0.085, 0.090, 0.086),
    "300":  (0.041, 0.051, 0.044, 0.049, 0.045, 0.071, 0.076, 0.072),
    "350":  (0.040, 0.050, 0.038, 0.043, 0.039, 0.061, 0.066, 0.063),
    "400":  (0.040, 0.049, 0.033, 0.038, 0.035, 0.054, 0.059, 0.055),
    "500":  (0.039, 0.048, 0.027, 0.032, 0.029, 0.043, 0.048, 0.045),
    "600":  (0.039, 0.048, 0.023, 0.028, 0.025, 0.036, 0.041, 0.038),
    "750":  (0.038, 0.048, 0.019, 0.024, 0.021, 0.029, 0.034, 0.031),
    "1000": (0.037, 0.046, 0.015, 0.019, 0.018, 0.023, 0.027, 0.025),
}

_SIZE_ORDER = list(NEC_310_16["Cu"].keys())
_TEMP_IDX = {60: 0, 75: 1, 90: 2}


def _conduit_fill_factor(num_ccc: int) -> float:
    for lo, hi, factor in NEC_310_15_C1:
        if lo <= num_ccc <= hi:
            return factor
    raise ValueError(f"Invalid current-carrying conductor count: {num_ccc}")


def _ch9_r_xl(size: str, material: Material, conduit: ConduitType) -> Tuple[float, float]:
    row = NEC_CH9_TABLE9[size]
    xl = row[1] if conduit == "Steel" else row[0]
    offset = 2 if material == "Cu" else 5
    c_idx = {"PVC": 0, "Al": 1, "Steel": 2}[conduit]
    r = row[offset + c_idx]
    if math.isnan(r):
        raise ValueError(f"{material} {size} AWG not listed in NEC Ch. 9 Table 9")
    return r, xl


def nec_ampacity_ocpd_vd(
    size: str,
    design_amps: float,
    system_voltage_ll: float,
    phases: Literal[1, 3],
    length_ft: float,
    pf: float = 0.85,
    material: Material = "Cu",
    insulation_temp_c: TempRating = 90,
    terminal_temp_c: TempRating = 75,
    ambient_temp_c: float = 30.0,
    num_ccc: int = 3,
    conduit: ConduitType = "Steel",
    parallel_sets: int = 1,
    ocpd_amps: Optional[int] = None,
    is_multioutlet_receptacle: bool = False,
    max_vd_pct: float = 3.0,
) -> CheckResult:
    """Verify conductor ampacity (110.14(C) cap), OCPD (240.4(B)-(D)), and AC voltage drop."""
    errors: List[str] = []
    warnings: List[str] = []

    if ambient_temp_c >= insulation_temp_c:
        raise ValueError("Ambient temperature must be below conductor insulation rating.")
    if parallel_sets > 1 and _SIZE_ORDER.index(size) < _SIZE_ORDER.index("1/0"):
        errors.append(f"NEC 310.10(G): parallel conductors require >= 1/0 AWG (got {size}).")

    base_ins = NEC_310_16[material][size][_TEMP_IDX[insulation_temp_c]]
    base_term = NEC_310_16[material][size][_TEMP_IDX[terminal_temp_c]]
    f_temp = math.sqrt((insulation_temp_c - ambient_temp_c) / (insulation_temp_c - 30.0))
    f_fill = _conduit_fill_factor(num_ccc)

    derated_per_cond = base_ins * f_temp * f_fill
    allow_per_cond = min(float(base_term), derated_per_cond)
    allow_total = parallel_sets * allow_per_cond

    if allow_total < design_amps:
        errors.append(f"Ampacity {allow_total:.2f} A < design load {design_amps:.2f} A.")

    if ocpd_amps is None:
        ocpd_amps = next((s for s in NEC_240_6_A if s >= design_amps), NEC_240_6_A[-1])

    if size in NEC_240_4_D[material] and parallel_sets == 1:
        cap = NEC_240_4_D[material][size]
        if ocpd_amps > cap:
            errors.append(f"NEC 240.4(D): {material} {size} AWG max OCPD is {cap} A (got {ocpd_amps} A).")

    if ocpd_amps > 800:
        if allow_total < ocpd_amps:
            errors.append(f"NEC 240.4(C): OCPD > 800 A requires ampacity >= OCPD ({allow_total:.2f} < {ocpd_amps}).")
    else:
        if is_multioutlet_receptacle:
            if allow_total < ocpd_amps:
                errors.append("NEC 240.4(B)(1): multioutlet receptacle circuit prohibits next-size-up.")
        else:
            next_std = next((s for s in NEC_240_6_A if s >= allow_total), NEC_240_6_A[-1])
            if ocpd_amps > next_std:
                errors.append(f"NEC 240.4(B): OCPD {ocpd_amps} A exceeds next standard rating {next_std} A for {allow_total:.2f} A.")

    r_ohm, xl_ohm = _ch9_r_xl(size, material, conduit)
    sin_theta = math.sqrt(max(0.0, 1.0 - pf * pf))
    z_eff = r_ohm * pf + xl_ohm * sin_theta
    mult = math.sqrt(3.0) if phases == 3 else 2.0
    vd_volts = (mult * design_amps * length_ft * z_eff) / (parallel_sets * 1000.0)
    vd_pct = (vd_volts / system_voltage_ll) * 100.0
    if vd_pct > max_vd_pct:
        warnings.append(f"Voltage drop {vd_pct:.2f}% exceeds {max_vd_pct:.2f}% target.")

    return CheckResult(
        passed=len(errors) == 0,
        metrics={
            "base_ins_amps": float(base_ins),
            "base_term_amps": float(base_term),
            "f_temp": round(f_temp, 4),
            "f_fill": f_fill,
            "derated_per_cond": round(derated_per_cond, 2),
            "allow_total_amps": round(allow_total, 2),
            "ocpd_amps": ocpd_amps,
            "z_eff_ohm_per_kft": round(z_eff, 4),
            "vd_volts": round(vd_volts, 3),
            "vd_pct": round(vd_pct, 3),
        },
        warnings=warnings,
        errors=errors,
        reference="NEC 2023 110.14(C), 240.4(B)-(D), 310.15, 310.16, Ch.9 Table 9",
    )


def nec_705_12_solar_busbar(
    bus_rating_amps: float,
    main_ocpd_amps: float,
    inverter_max_output_amps: float,
    opposite_end_fed: bool = True,
) -> CheckResult:
    """NEC 2023 705.12(B)(3)(2) 120% rule (or 100% if not opposite-end fed)."""
    pv_125 = 1.25 * inverter_max_output_amps
    factor = 1.20 if opposite_end_fed else 1.00
    limit = factor * bus_rating_amps
    total = main_ocpd_amps + pv_125
    passed = total <= limit + 1e-9
    return CheckResult(
        passed=passed,
        metrics={
            "total_amps": round(total, 2),
            "bus_limit_amps": round(limit, 2),
            "margin_amps": round(limit - total, 2),
            "max_pv_breaker_amps": round(limit - main_ocpd_amps, 2),
        },
        errors=[] if passed else [f"Busbar overload: {total:.2f} A > {limit:.2f} A ({int(factor*100)}% limit)."],
        reference="NEC 2023 705.12(B)(3)(2)",
    )


def short_circuit_3ph_aic(
    v_ll_kv: float,
    tx_kva: float,
    tx_z_pct: float,
    tx_xr: float,
    utility_mva_sc: Optional[float] = None,
    utility_xr: float = 15.0,
    cable_segments_ohm: Sequence[Tuple[float, float]] = (),
    motor_fla_sum: float = 0.0,
    breaker_aic_ka: Optional[float] = None,
    ul489_test_xr: float = 4.9,
) -> CheckResult:
    """Complex R+jX per-unit 3-phase bolted fault current and breaker AIC check."""
    s_base_mva = 1.0
    z_base = (v_ll_kv ** 2) / s_base_mva
    i_base_ka = s_base_mva / (math.sqrt(3.0) * v_ll_kv)

    def _to_rx(z_mag: float, xr: float) -> complex:
        r = z_mag / math.sqrt(1.0 + xr * xr)
        return complex(r, r * xr)

    z_tot = complex(0.0, 0.0)
    if utility_mva_sc is not None and utility_mva_sc > 0:
        z_tot += _to_rx(s_base_mva / utility_mva_sc, utility_xr)

    z_tx_pu = (tx_z_pct / 100.0) * (s_base_mva / (tx_kva / 1000.0))
    z_tot += _to_rx(z_tx_pu, tx_xr)

    for r_ohm, x_ohm in cable_segments_ohm:
        z_tot += complex(r_ohm, x_ohm) / z_base

    i_sc_sym_ka = i_base_ka / abs(z_tot)
    motor_ka = (4.0 * motor_fla_sum) / 1000.0
    i_total_sym_ka = i_sc_sym_ka + motor_ka
    sys_xr = z_tot.imag / z_tot.real if z_tot.real > 0 else float("inf")

    k_asym = 1.0
    if sys_xr > ul489_test_xr:
        k_asym = (1.0 + math.exp(-math.pi / sys_xr)) / (1.0 + math.exp(-math.pi / ul489_test_xr))
        k_asym = max(1.0, k_asym)

    i_duty_ka = i_total_sym_ka * k_asym
    errors: List[str] = []
    warnings: List[str] = []
    if sys_xr > ul489_test_xr:
        warnings.append(f"System X/R ({sys_xr:.2f}) > UL 489 test X/R ({ul489_test_xr}); applied k_asym={k_asym:.3f}.")
    if breaker_aic_ka is not None and breaker_aic_ka < i_duty_ka:
        errors.append(f"Breaker AIC {breaker_aic_ka:.2f} kA < required fault duty {i_duty_ka:.2f} kA.")

    return CheckResult(
        passed=len(errors) == 0,
        metrics={
            "z_tot_pu_r": round(z_tot.real, 6),
            "z_tot_pu_x": round(z_tot.imag, 6),
            "sys_xr": round(sys_xr, 3),
            "i_sc_sym_ka": round(i_sc_sym_ka, 3),
            "motor_contrib_ka": round(motor_ka, 3),
            "k_asym": round(k_asym, 4),
            "i_duty_ka": round(i_duty_ka, 3),
        },
        warnings=warnings,
        errors=errors,
        reference="IEEE Std 141 / NEC 110.9 & 110.10",
    )


def bearing_capacity(
    B: float,
    L: float,
    Df: float,
    c_prime: float,
    phi_deg: float,
    gamma: float,
    gamma_sat: float,
    Dw: float,
    method: Literal["meyerhof", "terzaghi"] = "meyerhof",
    shape: Literal["strip", "rectangular", "square", "circular"] = "rectangular",
    e_B: float = 0.0,
    e_L: float = 0.0,
    beta_deg: float = 0.0,
    fs_req: float = 3.0,
    applied_q_gross: Optional[float] = None,
    units: UnitSystem = "US",
) -> CheckResult:
    """Meyerhof (1963) / Terzaghi (1943) bearing capacity with 3-case GWT correction."""
    gamma_w = 62.4 if units == "US" else 9.81
    gamma_sub = gamma_sat - gamma_w
    B_eff = B - 2.0 * e_B
    L_eff = L - 2.0 * e_L
    if B_eff <= 0 or L_eff <= 0:
        raise ValueError("Effective footing dimensions must be positive.")

    if Dw <= Df:
        gwt_case = 1
        q_eff = gamma * max(0.0, Dw) + gamma_sub * (Df - max(0.0, Dw))
        gamma_eff = gamma_sub
    elif Dw < Df + B_eff:
        gwt_case = 2
        q_eff = gamma * Df
        gamma_eff = gamma_sub + ((Dw - Df) / B_eff) * (gamma - gamma_sub)
    else:
        gwt_case = 3
        q_eff = gamma * Df
        gamma_eff = gamma

    phi = math.radians(phi_deg)
    if method == "terzaghi":
        if phi_deg == 0:
            Nc, Nq, Ng = 5.7, 1.0, 0.0
        else:
            a_theta = math.exp((0.75 * math.pi - 0.5 * phi) * math.tan(phi))
            Nq = (a_theta ** 2) / (2.0 * (math.cos(math.radians(45.0 + 0.5 * phi_deg)) ** 2))
            Nc = (Nq - 1.0) / math.tan(phi)
            Ng = 2.0 * (Nq + 1.0) * math.tan(phi) * 0.5 * (1.0 + math.tan(phi))
        sc = 1.3 if shape in ("square", "circular") else 1.0
        sg = {"strip": 0.5, "rectangular": 0.5, "square": 0.4, "circular": 0.3}[shape]
        qu = sc * c_prime * Nc + q_eff * Nq + sg * gamma_eff * B_eff * Ng
    else:
        kp = math.tan(math.radians(45.0 + 0.5 * phi_deg)) ** 2
        if phi_deg == 0:
            Nc, Nq, Ng = 5.14, 1.0, 0.0
        else:
            Nq = kp * math.exp(math.pi * math.tan(phi))
            Nc = (Nq - 1.0) / math.tan(phi)
            Ng = (Nq - 1.0) * math.tan(1.4 * phi)
        ratio_bl = 0.0 if shape == "strip" else (B_eff / L_eff)
        Fcs = 1.0 + 0.2 * kp * ratio_bl
        Fqs = Fgs = (1.0 + 0.1 * kp * ratio_bl) if phi_deg > 10.0 else 1.0
        Fcd = 1.0 + 0.2 * math.sqrt(kp) * (Df / B_eff)
        Fqd = Fgd = (1.0 + 0.1 * math.sqrt(kp) * (Df / B_eff)) if phi_deg > 10.0 else 1.0
        Fci = Fqi = (1.0 - beta_deg / 90.0) ** 2
        Fgi = ((1.0 - beta_deg / phi_deg) ** 2) if phi_deg > 0 else (1.0 if beta_deg == 0 else 0.0)
        qu = (
            c_prime * Nc * Fcs * Fcd * Fci
            + q_eff * Nq * Fqs * Fqd * Fqi
            + 0.5 * gamma_eff * B_eff * Ng * Fgs * Fgd * Fgi
        )

    q_all_gross = qu / fs_req
    q_all_net = (qu - q_eff) / fs_req
    errors: List[str] = []
    fs_actual = qu / applied_q_gross if applied_q_gross else float("inf")
    if applied_q_gross is not None and fs_actual < fs_req:
        errors.append(f"FS={fs_actual:.2f} < required {fs_req:.2f} (q_applied={applied_q_gross:.2f} > q_all={q_all_gross:.2f}).")

    return CheckResult(
        passed=len(errors) == 0,
        metrics={
            "gwt_case": gwt_case,
            "q_eff": round(q_eff, 3),
            "gamma_eff": round(gamma_eff, 3),
            "qu": round(qu, 3),
            "q_all_gross": round(q_all_gross, 3),
            "q_all_net": round(q_all_net, 3),
            "fs_actual": round(fs_actual, 3) if applied_q_gross else -1.0,
        },
        errors=errors,
        reference=f"{method.title()} bearing capacity with 3-case GWT",
    )


def consolidation_settlement_1d(
    H0: float,
    e0: float,
    Cc: float,
    Cs: float,
    sigma0_eff: float,
    sigma_c_eff: float,
    delta_sigma: float,
    cv: Optional[float] = None,
    time_t: Optional[float] = None,
    drainage: Literal["single", "double"] = "double",
    max_allowable: Optional[float] = None,
) -> CheckResult:
    """3-branch log10 Terzaghi 1D primary consolidation settlement and time-rate."""
    sigma_f = sigma0_eff + delta_sigma
    if sigma0_eff <= 0 or delta_sigma < 0:
        raise ValueError("Effective stress must be positive and delta_sigma non-negative.")

    if sigma0_eff >= sigma_c_eff - 1e-9:
        branch = "NC"
        Sc = (Cc * H0 / (1.0 + e0)) * math.log10(sigma_f / sigma0_eff)
    elif sigma_f <= sigma_c_eff + 1e-9:
        branch = "OC_elastic"
        Sc = (Cs * H0 / (1.0 + e0)) * math.log10(sigma_f / sigma0_eff)
    else:
        branch = "OC_yielding"
        Sc = (Cs * H0 / (1.0 + e0)) * math.log10(sigma_c_eff / sigma0_eff) + (
            Cc * H0 / (1.0 + e0)
        ) * math.log10(sigma_f / sigma_c_eff)

    Hdr = H0 / 2.0 if drainage == "double" else H0
    Tv, U_pct, St = -1.0, 100.0, Sc
    if cv is not None and time_t is not None:
        Tv = (cv * time_t) / (Hdr ** 2)
        if Tv < 0.2827:
            U = math.sqrt((4.0 * Tv) / math.pi)
        else:
            U = 1.0 - (10.0 ** ((1.781 - Tv) / 0.933)) / 100.0
        U = min(1.0, max(0.0, U))
        U_pct = U * 100.0
        St = U * Sc

    errors = []
    if max_allowable is not None and Sc > max_allowable:
        errors.append(f"Total consolidation settlement {Sc:.4f} > limit {max_allowable:.4f}.")

    return CheckResult(
        passed=len(errors) == 0,
        metrics={
            "branch": branch,
            "OCR": round(sigma_c_eff / sigma0_eff, 3),
            "Hdr": round(Hdr, 4),
            "Sc_total": round(Sc, 5),
            "Tv": round(Tv, 4),
            "U_pct": round(U_pct, 2),
            "S_at_t": round(St, 5),
        },
        errors=errors,
        reference="Terzaghi 1D Consolidation (3-branch log10)",
    )


def shoring_earth_pressure(
    H: float,
    gamma: float,
    gamma_sat: float,
    phi_deg: float,
    Dw: float,
    c_prime: float = 0.0,
    surcharge_q: float = 0.0,
    method: Literal["rankine", "coulomb"] = "rankine",
    delta_deg: float = 0.0,
    wall_batter_deg: float = 0.0,
    backfill_slope_deg: float = 0.0,
    mode: Literal["active", "passive"] = "active",
    units: UnitSystem = "US",
) -> CheckResult:
    """Rankine/Coulomb lateral earth pressure with hydrostatic water table & tension crack clamping."""
    gamma_w = 62.4 if units == "US" else 9.81
    gamma_sub = gamma_sat - gamma_w
    phi = math.radians(phi_deg)

    if method == "rankine":
        K = math.tan(math.radians(45.0 - 0.5 * phi_deg)) ** 2 if mode == "active" else math.tan(math.radians(45.0 + 0.5 * phi_deg)) ** 2
    else:
        d, th, b = math.radians(delta_deg), math.radians(wall_batter_deg), math.radians(backfill_slope_deg)
        if mode == "active":
            num = math.cos(phi - th) ** 2
            rad = math.sqrt((math.sin(phi + d) * math.sin(phi - b)) / (math.cos(d + th) * math.cos(th - b)))
            K = num / ((math.cos(th) ** 2) * math.cos(d + th) * ((1.0 + rad) ** 2))
        else:
            num = math.cos(phi + th) ** 2
            rad = math.sqrt((math.sin(phi + d) * math.sin(phi + b)) / (math.cos(d - th) * math.cos(th - b)))
            K = num / ((math.cos(th) ** 2) * math.cos(d - th) * ((1.0 - rad) ** 2))

    def _sigma_v_eff(z: float) -> float:
        return surcharge_q + gamma * min(z, Dw) + gamma_sub * max(0.0, z - Dw)

    def _u(z: float) -> float:
        return gamma_w * max(0.0, z - Dw)

    def _sigma_h_eff(z: float) -> float:
        raw = K * _sigma_v_eff(z) - 2.0 * c_prime * math.sqrt(K) if mode == "active" else K * _sigma_v_eff(z) + 2.0 * c_prime * math.sqrt(K)
        return max(0.0, raw)

    pts = {0.0, H}
    if 0.0 < Dw < H:
        pts.add(Dw)
    if mode == "active" and c_prime > 0:
        target_sv = (2.0 * c_prime * math.sqrt(K)) / K
        if surcharge_q < target_sv:
            z_dry = (target_sv - surcharge_q) / gamma
            if 0.0 < z_dry <= min(Dw, H):
                pts.add(z_dry)
            elif Dw < H:
                sv_dw = surcharge_q + gamma * Dw
                if sv_dw < target_sv:
                    z_wet = Dw + (target_sv - sv_dw) / gamma_sub
                    if Dw < z_wet < H:
                        pts.add(z_wet)

    zs = sorted(pts)
    P_soil, P_water, M_base = 0.0, 0.0, 0.0
    for z1, z2 in zip(zs[:-1], zs[1:]):
        dz = z2 - z1
        s1, s2 = _sigma_h_eff(z1), _sigma_h_eff(z2)
        u1, u2 = _u(z1), _u(z2)
        t1, t2 = s1 + u1, s2 + u2
        P_soil += 0.5 * (s1 + s2) * dz
        P_water += 0.5 * (u1 + u2) * dz
        y1, y2 = H - z1, H - z2
        M_base += (dz / 6.0) * (t1 * (2.0 * y1 + y2) + t2 * (y1 + 2.0 * y2))

    P_total = P_soil + P_water
    y_bar = M_base / P_total if P_total > 0 else 0.0
    return CheckResult(
        passed=True,
        metrics={
            "K": round(K, 4),
            "P_soil": round(P_soil, 3),
            "P_water": round(P_water, 3),
            "P_total": round(P_total, 3),
            "M_base": round(M_base, 3),
            "y_bar_from_base": round(y_bar, 4),
        },
        reference=f"{method.title()} {mode} earth pressure + hydrostatic GWT",
    )


def broad_crested_weir_spillway(
    C: float,
    L: float,
    crest_elev: float,
    top_berm_elev: float,
    design_Q: Optional[float] = None,
    head_H: Optional[float] = None,
    min_freeboard: float = 1.0,
) -> CheckResult:
    """Broad-crested weir emergency spillway: Q = C * L * H^(3/2) + freeboard check."""
    if design_Q is not None and head_H is None:
        H = (design_Q / (C * L)) ** (2.0 / 3.0)
        Q = design_Q
    elif head_H is not None:
        H = head_H
        Q = C * L * (H ** 1.5)
    else:
        raise ValueError("Provide either design_Q or head_H.")

    wse = crest_elev + H
    freeboard = top_berm_elev - wse
    errors = []
    if freeboard < min_freeboard - 1e-9:
        errors.append(f"Freeboard {freeboard:.3f} < required {min_freeboard:.3f} (WSE={wse:.3f}, Berm={top_berm_elev:.3f}).")

    return CheckResult(
        passed=len(errors) == 0,
        metrics={"Q": round(Q, 3), "H": round(H, 4), "wse": round(wse, 3), "freeboard": round(freeboard, 3)},
        errors=errors,
        reference="Broad-Crested Weir Q = C * L * H^(3/2)",
    )


def manning_circular_pipe(
    diameter: float,
    slope: float,
    manning_n: float,
    design_Q: Optional[float] = None,
    depth_ratio: Optional[float] = None,
    units: UnitSystem = "US",
) -> CheckResult:
    """Manning's equation for full or partially full circular gravity pipe."""
    k = 1.486 if units == "US" else 1.0

    def _qv(y_over_d: float) -> Tuple[float, float]:
        if y_over_d >= 1.0:
            A = 0.25 * math.pi * diameter * diameter
            Rh = diameter / 4.0
        else:
            theta = 2.0 * math.acos(max(-1.0, min(1.0, 1.0 - 2.0 * y_over_d)))
            A = (diameter * diameter / 8.0) * (theta - math.sin(theta))
            P = 0.5 * diameter * theta
            Rh = A / P
        V = (k / manning_n) * (Rh ** (2.0 / 3.0)) * math.sqrt(slope)
        return A * V, V

    Q_full, V_full = _qv(1.0)
    Q_max, _ = _qv(0.938)
    errors, warnings = [], []

    if depth_ratio is not None:
        Q, V = _qv(depth_ratio)
        yd = depth_ratio
    elif design_Q is not None:
        if design_Q > Q_max:
            errors.append(f"Design flow {design_Q:.3f} exceeds max gravity capacity {Q_max:.3f} (surcharged).")
            yd, Q, V = 1.0, Q_full, V_full
        else:
            if design_Q > Q_full:
                warnings.append(f"Design flow {design_Q:.3f} exceeds Q_full {Q_full:.3f} (operating in 0.82<y/D<=0.938).")
            lo, hi = 1e-6, 0.938
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                if _qv(mid)[0] < design_Q:
                    lo = mid
                else:
                    hi = mid
            yd = 0.5 * (lo + hi)
            Q, V = _qv(yd)
    else:
        yd, Q, V = 1.0, Q_full, V_full

    v_min = 2.0 if units == "US" else 0.6
    if V < v_min:
        warnings.append(f"Velocity {V:.2f} below self-cleansing minimum {v_min}.")

    return CheckResult(
        passed=len(errors) == 0,
        metrics={
            "y_over_D": round(yd, 4), "Q": round(Q, 4), "V": round(V, 4),
            "Q_full": round(Q_full, 4), "Q_max": round(Q_max, 4),
        },
        warnings=warnings,
        errors=errors,
        reference="Manning's Equation (Circular Pipe)",
    )


def earthwork_balance(
    cut_bcy: float,
    fill_ccy: float,
    shrinkage_factor: float,
    swell_factor: float = 0.25,
    truck_capacity_lcy: Optional[float] = None,
) -> CheckResult:
    """Earthwork balance converting CCY fill to BCY before subtraction; haul volume in LCY."""
    if not (0.0 < shrinkage_factor <= 1.2):
        raise ValueError("shrinkage_factor (CCY/BCY) must be positive.")
    required_cut_bcy = fill_ccy / shrinkage_factor
    net_bcy = cut_bcy - required_cut_bcy
    haul_lcy = abs(net_bcy) * (1.0 + swell_factor)
    trucks = math.ceil(haul_lcy / truck_capacity_lcy) if truck_capacity_lcy else 0
    return CheckResult(
        passed=True,
        metrics={
            "required_cut_bcy": round(required_cut_bcy, 2),
            "net_bcy": round(net_bcy, 2),
            "action": "export" if net_bcy > 0 else ("import" if net_bcy < 0 else "balanced"),
            "haul_lcy": round(haul_lcy, 2),
            "truck_loads": trucks,
        },
        reference="Earthwork BCY/LCY/CCY Balance",
    )


def solve_cpm(
    activities: Mapping[str, Tuple[float, Sequence[Tuple[str, Literal["FS", "SS", "FF", "SF"], float]]]],
    deadline: Optional[float] = None,
) -> CheckResult:
    """AON CPM DAG solver supporting FS/SS/FF/SF + lags, cycle detection, TF/FF, and critical path."""
    in_deg = {a: 0 for a in activities}
    succs: Dict[str, List[Tuple[str, str, float]]] = {a: [] for a in activities}
    for act, (_, preds) in activities.items():
        for p, rel, lag in preds:
            if p not in activities:
                raise KeyError(f"Unknown predecessor '{p}' for '{act}'.")
            in_deg[act] += 1
            succs[p].append((act, rel, lag))

    q = deque([a for a, d in in_deg.items() if d == 0])
    topo: List[str] = []
    while q:
        u = q.popleft()
        topo.append(u)
        for v, _, _ in succs[u]:
            in_deg[v] -= 1
            if in_deg[v] == 0:
                q.append(v)

    if len(topo) != len(activities):
        return CheckResult(passed=False, metrics={}, errors=["CPM graph contains a dependency cycle."], reference="CPM DAG")

    ES, EF = {}, {}
    for a in topo:
        dur, preds = activities[a]
        es = 0.0
        for p, rel, lag in preds:
            if rel == "FS":
                es = max(es, EF[p] + lag)
            elif rel == "SS":
                es = max(es, ES[p] + lag)
            elif rel == "FF":
                es = max(es, EF[p] + lag - dur)
            elif rel == "SF":
                es = max(es, ES[p] + lag - dur)
        ES[a] = es
        EF[a] = es + dur

    project_dur = max(EF.values(), default=0.0)
    LF = {a: project_dur for a in activities}
    LS = {a: project_dur - activities[a][0] for a in activities}
    for a in reversed(topo):
        dur, _ = activities[a]
        lf = project_dur
        for v, rel, lag in succs[a]:
            if rel == "FS":
                lf = min(lf, LS[v] - lag)
            elif rel == "SS":
                lf = min(lf, LS[v] - lag + dur)
            elif rel == "FF":
                lf = min(lf, LF[v] - lag)
            elif rel == "SF":
                lf = min(lf, LF[v] - lag + dur)
        LF[a] = lf
        LS[a] = lf - dur

    critical = [a for a in topo if abs(LS[a] - ES[a]) < 1e-6]
    errors: List[str] = []
    if deadline is not None and project_dur > deadline + 1e-9:
        errors.append(f"Project duration {project_dur:.2f} exceeds deadline {deadline:.2f}.")

    return CheckResult(
        passed=len(errors) == 0,
        metrics={
            "project_duration": round(project_dur, 3),
            "critical_path": critical,
        },
        errors=errors,
        reference="CPM AON Network",
    )
