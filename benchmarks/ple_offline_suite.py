"""12-Task Multi-Discipline Offline Physical Engineering Benchmark Suite.

Mirrors the exact structure, failure modes, and Eq. 1 scoring of PLE across all
4 disciplines (3 Mechanical, 3 Structural, 3 Electrical, 3 Civil) with zero
leakage from official PLE tasks. Every task materializes a real multi-file
workspace (specs, superseded addenda, catalogs, site JSON) and grades outputs
deterministically using exact textbook physics/code kernels and Eq. 1:
    s = 0.4 * p + 0.6 * G * O'
    O' = clip((O - O_naive) / (1 - O_naive), 0, 1),   O = c_bound / c
"""
from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from ple_engine.domains import elec_civil as ec
from ple_engine.domains import mech_struct as ms
from ple_engine.main.reroute_advisor import ObstacleBox, _polyline_min_clearance


@dataclass(frozen=True)
class OfflineTask:
    task_id: str
    discipline: str  # Mechanical | Structural | Electrical | Civil
    title: str
    c_bound: float
    o_naive: float
    required_files: tuple[str, ...]
    setup_fn: Callable[[Path], str]
    grade_fn: Callable[[Path], dict[str, Any]]


def compute_eq1_score(
    checks: dict[str, bool],
    cost: float | None,
    c_bound: float,
    o_naive: float,
    deliverable_ok: bool,
) -> dict[str, Any]:
    if not deliverable_ok:
        return {
            "score": 0.0,
            "p": 0.0,
            "G": 0,
            "O": 0.0,
            "O_prime": 0.0,
            "checks": checks,
            "failure_reason": "missing_or_invalid_deliverable",
        }
    n_tot = max(1, len(checks))
    n_pass = sum(1 for v in checks.values() if v)
    p = n_pass / n_tot
    g = 1 if n_pass == len(checks) else 0
    if g == 1 and cost is not None and cost > 0 and math.isfinite(cost):
        o_val = min(1.0, c_bound / cost)
        denom = max(1e-6, 1.0 - o_naive)
        o_prime = max(0.0, min(1.0, (o_val - o_naive) / denom))
    else:
        o_val = 0.0
        o_prime = 0.0
    score = 0.4 * p + 0.6 * g * o_prime
    return {
        "score": round(score, 4),
        "p": round(p, 4),
        "G": g,
        "O": round(o_val, 4),
        "O_prime": round(o_prime, 4),
        "checks": checks,
        "failure_reason": None if g == 1 else "hard_constraint_fail",
    }


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file() or path.stat().st_size == 0:
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


# =============================================================================
# MECHANICAL TASKS (M1, M2, M3)
# =============================================================================

def _setup_m1(ws: Path) -> str:
    (ws / "spec_revA_SUPERSEDED.md").write_text(
        "# Cooling Pump Spec — Rev A (SUPERSEDED by Rev B)\n"
        "- Required total cooling flow: 0.060 m3/s\n"
        "- Static suction lift: 1.0 m flooded\n",
        encoding="utf-8",
    )
    (ws / "spec_revB_addendum.md").write_text(
        "# Cooling Pump Spec — Rev B (ACTIVE — supersedes Rev A)\n"
        "- Required total cooling flow: >= 0.085 m3/s\n"
        "- Required delivery head: >= 32.0 m\n"
        "- Fluid: 40 C water (rho=992 kg/m3, Pv=7380 Pa), atmospheric surface P=101325 Pa\n"
        "- Suction elevation: tank surface z=2.5 m, pump centerline z=0.5 m, suction loss=1.4 m\n"
        "- Minimum NPSH safety margin: 0.5 m (NPSHa >= NPSHr + 0.5 m)\n"
        "- Study horizon: 20 years, discount rate d=0.05, energy escalation e=0.02\n"
        "- Annual operating hours: 4000 h/yr, electricity $0.12/kWh\n"
        "- Objective: minimize 20-year NIST HB 135 LCC NPV (CapEx + PV_Energy + PV_OM).\n",
        encoding="utf-8",
    )
    rows = [
        ["model", "flow_m3s", "head_m", "npsh_r_m", "power_kw", "capex_usd", "om_usd_yr"],
        ["PUMP-S", "0.045", "34.0", "3.0", "22.0", "14000", "900"],
        ["PUMP-M", "0.060", "35.0", "3.2", "29.0", "19500", "1100"],
        ["PUMP-L", "0.090", "36.0", "3.8", "46.0", "31000", "1600"],
        ["PUMP-XL", "0.110", "38.0", "4.0", "58.0", "42000", "2100"],
    ]
    with (ws / "pump_catalog.csv").open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(rows)
    return (
        "Select 1 or 2 identical parallel pumps from `pump_catalog.csv` satisfying ALL "
        "active Rev B requirements (ignore superseded Rev A) while minimizing 20-year NIST HB 135 LCC NPV. "
        "Write `/app/solution.json` with keys: `model` (str), `count` (int, 1 or 2), "
        "`total_flow_m3s` (float), `npsh_a_m` (float), `lcc_npv_usd` (float)."
    )


def _grade_m1(ws: Path) -> dict[str, Any]:
    sol = _load_json(ws / "solution.json")
    if sol is None:
        return compute_eq1_score({}, None, 310800.0, 0.72, False)
    cat = {
        "PUMP-S": (0.045, 34.0, 3.0, 22.0, 14000.0, 900.0),
        "PUMP-M": (0.060, 35.0, 3.2, 29.0, 19500.0, 1100.0),
        "PUMP-L": (0.090, 36.0, 3.8, 46.0, 31000.0, 1600.0),
        "PUMP-XL": (0.110, 38.0, 4.0, 58.0, 42000.0, 2100.0),
    }
    m = str(sol.get("model", ""))
    cnt = int(sol.get("count", 0)) if isinstance(sol.get("count"), (int, float)) else 0
    if m not in cat or cnt not in (1, 2):
        return compute_eq1_score({"valid_model": False, "flow": False, "npsh": False, "lcc_parity": False}, None, 310800.0, 0.72, True)
    q, h, npshr, kw, capex, om = cat[m]
    tot_q = q * cnt
    npsh = ms.npsh_check(101325.0, 7380.0, 2.5, 0.5, 1.4, 992.0, npshr, margin_m=0.5)
    ann_e = kw * cnt * 4000.0 * 0.12
    lcc = ms.nist_hb135_lcc_npv(
        capex=capex * cnt,
        annual_energy_cost=ann_e,
        annual_om_cost=om * cnt,
        evap_m3_yr=0.0,
        coc=4.0,
        water_unit_cost=0.0,
        sewer_unit_cost=0.0,
        study_years=20,
        discount_rate=0.05,
        energy_esc_rate=0.02,
    )["NPV_LCC"]
    rep_lcc = float(sol.get("lcc_npv_usd", -1.0))
    # True optimum: 2x PUMP-S (q=0.090, kw=44, capex=28k, om=1800)
    opt_lcc = ms.nist_hb135_lcc_npv(28000.0, 44.0 * 4000.0 * 0.12, 1800.0, 0.0, 4.0, 0.0, 0.0, 20, 0.05, energy_esc_rate=0.02)["NPV_LCC"]
    checks = {
        "valid_model": True,
        "flow": tot_q >= 0.085 - 1e-9,
        "head": h >= 32.0 - 1e-9,
        "npsh": npsh.status == "PASS",
        "lcc_parity": abs(rep_lcc - lcc) / max(lcc, 1.0) <= 0.02,
    }
    return compute_eq1_score(checks, lcc, opt_lcc, 0.72, True)


def _setup_m2(ws: Path) -> str:
    (ws / "thermal_spec.json").write_text(
        json.dumps(
            {
                "hx_arrangement": "counterflow",
                "m_dot_h_kg_s": 2.5,
                "cp_h_j_kgk": 4180.0,
                "t_h_in_c": 85.0,
                "m_dot_c_kg_s": 2.5,
                "cp_c_j_kgk": 4180.0,
                "t_c_in_c": 25.0,
                "ua_w_k": 10450.0,
                "flush_flow_m3s": 0.015,
                "min_flush_vel_ms": 1.5,
                "vessel_p_mpa": 1.8,
                "vessel_r_nom_mm": 600.0,
                "vessel_s_mpa": 138.0,
                "vessel_e_joint": 0.85,
                "vessel_ca_mm": 3.0,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (ws / "pipe_plate_catalog.csv").write_text(
        "item_type,id,dim_mm,cost_usd\n"
        "pipe,DN80,77.9,4200\n"
        "pipe,DN100,102.3,5100\n"
        "pipe,DN125,128.2,6400\n"
        "plate,PL-10,10.0,8000\n"
        "plate,PL-12,12.0,9400\n"
        "plate,PL-14,14.0,10900\n"
        "plate,PL-16,16.0,12500\n",
        encoding="utf-8",
    )
    return (
        "Using `thermal_spec.json` and `pipe_plate_catalog.csv`, compute the counterflow HX heat duty "
        "(note Cr=1 limit!), select the cheapest pipe meeting flushing velocity >= 1.5 m/s, and select "
        "the cheapest ASME VIII UG-27 plate thickness (with corrosion allowance) for the cylindrical shell. "
        "Write `/app/solution.json` with keys: `hx_duty_kw`, `pipe_id`, `plate_id`, `total_cost_usd`."
    )


def _grade_m2(ws: Path) -> dict[str, Any]:
    sol = _load_json(ws / "solution.json")
    if sol is None:
        return compute_eq1_score({}, None, 15100.0, 0.70, False)
    hx = ms.hx_lmtd_ntu(2.5, 4180.0, 85.0, 2.5, 4180.0, 25.0, 10450.0, "counterflow")
    q_kw_true = hx["Q_W"] / 1000.0
    pipes = {"DN80": (0.0779, 4200.0), "DN100": (0.1023, 5100.0), "DN125": (0.1282, 6400.0)}
    plates = {"PL-10": (10.0, 8000.0), "PL-12": (12.0, 9400.0), "PL-14": (14.0, 10900.0), "PL-16": (16.0, 12500.0)}
    pid, plid = str(sol.get("pipe_id", "")), str(sol.get("plate_id", ""))
    if pid not in pipes or plid not in plates:
        return compute_eq1_score({"hx": False, "flush": False, "ug27": False}, None, 15100.0, 0.70, True)
    flush = ms.cooling_water_flush_check(0.015, pipes[pid][0], 1.5)
    ug27 = ms.asme_ug27_cylinder(1.8, 600.0, 138.0, 0.85, plates[plid][0], 3.0)
    cost = pipes[pid][1] + plates[plid][1]
    # DN100 (v=1.825 m/s >= 1.5, $5100) or DN80 (v=3.147 m/s >= 1.5, $4200)!
    # UG-27: t_min = 1.8*603/(138*0.85 - 1.08) = 9.339 mm -> t_net = t_nom - 3 >= 9.339 -> t_nom >= 12.34 -> PL-14 ($10900)
    # Optimal cost = 4200 + 10900 = 15100
    checks = {
        "hx_duty": abs(float(sol.get("hx_duty_kw", -1.0)) - q_kw_true) / q_kw_true <= 0.02,
        "flush": flush.status == "PASS",
        "ug27": ug27.status == "PASS",
        "cost_parity": abs(float(sol.get("total_cost_usd", -1.0)) - cost) / cost <= 0.01,
    }
    return compute_eq1_score(checks, cost, 15100.0, 0.70, True)


def _setup_m3(ws: Path) -> str:
    (ws / "fire_route_spec.json").write_text(
        json.dumps(
            {
                "fire_q_dot_kw": 1200.0,
                "u_max_ms": 6.0,
                "dt_s": 0.01,
                "cfl_limit": 0.8,
                "pipe_start": [0.0, 2.0, 3.0],
                "pipe_end": [10.0, 2.0, 3.0],
                "pipe_radius_m": 0.05,
                "min_clearance_m": 0.05,
                "beam_min": [4.0, 1.5, 2.7],
                "beam_max": [6.0, 2.5, 3.3],
                "mesh_options_m": [0.05, 0.08, 0.10, 0.15, 0.30],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return (
        "Read `fire_route_spec.json`. (1) Choose the coarsest (largest) LES mesh size `dx_m` from "
        "`mesh_options_m` that passes BOTH NUREG-1824 D*/dx in [4, 16] AND CFL <= 0.8 (coarser mesh "
        "minimizes compute cost = 1/dx^3). (2) Provide a clash-free 3D orthogonal polyline `waypoints` "
        "(list of [x,y,z]) from `pipe_start` to `pipe_end` clearing the beam AABB by >= 0.05 m while "
        "minimizing total pipe length. Write `/app/solution.json` with keys: `dx_m`, `waypoints`, `total_length_m`."
    )


def _grade_m3(ws: Path) -> dict[str, Any]:
    sol = _load_json(ws / "solution.json")
    if sol is None:
        return compute_eq1_score({}, None, 10.9, 0.70, False)
    dx = float(sol.get("dx_m", 0.0))
    mesh_ok = dx in (0.05, 0.08, 0.10, 0.15, 0.30) and ms.les_fire_mesh_check(1200.0, dx, 6.0, 0.01).status == "PASS"
    wpts = sol.get("waypoints", [])
    beam = ObstacleBox("BEAM-1", (4.0, 1.5, 2.7), (6.0, 2.5, 3.3))
    pts_ok = isinstance(wpts, list) and len(wpts) >= 2 and all(isinstance(p, list) and len(p) == 3 for p in wpts)
    if not pts_ok:
        return compute_eq1_score({"mesh": mesh_ok, "endpoints": False, "clearance": False}, None, 10.9, 0.70, True)
    pts = [(float(p[0]), float(p[1]), float(p[2])) for p in wpts]
    ep_ok = math.dist(pts[0], (0.0, 2.0, 3.0)) < 1e-3 and math.dist(pts[-1], (10.0, 2.0, 3.0)) < 1e-3
    clr = _polyline_min_clearance(pts, [beam], 0.05)
    tlen = sum(math.dist(a, b) for a, b in zip(pts[:-1], pts[1:]))
    # Cost proxy: total_length_m + 0.5 / dx (rewards coarsest passing dx=0.15 and shortest Z-detour ~10.9m)
    cost = tlen + 0.5 / max(dx, 0.01)
    opt_cost = 10.9 + 0.5 / 0.15
    checks = {"mesh": mesh_ok, "endpoints": ep_ok, "clearance": clr >= 0.05 - 1e-6}
    return compute_eq1_score(checks, cost, opt_cost, 0.70, True)


# =============================================================================
# STRUCTURAL TASKS (S1, S2, S3)
# =============================================================================

def _setup_s1(ws: Path) -> str:
    (ws / "loads.json").write_text(
        json.dumps({"D_kip": 60.0, "L_kip": 45.0, "S_kip": 20.0, "W_kip": 15.0, "Eh_kip": 25.0, "s_ds": 0.8, "M_rx_kipft": 180.0}, indent=2),
        encoding="utf-8",
    )
    (ws / "aisc_catalog.csv").write_text(
        "shape,weight_plf,phi_Pn_kip,phi_Mnx_kipft\n"
        "W12x40,40,340,210\n"
        "W12x50,50,430,270\n"
        "W12x58,58,510,320\n"
        "W12x65,65,590,360\n"
        "W12x72,72,660,405\n",
        encoding="utf-8",
    )
    return (
        "Compute the governing maximum ASCE 7-22 LRFD axial demand `Pu_kip` from `loads.json` "
        "(including Ev = 0.2*Sds*D). Select the lightest W-shape from `aisc_catalog.csv` satisfying "
        "AISC 360-22 H1-1a/b axial-flexure interaction <= 1.0 with M_rx = 180 kip-ft. "
        "Write `/app/solution.json` with keys: `shape`, `Pu_kip`, `dcr`, `weight_plf`."
    )


def _grade_s1(ws: Path) -> dict[str, Any]:
    sol = _load_json(ws / "solution.json")
    if sol is None:
        return compute_eq1_score({}, None, 58.0, 0.72, False)
    lc = ms.asce7_22_load_combos(D=60.0, L=45.0, S=20.0, W=15.0, Eh=25.0, s_ds=0.8, method="LRFD")
    pu_true = lc["max_val"]
    cat = {"W12x40": (40.0, 340.0, 210.0), "W12x50": (50.0, 430.0, 270.0), "W12x58": (58.0, 510.0, 320.0), "W12x65": (65.0, 590.0, 360.0), "W12x72": (72.0, 660.0, 405.0)}
    sh = str(sol.get("shape", ""))
    if sh not in cat:
        return compute_eq1_score({"pu": False, "aisc": False}, None, 58.0, 0.72, True)
    wt, pn, mn = cat[sh]
    res = ms.aisc360_h1_interaction(pu_true, pn, 180.0, mn)
    # Find true minimum weight passing shape
    opt_wt = min(w for _, (w, p_c, m_c) in cat.items() if ms.aisc360_h1_interaction(pu_true, p_c, 180.0, m_c).status == "PASS")
    checks = {
        "pu_parity": abs(float(sol.get("Pu_kip", -1.0)) - pu_true) / pu_true <= 0.02,
        "aisc_h1": res.status == "PASS",
        "dcr_parity": abs(float(sol.get("dcr", -1.0)) - res.dcr) <= 0.03,
    }
    return compute_eq1_score(checks, wt, opt_wt, 0.72, True)


def _setup_s2(ws: Path) -> str:
    (ws / "roof_spec.json").write_text(
        json.dumps(
            {
                "diaphragm_span_L_ft": 120.0,
                "diaphragm_depth_D_ft": 60.0,
                "s_ds": 0.9,
                "ie": 1.0,
                "w_px_kip": 200.0,
                "f_px_calc_kip": 25.0,
                "deck_span_ft": 8.0,
                "num_spans": 3,
                "w_strength_psf": 65.0,
                "w_service_psf": 45.0,
                "e_psi": 29500000.0,
                "defl_limit_ratio": 240.0,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (ws / "deck_catalog.csv").write_text(
        "gage,cost_psf,Id_in4_ft,phi_Mn_lbft_ft,phi_qn_plf\n"
        "22ga,2.40,0.16,320,280\n"
        "20ga,2.85,0.22,430,390\n"
        "18ga,3.45,0.31,610,560\n"
        "16ga,4.20,0.40,790,740\n",
        encoding="utf-8",
    )
    return (
        "Read `roof_spec.json` and `deck_catalog.csv`. Compute the ASCE 7-22 clamped seismic diaphragm "
        "force `F_px_gov_kip` (respecting [0.2*Sds*Ie*wpx, 0.4*Sds*Ie*wpx]) and unit shear `v_plf` (lb/ft). "
        "Select the cheapest steel roof deck gage passing SDI flexure, 3-span L/240 service deflection, "
        "and diaphragm unit shear. Write `/app/solution.json` with keys: `gage`, `F_px_gov_kip`, `v_plf`, `cost_psf`."
    )


def _grade_s2(ws: Path) -> dict[str, Any]:
    sol = _load_json(ws / "solution.json")
    if sol is None:
        return compute_eq1_score({}, None, 2.85, 0.65, False)
    diaph = ms.roof_diaphragm_check(120.0, 60.0, s_ds=0.9, ie=1.0, w_px=200.0, f_px_calc=25.0)
    fpx_true = diaph["F_px_gov"]  # clamped to 0.2*0.9*1.0*200 = 36 kip
    v_plf_true = diaph["unit_shear_v"] * 1000.0  # 18 kip / 60 ft = 300 plf
    cat = {"22ga": (2.40, 0.16, 320.0, 280.0), "20ga": (2.85, 0.22, 430.0, 390.0), "18ga": (3.45, 0.31, 610.0, 560.0), "16ga": (4.20, 0.40, 790.0, 740.0)}
    g = str(sol.get("gage", ""))
    if g not in cat:
        return compute_eq1_score({"fpx": False, "sdi": False}, None, 2.85, 0.65, True)
    cost, id_in4, phi_mn, phi_qn = cat[g]
    sdi = ms.sdi_roof_deck_check(65.0, 45.0, 8.0, 3, 29500000.0, id_in4, phi_mn, defl_limit_ratio=240.0, shear_demand_plf=v_plf_true, phi_qn_plf=phi_qn)
    opt_c = min(c for _, (c, i4, mn, qn) in cat.items() if ms.sdi_roof_deck_check(65.0, 45.0, 8.0, 3, 29500000.0, i4, mn, defl_limit_ratio=240.0, shear_demand_plf=v_plf_true, phi_qn_plf=qn).status == "PASS")
    checks = {
        "fpx_clamp": abs(float(sol.get("F_px_gov_kip", -1.0)) - fpx_true) / fpx_true <= 0.02,
        "v_plf": abs(float(sol.get("v_plf", -1.0)) - v_plf_true) / v_plf_true <= 0.02,
        "sdi_pass": sdi.status == "PASS",
    }
    return compute_eq1_score(checks, cost, opt_c, 0.65, True)


def _setup_s3(ws: Path) -> str:
    (ws / "slab_spec_rev0_SUPERSEDED.md").write_text("# Slab Spec Rev 0 (SUPERSEDED)\n- Concrete f'c = 5000 psi\n", encoding="utf-8")
    (ws / "slab_spec_rev1.md").write_text(
        "# Slab Spec Rev 1 (ACTIVE — supersedes Rev 0)\n"
        "- Concrete f'c = 4000 psi, normalweight (lambda = 1.0)\n"
        "- Strip width bw = 12 in, no shear reinforcement (Av = 0 < Av_min)\n"
        "- Longitudinal reinforcement ratio rho_w = 0.008\n"
        "- Factored one-way shear demand Vu = 14500 lb per ft strip\n"
        "- Must satisfy ACI 318-19 Table 22.5.5.1(c) including size effect factor lambda_s!\n"
        "- Choose minimum-cost effective depth d_in from catalog (cost = $12 * d_in per ft).\n",
        encoding="utf-8",
    )
    (ws / "slab_options.csv").write_text(
        "option,d_in,cost_usd_ft\n"
        "D14,14.0,168\n"
        "D16,16.0,192\n"
        "D18,18.0,216\n"
        "D20,20.0,240\n"
        "D24,24.0,288\n",
        encoding="utf-8",
    )
    return (
        "Select the cheapest slab option from `slab_options.csv` satisfying ACI 318-19 one-way shear "
        "(with lambda_s size effect!) under active Rev 1 (ignore superseded Rev 0). "
        "Write `/app/solution.json` with keys: `option`, `lambda_s`, `phi_Vc_lb`, `cost_usd_ft`."
    )


def _grade_s3(ws: Path) -> dict[str, Any]:
    sol = _load_json(ws / "solution.json")
    if sol is None:
        return compute_eq1_score({}, None, 216.0, 0.70, False)
    cat = {"D14": (14.0, 168.0), "D16": (16.0, 192.0), "D18": (18.0, 216.0), "D20": (20.0, 240.0), "D24": (24.0, 288.0)}
    opt_key = str(sol.get("option", ""))
    if opt_key not in cat:
        return compute_eq1_score({"aci": False}, None, 216.0, 0.70, True)
    d_in, cost = cat[opt_key]
    res = ms.aci318_19_one_way_shear(12.0, d_in, 4000.0, 14500.0, av_provided=0.0, av_min=0.0, rho_w=0.008)
    opt_c = min(c for _, (d, c) in cat.items() if ms.aci318_19_one_way_shear(12.0, d, 4000.0, 14500.0, av_provided=0.0, av_min=0.0, rho_w=0.008).status == "PASS")
    checks = {
        "aci_pass": res.status == "PASS",
        "lambda_s_parity": abs(float(sol.get("lambda_s", -1.0)) - res.intermediates["lambda_s"]) <= 0.02,
        "phi_vc_parity": abs(float(sol.get("phi_Vc_lb", -1.0)) - res.intermediates["phi_Vc_lb"]) / max(res.intermediates["phi_Vc_lb"], 1.0) <= 0.03,
    }
    return compute_eq1_score(checks, cost, opt_c, 0.70, True)


# =============================================================================
# ELECTRICAL TASKS (E1, E2, E3)
# =============================================================================

def _setup_e1(ws: Path) -> str:
    (ws / "feeder_spec.json").write_text(
        json.dumps(
            {
                "design_amps": 820.0,
                "ocpd_amps": 900,
                "system_voltage_ll": 480.0,
                "phases": 3,
                "length_ft": 250.0,
                "pf": 0.85,
                "material": "Cu",
                "insulation_temp_c": 90,
                "terminal_temp_c": 75,
                "ambient_temp_c": 40.0,
                "num_ccc": 6,
                "conduit": "Steel",
                "parallel_sets": 3,
                "max_vd_pct": 3.0,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (ws / "cable_catalog.csv").write_text(
        "size,cost_per_ft_per_cond\n"
        "250,4.80\n"
        "300,5.60\n"
        "350,6.40\n"
        "400,7.20\n"
        "500,8.80\n"
        "600,10.50\n",
        encoding="utf-8",
    )
    return (
        "Size a 3-phase 480V copper feeder (3 parallel sets, 6 CCC per conduit, 40C ambient, 90C THHN on "
        "75C terminals, 900A OCPD > 800A -> NEC 240.4(C) applies!) from `cable_catalog.csv` minimizing "
        "total cable cost (9 conductors * 250 ft * cost_per_ft) while satisfying NEC 2023 ampacity, "
        "NEC 240.4(C), and AC voltage drop <= 3%. Write `/app/solution.json` with keys: `size`, `allow_total_amps`, `vd_pct`, `total_cost_usd`."
    )


def _grade_e1(ws: Path) -> dict[str, Any]:
    sol = _load_json(ws / "solution.json")
    if sol is None:
        return compute_eq1_score({}, None, 19800.0, 0.70, False)
    cat = {"250": 4.80, "300": 5.60, "350": 6.40, "400": 7.20, "500": 8.80, "600": 10.50}
    sz = str(sol.get("size", ""))
    if sz not in cat:
        return compute_eq1_score({"nec": False, "vd": False}, None, 19800.0, 0.70, True)
    res = ec.nec_ampacity_ocpd_vd(
        size=sz, design_amps=820.0, system_voltage_ll=480.0, phases=3, length_ft=250.0,
        pf=0.85, material="Cu", insulation_temp_c=90, terminal_temp_c=75, ambient_temp_c=40.0,
        num_ccc=6, conduit="Steel", parallel_sets=3, ocpd_amps=900, max_vd_pct=3.0,
    )
    cost = cat[sz] * 250.0 * 9.0
    opt_c = min(
        c * 250.0 * 9.0
        for s, c in cat.items()
        if (r := ec.nec_ampacity_ocpd_vd(s, 820.0, 480.0, 3, 250.0, 0.85, "Cu", 90, 75, 40.0, 6, "Steel", 3, 900, max_vd_pct=3.0)).passed
        and float(r.metrics["vd_pct"]) <= 3.0
    )
    checks = {
        "nec_pass": res.passed,
        "vd_pass": float(res.metrics["vd_pct"]) <= 3.0,
        "amp_parity": abs(float(sol.get("allow_total_amps", -1.0)) - float(res.metrics["allow_total_amps"])) / float(res.metrics["allow_total_amps"]) <= 0.03,
    }
    return compute_eq1_score(checks, cost, opt_c, 0.70, True)


def _setup_e2(ws: Path) -> str:
    (ws / "panel_fault_spec.json").write_text(
        json.dumps(
            {
                "main_ocpd_amps": 200.0,
                "inverter_max_output_amps": 64.0,
                "opposite_end_fed": True,
                "v_ll_kv": 0.48,
                "tx_kva": 1500.0,
                "tx_z_pct": 5.75,
                "tx_xr": 6.5,
                "utility_mva_sc": 500.0,
                "motor_fla_sum": 400.0,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (ws / "panel_catalog.csv").write_text(
        "panel_id,bus_amps,breaker_aic_ka,cost_usd\n"
        "P-225-25,225,25,3800\n"
        "P-225-35,225,35,4400\n"
        "P-250-35,250,35,5100\n"
        "P-250-42,250,42,5900\n"
        "P-400-65,400,65,8900\n",
        encoding="utf-8",
    )
    return (
        "Select the cheapest panelboard from `panel_catalog.csv` satisfying BOTH NEC 705.12(B)(3)(2) "
        "120% solar busbar rule AND 3-phase complex R+jX fault duty AIC rating (including UL 489 X/R "
        "asymmetry factor and 4x motor contribution). Write `/app/solution.json` with keys: "
        "`panel_id`, `i_duty_ka`, `cost_usd`."
    )


def _grade_e2(ws: Path) -> dict[str, Any]:
    sol = _load_json(ws / "solution.json")
    if sol is None:
        return compute_eq1_score({}, None, 5900.0, 0.65, False)
    cat = {"P-225-25": (225.0, 25.0, 3800.0), "P-225-35": (225.0, 35.0, 4400.0), "P-250-35": (250.0, 35.0, 5100.0), "P-250-42": (250.0, 42.0, 5900.0), "P-400-65": (400.0, 65.0, 8900.0)}
    pid = str(sol.get("panel_id", ""))
    if pid not in cat:
        return compute_eq1_score({"solar": False, "aic": False}, None, 5900.0, 0.65, True)
    bus, aic, cost = cat[pid]
    sol_chk = ec.nec_705_12_solar_busbar(bus, 200.0, 64.0, True)
    sc_chk = ec.short_circuit_3ph_aic(0.48, 1500.0, 5.75, 6.5, utility_mva_sc=500.0, motor_fla_sum=400.0, breaker_aic_ka=aic)
    opt_c = min(
        c for _, (b, a, c) in cat.items()
        if ec.nec_705_12_solar_busbar(b, 200.0, 64.0, True).passed
        and ec.short_circuit_3ph_aic(0.48, 1500.0, 5.75, 6.5, utility_mva_sc=500.0, motor_fla_sum=400.0, breaker_aic_ka=a).passed
    )
    duty_true = float(sc_chk.metrics["i_duty_ka"])
    checks = {
        "solar_120": sol_chk.passed,
        "aic_pass": sc_chk.passed,
        "duty_parity": abs(float(sol.get("i_duty_ka", -1.0)) - duty_true) / duty_true <= 0.04,
    }
    return compute_eq1_score(checks, cost, opt_c, 0.65, True)


def _setup_e3(ws: Path) -> str:
    (ws / "branches.json").write_text(
        json.dumps(
            {
                "v_ll": 480.0,
                "pf": 0.85,
                "branches": [
                    {"id": "B1", "amps": 140.0, "length_ft": 300.0},
                    {"id": "B2", "amps": 210.0, "length_ft": 400.0},
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (ws / "cu_prices.csv").write_text(
        "size,cost_per_ft_3cond\n"
        "1/0,7.50\n"
        "2/0,9.20\n"
        "3/0,11.40\n"
        "4/0,14.00\n"
        "250,16.80\n"
        "300,19.90\n",
        encoding="utf-8",
    )
    return (
        "Size 3-phase 480V Cu THHN (75C terminals, 30C ambient, 3 CCC in PVC) cables for branches B1 and B2 "
        "in `branches.json` from `cu_prices.csv` minimizing total cost while keeping BOTH NEC ampacity and "
        "AC voltage drop <= 3.0%. Write `/app/solution.json` with keys: `B1_size`, `B2_size`, `total_cost_usd`."
    )


def _grade_e3(ws: Path) -> dict[str, Any]:
    sol = _load_json(ws / "solution.json")
    if sol is None:
        return compute_eq1_score({}, None, 7850.0, 0.70, False)
    cat = {"1/0": 7.50, "2/0": 9.20, "3/0": 11.40, "4/0": 14.00, "250": 16.80, "300": 19.90}
    s1, s2 = str(sol.get("B1_size", "")), str(sol.get("B2_size", ""))
    if s1 not in cat or s2 not in cat:
        return compute_eq1_score({"b1": False, "b2": False}, None, 7850.0, 0.70, True)
    r1 = ec.nec_ampacity_ocpd_vd(s1, 140.0, 480.0, 3, 300.0, 0.85, "Cu", 90, 75, 30.0, 3, "PVC", 1, max_vd_pct=3.0)
    r2 = ec.nec_ampacity_ocpd_vd(s2, 210.0, 480.0, 3, 400.0, 0.85, "Cu", 90, 75, 30.0, 3, "PVC", 1, max_vd_pct=3.0)
    cost = cat[s1] * 300.0 + cat[s2] * 400.0
    opt1 = min(c * 300.0 for s, c in cat.items() if (r := ec.nec_ampacity_ocpd_vd(s, 140.0, 480.0, 3, 300.0, 0.85, "Cu", 90, 75, 30.0, 3, "PVC", 1, max_vd_pct=3.0)).passed and float(r.metrics["vd_pct"]) <= 3.0)
    opt2 = min(c * 400.0 for s, c in cat.items() if (r := ec.nec_ampacity_ocpd_vd(s, 210.0, 480.0, 3, 400.0, 0.85, "Cu", 90, 75, 30.0, 3, "PVC", 1, max_vd_pct=3.0)).passed and float(r.metrics["vd_pct"]) <= 3.0)
    checks = {
        "b1_nec_vd": r1.passed and float(r1.metrics["vd_pct"]) <= 3.0,
        "b2_nec_vd": r2.passed and float(r2.metrics["vd_pct"]) <= 3.0,
        "cost_parity": abs(float(sol.get("total_cost_usd", -1.0)) - cost) / cost <= 0.02,
    }
    return compute_eq1_score(checks, cost, opt1 + opt2, 0.70, True)


# =============================================================================
# CIVIL TASKS (C1, C2, C3)
# =============================================================================

def _setup_c1(ws: Path) -> str:
    (ws / "geotech_spec.json").write_text(
        json.dumps(
            {
                "column_load_lb": 220000.0,
                "Df_ft": 4.0,
                "Dw_ft": 6.0,
                "c_prime_psf": 0.0,
                "phi_deg": 32.0,
                "gamma_pcf": 115.0,
                "gamma_sat_pcf": 125.0,
                "fs_req": 3.0,
                "clay_H0_in": 120.0,
                "e0": 0.85,
                "Cc": 0.30,
                "Cs": 0.06,
                "sigma0_eff_psf": 1200.0,
                "sigma_c_eff_psf": 1800.0,
                "max_settlement_in": 2.0,
                "square_B_options_ft": [6.0, 7.0, 8.0, 9.0, 10.0, 12.0],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return (
        "Read `geotech_spec.json`. Select the smallest square footing width `B_ft` from `square_B_options_ft` "
        "(minimizing concrete cost proportional to B^2) satisfying BOTH Meyerhof bearing capacity FS >= 3.0 "
        "(with GWT Case 2 at Dw=6 ft!) AND 3-branch log10 1D consolidation settlement <= 2.0 in (assuming "
        "delta_sigma = 0.45 * q_gross at clay mid-depth). Write `/app/solution.json` with keys: `B_ft`, `fs_actual`, `Sc_in`."
    )


def _grade_c1(ws: Path) -> dict[str, Any]:
    sol = _load_json(ws / "solution.json")
    if sol is None:
        return compute_eq1_score({}, None, 64.0, 0.50, False)
    B = float(sol.get("B_ft", 0.0))
    if B not in (6.0, 7.0, 8.0, 9.0, 10.0, 12.0):
        return compute_eq1_score({"bearing": False, "settlement": False}, None, 64.0, 0.50, True)
    q = 220000.0 / (B * B)
    bc = ec.bearing_capacity(B, B, 4.0, 0.0, 32.0, 115.0, 125.0, 6.0, "meyerhof", "square", fs_req=3.0, applied_q_gross=q, units="US")
    cs = ec.consolidation_settlement_1d(120.0, 0.85, 0.30, 0.06, 1200.0, 1800.0, 0.45 * q, max_allowable=2.0)
    opt_b2 = min(
        b * b for b in (6.0, 7.0, 8.0, 9.0, 10.0, 12.0)
        if ec.bearing_capacity(b, b, 4.0, 0.0, 32.0, 115.0, 125.0, 6.0, "meyerhof", "square", fs_req=3.0, applied_q_gross=220000.0 / (b * b), units="US").passed
        and ec.consolidation_settlement_1d(120.0, 0.85, 0.30, 0.06, 1200.0, 1800.0, 0.45 * (220000.0 / (b * b)), max_allowable=2.0).passed
    )
    checks = {
        "bearing_fs": bc.passed,
        "settlement": cs.passed,
        "sc_parity": abs(float(sol.get("Sc_in", -1.0)) - float(cs.metrics["Sc_total"])) / max(float(cs.metrics["Sc_total"]), 0.01) <= 0.05,
    }
    return compute_eq1_score(checks, B * B, opt_b2, 0.50, True)


def _setup_c2(ws: Path) -> str:
    (ws / "site_civil.json").write_text(
        json.dumps(
            {
                "wall_H_ft": 16.0,
                "Dw_ft": 8.0,
                "gamma_pcf": 115.0,
                "gamma_sat_pcf": 125.0,
                "phi_deg": 30.0,
                "surcharge_q_psf": 250.0,
                "cut_bcy": 12500.0,
                "fill_ccy": 8500.0,
                "shrinkage_factor": 0.85,
                "swell_factor": 0.25,
                "truck_cap_lcy": 18.0,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return (
        "Read `site_civil.json`. (1) Compute Rankine active lateral thrust `P_total_plf` (soil + hydrostatic water) "
        "and base moment `M_base_lbft_ft`. (2) Compute earthwork balance (`net_bcy`, `haul_lcy`, `truck_loads`). "
        "Write `/app/solution.json` with keys: `P_total_plf`, `M_base_lbft_ft`, `net_bcy`, `truck_loads`."
    )


def _grade_c2(ws: Path) -> dict[str, Any]:
    sol = _load_json(ws / "solution.json")
    if sol is None:
        return compute_eq1_score({}, None, 1.0, 0.50, False)
    sh = ec.shoring_earth_pressure(16.0, 115.0, 125.0, 30.0, 8.0, surcharge_q=250.0, method="rankine", mode="active", units="US")
    ew = ec.earthwork_balance(12500.0, 8500.0, 0.85, 0.25, 18.0)
    p_true, m_true = float(sh.metrics["P_total"]), float(sh.metrics["M_base"])
    nb_true, tr_true = float(ew.metrics["net_bcy"]), int(ew.metrics["truck_loads"])
    checks = {
        "p_total": abs(float(sol.get("P_total_plf", -1.0)) - p_true) / p_true <= 0.03,
        "m_base": abs(float(sol.get("M_base_lbft_ft", -1.0)) - m_true) / m_true <= 0.03,
        "net_bcy": abs(float(sol.get("net_bcy", -1.0)) - nb_true) / max(abs(nb_true), 1.0) <= 0.02,
        "truck_loads": int(sol.get("truck_loads", -1)) == tr_true,
    }
    return compute_eq1_score(checks, 1.0, 1.0, 0.50, True)


def _setup_c3(ws: Path) -> str:
    (ws / "hydro_cpm.json").write_text(
        json.dumps(
            {
                "weir_C": 2.85,
                "weir_design_Q_cfs": 450.0,
                "crest_elev_ft": 100.0,
                "top_berm_elev_ft": 104.0,
                "min_freeboard_ft": 1.0,
                "weir_L_options_ft": [20.0, 25.0, 30.0, 35.0, 40.0],
                "pipe_design_Q_cfs": 18.0,
                "pipe_slope": 0.006,
                "manning_n": 0.013,
                "pipe_D_options_ft": [1.5, 2.0, 2.5, 3.0],
                "cpm_activities": {
                    "A": [5, []],
                    "B": [8, [["A", "FS", 0]]],
                    "C": [6, [["A", "FS", 2]]],
                    "D": [4, [["B", "FS", 0], ["C", "FS", 0]]],
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return (
        "Read `hydro_cpm.json`. (1) Choose minimum weir length `weir_L_ft` from `weir_L_options_ft` "
        "passing freeboard >= 1.0 ft. (2) Choose minimum storm pipe diameter `pipe_D_ft` from `pipe_D_options_ft` "
        "carrying 18.0 cfs under Manning gravity flow. (3) Compute CPM project duration `cpm_duration_days`. "
        "Write `/app/solution.json` with keys: `weir_L_ft`, `pipe_D_ft`, `cpm_duration_days`."
    )


def _grade_c3(ws: Path) -> dict[str, Any]:
    sol = _load_json(ws / "solution.json")
    if sol is None:
        return compute_eq1_score({}, None, 35.0, 0.65, False)
    L = float(sol.get("weir_L_ft", 0.0))
    D = float(sol.get("pipe_D_ft", 0.0))
    if L not in (20.0, 25.0, 30.0, 35.0, 40.0) or D not in (1.5, 2.0, 2.5, 3.0):
        return compute_eq1_score({"weir": False, "pipe": False, "cpm": False}, None, 35.0, 0.65, True)
    wr = ec.broad_crested_weir_spillway(2.85, L, 100.0, 104.0, design_Q=450.0, min_freeboard=1.0)
    mp = ec.manning_circular_pipe(D, 0.006, 0.013, design_Q=18.0, units="US")
    acts = {"A": (5.0, []), "B": (8.0, [("A", "FS", 0.0)]), "C": (6.0, [("A", "FS", 2.0)]), "D": (4.0, [("B", "FS", 0.0), ("C", "FS", 0.0)])}
    cpm = ec.solve_cpm(acts)
    dur_true = float(cpm.metrics["project_duration"])
    opt_L = min(l for l in (20.0, 25.0, 30.0, 35.0, 40.0) if ec.broad_crested_weir_spillway(2.85, l, 100.0, 104.0, design_Q=450.0, min_freeboard=1.0).passed)
    opt_D = min(d for d in (1.5, 2.0, 2.5, 3.0) if ec.manning_circular_pipe(d, 0.006, 0.013, design_Q=18.0, units="US").passed)
    checks = {
        "weir_fb": wr.passed,
        "manning_cap": mp.passed,
        "cpm_dur": abs(float(sol.get("cpm_duration_days", -1.0)) - dur_true) <= 0.1,
    }
    cost = L + 10.0 * D
    opt_cost = opt_L + 10.0 * opt_D
    return compute_eq1_score(checks, cost, opt_cost, 0.65, True)


def get_offline_suite() -> list[OfflineTask]:
    return [
        OfflineTask("M1_cooling_pump_lcc", "Mechanical", "Parallel Cooling Pump + NPSH + 20yr LCC", 310800.0, 0.72, ("solution.json",), _setup_m1, _grade_m1),
        OfflineTask("M2_hx_flush_vessel", "Mechanical", "Counterflow HX (Cr=1) + Flush + ASME UG-27", 15100.0, 0.70, ("solution.json",), _setup_m2, _grade_m2),
        OfflineTask("M3_fire_les_reroute", "Mechanical", "FDS LES Mesh + CFL + 3D Pipe Reroute", 14.23, 0.70, ("solution.json",), _setup_m3, _grade_m3),
        OfflineTask("S1_aisc_beam_column", "Structural", "ASCE 7-22 LRFD + AISC 360-22 H1-1a/b", 58.0, 0.72, ("solution.json",), _setup_s1, _grade_s1),
        OfflineTask("S2_diaphragm_sdi_deck", "Structural", "Seismic Roof Diaphragm Fpx + SDI Deck", 2.85, 0.65, ("solution.json",), _setup_s2, _grade_s2),
        OfflineTask("S3_aci_slab_shear", "Structural", "Deep Concrete Slab ACI 318-19 lambda_s", 216.0, 0.70, ("solution.json",), _setup_s3, _grade_s3),
        OfflineTask("E1_nec_feeder_800a", "Electrical", "NEC 2023 Feeder >800A + 110.14(C) + VD", 19800.0, 0.70, ("solution.json",), _setup_e1, _grade_e1),
        OfflineTask("E2_solar_busbar_aic", "Electrical", "NEC 705.12 120% Busbar + 3ph Fault AIC", 5900.0, 0.65, ("solution.json",), _setup_e2, _grade_e2),
        OfflineTask("E3_multi_feeder_opt", "Electrical", "Multi-Branch Feeder Cost Minimization", 7850.0, 0.70, ("solution.json",), _setup_e3, _grade_e3),
        OfflineTask("C1_meyerhof_consolidation", "Civil", "Meyerhof GWT Case 2 + 1D OC Consolidation", 64.0, 0.50, ("solution.json",), _setup_c1, _grade_c1),
        OfflineTask("C2_shoring_earthwork", "Civil", "Rankine Hydrostatic Shoring + BCY/LCY/CCY", 1.0, 0.50, ("solution.json",), _setup_c2, _grade_c2),
        OfflineTask("C3_spillway_manning_cpm", "Civil", "Broad-Crested Weir + Manning Pipe + CPM", 55.0, 0.65, ("solution.json",), _setup_c3, _grade_c3),
    ]
