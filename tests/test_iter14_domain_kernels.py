"""tests/test_iter14_domain_kernels.py — Zero-mock pytest suite for 6 new PE domain kernels."""
from __future__ import annotations

import math
import pytest

from ple_engine.domains import hardened_elec_civil as ec
from ple_engine.domains.hardened_mech_struct import (
    aisc_360_conn_and_pm,
    ashrae_hvac_coil_and_duct,
    asme_b31_3_thermal_expansion,
)


def test_ashrae_hvac_coil_and_duct_pass() -> None:
    res = ashrae_hvac_coil_and_duct(
        cfm=4000.0, dh_btu_lb=8.0, dt_db_f=20.0, gpm=28.8, dt_w_f=10.0,
        duct_w_in=24.0, duct_h_in=16.0, length_ft=100.0, sum_k=1.5,
    )
    assert res.passed is True
    assert res.metrics["shr"] == 0.6
    assert res.metrics["balance_err_pct"] == 0.0
    assert res.metrics["vel_fpm"] == 1500.0
    assert res.metrics["governing_ratio"] == 0.75
    assert res.metrics["margin"] == 0.25


def test_ashrae_hvac_coil_and_duct_fail_and_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="finite"):
        ashrae_hvac_coil_and_duct(float("nan"), 8.0, 20.0, 28.8, 10.0, 24.0, 16.0, 100.0)
    with pytest.raises(ValueError, match="> 0"):
        ashrae_hvac_coil_and_duct(4000.0, 8.0, 20.0, 28.8, 10.0, -24.0, 16.0, 100.0)
    bad = ashrae_hvac_coil_and_duct(4000.0, 8.0, 40.0, 10.0, 10.0, 24.0, 16.0, 100.0)
    assert bad.passed is False
    assert any("SHR" in e for e in bad.errors)
    assert any("imbalance" in e for e in bad.errors)


def test_asme_b31_3_thermal_expansion_pass() -> None:
    res = asme_b31_3_thermal_expansion(
        D_od_in=6.625, L_run_ft=100.0, L_leg_ft=18.0, dT_f=250.0,
        alpha_in_in_f=6.5e-6, Ec_psi=29.5e6, Sc_psi=20000.0, Sh_psi=20000.0, nps_in=6.0,
    )
    assert res.passed is True
    assert res.metrics["sa_eq"] == "1a"
    assert res.metrics["sa_psi"] == 30000.0
    assert res.metrics["se_psi"] < res.metrics["sa_psi"]


def test_asme_b31_3_thermal_expansion_nps_mismatch_and_overstress() -> None:
    with pytest.raises(ValueError, match="finite"):
        asme_b31_3_thermal_expansion(6.625, 100.0, 18.0, float("nan"), 6.5e-6, 29.5e6, 20000.0, 20000.0)
    with pytest.raises(ValueError, match="> 0"):
        asme_b31_3_thermal_expansion(6.625, 100.0, -5.0, 250.0, 6.5e-6, 29.5e6, 20000.0, 20000.0)
    bad = asme_b31_3_thermal_expansion(6.0, 100.0, 10.0, 250.0, 6.5e-6, 29.5e6, 20000.0, 20000.0, nps_in=6.0)
    assert bad.passed is False
    assert any("NPS-vs-OD" in e for e in bad.errors)
    assert any("Expansion stress" in e for e in bad.errors)


def test_aisc_360_conn_and_pm_pass() -> None:
    res = aisc_360_conn_and_pm(
        Pr_kip=150.0, Pc_kip=500.0, Mrx_kft=120.0, Mcx_kft=250.0,
        bolt_vu_kip=50.0, n_bolts=4, weld_vu_kip=40.0, weld_w_in=0.25, weld_L_in=12.0,
    )
    assert res.passed is True
    assert res.metrics["pm_eq"] == "H1-1a"
    assert math.isclose(res.metrics["pm_ir"], 0.7267, abs_tol=1e-4)


def test_aisc_360_conn_and_pm_h1_1b_fail_and_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="> 0"):
        aisc_360_conn_and_pm(Pr_kip=50.0, Pc_kip=0.0, Mrx_kft=100.0, Mcx_kft=250.0)
    with pytest.raises(ValueError, match="finite"):
        aisc_360_conn_and_pm(Pr_kip=float("inf"), Pc_kip=500.0, Mrx_kft=100.0, Mcx_kft=250.0)
    bad = aisc_360_conn_and_pm(Pr_kip=50.0, Pc_kip=500.0, Mrx_kft=245.0, Mcx_kft=250.0, bolt_vu_kip=100.0, n_bolts=2)
    assert bad.passed is False
    assert bad.metrics["pm_eq"] == "H1-1b"
    assert any("Bolt demand" in e for e in bad.errors)


def test_motor_start_voltage_dip_pass() -> None:
    res = ec.motor_start_voltage_dip_check(
        xfmr_kva=1000.0, v_ll_v=480.0, z_xfmr_pu=0.0575, motor_lr_kva=900.0,
        util_sc_mva=100.0, cable_len_m=40.0, r_ohm_km=0.25, x_ohm_km=0.14,
        max_dip_pct=15.0, lr_torque_pu=1.5, load_torque_pu=0.8,
    )
    d = res.intermediates["details"]
    assert res.status == "PASS" and d["voltage_dip_pct"] < 15.0 and d["starting_torque_pu"] > 0.8


def test_motor_start_voltage_dip_fail_and_invalid_inputs() -> None:
    res = ec.motor_start_voltage_dip_check(300.0, 480.0, 0.06, 1200.0, max_dip_pct=15.0, lr_torque_pu=1.2, load_torque_pu=0.95)
    assert res.status == "FAIL" and res.intermediates["details"]["voltage_dip_pct"] > 15.0
    with pytest.raises(ValueError, match="finite"):
        ec.motor_start_voltage_dip_check(float("nan"), 480.0, 0.06, 500.0)
    with pytest.raises(ValueError):
        ec.motor_start_voltage_dip_check(500.0, 480.0, -0.05, 500.0)


def test_detention_pond_and_culvert_pass() -> None:
    inflow = [0.0, 0.5, 1.5, 2.5, 2.0, 1.0, 0.4, 0.1, 0.0]
    stage_stor = [(0.0, 0.0), (1.0, 800.0), (2.0, 2000.0), (3.0, 3600.0)]
    res = ec.detention_pond_and_culvert_check(
        inflow_m3s=inflow, dt_s=300.0, stage_storage_m_m3=stage_stor,
        orifice_a_m2=0.15, orifice_cd=0.62, weir_l_m=2.0, weir_cw=1.7, weir_crest_m=2.2,
        q_pre_max_m3s=1.2, hw_max_m=2.6, culvert_len_m=25.0, culvert_d_m=0.8,
    )
    assert res.status == "PASS" and res.intermediates["details"]["Q_out_peak_m3s"] < 1.2


def test_detention_pond_culvert_headwater_fail_and_negative_inflow() -> None:
    inflow = [0.0, 1.0, 3.0, 2.5, 1.0, 0.0]
    stage_stor = [(0.0, 0.0), (1.0, 600.0), (2.0, 1500.0)]
    res = ec.detention_pond_and_culvert_check(
        inflow_m3s=inflow, dt_s=300.0, stage_storage_m_m3=stage_stor,
        orifice_a_m2=0.20, orifice_cd=0.62, weir_l_m=3.0, weir_cw=1.7, weir_crest_m=1.5,
        q_pre_max_m3s=5.0, hw_max_m=2.5, culvert_len_m=30.0, culvert_d_m=0.35,
    )
    assert res.status == "FAIL" and res.governing_mode == "headwater"
    with pytest.raises(ValueError, match=">= 0"):
        ec.detention_pond_and_culvert_check([-0.1, 1.0], 300.0, stage_stor, 0.1, 0.6, 1.0, 1.7, 1.5, 2.0, 2.5)


def test_retaining_wall_rankine_vs_coulomb_pass() -> None:
    rk = ec.retaining_wall_stability_check(4.0, 3.0, 260.0, 460.0, 32.0, 18.5, 0.55, 200.0, surcharge_kpa=10.0, method="rankine")
    cb = ec.retaining_wall_stability_check(4.0, 3.0, 260.0, 460.0, 32.0, 18.5, 0.55, 200.0, surcharge_kpa=10.0, method="coulomb", delta_deg=15.0)
    assert rk.status == "PASS" and cb.status == "PASS"
    assert cb.intermediates["details"]["FS_sliding"] > rk.intermediates["details"]["FS_sliding"]
    assert math.isclose(rk.intermediates["details"]["Ka"], math.tan(math.radians(29.0)) ** 2, rel_tol=1e-9)


def test_retaining_wall_high_groundwater_fail_and_nan_rejection() -> None:
    res = ec.retaining_wall_stability_check(4.0, 3.0, 260.0, 460.0, 32.0, 18.5, 0.55, 200.0, surcharge_kpa=10.0, gamma_sat_kn_m3=20.0, hw_m=3.5)
    assert res.status == "FAIL" and res.governing_mode == "sliding"
    with pytest.raises(ValueError, match="finite"):
        ec.retaining_wall_stability_check(4.0, 3.0, float("inf"), 460.0, 32.0, 18.5, 0.55, 200.0)
    with pytest.raises(ValueError):
        ec.retaining_wall_stability_check(-4.0, 3.0, 260.0, 460.0, 32.0, 18.5, 0.55, 200.0)
