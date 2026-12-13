import math
import pytest
from ple_engine.domains.hardened_mech_struct import (
    aci_318_rc_beam_flexure_and_ld,
    asme_b31_3_wall_thickness,
    serviceability_deflection_check,
    shaft_goodman_fatigue,
)


def test_asme_b31_3_zero_pressure_and_thick_wall_boundaries():
    r_zero = asme_b31_3_wall_thickness(0.0, 6.625, 20000.0, corrosion_allow=0.0625, mill_tol=0.125, t_nom_selected=0.080)
    assert r_zero.passed and math.isclose(r_zero.metrics["t_nom_req"], 0.0625 / 0.875, abs_tol=1e-5)

    assert not asme_b31_3_wall_thickness(500.0, 6.0, 20000.0, nps_in=6.0).passed
    assert not asme_b31_3_wall_thickness(8000.0, 6.625, 20000.0, E_joint=1.0).passed


def test_shaft_compressive_mean_with_nonzero_torsion():
    r_zero_ax = shaft_goodman_fatigue(1.5, M_a=2000, M_m=0, T_a=0, T_m=3000, Sy=60000, Sut=80000, Se=30000, F_m=0.0)
    r_comp_ax = shaft_goodman_fatigue(1.5, M_a=2000, M_m=0, T_a=0, T_m=3000, Sy=60000, Sut=80000, Se=30000, F_m=-20000.0)
    assert r_comp_ax.metrics["n_y"] < r_zero_ax.metrics["n_y"]
    assert math.isclose(r_comp_ax.metrics["n_f"], r_zero_ax.metrics["n_f"], rel_tol=1e-5)


def test_aci_318_high_strength_concrete_and_ld_caps():
    r_10k = aci_318_rc_beam_flexure_and_ld(14, 22, fc_psi=10000, fy_psi=60000, As_in2=3.0, Mu_kip_ft=250, db_in=1.0, cb_in=2.0)
    r_12k = aci_318_rc_beam_flexure_and_ld(14, 22, fc_psi=12000, fy_psi=60000, As_in2=3.0, Mu_kip_ft=250, db_in=1.0, cb_in=2.0)
    assert r_12k.metrics["beta1"] == 0.65
    assert r_12k.metrics["l_d_req_in"] == r_10k.metrics["l_d_req_in"]
    assert r_12k.metrics["As_min_in2"] > r_10k.metrics["As_min_in2"]


def test_aci_318_12_inch_ld_floor_and_ksi_guard():
    with pytest.raises(ValueError, match="psi"):
        aci_318_rc_beam_flexure_and_ld(12, 20, fc_psi=5.0, fy_psi=60.0, As_in2=2.0, Mu_kip_ft=100)
    r = aci_318_rc_beam_flexure_and_ld(12, 20, fc_psi=10000, fy_psi=60000, As_in2=2.0, Mu_kip_ft=150, db_in=0.375, cb_in=2.0)
    assert r.metrics["l_d_req_in"] == 12.0


def test_serviceability_zero_live_load_and_creep():
    r = serviceability_deflection_check(20.0, 29000.0, 500.0, w_dead_klf=1.0, w_live_klf=0.0, creep_lambda=2.0)
    assert r.metrics["delta_live_in"] == 0.0
    assert math.isinf(r.metrics["actual_L_over_delta_live"])
    assert math.isclose(r.metrics["delta_total_in"], 3.0 * r.metrics["delta_dead_in"], abs_tol=1e-3)


def test_serviceability_cantilever_and_fixed_fixed_exact_ratios():
    ss = serviceability_deflection_check(20.0, 29000.0, 600.0, w_live_klf=1.0, support="simply_supported")
    ff = serviceability_deflection_check(20.0, 29000.0, 600.0, w_live_klf=1.0, support="fixed_fixed")
    ct = serviceability_deflection_check(20.0, 29000.0, 600.0, w_live_klf=1.0, support="cantilever")
    assert math.isclose(ff.metrics["delta_live_in"], ss.metrics["delta_live_in"] / 5.0, abs_tol=1e-3)
    assert math.isclose(ct.metrics["delta_live_in"], ss.metrics["delta_live_in"] * 9.6, abs_tol=1e-2)
