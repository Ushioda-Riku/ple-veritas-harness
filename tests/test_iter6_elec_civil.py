import math
import pytest
from ple_engine.domains import hardened_elec_civil as ec


def test_hardy_cross_two_loop_shared_pipe_and_flow_reversal():
    pipes = [
        ec.PipeEdge("P0", length_m=300.0, diameter_m=0.25, q_init_m3s=0.07, c_hw=130.0),
        ec.PipeEdge("P1", length_m=400.0, diameter_m=0.20, q_init_m3s=0.05, c_hw=130.0),
        ec.PipeEdge("P2", length_m=200.0, diameter_m=0.15, q_init_m3s=-0.01, c_hw=130.0),
        ec.PipeEdge("P3", length_m=400.0, diameter_m=0.20, q_init_m3s=0.08, c_hw=130.0),
        ec.PipeEdge("P4", length_m=300.0, diameter_m=0.25, q_init_m3s=0.04, c_hw=130.0),
    ]
    loops = [[(0, +1), (2, +1), (1, -1)], [(3, +1), (4, -1), (2, -1)]]
    res = ec.hardy_cross_network(pipes, loops, method="hazen_williams", tol_m3s=1e-7)
    assert res["converged"] and res["max_loop_head_imbalance_m"] < 1e-4

    f = res["flows_m3s"]
    assert math.isclose(f["P0"] + f["P1"], 0.12, abs_tol=1e-6)
    assert math.isclose(f["P3"] + f["P4"], 0.12, abs_tol=1e-6)
    assert math.isclose(f["P0"] - f["P2"], f["P3"], abs_tol=1e-6)

    h = res["head_losses_m"]
    assert abs(h["P0"] + h["P2"] - h["P1"]) < 1e-4
    assert abs(h["P3"] - h["P4"] - h["P2"]) < 1e-4


def test_stormwater_uscs_volume_ft3_and_cn100_p0_boundary():
    res = ec.stormwater_runoff(method="scs_cn", units="USCS", precip=4.5, cn=80.0, area=2.0)
    expected_q_in = (4.0 ** 2) / (4.0 + 2.5)
    expected_ft3 = (expected_q_in / 12.0) * 2.0 * 43560.0
    assert math.isclose(res["Q_depth"], expected_q_in, rel_tol=1e-9)
    assert res["volume_unit"] == "ft3"
    assert math.isclose(res["runoff_volume"], expected_ft3, rel_tol=1e-9)

    zero_cn100 = ec.stormwater_runoff(method="scs_cn", units="SI", precip=0.0, cn=100.0, area=1.0)
    assert zero_cn100["Q_depth"] == 0.0 and zero_cn100["runoff_volume"] == 0.0
    wet_cn100 = ec.stormwater_runoff(method="scs_cn", units="SI", precip=50.0, cn=100.0, area=1.0)
    assert math.isclose(wet_cn100["Q_depth"], 50.0) and math.isclose(wet_cn100["runoff_volume"], 500.0)


def test_transformer_primary_only_under_9a_and_under_2a():
    res_mid = ec.transformer_and_grounding_check(
        load_kva=4.5, xfmr_kva=5.0, v_pri_ll_v=480.0, v_sec_ll_v=208.0, ocpd_pri_a=15.0, ocpd_sec_a=None,
    )
    assert res_mid.status == "FAIL" and res_mid.governing_mode == "primary_ocpd_450_3B"
    assert math.isclose(res_mid.intermediates["max_pri_OCPD_A"], 1.67 * res_mid.intermediates["I_pri_FLA_A"], rel_tol=1e-9)

    res_low = ec.transformer_and_grounding_check(
        load_kva=0.9, xfmr_kva=1.0, v_pri_ll_v=480.0, v_sec_ll_v=120.0, ocpd_pri_a=3.5, ocpd_sec_a=None,
    )
    assert res_low.status == "PASS"
    assert math.isclose(res_low.intermediates["max_pri_OCPD_A"], 3.0 * res_low.intermediates["I_pri_FLA_A"], rel_tol=1e-9)


def test_transformer_egc_no_upsize_vs_250_122b_upsize():
    res = ec.transformer_and_grounding_check(
        load_kva=60.0, xfmr_kva=75.0, v_pri_ll_v=480.0, v_sec_ll_v=208.0,
        ocpd_pri_a=200.0, ocpd_sec_a=250.0,
        phase_kcmil_orig=105.6, phase_kcmil_actual=105.6,
        egc_kcmil_table=41.74, egc_kcmil_actual=41.74,
    )
    assert res.status == "PASS" and math.isclose(res.intermediates["EGC_kcmil_req"], 41.74)


def test_radial_vd_tree_cycle_and_missing_parent_guards():
    cyclic = [
        ec.RadialSegment("A", "B", "feeder", 100.0, 480.0, 50.0, 0.3, 0.1, 0.9),
        ec.RadialSegment("B", "A", "feeder", 100.0, 480.0, 50.0, 0.3, 0.1, 0.9),
    ]
    with pytest.raises(ValueError, match="Cycle detected"):
        ec.cumulative_radial_vd_tree(cyclic)

    orphan = [ec.RadialSegment("BR1", "NON_EXISTENT", "branch", 20.0, 120.0, 20.0, 2.5, 0.18, 0.95, phases=1)]
    with pytest.raises(ValueError, match="Missing parent_id"):
        ec.cumulative_radial_vd_tree(orphan)


def test_radial_vd_tree_parallel_conductors_cure_cumulative_fail():
    segs = [
        ec.RadialSegment("MDP", None, "feeder", 200.0, 480.0, 100.0, 0.35, 0.14, 0.90, phases=3, n_parallel=2),
        ec.RadialSegment("SUB1", "MDP", "feeder", 80.0, 208.0, 50.0, 0.55, 0.15, 0.90, phases=3, n_parallel=2),
        ec.RadialSegment("BR1", "SUB1", "branch", 16.0, 120.0, 30.0, 2.50, 0.18, 0.95, phases=1, n_parallel=1),
    ]
    res = ec.cumulative_radial_vd_tree(segs)
    assert res.status == "PASS" and res.intermediates["cumulative_vd_pct"]["BR1"] <= 5.0
    assert res.intermediates["worst_path"] == ["MDP", "SUB1", "BR1"]
