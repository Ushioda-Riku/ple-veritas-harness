from __future__ import annotations

import numpy as np
import pytest

from ple_engine.main.mep_corner_overlap import (
    Capsule,
    OBB,
    capsule_obb_distance,
    check_shallow_overlap,
    trim_same_service_corner,
)


def _rot_z(deg: float) -> np.ndarray:
    th = np.deg2rad(deg)
    c, s = np.cos(th), np.sin(th)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def test_isometric_pipe_beam_distance_accuracy():
    R45 = _rot_z(45.0)
    beam = OBB(
        center=np.array([1.0, -2.0, 3.0]),
        axes=R45,
        half_extents=np.array([2.0, 0.10, 0.10]),
    )
    u_par = R45[:, 0]
    n_perp = R45[:, 1]
    pipe_radius = 0.05

    p0 = beam.center - 1.5 * u_par + 0.30 * n_perp
    p1 = beam.center + 1.5 * u_par + 0.30 * n_perp

    res = capsule_obb_distance(p0, p1, radius=pipe_radius, obb=beam)
    assert res.distance == pytest.approx(0.20, abs=1e-12)
    assert res.signed_clearance == pytest.approx(0.15, abs=1e-12)
    assert np.linalg.norm(res.point_capsule - res.point_obb) == pytest.approx(0.20, abs=1e-12)

    p0_in = beam.center - 1.5 * u_par + 0.12 * n_perp
    p1_in = beam.center + 1.5 * u_par + 0.12 * n_perp
    res_in = capsule_obb_distance(p0_in, p1_in, radius=pipe_radius, obb=beam)
    assert res_in.distance == pytest.approx(0.02, abs=1e-12)
    assert res_in.signed_clearance == pytest.approx(-0.03, abs=1e-12)


def test_same_service_corner_trim_half_width_plus_15mm():
    primary_tray = OBB(
        center=np.array([5.0, 0.0, 3.0]),
        axes=np.eye(3),
        half_extents=np.array([5.0, 0.15, 0.05]),
    )
    sec_p0 = np.array([4.0, 0.0, 3.0])
    sec_p1 = np.array([4.0, 3.0, 3.0])

    trim = trim_same_service_corner(
        primary=primary_tray,
        secondary_p0=sec_p0,
        secondary_p1=sec_p1,
        secondary_radius=0.15,
        flange_gap_m=0.015,
        joint_tol_min_m=0.002,
        joint_tol_max_m=0.250,
        include_endcap_radius=False,
    )

    assert trim.trimmed is True
    assert trim.trimmed_end == "start"
    assert trim.trim_distance_m == pytest.approx(0.165, abs=1e-12)
    assert trim.resulting_gap_m == pytest.approx(0.015, abs=1e-12)
    assert trim.within_joint_tolerance is True
    assert trim.remaining_length_m == pytest.approx(2.835, abs=1e-12)
    assert np.allclose(trim.new_p0, np.array([4.0, 0.165, 3.0]), atol=1e-12)
    assert np.allclose(trim.new_p1, sec_p1, atol=1e-12)

    sec_obb = OBB(
        center=0.5 * (trim.new_p0 + trim.new_p1),
        axes=np.eye(3),
        half_extents=np.array([0.15, 0.5 * trim.remaining_length_m, 0.05]),
    )
    ov = check_shallow_overlap(primary_tray, sec_obb, tol_mm=0.2, allow_touching=False)
    assert ov.passed is True
    assert ov.status == "clear"
    assert ov.signed_distance_m == pytest.approx(0.015, abs=1e-9)


def test_shallow_0p35mm_overlap_rejected():
    tray = OBB(
        center=np.array([5.0, 0.0, 3.0]),
        axes=np.eye(3),
        half_extents=np.array([5.0, 0.15, 0.05]),
    )
    beam = OBB(
        center=np.array([5.0, 0.0, 3.05 + 0.20 - 0.00035]),
        axes=np.eye(3),
        half_extents=np.array([0.20, 1.0, 0.20]),
    )

    res = check_shallow_overlap(tray, beam, tol_mm=0.2, allow_touching=False)
    assert res.passed is False
    assert res.status == "shallow_overlap"
    assert res.overlap_mm == pytest.approx(0.35, abs=1e-6)
    assert res.signed_distance_m == pytest.approx(-0.00035, abs=1e-9)
    assert res.raw_residual_m == pytest.approx(0.00015, abs=1e-9)


def test_zero_mm_touching_rejected_when_allow_touching_false():
    box_a = OBB(center=np.array([0.0, 0.0, 0.0]), axes=np.eye(3), half_extents=np.array([1.0, 1.0, 1.0]))
    box_b = OBB(center=np.array([2.0, 0.0, 0.0]), axes=np.eye(3), half_extents=np.array([1.0, 1.0, 1.0]))

    res_strict = check_shallow_overlap(box_a, box_b, tol_mm=0.2, allow_touching=False)
    assert res_strict.passed is False
    assert res_strict.status == "touching_disallowed"
    assert res_strict.overlap_mm == pytest.approx(0.0, abs=1e-9)
    assert res_strict.signed_distance_m == pytest.approx(0.0, abs=1e-9)
    assert res_strict.raw_residual_m > 0.0

    pipe = Capsule(p0=np.array([1.10, -2.0, 0.0]), p1=np.array([1.10, 2.0, 0.0]), radius=0.10)
    res_pipe = check_shallow_overlap(pipe, box_a, tol_mm=0.2, allow_touching=False)
    assert res_pipe.passed is False
    assert res_pipe.status == "touching_disallowed"

    res_relaxed = check_shallow_overlap(box_a, box_b, tol_mm=0.2, allow_touching=True)
    assert res_relaxed.passed is True
    assert res_relaxed.status == "clear"
