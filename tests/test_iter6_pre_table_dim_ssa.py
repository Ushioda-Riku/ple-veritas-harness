"""tests/test_iter6_pre_table_dim_ssa.py — Zero-mock tests for table_headers & dim_ssa."""
from __future__ import annotations

from fractions import Fraction

from ple_engine.pre.dim_ssa import (
    check_excel_formula_ssa,
    lookup_dim,
    trap_cross_corpus_dim_conflicts,
)
from ple_engine.pre.table_headers import bind_table_headers_and_units


def test_bind_multi_row_merged_headers_and_cell_unit_override() -> None:
    grid = [
        ["Member", "Design Load", "Design Load", "Deflection"],
        ["Member", "Axial (kips)", "Shear (kN)", "(mm)"],
        ["B-101", "42.5", "18.0", "6.2"],
        ["B-102", "190.0 kN", "22.5", "7.4"],
    ]

    col_specs, cells = bind_table_headers_and_units(grid)

    assert col_specs == [
        ("Member", None),
        ("Design Load :: Axial", "kips"),
        ("Design Load :: Shear", "kN"),
        ("Deflection", "mm"),
    ]

    by_rc = {(c.row, c.col): c for c in cells}

    c_norm = by_rc[(2, 1)]
    assert c_norm.column_path == "Design Load :: Axial"
    assert c_norm.numeric_value == 42.5
    assert c_norm.effective_unit == "kips"
    assert c_norm.flags == []

    c_override = by_rc[(3, 1)]
    assert c_override.numeric_value == 190.0
    assert c_override.effective_unit == "kN"
    assert c_override.flags == ["CELL_UNIT_OVERRIDE:kips->kN"]

    assert by_rc[(2, 3)].effective_unit == "mm"
    assert by_rc[(2, 3)].numeric_value == 6.2


def test_dim_ssa_traps_unconverted_force_sum() -> None:
    env = {"CELL_B_4": lookup_dim("kN"), "CELL_C_4": lookup_dim("kip")}
    inferred, violations = check_excel_formula_ssa("=B4 + C4", env)

    assert inferred is not None
    assert any(v.startswith("UNCONVERTED_UNIT_SUM:") for v in violations)


def test_dim_ssa_traps_dimension_mismatch_add_sub() -> None:
    env = {"CELL_B_4": lookup_dim("m"), "CELL_C_4": lookup_dim("kg")}
    _, violations = check_excel_formula_ssa("=B4 + C4", env)

    assert any(v.startswith("DIM_MISMATCH_ADD_SUB:") for v in violations)


def test_dim_ssa_traps_offset_temp_addition_but_allows_subtraction() -> None:
    env = {"CELL_B_4": lookup_dim("°C"), "CELL_C_4": lookup_dim("°C")}

    _, add_violations = check_excel_formula_ssa("=B4 + C4", env)
    assert any(v.startswith("OFFSET_TEMP_ADDITION:") for v in add_violations)

    diff_dim, sub_violations = check_excel_formula_ssa("=B4 - C4", env)
    assert sub_violations == []
    assert diff_dim is not None and diff_dim.datum == "DIFF"


def test_dim_ssa_valid_moment_product() -> None:
    env = {"CELL_B_4": lookup_dim("kN"), "CELL_C_4": lookup_dim("m")}
    inferred, violations = check_excel_formula_ssa("=B4 * C4", env)

    assert violations == []
    assert inferred is not None
    assert inferred.vec == (Fraction(2), Fraction(1), Fraction(-2), Fraction(0), Fraction(0))


def test_cross_corpus_traps_gauge_vs_abs_and_dim_mismatch() -> None:
    observations = [
        ("TAG:V-101.design_pressure", "spec.pdf:p12", "psig"),
        ("TAG:V-101.design_pressure", "calc.xlsx!C4", "psia"),
        ("TAG:B-101.load", "spec.pdf:p5", "kN"),
        ("TAG:B-101.load", "drawing.dxf:H12", "MPa"),
        ("TAG:C-101.length", "drawing.dxf:H99", "mm"),
        ("TAG:C-101.length", "calc.xlsx!D2", "m"),
    ]

    traps = trap_cross_corpus_dim_conflicts(observations)

    assert any(t.startswith("GAUGE_VS_ABS_CONFLICT:TAG:V-101.design_pressure:") for t in traps)
    assert any(t.startswith("CROSS_CORPUS_DIM_MISMATCH:TAG:B-101.load:") for t in traps)
    assert not any("TAG:C-101.length" in t for t in traps)
