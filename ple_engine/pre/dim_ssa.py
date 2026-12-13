"""ple_engine/pre/dim_ssa.py — Pure-stdlib Abelian-group dimensional SSA & Excel formula checker."""
from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from fractions import Fraction

# SI base exponent vector: (L, M, T, I, Theta)
DimVec = tuple[Fraction, Fraction, Fraction, Fraction, Fraction]
_Z = Fraction(0)
_DIM_ZERO: DimVec = (_Z, _Z, _Z, _Z, _Z)


def _v(L: int = 0, M: int = 0, T: int = 0, I: int = 0, Th: int = 0) -> DimVec:
    return (Fraction(L), Fraction(M), Fraction(T), Fraction(I), Fraction(Th))


# unit -> (DimVec, datum: "ABS" | "DIFF" | "GAUGE" | "MUL")
_UNIT_DIMS: dict[str, tuple[DimVec, str]] = {
    "m": (_v(L=1), "MUL"), "mm": (_v(L=1), "MUL"), "cm": (_v(L=1), "MUL"),
    "ft": (_v(L=1), "MUL"), "in": (_v(L=1), "MUL"),
    "m2": (_v(L=2), "MUL"), "m²": (_v(L=2), "MUL"), "ft2": (_v(L=2), "MUL"),
    "m3": (_v(L=3), "MUL"), "m³": (_v(L=3), "MUL"),
    "kg": (_v(M=1), "MUL"), "lb": (_v(M=1), "MUL"), "lbm": (_v(M=1), "MUL"),
    "s": (_v(T=1), "MUL"), "hr": (_v(T=1), "MUL"),
    "n": (_v(L=1, M=1, T=-2), "MUL"), "kn": (_v(L=1, M=1, T=-2), "MUL"),
    "lbf": (_v(L=1, M=1, T=-2), "MUL"), "kip": (_v(L=1, M=1, T=-2), "MUL"), "kips": (_v(L=1, M=1, T=-2), "MUL"),
    "pa": (_v(L=-1, M=1, T=-2), "ABS"), "kpa": (_v(L=-1, M=1, T=-2), "ABS"), "mpa": (_v(L=-1, M=1, T=-2), "ABS"),
    "psi": (_v(L=-1, M=1, T=-2), "ABS"), "psia": (_v(L=-1, M=1, T=-2), "ABS"), "ksi": (_v(L=-1, M=1, T=-2), "ABS"),
    "psig": (_v(L=-1, M=1, T=-2), "GAUGE"), "barg": (_v(L=-1, M=1, T=-2), "GAUGE"), "kpag": (_v(L=-1, M=1, T=-2), "GAUGE"),
    "psid": (_v(L=-1, M=1, T=-2), "DIFF"),
    "k": (_v(Th=1), "ABS"), "°c": (_v(Th=1), "ABS"), "°f": (_v(Th=1), "ABS"),
    "Δ°c": (_v(Th=1), "DIFF"), "Δ°f": (_v(Th=1), "DIFF"),
    "w": (_v(L=2, M=1, T=-3), "MUL"), "kw": (_v(L=2, M=1, T=-3), "MUL"),
    "%": (_DIM_ZERO, "MUL"), "dimensionless": (_DIM_ZERO, "MUL"),
}

_CELL_REF_RE = re.compile(r"\$?([A-Z]{1,3})\$?(\d+)")


@dataclass(frozen=True, slots=True)
class DimType:
    vec: DimVec
    datum: str  # "ABS" | "DIFF" | "GAUGE" | "MUL"
    raw_unit: str


def _add_vec(a: DimVec, b: DimVec, sign: int = 1) -> DimVec:
    return tuple(x + sign * y for x, y in zip(a, b))  # type: ignore[return-value]


def _scale_vec(a: DimVec, k: Fraction) -> DimVec:
    return tuple(x * k for x in a)  # type: ignore[return-value]


def lookup_dim(unit: str) -> DimType:
    key = unit.strip().lower()
    if key not in _UNIT_DIMS:
        raise KeyError(f"Unknown unit for dimensional SSA: {unit!r}")
    vec, datum = _UNIT_DIMS[key]
    return DimType(vec=vec, datum=datum, raw_unit=unit)


def check_excel_formula_ssa(
    formula: str,
    ssa_env: dict[str, DimType],
) -> tuple[DimType | None, list[str]]:
    """Static dimensional check on an Excel arithmetic formula against known cell SSA types."""
    expr = formula.lstrip("=").replace("^", "**")
    expr = _CELL_REF_RE.sub(lambda m: f"CELL_{m.group(1)}_{m.group(2)}", expr)
    violations: list[str] = []
    try:
        tree = ast.parse(expr, mode="eval").body
    except SyntaxError as exc:
        return None, [f"FORMULA_PARSE_ERROR:{exc}"]

    def eval_node(node: ast.AST) -> DimType:
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return DimType(_DIM_ZERO, "MUL", "scalar")
        if isinstance(node, ast.Name):
            if node.id in ssa_env:
                return ssa_env[node.id]
            violations.append(f"UNBOUND_CELL_DIM:{node.id}")
            return DimType(_DIM_ZERO, "MUL", "unknown")
        if isinstance(node, ast.UnaryOp):
            return eval_node(node.operand)
        if isinstance(node, ast.BinOp):
            left, right = eval_node(node.left), eval_node(node.right)
            if isinstance(node.op, (ast.Add, ast.Sub)):
                if left.vec != right.vec:
                    violations.append(f"DIM_MISMATCH_ADD_SUB:{left.raw_unit} vs {right.raw_unit}")
                elif left.raw_unit.lower() != right.raw_unit.lower() and "scalar" not in (left.raw_unit, right.raw_unit):
                    violations.append(f"UNCONVERTED_UNIT_SUM:{left.raw_unit} + {right.raw_unit}")
                if isinstance(node.op, ast.Add) and left.datum == "ABS" and right.datum == "ABS" and left.vec[4] != 0:
                    violations.append(f"OFFSET_TEMP_ADDITION:{left.raw_unit} + {right.raw_unit}")
                out_datum = "DIFF" if (isinstance(node.op, ast.Sub) and left.datum == "ABS" and right.datum == "ABS") else left.datum
                return DimType(left.vec, out_datum, left.raw_unit)
            if isinstance(node.op, ast.Mult):
                if "GAUGE" in (left.datum, right.datum) or (left.datum == "ABS" and left.vec[4] != 0) or (right.datum == "ABS" and right.vec[4] != 0):
                    violations.append(f"OFFSET_OR_GAUGE_PRODUCT:{left.raw_unit} * {right.raw_unit}")
                return DimType(_add_vec(left.vec, right.vec, +1), "MUL", f"({left.raw_unit}*{right.raw_unit})")
            if isinstance(node.op, ast.Div):
                return DimType(_add_vec(left.vec, right.vec, -1), "MUL", f"({left.raw_unit}/{right.raw_unit})")
            if isinstance(node.op, ast.Pow) and isinstance(node.right, ast.Constant) and isinstance(node.right.value, (int, float)):
                return DimType(_scale_vec(left.vec, Fraction(str(node.right.value))), "MUL", f"({left.raw_unit}^{node.right.value})")
        return DimType(_DIM_ZERO, "MUL", "unsupported")

    inferred = eval_node(tree)
    return inferred, violations


def trap_cross_corpus_dim_conflicts(
    observations: list[tuple[str, str, str]],
) -> list[str]:
    """Flags any physical-dimension or gauge/abs datum mismatch for the same entity slot across files."""
    seen: dict[str, tuple[DimType, str]] = {}
    traps: list[str] = []
    for key, loc, unit in observations:
        try:
            dt = lookup_dim(unit)
        except KeyError as exc:
            traps.append(f"UNKNOWN_UNIT:{key}@{loc}:{exc}")
            continue
        if key not in seen:
            seen[key] = (dt, loc)
            continue
        prev_dt, prev_loc = seen[key]
        if prev_dt.vec != dt.vec:
            traps.append(f"CROSS_CORPUS_DIM_MISMATCH:{key}:{prev_dt.raw_unit}@{prev_loc} != {dt.raw_unit}@{loc}")
        elif prev_dt.datum != dt.datum and {"GAUGE", "ABS"} == {prev_dt.datum, dt.datum}:
            traps.append(f"GAUGE_VS_ABS_CONFLICT:{key}:{prev_dt.raw_unit}@{prev_loc} vs {dt.raw_unit}@{loc}")
    return traps
