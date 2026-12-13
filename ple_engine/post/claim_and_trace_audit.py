"""AST-safe engineering claim re-derivation with provenance auditing & ablation trace logger."""
from __future__ import annotations

import ast
import hashlib
import json
import math
import operator
import os
import tempfile
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence


class UnsafeExpressionError(ValueError):
    pass


class MissingInputError(KeyError):
    pass


class NonFiniteResultError(ArithmeticError):
    pass


_MAX_AST_NODES = 256
_MAX_AST_DEPTH = 32
_MAX_EXPONENT = 1000.0

_SAFE_BIN_OPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_SAFE_UNARY_OPS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_SAFE_CONSTANTS: dict[str, float] = {"pi": math.pi, "e": math.e, "tau": math.tau}

_SAFE_FUNCTIONS: dict[str, Callable[..., float]] = {
    "abs": abs, "min": min, "max": max, "round": round,
    "sqrt": math.sqrt, "exp": math.exp, "log": math.log, "log10": math.log10, "log2": math.log2,
    "sin": math.sin, "cos": math.cos, "tan": math.tan,
    "asin": math.asin, "acos": math.acos, "atan": math.atan, "atan2": math.atan2,
    "sinh": math.sinh, "cosh": math.cosh, "tanh": math.tanh, "hypot": math.hypot,
    "ceil": lambda x: float(math.ceil(x)), "floor": lambda x: float(math.floor(x)),
    "radians": math.radians, "degrees": math.degrees, "pow": math.pow,
}


def _parse_checked_ast(expr: str) -> ast.Expression:
    if not isinstance(expr, str) or not expr.strip():
        raise UnsafeExpressionError("Expression must be a non-empty string.")
    try:
        tree = ast.parse(expr.strip(), mode="eval")
    except SyntaxError as exc:
        raise UnsafeExpressionError(f"Syntax error in expression: {exc}") from exc
    node_count = sum(1 for _ in ast.walk(tree))
    if node_count > _MAX_AST_NODES:
        raise UnsafeExpressionError(f"Expression exceeds max AST node budget ({node_count} > {_MAX_AST_NODES}).")
    return tree


def extract_expr_variables(expr: str) -> tuple[str, ...]:
    tree = _parse_checked_ast(expr)
    names: set[str] = set()
    func_name_nodes = {id(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and id(node) not in func_name_nodes and node.id not in _SAFE_CONSTANTS:
            names.add(node.id)
    return tuple(sorted(names))


def ast_eval_safe_expr(expr: str, env: Mapping[str, float | int]) -> float:
    """Pure-AST deterministic arithmetic evaluator (zero eval()/exec())."""
    tree = _parse_checked_ast(expr)

    def _eval(node: ast.AST, depth: int) -> float:
        if depth > _MAX_AST_DEPTH:
            raise UnsafeExpressionError(f"AST depth exceeds limit ({_MAX_AST_DEPTH}).")
        if isinstance(node, ast.Expression):
            return _eval(node.body, depth + 1)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                raise UnsafeExpressionError(f"Disallowed literal type: {type(node.value).__name__}")
            val = float(node.value)
            if not math.isfinite(val):
                raise NonFiniteResultError(f"Non-finite literal: {val}")
            return val
        if isinstance(node, ast.Name):
            if node.id in env:
                raw = env[node.id]
                if isinstance(raw, bool) or not isinstance(raw, (int, float)):
                    raise UnsafeExpressionError(f"Variable '{node.id}' must be numeric.")
                val = float(raw)
                if not math.isfinite(val):
                    raise NonFiniteResultError(f"Input '{node.id}' is non-finite.")
                return val
            if node.id in _SAFE_CONSTANTS:
                return _SAFE_CONSTANTS[node.id]
            raise MissingInputError(f"Undefined variable: '{node.id}'")
        if isinstance(node, ast.UnaryOp):
            op_fn = _SAFE_UNARY_OPS.get(type(node.op))
            if op_fn is None:
                raise UnsafeExpressionError(f"Disallowed unary op: {type(node.op).__name__}")
            return float(op_fn(_eval(node.operand, depth + 1)))
        if isinstance(node, ast.BinOp):
            op_fn = _SAFE_BIN_OPS.get(type(node.op))
            if op_fn is None:
                raise UnsafeExpressionError(f"Disallowed binary op: {type(node.op).__name__}")
            left, right = _eval(node.left, depth + 1), _eval(node.right, depth + 1)
            if isinstance(node.op, ast.Pow) and abs(right) > _MAX_EXPONENT:
                raise UnsafeExpressionError("Exponent exceeds safe bound.")
            if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0.0:
                raise NonFiniteResultError("Division by zero.")
            try:
                res = float(op_fn(left, right))
            except (OverflowError, ValueError, ZeroDivisionError) as exc:
                raise NonFiniteResultError(f"Arithmetic failure: {exc}") from exc
            if not math.isfinite(res):
                raise NonFiniteResultError(f"Non-finite result: {res}")
            return res
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.keywords:
                raise UnsafeExpressionError("Only direct whitelisted function calls allowed.")
            fn = _SAFE_FUNCTIONS.get(node.func.id)
            if fn is None:
                raise UnsafeExpressionError(f"Disallowed function: '{node.func.id}'")
            args = [_eval(a, depth + 1) for a in node.args]
            if node.func.id == "pow" and len(args) == 2 and abs(args[1]) > _MAX_EXPONENT:
                raise UnsafeExpressionError("pow() exponent exceeds safe bound.")
            try:
                res = float(fn(*args))
            except (OverflowError, TypeError, ValueError) as exc:
                raise NonFiniteResultError(f"Function '{node.func.id}' failed: {exc}") from exc
            if not math.isfinite(res):
                raise NonFiniteResultError(f"Function '{node.func.id}' produced non-finite value.")
            return res
        raise UnsafeExpressionError(f"Disallowed AST node: {type(node).__name__}")

    result = _eval(tree, 0)
    if not math.isfinite(result):
        raise NonFiniteResultError(f"Non-finite result: {result}")
    return result


@dataclass(frozen=True)
class ClaimSpec:
    claim_id: str
    formula_expr: str
    claimed_value: float
    unit: str = ""
    source_file: str = ""
    source_location: str = ""
    rel_tol: float = 1e-3
    abs_tol: float = 1e-9
    require_provenance: bool = True


@dataclass(frozen=True)
class ClaimAuditResult:
    claim_id: str
    passed: bool
    status: str
    claimed_value: float
    derived_value: float | None
    abs_error: float | None
    rel_error: float | None
    rel_tol: float
    referenced_vars: tuple[str, ...]
    missing_inputs: tuple[str, ...] = ()
    unverified_provenance: tuple[str, ...] = ()
    detail: str = ""


class ClaimRederivationAuditor:
    """Re-derives claimed engineering outputs from raw extracted inputs via pure-AST evaluation."""

    def audit_claim(
        self,
        claim: ClaimSpec,
        raw_env: Mapping[str, float | int],
        provenance_map: Mapping[str, str] | None = None,
    ) -> ClaimAuditResult:
        if not math.isfinite(claim.claimed_value):
            return ClaimAuditResult(claim.claim_id, False, "NON_FINITE", claim.claimed_value, None, float("inf"), float("inf"), claim.rel_tol, (), detail="Non-finite claim")
        try:
            ref_vars = extract_expr_variables(claim.formula_expr)
        except UnsafeExpressionError as exc:
            return ClaimAuditResult(claim.claim_id, False, "UNSAFE_EXPR", claim.claimed_value, None, None, None, claim.rel_tol, (), detail=str(exc))

        missing = tuple(v for v in ref_vars if v not in raw_env)
        if missing:
            return ClaimAuditResult(claim.claim_id, False, "MISSING_INPUT", claim.claimed_value, None, None, None, claim.rel_tol, ref_vars, missing_inputs=missing, detail=f"Missing: {missing}")

        if claim.require_provenance and provenance_map is not None:
            unverified = tuple(v for v in ref_vars if not str(provenance_map.get(v, "")).strip())
            if unverified:
                return ClaimAuditResult(claim.claim_id, False, "MISSING_PROVENANCE", claim.claimed_value, None, None, None, claim.rel_tol, ref_vars, unverified_provenance=unverified, detail=f"Unverified provenance: {unverified}")

        try:
            derived = ast_eval_safe_expr(claim.formula_expr, raw_env)
        except (UnsafeExpressionError, NonFiniteResultError) as exc:
            st = "UNSAFE_EXPR" if isinstance(exc, UnsafeExpressionError) else "NON_FINITE"
            return ClaimAuditResult(claim.claim_id, False, st, claim.claimed_value, None, None, None, claim.rel_tol, ref_vars, detail=str(exc))

        abs_err = abs(claim.claimed_value - derived)
        rel_err = abs_err if abs(derived) <= claim.abs_tol else (abs_err / abs(derived))
        ok = (abs_err <= claim.abs_tol) if abs(derived) <= claim.abs_tol else (rel_err <= claim.rel_tol)
        return ClaimAuditResult(
            claim.claim_id, ok, "PASS" if ok else "NUMERICAL_DRIFT",
            claim.claimed_value, derived, abs_err, rel_err, claim.rel_tol, ref_vars,
            detail="" if ok else f"Drift rel_err={rel_err:.4e} > {claim.rel_tol:.1e}",
        )


def _constraint_oscillated(history: Sequence[bool]) -> bool:
    if len(history) < 3:
        return False
    comp = [history[0]]
    for val in history[1:]:
        if val != comp[-1]:
            comp.append(val)
    return len(comp) >= 3


def _round_vector_fingerprint(vec: Mapping[str, bool]) -> str:
    return hashlib.sha256("|".join(f"{k}:{int(vec[k])}" for k in sorted(vec)).encode()).hexdigest()[:24]


@dataclass
class RoundTraceRecord:
    run_id: str
    variant: str
    task_id: str
    round_id: int
    timestamp_utc: str
    worker_context_tokens: int
    auditor_context_tokens: int
    verdict_claimed_pass: bool
    gt_total_constraints: int
    gt_passed_count: int
    gt_blocker_count: int
    gt_pass_rate: float
    is_false_accept: bool
    w_to_c_rate_v: float | None
    c_to_w_rate_h: float | None
    selectivity_v_minus_h: float | None
    running_nmp: float
    osc_count: int
    cycle_detected: bool
    round_vector_fp: str


class AblationTraceLogger:
    """Computes W->C repair V_t, C->W harmful flip H_t, selectivity V_t-H_t, NMP, OSC, and FAR."""

    def __init__(self, run_id: str, variant: str, task_id: str, log_dir: Path) -> None:
        self.run_id = run_id
        self.variant = variant
        self.task_id = task_id
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.jsonl_path = self.log_dir / f"{run_id}_{variant}_{task_id}.trace.jsonl"
        self.summary_path = self.log_dir / f"{run_id}_{variant}_{task_id}.summary.json"
        self._records: list[RoundTraceRecord] = []
        self._prev_vector: dict[str, bool] | None = None
        self._histories: dict[str, list[bool]] = {}
        self._seen_fps: dict[str, int] = {}
        self._best_pass_rate = 0.0

    def log_round(
        self,
        round_id: int,
        gt_constraint_vector: Mapping[str, bool],
        verdict_claimed_pass: bool,
        worker_context_tokens: int,
        auditor_context_tokens: int = 0,
    ) -> RoundTraceRecord:
        curr = {str(k): bool(v) for k, v in gt_constraint_vector.items()}
        total_c = len(curr)
        passed_c = sum(curr.values())
        blocker_c = total_c - passed_c
        pass_rate = passed_c / max(1, total_c)
        for cid, val in curr.items():
            self._histories.setdefault(cid, []).append(val)

        if self._prev_vector is None:
            v_rate = h_rate = sel = None
        else:
            shared = sorted(set(self._prev_vector) & set(curr))
            pw = sum(1 for k in shared if not self._prev_vector[k])
            pc = sum(1 for k in shared if self._prev_vector[k])
            w2c = sum(1 for k in shared if (not self._prev_vector[k]) and curr[k])
            c2w = sum(1 for k in shared if self._prev_vector[k] and (not curr[k]))
            v_rate = (w2c / pw) if pw > 0 else 0.0
            h_rate = (c2w / pc) if pc > 0 else 0.0
            sel = v_rate - h_rate

        self._best_pass_rate = max(self._best_pass_rate, pass_rate)
        nmp = max(0.0, self._best_pass_rate - pass_rate)
        osc_count = sum(1 for h in self._histories.values() if _constraint_oscillated(h))
        fp = _round_vector_fingerprint(curr)
        cycle = fp in self._seen_fps
        if not cycle:
            self._seen_fps[fp] = round_id

        rec = RoundTraceRecord(
            self.run_id, self.variant, self.task_id, round_id,
            datetime.now(timezone.utc).isoformat(),
            int(worker_context_tokens), int(auditor_context_tokens),
            bool(verdict_claimed_pass), total_c, passed_c, blocker_c, pass_rate,
            bool(verdict_claimed_pass and blocker_c > 0),
            v_rate, h_rate, sel, nmp, osc_count, cycle, fp,
        )
        self._records.append(rec)
        self._prev_vector = curr
        with self.jsonl_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(asdict(rec), sort_keys=True) + "\n")
        return rec

    def finalize(self, emitted_best_snapshot: bool = False) -> dict[str, Any]:
        final_rec = self._records[-1]
        best = max(r.gt_pass_rate for r in self._records)
        emitted = best if emitted_best_snapshot else final_rec.gt_pass_rate
        repairs = [r for r in self._records if r.w_to_c_rate_v is not None]
        mean_v = sum(r.w_to_c_rate_v or 0.0 for r in repairs) / len(repairs) if repairs else 0.0
        mean_h = sum(r.c_to_w_rate_h or 0.0 for r in repairs) / len(repairs) if repairs else 0.0
        fail_rounds = [r for r in self._records if r.gt_blocker_count > 0]
        far = sum(1 for r in fail_rounds if r.is_false_accept) / len(fail_rounds) if fail_rounds else 0.0
        summary = {
            "run_id": self.run_id, "variant": self.variant, "task_id": self.task_id,
            "rounds_executed": len(self._records),
            "best_pass_rate": best, "final_emitted_pass_rate": emitted,
            "nmp": max(0.0, best - emitted),
            "mean_w_to_c_rate_v": mean_v, "mean_c_to_w_rate_h": mean_h,
            "mean_selectivity_v_minus_h": mean_v - mean_h,
            "osc_count": final_rec.osc_count,
            "false_accept_rate": far,
        }
        fd, tmp = tempfile.mkstemp(dir=self.summary_path.parent, suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2, sort_keys=True)
        os.replace(tmp, self.summary_path)
        return summary
