"""Strict unified dispatcher for hardened Mechanical & Structural kernels."""
from __future__ import annotations

import inspect
import math
from typing import Any, Callable, Dict, Mapping

from ple_engine.domains.elec_civil import CheckResult
from ple_engine.domains.hardened_mech_struct import (
    aci_318_rc_beam_flexure_and_ld,
    asme_b31_3_wall_thickness,
    serviceability_deflection_check,
    shaft_goodman_fatigue,
)

KERNEL_REGISTRY: Dict[str, Callable[..., CheckResult]] = {
    "asme_b31_3_wall_thickness": asme_b31_3_wall_thickness,
    "shaft_goodman_fatigue": shaft_goodman_fatigue,
    "aci_318_rc_beam_flexure_and_ld": aci_318_rc_beam_flexure_and_ld,
    "serviceability_deflection_check": serviceability_deflection_check,
}


def _json_safe(value: Any) -> Any:
    if isinstance(value, float):
        if math.isnan(value):
            return None
        if math.isinf(value):
            return "Infinity" if value > 0 else "-Infinity"
        return value
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


def list_mech_struct_checks() -> Dict[str, Dict[str, list[str]]]:
    schemas: Dict[str, Dict[str, list[str]]] = {}
    for name, fn in KERNEL_REGISTRY.items():
        sig = inspect.signature(fn)
        required = [k for k, p in sig.parameters.items() if p.default is inspect.Parameter.empty]
        optional = [k for k, p in sig.parameters.items() if p.default is not inspect.Parameter.empty]
        schemas[name] = {"required": required, "optional": optional}
    return schemas


def run_mech_struct_check(check_name: str, params: Mapping[str, Any]) -> Dict[str, Any]:
    if check_name not in KERNEL_REGISTRY:
        valid = ", ".join(sorted(KERNEL_REGISTRY))
        raise ValueError(f"Unknown check_name '{check_name}'. Valid checks: {valid}.")
    if not isinstance(params, Mapping):
        raise TypeError(f"params must be a dict/Mapping, got {type(params).__name__}.")

    fn = KERNEL_REGISTRY[check_name]
    sig = inspect.signature(fn)
    allowed_keys = set(sig.parameters.keys())
    required_keys = {k for k, p in sig.parameters.items() if p.default is inspect.Parameter.empty}
    provided_keys = set(params.keys())

    unknown = sorted(provided_keys - allowed_keys)
    missing = sorted(required_keys - provided_keys)
    if unknown or missing:
        parts = []
        if missing:
            parts.append(f"missing required keys: {missing}")
        if unknown:
            parts.append(f"unknown keys: {unknown}")
        raise ValueError(f"Invalid params for '{check_name}' ({'; '.join(parts)}).")

    res: CheckResult = fn(**dict(params))
    return {
        "check_name": check_name,
        "passed": bool(res.passed),
        "metrics": _json_safe(res.metrics),
        "warnings": list(res.warnings),
        "errors": list(res.errors),
        "reference": res.reference,
    }
