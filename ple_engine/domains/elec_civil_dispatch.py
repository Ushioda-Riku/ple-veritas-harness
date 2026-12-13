"""Unified, strict-validation JSON dispatcher for hardened Electrical & Civil kernels."""
from __future__ import annotations

import dataclasses
import inspect
import math
from typing import Any

from ple_engine.domains import hardened_elec_civil as ec

SUPPORTED_CHECKS: tuple[str, ...] = (
    "hardy_cross_network",
    "stormwater_runoff",
    "transformer_and_grounding_check",
    "cumulative_radial_vd_tree",
)


def _to_json_safe(obj: Any) -> Any:
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return _to_json_safe(dataclasses.asdict(obj))
    if isinstance(obj, float):
        if math.isnan(obj):
            return "nan"
        if math.isinf(obj):
            return "inf" if obj > 0 else "-inf"
        return obj
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(v) for v in obj]
    return obj


def _validate_kwargs(fn: Any, params: dict[str, Any], check_name: str) -> None:
    sig = inspect.signature(fn)
    valid_keys = set(sig.parameters.keys())
    unknown = set(params.keys()) - valid_keys
    if unknown:
        raise ValueError(f"{check_name}: unexpected parameter(s): {sorted(unknown)}")
    missing = [
        k for k, p in sig.parameters.items()
        if p.default is inspect.Parameter.empty and k not in params
    ]
    if missing:
        raise ValueError(f"{check_name}: missing required parameter(s): {sorted(missing)}")


def _coerce_dataclass_list(items: Any, cls: type[Any], field_name: str) -> list[Any]:
    if not isinstance(items, list) or not items:
        raise ValueError(f"'{field_name}' must be a non-empty list.")
    valid_fields = {f.name for f in dataclasses.fields(cls)}
    out: list[Any] = []
    for i, item in enumerate(items):
        if isinstance(item, cls):
            out.append(item)
        elif isinstance(item, dict):
            unknown = set(item.keys()) - valid_fields
            if unknown:
                raise ValueError(f"{field_name}[{i}]: unexpected key(s) for {cls.__name__}: {sorted(unknown)}")
            try:
                out.append(cls(**item))
            except TypeError as exc:
                raise ValueError(f"{field_name}[{i}]: invalid {cls.__name__} fields: {exc}") from exc
        else:
            raise ValueError(f"{field_name}[{i}]: expected dict or {cls.__name__}, got {type(item).__name__}.")
    return out


def _coerce_loops(loops: Any) -> list[list[tuple[int, int]]]:
    if not isinstance(loops, list) or not loops:
        raise ValueError("'loops' must be a non-empty list of loops.")
    coerced: list[list[tuple[int, int]]] = []
    for li, loop in enumerate(loops):
        if not isinstance(loop, (list, tuple)) or not loop:
            raise ValueError(f"loops[{li}] must be a non-empty list of [pipe_idx, sign] pairs.")
        pairs: list[tuple[int, int]] = []
        for pi, pair in enumerate(loop):
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                raise ValueError(f"loops[{li}][{pi}] must be a 2-element [pipe_idx, sign] pair.")
            idx, sgn = pair
            if not isinstance(idx, int) or isinstance(idx, bool) or sgn not in (-1, 1):
                raise ValueError(f"loops[{li}][{pi}]: require int pipe_idx and sign in (-1, 1).")
            pairs.append((idx, int(sgn)))
        coerced.append(pairs)
    return coerced


def run_elec_civil_check(check_name: str, params: dict[str, Any]) -> dict[str, Any]:
    if check_name not in SUPPORTED_CHECKS:
        raise ValueError(f"Unknown check_name '{check_name}'. Supported: {list(SUPPORTED_CHECKS)}")
    if not isinstance(params, dict):
        raise ValueError(f"params must be a dict, got {type(params).__name__}.")

    kwargs = dict(params)

    if check_name == "hardy_cross_network":
        _validate_kwargs(ec.hardy_cross_network, kwargs, check_name)
        kwargs["pipes"] = _coerce_dataclass_list(kwargs["pipes"], ec.PipeEdge, "pipes")
        kwargs["loops"] = _coerce_loops(kwargs["loops"])
        raw = ec.hardy_cross_network(**kwargs)
        return _to_json_safe({"check_name": check_name, **raw})

    if check_name == "stormwater_runoff":
        _validate_kwargs(ec.stormwater_runoff, kwargs, check_name)
        raw = ec.stormwater_runoff(**kwargs)
        return _to_json_safe({"check_name": check_name, **raw})

    if check_name == "transformer_and_grounding_check":
        _validate_kwargs(ec.transformer_and_grounding_check, kwargs, check_name)
        res = ec.transformer_and_grounding_check(**kwargs)
        return _to_json_safe(res)

    if check_name == "cumulative_radial_vd_tree":
        _validate_kwargs(ec.cumulative_radial_vd_tree, kwargs, check_name)
        kwargs["segments"] = _coerce_dataclass_list(kwargs["segments"], ec.RadialSegment, "segments")
        res = ec.cumulative_radial_vd_tree(**kwargs)
        return _to_json_safe(res)

    raise AssertionError("Unreachable")
