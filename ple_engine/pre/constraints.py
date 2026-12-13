"""Layer 1B: Dimensional-Typed SSA Engineering Ledger & Provenance Constraint Store.

Backed by `pint` for strict SI dimensional normalization and Static Single Assignment
(SSA) versioning so stale or unit-mismatched design values can never propagate silently.
"""

from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path
from typing import Any, Literal

import pint

ureg = pint.UnitRegistry()
# Define common engineering units if not already present
for _defn in (
    "kip = 1000 * lbf",
    "ksi = 1000 * psi",
    "psf = lbf / ft**2",
    "plf = lbf / ft",
    "pcf = lbf / ft**3",
    "gpm = gallon / minute",
    "cfm = ft**3 / minute",
    "ton_ref = 12000 * Btu / hour",
    "kVA = 1000 * volt * ampere",
    "kcmil = 0.506707479 * mm**2",
):
    try:
        ureg.define(_defn)
    except Exception:
        pass


import re

_GAUGE_MAP: dict[str, str] = {
    "psig": "psi", "barg": "bar", "kpag": "kPa", "mpag": "MPa",
    "inwg": "inch_H2O_60F", "in_wg": "inch_H2O_60F", "inwc": "inch_H2O_60F",
}
_ABS_PRESSURE_MAP: dict[str, str] = {"psia": "psi", "bara": "bar", "kpaa": "kPa", "mpaa": "MPa"}
_DIFF_PRESSURE_MAP: dict[str, str] = {"psid": "psi", "bard": "bar", "kpad": "kPa", "delta_psi": "psi"}
_DIFF_TEMP_RE = re.compile(
    r"^(?:Δ|delta[_\s]?|d)(degF|°F|F|degC|°C|C|K)$|^(degF|°F|degC|°C)\s*(?:diff|rise|drop)$",
    re.IGNORECASE,
)
_ABS_TEMP_MAP: dict[str, str] = {"°f": "degF", "degf": "degF", "°c": "degC", "degc": "degC"}


def normalize_quantity(
    value: float,
    unit: str,
    site_atm_pa: float = 101325.0,
) -> tuple[float, str, str]:
    """Convert `(value, unit)` to canonical SI base units via `pint`.

    Handles gauge pressures (`psig`/`barg`/`kPag`/`inwg` -> absolute Pa + site P_atm),
    differential temperatures (`delta_degF`/`Δ°F`/`Δ°C` -> K without +273.15 offset),
    and absolute temperatures (`°F`/`°C` -> K with offset).
    """
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
        raise ValueError(f"Non-finite quantity value: {value!r}")
    u_clean = (unit or "").strip()
    key = u_clean.lower().replace(" ", "")
    if u_clean in ("", "dimensionless", "1", "ratio", "count", "ea"):
        return float(value), "dimensionless", "dimensionless"
    if u_clean in ("%", "percent", "pct"):
        return float(value) / 100.0, "dimensionless", "dimensionless"
    if key in ("ton", "tons"):
        raise ValueError("Ambiguous unit 'ton': specify short_ton, metric_ton, or ton_ref.")
    try:
        if key in _GAUGE_MAP:
            q = ureg.Quantity(float(value), _GAUGE_MAP[key]).to("pascal")
            return float(q.magnitude) + site_atm_pa, "Pa", str(q.dimensionality)
        if key in _ABS_PRESSURE_MAP:
            q = ureg.Quantity(float(value), _ABS_PRESSURE_MAP[key]).to("pascal")
            return float(q.magnitude), "Pa", str(q.dimensionality)
        if key in _DIFF_PRESSURE_MAP:
            q = ureg.Quantity(float(value), _DIFF_PRESSURE_MAP[key]).to("pascal")
            return float(q.magnitude), "Pa", str(q.dimensionality)
        m_dt = _DIFF_TEMP_RE.match(u_clean)
        if m_dt:
            tok = (m_dt.group(1) or m_dt.group(2)).lower()
            delta_u = "delta_degF" if "f" in tok else ("kelvin" if tok == "k" else "delta_degC")
            q = ureg.Quantity(float(value), delta_u).to("kelvin")
            return float(q.magnitude), "K", str(q.dimensionality)
        if key in _ABS_TEMP_MAP:
            q = ureg.Quantity(float(value), _ABS_TEMP_MAP[key]).to("kelvin")
            return float(q.magnitude), "K", str(q.dimensionality)
        q = ureg.Quantity(float(value), u_clean)
        q_si = q.to_base_units()
        return float(q_si.magnitude), f"{q_si.units:~}", str(q_si.dimensionality)
    except Exception as exc:
        raise ValueError(f"Cannot normalize unit {unit!r} for value {value}: {exc}") from exc


@dataclasses.dataclass
class ConstraintEntry:
    constraint_id: str
    description: str
    domain: Literal["mechanical", "structural", "electrical", "civil", "general"]
    kind: Literal["hard_physics", "hard_code", "soft_preference", "objective"]
    operator: Literal["<=", ">=", "==", "in_range", "exists", "boolean"]
    limit_value: float | None
    limit_unit: str
    limit_si: float | None
    dimensionality: str
    source_file: str
    source_clause: str
    tolerance_si: float = 1e-6
    upper_limit_si: float | None = None
    component_id: str = ""
    observed_value: float | None = None
    observed_unit: str = ""
    observed_si: float | None = None
    residual_si: float | None = None
    passed: bool | None = None

    def evaluate(self, observed_value: float, observed_unit: str) -> tuple[bool, float]:
        """Dimensionally verify and compute signed residual (<= 0 means satisfied)."""
        obs_si, _, obs_dim = normalize_quantity(observed_value, observed_unit)
        if self.dimensionality != "dimensionless" and obs_dim != self.dimensionality:
            raise ValueError(
                f"Dimensional mismatch on {self.constraint_id}: "
                f"expected {self.dimensionality} ({self.limit_unit}), got {obs_dim} ({observed_unit})"
            )
        self.observed_value = float(observed_value)
        self.observed_unit = observed_unit
        self.observed_si = obs_si

        if self.limit_si is None:
            self.residual_si = 0.0
            self.passed = True
            return True, 0.0

        if self.operator == "<=":
            res = obs_si - self.limit_si
            ok = res <= self.tolerance_si
        elif self.operator == ">=":
            res = self.limit_si - obs_si
            ok = res <= self.tolerance_si
        elif self.operator == "==":
            res = abs(obs_si - self.limit_si)
            ok = res <= self.tolerance_si
        elif self.operator == "in_range":
            hi = self.upper_limit_si if self.upper_limit_si is not None else self.limit_si
            res = max(self.limit_si - obs_si, obs_si - hi, 0.0)
            ok = res <= self.tolerance_si
        else:
            res = 0.0
            ok = bool(obs_si)

        self.residual_si = float(res)
        self.passed = bool(ok)
        return ok, float(res)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclasses.dataclass
class SSAVariable:
    name: str
    version: int
    value: float
    unit: str
    si_value: float
    si_unit: str
    dimensionality: str
    source_file: str
    source_clause: str
    supersedes: str | None = None

    @property
    def ssa_id(self) -> str:
        return f"{self.name}_v{self.version}"

    def to_dict(self) -> dict[str, Any]:
        d = dataclasses.asdict(self)
        d["ssa_id"] = self.ssa_id
        return d


class ConstraintLedger:
    """Append-only SSA design variable & provenance-linked constraint ledger (`constraints.json`)."""

    def __init__(self) -> None:
        self.constraints: dict[str, ConstraintEntry] = {}
        self.variables: dict[str, list[SSAVariable]] = {}
        self.superseded_sources: set[str] = set()

    def register_superseded_sources(self, rel_paths: list[str]) -> None:
        self.superseded_sources.update(p.strip() for p in rel_paths if p)

    def set_variable(
        self,
        name: str,
        value: float,
        unit: str,
        source_file: str,
        source_clause: str = "",
    ) -> SSAVariable:
        if source_file in self.superseded_sources:
            raise ValueError(
                f"Refused variable {name!r} from SUPERSEDED source {source_file!r}"
            )
        si_val, si_unit, dim = normalize_quantity(value, unit)
        history = self.variables.setdefault(name, [])
        if history and history[-1].dimensionality != dim:
            raise ValueError(
                f"SSA dimensionality mismatch for {name!r}: "
                f"v{history[-1].version} is {history[-1].dimensionality}, new value is {dim}"
            )
        prev_id = history[-1].ssa_id if history else None
        var = SSAVariable(
            name=name,
            version=len(history) + 1,
            value=float(value),
            unit=unit,
            si_value=si_val,
            si_unit=si_unit,
            dimensionality=dim,
            source_file=source_file,
            source_clause=source_clause,
            supersedes=prev_id,
        )
        history.append(var)
        return var

    def get_latest(self, name: str) -> SSAVariable:
        if name not in self.variables or not self.variables[name]:
            raise KeyError(f"Unknown SSA variable: {name!r}")
        return self.variables[name][-1]

    def add_constraint(
        self,
        constraint_id: str,
        description: str,
        domain: Literal["mechanical", "structural", "electrical", "civil", "general"],
        kind: Literal["hard_physics", "hard_code", "soft_preference", "objective"],
        operator: Literal["<=", ">=", "==", "in_range", "exists", "boolean"],
        limit_value: float | None,
        limit_unit: str,
        source_file: str,
        source_clause: str,
        tolerance: float = 1e-6,
        upper_limit_value: float | None = None,
        component_id: str = "",
    ) -> ConstraintEntry:
        if source_file in self.superseded_sources:
            raise ValueError(
                f"Refused constraint {constraint_id!r} from SUPERSEDED source {source_file!r}"
            )
        if limit_value is not None:
            lim_si, _, dim = normalize_quantity(limit_value, limit_unit)
            tol_si, _, _ = normalize_quantity(tolerance, limit_unit) if tolerance > 0 else (1e-6, "", dim)
            tol_si = abs(tol_si)
            hi_si = (
                normalize_quantity(upper_limit_value, limit_unit)[0]
                if upper_limit_value is not None
                else None
            )
        else:
            lim_si, dim, tol_si, hi_si = None, "dimensionless", 1e-6, None

        entry = ConstraintEntry(
            constraint_id=constraint_id,
            description=description,
            domain=domain,
            kind=kind,
            operator=operator,
            limit_value=limit_value,
            limit_unit=limit_unit,
            limit_si=lim_si,
            dimensionality=dim,
            source_file=source_file,
            source_clause=source_clause,
            tolerance_si=tol_si,
            upper_limit_si=hi_si,
            component_id=component_id,
        )
        self.constraints[constraint_id] = entry
        return entry

    def evaluate_all(self, observations: dict[str, tuple[float, str]]) -> dict[str, Any]:
        """Evaluate all constraints against `{constraint_id: (value, unit)}`."""
        failed: list[dict[str, Any]] = []
        missing: list[str] = []
        passed_count = 0
        for cid, entry in self.constraints.items():
            if cid not in observations:
                if entry.kind in ("hard_physics", "hard_code"):
                    missing.append(cid)
                continue
            val, unit = observations[cid]
            ok, res = entry.evaluate(val, unit)
            if ok:
                passed_count += 1
            else:
                failed.append({
                    "constraint_id": cid,
                    "kind": entry.kind,
                    "observed": f"{val} {unit}",
                    "limit": f"{entry.operator} {entry.limit_value} {entry.limit_unit}",
                    "residual_si": res,
                    "source": f"{entry.source_file} ({entry.source_clause})",
                })
        return {
            "total": len(self.constraints),
            "passed": passed_count,
            "failed_count": len(failed),
            "missing_hard_count": len(missing),
            "all_hard_passed": len(failed) == 0 and len(missing) == 0,
            "failed": failed,
            "missing_hard": missing,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "superseded_sources": sorted(self.superseded_sources),
            "constraints": [c.to_dict() for c in self.constraints.values()],
            "ssa_variables": {
                k: [v.to_dict() for v in hist] for k, hist in self.variables.items()
            },
        }

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        return p

    @classmethod
    def load(cls, path: str | Path) -> "ConstraintLedger":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        ledger = cls()
        ledger.register_superseded_sources(raw.get("superseded_sources", []))
        for c in raw.get("constraints", []):
            entry = ConstraintEntry(**c)
            ledger.constraints[entry.constraint_id] = entry
        for name, hist in raw.get("ssa_variables", {}).items():
            ledger.variables[name] = [
                SSAVariable(**{k: v for k, v in item.items() if k != "ssa_id"})
                for item in hist
            ]
        return ledger
