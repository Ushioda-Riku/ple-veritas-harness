"""Cross-Deliverable Consistency & Rubric-Readiness Gate for PLE deliverables."""
from __future__ import annotations

import csv
import json
import math
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import openpyxl

EXCEL_ERRORS = frozenset({"#REF!", "#DIV/0!", "#VALUE!", "#NAME?", "#N/A", "#NUM!", "#NULL!"})
TIER_MAP = {".json": 1, ".xlsx": 2, ".csv": 2, ".md": 4}
NUM_RE = re.compile(r"(?<![A-Za-z0-9_])([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*([A-Za-z/%°²³]+(?:[-/][A-Za-z0-9²³]+)?)?")
KV_RE = re.compile(r"^\s*(?:[-*•]\s*)?(?:\*\*|__)?([A-Za-z][A-Za-z0-9_/\-\s\(\)%°]{1,64}?)(?:\*\*|__)?\s*[:=]\s*([^\n]+)$")
UNIT_PAREN_RE = re.compile(r"\(([^()]{1,16})\)\s*$")
PLACEHOLDER_RE = re.compile(r"\b(?:TBD|TODO|FIXME|XXX)\b|\[INSERT", re.IGNORECASE)

# Canonical SI conversion: lowercase unit -> (dimension, multiplier_to_SI)
UNIT_TABLE: dict[str, tuple[str, float]] = {
    "mm": ("length", 1e-3), "cm": ("length", 1e-2), "m": ("length", 1.0), "km": ("length", 1e3),
    "in": ("length", 0.0254), "ft": ("length", 0.3048),
    "pa": ("pressure", 1.0), "kpa": ("pressure", 1e3), "mpa": ("pressure", 1e6), "gpa": ("pressure", 1e9),
    "psi": ("pressure", 6894.757), "ksi": ("pressure", 6.894757e6),
    "n": ("force", 1.0), "kn": ("force", 1e3), "mn": ("force", 1e6), "lbf": ("force", 4.44822), "kip": ("force", 4448.22),
    "w": ("power", 1.0), "kw": ("power", 1e3), "mw": ("power", 1e6),
    "v": ("voltage", 1.0), "kv": ("voltage", 1e3), "mv": ("voltage", 1e-3),
    "a": ("current", 1.0), "ka": ("current", 1e3), "ma": ("current", 1e-3),
    "nm": ("moment", 1.0), "knm": ("moment", 1e3), "kn-m": ("moment", 1e3),
    "g": ("mass", 1e-3), "kg": ("mass", 1.0), "t": ("mass", 1e3), "lb": ("mass", 0.453592),
    "s": ("time", 1.0), "min": ("time", 60.0), "h": ("time", 3600.0), "hr": ("time", 3600.0),
    "hz": ("freq", 1.0), "khz": ("freq", 1e3), "mhz": ("freq", 1e6), "%": ("ratio", 1e-2),
}


@dataclass(frozen=True)
class ClaimTuple:
    entity_norm: str
    param_norm: str
    val_si: float
    raw_val: float
    dim: str
    raw_unit: str
    file: str
    loc: str
    tier: int


@dataclass
class ConsistencyReport:
    passed: bool
    tuples_checked: int
    contradictions: list[dict[str, Any]] = field(default_factory=list)
    unit_drifts: list[dict[str, Any]] = field(default_factory=list)
    ungrounded_claims: list[dict[str, Any]] = field(default_factory=list)
    excel_issues: list[dict[str, Any]] = field(default_factory=list)
    tickets: list[dict[str, Any]] = field(default_factory=list)


def _norm(text: str) -> str:
    clean = re.sub(r"\([^)]*\)", " ", text)
    return re.sub(r"[^a-z0-9]+", "_", clean.strip().lower()).strip("_")


def _split_label_unit(label: str) -> tuple[str, str]:
    m = UNIT_PAREN_RE.search(label.strip())
    if m and m.group(1).strip().lower() in UNIT_TABLE:
        return _norm(label[:m.start()]), m.group(1).strip()
    parts = _norm(label).split("_")
    if len(parts) >= 2 and parts[-1] in UNIT_TABLE:
        return "_".join(parts[:-1]), parts[-1]
    return _norm(label), ""


def _to_si(val: float, raw_unit: str) -> tuple[float, str]:
    u = raw_unit.strip().lower().replace("·", "")
    if not u:
        return val, "dimensionless"
    if u in UNIT_TABLE:
        dim, scale = UNIT_TABLE[u]
        return val * scale, dim
    return val, f"unknown:{u}"


def _parse_num(raw: Any) -> float | None:
    if isinstance(raw, bool) or raw is None:
        return None
    if isinstance(raw, (int, float)):
        return float(raw)
    if isinstance(raw, str):
        s = raw.strip().replace(",", "")
        if not s:
            return None
        try:
            return float(s.rstrip("%"))
        except ValueError:
            return None
    return None


def _rel_err(a: float, b: float, abs_tol: float) -> float:
    if not (math.isfinite(a) and math.isfinite(b)):
        return float("inf")
    return abs(a - b) if abs(b) <= abs_tol else abs(a - b) / abs(b)


def _scale_10k_exp(a: float, b: float) -> int | None:
    if a == 0.0 or b == 0.0 or not (math.isfinite(a) and math.isfinite(b)):
        return None
    ratio = a / b
    for exp in (-6, -3, -2, 2, 3, 6):
        if abs(ratio - 10.0**exp) / (10.0**exp) <= 1e-2:
            return exp
    return None


def _extract_json(path: Path, rel: str, issues: list[dict[str, Any]]) -> list[ClaimTuple]:
    out: list[ClaimTuple] = []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        issues.append({"category": "PARSE_ERROR", "file": rel, "loc": "$", "detail": str(exc)})
        return out

    def walk(node: Any, jpath: str, entity: str) -> None:
        if isinstance(node, dict):
            ent = _norm(str(node.get("id") or node.get("name") or entity)) or _norm(path.stem)
            for k, v in node.items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    fv = float(v)
                    if not math.isfinite(fv):
                        issues.append({"category": "NON_FINITE", "file": rel, "loc": f"{jpath}.{k}", "detail": str(fv)})
                        continue
                    param, u_key = _split_label_unit(str(k))
                    unit = str(node.get(f"{k}_unit") or node.get("unit") or u_key)
                    v_si, dim = _to_si(fv, unit)
                    out.append(ClaimTuple(ent, param, v_si, fv, dim, unit, rel, f"{jpath}.{k}", 1))
                elif isinstance(v, (dict, list)):
                    walk(v, f"{jpath}.{k}", str(k))
        elif isinstance(node, list):
            for i, item in enumerate(node):
                walk(item, f"{jpath}[{i}]", entity)

    walk(data, "$", path.stem)
    return out


def _extract_csv(path: Path, rel: str, issues: list[dict[str, Any]]) -> list[ClaimTuple]:
    out: list[ClaimTuple] = []
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as fh:
            rows = list(csv.reader(fh))
    except Exception as exc:
        issues.append({"category": "PARSE_ERROR", "file": rel, "loc": "row=0", "detail": str(exc)})
        return out
    if len(rows) < 2:
        return out
    headers = [h.strip() for h in rows[0]]
    for r_i, row in enumerate(rows[1:], start=2):
        ent = _norm(row[0]) if row and _parse_num(row[0]) is None and row[0].strip() else _norm(path.stem)
        for c_i, cell in enumerate(row):
            fv = _parse_num(cell)
            if fv is None or c_i >= len(headers):
                continue
            if not math.isfinite(fv):
                issues.append({"category": "NON_FINITE", "file": rel, "loc": f"r{r_i}c{c_i+1}", "detail": cell})
                continue
            param, unit = _split_label_unit(headers[c_i])
            v_si, dim = _to_si(fv, unit)
            if param:
                out.append(ClaimTuple(ent, param, v_si, fv, dim, unit, rel, f"r{r_i}c{c_i+1}", 2))
    return out


def _extract_xlsx(path: Path, rel: str, excel_issues: list[dict[str, Any]]) -> list[ClaimTuple]:
    out: list[ClaimTuple] = []
    try:
        wb_v = openpyxl.load_workbook(path, data_only=True, read_only=True)
        wb_f = openpyxl.load_workbook(path, data_only=False, read_only=True)
    except Exception as exc:
        excel_issues.append({"category": "PARSE_ERROR", "file": rel, "loc": "workbook", "detail": str(exc)})
        return out
    try:
        for sname in wb_v.sheetnames:
            rv = list(wb_v[sname].iter_rows(values_only=True))
            rf = list(wb_f[sname].iter_rows(values_only=True))
            headers = [str(c).strip() if c is not None else "" for c in (rv[0] if rv else ())]
            for r_i, row_v in enumerate(rv, start=1):
                row_f = rf[r_i - 1] if r_i - 1 < len(rf) else ()
                ent = _norm(str(row_v[0])) if row_v and row_v[0] is not None and _parse_num(row_v[0]) is None else _norm(sname)
                for c_i, cv in enumerate(row_v, start=1):
                    loc = f"{sname}!{openpyxl.utils.get_column_letter(c_i)}{r_i}"
                    cf = row_f[c_i - 1] if c_i - 1 < len(row_f) else None
                    if isinstance(cv, str) and cv.strip() in EXCEL_ERRORS:
                        excel_issues.append({"category": "EXCEL_FORMULA_ERROR", "file": rel, "loc": loc, "detail": cv.strip()})
                        continue
                    if cv is None and isinstance(cf, str) and cf.startswith("="):
                        excel_issues.append({"category": "EXCEL_UNCACHED_FORMULA", "file": rel, "loc": loc, "detail": cf})
                        continue
                    fv = _parse_num(cv)
                    if fv is None:
                        continue
                    if not math.isfinite(fv):
                        excel_issues.append({"category": "NON_FINITE", "file": rel, "loc": loc, "detail": str(fv)})
                        continue
                    lbl = headers[c_i - 1] if (r_i > 1 and c_i - 1 < len(headers) and headers[c_i - 1]) else (
                        str(row_v[c_i - 2]).strip() if c_i > 1 and row_v[c_i - 2] is not None else ""
                    )
                    param, unit = _split_label_unit(lbl)
                    v_si, dim = _to_si(fv, unit)
                    if param:
                        out.append(ClaimTuple(ent, param, v_si, fv, dim, unit, rel, loc, 2))
    finally:
        wb_v.close()
        wb_f.close()
    return out


def _extract_md(path: Path, rel: str, issues: list[dict[str, Any]]) -> list[ClaimTuple]:
    out: list[ClaimTuple] = []
    ent, headers = _norm(path.stem), []
    for l_i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        s = line.strip()
        if PLACEHOLDER_RE.search(s):
            issues.append({"category": "RUBRIC_PLACEHOLDER", "file": rel, "loc": f"line={l_i}", "detail": s[:80]})
        if s.startswith("#"):
            ent, headers = _norm(s.lstrip("#")), []
            continue
        if s.startswith("|") and s.endswith("|") and s.count("|") >= 3:
            cells = [c.strip() for c in s.strip("|").split("|")]
            if all(re.fullmatch(r":?-{2,}:?", c or "---") for c in cells):
                continue
            if not any(NUM_RE.search(c) for c in cells):
                headers = cells
                continue
            row_ent = _norm(cells[0]) if _parse_num(cells[0]) is None and cells[0] else ent
            for c_i, cell in enumerate(cells[1:], start=1):
                m = NUM_RE.search(cell)
                if m and c_i < len(headers):
                    fv = _parse_num(m.group(1))
                    if fv is not None:
                        param, u_hdr = _split_label_unit(headers[c_i])
                        unit = (m.group(2) or u_hdr or "").strip()
                        v_si, dim = _to_si(fv, unit)
                        if param:
                            out.append(ClaimTuple(row_ent, param, v_si, fv, dim, unit, rel, f"line={l_i}:c{c_i+1}", 4))
            continue
        kv = KV_RE.match(line)
        if kv:
            m = NUM_RE.search(kv.group(2))
            if m and (fv := _parse_num(m.group(1))) is not None:
                param, u_lbl = _split_label_unit(kv.group(1))
                unit = (m.group(2) or u_lbl or "").strip()
                v_si, dim = _to_si(fv, unit)
                if param:
                    out.append(ClaimTuple(ent, param, v_si, fv, dim, unit, rel, f"line={l_i}", 4))
    return out


def audit_cross_file_consistency(
    workspace_dir: Path | str,
    files: Sequence[str | Path] | None = None,
    rel_tol: float = 1e-3,
    abs_tol: float = 1e-9,
) -> ConsistencyReport:
    root = Path(workspace_dir).resolve()
    targets = [root / Path(f) for f in files] if files is not None else sorted(
        p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in TIER_MAP
    )
    tuples, excel_issues, contradictions, unit_drifts, ungrounded, tickets = [], [], [], [], [], []

    for path in targets:
        if not path.exists():
            excel_issues.append({"category": "MISSING_FILE", "file": str(path), "loc": "disk", "detail": "File not found"})
            continue
        rel = path.relative_to(root).as_posix() if path.is_relative_to(root) else path.name
        ext = path.suffix.lower()
        if ext == ".json":
            tuples.extend(_extract_json(path, rel, excel_issues))
        elif ext == ".csv":
            tuples.extend(_extract_csv(path, rel, excel_issues))
        elif ext == ".xlsx":
            tuples.extend(_extract_xlsx(path, rel, excel_issues))
        elif ext == ".md":
            tuples.extend(_extract_md(path, rel, excel_issues))

    groups: dict[tuple[str, str], list[ClaimTuple]] = defaultdict(list)
    for t in tuples:
        groups[(t.entity_norm, t.param_norm)].append(t)

    for (ent, param), items in sorted(groups.items()):
        if len({i.file for i in items}) < 2:
            continue
        items_sorted = sorted(items, key=lambda x: (x.tier, x.file, x.loc))
        ref = items_sorted[0]
        for cand in items_sorted[1:]:
            if cand.file == ref.file:
                continue
            if ref.dim != cand.dim and "dimensionless" not in (ref.dim, cand.dim):
                rec = {"entity": ent, "param": param, "ref": f"{ref.file}:{ref.loc} ({ref.raw_unit})", "cand": f"{cand.file}:{cand.loc} ({cand.raw_unit})"}
                unit_drifts.append(rec)
                tickets.append({"constraint_id": f"UNIT-DIM-{ent.upper()}-{param.upper()}", "category": "UNIT_DIM_CONFLICT", **rec})
                continue
            v_ref, v_cand = (ref.val_si, cand.val_si) if ref.dim == cand.dim else (ref.raw_val, cand.raw_val)
            err = _rel_err(v_cand, v_ref, abs_tol)
            if err > rel_tol:
                exp = _scale_10k_exp(v_cand, v_ref)
                rec = {"entity": ent, "param": param, "ref_loc": f"{ref.file}:{ref.loc}", "cand_loc": f"{cand.file}:{cand.loc}",
                       "ref_val": v_ref, "cand_val": v_cand, "rel_err": round(err, 6), "scale_10k": exp}
                if exp is not None:
                    unit_drifts.append(rec)
                    tickets.append({"constraint_id": f"UNIT-SCALE-{ent.upper()}-{param.upper()}", "category": "UNIT_SCALE_DRIFT", **rec})
                else:
                    contradictions.append(rec)
                    tickets.append({"constraint_id": f"XFILE-{ent.upper()}-{param.upper()}", "category": "CROSS_FILE_CONTRADICTION", **rec})

    backed = [t for t in tuples if t.tier <= 2]
    backed_entities = {t.entity_norm for t in backed}
    for t in (x for x in tuples if x.tier == 4 and x.entity_norm in backed_entities):
        peers = [b for b in backed if b.entity_norm == t.entity_norm and b.param_norm == t.param_norm]
        if not peers:
            rec = {"entity": t.entity_norm, "param": t.param_norm, "file": t.file, "loc": t.loc, "raw_val": t.raw_val, "unit": t.raw_unit}
            ungrounded.append(rec)
            tickets.append({"constraint_id": f"UNGROUNDED-{t.entity_norm.upper()}-{t.param_norm.upper()}", "category": "UNGROUNDED_REPORT_CLAIM", **rec})

    tickets.extend(excel_issues)
    return ConsistencyReport(
        passed=(len(tickets) == 0),
        tuples_checked=len(tuples),
        contradictions=contradictions,
        unit_drifts=unit_drifts,
        ungrounded_claims=ungrounded,
        excel_issues=excel_issues,
        tickets=tickets,
    )
