"""Iteration 2 Multi-Format LVS (Layout vs. Schematic) Cross-Deliverable Numerical Isomorphism Checker.

Extracts labeled numeric observations from .xlsx, .json, .md, .csv, .pdf, .dxf, and .zip deliverables
and verifies 1e-3 relative parity against terminal SSA ledger variables.
"""
from __future__ import annotations

import csv
import json
import math
import re
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import ezdxf
import pymupdf as fitz  # PyMuPDF (already installed in venv)
import openpyxl

EXCEL_ERROR_TOKENS = frozenset({"#REF!", "#DIV/0!", "#VALUE!", "#NAME?", "#N/A", "#NUM!", "#NULL!"})
SUPPORTED_EXTENSIONS = frozenset({".xlsx", ".json", ".md", ".csv", ".pdf", ".dxf", ".zip"})

NUM_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9_])([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][+-]?\d+)?)(?![A-Za-z0-9_])"
)
KV_LINE_RE = re.compile(
    r"^\s*(?:[-*]\s*)?(?:\*\*|__)?([A-Za-z][A-Za-z0-9_/\-\s\(\)%]{1,70}?)(?:\*\*|__)?\s*[:=]\s*([^\n]+)$"
)
DXF_MTEXT_CONTROL_RE = re.compile(r"\\(?:P|[A-Za-z][^;]*;)|[{}]")


@dataclass(frozen=True)
class LVSSSAVariable:
    var_id: str
    terminal_version: int
    terminal_value: float
    aliases: tuple[str, ...]
    unit: str = ""
    superseded_values: tuple[float, ...] = ()
    rel_tol: float = 1e-3
    abs_tol: float = 1e-9
    required: bool = True


@dataclass(frozen=True)
class ExtractedObservation:
    file: str
    location: str
    raw_label: str
    norm_label: str
    value: float | None
    raw_token: str
    parse_error: str | None = None


@dataclass(frozen=True)
class LVSViolation:
    constraint_id: str
    category: str
    severity: str
    file: str
    location: str
    observed_value: str
    expected_value: str
    rel_error: float | None
    admissible_alternatives: tuple[str, ...]


def normalize_label(label: str) -> str:
    cleaned = re.sub(r"\([^)]*\)", " ", label)
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", cleaned.strip().lower())
    return cleaned.strip("_")


def parse_float_token(raw: Any) -> float | None:
    if isinstance(raw, bool) or raw is None:
        return None
    if isinstance(raw, (int, float)):
        return float(raw)
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            return None
        if s.lower() in {"nan", "+nan", "-nan", "inf", "+inf", "-inf", "infinity", "-infinity"}:
            return float(s)
        s_clean = s.replace(",", "").rstrip("%")
        try:
            return float(s_clean)
        except ValueError:
            return None
    return None


def within_tolerance(obs: float, ref: float, rel_tol: float = 1e-3, abs_tol: float = 1e-9) -> tuple[bool, float]:
    if not (math.isfinite(obs) and math.isfinite(ref)):
        return False, float("inf")
    diff = abs(obs - ref)
    if abs(ref) <= abs_tol:
        return diff <= abs_tol, diff
    rel_err = diff / abs(ref)
    return rel_err <= rel_tol, rel_err


def _detect_scale_hint(obs: float, ref: float) -> str | None:
    if ref == 0.0 or obs == 0.0 or not (math.isfinite(obs) and math.isfinite(ref)):
        return None
    ratio = obs / ref
    for exp in (-6, -3, -2, 2, 3, 6):
        factor = 10.0 ** exp
        if abs(ratio - factor) / factor <= 1e-2:
            return f"Observed value is off by a factor of 10^{exp} ({ratio:.4g}x); check unit conversion."
    return None


def _extract_from_json(path: Path, display_path: str) -> list[ExtractedObservation]:
    obs: list[ExtractedObservation] = []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        return [ExtractedObservation(display_path, "$", "__json_parse__", "json_parse", None, "", f"JSON parse error: {exc}")]

    def walk(node: Any, jpath: str, key_name: str) -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                walk(v, f"{jpath}.{k}", str(k))
        elif isinstance(node, list):
            for idx, item in enumerate(node):
                walk(item, f"{jpath}[{idx}]", key_name)
        elif isinstance(node, (int, float)) and not isinstance(node, bool):
            obs.append(ExtractedObservation(display_path, jpath, key_name, normalize_label(key_name), float(node), str(node)))
        elif isinstance(node, str) and node.strip().lower() in {"nan", "inf", "-inf", "+inf"}:
            obs.append(ExtractedObservation(display_path, jpath, key_name, normalize_label(key_name), float(node.strip()), node))

    walk(data, "$", "root")
    return obs


def _extract_from_csv(path: Path, display_path: str) -> list[ExtractedObservation]:
    obs: list[ExtractedObservation] = []
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as fh:
            rows = list(csv.reader(fh))
    except Exception as exc:
        return [ExtractedObservation(display_path, "row=0", "__csv_parse__", "csv_parse", None, "", f"CSV parse error: {exc}")]
    if not rows:
        return [ExtractedObservation(display_path, "row=0", "__csv_empty__", "csv_empty", None, "", "CSV file is empty")]
    headers = [h.strip() for h in rows[0]]
    for r_idx, row in enumerate(rows[1:], start=2):
        if not row:
            continue
        row_label = row[0].strip() if row else ""
        for c_idx, cell in enumerate(row):
            val = parse_float_token(cell)
            if val is None:
                continue
            col_header = headers[c_idx] if c_idx < len(headers) else f"col_{c_idx + 1}"
            if col_header:
                obs.append(ExtractedObservation(display_path, f"row={r_idx},col={c_idx+1}", col_header, normalize_label(col_header), val, cell.strip()))
            if c_idx > 0 and row_label and parse_float_token(row_label) is None:
                obs.append(ExtractedObservation(display_path, f"row={r_idx},col={c_idx+1}", row_label, normalize_label(row_label), val, cell.strip()))
    return obs


def _extract_from_xlsx(path: Path, display_path: str) -> list[ExtractedObservation]:
    obs: list[ExtractedObservation] = []
    try:
        wb_val = openpyxl.load_workbook(path, data_only=True, read_only=True)
        wb_f = openpyxl.load_workbook(path, data_only=False, read_only=True)
    except Exception as exc:
        return [ExtractedObservation(display_path, "workbook", "__xlsx_parse__", "xlsx_parse", None, "", f"XLSX parse error: {exc}")]
    try:
        for sheet_name in wb_val.sheetnames:
            rows_v = list(wb_val[sheet_name].iter_rows(values_only=True))
            rows_f = list(wb_f[sheet_name].iter_rows(values_only=True))
            headers = [str(c).strip() if c is not None else "" for c in (rows_v[0] if rows_v else ())]
            for r_idx, row_v in enumerate(rows_v, start=1):
                row_f = rows_f[r_idx - 1] if r_idx - 1 < len(rows_f) else ()
                for c_idx, cell_v in enumerate(row_v, start=1):
                    coord = f"{sheet_name}!{openpyxl.utils.get_column_letter(c_idx)}{r_idx}"
                    cell_f = row_f[c_idx - 1] if c_idx - 1 < len(row_f) else None
                    if isinstance(cell_v, str) and cell_v.strip() in EXCEL_ERROR_TOKENS:
                        obs.append(ExtractedObservation(display_path, coord, "__xlsx_error__", "xlsx_error", None, cell_v.strip(), f"Excel formula error {cell_v.strip()}"))
                        continue
                    if cell_v is None and isinstance(cell_f, str) and cell_f.startswith("="):
                        obs.append(ExtractedObservation(display_path, coord, "__xlsx_uncached__", "xlsx_uncached", None, cell_f, "Formula cell has no cached evaluated value"))
                        continue
                    val = parse_float_token(cell_v)
                    if val is None:
                        continue
                    if r_idx > 1 and c_idx - 1 < len(headers) and headers[c_idx - 1]:
                        hdr = headers[c_idx - 1]
                        obs.append(ExtractedObservation(display_path, coord, hdr, normalize_label(hdr), val, str(cell_v)))
                    if c_idx > 1 and row_v[c_idx - 2] is not None and parse_float_token(row_v[c_idx - 2]) is None:
                        left_lbl = str(row_v[c_idx - 2]).strip()
                        if left_lbl:
                            obs.append(ExtractedObservation(display_path, coord, left_lbl, normalize_label(left_lbl), val, str(cell_v)))
    finally:
        wb_val.close()
        wb_f.close()
    return obs


def _extract_from_text_lines(lines: Iterable[tuple[str, str]], display_path: str) -> list[ExtractedObservation]:
    obs: list[ExtractedObservation] = []
    table_headers: list[str] = []
    for loc, line in lines:
        stripped = line.strip()
        if stripped.startswith("|") and stripped.endswith("|") and stripped.count("|") >= 3:
            cells = [c.strip() for c in stripped.strip("|").split("|")]
            if all(re.fullmatch(r":?-{2,}:?", c or "---") for c in cells):
                continue
            if not any(parse_float_token(c) is not None for c in cells):
                table_headers = cells
                continue
            row_label = cells[0]
            for c_idx, cell in enumerate(cells):
                m = NUM_TOKEN_RE.search(cell)
                if not m:
                    continue
                val = parse_float_token(m.group(1))
                if val is None:
                    continue
                if c_idx < len(table_headers) and table_headers[c_idx]:
                    obs.append(ExtractedObservation(display_path, f"{loc}:col={c_idx+1}", table_headers[c_idx], normalize_label(table_headers[c_idx]), val, m.group(1)))
                if c_idx > 0 and row_label and parse_float_token(row_label) is None:
                    obs.append(ExtractedObservation(display_path, f"{loc}:col={c_idx+1}", row_label, normalize_label(row_label), val, m.group(1)))
            continue
        else:
            table_headers = []
        kv = KV_LINE_RE.match(line)
        if kv:
            raw_lbl, rhs = kv.group(1).strip(), kv.group(2).strip()
            nan_m = re.search(r"\b(nan|inf|-inf)\b", rhs, re.IGNORECASE)
            if nan_m:
                obs.append(ExtractedObservation(display_path, loc, raw_lbl, normalize_label(raw_lbl), float(nan_m.group(1)), nan_m.group(1)))
                continue
            m = NUM_TOKEN_RE.search(rhs)
            if m:
                val = parse_float_token(m.group(1))
                if val is not None:
                    obs.append(ExtractedObservation(display_path, loc, raw_lbl, normalize_label(raw_lbl), val, m.group(1)))
    return obs


def _extract_from_markdown(path: Path, display_path: str) -> list[ExtractedObservation]:
    try:
        text = path.read_text(encoding="utf-8")
    except Exception as exc:
        return [ExtractedObservation(display_path, "line=0", "__md_parse__", "md_parse", None, "", f"Markdown read error: {exc}")]
    return _extract_from_text_lines([(f"line={i}", ln) for i, ln in enumerate(text.splitlines(), start=1)], display_path)


def _extract_from_pdf(path: Path, display_path: str) -> list[ExtractedObservation]:
    try:
        doc = fitz.open(str(path))
    except Exception as exc:
        return [ExtractedObservation(display_path, "page=0", "__pdf_parse__", "pdf_parse", None, "", f"PDF parse error: {exc}")]
    try:
        if len(doc) == 0:
            return [ExtractedObservation(display_path, "page=0", "__pdf_empty__", "pdf_empty", None, "", "PDF has zero pages")]
        lines: list[tuple[str, str]] = []
        for p_idx, page in enumerate(doc, start=1):
            txt = page.get_text("text") or ""
            for l_idx, ln in enumerate(txt.splitlines(), start=1):
                lines.append((f"page={p_idx}:line={l_idx}", ln))
        return _extract_from_text_lines(lines, display_path)
    finally:
        doc.close()


def _extract_from_dxf(path: Path, display_path: str) -> list[ExtractedObservation]:
    obs: list[ExtractedObservation] = []
    try:
        doc = ezdxf.readfile(str(path))
        auditor = doc.audit()
        if auditor.errors:
            return [ExtractedObservation(display_path, "dxf_audit", "__dxf_audit__", "dxf_audit", None, "", f"DXF audit failed with {len(auditor.errors)} errors")]
    except Exception as exc:
        return [ExtractedObservation(display_path, "dxf", "__dxf_parse__", "dxf_parse", None, "", f"DXF parse error: {exc}")]

    text_lines: list[tuple[str, str]] = []
    for entity in doc.modelspace():
        etype = entity.dxftype()
        layer = getattr(entity.dxf, "layer", "0")
        handle = getattr(entity.dxf, "handle", "unknown")
        loc = f"layer={layer}:handle={handle}"
        if etype == "TEXT":
            text_lines.append((loc, str(entity.dxf.text)))
        elif etype == "MTEXT":
            raw = DXF_MTEXT_CONTROL_RE.sub("\n", entity.text)
            for idx, ln in enumerate(raw.splitlines(), start=1):
                text_lines.append((f"{loc}:line={idx}", ln))
        elif etype == "INSERT":
            for attrib in entity.attribs:
                tag = str(attrib.dxf.tag).strip()
                val = parse_float_token(str(attrib.dxf.text))
                if val is not None:
                    obs.append(ExtractedObservation(display_path, f"{loc}:attrib={tag}", tag, normalize_label(tag), val, str(attrib.dxf.text)))
    obs.extend(_extract_from_text_lines(text_lines, display_path))
    return obs


def _extract_from_zip(path: Path, display_path: str, depth: int = 0, max_depth: int = 2, max_uncompressed_bytes: int = 256 * 1024 * 1024) -> list[ExtractedObservation]:
    if depth > max_depth:
        return [ExtractedObservation(display_path, "zip", "__zip_depth__", "zip_depth", None, "", f"ZIP nesting exceeded max_depth={max_depth}")]
    obs: list[ExtractedObservation] = []
    try:
        with zipfile.ZipFile(path, "r") as zf:
            if sum(info.file_size for info in zf.infolist()) > max_uncompressed_bytes:
                return [ExtractedObservation(display_path, "zip", "__zip_bomb__", "zip_bomb", None, "", "ZIP exceeds uncompressed limit")]
            with tempfile.TemporaryDirectory(prefix="lvs_zip_") as tmpdir:
                tmp_root = Path(tmpdir).resolve()
                for info in zf.infolist():
                    if info.is_dir():
                        continue
                    target = (tmp_root / info.filename).resolve()
                    if not str(target).startswith(str(tmp_root)):
                        obs.append(ExtractedObservation(display_path, info.filename, "__zip_slip__", "zip_slip", None, "", f"Unsafe zip path: {info.filename}"))
                        continue
                    if target.suffix.lower() not in SUPPORTED_EXTENSIONS:
                        continue
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with zf.open(info, "r") as src, target.open("wb") as dst:
                        dst.write(src.read())
                    obs.extend(extract_file_observations(target, f"{display_path}::{info.filename}", zip_depth=depth + 1))
    except Exception as exc:
        return [ExtractedObservation(display_path, "zip", "__zip_parse__", "zip_parse", None, "", f"ZIP parse error: {exc}")]
    return obs


def extract_file_observations(path: Path, display_path: str | None = None, zip_depth: int = 0) -> list[ExtractedObservation]:
    disp = display_path or str(path)
    ext = path.suffix.lower()
    if ext == ".json":
        return _extract_from_json(path, disp)
    if ext == ".csv":
        return _extract_from_csv(path, disp)
    if ext == ".xlsx":
        return _extract_from_xlsx(path, disp)
    if ext == ".md":
        return _extract_from_markdown(path, disp)
    if ext == ".pdf":
        return _extract_from_pdf(path, disp)
    if ext == ".dxf":
        return _extract_from_dxf(path, disp)
    if ext == ".zip":
        return _extract_from_zip(path, disp, depth=zip_depth)
    return []


class LVSIsomorphismChecker:
    def __init__(self, ssa_ledger: list[LVSSSAVariable]) -> None:
        self.ledger = ssa_ledger
        self._alias_index: dict[str, list[LVSSSAVariable]] = {}
        for var in ssa_ledger:
            keys = {normalize_label(var.var_id)} | {normalize_label(a) for a in var.aliases}
            for k in keys:
                if k:
                    self._alias_index.setdefault(k, []).append(var)

    def check_directory(self, output_dir: Path) -> dict[str, Any]:
        violations: list[LVSViolation] = []
        matched_vars: set[str] = set()
        total_observations = 0

        for path in sorted(output_dir.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                continue
            rel_path = str(path.relative_to(output_dir))
            observations = extract_file_observations(path, rel_path)
            total_observations += len(observations)

            for ob in observations:
                if ob.parse_error:
                    violations.append(LVSViolation(f"FORMAT-{ob.norm_label.upper()}", "SYNTAX_OR_FORMAT_ERROR", "BLOCKER", ob.file, ob.location, ob.raw_token or ob.parse_error, "Valid parseable deliverable", None, (f"Fix {ob.parse_error} at {ob.file} ({ob.location}).",)))
                    continue
                if ob.value is not None and not math.isfinite(ob.value):
                    violations.append(LVSViolation(f"HYGIENE-FINITE-{ob.norm_label.upper()}", "NUMERICAL_HYGIENE_ERROR", "BLOCKER", ob.file, ob.location, str(ob.value), "Finite real number", float("inf"), (f"Replace non-finite value at {ob.location}.",)))
                    continue
                candidates = self._alias_index.get(ob.norm_label)
                if not candidates or ob.value is None:
                    continue
                var = min(candidates, key=lambda v: within_tolerance(ob.value, v.terminal_value, v.rel_tol, v.abs_tol)[1])
                matched_vars.add(var.var_id)
                ok, rel_err = within_tolerance(ob.value, var.terminal_value, var.rel_tol, var.abs_tol)
                if ok:
                    continue
                superseded_hit = next((sv for sv in var.superseded_values if within_tolerance(ob.value, sv, var.rel_tol, var.abs_tol)[0]), None)
                if superseded_hit is not None:
                    violations.append(LVSViolation(f"LVS-SSA-{var.var_id.upper()}", "SUPERSEDED_SSA_LEAK", "BLOCKER", ob.file, ob.location, f"{ob.value:.6g} {var.unit}".strip(), f"{var.terminal_value:.6g} {var.unit} (SSA v{var.terminal_version})".strip(), rel_err, (f"Replace superseded SSA value {superseded_hit:.6g} with v{var.terminal_version} value {var.terminal_value:.6g}.",)))
                else:
                    alts = [f"Update '{ob.raw_label}' at {ob.file} ({ob.location}) to {var.terminal_value:.6g} {var.unit}.".strip()]
                    hint = _detect_scale_hint(ob.value, var.terminal_value)
                    if hint:
                        alts.append(hint)
                    violations.append(LVSViolation(f"LVS-PARITY-{var.var_id.upper()}", "LVS_PARITY_MISMATCH", "BLOCKER", ob.file, ob.location, f"{ob.value:.6g}", f"{var.terminal_value:.6g} {var.unit}".strip(), rel_err, tuple(alts)))

        for var in self.ledger:
            if var.required and var.var_id not in matched_vars:
                violations.append(LVSViolation(f"LVS-MISSING-{var.var_id.upper()}", "LVS_MISSING_VARIABLE", "BLOCKER", "*", "deliverables", "MISSING", f"{var.var_id} = {var.terminal_value:.6g} {var.unit}".strip(), None, (f"Report terminal SSA variable '{var.var_id}' ({var.terminal_value:.6g} {var.unit}).".strip(),)))

        return {
            "passed": len(violations) == 0,
            "total_observations": total_observations,
            "matched_ssa_vars": sorted(matched_vars),
            "violations": violations,
        }
