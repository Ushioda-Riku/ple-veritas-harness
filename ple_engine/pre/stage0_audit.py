"""Stage-0 baseline snapshot + pure-stdlib XLSX/DXF/IFC pre-flight deliverable auditors."""
from __future__ import annotations

import io
import json
import re
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import BinaryIO

_XLSX_ERR_TOKENS = frozenset({
    "#REF!", "#DIV/0!", "#VALUE!", "#NAME?", "#N/A", "#NUM!", "#NULL!", "#CALC!", "#SPILL!",
})
_ALWAYS_AUDIT_SEGMENTS = frozenset({"output", "submission", "outputs", "submissions"})
_IGNORED_DIRS = frozenset({".git", "__pycache__", ".venv", "venv", ".pytest_cache"})
_BINARY_DXF_SENTINEL = b"AutoCAD Binary DXF\r\n\x1a\x00"
_IFC_PROJECT_RE = re.compile(r"#\d+\s*=\s*IFCPROJECT\s*\(", re.IGNORECASE)
_IFC_SCHEMA_RE = re.compile(r"FILE_SCHEMA\s*\(\s*\(\s*'([^']+)'", re.IGNORECASE)


@dataclass(slots=True)
class FileStatRecord:
    size: int
    mtime_ns: int


@dataclass(slots=True)
class Stage0AuditReport:
    passed: bool
    findings: list[str] = field(default_factory=list)


@dataclass(slots=True)
class Stage0BaselineSnapshot:
    workspace_root: str
    files: dict[str, FileStatRecord] = field(default_factory=dict)

    @classmethod
    def capture(cls, workspace_root: Path) -> Stage0BaselineSnapshot:
        root = workspace_root.resolve()
        records: dict[str, FileStatRecord] = {}
        for p in root.rglob("*"):
            if not p.is_file():
                continue
            rel = p.relative_to(root)
            if any(part in _IGNORED_DIRS for part in rel.parts):
                continue
            st = p.stat()
            records[rel.as_posix()] = FileStatRecord(size=st.st_size, mtime_ns=st.st_mtime_ns)
        return cls(workspace_root=str(root), files=records)

    def save(self, out_path: Path) -> None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> Stage0BaselineSnapshot:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            workspace_root=raw["workspace_root"],
            files={k: FileStatRecord(**v) for k, v in raw["files"].items()},
        )

    def is_untouched_legacy(self, file_path: Path) -> bool:
        """True iff file existed at t=0 with identical (size, mtime_ns) and is outside output/submission."""
        root = Path(self.workspace_root).resolve()
        resolved = file_path.resolve()
        try:
            rel = resolved.relative_to(root)
        except ValueError:
            return False
        if any(part.lower() in _ALWAYS_AUDIT_SEGMENTS for part in rel.parts[:-1]):
            return False
        prev = self.files.get(rel.as_posix())
        if prev is None:
            return False
        st = resolved.stat()
        return st.st_size == prev.size and st.st_mtime_ns == prev.mtime_ns

    def select_audit_targets(self, workspace_root: Path | None = None) -> list[Path]:
        """Returns all newly written/modified files plus everything under /output/ or /submission/."""
        root = (workspace_root or Path(self.workspace_root)).resolve()
        targets: list[Path] = []
        for p in sorted(root.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(root)
            if any(part in _IGNORED_DIRS for part in rel.parts):
                continue
            if not self.is_untouched_legacy(p):
                targets.append(p)
        return targets

    def audit(self, workspace_root: Path | None = None) -> Stage0AuditReport:
        passed, findings = run_stage0_guarded_audit(self, workspace_root)
        return Stage0AuditReport(passed=passed, findings=findings)


@dataclass(slots=True)
class XlsxAuditReport:
    path: str
    passed: bool
    formula_count: int = 0
    error_cells: list[str] = field(default_factory=list)
    uncached_formulas: list[str] = field(default_factory=list)
    structural_errors: list[str] = field(default_factory=list)


def _local_tag(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _resolve_sheet_names(zf: zipfile.ZipFile) -> dict[str, str]:
    mapping: dict[str, str] = {}
    if "xl/workbook.xml" not in zf.namelist():
        return mapping
    rel_map: dict[str, str] = {}
    if "xl/_rels/workbook.xml.rels" in zf.namelist():
        rels_root = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
        for el in rels_root:
            if _local_tag(el.tag) == "Relationship":
                rid = el.attrib.get("Id", "")
                tgt = el.attrib.get("Target", "").lstrip("/")
                if not tgt.startswith("xl/"):
                    tgt = f"xl/{tgt}"
                rel_map[rid] = tgt
    wb_root = ET.fromstring(zf.read("xl/workbook.xml"))
    for el in wb_root.iter():
        if _local_tag(el.tag) == "sheet":
            name = el.attrib.get("name", "Sheet")
            rid = next((v for k, v in el.attrib.items() if k.endswith("}id") or k == "r:id"), "")
            if rid in rel_map:
                mapping[rel_map[rid]] = name
    return mapping


def audit_xlsx_cached_formulas(
    source: Path | BinaryIO,
    label: str | None = None,
) -> XlsxAuditReport:
    """Pure-stdlib zipfile + ElementTree XLSX auditor catching error cells & uncached <f> formulas."""
    display = label or (str(source) if isinstance(source, Path) else "<bytes>")
    report = XlsxAuditReport(path=display, passed=False)

    try:
        zf = zipfile.ZipFile(source, "r")
    except (zipfile.BadZipFile, OSError) as exc:
        report.structural_errors.append(f"XLSX_INVALID_ZIP:{exc}")
        return report

    with zf:
        names = zf.namelist()
        if "xl/workbook.xml" not in names:
            report.structural_errors.append("XLSX_MISSING_WORKBOOK_XML")
            return report

        sheet_names = _resolve_sheet_names(zf)
        sheet_files = sorted(n for n in names if n.startswith("xl/worksheets/sheet") and n.endswith(".xml"))
        if not sheet_files:
            report.structural_errors.append("XLSX_NO_WORKSHEETS")
            return report

        for member in sheet_files:
            sname = sheet_names.get(member, Path(member).stem)
            try:
                root = ET.fromstring(zf.read(member))
            except ET.ParseError as exc:
                report.structural_errors.append(f"XML_PARSE_ERROR:{sname}:{exc}")
                continue

            for cell in root.iter():
                if _local_tag(cell.tag) != "c":
                    continue
                coord = cell.attrib.get("r", "?")
                ctype = cell.attrib.get("t", "")

                f_el = next((ch for ch in cell if _local_tag(ch.tag) == "f"), None)
                v_el = next((ch for ch in cell if _local_tag(ch.tag) == "v"), None)
                is_el = next((ch for ch in cell if _local_tag(ch.tag) == "is"), None)

                v_text = (v_el.text or "").strip() if v_el is not None else ""
                if not v_text and is_el is not None:
                    v_text = "".join(is_el.itertext()).strip()

                if ctype == "e" or v_text in _XLSX_ERR_TOKENS:
                    report.error_cells.append(f"{sname}!{coord}={v_text or 'ERR'}")

                if f_el is not None:
                    report.formula_count += 1
                    is_valid_empty_str = (ctype == "str" and v_el is not None)
                    if v_el is None or (not v_text and not is_valid_empty_str):
                        expr = (f_el.text or f"shared:{f_el.attrib.get('si', '?')}").strip()
                        report.uncached_formulas.append(f"{sname}!{coord} (={expr})")

    report.passed = not (report.structural_errors or report.error_cells or report.uncached_formulas)
    return report


@dataclass(slots=True)
class CadBimAuditReport:
    path: str
    fmt: str
    passed: bool
    errors: list[str] = field(default_factory=list)
    meta: dict[str, object] = field(default_factory=dict)


def audit_dxf_and_ifc_sanity(
    source: Path | bytes,
    ext: str | None = None,
    label: str | None = None,
) -> CadBimAuditReport:
    """Pure-stdlib sanity gate for .dxf (paired group-code syntax, ENTITIES, EOF) and .ifc (IFCPROJECT)."""
    if isinstance(source, Path):
        data = source.read_bytes()
        fmt = (ext or source.suffix).lower().lstrip(".")
        display = label or str(source)
    else:
        data = source
        fmt = (ext or "").lower().lstrip(".")
        display = label or f"<bytes.{fmt}>"

    if not data:
        return CadBimAuditReport(display, fmt, False, ["EMPTY_FILE"])

    if fmt == "dxf":
        if data.startswith(_BINARY_DXF_SENTINEL):
            return CadBimAuditReport(display, "dxf", True, meta={"encoding": "binary_dxf"})
        text = data.decode("utf-8", errors="replace")
        lines = text.splitlines()
        errors: list[str] = []
        if len(lines) < 6 or len(lines) % 2 != 0:
            errors.append(f"DXF_ODD_OR_TRUNCATED_LINES:{len(lines)}")

        sections: set[str] = set()
        saw_eof = False
        in_entities = False
        entity_count = 0

        for idx in range(0, len(lines) - 1, 2):
            code_str = lines[idx].strip()
            val_str = lines[idx + 1].strip()
            try:
                code = int(code_str)
            except ValueError:
                errors.append(f"DXF_INVALID_GROUP_CODE:line={idx + 1}:{code_str!r}")
                break
            if code < -5 or code > 1071:
                errors.append(f"DXF_GROUP_CODE_OUT_OF_RANGE:line={idx + 1}:{code}")
                break
            if code == 0 and val_str == "EOF":
                saw_eof = True
                break
            if code == 2 and idx >= 2 and lines[idx - 2].strip() == "0" and lines[idx - 1].strip() == "SECTION":
                sections.add(val_str.upper())
                in_entities = (val_str.upper() == "ENTITIES")
            elif code == 0 and val_str == "ENDSEC":
                in_entities = False
            elif in_entities and code == 0:
                entity_count += 1

        if "ENTITIES" not in sections:
            errors.append("DXF_MISSING_ENTITIES_SECTION")
        if not saw_eof:
            errors.append("DXF_MISSING_EOF_MARKER")
        return CadBimAuditReport(
            display, "dxf", not errors, errors,
            meta={"sections": sorted(sections), "entity_count": entity_count},
        )

    if fmt == "ifc":
        text = data.decode("utf-8", errors="replace")
        errors = []
        if "ISO-10303-21;" not in text[:256]:
            errors.append("IFC_MISSING_ISO_10303_21_HEADER")
        if "HEADER;" not in text or "DATA;" not in text or "END-ISO-10303-21;" not in text:
            errors.append("IFC_MISSING_REQUIRED_STEP_SECTIONS")
        m_schema = _IFC_SCHEMA_RE.search(text[:4096])
        if not m_schema:
            errors.append("IFC_MISSING_FILE_SCHEMA")
        if not _IFC_PROJECT_RE.search(text):
            errors.append("IFC_MISSING_IFCPROJECT_ROOT")
        return CadBimAuditReport(
            display, "ifc", not errors, errors,
            meta={"schema": m_schema.group(1) if m_schema else None},
        )

    return CadBimAuditReport(display, fmt, False, [f"UNSUPPORTED_CAD_BIM_EXT:{fmt}"])


def run_stage0_guarded_audit(
    snapshot: Stage0BaselineSnapshot,
    workspace_root: Path | None = None,
) -> tuple[bool, list[str]]:
    """Audits every worker-modified/new file and /output/ or /submission/ artifact (including nested zips)."""
    failures: list[str] = []
    for path in snapshot.select_audit_targets(workspace_root):
        ext = path.suffix.lower().lstrip(".")
        if ext == "xlsx":
            rep = audit_xlsx_cached_formulas(path)
            if not rep.passed:
                failures.extend([f"XLSX:{path}:{e}" for e in rep.structural_errors + rep.error_cells + rep.uncached_formulas])
        elif ext in ("dxf", "ifc"):
            rep = audit_dxf_and_ifc_sanity(path)
            if not rep.passed:
                failures.extend([f"{ext.upper()}:{path}:{e}" for e in rep.errors])
        elif ext == "zip":
            try:
                with zipfile.ZipFile(path, "r") as zf:
                    if zf.testzip() is not None:
                        failures.append(f"ZIP_CORRUPT:{path}")
                        continue
                    for member in zf.namelist():
                        mext = Path(member).suffix.lower().lstrip(".")
                        if mext == "xlsx":
                            rep = audit_xlsx_cached_formulas(io.BytesIO(zf.read(member)), label=f"{path}::{member}")
                            if not rep.passed:
                                failures.extend([f"ZIP_XLSX:{rep.path}:{e}" for e in rep.structural_errors + rep.error_cells + rep.uncached_formulas])
                        elif mext in ("dxf", "ifc"):
                            rep = audit_dxf_and_ifc_sanity(zf.read(member), ext=mext, label=f"{path}::{member}")
                            if not rep.passed:
                                failures.extend([f"ZIP_{mext.upper()}:{rep.path}:{e}" for e in rep.errors])
            except zipfile.BadZipFile:
                failures.append(f"ZIP_INVALID:{path}")
    return (len(failures) == 0, failures)
