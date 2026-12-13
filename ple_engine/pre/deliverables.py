"""Deterministic prompt deliverable parser and pre-flight deliverable gate.

Parses required output paths, extensions, and structural expectations directly
from a task prompt (zero LLM calls) and validates generated deliverables on
disk before allowing the harness to emit `done`.
"""
from __future__ import annotations

import csv
import json
import re
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import ezdxf
import pymupdf as fitz
import openpyxl

EXCEL_ERRORS = frozenset({"#REF!", "#DIV/0!", "#VALUE!", "#NAME?", "#N/A", "#NUM!", "#NULL!"})

_PATH_RE = re.compile(
    r"(?:`|\")?((?:/app/|/workspace/|./)?[A-Za-z0-9_./-]+\.(?:json|csv|xlsx|md|pdf|dxf|ifc|txt|yaml|yml|zip|py|png|svg))(?:`|\")?",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class DeliverableRequirement:
    path: str
    ext: str
    required: bool = True
    min_bytes: int = 1
    required_keys: tuple[str, ...] = ()
    required_sheets: tuple[str, ...] = ()


@dataclass
class DeliverableSpec:
    requirements: list[DeliverableRequirement] = field(default_factory=list)
    allow_extra_files: bool = True

    def to_json(self) -> str:
        return json.dumps(
            {
                "requirements": [asdict(r) for r in self.requirements],
                "allow_extra_files": self.allow_extra_files,
            },
            indent=2,
            sort_keys=True,
        )

    @classmethod
    def from_json(cls, raw: str) -> "DeliverableSpec":
        data = json.loads(raw)
        reqs = [
            DeliverableRequirement(
                path=r["path"],
                ext=r["ext"],
                required=bool(r.get("required", True)),
                min_bytes=int(r.get("min_bytes", 1)),
                required_keys=tuple(r.get("required_keys", ())),
                required_sheets=tuple(r.get("required_sheets", ())),
            )
            for r in data.get("requirements", [])
        ]
        return cls(requirements=reqs, allow_extra_files=bool(data.get("allow_extra_files", True)))


def parse_deliverable_spec(prompt: str, workspace_root: str = "/app") -> DeliverableSpec:
    """Deterministically extract required deliverable paths from a task prompt."""
    seen: dict[str, DeliverableRequirement] = {}
    root = workspace_root.rstrip("/")
    for match in _PATH_RE.finditer(prompt):
        raw = match.group(1).strip()
        # Ignore obvious input-only paths if explicitly prefixed with input/data/corpus
        lower = raw.lower()
        if any(seg in lower for seg in ("/input/", "/inputs/", "/corpus/", "input_data/")):
            continue
        if raw.startswith("./"):
            raw = raw[2:]
        if not raw.startswith("/"):
            norm_path = f"{root}/{raw}"
        else:
            norm_path = raw
        ext = Path(norm_path).suffix.lower()
        if norm_path not in seen:
            seen[norm_path] = DeliverableRequirement(path=norm_path, ext=ext, required=True, min_bytes=1)
    return DeliverableSpec(requirements=list(seen.values()))


@dataclass(frozen=True)
class GateIssue:
    path: str
    code: str
    severity: str  # BLOCKER | WARNING
    detail: str


@dataclass(frozen=True)
class DeliverableGateResult:
    passed: bool
    checked_count: int
    issues: tuple[GateIssue, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "checked_count": self.checked_count,
            "issues": [asdict(i) for i in self.issues],
        }


def _resolve_path(req_path: str, base_dir: Path | None) -> Path:
    p = Path(req_path)
    if p.exists() or base_dir is None:
        return p
    # Map /app/foo.json -> base_dir/foo.json when testing locally
    for prefix in ("/app/", "/workspace/"):
        if req_path.startswith(prefix):
            return base_dir / req_path[len(prefix) :]
    return base_dir / req_path.lstrip("/")


def validate_deliverable_file(path: Path, req: DeliverableRequirement) -> list[GateIssue]:
    """Perform deep format-specific integrity validation on a single deliverable file."""
    issues: list[GateIssue] = []
    if not path.exists() or not path.is_file():
        return [GateIssue(req.path, "MISSING_FILE", "BLOCKER", f"Required deliverable missing: {req.path}")]
    size = path.stat().st_size
    if size < req.min_bytes:
        return [GateIssue(req.path, "EMPTY_FILE", "BLOCKER", f"File size {size} B < minimum {req.min_bytes} B.")]

    ext = path.suffix.lower()
    if ext == ".json":
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            return [GateIssue(req.path, "INVALID_JSON", "BLOCKER", f"JSON parse error: {exc}")]
        if req.required_keys and isinstance(data, dict):
            missing = [k for k in req.required_keys if k not in data]
            if missing:
                issues.append(GateIssue(req.path, "MISSING_KEYS", "BLOCKER", f"Missing JSON keys: {missing}"))
    elif ext == ".csv":
        try:
            with path.open("r", encoding="utf-8-sig", newline="") as fh:
                rows = list(csv.reader(fh))
            if len(rows) < 2:
                issues.append(GateIssue(req.path, "EMPTY_CSV", "BLOCKER", "CSV has fewer than 2 rows (header + data)."))
        except Exception as exc:
            issues.append(GateIssue(req.path, "INVALID_CSV", "BLOCKER", f"CSV parse error: {exc}"))
    elif ext == ".xlsx":
        try:
            wb_v = openpyxl.load_workbook(path, data_only=True, read_only=True)
            wb_f = openpyxl.load_workbook(path, data_only=False, read_only=True)
            try:
                if req.required_sheets:
                    missing_s = [s for s in req.required_sheets if s not in wb_v.sheetnames]
                    if missing_s:
                        issues.append(GateIssue(req.path, "MISSING_SHEETS", "BLOCKER", f"Missing sheets: {missing_s}"))
                for name in wb_v.sheetnames:
                    ws_v, ws_f = wb_v[name], wb_f[name]
                    for r_idx, (rv, rf) in enumerate(zip(ws_v.iter_rows(values_only=True), ws_f.iter_rows(values_only=True)), start=1):
                        for c_idx, (cv, cf) in enumerate(zip(rv, rf), start=1):
                            if isinstance(cv, str) and cv.strip() in EXCEL_ERRORS:
                                issues.append(GateIssue(req.path, "EXCEL_FORMULA_ERROR", "BLOCKER", f"{name}!R{r_idx}C{c_idx} has {cv.strip()}"))
                            elif cv is None and isinstance(cf, str) and cf.startswith("="):
                                issues.append(GateIssue(req.path, "UNCACHED_FORMULA", "WARNING", f"{name}!R{r_idx}C{c_idx} has uncached formula {cf}"))
            finally:
                wb_v.close()
                wb_f.close()
        except Exception as exc:
            issues.append(GateIssue(req.path, "INVALID_XLSX", "BLOCKER", f"XLSX parse error: {exc}"))
    elif ext == ".pdf":
        try:
            doc = fitz.open(str(path))
            try:
                if doc.page_count == 0:
                    issues.append(GateIssue(req.path, "EMPTY_PDF", "BLOCKER", "PDF has 0 pages."))
            finally:
                doc.close()
        except Exception as exc:
            issues.append(GateIssue(req.path, "INVALID_PDF", "BLOCKER", f"PDF parse error: {exc}"))
    elif ext == ".dxf":
        try:
            doc = ezdxf.readfile(str(path))
            aud = doc.audit()
            if aud.errors:
                issues.append(GateIssue(req.path, "DXF_AUDIT_ERROR", "BLOCKER", f"DXF audit reported {len(aud.errors)} errors."))
            if len(doc.modelspace()) == 0:
                issues.append(GateIssue(req.path, "EMPTY_DXF", "BLOCKER", "DXF modelspace is empty."))
        except Exception as exc:
            issues.append(GateIssue(req.path, "INVALID_DXF", "BLOCKER", f"DXF parse error: {exc}"))
    elif ext == ".zip":
        try:
            with zipfile.ZipFile(path, "r") as zf:
                bad = zf.testzip()
                if bad is not None:
                    issues.append(GateIssue(req.path, "CORRUPT_ZIP", "BLOCKER", f"Corrupt member in zip: {bad}"))
                if len(zf.namelist()) == 0:
                    issues.append(GateIssue(req.path, "EMPTY_ZIP", "BLOCKER", "ZIP archive is empty."))
        except Exception as exc:
            issues.append(GateIssue(req.path, "INVALID_ZIP", "BLOCKER", f"ZIP parse error: {exc}"))
    return issues


def run_preflight_deliverable_gate(
    spec: DeliverableSpec,
    base_dir: Path | None = None,
) -> DeliverableGateResult:
    """Validate all required deliverables in `spec` against disk files."""
    all_issues: list[GateIssue] = []
    for req in spec.requirements:
        if not req.required:
            continue
        resolved = _resolve_path(req.path, base_dir)
        all_issues.extend(validate_deliverable_file(resolved, req))
    blockers = [i for i in all_issues if i.severity == "BLOCKER"]
    return DeliverableGateResult(
        passed=len(blockers) == 0,
        checked_count=len(spec.requirements),
        issues=tuple(all_issues),
    )
