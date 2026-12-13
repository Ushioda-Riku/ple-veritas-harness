"""Layer 3: Deterministic Pre-Flight Deliverable Gate, LVS Parity & Violation Ticket Compiler.

Eliminates the 23.2% zero-score failure cliff by running zero-LLM, fail-closed
checks on every deliverable file on disk before Independent Auditor sign-off:
  1. Path existence, non-empty size, magic-byte header match
  2. Format/syntax validity (JSON, PY AST, XLSX formulas/#REF!/#DIV/0!, PDF, DXF, ZIP, IFC)
  3. Numerical & placeholder hygiene (NaN/Inf, [TBD], TODO, FIXME)
  4. Superseded-document citation linter (quarantined files from manifest.json)
  5. LVS (Layout vs. Schematic) cross-deliverable numerical parity against SSA ledger
  6. VeriHarness + CEGIS structured Violation Tickets (location + observed + admissible alternatives)
  7. Best-Snapshot Registry & Oscillation Circuit Breaker
"""

from __future__ import annotations

import ast
import dataclasses
import hashlib
import json
import math
import re
import shutil
import zipfile
from pathlib import Path
from typing import Any, Literal

PLACEHOLDER_RE = re.compile(
    r"(\[TBD\]|\[INSERT\b|\[XX\]|\bTODO\b|\bFIXME\b|\bPLACEHOLDER\b)",
    re.I,
)
NAN_INF_RE = re.compile(r"(?<![A-Za-z0-9_])(NaN|nan|-?Infinity|-?inf)(?![A-Za-z0-9_])")
EXCEL_ERR_TOKENS = ("#REF!", "#DIV/0!", "#VALUE!", "#NAME?", "#N/A", "#NUM!", "#NULL!")


@dataclasses.dataclass
class ViolationTicket:
    ticket_id: str
    constraint_id: str
    severity: Literal["BLOCKER", "WARNING"]
    category: Literal[
        "MISSING_FILE",
        "EMPTY_FILE",
        "SYNTAX_ERROR",
        "EXCEL_FORMULA_ERROR",
        "NAN_OR_PLACEHOLDER",
        "SUPERSEDED_CITATION",
        "LVS_MISMATCH",
        "RESIDUAL_EXCEEDED",
        "GATE_ERROR",
    ]
    file_path: str
    location: str
    observed_value: str
    expected_spec: str
    admissible_alternatives: list[str]

    def fingerprint(self) -> str:
        raw = f"{self.constraint_id}|{self.category}|{self.file_path}|{self.observed_value}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclasses.dataclass
class GateReport:
    passed: bool
    blocker_count: int
    warning_count: int
    checked_files: list[str]
    tickets: list[ViolationTicket]

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "blocker_count": self.blocker_count,
            "warning_count": self.warning_count,
            "checked_files": self.checked_files,
            "tickets": [t.to_dict() for t in self.tickets],
        }

    def to_repair_prompt(self, round_idx: int, cegis_history: list[dict[str, Any]] | None = None) -> str:
        lines = [
            f"## Deterministic Pre-Flight Gate REJECT (Audit Round {round_idx})",
            f"Blockers: {self.blocker_count}, Warnings: {self.warning_count}.",
            "Fix ONLY the failing items below using the admissible alternatives; do not regress passing deliverables.",
            "",
        ]
        for t in self.tickets:
            if t.severity != "BLOCKER":
                continue
            lines.append(f"### [{t.ticket_id}] {t.category} ({t.constraint_id})")
            lines.append(f"- File: `{t.file_path}` @ `{t.location}`")
            lines.append(f"- Observed: {t.observed_value}")
            lines.append(f"- Expected: {t.expected_spec}")
            lines.append("- Admissible alternatives:")
            for alt in t.admissible_alternatives:
                lines.append(f"  - {alt}")
            lines.append("")
        if cegis_history:
            lines.append("### Accumulated CEGIS Counterexamples (DO NOT REPEAT THESE REJECTED STATES)")
            for item in cegis_history[-8:]:
                lines.append(f"- Round {item['round']} [{item['constraint_id']}]: {item['observed_value']}")
        return "\n".join(lines)


class PreFlightGate:
    """Zero-LLM fail-closed deliverable verification gate."""

    def __init__(
        self,
        superseded_filenames: list[str] | None = None,
        min_bytes: int = 10,
    ) -> None:
        self.superseded_filenames = [Path(p).name for p in (superseded_filenames or []) if p]
        self.min_bytes = min_bytes
        self._ticket_seq = 0

    def _next_id(self) -> str:
        self._ticket_seq += 1
        return f"VT-{self._ticket_seq:03d}"

    def check_deliverables(
        self,
        required_paths: list[str | Path],
        expected_ssa_values: dict[str, float] | None = None,
    ) -> GateReport:
        tickets: list[ViolationTicket] = []
        checked: list[str] = []

        for raw_p in required_paths:
            p = Path(raw_p)
            p_str = str(p)
            if not p.exists():
                tickets.append(
                    ViolationTicket(
                        ticket_id=self._next_id(),
                        constraint_id="GATE-FILE-EXISTS",
                        severity="BLOCKER",
                        category="MISSING_FILE",
                        file_path=p_str,
                        location="filesystem",
                        observed_value="FILE_NOT_FOUND",
                        expected_spec=f"Regular non-empty file at {p_str}",
                        admissible_alternatives=[
                            f"Write the required deliverable to exact path `{p_str}`.",
                            "Verify parent directories exist and no typo exists in filename/extension.",
                        ],
                    )
                )
                continue

            if p.is_dir():
                subfiles = sorted(f for f in p.rglob("*") if f.is_file())
                if not subfiles:
                    tickets.append(
                        ViolationTicket(
                            ticket_id=self._next_id(),
                            constraint_id="GATE-DIR-NONEMPTY",
                            severity="BLOCKER",
                            category="EMPTY_FILE",
                            file_path=p_str,
                            location="directory",
                            observed_value="0 files",
                            expected_spec="At least 1 non-empty deliverable file inside directory",
                            admissible_alternatives=[f"Write required deliverable files inside `{p_str}`."],
                        )
                    )
                else:
                    for sf in subfiles:
                        checked.append(str(sf))
                        tickets.extend(self._check_single_file(sf))
                continue

            checked.append(p_str)
            tickets.extend(self._check_single_file(p))

        if expected_ssa_values and checked:
            lvs_tickets = check_lvs_parity(checked, expected_ssa_values, self._next_id)
            tickets.extend(lvs_tickets)

        blockers = sum(1 for t in tickets if t.severity == "BLOCKER")
        warnings = sum(1 for t in tickets if t.severity == "WARNING")
        return GateReport(
            passed=(blockers == 0),
            blocker_count=blockers,
            warning_count=warnings,
            checked_files=checked,
            tickets=tickets,
        )

    def _check_single_file(self, path: Path) -> list[ViolationTicket]:
        tickets: list[ViolationTicket] = []
        p_str = str(path)
        try:
            size = path.stat().st_size
        except OSError as exc:
            return [
                ViolationTicket(
                    ticket_id=self._next_id(),
                    constraint_id="GATE-IO",
                    severity="BLOCKER",
                    category="GATE_ERROR",
                    file_path=p_str,
                    location="stat",
                    observed_value=str(exc),
                    expected_spec="Readable regular file",
                    admissible_alternatives=["Ensure file permissions allow reading and file is closed."],
                )
            ]

        if size < self.min_bytes:
            tickets.append(
                ViolationTicket(
                    ticket_id=self._next_id(),
                    constraint_id="GATE-SIZE",
                    severity="BLOCKER",
                    category="EMPTY_FILE",
                    file_path=p_str,
                    location="size",
                    observed_value=f"{size} bytes",
                    expected_spec=f">= {self.min_bytes} bytes",
                    admissible_alternatives=[f"Populate `{p_str}` with complete deliverable content."],
                )
            )
            return tickets

        ext = path.suffix.lower()
        try:
            if ext == ".json":
                raw = path.read_text(encoding="utf-8")
                obj = json.loads(raw)
                self._scan_json_nan(obj, p_str, "$", tickets)
                self._scan_text_hygiene(raw, p_str, tickets)
            elif ext == ".py":
                raw = path.read_text(encoding="utf-8")
                ast.parse(raw, filename=p_str)
                self._scan_text_hygiene(raw, p_str, tickets, check_nan=False)
            elif ext in (".xlsx", ".xlsm"):
                self._check_xlsx(path, tickets)
            elif ext == ".pdf":
                self._check_pdf(path, tickets)
            elif ext == ".dxf":
                self._check_dxf(path, tickets)
            elif ext == ".zip":
                self._check_zip(path, tickets)
            elif ext == ".ifc":
                head = path.read_bytes()[:256].decode("ascii", errors="ignore")
                if "ISO-10303-21;" not in head:
                    tickets.append(
                        ViolationTicket(
                            ticket_id=self._next_id(),
                            constraint_id="GATE-IFC-HEADER",
                            severity="BLOCKER",
                            category="SYNTAX_ERROR",
                            file_path=p_str,
                            location="header",
                            observed_value=head[:60],
                            expected_spec="Valid STEP ISO-10303-21 IFC header",
                            admissible_alternatives=["Export valid IFC4 file using `ifcopenshell`."],
                        )
                    )
            elif ext in (".md", ".txt", ".csv", ".yaml", ".yml", ".html", ".xml"):
                raw = path.read_text(encoding="utf-8", errors="replace")
                self._scan_text_hygiene(raw, p_str, tickets)
        except Exception as exc:
            tickets.append(
                ViolationTicket(
                    ticket_id=self._next_id(),
                    constraint_id=f"GATE-PARSE-{ext.lstrip('.').upper() or 'BIN'}",
                    severity="BLOCKER",
                    category="SYNTAX_ERROR",
                    file_path=p_str,
                    location="parser",
                    observed_value=f"{type(exc).__name__}: {exc}",
                    expected_spec=f"Valid parseable {ext} deliverable",
                    admissible_alternatives=[
                        f"Fix syntax/format corruption in `{p_str}` and re-validate with the native library."
                    ],
                )
            )
        return tickets

    def _scan_json_nan(self, obj: Any, p_str: str, jpath: str, tickets: list[ViolationTicket]) -> None:
        if isinstance(obj, float) and not math.isfinite(obj):
            tickets.append(
                ViolationTicket(
                    ticket_id=self._next_id(),
                    constraint_id="GATE-NUMERIC-FINITE",
                    severity="BLOCKER",
                    category="NAN_OR_PLACEHOLDER",
                    file_path=p_str,
                    location=jpath,
                    observed_value=str(obj),
                    expected_spec="Finite real number",
                    admissible_alternatives=[f"Replace non-finite value at `{jpath}` with computed finite value."],
                )
            )
        elif isinstance(obj, dict):
            for k, v in obj.items():
                self._scan_json_nan(v, p_str, f"{jpath}.{k}", tickets)
        elif isinstance(obj, list):
            for idx, v in enumerate(obj):
                self._scan_json_nan(v, p_str, f"{jpath}[{idx}]", tickets)

    def _scan_text_hygiene(
        self, text: str, p_str: str, tickets: list[ViolationTicket], check_nan: bool = True
    ) -> None:
        m_ph = PLACEHOLDER_RE.search(text)
        if m_ph:
            tickets.append(
                ViolationTicket(
                    ticket_id=self._next_id(),
                    constraint_id="GATE-NO-PLACEHOLDERS",
                    severity="BLOCKER",
                    category="NAN_OR_PLACEHOLDER",
                    file_path=p_str,
                    location=f"char:{m_ph.start()}",
                    observed_value=m_ph.group(0),
                    expected_spec="No unfinished placeholder tokens",
                    admissible_alternatives=[f"Replace `{m_ph.group(0)}` with verified engineering values."],
                )
            )
        if check_nan:
            m_nan = NAN_INF_RE.search(text)
            if m_nan:
                tickets.append(
                    ViolationTicket(
                        ticket_id=self._next_id(),
                        constraint_id="GATE-NO-NAN",
                        severity="BLOCKER",
                        category="NAN_OR_PLACEHOLDER",
                        file_path=p_str,
                        location=f"char:{m_nan.start()}",
                        observed_value=m_nan.group(0),
                        expected_spec="Finite numeric values only",
                        admissible_alternatives=[f"Debug division-by-zero or singular formula causing `{m_nan.group(0)}`."],
                    )
                )
        for sup_name in self.superseded_filenames:
            if sup_name and sup_name in text:
                tickets.append(
                    ViolationTicket(
                        ticket_id=self._next_id(),
                        constraint_id="GATE-NO-SUPERSEDED-CITE",
                        severity="WARNING",
                        category="SUPERSEDED_CITATION",
                        file_path=p_str,
                        location="text",
                        observed_value=f"References quarantined file `{sup_name}`",
                        expected_spec="Cite only ACTIVE authoritative documents (unless in explicit revision log)",
                        admissible_alternatives=[
                            f"Verify `{sup_name}` is only mentioned as superseded, not used for active design parameters."
                        ],
                    )
                )

    def _check_xlsx(self, path: Path, tickets: list[ViolationTicket]) -> None:
        import openpyxl

        wb = openpyxl.load_workbook(str(path), data_only=True)
        try:
            for sname in wb.sheetnames:
                ws = wb[sname]
                for row in ws.iter_rows():
                    for cell in row:
                        v = cell.value
                        if isinstance(v, str) and any(tok in v for tok in EXCEL_ERR_TOKENS):
                            tickets.append(
                                ViolationTicket(
                                    ticket_id=self._next_id(),
                                    constraint_id="GATE-XLSX-ERROR",
                                    severity="BLOCKER",
                                    category="EXCEL_FORMULA_ERROR",
                                    file_path=str(path),
                                    location=f"{sname}!{cell.coordinate}",
                                    observed_value=v,
                                    expected_spec="Valid numeric/string cell with zero Excel formula errors",
                                    admissible_alternatives=[
                                        f"Fix broken formula at `{sname}!{cell.coordinate}` and recalculate workbook."
                                    ],
                                )
                            )
                        elif isinstance(v, float) and not math.isfinite(v):
                            tickets.append(
                                ViolationTicket(
                                    ticket_id=self._next_id(),
                                    constraint_id="GATE-XLSX-NAN",
                                    severity="BLOCKER",
                                    category="NAN_OR_PLACEHOLDER",
                                    file_path=str(path),
                                    location=f"{sname}!{cell.coordinate}",
                                    observed_value=str(v),
                                    expected_spec="Finite numeric value",
                                    admissible_alternatives=[f"Fix non-finite value at `{sname}!{cell.coordinate}`."],
                                )
                            )
        finally:
            wb.close()

    def _check_pdf(self, path: Path, tickets: list[ViolationTicket]) -> None:
        head = path.read_bytes()[:8]
        if not head.startswith(b"%PDF-"):
            tickets.append(
                ViolationTicket(
                    ticket_id=self._next_id(),
                    constraint_id="GATE-PDF-MAGIC",
                    severity="BLOCKER",
                    category="SYNTAX_ERROR",
                    file_path=str(path),
                    location="header",
                    observed_value=repr(head),
                    expected_spec="Valid %PDF- binary header",
                    admissible_alternatives=["Generate a real PDF binary rather than saving text with a .pdf extension."],
                )
            )
            return
        import fitz

        with fitz.open(str(path)) as doc:
            if len(doc) == 0:
                tickets.append(
                    ViolationTicket(
                        ticket_id=self._next_id(),
                        constraint_id="GATE-PDF-PAGES",
                        severity="BLOCKER",
                        category="EMPTY_FILE",
                        file_path=str(path),
                        location="pages",
                        observed_value="0 pages",
                        expected_spec=">= 1 page",
                        admissible_alternatives=["Render non-empty pages into the PDF."],
                    )
                )
            else:
                full_txt = "\n".join(doc[i].get_text("text") for i in range(min(len(doc), 15)))
                self._scan_text_hygiene(full_txt, str(path), tickets)

    def _check_dxf(self, path: Path, tickets: list[ViolationTicket]) -> None:
        import ezdxf

        doc = ezdxf.readfile(str(path))
        auditor = doc.audit()
        if auditor.has_errors:
            tickets.append(
                ViolationTicket(
                    ticket_id=self._next_id(),
                    constraint_id="GATE-DXF-AUDIT",
                    severity="BLOCKER",
                    category="SYNTAX_ERROR",
                    file_path=str(path),
                    location="ezdxf.audit",
                    observed_value=f"{len(auditor.errors)} DXF audit errors",
                    expected_spec="0 critical DXF audit errors",
                    admissible_alternatives=["Rebuild DXF entities cleanly with valid layer/handle references."],
                )
            )

    def _check_zip(self, path: Path, tickets: list[ViolationTicket]) -> None:
        with zipfile.ZipFile(str(path), "r") as zf:
            bad = zf.testzip()
            if bad is not None:
                tickets.append(
                    ViolationTicket(
                        ticket_id=self._next_id(),
                        constraint_id="GATE-ZIP-CRC",
                        severity="BLOCKER",
                        category="SYNTAX_ERROR",
                        file_path=str(path),
                        location=bad,
                        observed_value=f"Corrupt zip member: {bad}",
                        expected_spec="Valid ZIP archive with passing CRC",
                        admissible_alternatives=["Recreate the ZIP archive cleanly."],
                    )
                )
            if not zf.namelist():
                tickets.append(
                    ViolationTicket(
                        ticket_id=self._next_id(),
                        constraint_id="GATE-ZIP-NONEMPTY",
                        severity="BLOCKER",
                        category="EMPTY_FILE",
                        file_path=str(path),
                        location="archive",
                        observed_value="0 members",
                        expected_spec=">= 1 deliverable file inside submission.zip",
                        admissible_alternatives=["Package all required deliverable files into the ZIP."],
                    )
                )


def check_lvs_parity(
    file_paths: list[str],
    expected_ssa_values: dict[str, float],
    id_factory: Any,
    rel_tol: float = 1e-3,
) -> list[ViolationTicket]:
    """LVS Cross-Deliverable Numerical Parity Checker against terminal SSA ledger values."""
    tickets: list[ViolationTicket] = []
    # Check JSON files for exact key parity when keys match SSA variable names
    for fp in file_paths:
        p = Path(fp)
        if p.suffix.lower() != ".json" or not p.exists():
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(data, dict):
            continue
        for key, expected in expected_ssa_values.items():
            if key in data and isinstance(data[key], (int, float)) and not isinstance(data[key], bool):
                obs = float(data[key])
                denom = max(abs(expected), 1e-9)
                if abs(obs - expected) / denom > rel_tol:
                    tickets.append(
                        ViolationTicket(
                            ticket_id=id_factory(),
                            constraint_id=f"LVS:{key}",
                            severity="BLOCKER",
                            category="LVS_MISMATCH",
                            file_path=fp,
                            location=f"$.{key}",
                            observed_value=f"{obs}",
                            expected_spec=f"{expected} (SSA terminal value, rel_tol={rel_tol})",
                            admissible_alternatives=[
                                f"Update `{key}` in `{fp}` to match terminal SSA value `{expected}`.",
                                f"Or update SSA variable `{key}` if `{obs}` is the newly verified engineering value.",
                            ],
                        )
                    )
    return tickets


class BestSnapshotRegistry:
    """Content-addressed deliverable snapshot registry preventing non-monotonic repair regressions."""

    def __init__(self, snapshot_root: str | Path) -> None:
        self.root = Path(snapshot_root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.best_score: float = -1.0
        self.best_round: int = -1
        self.best_dir: Path | None = None
        self.seen_ticket_hashes: dict[str, int] = {}

    def record_snapshot(self, round_idx: int, score: float, deliverable_paths: list[str | Path]) -> bool:
        """Save snapshot if score >= best_score; returns True if new best."""
        if score < self.best_score:
            return False
        snap_dir = self.root / f"round_{round_idx:02d}"
        if snap_dir.exists():
            shutil.rmtree(snap_dir)
        snap_dir.mkdir(parents=True, exist_ok=True)
        manifest: list[dict[str, str]] = []
        for idx, raw_p in enumerate(deliverable_paths):
            src = Path(raw_p)
            if src.is_file():
                dst = snap_dir / f"{idx:03d}_{src.name}"
                shutil.copy2(src, dst)
                manifest.append({"src": str(src), "dst": str(dst)})
        (snap_dir / "_snapshot_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        self.best_score = score
        self.best_round = round_idx
        self.best_dir = snap_dir
        return True

    def restore_best(self) -> int:
        """Restore deliverables from the highest-scoring verified snapshot."""
        if self.best_dir is None:
            return 0
        mpath = self.best_dir / "_snapshot_manifest.json"
        if not mpath.exists():
            return 0
        manifest = json.loads(mpath.read_text(encoding="utf-8"))
        restored = 0
        for item in manifest:
            dst, src = Path(item["dst"]), Path(item["src"])
            if dst.exists():
                src.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(dst, src)
                restored += 1
        return restored

    def check_oscillation(self, tickets: list[ViolationTicket]) -> bool:
        """Returns True if identical blocker fingerprints repeat >= 2 times (triggers context flush)."""
        blockers = sorted(t.fingerprint() for t in tickets if t.severity == "BLOCKER")
        if not blockers:
            return False
        sig = "|".join(blockers)
        self.seen_ticket_hashes[sig] = self.seen_ticket_hashes.get(sig, 0) + 1
        return self.seen_ticket_hashes[sig] >= 2
