"""Layer 1A: Deterministic Multi-Format Corpus Scanner & Revision Precedence DAG.

Scans a project corpus (PDF, XLSX, DXF, IFC, DOCX, CSV, JSON, MD, TXT),
extracts metadata/headers/revision markers/dates, builds a partial-order
precedence lattice, and deterministically quarantines SUPERSEDED documents
so the Worker agent never cites obsolete specifications.
"""

from __future__ import annotations

import dataclasses
import datetime
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

# Revision / authority patterns (higher authority_rank wins on conflict)
AUTHORITY_RULES: list[tuple[re.Pattern[str], int, str]] = [
    (re.compile(r"\b(signed\s+addendum|final\s+addendum|bulletin|rfi\s*response|eor\s+revision|errata)\b", re.I), 90, "addendum_rfi"),
    (re.compile(r"\b(addendum|add[._-]?\d+|asi[._-]?\d+|rfi[._-]?\d+|revision\s+memo|change\s+order)\b", re.I), 85, "addendum_rfi"),
    (re.compile(r"\b(issued\s+for\s+construction|ifc\s+set|conformed|permit\s+set|final\s+basis)\b", re.I), 80, "ifc_conformed"),
    (re.compile(r"\b(specification|spec|division\s*\d+|basis\s+of\s+design|bod|geotech|report)\b", re.I), 70, "specification"),
    (re.compile(r"\b(drawing|sheet|plan|schedule|model|dxf|ifc)\b", re.I), 60, "drawing_model"),
    (re.compile(r"\b(email|mail|correspondence|memo|note|comment|review)\b", re.I), 55, "correspondence"),
    (re.compile(r"\b(draft|preliminary|concept|sd\b|dd\b|30%|50%|60%|old|archive|bak)\b", re.I), 30, "draft_prelim"),
    (re.compile(r"\b(superseded|obsolete|void|replaced|deprecated|do\s+not\s+use)\b", re.I), 5, "explicit_superseded"),
]

REV_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"(?:rev(?:ision)?|r)[._\-\s]*(\d+(?:\.\d+)?)", re.I),
    re.compile(r"(?:addendum|add)[._\-\s]*(\d+)", re.I),
    re.compile(r"(?:v|ver(?:sion)?)[._\-\s]*(\d+(?:\.\d+)?)", re.I),
]

DATE_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\b(20\d{2})[-/_.](\d{1,2})[-/_.](\d{1,2})\b"),
    re.compile(r"\b(\d{1,2})/(\d{1,2})/(20\d{2})\b"),
]

SUPERSEDED_TEXT_RE = re.compile(
    r"\b(superseded\s+by|replaced\s+by|void\s*[-:]\s*see|obsolete|do\s+not\s+use\s+for\s+construction)\b",
    re.I,
)

STEM_STRIP_RE = re.compile(
    r"(?:[_\-\s]+(?:rev(?:ision)?|ver(?:sion)?|v|r|addendum|add|draft|final|superseded|old|copy|20\d{2}[-_.]?\d{2}[-_.]?\d{2})\s*\d*(?:\.\d+)?)+$",
    re.I,
)

SUPPORTED_EXTENSIONS = {
    ".pdf", ".xlsx", ".xlsm", ".xls", ".csv", ".tsv",
    ".dxf", ".ifc", ".json", ".yaml", ".yml", ".xml",
    ".md", ".txt", ".py", ".docx", ".html", ".htm", ".eml",
}


@dataclasses.dataclass
class DocumentRecord:
    rel_path: str
    abs_path: str
    ext: str
    size_bytes: int
    sha256: str
    family_key: str
    doc_category: str
    authority_rank: int
    revision_num: float | None
    detected_date: str | None
    status: str  # "ACTIVE" | "SUPERSEDED" | "SUPPORTING"
    superseded_by: str | None = None
    supersession_reason: str | None = None
    summary: dict[str, Any] = dataclasses.field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclasses.dataclass
class CorpusManifest:
    root_dir: str
    generated_at: str
    total_files: int
    active_files: list[DocumentRecord]
    superseded_files: list[DocumentRecord]
    warnings: list[str] = dataclasses.field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "root_dir": self.root_dir,
            "generated_at": self.generated_at,
            "total_files": self.total_files,
            "active_count": len(self.active_files),
            "superseded_count": len(self.superseded_files),
            "active_files": [d.to_dict() for d in self.active_files],
            "superseded_files": [d.to_dict() for d in self.superseded_files],
            "warnings": self.warnings,
        }

    def to_prompt_summary(self, max_files: int = 80) -> str:
        lines = [
            f"## Deterministic Corpus Manifest ({self.total_files} files: "
            f"{len(self.active_files)} ACTIVE, {len(self.superseded_files)} SUPERSEDED)"
        ]
        if self.superseded_files:
            lines.append("\n### QUARANTINED / SUPERSEDED FILES (DO NOT USE FOR DESIGN VALUES)")
            for d in self.superseded_files[:30]:
                reason = d.supersession_reason or "superseded"
                by = f" -> superseded by `{d.superseded_by}`" if d.superseded_by else ""
                lines.append(f"- [SUPERSEDED] `{d.rel_path}` ({reason}{by})")
        lines.append("\n### ACTIVE AUTHORITATIVE FILES (Ordered by Authority Rank)")
        sorted_active = sorted(
            self.active_files,
            key=lambda x: (-x.authority_rank, -(x.revision_num or -1.0), x.rel_path),
        )
        for d in sorted_active[:max_files]:
            meta_parts = [d.doc_category, f"rank={d.authority_rank}"]
            if d.revision_num is not None:
                meta_parts.append(f"rev={d.revision_num:g}")
            if d.detected_date:
                meta_parts.append(f"date={d.detected_date}")
            if d.summary.get("brief"):
                meta_parts.append(str(d.summary["brief"])[:140])
            lines.append(f"- `{d.rel_path}` ({', '.join(meta_parts)})")
        if self.warnings:
            lines.append("\n### PREPROCESSING WARNINGS")
            for w in self.warnings[:20]:
                lines.append(f"- {w}")
        return "\n".join(lines)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def _parse_revision(text: str) -> float | None:
    best: float | None = None
    for pat in REV_PATTERNS:
        for m in pat.finditer(text):
            try:
                val = float(m.group(1))
                if best is None or val > best:
                    best = val
            except ValueError:
                pass
    return best


def _parse_date(text: str) -> str | None:
    best: datetime.date | None = None
    for pat in DATE_PATTERNS:
        for m in pat.finditer(text):
            g = m.groups()
            try:
                if len(g[0]) == 4:
                    y, mo, da = int(g[0]), int(g[1]), int(g[2])
                else:
                    mo, da, y = int(g[0]), int(g[1]), int(g[2])
                dt = datetime.date(y, mo, da)
                if 2000 <= dt.year <= 2035 and (best is None or dt > best):
                    best = dt
            except ValueError:
                continue
    return best.isoformat() if best else None


def _classify_authority(rel_path: str, snippet: str) -> tuple[int, str]:
    combined = f"{rel_path}\n{snippet[:1500]}"
    # Explicit superseded stamp in path or first page overrides everything
    if re.search(r"\b(superseded|obsolete|deprecated|void)\b", rel_path, re.I):
        return 5, "explicit_superseded"
    if SUPERSEDED_TEXT_RE.search(snippet[:2000]):
        return 5, "explicit_superseded"
    best_rank = 50
    best_cat = "general"
    for pat, rank, cat in AUTHORITY_RULES:
        if pat.search(combined):
            if cat == "draft_prelim" and best_rank >= 60:
                continue
            if rank > best_rank or best_cat == "general":
                best_rank = rank
                best_cat = cat
    return best_rank, best_cat


def _family_key(rel_path: str) -> str:
    p = Path(rel_path)
    stem = STEM_STRIP_RE.sub("", p.stem).strip(" _-.").lower()
    stem = re.sub(r"\s+", "_", stem)
    return f"{p.parent.as_posix().lower()}/{stem or p.stem.lower()}{p.suffix.lower()}"


def _inspect_file(path: Path) -> tuple[str, dict[str, Any]]:
    ext = path.suffix.lower()
    info: dict[str, Any] = {}
    snippet = ""
    try:
        if ext == ".pdf":
            import fitz  # PyMuPDF

            with fitz.open(str(path)) as doc:
                info["pages"] = len(doc)
                texts = []
                for idx in range(min(3, len(doc))):
                    texts.append(doc[idx].get_text("text")[:1200])
                snippet = "\n".join(texts)
                info["brief"] = f"{len(doc)} pages"
        elif ext in (".xlsx", ".xlsm"):
            import openpyxl

            wb = openpyxl.load_workbook(str(path), read_only=True, data_only=True)
            sheets = list(wb.sheetnames)
            info["sheets"] = sheets
            sample_cells: list[str] = []
            for sname in sheets[:3]:
                ws = wb[sname]
                for r_idx, row in enumerate(ws.iter_rows(values_only=True)):
                    if r_idx >= 8:
                        break
                    vals = [str(v) for v in row if v is not None][:8]
                    if vals:
                        sample_cells.append(" | ".join(vals))
            wb.close()
            snippet = "\n".join(sample_cells)
            info["brief"] = f"{len(sheets)} sheets: {', '.join(sheets[:5])}"
        elif ext == ".dxf":
            import ezdxf

            doc = ezdxf.readfile(str(path))
            msp = doc.modelspace()
            layers = sorted({e.dxf.layer for e in msp if hasattr(e.dxf, "layer")})
            insunits = doc.header.get("$INSUNITS", 0)
            entity_count = len(msp)
            info["layers"] = layers[:30]
            info["entity_count"] = entity_count
            info["insunits"] = insunits
            texts = []
            for e in msp:
                if e.dxftype() in ("TEXT", "MTEXT") and len(texts) < 40:
                    try:
                        texts.append(e.dxf.text if e.dxftype() == "TEXT" else e.text)
                    except Exception:
                        pass
            snippet = "\n".join(texts)
            info["brief"] = f"{entity_count} entities, {len(layers)} layers, insunits={insunits}"
        elif ext == ".ifc":
            try:
                import ifcopenshell

                ifc = ifcopenshell.open(str(path))
                schema = ifc.schema
                n_prod = len(ifc.by_type("IfcProduct"))
                info["schema"] = schema
                info["products"] = n_prod
                info["brief"] = f"IFC {schema}, {n_prod} products"
                snippet = f"IFC {schema} products={n_prod}"
            except ImportError:
                raw = path.read_text(encoding="utf-8", errors="replace")[:3000]
                snippet = raw
                info["brief"] = "IFC text header scanned (ifcopenshell unavailable)"
        elif ext in (".csv", ".tsv", ".json", ".yaml", ".yml", ".md", ".txt", ".py", ".xml", ".html", ".htm", ".eml"):
            raw = path.read_text(encoding="utf-8", errors="replace")
            snippet = raw[:3000]
            n_lines = raw.count("\n") + 1
            info["lines"] = n_lines
            info["brief"] = f"{n_lines} lines"
    except Exception as exc:
        info["inspect_error"] = f"{type(exc).__name__}: {exc}"
    return snippet, info


def build_corpus_manifest(root_dir: str | Path, ignore_dirs: set[str] | None = None) -> CorpusManifest:
    """Deterministically scan a directory, resolve revision precedence, and quarantine superseded files."""
    root = Path(root_dir).resolve()
    skip = ignore_dirs or {".git", "__pycache__", ".venv", "node_modules", ".ple_state", "output", "submission"}
    records: list[DocumentRecord] = []
    warnings: list[str] = []

    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in skip and not d.startswith("."))
        for fname in sorted(filenames):
            fpath = Path(dirpath) / fname
            ext = fpath.suffix.lower()
            if ext not in SUPPORTED_EXTENSIONS:
                continue
            rel = fpath.relative_to(root).as_posix()
            try:
                size = fpath.stat().st_size
                digest = _sha256_file(fpath)
            except OSError as exc:
                warnings.append(f"Unreadable file {rel}: {exc}")
                continue
            snippet, info = _inspect_file(fpath)
            if "inspect_error" in info:
                warnings.append(f"Parser warning on {rel}: {info['inspect_error']}")
            rank, cat = _classify_authority(rel, snippet)
            rev = _parse_revision(rel)
            if rev is None:
                rev = _parse_revision(snippet[:1000])
            dt = _parse_date(rel) or _parse_date(snippet[:1500])
            status = "SUPERSEDED" if cat == "explicit_superseded" else "ACTIVE"
            reason = "explicit superseded/obsolete marker" if status == "SUPERSEDED" else None
            records.append(
                DocumentRecord(
                    rel_path=rel,
                    abs_path=str(fpath),
                    ext=ext,
                    size_bytes=size,
                    sha256=digest,
                    family_key=_family_key(rel),
                    doc_category=cat,
                    authority_rank=rank,
                    revision_num=rev,
                    detected_date=dt,
                    status=status,
                    supersession_reason=reason,
                    summary=info,
                )
            )

    # Partial-order precedence lattice within each document family
    families: dict[str, list[DocumentRecord]] = {}
    for rec in records:
        families.setdefault(rec.family_key, []).append(rec)

    for fam_key, members in families.items():
        if len(members) < 2:
            continue
        # Sort highest precedence first: authority_rank, revision_num, detected_date
        ranked = sorted(
            members,
            key=lambda r: (
                r.status != "SUPERSEDED",
                r.authority_rank,
                r.revision_num if r.revision_num is not None else -1.0,
                r.detected_date or "",
            ),
            reverse=True,
        )
        winner = ranked[0]
        for loser in ranked[1:]:
            if loser.status == "SUPERSEDED":
                loser.superseded_by = winner.rel_path
                continue
            # Only supersede if winner strictly dominates on revision, date, or authority
            strictly_newer_rev = (
                winner.revision_num is not None
                and (loser.revision_num is None or winner.revision_num > loser.revision_num)
            )
            strictly_newer_date = (
                winner.detected_date is not None
                and loser.detected_date is not None
                and winner.detected_date > loser.detected_date
            )
            strictly_higher_auth = winner.authority_rank >= loser.authority_rank + 20
            if strictly_newer_rev or strictly_newer_date or strictly_higher_auth:
                loser.status = "SUPERSEDED"
                loser.superseded_by = winner.rel_path
                reasons = []
                if strictly_newer_rev:
                    reasons.append(f"rev {loser.revision_num} < {winner.revision_num}")
                if strictly_newer_date:
                    reasons.append(f"date {loser.detected_date} < {winner.detected_date}")
                if strictly_higher_auth:
                    reasons.append(f"rank {loser.authority_rank} < {winner.authority_rank}")
                loser.supersession_reason = "; ".join(reasons)

    active = [r for r in records if r.status != "SUPERSEDED"]
    superseded = [r for r in records if r.status == "SUPERSEDED"]
    return CorpusManifest(
        root_dir=str(root),
        generated_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        total_files=len(records),
        active_files=active,
        superseded_files=superseded,
        warnings=warnings,
    )


def save_manifest(manifest: CorpusManifest, out_path: str | Path) -> Path:
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(manifest.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
    return p
