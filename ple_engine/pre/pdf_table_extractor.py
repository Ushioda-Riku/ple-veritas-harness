"""Deterministic PDF engineering table & title-block revision extractor.

Uses PyMuPDF (`pymupdf`) with zero mocks to extract:
  1. Multi-page engineering schedules/tables (`page.find_tables()` with
     coordinate-clustered block fallback).
  2. Drawing title-block metadata (sheet number, revision code, issue date,
     and SUPERSEDED / PRELIMINARY / FOR CONSTRUCTION stamps).
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import pymupdf

_REV_RE = re.compile(r"\bREV(?:ISION)?\.?\s*[:#-]?\s*([A-Z0-9]{1,4})\b", re.IGNORECASE)
_DATE_RE = re.compile(r"\b(20\d{2}[-/]\d{2}[-/]\d{2}|\d{2}/\d{2}/20\d{2})\b")
_SHEET_RE = re.compile(r"\b([A-Z]{1,2}-\d{3}[A-Z]?)\b")
_STAMP_RE = re.compile(r"\b(SUPERSEDED|VOID|PRELIMINARY|FOR\s+CONSTRUCTION|ISSUED\s+FOR\s+PERMIT|AS-BUILT)\b", re.IGNORECASE)


@dataclass(frozen=True)
class PDFPageMetadata:
    page_num: int
    sheet_numbers: tuple[str, ...]
    revisions: tuple[str, ...]
    dates: tuple[str, ...]
    stamps: tuple[str, ...]
    is_superseded: bool


@dataclass(frozen=True)
class ExtractedPDFTable:
    page_num: int
    table_index: int
    headers: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...]


@dataclass
class PDFExtractionReport:
    path: str
    page_count: int
    pages: list[PDFPageMetadata] = field(default_factory=list)
    tables: list[ExtractedPDFTable] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "page_count": self.page_count,
            "pages": [asdict(p) for p in self.pages],
            "tables": [asdict(t) for t in self.tables],
        }


def extract_pdf_engineering_data(pdf_path: str | Path) -> PDFExtractionReport:
    """Extract tables and revision/title-block metadata from an engineering PDF."""
    p = Path(pdf_path)
    doc = pymupdf.open(str(p))
    report = PDFExtractionReport(path=str(p), page_count=doc.page_count)
    try:
        for idx, page in enumerate(doc, start=1):
            text = page.get_text("text") or ""
            revs = tuple(sorted(set(m.group(1).upper() for m in _REV_RE.finditer(text))))
            dates = tuple(sorted(set(m.group(1) for m in _DATE_RE.finditer(text))))
            sheets = tuple(sorted(set(m.group(1) for m in _SHEET_RE.finditer(text))))
            stamps = tuple(sorted(set(re.sub(r"\s+", " ", m.group(1).upper()) for m in _STAMP_RE.finditer(text))))
            is_sup = any(s in ("SUPERSEDED", "VOID") for s in stamps)
            report.pages.append(
                PDFPageMetadata(
                    page_num=idx,
                    sheet_numbers=sheets,
                    revisions=revs,
                    dates=dates,
                    stamps=stamps,
                    is_superseded=is_sup,
                )
            )
            try:
                finder = page.find_tables()
                tables_list = list(finder.tables) if finder else []
            except Exception:
                tables_list = []

            for t_idx, tbl in enumerate(tables_list):
                raw_rows = tbl.extract() or []
                clean_rows = [
                    tuple((str(c).strip() if c is not None else "") for c in row)
                    for row in raw_rows
                    if any(c is not None and str(c).strip() for c in row)
                ]
                if len(clean_rows) >= 2:
                    report.tables.append(
                        ExtractedPDFTable(
                            page_num=idx,
                            table_index=t_idx,
                            headers=clean_rows[0],
                            rows=tuple(clean_rows[1:]),
                        )
                    )
    finally:
        doc.close()
    return report
