"""ple_engine/pre/table_headers.py — Zero-dependency multi-row header & unit inheritance."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

_NUM_RE = re.compile(r"^[+-]?(?:\d+(?:,\d{3})*(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?$")
_UNIT_IN_HDR_RE = re.compile(
    r"(?:\(|\[|,\s*|\bin\s+)(kips?|ksi|klf|ksf|plf|psf|lbf|lb|kN|MN|N|MPa|GPa|kPa|Pa|"
    r"psig|psia|psid|psi|barg|bar|inwg|Δ°F|Δ°C|°F|°C|K|mm|cm|m²|m³|m|ft|in|kg|kW|W|CFM|GPM|%)\s*(?:\)|\])?$",
    re.IGNORECASE,
)
_INLINE_NUM_UNIT_RE = re.compile(
    r"^(?P<num>[+-]?\d+(?:\.\d+)?)\s*(?P<unit>kips?|ksi|kN|MPa|kPa|Pa|psig|psia|psi|mm|cm|m|ft|in|kg|lb|°F|°C|K|%)$",
    re.IGNORECASE,
)


@dataclass(slots=True)
class BoundCell:
    row: int
    col: int
    column_path: str
    raw_text: str
    numeric_value: float | None
    effective_unit: str | None
    flags: list[str] = field(default_factory=list)


def _is_data_row(row: list[str]) -> bool:
    non_empty = [c.strip() for c in row if c and c.strip()]
    if not non_empty:
        return False
    num_hits = sum(1 for c in non_empty if _NUM_RE.match(c) or _INLINE_NUM_UNIT_RE.match(c))
    tail = non_empty[1:] if len(non_empty) > 1 else non_empty
    tail_hits = sum(1 for c in tail if _NUM_RE.match(c) or _INLINE_NUM_UNIT_RE.match(c))
    return (tail_hits / len(tail)) >= 0.5 or (num_hits / len(non_empty)) >= 0.6


def bind_table_headers_and_units(grid: list[list[str]]) -> tuple[list[tuple[str, str | None]], list[BoundCell]]:
    """Infers header/data split r*, propagates merged header hierarchy + unit-in-header to every data cell."""
    if not grid:
        return [], []
    ncols = max(len(r) for r in grid)
    norm = [[(r[c].strip() if c < len(r) and r[c] is not None else "") for c in range(ncols)] for r in grid]

    r_star = next((i for i, row in enumerate(norm) if i > 0 and _is_data_row(row)), 1)
    header_rows = norm[:r_star]

    col_specs: list[tuple[str, str | None]] = []
    for c in range(ncols):
        parts: list[str] = []
        inherited_unit: str | None = None
        for r in range(len(header_rows)):
            cell = header_rows[r][c]
            if not cell:
                continue
            m_u = _UNIT_IN_HDR_RE.search(cell)
            if m_u:
                inherited_unit = m_u.group(1)
                cell = cell[: m_u.start()].strip(" -:,;/")
            if cell and (not parts or parts[-1].lower() != cell.lower()):
                parts.append(cell)
        col_specs.append((" :: ".join(parts) if parts else f"col_{c}", inherited_unit))

    bound: list[BoundCell] = []
    for r in range(r_star, len(norm)):
        for c in range(ncols):
            txt = norm[r][c]
            if not txt:
                continue
            col_path, hdr_unit = col_specs[c]
            flags: list[str] = []
            num_val: float | None = None
            eff_unit = hdr_unit

            m_inline = _INLINE_NUM_UNIT_RE.match(txt)
            if m_inline:
                num_val = float(m_inline.group("num"))
                inline_u = m_inline.group("unit")
                if hdr_unit and hdr_unit.lower() != inline_u.lower():
                    flags.append(f"CELL_UNIT_OVERRIDE:{hdr_unit}->{inline_u}")
                eff_unit = inline_u
            elif _NUM_RE.match(txt):
                num_val = float(txt.replace(",", ""))

            bound.append(BoundCell(r, c, col_path, txt, num_val, eff_unit, flags))
    return col_specs, bound
