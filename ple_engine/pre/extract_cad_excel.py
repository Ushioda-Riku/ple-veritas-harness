"""Iteration 2 Deterministic Extractors: Excel Dual-Open (Formulas + Merged Cells) & DXF Block Expansion."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import ezdxf
import openpyxl

_EXCEL_ERRORS = frozenset({"#REF!", "#DIV/0!", "#VALUE!", "#NAME?", "#N/A", "#NUM!", "#NULL!"})

_INSUNITS_TO_METERS: dict[int, float] = {
    1: 0.0254,     # Inches
    2: 0.3048,     # Feet
    3: 1609.344,   # Miles
    4: 0.001,      # Millimeters
    5: 0.01,       # Centimeters
    6: 1.0,        # Meters
    7: 1000.0,     # Kilometers
    14: 0.1,       # Decimeters
}


@dataclass(slots=True)
class ExcelCellRecord:
    sheet: str
    coord: str
    row: int
    col: int
    value: Any
    formula: str | None
    number_format: str
    is_merge_origin: bool
    merge_origin_coord: str | None
    flags: list[str] = field(default_factory=list)


def extract_excel_cells(path: str | Path, include_hidden_sheets: bool = False) -> list[ExcelCellRecord]:
    """Dual-open workbook (`data_only=True` & `False`) to catch uncomputed formulas and expand merged cells."""
    p = Path(path)
    wb_val = openpyxl.load_workbook(p, data_only=True, read_only=False)
    wb_frm = openpyxl.load_workbook(p, data_only=False, read_only=False)
    records: list[ExcelCellRecord] = []
    try:
        for name in wb_val.sheetnames:
            ws_v, ws_f = wb_val[name], wb_frm[name]
            if not include_hidden_sheets and ws_v.sheet_state != "visible":
                continue

            merged_map: dict[tuple[int, int], tuple[str, Any, str | None, bool]] = {}
            for rng in ws_v.merged_cells.ranges:
                o_v = ws_v.cell(rng.min_row, rng.min_col)
                o_f = ws_f.cell(rng.min_row, rng.min_col)
                o_frm = o_f.value if isinstance(o_f.value, str) and o_f.value.startswith("=") else None
                for r in range(rng.min_row, rng.max_row + 1):
                    for c in range(rng.min_col, rng.max_col + 1):
                        merged_map[(r, c)] = (
                            o_v.coordinate,
                            o_v.value,
                            o_frm,
                            (r == rng.min_row and c == rng.min_col),
                        )

            for r in range(1, ws_v.max_row + 1):
                for c in range(1, ws_v.max_column + 1):
                    cv, cf = ws_v.cell(r, c), ws_f.cell(r, c)
                    flags: list[str] = []
                    formula = cf.value if isinstance(cf.value, str) and cf.value.startswith("=") else None
                    val = cv.value
                    is_origin, origin_coord = True, None

                    if (r, c) in merged_map:
                        origin_coord, m_val, m_frm, is_origin = merged_map[(r, c)]
                        if not is_origin:
                            val = m_val
                            formula = formula or m_frm
                            flags.append("MERGED_CELL_EXPANDED")

                    if formula is not None and val is None:
                        flags.append("UNCOMPUTED_FORMULA")
                    if isinstance(val, str) and val in _EXCEL_ERRORS:
                        flags.append("FORMULA_ERROR")
                    if val is None and formula is None:
                        continue

                    records.append(
                        ExcelCellRecord(
                            sheet=name,
                            coord=cv.coordinate,
                            row=r,
                            col=c,
                            value=val,
                            formula=formula,
                            number_format=cv.number_format or "General",
                            is_merge_origin=is_origin,
                            merge_origin_coord=origin_coord,
                            flags=flags,
                        )
                    )
    finally:
        wb_val.close()
        wb_frm.close()
    return records


@dataclass(slots=True)
class DxfExtractionResult:
    insunits_code: int
    unit_scale_to_m: float | None
    flags: list[str] = field(default_factory=list)
    texts: list[dict[str, Any]] = field(default_factory=list)
    rev_clouds: list[dict[str, Any]] = field(default_factory=list)


def extract_dxf_deterministic(path: str | Path, max_depth: int = 16) -> DxfExtractionResult:
    """Recursively expand DXF INSERT/MINSERT blocks with cycle guard, $INSUNITS, and layer filtering."""
    doc = ezdxf.readfile(str(path))
    insunits = int(doc.header.get("$INSUNITS", 0))
    scale = _INSUNITS_TO_METERS.get(insunits)
    flags: set[str] = set()
    if scale is None:
        flags.add("UNIT_AMBIGUOUS")

    active_layers = {
        lyr.dxf.name
        for lyr in doc.layers
        if not lyr.is_off() and not lyr.is_frozen() and lyr.dxf.name.upper() != "DEFPOINTS"
    }

    texts: list[dict[str, Any]] = []
    rev_clouds: list[dict[str, Any]] = []
    mult = scale if scale is not None else 1.0

    def walk(ent: Any, parent_layer: str, block_stack: frozenset[str], depth: int) -> None:
        if depth > max_depth:
            flags.add("MAX_BLOCK_DEPTH_EXCEEDED")
            return
        raw_layer = ent.dxf.get("layer", "0")
        eff_layer = parent_layer if raw_layer == "0" else raw_layer
        if eff_layer not in active_layers:
            return

        etype = ent.dxftype()
        if etype == "INSERT":
            bname = ent.dxf.name
            for attrib in ent.attribs:
                alayer = eff_layer if attrib.dxf.get("layer", "0") == "0" else attrib.dxf.layer
                if alayer in active_layers:
                    pt = attrib.dxf.insert
                    texts.append({
                        "handle": attrib.dxf.handle,
                        "layer": alayer,
                        "block": bname,
                        "tag": attrib.dxf.tag,
                        "text": attrib.dxf.text,
                        "xy_m": (float(pt.x) * mult, float(pt.y) * mult),
                    })
            if bname in block_stack:
                flags.add("BLOCK_CYCLE_DETECTED")
                return
            if ent.block() is None:
                flags.add("MISSING_XREF")
                return
            next_stack = block_stack | {bname}
            for virt in ent.virtual_entities():
                walk(virt, eff_layer, next_stack, depth + 1)

        elif etype in ("TEXT", "MTEXT"):
            pt = ent.dxf.insert
            txt = ent.plain_text() if etype == "MTEXT" else ent.dxf.text
            texts.append({
                "handle": ent.dxf.handle,
                "layer": eff_layer,
                "block": None,
                "tag": None,
                "text": txt.strip(),
                "xy_m": (float(pt.x) * mult, float(pt.y) * mult),
            })

        elif etype == "LWPOLYLINE" and "CLOUD" in eff_layer.upper():
            pts = [(float(p[0]) * mult, float(p[1]) * mult) for p in ent.get_points("xy")]
            if pts:
                xs, ys = zip(*pts)
                rev_clouds.append({
                    "handle": ent.dxf.handle,
                    "layer": eff_layer,
                    "bbox_m": (min(xs), min(ys), max(xs), max(ys)),
                })

    for entity in doc.modelspace():
        walk(entity, entity.dxf.get("layer", "0"), frozenset(), 0)

    return DxfExtractionResult(
        insunits_code=insunits,
        unit_scale_to_m=scale,
        flags=sorted(flags),
        texts=texts,
        rev_clouds=rev_clouds,
    )
