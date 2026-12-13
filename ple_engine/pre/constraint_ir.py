"""Compiled Constraint IR (<350 tokens) via Horn-Clause Lattice Collapse.

Replaces verbose prose manifests with a minimal maximal-antichain normal form:
- Physically omits SUPERSEDED atoms (emits only `DROP:<n>` — zero dead tokens)
- Assigns 2-char document handles (`D1..Dk`) strictly to surviving cited files
- Tightens redundant bounds (`>=` takes max, `<=` takes min)
- Enforces a hard token budget with deterministic priority packing + `#SPILL` pointer
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


def estimate_ir_tokens(text: str) -> int:
    if not text:
        return 0
    return int(math.ceil(len(text.encode("utf-8")) / 3.5))


@dataclass(frozen=True)
class CompiledIR:
    text: str
    estimated_tokens: int
    dropped_superseded: int
    spilled_count: int
    doc_aliases: dict[str, str] = field(default_factory=dict)
    spill_path: str | None = None


def compile_constraint_ir(
    bundle_dict: Any,
    *,
    max_tokens: int = 350,
    spill_dir: Path | None = None,
) -> CompiledIR:
    """Compile a PrePipelineBundle (or dict) into a fixed-budget line-oriented Constraint IR."""
    if hasattr(bundle_dict, "to_dict"):
        bundle_dict = bundle_dict.to_dict()
    manifest = bundle_dict.get("manifest") or {}
    spec = bundle_dict.get("deliverable_spec") or {}
    atoms = manifest.get("atoms", manifest.get("entries", []))

    dropped_superseded = 0
    active_atoms: list[dict[str, Any]] = []
    for atom in atoms:
        if not isinstance(atom, dict):
            continue
        status = str(atom.get("status", "ACTIVE")).upper()
        if status == "SUPERSEDED":
            dropped_superseded += 1
            continue
        active_atoms.append(atom)

    # Also count any quarantined_ids listed directly on the bundle
    dropped_superseded = max(dropped_superseded, len(bundle_dict.get("quarantined_ids") or []))

    # Assign 2-char doc aliases strictly to files cited by active clauses
    doc_aliases: dict[str, str] = {}

    def _alias(doc_name: str) -> str:
        clean = Path(str(doc_name or "corpus")).name
        if clean not in doc_aliases:
            doc_aliases[clean] = f"D{len(doc_aliases) + 1}"
        return doc_aliases[clean]

    # Deliverable lines
    deliv_lines: list[str] = []
    deliverables = spec.get("deliverables", spec.get("requirements", []))
    for d in deliverables:
        if not isinstance(d, dict) or not d.get("path"):
            continue
        extras: list[str] = []
        if d.get("required_keys"):
            extras.append("keys:" + ",".join(str(x) for x in d["required_keys"]))
        if d.get("required_columns"):
            extras.append("cols:" + ",".join(str(x) for x in d["required_columns"]))
        if d.get("required_sheets"):
            extras.append("sheets:" + ",".join(str(x) for x in d["required_sheets"]))
        suffix = f" [{'|'.join(extras)}]" if extras else ""
        deliv_lines.append(f"DELIV {d['path']}{suffix}")

    # Trap lines (dim traps + revision conflicts)
    trap_lines: list[str] = []
    for conflict in bundle_dict.get("blocking_conflicts") or []:
        trap_lines.append(f"TRAP CONFLICT {conflict}")
    for dim_trap in bundle_dict.get("dim_traps") or []:
        trap_lines.append(f"TRAP DIM {dim_trap}")

    # Extract & bound-tighten HARD / OBJ / SOFT clauses
    tight_bounds: dict[tuple[str, str, str], tuple[float, str, str]] = {}
    raw_hard: list[str] = []
    obj_lines: list[str] = []
    soft_lines: list[str] = []

    for atom in active_atoms:
        target = str(atom.get("target_key") or atom.get("doc_id") or Path(str(atom.get("path", "corpus"))).stem)
        slot = str(atom.get("attribute_slot") or "val")
        key_slot = f"{target}.{slot}"
        prov = atom.get("provenance") or {}
        src_file = prov.get("file_path") or atom.get("path") or atom.get("doc_id") or "corpus"
        loc = str(prov.get("locator") or "")
        payload = atom.get("payload") or {}
        c = payload.get("constraint") if isinstance(payload, dict) else None
        if not isinstance(c, dict):
            continue
        op = str(c.get("op") or c.get("operator") or "").strip()
        val = c.get("si_value", c.get("value"))
        unit = str(c.get("si_unit") or c.get("raw_unit") or "")
        kind = str(c.get("kind") or c.get("classification") or "HARD").upper()
        handle = _alias(src_file)
        loc_tag = f"@{handle}:{loc}" if loc else f"@{handle}"

        if kind == "OBJ":
            sense = str(c.get("sense") or "MIN").upper()
            obj_lines.append(f"OBJ {sense} {key_slot} {loc_tag}")
            continue

        if op in (">=", "<=") and isinstance(val, (int, float)) and math.isfinite(float(val)):
            fval = float(val)
            bkey = (kind, key_slot, op)
            if bkey not in tight_bounds:
                tight_bounds[bkey] = (fval, unit, loc_tag)
            else:
                prev_v, prev_u, prev_loc = tight_bounds[bkey]
                if (op == ">=" and fval > prev_v) or (op == "<=" and fval < prev_v):
                    tight_bounds[bkey] = (fval, unit or prev_u, loc_tag)
        else:
            line = f"{kind} {key_slot} {op} {val}{unit} {loc_tag}".strip()
            if kind == "SOFT":
                soft_lines.append(line)
            else:
                raw_hard.append(line)

    hard_lines: list[str] = []
    for (kind, key_slot, op), (val, unit, loc_tag) in sorted(tight_bounds.items()):
        line = f"{kind} {key_slot} {op} {val:g}{unit} {loc_tag}"
        if kind == "SOFT":
            soft_lines.append(line)
        else:
            hard_lines.append(line)
    hard_lines.extend(sorted(set(raw_hard)))
    obj_lines = sorted(set(obj_lines))
    soft_lines = sorted(set(soft_lines))

    docs_str = " ".join(f"{h}={name}" for name, h in doc_aliases.items())
    header = f"#IR v2 | DROP:{dropped_superseded}" + (f" | DOCS: {docs_str}" if docs_str else "")

    # Priority pack within strict token cap
    ordered_sections = deliv_lines + trap_lines + hard_lines + obj_lines + soft_lines
    lines = [header]
    spilled: list[str] = []
    reserve_spill = 14  # room for "#SPILL:<n> -> constraints_full.json"

    for line in ordered_sections:
        cand = "\n".join(lines + [line])
        if estimate_ir_tokens(cand) + reserve_spill <= max_tokens:
            lines.append(line)
        else:
            spilled.append(line)

    spill_path_str: str | None = None
    if spilled:
        if spill_dir is not None:
            spill_dir.mkdir(parents=True, exist_ok=True)
            sp = spill_dir / "constraints_full.json"
            sp.write_text(
                json.dumps({"header": header, "included": lines[1:], "spilled": spilled}, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            spill_path_str = sp.as_posix()
        lines.append(f"#SPILL:{len(spilled)} -> constraints_full.json")

    final_text = "\n".join(lines)
    return CompiledIR(
        text=final_text,
        estimated_tokens=estimate_ir_tokens(final_text),
        dropped_superseded=dropped_superseded,
        spilled_count=len(spilled),
        doc_aliases=doc_aliases,
        spill_path=spill_path_str,
    )
