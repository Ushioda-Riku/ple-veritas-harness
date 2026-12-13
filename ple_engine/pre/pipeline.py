"""ple_engine/pre/pipeline.py — Unified Layer 1 deterministic pre-processing pipeline."""
from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any

from ple_engine.pre.deliverables import parse_deliverable_spec
from ple_engine.pre.dim_ssa import trap_cross_corpus_dim_conflicts
from ple_engine.pre.manifest import build_corpus_manifest
from ple_engine.pre.stage0_audit import Stage0BaselineSnapshot


def _to_plain(obj: Any) -> Any:
    if hasattr(obj, "model_dump"):
        return _to_plain(obj.model_dump(mode="json"))
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: _to_plain(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
    if isinstance(obj, dict):
        return {str(k): _to_plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_to_plain(v) for v in obj]
    if isinstance(obj, Path):
        return obj.as_posix()
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, datetime):
        return obj.isoformat()
    return obj


def _collect_dim_observations(manifest_dict: dict[str, Any]) -> list[tuple[str, str, str]]:
    obs: list[tuple[str, str, str]] = []
    for atom in manifest_dict.get("atoms", manifest_dict.get("entries", [])):
        if not isinstance(atom, dict):
            continue
        status = str(atom.get("status", "ACTIVE")).upper()
        if status == "SUPERSEDED":
            continue

        target = atom.get("target_key") or atom.get("doc_id") or atom.get("path") or "corpus"
        slot = atom.get("attribute_slot") or "default"
        prov = atom.get("provenance") or {}
        loc = prov.get("locator") or prov.get("file_path") or atom.get("path") or "unknown"

        payload = atom.get("payload") or {}
        constraint = payload.get("constraint") if isinstance(payload, dict) else None
        if isinstance(constraint, dict) and constraint.get("raw_unit"):
            obs.append((f"{target}.{slot}", str(loc), str(constraint["raw_unit"])))
        for item in atom.get("unit_observations", []):
            if isinstance(item, (list, tuple)) and len(item) == 3:
                obs.append((str(item[0]), str(item[1]), str(item[2])))
            elif isinstance(item, dict) and item.get("unit"):
                key = f"{item.get('key', target)}.{item.get('slot', slot)}"
                obs.append((key, str(item.get("locator", loc)), str(item["unit"])))
    return obs


@dataclass(slots=True)
class PrePipelineBundle:
    workspace_root: str
    generated_at: str
    manifest: dict[str, Any]
    deliverable_spec: dict[str, Any]
    stage0_snapshot: Stage0BaselineSnapshot
    dim_traps: list[str] = field(default_factory=list)
    quarantined_ids: list[str] = field(default_factory=list)
    blocking_conflicts: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "workspace_root": self.workspace_root,
            "generated_at": self.generated_at,
            "manifest": self.manifest,
            "deliverable_spec": self.deliverable_spec,
            "stage0_snapshot": _to_plain(self.stage0_snapshot),
            "dim_traps": self.dim_traps,
            "quarantined_ids": self.quarantined_ids,
            "blocking_conflicts": self.blocking_conflicts,
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)

    def to_prompt_block(self) -> str:
        lines: list[str] = [
            "=== LAYER 1 DETERMINISTIC PRE-PROCESSING CONTEXT ===",
            f"Workspace: {self.workspace_root} | Stage-0 Baseline Files: {len(self.stage0_snapshot.files)}",
        ]

        deliverables = self.deliverable_spec.get("deliverables", self.deliverable_spec.get("requirements", []))
        lines.append(f"\n[REQUIRED DELIVERABLES ({len(deliverables)})]")
        for d in deliverables:
            extras: list[str] = []
            if d.get("required_keys"):
                extras.append(f"keys={d['required_keys']}")
            if d.get("required_columns"):
                extras.append(f"cols={d['required_columns']}")
            if d.get("required_sheets"):
                extras.append(f"sheets={d['required_sheets']}")
            if d.get("expected_units"):
                extras.append(f"units={d['expected_units']}")
            suffix = f" | {', '.join(extras)}" if extras else ""
            ext_str = str(d.get("ext", "")).lstrip(".")
            lines.append(f"- [{d.get('mode', 'CREATE')}] {d['path']} (.{ext_str}){suffix}")

        metrics = self.deliverable_spec.get("metrics", [])
        if metrics:
            lines.append(f"\n[NAMED METRICS & UNITS ({len(metrics)})]")
            for m in metrics:
                lines.append(f"- {m['name']} ({m['unit']})")

        if self.quarantined_ids:
            lines.append(f"\n[QUARANTINED / SUPERSEDED — DO NOT CITE OR USE ({len(self.quarantined_ids)})]")
            for qid in self.quarantined_ids:
                lines.append(f"- {qid}")

        if self.blocking_conflicts:
            lines.append(f"\n[REVISION CONFLICTS — REQUIRES EXPLICIT RESOLUTION ({len(self.blocking_conflicts)})]")
            for c in self.blocking_conflicts:
                lines.append(f"- {c}")

        if self.dim_traps:
            lines.append(f"\n[CROSS-CORPUS DIMENSIONAL / UNIT TRAPS ({len(self.dim_traps)})]")
            for trap in self.dim_traps:
                lines.append(f"- {trap}")

        lines.append("=== END LAYER 1 CONTEXT ===")
        return "\n".join(lines)


def run_pre_pipeline(
    workspace: Path,
    prompt: str,
    out_dir: Path | None = None,
) -> PrePipelineBundle:
    """Executes Stage-0 snapshot, corpus manifest, deliverable spec, and dim conflict trapping."""
    ws = workspace.resolve()
    snapshot = Stage0BaselineSnapshot.capture(ws)
    manifest_raw = build_corpus_manifest(ws)
    manifest_dict = _to_plain(manifest_raw)
    spec_dict = _to_plain(parse_deliverable_spec(prompt))
    if isinstance(spec_dict, dict) and "deliverables" not in spec_dict:
        spec_dict["deliverables"] = list(spec_dict.get("requirements", []))

    quarantined: list[str] = []
    conflicts: list[str] = []
    for atom in manifest_dict.get("atoms", manifest_dict.get("entries", [])):
        if not isinstance(atom, dict):
            continue
        status = str(atom.get("status", "")).upper()
        aid = str(atom.get("atom_id") or atom.get("path") or atom.get("doc_id") or "unknown")
        if status == "SUPERSEDED":
            sup_by = atom.get("superseded_by") or []
            quarantined.append(f"{aid} (superseded_by={sup_by})" if sup_by else aid)
        elif status in ("UNRESOLVED_CONFLICT", "CONFLICT_HOLD"):
            conflicts.append(f"{status}:{aid}")

    dim_traps = trap_cross_corpus_dim_conflicts(_collect_dim_observations(manifest_dict))

    bundle = PrePipelineBundle(
        workspace_root=ws.as_posix(),
        generated_at=datetime.now(timezone.utc).isoformat(),
        manifest=manifest_dict,
        deliverable_spec=spec_dict,
        stage0_snapshot=snapshot,
        dim_traps=sorted(set(dim_traps)),
        quarantined_ids=sorted(set(quarantined)),
        blocking_conflicts=sorted(set(conflicts)),
    )

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        snapshot.save(out_dir / "stage0_baseline.json")
        (out_dir / "pre_bundle.json").write_text(bundle.to_json(), encoding="utf-8")

    return bundle
