"""Token-Budgeted Context Compactor & O(1)-Token Sufficient-Statistic Isolated Auditor.

Eliminates context-window overflows under tight inference budgets (e.g., 12,288-token local
servers or long-horizon multi-turn trajectories) by projecting terminal workspace state into
a strict O(1)-token sufficient statistic before auditing.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence


def est_tokens(text: str) -> int:
    """Conservative UTF-8 byte token estimator (ceil(utf8_bytes/2.8) + 16 overhead)."""
    if not text:
        return 0
    return int(math.ceil(len(text.encode("utf-8")) / 2.8)) + 16


def est_messages_tokens(messages: Sequence[Mapping[str, Any]]) -> int:
    total = 0
    for m in messages:
        content = m.get("content")
        if isinstance(content, str):
            total += est_tokens(content)
        elif isinstance(content, list):
            for blk in content:
                total += est_tokens(json.dumps(blk, ensure_ascii=False))
        if m.get("tool_calls"):
            total += est_tokens(json.dumps(m["tool_calls"], ensure_ascii=False))
    return total


@dataclass(frozen=True)
class TokenSlices:
    ctx_limit: int = 12288
    audit_in_cap: int = 2560
    audit_out_cap: int = 768
    gen_reserve: int = 2048
    ceiling_ratio: float = 0.85
    fold_watermark_ratio: float = 0.65

    @property
    def max_prompt_tokens(self) -> int:
        return max(512, int(self.ceiling_ratio * self.ctx_limit) - self.gen_reserve)

    @property
    def fold_trigger_tokens(self) -> int:
        return int(self.fold_watermark_ratio * self.ctx_limit)


@dataclass(frozen=True)
class AuditProjection:
    payload_text: str
    estimated_tokens: int
    used_deterministic_fallback: bool
    dropped_sections: tuple[str, ...] = ()
    blocking_issues: tuple[str, ...] = ()
    wns: float = 0.0
    deterministic_verdict: str = "PASS"

    @property
    def payload(self) -> str:
        return self.payload_text

    @property
    def token_count(self) -> int:
        return self.estimated_tokens


class SufficientStatisticProjector:
    """Projects terminal workspace W_T + spec S into a strict O(1)-token audit digest."""

    def __init__(self, slices: TokenSlices | None = None) -> None:
        self.slices = slices or TokenSlices()

    def project(
        self,
        workspace_dir: Path,
        required_files: Sequence[str],
        *,
        wns: float | None = None,
        tns: float | None = None,
        tight_slacks: Sequence[tuple[str, float]] = (),
        slack_map: Mapping[str, float] | None = None,
        failed_claims: Sequence[str] = (),
        soft_warnings: Sequence[str] = (),
        raw_stdout_tail: str = "",
        raw_stdout: str = "",
        eco_patch_files: Sequence[str] = (),
    ) -> AuditProjection:
        ws = workspace_dir.resolve()
        file_digest: list[dict[str, Any]] = []
        blocking: list[str] = []

        if slack_map:
            sorted_slacks = sorted(slack_map.items(), key=lambda kv: float(kv[1]))
            if wns is None:
                wns = float(sorted_slacks[0][1])
            if tns is None:
                tns = float(sum(v for _, v in sorted_slacks if v < 0.0))
            if not tight_slacks:
                tight_slacks = [(k, float(v)) for k, v in sorted_slacks]
        eff_wns = float(wns) if wns is not None else 0.0
        eff_stdout = raw_stdout_tail or raw_stdout

        if not required_files:
            blocking.append("EMPTY_MANIFEST:required_files")

        for rel in required_files:
            clean = rel
            for pfx in ("/app/", "/workspace/"):
                if clean.startswith(pfx):
                    clean = clean[len(pfx):]
            fp = ws / clean.lstrip("/")
            if not fp.is_file():
                file_digest.append({"path": rel, "exists": False, "bytes": 0})
                blocking.append(f"MISSING_FILE:{rel}")
                continue
            size = fp.stat().st_size
            entry: dict[str, Any] = {"path": rel, "exists": True, "bytes": size}
            if size == 0:
                blocking.append(f"EMPTY_FILE:{rel}")
            if fp.suffix.lower() == ".json" and size <= 16_000:
                try:
                    parsed = json.loads(fp.read_text(encoding="utf-8"))
                    entry["json_preview"] = parsed
                except Exception as exc:
                    entry["json_error"] = str(exc)[:120]
                    blocking.append(f"INVALID_JSON:{rel}")
            file_digest.append(entry)

        det_verdict = "BLOCKED" if blocking else ("FAIL" if (eff_wns < 0.0 or failed_claims) else "PASS")

        doc: dict[str, Any] = {
            "files": file_digest,
            "WNS": round(eff_wns, 6),
            "tns": round(float(tns), 6) if tns is not None else None,
            "tight_slacks": [{"constraint": k, "slack": round(float(v), 6)} for k, v in tight_slacks],
            "failed_claims": list(failed_claims),
            "blocking_issues": blocking,
            "eco_patch_files": list(eco_patch_files),
            "soft_warnings": list(soft_warnings),
            "stdout_tail": eff_stdout if (eff_stdout and len(eff_stdout) <= 800) else "",
        }
        dropped: list[str] = []

        def _render(d: dict[str, Any]) -> tuple[str, int]:
            txt = json.dumps(d, ensure_ascii=False, separators=(",", ":"))
            return txt, est_tokens(txt)

        txt, ntok = _render(doc)
        if ntok > self.slices.audit_in_cap and doc["stdout_tail"]:
            doc.pop("stdout_tail", None)
            dropped.append("raw_stdout")
            txt, ntok = _render(doc)

        if ntok > self.slices.audit_in_cap and doc["soft_warnings"]:
            doc.pop("soft_warnings", None)
            dropped.append("soft_warnings")
            txt, ntok = _render(doc)

        if ntok > self.slices.audit_in_cap:
            doc["tight_slacks"] = [x for x in doc["tight_slacks"] if x["slack"] < 0.05]
            dropped.append("passing_slacks")
            txt, ntok = _render(doc)

        if ntok > self.slices.audit_in_cap:
            for item in doc["files"]:
                if "json_preview" in item:
                    item.pop("json_preview", None)
            dropped.append("json_preview")
            txt, ntok = _render(doc)

        if ntok > self.slices.audit_in_cap:
            minimal = json.dumps(
                {
                    "WNS": round(eff_wns, 6),
                    "verdict": det_verdict,
                    "blocking_issues": blocking[:20],
                    "failed_claims": list(failed_claims)[:10],
                },
                ensure_ascii=False,
                separators=(",", ":"),
            )
            return AuditProjection(
                payload_text=minimal,
                estimated_tokens=est_tokens(minimal),
                used_deterministic_fallback=True,
                dropped_sections=tuple(dropped + ["fallback_bypass"]),
                blocking_issues=tuple(blocking),
                wns=eff_wns,
                deterministic_verdict=det_verdict,
            )

        return AuditProjection(
            payload_text=txt,
            estimated_tokens=ntok,
            used_deterministic_fallback=False,
            dropped_sections=tuple(dropped),
            blocking_issues=tuple(blocking),
            wns=eff_wns,
            deterministic_verdict=det_verdict,
        )


class ContextCompactor:
    """Proactive folding compactor enforcing invariants I1 (0.85 ceiling) and I3 (0.65 watermark)."""

    def __init__(self, slices: TokenSlices | None = None) -> None:
        self.slices = slices or TokenSlices()

    def fold(
        self,
        messages: list[dict[str, Any]],
        *,
        ssa_ledger: Mapping[str, Any] | None = None,
        ssa_snapshot: Mapping[str, Any] | None = None,
        open_eco_ticket: Mapping[str, Any] | None = None,
        active_predicates: Sequence[str] = (),
        force: bool = False,
    ) -> list[dict[str, Any]]:
        """Keep [system, spec_anchor] + recent 2 turns raw; fold older turns into <folded_state>."""
        cur_tok = est_messages_tokens(messages)
        if not force and cur_tok <= self.slices.fold_trigger_tokens:
            return list(messages)

        if len(messages) <= 4:
            trimmed = []
            for idx, m in enumerate(messages):
                c = m.get("content")
                if idx >= 1 and isinstance(c, str) and len(c) > 2000:
                    m2 = dict(m)
                    m2["content"] = c[:900] + "\n[... middle truncated for context budget ...]\n" + c[-700:]
                    trimmed.append(m2)
                else:
                    trimmed.append(m)
            return trimmed

        prefix = list(messages[:2])
        tail = list(messages[-2:])
        middle = messages[2:-2]

        tool_summaries: list[str] = []
        for m in middle:
            role = m.get("role", "")
            content = str(m.get("content") or "")
            if role == "tool" and content:
                tool_summaries.append(content[:160].replace("\n", " "))
        folded_obj: dict[str, Any] = {
            "folded_turns": len(middle),
            "ssa_ledger": dict(ssa_ledger or ssa_snapshot or {}),
            "active_predicates": list(active_predicates)[:12],
            "recent_tool_digests": tool_summaries[-4:],
        }
        if open_eco_ticket:
            folded_obj["open_eco_ticket"] = dict(open_eco_ticket)
        folded_msg = {
            "role": "user",
            "content": "<folded_state>" + json.dumps(folded_obj, ensure_ascii=False, separators=(",", ":")) + "</folded_state>",
        }
        result = prefix + [folded_msg] + tail

        if est_messages_tokens(result) > self.slices.max_prompt_tokens:
            for idx in range(2, len(result)):
                c = result[idx].get("content")
                if isinstance(c, str) and len(c) > 1200:
                    result[idx] = {
                        **result[idx],
                        "content": c[:500] + "\n[... truncated to enforce I1 ceiling ...]\n" + c[-400:],
                    }
        return result
