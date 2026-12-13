"""Iteration 2 Externalized Observation Store & Epoch-Based APEC Cache-Preserving Compactor."""
from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

EXTERNALIZE_THRESHOLD_CHARS = 6_000
DEFAULT_HEAD_CHARS = 1_200
DEFAULT_TAIL_CHARS = 1_200
DEFAULT_COMPACT_AT_TOKENS = 140_000
DEFAULT_KEEP_RECENT_TURNS = 6

_SAFE_OBS_ID_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
_SIGNAL_PATTERNS: dict[str, re.Pattern[str]] = {
    "infeasible": re.compile(r"\b(INFEASIBLE|IIS|irreducible\s+inconsistent)\b", re.IGNORECASE),
    "unbounded": re.compile(r"\bUNBOUNDED\b", re.IGNORECASE),
    "optimal": re.compile(r"\b(OPTIMAL|CONVERGED|SOLUTION\s+FOUND)\b", re.IGNORECASE),
    "error": re.compile(r"\b(ERROR|Exception|Traceback|FATAL|Segmentation\s+fault)\b"),
    "warning": re.compile(r"\b(WARNING|WARN|DEPRECATED)\b", re.IGNORECASE),
    "check_fail": re.compile(r"\b(FAIL|FAILED|VIOLATION|NON-COMPLIANT)\b"),
    "check_pass": re.compile(r"\b(PASS|PASSED|COMPLIANT|VERIFIED)\b"),
}

READ_LEDGER_SLICE_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "read_ledger_slice",
        "description": (
            "Read a bounded slice or regex matches from an externalized observation log "
            "stored under /tmp/.ple_ledger/obs/. Use when a tool output was externalized."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "obs_id": {"type": "string", "description": "Observation ID from stub, e.g. 'obs_0012_01'."},
                "start_line": {"type": "integer", "default": 1},
                "end_line": {"type": "integer"},
                "regex": {"type": "string"},
                "context_lines": {"type": "integer", "default": 2},
                "max_chars": {"type": "integer", "default": 5500},
            },
            "required": ["obs_id"],
            "additionalProperties": False,
        },
    },
}


@dataclass(slots=True)
class MemTraceRestoreResult:
    status: str  # "VALID", "STALE_EVIDENCE", "NOT_FOUND"
    obs_id: str
    body: str | None
    stale_files: list[str]
    reasons: dict[str, str]


def _hash_file_streaming(path: Path) -> str:
    if not path.exists() or not path.is_file():
        return "DELETED"
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


@dataclass(slots=True)
class ObservationRecord:
    obs_id: str
    step: int
    tool_name: str
    path: str
    sha256: str
    total_chars: int
    total_lines: int
    est_tokens: int
    signals: dict[str, int]
    created_at: float
    bound_files: dict[str, str] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.bound_files is None:
            self.bound_files = {}


@dataclass(slots=True)
class ConstraintRecord:
    constraint_id: str
    source_doc: str
    clause: str
    numeric_bound: str
    units: str
    status: str = "pending"
    updated_step: int = 0


@dataclass(slots=True)
class DecisionRecord:
    step: int
    rejected_option: str
    reason: str
    evidence_obs_id: str | None = None


@dataclass(slots=True)
class ArtifactRecord:
    path: str
    sha256: str
    version: int
    checks_passed: bool
    last_audit_step: int
    notes: str = ""


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8", errors="replace")
    os.replace(tmp, path)


def _snap_head(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    cut = text.rfind("\n", 0, limit)
    return text[: cut if cut > limit // 2 else limit]


def _snap_tail(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    start = len(text) - limit
    cut = text.find("\n", start)
    return text[cut + 1 if cut != -1 and cut < len(text) - limit // 2 else start :]


def _serialize_content_len(content: Any) -> int:
    if content is None:
        return 0
    if isinstance(content, str):
        return len(content)
    return len(json.dumps(content, ensure_ascii=False, separators=(",", ":")))


class ArtifactLedger:
    """Externalized working memory + epoch-based APEC cache-preserving compactor."""

    def __init__(
        self,
        root_dir: str | Path = "/tmp/.ple_ledger",
        externalize_threshold_chars: int = EXTERNALIZE_THRESHOLD_CHARS,
        compact_at_tokens: int = DEFAULT_COMPACT_AT_TOKENS,
        keep_recent_turns: int = DEFAULT_KEEP_RECENT_TURNS,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.obs_dir = self.root_dir / "obs"
        self.state_path = self.root_dir / "state.json"
        self.obs_dir.mkdir(parents=True, exist_ok=True)
        self.externalize_threshold_chars = externalize_threshold_chars
        self.compact_at_tokens = compact_at_tokens
        self.keep_recent_turns = keep_recent_turns

        self.epoch: int = 0
        self.zone3_end_idx: int = 1
        self._obs_seq: int = 0
        self._chars_per_token: float = 3.8
        self.observations: dict[str, ObservationRecord] = {}
        self.constraints: dict[str, ConstraintRecord] = {}
        self.decisions: list[DecisionRecord] = []
        self.artifacts: dict[str, ArtifactRecord] = {}

        if self.state_path.exists():
            self._load_state()
        else:
            self.save_state()

    def save_state(self) -> None:
        payload = {
            "epoch": self.epoch,
            "zone3_end_idx": self.zone3_end_idx,
            "obs_seq": self._obs_seq,
            "chars_per_token": round(self._chars_per_token, 4),
            "constraints": {k: asdict(v) for k, v in sorted(self.constraints.items())},
            "decisions": [asdict(d) for d in self.decisions],
            "artifacts": {k: asdict(v) for k, v in sorted(self.artifacts.items())},
            "observations": {k: asdict(v) for k, v in sorted(self.observations.items())},
        }
        _atomic_write_text(self.state_path, json.dumps(payload, indent=2, ensure_ascii=False))

    def _load_state(self) -> None:
        data = json.loads(self.state_path.read_text(encoding="utf-8"))
        self.epoch = int(data.get("epoch", 0))
        self.zone3_end_idx = int(data.get("zone3_end_idx", 1))
        self._obs_seq = int(data.get("obs_seq", 0))
        self._chars_per_token = float(data.get("chars_per_token", 3.8))
        self.constraints = {k: ConstraintRecord(**v) for k, v in data.get("constraints", {}).items()}
        self.decisions = [DecisionRecord(**d) for d in data.get("decisions", [])]
        self.artifacts = {k: ArtifactRecord(**v) for k, v in data.get("artifacts", {}).items()}
        self.observations = {k: ObservationRecord(**v) for k, v in data.get("observations", {}).items()}

    def upsert_constraint(self, record: ConstraintRecord) -> None:
        self.constraints[record.constraint_id] = record
        self.save_state()

    def record_rejected_decision(
        self, step: int, rejected_option: str, reason: str, evidence_obs_id: str | None = None
    ) -> None:
        for existing in self.decisions:
            if existing.rejected_option == rejected_option and existing.reason == reason:
                return
        self.decisions.append(DecisionRecord(step, rejected_option, reason, evidence_obs_id))
        self.save_state()

    def register_artifact(
        self, artifact_path: str | Path, step: int, checks_passed: bool, notes: str = ""
    ) -> ArtifactRecord:
        p = Path(artifact_path)
        digest = hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else "missing"
        prev = self.artifacts.get(str(p))
        version = (prev.version + 1) if prev else 1
        rec = ArtifactRecord(str(p), digest, version, checks_passed, step, notes)
        self.artifacts[str(p)] = rec
        self.save_state()
        return rec

    def ingest_tool_output(
        self,
        tool_name: str,
        raw_output: str,
        step: int,
        meta: dict[str, Any] | None = None,
        bound_file_paths: list[str | Path] | None = None,
    ) -> tuple[str, ObservationRecord | None]:
        if len(raw_output) <= self.externalize_threshold_chars and not bound_file_paths:
            return raw_output, None
        self._obs_seq += 1
        obs_id = f"obs_{step:04d}_{self._obs_seq:02d}"
        log_path = self.obs_dir / f"{obs_id}.log"
        _atomic_write_text(log_path, raw_output)
        sha256 = hashlib.sha256(raw_output.encode("utf-8", errors="replace")).hexdigest()
        lines = raw_output.splitlines()
        est_tokens = max(1, int(len(raw_output) / self._chars_per_token))
        bound_hashes: dict[str, str] = {}
        for fp in bound_file_paths or ():
            p = Path(fp).resolve()
            bound_hashes[str(p)] = _hash_file_streaming(p)

        signals = {name: len(hits) for name, pat in _SIGNAL_PATTERNS.items() if (hits := pat.findall(raw_output))}
        diag_lines: list[str] = []
        if signals:
            diag_re = re.compile(r"(INFEASIBLE|IIS|UNBOUNDED|ERROR|Exception|Traceback|VIOLATION|FAIL)", re.I)
            for idx, line in enumerate(lines, start=1):
                if diag_re.search(line):
                    diag_lines.append(f"L{idx}: {line[:220]}")
                    if len(diag_lines) >= 6:
                        break

        rec = ObservationRecord(
            obs_id, step, tool_name, str(log_path), sha256, len(raw_output), len(lines), est_tokens, signals, time.time(), bound_hashes
        )
        self.observations[obs_id] = rec
        self.save_state()

        if len(raw_output) <= self.externalize_threshold_chars:
            return raw_output, rec

        header = {
            "externalized": True, "obs_id": obs_id, "tool": tool_name, "path": str(log_path),
            "sha256_prefix": sha256[:16], "total_chars": len(raw_output), "total_lines": len(lines),
            "est_tokens": est_tokens, "signals": signals, "meta": meta or {},
            "next_action": f"Call read_ledger_slice(obs_id='{obs_id}', ...) for exact lines or regex.",
        }
        parts = [f"[EXTERNALIZED_OBSERVATION]\n{json.dumps(header, ensure_ascii=False)}"]
        if diag_lines:
            parts.append("[KEY_DIAGNOSTIC_LINES]\n" + "\n".join(diag_lines))
        parts.append(f"[HEAD]\n{_snap_head(raw_output, DEFAULT_HEAD_CHARS)}")
        parts.append(f"[TAIL]\n{_snap_tail(raw_output, DEFAULT_TAIL_CHARS)}")
        return "\n\n".join(parts), rec

    def restore_trace(self, obs_id: str) -> MemTraceRestoreResult:
        """MemTrace SHA-256 verification: returns STALE_EVIDENCE if any bound file mutated or was deleted."""
        rec = self.observations.get(obs_id)
        if rec is None:
            return MemTraceRestoreResult("NOT_FOUND", obs_id, None, [], {"error": "Observation ID not found"})
        stale_files: list[str] = []
        reasons: dict[str, str] = {}
        for fpath, expected_sha in (rec.bound_files or {}).items():
            actual_sha = _hash_file_streaming(Path(fpath))
            if actual_sha != expected_sha:
                stale_files.append(fpath)
                reasons[fpath] = "DELETED" if actual_sha == "DELETED" else f"MUTATED ({expected_sha[:10]} -> {actual_sha[:10]})"
        if stale_files:
            return MemTraceRestoreResult("STALE_EVIDENCE", obs_id, None, stale_files, reasons)
        log_path = Path(rec.path)
        if not log_path.exists():
            return MemTraceRestoreResult("NOT_FOUND", obs_id, None, [], {"error": "Log file missing on disk"})
        return MemTraceRestoreResult("VALID", obs_id, log_path.read_text(encoding="utf-8", errors="replace"), [], {})

    def read_ledger_slice(
        self, obs_id: str, start_line: int = 1, end_line: int | None = None,
        regex: str | None = None, context_lines: int = 2, max_chars: int = 5_500,
    ) -> str:
        if not _SAFE_OBS_ID_RE.match(obs_id):
            return json.dumps({"ok": False, "error": f"Invalid obs_id: {obs_id!r}"})
        log_path = self.obs_dir / f"{obs_id}.log"
        if not log_path.exists():
            return json.dumps({"ok": False, "error": f"Observation not found: {obs_id}"})

        max_chars = max(500, min(int(max_chars), 5_500))
        lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        total_lines = len(lines)

        if regex:
            try:
                pat = re.compile(regex, re.IGNORECASE)
            except re.error as exc:
                return json.dumps({"ok": False, "error": f"Invalid regex: {exc}"})
            ctx = max(0, min(int(context_lines), 10))
            matched = [i for i, ln in enumerate(lines) if pat.search(ln)]
            if not matched:
                return json.dumps({"ok": True, "obs_id": obs_id, "total_lines": total_lines, "matches": 0})
            windows: list[tuple[int, int]] = []
            for idx in matched:
                lo, hi = max(0, idx - ctx), min(total_lines - 1, idx + ctx)
                if windows and lo <= windows[-1][1] + 1:
                    windows[-1] = (windows[-1][0], max(windows[-1][1], hi))
                else:
                    windows.append((lo, hi))
            chunks: list[str] = []
            used = 0
            truncated = False
            for lo, hi in windows:
                blk = "\n".join(f"L{i + 1}: {lines[i]}" for i in range(lo, hi + 1))
                sep = "\n---\n" if chunks else ""
                if used + len(sep) + len(blk) > max_chars:
                    rem = max_chars - used - len(sep)
                    if rem > 80:
                        chunks.append(sep + blk[:rem] + "\n...[truncated]")
                    truncated = True
                    break
                chunks.append(sep + blk)
                used += len(sep) + len(blk)
            return json.dumps({"ok": True, "obs_id": obs_id, "mode": "regex", "total_matches": len(matched), "truncated": truncated}) + "\n" + "".join(chunks)

        s = max(1, int(start_line))
        e = min(total_lines, int(end_line)) if end_line is not None else min(total_lines, s + 119)
        if s > total_lines:
            return json.dumps({"ok": False, "error": f"start_line {s} > total_lines {total_lines}"})
        out_lines: list[str] = []
        used = 0
        last_emitted = s - 1
        for i in range(s - 1, max(s - 1, e)):
            formatted = f"L{i + 1}: {lines[i]}"
            if used + len(formatted) + 1 > max_chars:
                break
            out_lines.append(formatted)
            used += len(formatted) + 1
            last_emitted = i + 1
        return json.dumps({"ok": True, "obs_id": obs_id, "mode": "range", "shown_lines": f"{s}-{last_emitted}", "total_lines": total_lines, "truncated": last_emitted < e}) + "\n" + "\n".join(out_lines)

    def freeze_zone3(self, messages: list[dict[str, Any]]) -> int:
        self.zone3_end_idx = len(messages)
        self.save_state()
        return self.zone3_end_idx

    def calibrate_token_estimator(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], actual_prompt_tokens: int) -> None:
        if actual_prompt_tokens <= 0:
            return
        observed = self._count_payload_chars(messages, tools) / actual_prompt_tokens
        if 1.5 <= observed <= 8.0:
            self._chars_per_token = 0.7 * self._chars_per_token + 0.3 * observed

    def _count_payload_chars(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None) -> int:
        chars = sum(_serialize_content_len(m.get("content")) + 24 + (len(json.dumps(m["tool_calls"], ensure_ascii=False)) if "tool_calls" in m else 0) for m in messages)
        if tools:
            chars += len(json.dumps(tools, ensure_ascii=False))
        return chars

    def estimate_tokens(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None) -> int:
        return max(1, int(self._count_payload_chars(messages, tools) / self._chars_per_token))

    def render_state_digest(self, max_chars: int = 5_000) -> str:
        lines = [f"### LEDGER STATE DIGEST (Epoch {self.epoch + 1})"]
        if self.constraints:
            lines.append("#### Constraints")
            for c in sorted(self.constraints.values(), key=lambda x: x.constraint_id):
                lines.append(f"- [{c.status.upper()}] {c.constraint_id} ({c.source_doc} {c.clause}): {c.numeric_bound} {c.units}".strip())
        if self.decisions:
            lines.append("#### Rejected Approaches")
            for d in self.decisions[-12:]:
                ev = f" [ref: {d.evidence_obs_id}]" if d.evidence_obs_id else ""
                lines.append(f"- Step {d.step}: {d.rejected_option} — {d.reason}{ev}")
        if self.artifacts:
            lines.append("#### Deliverable Artifacts")
            for a in sorted(self.artifacts.values(), key=lambda x: x.path):
                lines.append(f"- {a.path} (v{a.version}, {'PASS' if a.checks_passed else 'UNVERIFIED'}, sha256={a.sha256[:12]}): {a.notes}")
        if self.observations:
            lines.append("#### Externalized Observations")
            for o in sorted(self.observations.values(), key=lambda x: x.created_at)[-15:]:
                lines.append(f"- {o.obs_id} ({o.tool_name}, {o.total_lines}L) -> {o.path}")
        digest = "\n".join(lines)
        return digest if len(digest) <= max_chars else digest[: max_chars - 24] + "\n...[digest truncated]"

    @staticmethod
    def _group_atomic_turns(tail_messages: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
        groups: list[list[dict[str, Any]]] = []
        i, n = 0, len(tail_messages)
        while i < n:
            msg = tail_messages[i]
            if msg.get("role") == "assistant" and msg.get("tool_calls"):
                grp = [msg]
                i += 1
                while i < n and tail_messages[i].get("role") == "tool":
                    grp.append(tail_messages[i])
                    i += 1
                groups.append(grp)
            else:
                groups.append([msg])
                i += 1
        return groups

    def maybe_compact(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None, force: bool = False
    ) -> tuple[list[dict[str, Any]], bool]:
        if not force and self.estimate_tokens(messages, tools) < self.compact_at_tokens:
            return messages, False
        split_idx = min(self.zone3_end_idx, len(messages))
        immutable_prefix = copy.deepcopy(messages[:split_idx])
        groups = self._group_atomic_turns(messages[split_idx:])
        if len(groups) <= self.keep_recent_turns:
            return messages, False
        evicted = groups[: -self.keep_recent_turns]
        kept = groups[-self.keep_recent_turns :]
        bridge = {
            "role": "user",
            "content": (
                f"[EPOCH_COMPACTION_BRIDGE epoch={self.epoch + 1} evicted_turns={len(evicted)} kept_turns={len(kept)}]\n\n"
                f"{self.render_state_digest()}"
            ),
        }
        compacted = immutable_prefix + [bridge]
        for grp in kept:
            compacted.extend(copy.deepcopy(grp))
        self.epoch += 1
        self.save_state()
        return compacted, True
