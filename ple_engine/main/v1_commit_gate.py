"""V1 Decision-Speed Anytime Commit Gate (Aviation V1 Analogy).

Prevents PLE's #2 failure mode (25.3% of zero-score runs fail to emit a gradable
deliverable before timeout, while files already written to disk before timeout ARE graded).

Implements:
1. Unidirectional 3-phase state machine (`EXPLORE -> V1_COMMIT -> FINAL_APPROACH`)
   governed by the tightest remaining budget ratio with 1-turn lookahead:
   r_eff = min((T_max - t - dt)/T_max, (K_max - k - 1)/K_max, (C_max - c - dc)/C_max).
2. Lexicographic Best-Verified-Incumbent (BVI) score vector:
   Phi(x) = (hard_pass, -critical_violations, -warnings, det_score, -cost).
   Strict improvement (Phi(cand) > Phi(bvi)) is required for promotion.
3. Atomic Stage-Verify-Swap snapshot & rollback (zero regression probability q_reg = 0).
   All snapshots live in a writable directory (default `/tmp/.ple_v1_bvi`), never `/opt/harness`.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Mapping, Sequence


class FlightPhase(str, Enum):
    EXPLORE = "EXPLORE"
    V1_COMMIT = "V1_COMMIT"
    FINAL_APPROACH = "FINAL_APPROACH"


_PHASE_RANK: dict[FlightPhase, int] = {
    FlightPhase.EXPLORE: 0,
    FlightPhase.V1_COMMIT: 1,
    FlightPhase.FINAL_APPROACH: 2,
}


@dataclass(frozen=True, slots=True)
class CandidateMetrics:
    """Deterministic verification vector for strict lexicographic BVI comparison."""

    hard_pass: bool
    critical_violations: int
    warnings: int = 0
    det_score: float = 0.0
    cost_usd: float = 0.0

    def lex_key(self) -> tuple[int, int, int, float, float]:
        return (
            1 if self.hard_pass else 0,
            -int(self.critical_violations),
            -int(self.warnings),
            float(self.det_score),
            -float(self.cost_usd),
        )

    def strictly_better_than(self, other: CandidateMetrics) -> bool:
        return self.lex_key() > other.lex_key()


@dataclass(frozen=True, slots=True)
class BudgetState:
    elapsed_sec: float
    max_sec: float
    turns_used: int
    max_turns: int
    cost_usd: float = 0.0
    max_cost_usd: float = 0.0  # <= 0 means no hard cost cap
    est_next_turn_sec: float = 0.0
    est_next_turn_cost_usd: float = 0.0

    def effective_remaining_ratio(self) -> float:
        ratios: list[float] = []
        if self.max_sec > 0:
            ratios.append((self.max_sec - self.elapsed_sec - self.est_next_turn_sec) / self.max_sec)
        if self.max_turns > 0:
            ratios.append((self.max_turns - self.turns_used - 1) / self.max_turns)
        if self.max_cost_usd > 0:
            ratios.append((self.max_cost_usd - self.cost_usd - self.est_next_turn_cost_usd) / self.max_cost_usd)
        if not ratios:
            return 1.0
        return min(ratios)


@dataclass(slots=True)
class IncumbentRecord:
    version: int
    metrics: CandidateMetrics
    snapshot_dir: Path
    file_hashes: dict[str, str]
    notes: str = ""


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


class V1CommitGate:
    """Unidirectional V1 commit gate with atomic Best-Verified-Incumbent rollback."""

    def __init__(
        self,
        snapshot_root: str | Path = "/tmp/.ple_v1_bvi",
        v1_threshold: float = 0.45,
        final_threshold: float = 0.20,
    ) -> None:
        self.snapshot_root = Path(snapshot_root)
        self.snapshot_root.mkdir(parents=True, exist_ok=True)
        self.v1_threshold = float(v1_threshold)
        self.final_threshold = float(final_threshold)
        self._phase: FlightPhase = FlightPhase.EXPLORE
        self._incumbent: IncumbentRecord | None = None
        self._version_seq: int = 0
        self.history: list[dict[str, object]] = []

    @property
    def phase(self) -> FlightPhase:
        return self._phase

    @property
    def incumbent(self) -> IncumbentRecord | None:
        return self._incumbent

    def update_phase(self, budget: BudgetState) -> FlightPhase:
        """Advance flight phase monotonically (never transitions backward)."""
        r_eff = budget.effective_remaining_ratio()
        if r_eff <= self.final_threshold:
            target = FlightPhase.FINAL_APPROACH
        elif r_eff <= self.v1_threshold:
            target = FlightPhase.V1_COMMIT
        else:
            target = FlightPhase.EXPLORE

        if _PHASE_RANK[target] > _PHASE_RANK[self._phase]:
            self._phase = target
        return self._phase

    def allow_mutation(self, action_kind: str) -> tuple[bool, str]:
        """Gate risky mutations in V1_COMMIT / FINAL_APPROACH phases."""
        kind = action_kind.strip().lower()
        if self._phase == FlightPhase.EXPLORE:
            return True, "EXPLORE phase permits full design exploration."
        if self._phase == FlightPhase.V1_COMMIT:
            if kind in ("exploratory_rewrite", "new_architecture", "destructive_reset"):
                return False, "V1_COMMIT phase freezes exploratory rewrites; only defect fixes allowed."
            return True, "V1_COMMIT phase permits targeted defect fixes and monotonic updates."
        # FINAL_APPROACH
        if kind in ("preflight", "audit", "verify", "finalize_summary", "export_deliverable", "rollback"):
            return True, "FINAL_APPROACH permits verification, export, and rollback."
        return False, "FINAL_APPROACH locks design mutations; run preflight and finalize BVI."

    def should_force_stop(self, budget: BudgetState) -> bool:
        return budget.effective_remaining_ratio() <= 0.0

    def try_promote(
        self,
        deliverable_paths: Sequence[str | Path],
        metrics: CandidateMetrics,
        notes: str = "",
    ) -> tuple[bool, str]:
        """Stage-Verify-Swap: promote candidate to BVI iff strictly better than incumbent."""
        paths = [Path(p) for p in deliverable_paths]
        missing = [str(p) for p in paths if not p.exists() or not p.is_file()]
        if missing:
            return False, f"Cannot promote: missing deliverable files {missing}"

        if self._incumbent is not None and not metrics.strictly_better_than(self._incumbent.metrics):
            self.history.append({
                "event": "rejected_candidate",
                "phase": self._phase.value,
                "candidate": metrics.lex_key(),
                "incumbent": self._incumbent.metrics.lex_key(),
            })
            return False, "Candidate did not strictly improve lexicographic BVI score."

        # Atomic stage into temporary directory, hash, then rename into versioned snapshot
        self._version_seq += 1
        ver = self._version_seq
        tmp_dir = Path(tempfile.mkdtemp(prefix=f"bvi_stage_v{ver}_", dir=str(self.snapshot_root)))
        hashes: dict[str, str] = {}
        try:
            manifest_map: dict[str, str] = {}
            for idx, src in enumerate(paths):
                abs_src = str(src.resolve())
                dst_name = f"f{idx:03d}_{src.name}"
                shutil.copy2(src, tmp_dir / dst_name)
                hashes[abs_src] = _sha256_file(tmp_dir / dst_name)
                manifest_map[abs_src] = dst_name
            meta = {
                "version": ver,
                "metrics": {
                    "hard_pass": metrics.hard_pass,
                    "critical_violations": metrics.critical_violations,
                    "warnings": metrics.warnings,
                    "det_score": metrics.det_score,
                    "cost_usd": metrics.cost_usd,
                },
                "files": manifest_map,
                "hashes": hashes,
                "notes": notes,
            }
            (tmp_dir / "manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
            final_dir = self.snapshot_root / f"bvi_v{ver:04d}"
            os.replace(tmp_dir, final_dir)
        except Exception:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            raise

        self._incumbent = IncumbentRecord(
            version=ver,
            metrics=metrics,
            snapshot_dir=final_dir,
            file_hashes=hashes,
            notes=notes,
        )
        self.history.append({
            "event": "promoted_bvi",
            "version": ver,
            "phase": self._phase.value,
            "metrics": metrics.lex_key(),
        })
        return True, f"Promoted BVI v{ver} (hard_pass={metrics.hard_pass}, crit={metrics.critical_violations})."

    def rollback_to_incumbent(self) -> tuple[bool, list[str]]:
        """Atomically restore all tracked deliverables from the latest verified BVI snapshot."""
        if self._incumbent is None:
            return False, []
        manifest_path = self._incumbent.snapshot_dir / "manifest.json"
        if not manifest_path.exists():
            return False, []
        meta = json.loads(manifest_path.read_text(encoding="utf-8"))
        restored: list[str] = []
        for orig_path_str, snap_name in meta.get("files", {}).items():
            snap_file = self._incumbent.snapshot_dir / snap_name
            if not snap_file.exists():
                continue
            orig_path = Path(orig_path_str)
            orig_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_target = orig_path.with_suffix(orig_path.suffix + f".rollback.{os.getpid()}")
            shutil.copy2(snap_file, tmp_target)
            os.replace(tmp_target, orig_path)
            restored.append(orig_path_str)
        self.history.append({"event": "rollback_to_bvi", "version": self._incumbent.version, "files": restored})
        return True, restored

    def guidance_banner(self, budget: BudgetState) -> str:
        """Concise prompt guidance injected at phase boundaries."""
        phase = self.update_phase(budget)
        r_pct = max(0.0, budget.effective_remaining_ratio() * 100.0)
        bvi_str = (
            f"BVI v{self._incumbent.version} (hard_pass={self._incumbent.metrics.hard_pass}, "
            f"crit={self._incumbent.metrics.critical_violations})"
            if self._incumbent
            else "NONE YET — emit and verify a baseline deliverable immediately"
        )
        if phase == FlightPhase.EXPLORE:
            return f"[V1_GATE phase=EXPLORE rem={r_pct:.1f}% bvi={bvi_str}]"
        if phase == FlightPhase.V1_COMMIT:
            return (
                f"[V1_GATE phase=V1_COMMIT rem={r_pct:.1f}% bvi={bvi_str}] "
                "Freeze speculative rewrites. Materialize/verify your Best-Verified-Incumbent on disk now "
                "and apply only strictly improving defect fixes."
            )
        return (
            f"[V1_GATE phase=FINAL_APPROACH rem={r_pct:.1f}% bvi={bvi_str}] "
            "Design mutations LOCKED. Run final preflight parity checks, ensure all deliverables are saved "
            "and consistent on disk, and emit your concise final summary."
        )
