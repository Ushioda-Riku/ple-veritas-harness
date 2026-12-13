"""Multi-Corner STA + Selective TMR Sign-Off & Monotone CEGAR Surgical Gate."""

from __future__ import annotations

import errno
import math
import os
import shutil
import stat
import tempfile
import time
import uuid
import zipfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union


@dataclass(frozen=True)
class CornerSpec:
    name: str
    overrides: Mapping[str, Any] = field(default_factory=dict)
    description: str = ""


@dataclass(frozen=True)
class STAConstraint:
    name: str
    limit: Union[float, Callable[[CornerSpec], float]]
    sense: str = "<="
    hard_gate: bool = True
    description: str = ""

    def resolve_limit(self, corner: CornerSpec) -> float:
        return float(self.limit(corner) if callable(self.limit) else self.limit)

    def normalized_slack(self, value: float, corner: CornerSpec, eps: float = 1e-9) -> float:
        if not math.isfinite(value):
            return float("-inf")
        lim = self.resolve_limit(corner)
        if not math.isfinite(lim):
            return float("-inf")
        denom = max(abs(lim), eps)
        if self.sense == "<=":
            return (lim - value) / denom
        if self.sense == ">=":
            return (value - lim) / denom
        raise ValueError(f"Unsupported constraint sense: {self.sense!r}")


ChannelFn = Callable[[Any, STAConstraint, CornerSpec], float]


@dataclass(frozen=True)
class ChannelEvaluators:
    primary_script: ChannelFn
    cleanroom_formula: ChannelFn
    deliverable_readback: ChannelFn


@dataclass(frozen=True)
class TMRVoteResult:
    constraint_name: str
    corner_name: str
    v_primary: Optional[float]
    v_cleanroom: Optional[float]
    v_artifact: Optional[float]
    v_median: float
    true_slack: float
    dissenting_channels: Tuple[str, ...]
    max_relative_spread: float
    channel_errors: Mapping[str, str]
    passed: bool


@dataclass(frozen=True)
class STASignoffReport:
    slack_matrix: Mapping[Tuple[str, str], float]
    wns: float
    tns: float
    wns_key: Optional[Tuple[str, str]]
    total_evaluations: int
    tmr_triggered_count: int
    tmr_results: Tuple[TMRVoteResult, ...]
    tmr_faults: Tuple[TMRVoteResult, ...]
    all_hard_gates_passed: bool


class SelectiveTMRVoter:
    """Heterogeneous 3-channel median voter with fault isolation."""

    def __init__(self, rel_tol: float = 0.01, eps: float = 1e-9) -> None:
        self.rel_tol = rel_tol
        self.eps = eps

    @staticmethod
    def _safe_eval(
        fn: ChannelFn, state: Any, constraint: STAConstraint, corner: CornerSpec
    ) -> Tuple[Optional[float], Optional[str]]:
        try:
            val = float(fn(state, constraint, corner))
            return (val, None) if math.isfinite(val) else (None, f"Non-finite: {val}")
        except Exception as exc:
            return None, f"{type(exc).__name__}: {exc}"

    def vote(
        self,
        design_state: Any,
        constraint: STAConstraint,
        corner: CornerSpec,
        evaluators: ChannelEvaluators,
        cached_primary: Optional[float] = None,
    ) -> TMRVoteResult:
        errors: Dict[str, str] = {}
        if cached_primary is not None and math.isfinite(cached_primary):
            v1: Optional[float] = float(cached_primary)
        else:
            v1, e1 = self._safe_eval(evaluators.primary_script, design_state, constraint, corner)
            if e1:
                errors["primary_script"] = e1

        v2, e2 = self._safe_eval(evaluators.cleanroom_formula, design_state, constraint, corner)
        if e2:
            errors["cleanroom_formula"] = e2
        v3, e3 = self._safe_eval(evaluators.deliverable_readback, design_state, constraint, corner)
        if e3:
            errors["deliverable_readback"] = e3

        named = [
            ("primary_script", v1),
            ("cleanroom_formula", v2),
            ("deliverable_readback", v3),
        ]
        valid = [(n, v) for n, v in named if v is not None]

        if len(valid) == 3:
            v_median = sorted(v for _, v in valid)[1]
            denom = max(abs(v_median), self.eps)
            dissenters = [n for n, v in valid if abs(v - v_median) / denom > self.rel_tol]
            max_spread = max(
                abs(a - b) / denom
                for i, (_, a) in enumerate(valid)
                for _, b in valid[i + 1 :]
            )
        elif len(valid) == 2:
            (na, a), (nb, b) = valid
            v_median = 0.5 * (a + b)
            denom = max(abs(v_median), self.eps)
            max_spread = abs(a - b) / denom
            dissenters = [n for n, v in named if v is None]
            if max_spread > self.rel_tol:
                dissenters.extend([na, nb])
        else:
            v_median = float("nan")
            max_spread = float("inf")
            dissenters = [n for n, _ in named]

        true_slack = (
            constraint.normalized_slack(v_median, corner, eps=self.eps)
            if math.isfinite(v_median)
            else float("-inf")
        )
        passed = (not dissenters) and (true_slack >= 0.0)
        return TMRVoteResult(
            constraint_name=constraint.name,
            corner_name=corner.name,
            v_primary=v1,
            v_cleanroom=v2,
            v_artifact=v3,
            v_median=v_median,
            true_slack=true_slack,
            dissenting_channels=tuple(sorted(set(dissenters))),
            max_relative_spread=max_spread,
            channel_errors=errors,
            passed=passed,
        )


class MultiCornerSTASignoff:
    """Computes multi-corner WNS/TNS and runs SelectiveTMRVoter ONLY when slack < tau_guard."""

    def __init__(
        self,
        constraints: Sequence[STAConstraint],
        corners: Sequence[CornerSpec],
        evaluators: ChannelEvaluators,
        tau_guard: float = 0.10,
        rel_tol: float = 0.01,
        eps: float = 1e-9,
    ) -> None:
        self.constraints = tuple(constraints)
        self.corners = tuple(corners)
        self.evaluators = evaluators
        self.tau_guard = tau_guard
        self.eps = eps
        self.voter = SelectiveTMRVoter(rel_tol=rel_tol, eps=eps)

    def run(self, design_state: Any) -> STASignoffReport:
        slack_matrix: Dict[Tuple[str, str], float] = {}
        tmr_results: List[TMRVoteResult] = []
        tmr_faults: List[TMRVoteResult] = []
        hard_failed = False

        for c_spec in self.constraints:
            for corner in self.corners:
                key = (c_spec.name, corner.name)
                try:
                    v1 = float(self.evaluators.primary_script(design_state, c_spec, corner))
                    s1 = c_spec.normalized_slack(v1, corner, eps=self.eps)
                except Exception:
                    v1, s1 = float("nan"), float("-inf")

                if s1 < self.tau_guard:
                    vote = self.voter.vote(
                        design_state,
                        c_spec,
                        corner,
                        self.evaluators,
                        cached_primary=v1 if math.isfinite(v1) else None,
                    )
                    tmr_results.append(vote)
                    slack_matrix[key] = vote.true_slack
                    if not vote.passed:
                        tmr_faults.append(vote)
                        if c_spec.hard_gate:
                            hard_failed = True
                else:
                    slack_matrix[key] = s1

        wns_key = min(slack_matrix, key=lambda k: slack_matrix[k]) if slack_matrix else None
        wns = slack_matrix[wns_key] if wns_key is not None else 0.0
        tns = sum(min(0.0, s) for s in slack_matrix.values())

        for c_spec in self.constraints:
            if c_spec.hard_gate and any(
                slack_matrix[(c_spec.name, corner.name)] < 0.0 for corner in self.corners
            ):
                hard_failed = True

        return STASignoffReport(
            slack_matrix=slack_matrix,
            wns=wns,
            tns=tns,
            wns_key=wns_key,
            total_evaluations=len(slack_matrix),
            tmr_triggered_count=len(tmr_results),
            tmr_results=tuple(tmr_results),
            tmr_faults=tuple(tmr_faults),
            all_hard_gates_passed=not hard_failed,
        )


class SurgicalState(str, Enum):
    INIT = "INIT"
    SIGN_IN = "SIGN_IN"
    TIME_OUT = "TIME_OUT"
    SIGN_OUT = "SIGN_OUT"
    ROLLED_BACK = "ROLLED_BACK"
    FINALIZED = "FINALIZED"


class SurgicalGateError(RuntimeError):
    """Raised when a caller attempts to bypass a mandatory surgical state transition."""


@dataclass(frozen=True)
class DeliverableManifest:
    required_files: Tuple[str, ...]
    governing_codes: Tuple[str, ...] = ()
    min_file_bytes: int = 1
    forbidden_error_tokens: Tuple[str, ...] = (
        "#REF!", "#DIV/0!", "#VALUE!", "#NAME?", "#N/A", "#NUM!",
    )


@dataclass(frozen=True)
class Predicate:
    pred_id: str
    description: str
    check_fn: Callable[[Any], bool]


@dataclass(frozen=True)
class Counterexample:
    pred_id: str
    description: str
    predicate: Predicate
    witness: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class IntegrityReport:
    passed: bool
    missing_files: Tuple[str, ...]
    empty_files: Tuple[str, ...]
    corrupt_files: Mapping[str, Tuple[str, ...]]


@dataclass(frozen=True)
class CheckpointRecord:
    checkpoint_id: str
    snapshot_dir: Path
    score: float
    cost: float
    wns: float
    timestamp: str
    active_predicate_ids: Tuple[str, ...]


@dataclass(frozen=True)
class SignOutReport:
    state: SurgicalState
    submitted_score: float
    rolled_back: bool
    rollback_reason: str
    restored_checkpoint_id: Optional[str]
    integrity: IntegrityReport
    refinement_rounds: int


class SurgicalCEGARGate:
    """3-state FSM (`SIGN_IN` -> `TIME_OUT` -> `SIGN_OUT`) with CEGAR & atomic rollback."""

    def __init__(self, checkpoint_root: Union[str, Path], max_refinements: int = 16) -> None:
        if max_refinements <= 0:
            raise ValueError(f"max_refinements must be positive, got {max_refinements}")
        self.checkpoint_root = Path(checkpoint_root).resolve()
        self.checkpoint_root.mkdir(parents=True, exist_ok=True)
        self.max_refinements = int(max_refinements)
        self._state = SurgicalState.INIT
        self._manifest: Optional[DeliverableManifest] = None
        self._predicates: Dict[str, Predicate] = {}
        self._refinement_history: List[Counterexample] = []
        self._best_checkpoint: Optional[CheckpointRecord] = None
        self._checkpoint_seq = 0

    @property
    def state(self) -> SurgicalState:
        return self._state

    @property
    def best_checkpoint(self) -> Optional[CheckpointRecord]:
        return self._best_checkpoint

    @staticmethod
    def should_trigger_watchdog(
        elapsed_s: float, time_limit_s: float, reserve_s: float = 2100.0
    ) -> bool:
        return (time_limit_s - elapsed_s) <= reserve_s

    def sign_in(
        self,
        manifest: DeliverableManifest,
        initial_predicates: Sequence[Predicate] = (),
    ) -> None:
        if not manifest.required_files:
            raise SurgicalGateError("SIGN_IN blocked: manifest.required_files cannot be empty.")
        self._manifest = manifest
        self._predicates = {p.pred_id: p for p in initial_predicates}
        self._state = SurgicalState.SIGN_IN

    def check_abstract(self, candidate: Any) -> Tuple[bool, Tuple[str, ...]]:
        if self._state not in (SurgicalState.SIGN_IN, SurgicalState.TIME_OUT):
            raise SurgicalGateError(f"Abstract check blocked in state {self._state.value}.")
        failed = tuple(pid for pid, p in self._predicates.items() if not bool(p.check_fn(candidate)))
        return (not failed), failed

    def refine_from_counterexample(self, ce: Counterexample) -> int:
        if self._state not in (SurgicalState.SIGN_IN, SurgicalState.TIME_OUT):
            raise SurgicalGateError(f"Refinement blocked in state {self._state.value}.")
        if len(self._refinement_history) >= self.max_refinements:
            raise SurgicalGateError(
                f"CEGAR refinement budget exhausted ({len(self._refinement_history)}/{self.max_refinements})."
            )
        self._predicates[ce.predicate.pred_id] = ce.predicate
        self._refinement_history.append(ce)
        self._state = SurgicalState.SIGN_IN
        return len(self._predicates)

    def time_out(
        self,
        candidate: Any,
        readback_fn: Callable[[Any, DeliverableManifest], bool],
    ) -> bool:
        if self._state not in (SurgicalState.SIGN_IN, SurgicalState.TIME_OUT):
            raise SurgicalGateError(f"TIME_OUT blocked before SIGN_IN (state={self._state.value}).")
        assert self._manifest is not None
        ok_abs, _ = self.check_abstract(candidate)
        if not ok_abs or not bool(readback_fn(candidate, self._manifest)):
            return False
        self._state = SurgicalState.TIME_OUT
        return True

    def verify_workspace_integrity(self, workspace_dir: Union[str, Path]) -> IntegrityReport:
        if self._manifest is None:
            raise SurgicalGateError("Cannot verify integrity before SIGN_IN.")
        ws = Path(workspace_dir)
        missing, empty = [], []
        corrupt: Dict[str, Tuple[str, ...]] = {}
        text_exts = {".csv", ".json", ".txt", ".md", ".dxf", ".xml", ".html", ".py", ".tex"}

        for rel in self._manifest.required_files:
            fp = ws / rel
            if not fp.is_file():
                missing.append(rel)
                continue
            if fp.stat().st_size < self._manifest.min_file_bytes:
                empty.append(rel)
                continue
            found: Set[str] = set()
            suf = fp.suffix.lower()
            if suf in text_exts:
                txt = fp.read_text(encoding="utf-8", errors="ignore")
                found.update(t for t in self._manifest.forbidden_error_tokens if t in txt)
            elif suf == ".xlsx":
                try:
                    with zipfile.ZipFile(fp, "r") as zf:
                        for name in zf.namelist():
                            if name.startswith("xl/worksheets/") and name.endswith(".xml"):
                                xml = zf.read(name).decode("utf-8", errors="ignore")
                                found.update(t for t in self._manifest.forbidden_error_tokens if t in xml)
                except (zipfile.BadZipFile, OSError) as exc:
                    found.add(f"CORRUPT_XLSX:{exc}")
            if found:
                corrupt[rel] = tuple(sorted(found))

        return IntegrityReport(
            passed=not missing and not empty and not corrupt,
            missing_files=tuple(missing),
            empty_files=tuple(empty),
            corrupt_files=corrupt,
        )

    @staticmethod
    def _rmtree_force(path: Path) -> None:
        if not path.exists() and not path.is_symlink():
            return

        def _make_writable(func, target, _exc):
            try:
                os.chmod(target, stat.S_IWRITE | stat.S_IREAD | stat.S_IEXEC)
                func(target)
            except OSError:
                pass

        try:
            shutil.rmtree(path, onexc=_make_writable)
        except TypeError:
            shutil.rmtree(path, onerror=_make_writable)

    @staticmethod
    def _replace_with_retry(src: Path, dst: Path, retries: int = 5) -> None:
        transient_winerrors = {5, 32}
        for attempt in range(retries):
            try:
                os.replace(src, dst)
                return
            except OSError as exc:
                winerr = getattr(exc, "winerror", None)
                is_transient = (winerr in transient_winerrors) or (exc.errno in (errno.EACCES, errno.EPERM))
                if not is_transient or attempt == retries - 1:
                    raise
                time.sleep(0.02 * (2 ** attempt))

    @classmethod
    def _sync_dir_contents(cls, staging: Path, dst: Path) -> None:
        dst.mkdir(parents=True, exist_ok=True)
        staged_rel: Set[Path] = set()
        for root, dirs, files in os.walk(staging):
            rel_root = Path(root).relative_to(staging)
            dst_root = dst / rel_root
            dst_root.mkdir(parents=True, exist_ok=True)
            for d in dirs:
                staged_rel.add(rel_root / d)
            for f in files:
                rel_file = rel_root / f
                staged_rel.add(rel_file)
                dst_file = dst_root / f
                if dst_file.is_dir() and not dst_file.is_symlink():
                    cls._rmtree_force(dst_file)
                cls._replace_with_retry(Path(root) / f, dst_file)
        for root, dirs, files in os.walk(dst, topdown=False):
            rel_root = Path(root).relative_to(dst)
            for f in files:
                if (rel_root / f) not in staged_rel:
                    target = Path(root) / f
                    try:
                        target.unlink()
                    except PermissionError:
                        os.chmod(target, stat.S_IWRITE | stat.S_IREAD)
                        target.unlink()
            for d in dirs:
                if (rel_root / d) not in staged_rel:
                    cls._rmtree_force(Path(root) / d)

    @classmethod
    def _atomic_copy_dir(cls, src: Path, dst: Path) -> None:
        src_res, dst_res = src.resolve(), dst.resolve()
        if src_res == dst_res:
            return
        if dst_res.is_relative_to(src_res) or src_res.is_relative_to(dst_res):
            raise ValueError(f"Refusing nested directory mirror: src={src_res}, dst={dst_res}")
        dst_res.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=f".{dst_res.name}_stage_", dir=str(dst_res.parent)))
        try:
            shutil.copytree(src_res, staging, symlinks=True, dirs_exist_ok=True)
            if not dst_res.exists():
                cls._replace_with_retry(staging, dst_res)
                return
            backup = dst_res.parent / f".{dst_res.name}_old_{uuid.uuid4().hex}"
            try:
                cls._replace_with_retry(dst_res, backup)
            except OSError as exc:
                winerr = getattr(exc, "winerror", None)
                if exc.errno in (errno.EBUSY, errno.EXDEV, errno.EACCES, errno.EPERM) or winerr in (5, 32):
                    cls._sync_dir_contents(staging, dst_res)
                    cls._rmtree_force(staging)
                    return
                raise
            try:
                cls._replace_with_retry(staging, dst_res)
            except Exception:
                if backup.exists() and not dst_res.exists():
                    cls._replace_with_retry(backup, dst_res)
                raise
            cls._rmtree_force(backup)
        except Exception:
            cls._rmtree_force(staging)
            raise

    def snapshot_if_improved(
        self, workspace_dir: Union[str, Path], score: float, cost: float = 0.0, wns: float = 0.0
    ) -> Optional[CheckpointRecord]:
        if self._state != SurgicalState.TIME_OUT:
            raise SurgicalGateError(f"Snapshot blocked before TIME_OUT (state={self._state.value}).")
        if wns < 0.0 or not self.verify_workspace_integrity(workspace_dir).passed:
            return None
        if self._best_checkpoint is not None:
            prev = self._best_checkpoint
            improved = (score > prev.score) or (
                math.isclose(score, prev.score, rel_tol=1e-9) and cost < prev.cost
            )
            if not improved:
                return None

        self._checkpoint_seq += 1
        ckpt_id = f"ckpt_{self._checkpoint_seq:04d}"
        snap_dir = self.checkpoint_root / ckpt_id
        self._atomic_copy_dir(Path(workspace_dir).resolve(), snap_dir)
        rec = CheckpointRecord(
            checkpoint_id=ckpt_id,
            snapshot_dir=snap_dir,
            score=float(score),
            cost=float(cost),
            wns=float(wns),
            timestamp=datetime.now(timezone.utc).isoformat(),
            active_predicate_ids=tuple(sorted(self._predicates)),
        )
        self._best_checkpoint = rec
        return rec

    def atomic_restore_best(self, workspace_dir: Union[str, Path]) -> CheckpointRecord:
        if self._best_checkpoint is None:
            raise SurgicalGateError("No verified checkpoint exists to restore.")
        self._atomic_copy_dir(self._best_checkpoint.snapshot_dir, Path(workspace_dir).resolve())
        return self._best_checkpoint

    def sign_out(
        self,
        workspace_dir: Union[str, Path],
        current_score: float,
        current_wns: float = 0.0,
        deadline_triggered: bool = False,
    ) -> SignOutReport:
        if self._state == SurgicalState.INIT:
            raise SurgicalGateError("SIGN_OUT blocked: SIGN_IN was never completed.")
        self._state = SurgicalState.SIGN_OUT
        integ = self.verify_workspace_integrity(workspace_dir)
        valid = integ.passed and (current_wns >= 0.0)

        needs_rollback = False
        reason = ""
        if self._best_checkpoint is not None:
            if not valid:
                needs_rollback = True
                reason = "Workspace failed integrity/WNS" + (" (watchdog)" if deadline_triggered else "")
            elif current_score < self._best_checkpoint.score:
                needs_rollback = True
                reason = f"Score regressed ({current_score:.4f} < {self._best_checkpoint.score:.4f})"

        if needs_rollback and self._best_checkpoint is not None:
            restored = self.atomic_restore_best(workspace_dir)
            self._state = SurgicalState.ROLLED_BACK
            return SignOutReport(
                state=self._state,
                submitted_score=restored.score,
                rolled_back=True,
                rollback_reason=reason,
                restored_checkpoint_id=restored.checkpoint_id,
                integrity=self.verify_workspace_integrity(workspace_dir),
                refinement_rounds=len(self._refinement_history),
            )

        self._state = SurgicalState.FINALIZED
        return SignOutReport(
            state=self._state,
            submitted_score=float(current_score) if valid else 0.0,
            rolled_back=False,
            rollback_reason="",
            restored_checkpoint_id=None,
            integrity=integ,
            refinement_rounds=len(self._refinement_history),
        )
