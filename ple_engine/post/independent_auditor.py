"""Context-Isolated Independent Auditor for PLE Post-Processing.

Receives ZERO worker trajectory or chain-of-thought. Inspects ONLY:
  1. The original task prompt & parsed `DeliverableSpec`
  2. Terminal SSA variable ledger (`LVSSSAVariable` list)
  3. Actual deliverable files on disk
  4. Optional deterministic domain/BVH residual outputs

Integrates:
  - Pre-Flight Deliverable Gate (`deliverables.py`)
  - Multi-format LVS Cross-Deliverable Numerical Isomorphism (`lvs_checker.py`)
  - Content-Addressed Best-Snapshot Registry (`auditor.py`) with automatic regression rollback
  - Oscillation Circuit Breaker triggering fresh worker context flush with CEGIS tickets
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from ple_engine.post.auditor import BestSnapshotRegistry
from ple_engine.post.lvs_checker import LVSIsomorphismChecker, LVSSSAVariable
from ple_engine.pre.deliverables import (
    DeliverableSpec,
    parse_deliverable_spec,
    run_preflight_deliverable_gate,
)


@dataclass(frozen=True)
class AuditVerdict:
    round_id: int
    passed: bool
    blocker_count: int
    total_violations: int
    passed_count: int
    rolled_back_to_round: int | None
    circuit_breaker_tripped: bool
    flush_worker_context: bool
    repair_ticket: str
    details: dict[str, Any] = field(default_factory=dict)


class IndependentAuditor:
    """Zero-worker-trace verifier combining Gate + LVS + Domain checks + Rollback + Breaker."""

    def __init__(
        self,
        prompt: str,
        output_dir: Path,
        registry_dir: Path,
        ssa_ledger: list[LVSSSAVariable] | None = None,
        deliverable_spec: DeliverableSpec | None = None,
        domain_check_fn: Callable[[Path], list[dict[str, Any]]] | None = None,
    ) -> None:
        self.prompt = prompt
        self.output_dir = Path(output_dir)
        self.spec = deliverable_spec or parse_deliverable_spec(prompt)
        self.ssa_ledger = ssa_ledger or []
        self.lvs = LVSIsomorphismChecker(self.ssa_ledger)
        self.registry = BestSnapshotRegistry(Path(registry_dir))
        self.domain_check_fn = domain_check_fn
        self._round = 0
        self._seen_signatures: dict[str, int] = {}

    def _deliverable_disk_paths(self) -> list[Path]:
        return sorted(p for p in self.output_dir.rglob("*") if p.is_file())

    def run_round(self) -> AuditVerdict:
        self._round += 1
        gate = run_preflight_deliverable_gate(self.spec, base_dir=self.output_dir)
        lvs_res = (
            self.lvs.check_directory(self.output_dir)
            if self.ssa_ledger
            else {
                "passed": True,
                "total_observations": 0,
                "matched_ssa_vars": [],
                "passing_constraints": [],
                "violations": [],
            }
        )

        violations: list[dict[str, Any]] = []
        passing: list[str] = list(lvs_res.get("passing_constraints", []))
        if gate.passed:
            passing.append("GATE-DELIVERABLES-ALL")

        for issue in gate.issues:
            violations.append(
                {
                    "constraint_id": f"GATE-{issue.code}",
                    "severity": issue.severity,
                    "observed": issue.detail,
                    "expected": f"Valid deliverable {issue.path}",
                    "fix": f"Ensure {issue.path} exists, is non-empty, and parses cleanly ({issue.code}).",
                }
            )

        for v in lvs_res.get("violations", []):
            violations.append(
                {
                    "constraint_id": v.constraint_id,
                    "severity": v.severity,
                    "observed": f"{v.file}@{v.location}={v.observed_value}",
                    "expected": v.expected_value,
                    "fix": "; ".join(v.admissible_alternatives),
                }
            )

        if self.domain_check_fn is not None:
            for dv in self.domain_check_fn(self.output_dir):
                if dv.get("passed", False):
                    passing.append(str(dv.get("constraint_id", "DOMAIN-CHECK")))
                else:
                    violations.append(
                        {
                            "constraint_id": str(dv.get("constraint_id", "DOMAIN-FAIL")),
                            "severity": str(dv.get("severity", "BLOCKER")),
                            "observed": str(dv.get("observed", "")),
                            "expected": str(dv.get("expected", "")),
                            "fix": str(dv.get("fix", "Resolve domain constraint violation.")),
                        }
                    )

        blockers = [v for v in violations if v["severity"] == "BLOCKER"]
        # Scalar composite audit quality score (higher is strictly better):
        # zero blockers dominates; otherwise more passing checks & fewer blockers rank higher.
        total_checks = max(1, len(passing) + len(blockers))
        quality_score = (1000.0 if len(blockers) == 0 else 0.0) + (len(passing) / total_checks) * 100.0 - len(blockers) * 10.0

        disk_files = self._deliverable_disk_paths()
        promoted = self.registry.record_snapshot(self._round, quality_score, disk_files)
        rolled_back_round: int | None = None
        if not promoted and self.registry.best_round > 0:
            self.registry.restore_best()
            rolled_back_round = self.registry.best_round

        # Oscillation Circuit Breaker on blocker fingerprints
        tripped = False
        if blockers:
            sig_raw = "|".join(sorted(f"{b['constraint_id']}={b['observed']}" for b in blockers))
            sig_hash = hashlib.sha256(sig_raw.encode("utf-8")).hexdigest()[:16]
            self._seen_signatures[sig_hash] = self._seen_signatures.get(sig_hash, 0) + 1
            tripped = self._seen_signatures[sig_hash] >= 2

        ticket_lines = [
            f"INDEPENDENT AUDIT ROUND {self._round} — "
            f"{'PASS' if len(blockers) == 0 else f'FAIL ({len(blockers)} blockers)'}"
        ]
        if rolled_back_round is not None:
            ticket_lines.append(
                f"REGRESSION DETECTED: Rolled back workspace to Best Snapshot Round {rolled_back_round}."
            )
        if tripped:
            ticket_lines.append(
                "OSCILLATION CIRCUIT BREAKER TRIPPED: Identical blocker set repeated. "
                "Flush worker reasoning context and apply minimal CEGIS patch below."
            )
        for v in blockers[:12]:
            ticket_lines.append(
                f"- [{v['constraint_id']}] observed={v['observed']} | expected={v['expected']} | fix={v['fix']}"
            )

        return AuditVerdict(
            round_id=self._round,
            passed=len(blockers) == 0,
            blocker_count=len(blockers),
            total_violations=len(violations),
            passed_count=len(passing),
            rolled_back_to_round=rolled_back_round,
            circuit_breaker_tripped=tripped,
            flush_worker_context=tripped,
            repair_ticket="\n".join(ticket_lines),
            details={
                "gate": gate.to_dict(),
                "lvs_matched": lvs_res.get("matched_ssa_vars", []),
                "violations": violations,
                "best_round_id": self.registry.best_round,
            },
        )


def build_isolated_llm_audit_prompt(
    task_prompt: str,
    deliverable_summaries: dict[str, str],
    deterministic_verdict: AuditVerdict,
) -> list[dict[str, str]]:
    """Build a strictly isolated LLM auditor prompt with ZERO worker trace."""
    sys_msg = (
        "You are an independent licensed engineering auditor. You have NO access to "
        "the designer's reasoning or scratch work. Audit ONLY the final deliverables "
        "against the task specification and deterministic gate output. Return strict JSON: "
        '{"pass": bool, "blockers": [{"id": str, "issue": str, "fix": str}], "summary": str}.'
    )
    user_payload = {
        "task_prompt": task_prompt[:8000],
        "deterministic_audit": {
            "passed": deterministic_verdict.passed,
            "blocker_count": deterministic_verdict.blocker_count,
            "repair_ticket": deterministic_verdict.repair_ticket,
        },
        "deliverables_excerpt": {k: v[:3000] for k, v in sorted(deliverable_summaries.items())},
    }
    return [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False, indent=2)},
    ]
