"""Chow-Robbins VoI Audit Stopping & Fail-Safe High Phase-Conditioned Reasoning Effort.

Targets Stage 2 Pareto frontier optimization (score vs cost on google-cloud/gemini-4-neon):
1. Online Beta-Binomial VoI Stopping (`VoIAuditController`):
   - Tracks posterior latent defect probability p_m = alpha_m / (alpha_m + beta_m),
     overridden to 1.0 whenever deterministic critical violations remain (v_crit > 0).
   - Tracks effective repair rate q_eff = (a_0 + u_m) / (a_0 + b_0 + m).
   - Runs audit round m+1 iff:
     p_m > p*(m) = (1.68 * delta_c_audit) / (mu_global * q_eff * delta_s_rem)
     AND fewer than 2 consecutive non-updating rounds AND within max rounds/cost budget.
2. Fail-Safe High `ReasoningEffortScheduler`:
   - Defaults to `high` for all formulation, modeling, diagnosis, and critical repair turns.
   - Permits `medium` ONLY when all 5 safety conditions hold simultaneously (mechanical I/O
     phase, zero critical violations, UCB_90(p_m) <= p_safe, no hard-problem flag, BVI exists).
   - Ratchet rule: any error, rollback, or residual worsening during `medium` immediately
     restores `high` and locks out further downgrade for that phase.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal


@dataclass(frozen=True, slots=True)
class VoIDecision:
    should_audit: bool
    p_defect: float
    p_threshold: float
    q_eff: float
    ucb_90_defect: float
    reason: str


class VoIAuditController:
    """Online Beta-Binomial Chow-Robbins Value-of-Information audit stopping rule."""

    def __init__(
        self,
        alpha_0: float = 2.0,
        beta_0: float = 3.0,
        a_0: float = 2.0,
        b_0: float = 2.0,
        mu_global: float = 0.55,
        safety_factor: float = 1.68,
        max_rounds: int = 8,
        max_consecutive_no_gain: int = 2,
    ) -> None:
        self.alpha = float(alpha_0)
        self.beta = float(beta_0)
        self.a_0 = float(a_0)
        self.b_0 = float(b_0)
        self.mu_global = max(1e-6, float(mu_global))
        self.safety_factor = float(safety_factor)
        self.max_rounds = int(max_rounds)
        self.max_consecutive_no_gain = int(max_consecutive_no_gain)

        self.rounds_run: int = 0
        self.bvi_updates: int = 0
        self.consecutive_no_gain: int = 0

    @property
    def p_mean(self) -> float:
        return self.alpha / max(1e-9, self.alpha + self.beta)

    @property
    def p_ucb_90(self) -> float:
        """Normal-approximation 90% upper credible bound on Beta(alpha, beta)."""
        n = self.alpha + self.beta
        mean = self.alpha / n
        var = (self.alpha * self.beta) / (n * n * (n + 1.0))
        return min(1.0, mean + 1.28155 * math.sqrt(max(0.0, var)))

    @property
    def q_eff(self) -> float:
        return (self.a_0 + self.bvi_updates) / (self.a_0 + self.b_0 + self.rounds_run)

    def observe_round(
        self,
        *,
        checks_failed: int,
        checks_passed: int,
        llm_defect_found: bool,
        bvi_improved: bool,
        w_fail: float = 1.5,
        w_pass: float = 0.5,
        w_llm_defect: float = 1.0,
        w_llm_clean: float = 1.0,
    ) -> None:
        """Update Beta-Binomial posteriors after one audit round."""
        self.rounds_run += 1
        d = 1.0 if llm_defect_found else 0.0
        self.alpha += w_fail * max(0, checks_failed) + w_llm_defect * d
        self.beta += w_pass * max(0, checks_passed) + w_llm_clean * (1.0 - d)
        if bvi_improved:
            self.bvi_updates += 1
            self.consecutive_no_gain = 0
        else:
            self.consecutive_no_gain += 1

    def decide_next_audit(
        self,
        *,
        critical_violations: int,
        delta_cost_audit_usd: float,
        current_det_score: float = 0.0,
        remaining_sec: float = 3600.0,
        min_remaining_sec: float = 300.0,
    ) -> VoIDecision:
        """Decide whether running audit round m+1 has positive Pareto VoI."""
        p_m = 1.0 if critical_violations > 0 else self.p_mean
        ucb = 1.0 if critical_violations > 0 else self.p_ucb_90
        q_e = self.q_eff
        rem_score = max(0.05, 1.0 - max(0.0, min(1.0, current_det_score)))
        p_star = (self.safety_factor * max(0.0, delta_cost_audit_usd)) / (self.mu_global * max(1e-6, q_e) * rem_score)

        if remaining_sec < min_remaining_sec:
            return VoIDecision(False, p_m, p_star, q_e, ucb, f"STOP: remaining_sec={remaining_sec:.0f}s < {min_remaining_sec:.0f}s")
        if self.rounds_run >= self.max_rounds:
            return VoIDecision(False, p_m, p_star, q_e, ucb, f"STOP: reached max_rounds={self.max_rounds}")
        if critical_violations > 0:
            return VoIDecision(True, p_m, p_star, q_e, ucb, f"AUDIT: {critical_violations} critical hard-gate violations remain")
        if self.consecutive_no_gain >= self.max_consecutive_no_gain:
            return VoIDecision(
                False,
                p_m,
                p_star,
                q_e,
                ucb,
                f"STOP: {self.consecutive_no_gain} consecutive rounds without BVI improvement",
            )
        if p_m > p_star:
            return VoIDecision(True, p_m, p_star, q_e, ucb, f"AUDIT: p_m={p_m:.3f} > p*={p_star:.3f}")
        return VoIDecision(False, p_m, p_star, q_e, ucb, f"STOP: p_m={p_m:.3f} <= p*={p_star:.3f} (Pareto optimal stop)")


_MECHANICAL_PHASES = frozenset({"io_format", "file_export", "routine_check", "summary_write"})


class ReasoningEffortScheduler:
    """Fail-Safe High phase-conditioned reasoning_effort controller with ratchet."""

    def __init__(self, p_safe_ucb: float = 0.15) -> None:
        self.p_safe_ucb = float(p_safe_ucb)
        self._ratchet_locked_phases: set[str] = set()

    def record_failure_in_phase(self, phase_tag: str) -> None:
        """Ratchet rule: any error/rollback under medium permanently locks high for this phase."""
        self._ratchet_locked_phases.add(phase_tag.strip().lower())

    def select_effort(
        self,
        *,
        phase_tag: str,
        critical_violations: int,
        ucb_90_defect: float,
        hard_problem_flag: bool,
        has_verified_bvi: bool,
    ) -> Literal["high", "medium"]:
        tag = phase_tag.strip().lower()
        # All 5 AND conditions must hold to safely step down to medium
        if (
            tag in _MECHANICAL_PHASES
            and tag not in self._ratchet_locked_phases
            and critical_violations == 0
            and ucb_90_defect <= self.p_safe_ucb
            and not hard_problem_flag
            and has_verified_bvi
        ):
            return "medium"
        return "high"
