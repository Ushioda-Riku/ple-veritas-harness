"""Iteration 2 Provider-Aware Reasoning Effort & Lagrangian Shadow-Price Budget Controller."""
from __future__ import annotations

import copy
import time
from dataclasses import dataclass
from enum import StrEnum
from typing import Any


class EngineeringPhase(StrEnum):
    PARSE = "parse"
    FORMAT = "format"
    EXTRACT = "extract"
    CODE = "code"
    SIMULATE = "simulate"
    CONSTRAINT_EXTRACT = "constraint_extract"
    FORMULATE = "formulate"
    IIS_RESOLVE = "iis_resolve"
    FINAL_AUDIT = "final_audit"


@dataclass(frozen=True, slots=True)
class ModelProfile:
    model_id: str
    provider: str  # "gemini" | "anthropic" | "openai"
    cache_mode: str  # "implicit" | "explicit_anthropic" | "explicit_openai"
    input_price_per_m: float
    output_price_per_m: float
    cache_read_mult: float
    effort_levels: tuple[str, ...]
    max_output_tokens_by_effort: dict[str, int]
    default_target_cost_usd: float
    default_hard_cost_usd: float


MODEL_PROFILES: dict[str, ModelProfile] = {
    "gemini-4-neon": ModelProfile(
        model_id="google-cloud/gemini-4-neon", provider="gemini", cache_mode="implicit",
        input_price_per_m=2.70, output_price_per_m=13.50, cache_read_mult=0.05,
        effort_levels=("low", "medium", "high"),
        max_output_tokens_by_effort={"low": 4_096, "medium": 12_288, "high": 32_768},
        default_target_cost_usd=7.50, default_hard_cost_usd=14.00,
    ),
    "claude-opus-5-5": ModelProfile(
        model_id="google-cloud/claude-opus-5-5", provider="anthropic", cache_mode="explicit_anthropic",
        input_price_per_m=5.00, output_price_per_m=25.00, cache_read_mult=0.10,
        effort_levels=("low", "medium", "high", "max"),
        max_output_tokens_by_effort={"low": 4_096, "medium": 12_288, "high": 24_576, "max": 48_000},
        default_target_cost_usd=10.00, default_hard_cost_usd=18.00,
    ),
    "openai-compatible": ModelProfile(
        model_id="openai-compatible", provider="openai", cache_mode="implicit",
        input_price_per_m=0.50, output_price_per_m=1.50, cache_read_mult=0.25,
        effort_levels=("low", "medium", "high"),
        max_output_tokens_by_effort={"low": 4_096, "medium": 8_192, "high": 16_384},
        default_target_cost_usd=5.00, default_hard_cost_usd=12.00,
    ),
}

_PHASE_DELTA_Q: dict[EngineeringPhase, dict[str, float]] = {
    EngineeringPhase.PARSE: {"low": 0.015, "medium": 0.017, "high": 0.018, "max": 0.018},
    EngineeringPhase.FORMAT: {"low": 0.014, "medium": 0.016, "high": 0.017, "max": 0.017},
    EngineeringPhase.EXTRACT: {"low": 0.018, "medium": 0.022, "high": 0.023, "max": 0.023},
    EngineeringPhase.CODE: {"low": 0.020, "medium": 0.038, "high": 0.044, "max": 0.045},
    EngineeringPhase.SIMULATE: {"low": 0.018, "medium": 0.036, "high": 0.043, "max": 0.044},
    EngineeringPhase.CONSTRAINT_EXTRACT: {"low": 0.015, "medium": 0.045, "high": 0.085, "max": 0.092},
    EngineeringPhase.FORMULATE: {"low": 0.012, "medium": 0.048, "high": 0.095, "max": 0.105},
    EngineeringPhase.IIS_RESOLVE: {"low": 0.010, "medium": 0.040, "high": 0.090, "max": 0.110},
    EngineeringPhase.FINAL_AUDIT: {"low": 0.012, "medium": 0.045, "high": 0.092, "max": 0.108},
}

_EFFORT_COST_MULT = {"low": 0.35, "medium": 0.70, "high": 1.00, "max": 1.55}


def resolve_profile(model_name: str) -> ModelProfile:
    low = model_name.lower()
    if "gemini-4" in low or "gemini" in low:
        return MODEL_PROFILES["gemini-4-neon"]
    if "claude" in low or "opus" in low:
        return MODEL_PROFILES["claude-opus-5-5"]
    return MODEL_PROFILES["openai-compatible"]


class LagrangianBudgetController:
    """Selects optimal reasoning_effort & cache_control under cost and wall-clock budgets."""

    def __init__(
        self,
        model_name: str,
        target_cost_usd: float | None = None,
        hard_cost_usd: float | None = None,
        deadline_sec: float = 21_600.0,
    ) -> None:
        self.profile = resolve_profile(model_name)
        self.target_cost_usd = target_cost_usd or self.profile.default_target_cost_usd
        self.hard_cost_usd = hard_cost_usd or self.profile.default_hard_cost_usd
        self.deadline_sec = max(60.0, deadline_sec)
        self.start_ts = time.monotonic()
        self.spent_usd: float = 0.0
        self.total_prompt_tokens: int = 0
        self.total_cached_tokens: int = 0
        self.total_completion_tokens: int = 0
        self.step_count: int = 0
        self._ema_step_cost: float = 0.12

    def record_usage(self, prompt_tokens: int, completion_tokens: int, cached_tokens: int = 0) -> float:
        self.step_count += 1
        self.total_prompt_tokens += max(0, prompt_tokens)
        self.total_cached_tokens += max(0, cached_tokens)
        self.total_completion_tokens += max(0, completion_tokens)
        uncached = max(0, prompt_tokens - cached_tokens)
        cost = (
            (uncached / 1e6) * self.profile.input_price_per_m
            + (cached_tokens / 1e6) * self.profile.input_price_per_m * self.profile.cache_read_mult
            + (completion_tokens / 1e6) * self.profile.output_price_per_m
        )
        self.spent_usd += cost
        self._ema_step_cost = 0.7 * self._ema_step_cost + 0.3 * max(cost, 0.005)
        return cost

    def select_effort(self, phase: EngineeringPhase) -> str:
        elapsed = time.monotonic() - self.start_ts
        time_frac = min(1.0, elapsed / self.deadline_sec)
        cost_frac = self.spent_usd / max(self.hard_cost_usd, 1e-6)

        # Dual shadow prices escalate smoothly as cost or deadline tightens
        lambda_c = 0.08 * (1.0 + 4.0 * (cost_frac ** 2))
        lambda_t = 0.04 * (1.0 + 5.0 * (time_frac ** 3))

        # High-stakes safety/audit phases protect reasoning depth unless hard ceiling breached
        if phase in (EngineeringPhase.IIS_RESOLVE, EngineeringPhase.FINAL_AUDIT) and cost_frac < 0.90:
            lambda_c *= 0.45

        best_effort = self.profile.effort_levels[0]
        best_util = -1e9
        for eff in self.profile.effort_levels:
            dq = _PHASE_DELTA_Q[phase].get(eff, 0.02)
            est_cost = self._ema_step_cost * _EFFORT_COST_MULT.get(eff, 1.0)
            est_time_pen = _EFFORT_COST_MULT.get(eff, 1.0) * 0.15
            util = dq - lambda_c * est_cost - lambda_t * est_time_pen
            if util > best_util:
                best_util = util
                best_effort = eff
        return best_effort

    def apply_cache_control(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Attach Anthropic explicit ephemeral cache_control breakpoints (index 0 and -1) without mutating history."""
        if self.profile.cache_mode != "explicit_anthropic" or not messages:
            return messages
        out = copy.deepcopy(messages)
        for idx in sorted({0, len(out) - 1}):
            msg = out[idx]
            content = msg.get("content")
            if isinstance(content, str) and content:
                msg["content"] = [{"type": "text", "text": content, "cache_control": {"type": "ephemeral"}}]
            elif isinstance(content, list) and content:
                last = content[-1]
                if isinstance(last, dict):
                    last["cache_control"] = {"type": "ephemeral"}
            else:
                msg["cache_control"] = {"type": "ephemeral"}
        return out

    def stats(self) -> dict[str, Any]:
        hit_rate = (self.total_cached_tokens / self.total_prompt_tokens) if self.total_prompt_tokens else 0.0
        return {
            "model": self.profile.model_id,
            "steps": self.step_count,
            "spent_usd": round(self.spent_usd, 4),
            "prompt_tokens": self.total_prompt_tokens,
            "cached_tokens": self.total_cached_tokens,
            "cache_hit_rate": round(hit_rate, 4),
            "completion_tokens": self.total_completion_tokens,
            "elapsed_sec": round(time.monotonic() - self.start_ts, 2),
        }
