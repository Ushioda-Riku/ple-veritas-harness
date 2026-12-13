"""Adaptive Deadline Scheduler and cancel-safe await utilities for PLE Harbor.

Scales wrap-up margins proportionally (`min(finish_margin_sec, max(left, 0)/4)`)
so short `kit check` stages (420s MCP, 600s smoke) never abort prematurely while
6-hour PLE runs always reserve ample time for Independent Audit and Deliverable
Gate verification. Also races every async LLM/tool call against `cancel_event`
so `--cancel-test` completes within < 1 s.
"""
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Awaitable, TypeVar

T = TypeVar("T")


class SchedulerPhase(StrEnum):
    TRIAGE = "triage"
    FEASIBILITY = "feasibility"
    OPTIMIZATION = "optimization"
    AUDIT = "audit"
    EMERGENCY_EMIT = "emergency_emit"


@dataclass
class DeadlineScheduler:
    total_budget_sec: float = 3600.0
    finish_margin_sec: float = 240.0
    emergency_margin_sec: float = 45.0
    start_monotonic: float = 0.0

    def __post_init__(self) -> None:
        if self.start_monotonic <= 0.0:
            self.start_monotonic = time.monotonic()

    @property
    def elapsed_sec(self) -> float:
        return max(0.0, time.monotonic() - self.start_monotonic)

    @property
    def remaining_sec(self) -> float:
        return max(0.0, self.total_budget_sec - self.elapsed_sec)

    @property
    def fraction_elapsed(self) -> float:
        if self.total_budget_sec <= 0.0:
            return 1.0
        return min(1.0, self.elapsed_sec / self.total_budget_sec)

    @property
    def effective_finish_margin_sec(self) -> float:
        """Proportional wrap-up margin safe for both 420s kit check and 6h runs."""
        return min(self.finish_margin_sec, max(self.total_budget_sec, 0.0) / 4.0)

    @property
    def effective_emergency_margin_sec(self) -> float:
        return min(self.emergency_margin_sec, max(self.total_budget_sec, 0.0) / 10.0)

    def should_wrap_up(self) -> bool:
        return self.remaining_sec <= self.effective_finish_margin_sec

    def should_force_emit(self) -> bool:
        return self.remaining_sec <= self.effective_emergency_margin_sec

    def next_phase(self, *, feasible: bool = False, audited: bool = False) -> SchedulerPhase:
        if self.should_force_emit():
            return SchedulerPhase.EMERGENCY_EMIT
        if self.should_wrap_up() or audited:
            return SchedulerPhase.AUDIT
        frac = self.fraction_elapsed
        if frac < 0.12 and not feasible:
            return SchedulerPhase.TRIAGE
        if not feasible:
            return SchedulerPhase.FEASIBILITY
        if frac < 0.78:
            return SchedulerPhase.OPTIMIZATION
        return SchedulerPhase.AUDIT

    def call_timeout_sec(self, default_timeout: float = 180.0, min_timeout: float = 5.0) -> float:
        headroom = max(0.0, self.remaining_sec - self.effective_emergency_margin_sec * 0.5)
        return max(min_timeout, min(default_timeout, headroom))

    def telemetry(self) -> dict[str, Any]:
        return {
            "elapsed_sec": round(self.elapsed_sec, 2),
            "remaining_sec": round(self.remaining_sec, 2),
            "total_budget_sec": round(self.total_budget_sec, 2),
            "effective_finish_margin_sec": round(self.effective_finish_margin_sec, 2),
            "should_wrap_up": self.should_wrap_up(),
            "should_force_emit": self.should_force_emit(),
        }


async def await_with_cancel_and_deadline(
    coro: Awaitable[T],
    cancel_event: asyncio.Event | None = None,
    timeout_sec: float | None = None,
) -> T:
    """Await `coro` while racing against `cancel_event` and `timeout_sec`.

    Guarantees immediate task cancellation (<1s) when Harbor sends `cancel`.
    """
    main_task = asyncio.ensure_future(coro)
    if cancel_event is None:
        try:
            if timeout_sec is not None:
                return await asyncio.wait_for(main_task, timeout=timeout_sec)
            return await main_task
        except asyncio.CancelledError:
            main_task.cancel()
            raise

    if cancel_event.is_set():
        main_task.cancel()
        raise asyncio.CancelledError("Cancelled before start")

    cancel_task = asyncio.create_task(cancel_event.wait())
    try:
        done, pending = await asyncio.wait(
            {main_task, cancel_task},
            timeout=timeout_sec,
            return_when=asyncio.FIRST_COMPLETED,
        )
        if not done:
            main_task.cancel()
            cancel_task.cancel()
            raise asyncio.TimeoutError(f"Operation exceeded {timeout_sec}s")
        if cancel_task in done:
            main_task.cancel()
            try:
                await main_task
            except (asyncio.CancelledError, Exception):
                pass
            raise asyncio.CancelledError("Session cancelled")
        cancel_task.cancel()
        return main_task.result()
    finally:
        for t in (main_task, cancel_task):
            if not t.done():
                t.cancel()
