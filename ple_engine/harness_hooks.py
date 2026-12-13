"""Minimal hook coordinator wiring protocol guards, Stage-0 audit, and
150K-token 4-block checkpointing into `harness.py` without changing the
Harbor WebSocket wire format.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, Awaitable, Callable

from ple_engine.pre.stage0_audit import Stage0BaselineSnapshot
from ple_engine.protocol_guards import (
    BudgetExhausted,
    HarborToolGate,
    HarnessState,
    StartupProviderError,
    VerifierVerdict,
    append_assistant_turn,
    can_start_model_request,
    finalize_with_reverify,
    parse_verifier_verdict,
)

CHECKPOINT_TOKENS = 150_000
DEFAULT_RESERVE_SEC = 15.0
KEEP_RECENT_MESSAGES = 6

FOUR_BLOCK_CHECKPOINT_PROMPT = """\
The conversation has reached 150K tokens; earlier turns will be compacted.
Emit a concise, dense checkpoint in EXACTLY these 4 blocks (no other prose):

### 1. Goal & Deliverables
- Required deliverable paths, formats, and acceptance criteria.

### 2. Verified Facts & Numbers
- Key engineering inputs, code clauses, computed values, and units.

### 3. Files Created or Modified
- Exact container paths and current verification status of each file.

### 4. Remaining Work & Open Risks
- Exact next steps and any unresolved discrepancies or edge cases.
"""


class HarnessHooks:
    """Per-task lifecycle hooks for `harness.py` (`solve(session)`)."""

    def __init__(
        self,
        session: Any,
        *,
        max_in_flight: int = 8,
        reserve_sec: float = DEFAULT_RESERVE_SEC,
        checkpoint_tokens: int = CHECKPOINT_TOKENS,
    ) -> None:
        self.session = session
        self.gate = HarborToolGate(limit=max_in_flight)
        self.state = HarnessState()
        self.reserve_sec = reserve_sec
        self.checkpoint_tokens = checkpoint_tokens
        self.prompt_tokens = 0
        self.baseline: Stage0BaselineSnapshot | None = None

    def capture_baseline(self, workspace_root: str | Path) -> Stage0BaselineSnapshot:
        """Snapshots pre-existing workspace files before any worker mutation."""
        self.baseline = Stage0BaselineSnapshot.capture(Path(workspace_root))
        return self.baseline

    async def guarded_model_call(
        self,
        coro_factory: Callable[[], Awaitable[Any]],
    ) -> Any:
        """Enforces 15 s reserve gate, cancel race, and 0-token startup retry."""
        if not can_start_model_request(self.session.time_left(), self.reserve_sec):
            raise BudgetExhausted("wall-clock reserve reached before model call")

        call_task = asyncio.create_task(coro_factory())
        cancel_task = asyncio.create_task(self.session.cancelled.wait())
        try:
            done, _ = await asyncio.wait(
                {call_task, cancel_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
            if cancel_task in done and not call_task.done():
                call_task.cancel()
                raise asyncio.CancelledError("session cancelled during model call")
            return call_task.result()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if not self.state.has_model_output:
                raise StartupProviderError(
                    f"unrecoverable provider error before first output token: {exc}"
                ) from exc
            raise
        finally:
            for t in (call_task, cancel_task):
                if not t.done():
                    t.cancel()

    def record_assistant_turn(
        self,
        messages: list[dict[str, Any]],
        turn: dict[str, Any],
        *,
        prompt_tokens: int = 0,
        output_tokens: int = 0,
    ) -> bool:
        """Tracks token usage and appends `turn` only if non-empty."""
        if prompt_tokens > 0:
            self.prompt_tokens = prompt_tokens
        self.state.record_usage(output_tokens)
        return append_assistant_turn(messages, turn)

    async def execute_tool_batch(
        self,
        tool_calls: list[dict[str, Any]],
        executor: Callable[[str, dict[str, Any]], Awaitable[str]],
    ) -> list[dict[str, Any]]:
        """Canonicalizes args (`allow_nan=False`), runs <=8 concurrent, tracks mutations."""
        results = await self.gate.run_batch(tool_calls, executor)
        tool_messages: list[dict[str, Any]] = []
        for call_id, output, mutated in results:
            if mutated:
                self.state.mark_mutated()
            tool_messages.append({
                "role": "tool",
                "tool_call_id": call_id,
                "content": output,
            })
        return tool_messages

    async def maybe_checkpoint(
        self,
        messages: list[dict[str, Any]],
        summarize_fn: Callable[[list[dict[str, Any]]], Awaitable[str]],
    ) -> bool:
        """Compacts older turns into a discrete 4-block checkpoint at >=150K tokens."""
        if self.prompt_tokens < self.checkpoint_tokens:
            return False
        if not can_start_model_request(self.session.time_left(), self.reserve_sec):
            return False

        cut = len(messages) - KEEP_RECENT_MESSAGES
        while cut > 3 and messages[cut].get("role") == "tool":
            cut -= 1
        if cut < 10:
            return False

        prompt_msgs = messages[:cut] + [
            {"role": "user", "content": FOUR_BLOCK_CHECKPOINT_PROMPT}
        ]
        checkpoint = (await self.guarded_model_call(lambda: summarize_fn(prompt_msgs))).strip()
        if not checkpoint:
            return False

        messages[:] = (
            messages[:2]
            + [{
                "role": "user",
                "content": (
                    "## State Checkpoint (earlier turns compacted at 150K tokens)\n"
                    f"{checkpoint}"
                ),
            }]
            + messages[cut:]
        )
        self.prompt_tokens = sum(len(str(m.get("content") or "")) for m in messages) // 4
        await self.session.log(f"checkpoint: compacted {cut - 2} turns into 4-block state")
        return True

    @staticmethod
    def check_verifier(raw_reply: str | None) -> VerifierVerdict:
        """Strict verifier parser: empty/timed-out reply is always FAIL."""
        return parse_verifier_verdict(raw_reply)

    async def finalize(
        self,
        summary: str,
        deterministic_verify: Callable[[Any], Awaitable[tuple[bool, str]]],
        *,
        workspace_root: str | Path | None = None,
        min_verify_sec: float = 20.0,
    ) -> str:
        """Runs Stage-0 baseline diff + deterministic re-verify before `done`."""
        async def _combined_verify(sess: Any) -> tuple[bool, str]:
            ok, report = await deterministic_verify(sess)
            if self.baseline is not None and workspace_root is not None:
                audit = self.baseline.audit(Path(workspace_root))
                if not audit.passed:
                    ok = False
                    findings = "; ".join(str(f) for f in audit.findings[:10])
                    report = f"{report} | Stage-0 audit FAIL: {findings}".strip(" |")
            return ok, report

        return await finalize_with_reverify(
            self.session,
            self.state,
            summary,
            _combined_verify,
            min_verify_sec=min_verify_sec,
        )
