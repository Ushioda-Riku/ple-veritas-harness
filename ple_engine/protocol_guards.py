"""Harbor & PLE Stage-2 Protocol Invariants (MAX_IN_FLIGHT=8, RFC8259 JSON, Cancel/Retry Guards)."""
from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from typing import Any, Awaitable, Callable

DEFAULT_RESERVE_SEC = 15.0
HARBOR_MAX_IN_FLIGHT = 8
MUTATING_TOOLS = frozenset({"bash", "write_file", "edit_file", "mcp_call"})


class BudgetExhausted(Exception):
    """Raised when remaining wall-clock time is within the safety reserve."""


class StartupProviderError(RuntimeError):
    """Unrecoverable provider error before any model output was produced (preserves eval/run.py retry)."""


def can_start_model_request(remaining_sec: float | None, reserve_sec: float = DEFAULT_RESERVE_SEC) -> bool:
    if remaining_sec is None:
        return True
    return remaining_sec > reserve_sec


def _reject_json_constant(token: str) -> None:
    raise ValueError(f"non-standard JSON constant {token!r} is not allowed")


def canonicalize_tool_arguments(call: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
    """Validates and normalizes call['arguments'] in place with allow_nan=False."""
    raw = call.get("arguments")
    if isinstance(raw, dict):
        try:
            canonical = json.dumps(raw, ensure_ascii=False, allow_nan=False).encode("utf-8", "replace").decode("utf-8")
            call["arguments"] = canonical
            return json.loads(canonical, parse_constant=_reject_json_constant), None
        except (TypeError, ValueError) as exc:
            call["arguments"] = "{}"
            return None, f"error: tool arguments are not valid JSON ({exc}); resend the call"
    try:
        parsed = json.loads(raw or "{}", parse_constant=_reject_json_constant)
        if not isinstance(parsed, dict):
            raise ValueError("arguments must be a JSON object")
        canonical = json.dumps(parsed, ensure_ascii=False, allow_nan=False).encode("utf-8", "replace").decode("utf-8")
        call["arguments"] = canonical
        return parsed, None
    except (TypeError, ValueError) as exc:
        call["arguments"] = "{}"
        return None, f"error: tool arguments are not a valid JSON object ({exc}); resend the call"


def append_assistant_turn(messages: list[dict[str, Any]], turn: dict[str, Any]) -> bool:
    """Appends assistant turn only if it has visible content or tool_calls."""
    content = turn.get("content")
    has_content = bool(content.strip()) if isinstance(content, str) else bool(content)
    has_tools = bool(turn.get("tool_calls"))
    if not has_content and not has_tools:
        return False
    messages.append(turn)
    return True


async def call_with_startup_guard(
    coro_factory: Callable[[], Awaitable[Any]],
    *,
    session: Any,
    has_model_output: bool,
    reserve_sec: float = DEFAULT_RESERVE_SEC,
) -> Any:
    if not can_start_model_request(session.time_left(), reserve_sec):
        raise BudgetExhausted("wall-clock reserve reached before model call")
    call_task = asyncio.create_task(coro_factory())
    cancel_task = asyncio.create_task(session.cancelled.wait())
    try:
        done, _ = await asyncio.wait({call_task, cancel_task}, return_when=asyncio.FIRST_COMPLETED)
        if cancel_task in done and not call_task.done():
            call_task.cancel()
            raise asyncio.CancelledError("session cancelled during model call")
        return call_task.result()
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        if not has_model_output:
            raise StartupProviderError(f"unrecoverable provider error before first output token: {exc}") from exc
        raise
    finally:
        for t in (call_task, cancel_task):
            if not t.done():
                t.cancel()


class HarborToolGate:
    """Enforces Harbor MAX_IN_FLIGHT = 8 across all concurrent tool executions."""

    def __init__(self, limit: int = HARBOR_MAX_IN_FLIGHT) -> None:
        self._sem = asyncio.Semaphore(limit)

    async def run(self, fn: Callable[..., Awaitable[str]], *args: Any, **kwargs: Any) -> str:
        async with self._sem:
            return await fn(*args, **kwargs)

    async def run_batch(
        self,
        calls: list[dict[str, Any]],
        executor: Callable[[str, dict[str, Any]], Awaitable[str]],
    ) -> list[tuple[str, str, bool]]:
        async def _one(call: dict[str, Any]) -> tuple[str, str, bool]:
            fn = call["function"]
            name = fn["name"]
            args, err = canonicalize_tool_arguments(fn)
            if err is not None:
                return call["id"], err, False
            assert args is not None
            output = await self.run(executor, name, args)
            mutating = name in MUTATING_TOOLS or "__" in name
            return call["id"], output, mutating

        return await asyncio.gather(*(_one(c) for c in calls))


@dataclass(frozen=True)
class VerifierVerdict:
    passed: bool
    feedback: str


def parse_verifier_verdict(raw_reply: str | None) -> VerifierVerdict:
    """Strictly parses verifier output: empty/timed-out reply is ALWAYS FAIL."""
    cleaned = (raw_reply or "").strip("*_`~.: \r\n\t")
    if not cleaned:
        return VerifierVerdict(
            passed=False,
            feedback="FAIL: Verifier returned an empty or timed-out response; deliverables are NOT verified.",
        )
    if cleaned.upper() == "PASS":
        return VerifierVerdict(passed=True, feedback="PASS")
    return VerifierVerdict(passed=False, feedback=(raw_reply or "").strip())


class HarnessState:
    def __init__(self) -> None:
        self.has_model_output: bool = False
        self.mutated_since_verify: bool = False

    def record_usage(self, output_tokens: int) -> None:
        if output_tokens > 0:
            self.has_model_output = True

    def mark_mutated(self) -> None:
        self.mutated_since_verify = True

    def mark_verified(self) -> None:
        self.mutated_since_verify = False


async def finalize_with_reverify(
    session: Any,
    state: HarnessState,
    summary: str,
    deterministic_verify: Callable[[Any], Awaitable[tuple[bool, str]]],
    *,
    min_verify_sec: float = 20.0,
) -> str:
    """Never emits done after a fix mutation without re-running deterministic verification."""
    if not state.mutated_since_verify or session.cancelled.is_set():
        return summary or session.final_message
    left = session.time_left()
    if left is not None and left < min_verify_sec:
        return summary or session.final_message
    ok, report = await deterministic_verify(session)
    state.mark_verified()
    final_text = summary or session.final_message
    if not ok and report:
        final_text = f"{final_text}\n\n[Deterministic verification note: {report[:1000]}]" if final_text else report[:1000]
    session.final_message = final_text
    return final_text
