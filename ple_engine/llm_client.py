"""Unified Streaming LLM Client with Prompt Caching, Dynamic Reasoning Effort & APEC Compaction.

Supports all 11 Google-sponsored `google-cloud/*` models and local `openai-compatible/*`
servers through `MODEL_BASE_URL` / `MODEL_API_KEY` / `MODEL_NAME`.
- Claude: explicit `cache_control: {"type": "ephemeral"}` breakpoints; never passes
  forbidden parameters (`temperature`, `top_p`, `top_k`, `budget_tokens`, `tool_choice=required`).
- Gemini 4: preserves `extra_content` thought signatures on streamed tool calls; clamps
  `reasoning_effort` to `{low, medium, high}` (never `max` or `thinkingBudget`).
- Epoch-based APEC compaction: keeps Zones 1-3 (frozen tools + system prompt + immutable
  manifest/constraints) intact and compacts Zone 4 only at epoch boundaries.
"""

from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import math
import os
import re
import time
from typing import Any, Literal

import openai

MODEL = os.environ.get("MODEL_NAME", "")
MAX_EFFORT_MODELS = ("claude", "glm", "gpt-6", "deepseek-v4")
IS_CLAUDE = "claude" in MODEL.lower()
IS_GEMINI = "gemini" in MODEL.lower()

MAX_OUTPUT_TOKENS = int(os.environ.get("MAX_OUTPUT_TOKENS", "32000"))


def resolve_compact_at_tokens(model_name: str = MODEL, env_val: str | None = None) -> int:
    """Resolve model-aware context compaction threshold (supports integer or 'auto')."""
    raw = (env_val if env_val is not None else os.environ.get("COMPACT_AT_TOKENS", "auto")).strip().lower()
    if raw and raw != "auto":
        try:
            parsed = int(raw)
            if parsed > 0:
                return parsed
        except ValueError:
            pass
    low = (model_name or "").lower()
    if "gemini" in low:
        return 320_000
    if "gpt-6" in low or "gpt-5" in low:
        return 200_000
    if any(k in low for k in ("claude", "opus", "sonnet", "fable")):
        return 150_000
    return 96_000


COMPACT_AT_TOKENS = resolve_compact_at_tokens(MODEL)
RETRY_WAITS = (5, 15, 30, 60, 120)
RESULT_CHARS = 20_000
MAX_NUDGES = 3
WRAP_UP_SEC = 240
WRAP_UP: dict[str, str] = {
    "role": "user",
    "content": "Time is almost up. Stop calling tools and write your final summary of deliverables now.",
}

CONTEXT_FULL_RE = re.compile(
    r"context.?(length|window|size|limit)|maximum context|too many tokens"
    r"|prompt is too long|maximum prompt length|exceed[^.]{0,40}(token|context)",
    re.I,
)
CONTEXT_FULL = CONTEXT_FULL_RE


def resolve_reasoning_effort(model_name: str = MODEL) -> str:
    """Resolve provider-valid default effort aligned with Harbor plan-verify/serve.py."""
    env_eff = os.environ.get("REASONING_EFFORT", "").strip()
    if env_eff:
        return env_eff
    low = model_name.lower()
    return "max" if any(m in low for m in MAX_EFFORT_MODELS) else "high"


def clip_tool_output(text: str, limit: int = RESULT_CHARS) -> str:
    """Middle-truncate oversized tool outputs to preserve both header and trailing traceback."""
    if len(text) <= limit:
        return text
    half = limit // 2
    cut = len(text) - limit
    return f"{text[:half]}\n[... {cut} characters cut ...]\n{text[-half:]}"


def apply_nudge_step(
    messages: list[dict[str, Any]],
    content: str,
    finish_reason: str | None,
    wrap_up: bool,
    nudges: int,
    head: str,
) -> tuple[bool, str, int, str]:
    """Handle empty or length-truncated replies without appending empty assistant turns."""
    cut = finish_reason == "length"
    if wrap_up or (content and not cut) or nudges >= MAX_NUDGES:
        return True, head + (content or ""), nudges, head
    if content:
        messages.append({"role": "assistant", "content": content})
        head = head + content
    nudges += 1
    nudge_msg = (
        "Your reply was cut off; continue where it stopped."
        if cut
        else "Continue, and finish with your answer."
    )
    messages.append({"role": "user", "content": nudge_msg})
    return False, "", nudges, head


def ensure_wrap_up_message(messages: list[dict[str, Any]]) -> bool:
    """Append WRAP_UP at most once (idempotent across retries) using a fresh copy."""
    if messages and messages[-1] == WRAP_UP:
        return False
    messages.append(dict(WRAP_UP))
    return True
UNSUPPORTED_RE = re.compile(
    r"unsupported|unrecogni[sz]ed|unknown|not supported|does not support"
    r"|not (allowed|permitted)|extra (inputs|fields)|unexpected",
    re.I,
)
THINK_TAG_RE = re.compile(r"<think>.*?</think>\s*", re.S)


@dataclasses.dataclass
class LLMReply:
    text: str
    tool_calls: list[dict[str, Any]]
    raw_message: dict[str, Any]
    finish_reason: str | None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cache_read_tokens: int = 0


def visible_text(text: str) -> str:
    return THINK_TAG_RE.sub("", text or "").strip()


def map_effort(tier: Literal["low", "medium", "high", "max"], model_name: str = MODEL) -> str:
    """Map logical effort tier to provider-valid `reasoning_effort` value."""
    low_m = model_name.lower()
    if "gemini" in low_m:
        # Gemini 4 rejects 'max' in OpenAI Chat Completions; 'high' is maximum
        return "high" if tier == "max" else tier
    if any(k in low_m for k in MAX_EFFORT_MODELS):
        return tier
    return "high" if tier == "max" else tier


def apply_cache_markers(messages: list[dict[str, Any]], model_name: str = MODEL) -> list[dict[str, Any]]:
    """Apply Claude explicit prompt-cache breakpoints on immutable prefix & latest turn."""
    if "claude" not in model_name.lower() or not messages:
        return messages
    out = list(messages)
    # Breakpoint 1: system prompt (index 0)
    # Breakpoint 2: immutable manifest/constraints user message (index 1, if len > 3)
    # Breakpoint 3: newest message (index -1)
    targets = {0, len(out) - 1}
    if len(out) > 3:
        targets.add(1)
    for idx in targets:
        m = out[idx]
        content = m.get("content")
        if isinstance(content, str) and content:
            out[idx] = {
                **m,
                "content": [
                    {"type": "text", "text": content, "cache_control": {"type": "ephemeral"}}
                ],
            }
        elif isinstance(content, list) and content:
            blocks = list(content)
            last_blk = dict(blocks[-1]) if isinstance(blocks[-1], dict) else {"type": "text", "text": str(blocks[-1])}
            last_blk["cache_control"] = {"type": "ephemeral"}
            blocks[-1] = last_blk
            out[idx] = {**m, "content": blocks}
    return out


from ple_engine.deadline_scheduler import await_with_cancel_and_deadline


class VeritasLLMClient:
    """Resilient streaming OpenAI-compatible client with adaptive effort & cache accounting."""

    def __init__(
        self,
        model: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        max_output_tokens: int = MAX_OUTPUT_TOKENS,
        compact_at_tokens: int | None = None,
    ) -> None:
        self.model = model or os.environ.get("MODEL_NAME", "")
        self.client = openai.AsyncOpenAI(
            base_url=base_url or os.environ.get("MODEL_BASE_URL") or os.environ.get("OPENAI_BASE_URL"),
            api_key=api_key or os.environ.get("MODEL_API_KEY") or os.environ.get("OPENAI_API_KEY") or "none",
            max_retries=0,
            timeout=900.0,
        )
        self.max_output_tokens = max_output_tokens
        self.compact_at_tokens = (
            compact_at_tokens
            if compact_at_tokens is not None
            else resolve_compact_at_tokens(self.model)
        )
        self._use_reasoning_effort = True
        self._use_max_completion_tokens = True
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_cache_read_tokens = 0
        self.call_count = 0
        # Loop 6: Gemini 4 Neon EOQ cache epoch, 4.5-min idle compaction & snap-back telemetry
        self._epoch_turns = 0
        self._last_call_monotonic: float | None = None
        self._ema_cache_miss_rate: float = 0.05
        self._last_prompt_tokens: int = 0
        self.snapback_warnings: int = 0
        self.opportunistic_compactions: int = 0
        self._canonical_turns: list[dict[str, Any]] = []

    def compute_eoq_epoch_turns(
        self,
        m_budget_tokens: int = 12_000,
        delta_tokens: int = 4_000,
        c_comp: float = 0.0,
        c_read: float = 0.05,
        c_write: float = 1.25,
        gamma: float = 0.01,
        k_min: int = 4,
        k_max: int = 20,
    ) -> int:
        """Compute Gemini 4 Neon EOQ optimal epoch length k* clamped to [k_min, k_max]."""
        p_miss = max(0.0, min(1.0, self._ema_cache_miss_rate))
        c_eff = (1.0 - p_miss) * c_read + p_miss * c_write
        numer = 2.0 * max(0.0, (c_write - c_eff) * (m_budget_tokens - delta_tokens) + c_comp)
        denom = max(1e-9, (c_eff + 2.0 * gamma) * max(1, delta_tokens))
        k_star = int(round(math.sqrt(numer / denom))) if numer > 0.0 else k_min
        return max(k_min, min(k_max, k_star))

    def should_opportunistic_compact(
        self,
        messages: list[dict[str, Any]],
        *,
        now_monotonic: float | None = None,
        idle_threshold_sec: float = 270.0,
        s_plus_m_tokens: int = 32_000,
    ) -> bool:
        """Trigger opportunistic compaction after >=4.5 min idle when context > S+M+20K."""
        if self._last_call_monotonic is None:
            return False
        now = time.monotonic() if now_monotonic is None else now_monotonic
        idle_sec = now - self._last_call_monotonic
        if idle_sec < idle_threshold_sec:
            return False
        est = self.estimate_tokens(messages)
        return est > (s_plus_m_tokens + 20_000)

    def cliff_compact_from_canonical(
        self,
        raw_turns: list[dict[str, Any]],
        *,
        prefix_len: int = 2,
        keep_last: int = 3,
        max_obs_chars: int = 500,
    ) -> list[dict[str, Any]]:
        """CliffCompaction: rebuild compacted history strictly from canonical raw_turns (never compact a compaction)."""
        if len(raw_turns) <= prefix_len + keep_last:
            return [dict(m) for m in raw_turns]
        prefix = [dict(m) for m in raw_turns[:prefix_len]]
        middle = raw_turns[prefix_len:-keep_last]
        tail = [dict(m) for m in raw_turns[-keep_last:]]
        out = list(prefix)
        for idx, m in enumerate(middle):
            item = dict(m)
            if item.get("role") == "tool" and isinstance(item.get("content"), str) and len(item["content"]) > max_obs_chars:
                raw_c = item["content"]
                digest = hashlib.sha256(raw_c.encode("utf-8", errors="replace")).hexdigest()[:12]
                item["content"] = (
                    f"[CLIFF_COMPACTED turn={prefix_len + idx} sha256={digest} bytes={len(raw_c.encode('utf-8', errors='replace'))}]\n"
                    + raw_c[:220]
                    + "\n...\n"
                    + raw_c[-180:]
                )
            out.append(item)
        out.extend(tail)
        return out

    def estimate_tokens(self, messages: list[dict[str, Any]]) -> int:
        total_chars = 0
        for m in messages:
            c = m.get("content")
            if isinstance(c, str):
                total_chars += len(c)
            elif isinstance(c, list):
                total_chars += sum(len(str(x)) for x in c)
            if m.get("tool_calls"):
                total_chars += len(str(m["tool_calls"]))
        return max(1, total_chars // 4)

    async def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        effort: Literal["low", "medium", "high", "max"] = "high",
        tool_choice: Literal["auto", "none"] = "auto",
        timeout_sec: float | None = None,
        session: Any = None,
    ) -> LLMReply:
        """Stream one completion with automatic 400 self-healing and exponential backoff."""
        waits = iter(RETRY_WAITS)
        while True:
            kwargs: dict[str, Any] = {
                "model": self.model,
                "messages": apply_cache_markers(messages, self.model),
                "stream": True,
                "stream_options": {"include_usage": True},
            }
            if tools:
                kwargs["tools"] = tools
                kwargs["tool_choice"] = tool_choice
            if self._use_max_completion_tokens:
                kwargs["max_completion_tokens"] = self.max_output_tokens
            else:
                kwargs["max_tokens"] = self.max_output_tokens
            if self._use_reasoning_effort:
                kwargs["reasoning_effort"] = map_effort(effort, self.model)

            try:
                coro = self._stream_once(kwargs, session=session)
                reply = await (asyncio.wait_for(coro, timeout_sec) if timeout_sec else coro)
                self.call_count += 1
                self._epoch_turns += 1
                self._last_call_monotonic = time.monotonic()
                if self._last_prompt_tokens > 0 and reply.prompt_tokens > self._last_prompt_tokens:
                    delta_tok = reply.prompt_tokens - self._last_prompt_tokens
                    if delta_tok < 2_050:
                        self.snapback_warnings += 1
                if reply.prompt_tokens > 4_096:
                    miss_obs = max(0.0, 1.0 - (reply.cache_read_tokens / max(1, reply.prompt_tokens)))
                    self._ema_cache_miss_rate = 0.8 * self._ema_cache_miss_rate + 0.2 * miss_obs
                self._last_prompt_tokens = reply.prompt_tokens or self._last_prompt_tokens
                self.total_input_tokens += reply.prompt_tokens
                self.total_output_tokens += reply.completion_tokens
                self.total_cache_read_tokens += reply.cache_read_tokens
                if session is not None and (reply.prompt_tokens or reply.completion_tokens):
                    await session.usage(
                        self.model,
                        reply.prompt_tokens,
                        reply.completion_tokens,
                        reply.cache_read_tokens,
                    )
                return reply
            except openai.BadRequestError as exc:
                msg = str(exc)
                if "reasoning_effort" in msg and UNSUPPORTED_RE.search(msg) and self._use_reasoning_effort:
                    self._use_reasoning_effort = False
                    continue
                if "max_completion_tokens" in msg and UNSUPPORTED_RE.search(msg) and self._use_max_completion_tokens:
                    self._use_max_completion_tokens = False
                    continue
                if "stream_options" in msg and UNSUPPORTED_RE.search(msg):
                    # Retry once without stream_options
                    kwargs.pop("stream_options", None)
                    return await self._stream_once(kwargs, session=session)
                if CONTEXT_FULL_RE.search(msg):
                    if self.compact_messages(messages, force=True):
                        if session is not None:
                            await session.log("llm: compacted messages after 400 context-full")
                        continue
                raise
            except (openai.APIError, asyncio.TimeoutError, ConnectionError) as exc:
                status = getattr(exc, "status_code", None)
                if status is not None and status < 500 and status not in (408, 409, 429):
                    raise
                wait = next(waits, None)
                if wait is None:
                    raise
                if session is not None:
                    await session.log(f"llm retry in {wait}s after {type(exc).__name__}: {str(exc)[:180]}")
                await asyncio.sleep(wait)

    async def _stream_once(self, kwargs: dict[str, Any], session: Any = None) -> LLMReply:
        text_parts: list[str] = []
        reasoning_parts: list[str] = []
        calls_by_idx: dict[int, dict[str, Any]] = {}
        finish_reason: str | None = None
        prompt_tok = 0
        comp_tok = 0
        cache_read = 0
        extra_msg_fields: dict[str, Any] = {}
        thinking_blocks: list[dict[str, Any]] = []

        cancel_evt = getattr(session, "cancelled", None) if session is not None else None
        chunk_timeout = float(kwargs.get("timeout", 300.0))
        stream = await await_with_cancel_and_deadline(
            self.client.chat.completions.create(**kwargs),
            cancel_event=cancel_evt,
            timeout_sec=chunk_timeout,
        )
        aiter = stream.__aiter__()
        while True:
            try:
                chunk = await await_with_cancel_and_deadline(
                    aiter.__anext__(),
                    cancel_event=cancel_evt,
                    timeout_sec=chunk_timeout,
                )
            except StopAsyncIteration:
                break
            if cancel_evt is not None and cancel_evt.is_set():
                raise asyncio.CancelledError("Session cancelled mid-stream")
            if getattr(chunk, "usage", None):
                u = chunk.usage
                prompt_tok = getattr(u, "prompt_tokens", 0) or prompt_tok
                comp_tok = getattr(u, "completion_tokens", 0) or comp_tok
                details = getattr(u, "prompt_tokens_details", None)
                if details is not None:
                    cache_read = getattr(details, "cached_tokens", 0) or cache_read
            if not getattr(chunk, "choices", None):
                continue
            ch = chunk.choices[0]
            if ch.finish_reason:
                finish_reason = ch.finish_reason
            delta = ch.delta
            if delta is None:
                continue
            d_dict = delta.model_dump(exclude_none=True)
            if d_dict.get("content"):
                text_parts.append(d_dict["content"])
            if d_dict.get("reasoning_content"):
                reasoning_parts.append(d_dict["reasoning_content"])
            if isinstance(d_dict.get("thinking_blocks"), list):
                for blk in d_dict["thinking_blocks"]:
                    if not isinstance(blk, dict):
                        continue
                    if blk.get("type") == "redacted_thinking" or blk.get("data"):
                        thinking_blocks.append(blk)
                    elif thinking_blocks and not thinking_blocks[-1].get("signature") and thinking_blocks[-1].get("type") == blk.get("type", "thinking"):
                        if blk.get("thinking"):
                            thinking_blocks[-1]["thinking"] = thinking_blocks[-1].get("thinking", "") + blk["thinking"]
                        if blk.get("signature"):
                            thinking_blocks[-1]["signature"] = blk["signature"]
                    else:
                        thinking_blocks.append(dict(blk))
            # Preserve Gemini extra_content if present
            for k, v in d_dict.items():
                if k not in ("role", "content", "tool_calls", "reasoning_content", "reasoning", "refusal", "thinking_blocks"):
                    extra_msg_fields[k] = v

            for tc in d_dict.get("tool_calls") or []:
                idx = tc.get("index", 0)
                slot = calls_by_idx.setdefault(
                    idx,
                    {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
                )
                if tc.get("id"):
                    slot["id"] = tc["id"]
                if tc.get("type"):
                    slot["type"] = tc["type"]
                fn = tc.get("function") or {}
                if fn.get("name"):
                    slot["function"]["name"] += fn["name"]
                if fn.get("arguments"):
                    slot["function"]["arguments"] += fn["arguments"]
                # Preserve Gemini thought signature (`extra_content`) on tool calls!
                for k, v in tc.items():
                    if k not in ("index", "id", "type", "function"):
                        slot[k] = v

        ordered_calls = [calls_by_idx[i] for i in sorted(calls_by_idx)]
        full_text = "".join(text_parts)
        raw_msg: dict[str, Any] = {"role": "assistant", "content": full_text or None}
        if ordered_calls:
            raw_msg["tool_calls"] = ordered_calls
        if reasoning_parts:
            raw_msg["reasoning_content"] = "".join(reasoning_parts)
        signed_thinking = [b for b in thinking_blocks if b.get("signature") or b.get("data")]
        if signed_thinking:
            raw_msg["thinking_blocks"] = signed_thinking
        raw_msg.update(extra_msg_fields)

        return LLMReply(
            text=full_text,
            tool_calls=ordered_calls,
            raw_message=raw_msg,
            finish_reason=finish_reason,
            prompt_tokens=prompt_tok,
            completion_tokens=comp_tok,
            cache_read_tokens=cache_read,
        )

    def compact_messages(self, messages: list[dict[str, Any]], force: bool = False) -> bool:
        """Epoch-based APEC compaction: preserves Zones 1-3 (indices 0..1) and recent tool turns."""
        if not force and self.estimate_tokens(messages) < self.compact_at_tokens:
            return False
        keep_recent = 6 if force else 10
        min_len = 800 if force else 1600
        head_keep, tail_keep = (350, 250) if force else (800, 500)
        tool_indices = [
            i for i, m in enumerate(messages) if i >= 2 and m.get("role") == "tool"
        ]
        targets = tool_indices if force else tool_indices[:-keep_recent]
        changed = False
        for idx in targets:
            content = messages[idx].get("content", "")
            if isinstance(content, str) and len(content) > min_len:
                messages[idx]["content"] = (
                    content[:head_keep]
                    + "\n[... compacted at epoch boundary; full output saved in ledger ...]\n"
                    + content[-tail_keep:]
                )
                changed = True
        return changed
