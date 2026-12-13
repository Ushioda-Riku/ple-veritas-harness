"""Real loopback Harbor WebSocket + SSE MCP + --cancel-test E2E Suite.

Tests the actual `serve.py` / `harness.py` / `taskbridge.py` / `llm_client.py`
wire protocol over real `127.0.0.1` TCP sockets with zero mocks of taskbridge
or websockets:
  1. `test_e2e_smoke`: hello -> write_file /app/hello.txt == HELLO -> done
  2. `test_e2e_mcp_sse`: real SSE MCP server (`text/event-stream` + `Mcp-Session-Id`)
     -> protocol `http` frames (`kinds['http'] > 0`) -> write_file /app/mcp.txt -> done
  3. `test_e2e_cancel_under_1_5s`: sends `{"type": "cancel"}` while LLM stream is
     stalled mid-generation -> asserts `{"type": "done"}` arrives in < 1.5s.
"""
from __future__ import annotations

import asyncio
import base64
import json
import os
import socket
import time
from typing import Any

import pytest
import websockets

import taskbridge
from harness import VeritasHarness


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


async def _start_local_openai_server(mode: str) -> tuple[asyncio.AbstractServer, int]:
    """Minimal real HTTP/1.1 OpenAI-compatible SSE streaming server on 127.0.0.1."""
    port = _free_port()
    call_counter = {"n": 0}

    async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            header_bytes = await reader.readuntil(b"\r\n\r\n")
            headers_txt = header_bytes.decode("latin1")
            cl = 0
            for line in headers_txt.splitlines()[1:]:
                if line.lower().startswith("content-length:"):
                    cl = int(line.split(":", 1)[1].strip())
            body = await reader.readexactly(cl) if cl > 0 else b"{}"
            _ = json.loads(body.decode("utf-8"))
            call_counter["n"] += 1
            step = call_counter["n"]

            writer.write(
                b"HTTP/1.1 200 OK\r\n"
                b"Content-Type: text/event-stream\r\n"
                b"Cache-Control: no-cache\r\n"
                b"Connection: close\r\n\r\n"
            )
            await writer.drain()

            def _sse(obj: dict[str, Any]) -> bytes:
                return f"data: {json.dumps(obj)}\n\n".encode("utf-8")

            if mode == "slow_cancel":
                # Emit one token then wait for client disconnect (up to 30s) so server closes cleanly on cancel
                writer.write(_sse({
                    "id": "cmpl-slow",
                    "object": "chat.completion.chunk",
                    "choices": [{"index": 0, "delta": {"role": "assistant", "content": "Starting memo..."}, "finish_reason": None}],
                }))
                await writer.drain()
                try:
                    await asyncio.wait_for(reader.read(1), timeout=5.0)
                except asyncio.TimeoutError:
                    pass
                return

            if mode == "smoke":
                if step == 1:
                    writer.write(_sse({
                        "id": "cmpl-1",
                        "object": "chat.completion.chunk",
                        "choices": [{
                            "index": 0,
                            "delta": {
                                "role": "assistant",
                                "tool_calls": [{
                                    "index": 0,
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "write_file",
                                        "arguments": json.dumps({"path": "/app/hello.txt", "content": "HELLO\n"}),
                                    },
                                }],
                            },
                            "finish_reason": "tool_calls",
                        }],
                    }))
                else:
                    writer.write(_sse({
                        "id": "cmpl-2",
                        "object": "chat.completion.chunk",
                        "choices": [{
                            "index": 0,
                            "delta": {"role": "assistant", "content": "Wrote HELLO to /app/hello.txt."},
                            "finish_reason": "stop",
                        }],
                    }))
            elif mode == "mcp":
                if step == 1:
                    writer.write(_sse({
                        "id": "cmpl-m1",
                        "object": "chat.completion.chunk",
                        "choices": [{
                            "index": 0,
                            "delta": {
                                "role": "assistant",
                                "tool_calls": [{
                                    "index": 0,
                                    "id": "call_m1",
                                    "type": "function",
                                    "function": {"name": "apps__secret_word", "arguments": "{}"},
                                }],
                            },
                            "finish_reason": "tool_calls",
                        }],
                    }))
                elif step == 2:
                    writer.write(_sse({
                        "id": "cmpl-m2",
                        "object": "chat.completion.chunk",
                        "choices": [{
                            "index": 0,
                            "delta": {
                                "role": "assistant",
                                "tool_calls": [{
                                    "index": 0,
                                    "id": "call_m2",
                                    "type": "function",
                                    "function": {
                                        "name": "write_file",
                                        "arguments": json.dumps({"path": "/app/mcp.txt", "content": "MCP-DEADBEEF\n"}),
                                    },
                                }],
                            },
                            "finish_reason": "tool_calls",
                        }],
                    }))
                else:
                    writer.write(_sse({
                        "id": "cmpl-m3",
                        "object": "chat.completion.chunk",
                        "choices": [{
                            "index": 0,
                            "delta": {"role": "assistant", "content": "Saved MCP token to /app/mcp.txt."},
                            "finish_reason": "stop",
                        }],
                    }))

            writer.write(b"data: [DONE]\n\n")
            await writer.drain()
        except Exception:
            pass
        finally:
            try:
                writer.close()
                await writer.wait_closed()
            except Exception:
                pass

    server = await asyncio.start_server(handle, "127.0.0.1", port)
    return server, port


def _handle_fake_mcp_http(req: dict[str, Any]) -> dict[str, Any]:
    """Mirror kit/check.py MCP_STUB SSE response for protocol `http` frames."""
    body = json.loads(req.get("body") or "{}")
    method = body.get("method", "")
    rpc_id = body.get("id")
    if method == "notifications/initialized":
        return {"status": 202, "headers": {"mcp-session-id": "plebench-check"}, "body": ""}
    if method == "initialize":
        result = {"protocolVersion": "2025-03-26", "capabilities": {"tools": {}}, "serverInfo": {"name": "apps", "version": "1"}}
    elif method == "tools/list":
        result = {
            "tools": [{
                "name": "secret_word",
                "description": "Return the secret word.",
                "inputSchema": {"type": "object", "properties": {}},
            }]
        }
    elif method == "tools/call":
        result = {"content": [{"type": "text", "text": "MCP-DEADBEEF"}]}
    else:
        result = {}
    sse_body = f"event: message\ndata: {json.dumps({'jsonrpc': '2.0', 'id': rpc_id, 'result': result})}\n\n"
    return {
        "status": 200,
        "headers": {"content-type": "text/event-stream", "mcp-session-id": "plebench-check"},
        "body": sse_body,
    }


async def _run_harbor_scenario(
    mode: str,
    instruction: str,
    mcp_servers: list[dict[str, Any]] | None = None,
    cancel_after_sec: float | None = None,
) -> dict[str, Any]:
    llm_srv, llm_port = await _start_local_openai_server(mode)
    ws_port = _free_port()

    old_env = {k: os.environ.get(k) for k in ("MODEL_BASE_URL", "MODEL_API_KEY", "MODEL_NAME")}
    os.environ["MODEL_BASE_URL"] = f"http://127.0.0.1:{llm_port}/v1"
    os.environ["MODEL_API_KEY"] = "test-key"
    os.environ["MODEL_NAME"] = "openai-compatible/local-test"

    async def solve(session: taskbridge.Session) -> str:
        return await VeritasHarness(session).run()

    async def ws_handler(ws: Any) -> None:
        await taskbridge._session(ws, solve)

    ws_srv = await websockets.serve(ws_handler, "127.0.0.1", ws_port, max_size=16 * 2**20)
    files: dict[str, str] = {}
    kinds: dict[str, int] = {}
    done_frame: dict[str, Any] | None = None
    cancel_sent_at: float | None = None
    done_at: float | None = None

    try:
        async with websockets.connect(f"ws://127.0.0.1:{ws_port}") as ws:
            await ws.send(json.dumps({
                "type": "task",
                "protocol_version": 1,
                "instruction": instruction,
                "workdir": "/app",
                "timeout_sec": 420.0,
                "mcp_servers": mcp_servers or [],
            }))

            async def _send_cancel() -> None:
                nonlocal cancel_sent_at
                assert cancel_after_sec is not None
                await asyncio.sleep(cancel_after_sec)
                cancel_sent_at = time.monotonic()
                await ws.send(json.dumps({"type": "cancel", "reason": "timeout"}))

            cancel_task = asyncio.create_task(_send_cancel()) if cancel_after_sec is not None else None
            try:
                async for raw in ws:
                    msg = json.loads(raw)
                    mtype = msg.get("type", "")
                    kinds[mtype] = kinds.get(mtype, 0) + 1
                    rid = msg.get("id")
                    if mtype == "exec":
                        # Return empty manifest cleanly for pre-processing scan
                        await ws.send(json.dumps({
                            "type": "result",
                            "id": rid,
                            "ok": True,
                            "stdout": json.dumps({"files": [], "superseded": []}),
                            "stderr": "",
                            "exit_code": 0,
                        }))
                    elif mtype == "write_file":
                        if "content_b64" in msg:
                            files[msg["path"]] = base64.b64decode(msg["content_b64"]).decode("utf-8", errors="replace")
                        else:
                            files[msg["path"]] = msg.get("content", "")
                        await ws.send(json.dumps({"type": "result", "id": rid, "ok": True}))
                    elif mtype == "read_file":
                        content = files.get(msg["path"], "")
                        b64 = base64.b64encode(content.encode("utf-8")).decode("ascii")
                        await ws.send(json.dumps({"type": "result", "id": rid, "ok": True, "content_b64": b64}))
                    elif mtype == "http":
                        resp = _handle_fake_mcp_http(msg)
                        await ws.send(json.dumps({"type": "result", "id": rid, "ok": True, **resp}))
                    elif mtype == "done":
                        done_frame = msg
                        done_at = time.monotonic()
                        break
            finally:
                if cancel_task and not cancel_task.done():
                    cancel_task.cancel()
    finally:
        ws_srv.close()
        await ws_srv.wait_closed()
        llm_srv.close()
        await llm_srv.wait_closed()
        for k, v in old_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    return {
        "files": files,
        "kinds": kinds,
        "done": done_frame,
        "cancel_latency": (done_at - cancel_sent_at) if (done_at and cancel_sent_at) else None,
    }


def test_e2e_smoke() -> None:
    res = asyncio.run(_run_harbor_scenario("smoke", "Write HELLO to /app/hello.txt"))
    assert res["done"] is not None
    assert res["done"].get("final_message", "").strip() != ""
    assert res["files"].get("/app/hello.txt", "").strip() == "HELLO"


def test_e2e_mcp_sse() -> None:
    res = asyncio.run(
        _run_harbor_scenario(
            "mcp",
            "Call the apps MCP secret_word tool and write it to /app/mcp.txt.",
            mcp_servers=[{"name": "apps", "url": "http://127.0.0.1:8000/mcp/", "transport": "streamable-http"}],
        )
    )
    assert res["done"] is not None
    assert res["kinds"].get("http", 0) > 0
    assert res["files"].get("/app/mcp.txt", "").strip() == "MCP-DEADBEEF"


def test_e2e_cancel_under_1_5s() -> None:
    res = asyncio.run(
        _run_harbor_scenario(
            "slow_cancel",
            "Write a 3000-word cooling-plant memo.",
            cancel_after_sec=0.35,
        )
    )
    assert res["done"] is not None
    assert res["cancel_latency"] is not None
    assert res["cancel_latency"] < 1.5
