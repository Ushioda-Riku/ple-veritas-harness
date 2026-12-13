"""Streamable HTTP MCP Bridge & Dynamic Tool Router for PLE Task Containers.

Connects to every `session.mcp_servers` endpoint via `taskbridge.MCPClient`.
- When total MCP tool catalog JSON <= 40 KB and fits within 128 OpenAI tools,
  registers tools directly as `<server>__<tool>`.
- When catalog is larger (~500 KB), exposes `mcp_find` + `mcp_call` meta-tools
  so the immutable tool prefix stays compact and cache-friendly.
"""

from __future__ import annotations

import json
import re
from typing import Any

DIRECT_MCP_CHARS = 40_000
MAX_TOTAL_TOOLS = 128
SAFE_NAME_RE = re.compile(r"[^a-zA-Z0-9_-]+")


def _safe_name(server: str, tool: str) -> str:
    raw = f"mcp_{server}__{tool}"
    return SAFE_NAME_RE.sub("_", raw)[:64]


class MCPBridge:
    """Manages connections and tool dispatch to all task-local MCP servers."""

    def __init__(self) -> None:
        self.clients: dict[str, Any] = {}
        self.catalog: list[dict[str, Any]] = []  # [{server, name, fn_name, description, schema}]
        self.direct_map: dict[str, tuple[str, str]] = {}  # fn_name -> (server, tool_name)
        self.mode: str = "none"  # "none" | "direct" | "meta"

    async def connect_all(self, session: Any, taskbridge_mod: Any, base_tool_count: int = 6) -> list[dict[str, Any]]:
        """Initialize all task MCP servers and return OpenAI tool definitions to expose."""
        servers = getattr(session, "mcp_servers", None) or []
        if not servers:
            self.mode = "none"
            return []

        for srv in servers:
            name = srv.get("name") or "apps"
            url = srv.get("url")
            if not url:
                continue
            try:
                client = taskbridge_mod.MCPClient(session, url)
                await client.initialize()
                tools = await client.list_tools()
                self.clients[name] = client
                for t in tools:
                    tname = t.get("name", "")
                    if not tname:
                        continue
                    self.catalog.append({
                        "server": name,
                        "name": tname,
                        "fn_name": _safe_name(name, tname),
                        "description": t.get("description") or f"MCP tool {tname} on {name}",
                        "schema": t.get("inputSchema") or {"type": "object", "properties": {}},
                    })
                await session.log(f"mcp: connected to {name} ({len(tools)} tools)")
            except Exception as exc:
                await session.log(f"mcp: failed to connect to {name} ({url}): {exc}")

        if not self.catalog:
            self.mode = "none"
            return []

        direct_defs = [
            {
                "type": "function",
                "function": {
                    "name": item["fn_name"],
                    "description": f"[MCP:{item['server']}] {item['description']}"[:1024],
                    "parameters": item["schema"],
                },
            }
            for item in self.catalog
        ]
        total_chars = len(json.dumps(direct_defs))
        if total_chars <= DIRECT_MCP_CHARS and (base_tool_count + len(direct_defs)) <= MAX_TOTAL_TOOLS:
            self.mode = "direct"
            for item in self.catalog:
                self.direct_map[item["fn_name"]] = (item["server"], item["name"])
            return direct_defs

        self.mode = "meta"
        return [
            {
                "type": "function",
                "function": {
                    "name": "mcp_find",
                    "description": (
                        f"Search {len(self.catalog)} task MCP tools by keyword and return matching "
                        "tool names, descriptions, and JSON input schemas."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string", "description": "Keyword or substring to search"},
                            "limit": {"type": "integer", "description": "Max results (default 15)"},
                        },
                        "required": ["query"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "mcp_call",
                    "description": "Invoke a task MCP tool by server name, tool name, and arguments object.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "server": {"type": "string"},
                            "tool_name": {"type": "string"},
                            "arguments": {"type": "object"},
                        },
                        "required": ["server", "tool_name", "arguments"],
                    },
                },
            },
        ]

    def catalog_summary(self) -> str:
        if not self.catalog:
            return "No task MCP servers."
        by_srv: dict[str, list[str]] = {}
        for item in self.catalog:
            by_srv.setdefault(item["server"], []).append(item["name"])
        lines = [f"MCP mode={self.mode} ({len(self.catalog)} tools total):"]
        for srv, names in by_srv.items():
            preview = ", ".join(names[:25])
            more = f" ... (+{len(names) - 25} more; use mcp_find)" if len(names) > 25 else ""
            lines.append(f"- server `{srv}`: {preview}{more}")
        return "\n".join(lines)

    async def dispatch(self, fn_name: str, args: dict[str, Any]) -> str | None:
        """Execute an MCP tool call if `fn_name` belongs to this bridge, else return None."""
        if fn_name == "mcp_find":
            q = str(args.get("query", "")).lower().strip()
            lim = min(max(int(args.get("limit", 15)), 1), 40)
            hits = [
                item
                for item in self.catalog
                if not q or q in item["name"].lower() or q in item["description"].lower() or q in item["server"].lower()
            ][:lim]
            return json.dumps(
                [
                    {
                        "server": h["server"],
                        "tool_name": h["name"],
                        "description": h["description"][:300],
                        "parameters": h["schema"],
                    }
                    for h in hits
                ],
                indent=2,
            )

        if fn_name == "mcp_call":
            srv = str(args.get("server", ""))
            tname = str(args.get("tool_name", ""))
            targs = args.get("arguments") or {}
            return await self._invoke(srv, tname, targs)

        if fn_name in self.direct_map:
            srv, tname = self.direct_map[fn_name]
            return await self._invoke(srv, tname, args)

        return None

    async def _invoke(self, server: str, tool_name: str, arguments: dict[str, Any]) -> str:
        client = self.clients.get(server)
        if client is None:
            return f"error: unknown MCP server {server!r}; available: {sorted(self.clients)}"
        try:
            res = await client.call_tool(tool_name, arguments)
            if isinstance(res, (dict, list)):
                return json.dumps(res, indent=2, ensure_ascii=False)
            return str(res)
        except Exception as exc:
            return f"error: MCP call {server}.{tool_name} failed: {type(exc).__name__}: {exc}"
