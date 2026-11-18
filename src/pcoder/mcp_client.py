"""MCP (Model Context Protocol) client: tools from external servers become pcoder tools.

Servers are listed in ~/.pcoder/mcp.json (your own file). A project's own mcp.json is NOT
read, because a cloned repository must not be able to start programs on your machine. Tools
the server marks read-only run freely; any other tool asks for approval the first time it is
used in a session. All output is fenced as untrusted, like web pages.

Example ~/.pcoder/mcp.json:
    {"servers": {"github": {"command": "npx", "args": ["-y", "@modelcontextprotocol/server-github"],
                            "env": {"GITHUB_TOKEN": "..."}}}}
(the Claude-style {"mcpServers": {...}} layout is accepted too)
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pcoder.agent.loop import ToolDef
from pcoder.tools.workspace import cap_output

USER_CONFIG = Path.home() / ".pcoder" / "mcp.json"
CONNECT_TIMEOUT = 25.0
CALL_TIMEOUT = 120.0
RESULT_CAP = 20_000
NAME_LIMIT = 64
Approve = Callable[[str, str, str], Awaitable[bool]]


class McpToolError(Exception):
    """The MCP server reported an error for a tool call."""


@dataclass
class ServerSpec:
    command: str
    args: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    cwd: str | None = None


def load_specs(user_config: Path = USER_CONFIG, project_root: Path | None = None
               ) -> tuple[dict[str, ServerSpec], list[str]]:
    """Read the user's server list. Returns (servers, notes about problems)."""
    notes: list[str] = []
    if project_root is not None:
        for name in ("mcp.json", ".mcp.json", ".pcoder/mcp.json"):
            if (project_root / name).is_file():
                notes.append(f"ignored {name} in the project: only {user_config} is trusted")
                break
    if not user_config.is_file():
        return {}, notes
    try:
        data = json.loads(user_config.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return {}, [*notes, f"could not read {user_config}: {exc}"]
    raw = (data.get("servers") or data.get("mcpServers") or {}) if isinstance(data, dict) else {}
    specs: dict[str, ServerSpec] = {}
    for name, entry in raw.items():
        if not isinstance(entry, dict) or entry.get("disabled"):
            continue
        command = entry.get("command")
        if not isinstance(command, str) or not command.strip():
            notes.append(f"server '{name}' has no command; skipped")
            continue
        args = [str(a) for a in entry.get("args", [])] if isinstance(entry.get("args", []), list) else []
        env = {str(k): str(v) for k, v in (entry.get("env") or {}).items()}
        specs[str(name)] = ServerSpec(command.strip(), args, env, entry.get("cwd"))
    return specs, notes


def _get(obj: Any, *names: str, default: Any = None) -> Any:
    """Read a field under either naming style (MCP 1.x camelCase, 2.x snake_case)."""
    for name in names:
        value = obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)
        if value is not None:
            return value
    return default


def safe_name(server: str, tool: str) -> str:
    name = "mcp__" + re.sub(r"[^A-Za-z0-9_-]", "_", f"{server}__{tool}")
    return name[:NAME_LIMIT]


def result_text(result: Any) -> str:
    parts: list[str] = []
    for block in _get(result, "content", default=[]) or []:
        text = _get(block, "text")
        if text is not None:
            parts.append(str(text))
        else:
            kind = _get(block, "type", default="data")
            parts.append(f"[{kind} content not shown]")
    return "\n".join(parts) or "(no output)"


class _Server:
    """Owns one server connection. The connection must be opened and closed by the same task,
    so it lives inside run(), which waits until told to stop."""

    def __init__(self, name: str, spec: ServerSpec) -> None:
        self.name, self.spec = name, spec
        self.session: Any = None
        self.tools: list[Any] = []
        self.error = ""
        self.ready = asyncio.Event()
        self.stop_event = asyncio.Event()
        self.task: asyncio.Task[None] | None = None

    async def run(self, connect_timeout: float) -> None:
        try:
            from mcp import ClientSession, StdioServerParameters
            from mcp.client.stdio import stdio_client

            params = StdioServerParameters(command=self.spec.command, args=self.spec.args,
                                           env=self.spec.env or None, cwd=self.spec.cwd)
            async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
                await asyncio.wait_for(session.initialize(), connect_timeout)
                listing = await asyncio.wait_for(session.list_tools(), connect_timeout)
                self.tools = list(listing.tools)
                self.session = session
                self.ready.set()
                await self.stop_event.wait()
        except asyncio.CancelledError:
            raise
        except BaseException as exc:  # noqa: BLE001 - includes exception groups from anyio
            self.error = self._explain(exc)
        finally:
            self.session = None
            self.ready.set()

    @staticmethod
    def _explain(exc: BaseException) -> str:
        if isinstance(exc, BaseExceptionGroup) and exc.exceptions:
            exc = exc.exceptions[0]
        text = str(exc).strip() or type(exc).__name__
        return text if len(text) < 200 else text[:200] + "..."


class McpManager:
    def __init__(self, specs: dict[str, ServerSpec], approve: Approve | None = None, *,
                 connect_timeout: float = CONNECT_TIMEOUT, call_timeout: float = CALL_TIMEOUT,
                 notes: list[str] | None = None) -> None:
        self._specs = specs
        self._approve = approve
        self._connect_timeout = connect_timeout
        self._call_timeout = call_timeout
        self._servers: dict[str, _Server] = {}
        self._allowed: set[tuple[str, str]] = set()
        self.notes = notes or []
        self._plan_safe: set[str] = set()

    async def start(self) -> list[str]:
        """Connect to every server at once. Returns one status line per server."""
        for name, spec in self._specs.items():
            server = _Server(name, spec)
            server.task = asyncio.create_task(server.run(self._connect_timeout))
            self._servers[name] = server
        for server in self._servers.values():
            await asyncio.wait_for(server.ready.wait(), self._connect_timeout + 5)
        return self.status_lines()

    def status_lines(self) -> list[str]:
        lines = list(self.notes)
        for name, server in self._servers.items():
            if server.error:
                lines.append(f"mcp {name}: failed ({server.error})")
            else:
                lines.append(f"mcp {name}: connected, {len(server.tools)} tools")
        return lines or ["no MCP servers configured (see ~/.pcoder/mcp.json)"]

    def plan_safe_names(self) -> set[str]:
        return set(self._plan_safe)

    def tools(self) -> list[ToolDef]:
        out: list[ToolDef] = []
        for name, server in self._servers.items():
            for info in server.tools:
                out.append(self._make_tool(name, server, info))
        return out

    def _make_tool(self, server_name: str, server: _Server, info: Any) -> ToolDef:
        tool_name = str(_get(info, "name"))
        full = safe_name(server_name, tool_name)
        annotations = _get(info, "annotations")
        read_only = bool(_get(annotations, "read_only_hint", "readOnlyHint", default=False)) if annotations else False
        schema = _get(info, "input_schema", "inputSchema", default={}) or {}
        if schema.get("type") != "object":
            schema = {"type": "object", "properties": {}}
        description = f"[{server_name}] {_get(info, 'description', default='') or tool_name}"[:400]
        if read_only:
            self._plan_safe.add(full)

        async def handler(args: dict[str, Any]) -> str:
            if server.session is None:
                raise McpToolError(f"the '{server_name}' server is not connected")
            if not read_only and (server_name, tool_name) not in self._allowed:
                shown = json.dumps(args, ensure_ascii=False)[:160]
                asked = self._approve is not None and await self._approve(
                    f"MCP tool {server_name}.{tool_name}({shown})", "danger",
                    f"runs a tool from the MCP server '{server_name}'")
                if not asked:
                    return "denied by user; do not retry this tool, try another approach"
                self._allowed.add((server_name, tool_name))
            try:
                result = await asyncio.wait_for(server.session.call_tool(tool_name, args),
                                                self._call_timeout)
            except TimeoutError as exc:
                raise McpToolError(f"{tool_name} timed out after {self._call_timeout:.0f}s") from exc
            text = cap_output(result_text(result), RESULT_CAP)
            if _get(result, "is_error", "isError", default=False):
                raise McpToolError(text)
            return text

        return ToolDef(full, {"name": full, "description": description, "parameters": schema},
                       handler, untrusted=True, read_only=read_only)

    async def stop(self) -> None:
        for server in self._servers.values():
            server.stop_event.set()
        for server in self._servers.values():
            if server.task is not None:
                try:
                    await asyncio.wait_for(server.task, 10)
                except (TimeoutError, asyncio.CancelledError):
                    server.task.cancel()
                    with contextlib.suppress(BaseException):
                        await server.task
