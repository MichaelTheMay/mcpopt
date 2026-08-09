"""MCP client wrapper: stdio + SSE, timeouts, retries, structured errors (plan §2, week 1).

Target strings accepted by :func:`parse_target`:

- ``npx:@scope/pkg arg1 arg2``  -> runs ``npx -y @scope/pkg arg1 arg2`` over stdio
- ``python:path/to/server.py``  -> runs ``python path/to/server.py`` over stdio
- ``http://...`` / ``https://...`` -> SSE transport
- anything else                 -> treated as a bare command line over stdio
"""

from __future__ import annotations

import asyncio
import shlex
import sys
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.sse import sse_client
from mcp.client.stdio import stdio_client

DEFAULT_TIMEOUT = 30.0
DEFAULT_RETRIES = 2


class ToolCallError(Exception):
    """Structured, non-fatal tool call failure. Never leaks raw transport errors."""

    def __init__(self, tool: str, kind: str, message: str) -> None:
        self.tool = tool
        self.kind = kind  # timeout | transport | tool_error | refused
        self.message = message
        super().__init__(f"{tool}: {kind}: {message}")

    def to_dict(self) -> dict[str, str]:
        return {"tool": self.tool, "kind": self.kind, "message": self.message}


@dataclass
class Target:
    transport: str  # "stdio" | "sse"
    command: str | None = None
    args: list[str] = field(default_factory=list)
    url: str | None = None

    @property
    def label(self) -> str:
        if self.transport == "sse":
            return self.url or "sse"
        return " ".join([self.command or ""] + self.args).strip()


def parse_target(target: str) -> Target:
    target = target.strip()
    if target.startswith(("http://", "https://")):
        return Target(transport="sse", url=target)
    if target.startswith("npx:"):
        rest = shlex.split(target[len("npx:") :])
        return Target(transport="stdio", command="npx", args=["-y", *rest])
    if target.startswith("python:"):
        rest = shlex.split(target[len("python:") :])
        return Target(transport="stdio", command=sys.executable, args=rest)
    parts = shlex.split(target)
    if not parts:
        raise ValueError("empty server target")
    return Target(transport="stdio", command=parts[0], args=parts[1:])


class MCPClient:
    """Async MCP client. Use :func:`connect` as an async context manager."""

    def __init__(
        self,
        target: Target,
        timeout: float = DEFAULT_TIMEOUT,
        retries: int = DEFAULT_RETRIES,
    ) -> None:
        self.target = target
        self.timeout = timeout
        self.retries = retries
        self._session: ClientSession | None = None
        self._stack: AsyncExitStack | None = None
        self.call_log: list[dict[str, Any]] = []

    async def __aenter__(self) -> MCPClient:
        stack = AsyncExitStack()
        await stack.__aenter__()
        self._stack = stack
        t = self.target
        if t.transport == "sse":
            read, write = await stack.enter_async_context(sse_client(url=t.url or ""))
        else:
            params = StdioServerParameters(command=t.command or "", args=t.args)
            read, write = await stack.enter_async_context(stdio_client(params))
        session = await stack.enter_async_context(ClientSession(read, write))
        await asyncio.wait_for(session.initialize(), timeout=self.timeout)
        self._session = session
        return self

    async def __aexit__(self, *exc: Any) -> None:
        if self._stack is not None:
            await self._stack.__aexit__(*exc)
        self._session = None
        self._stack = None

    async def list_tools(self) -> list[dict[str, Any]]:
        """Raw tool dicts, ready for :func:`mcpopt.introspect.normalize`."""
        assert self._session is not None, "client not connected"
        result = await asyncio.wait_for(self._session.list_tools(), timeout=self.timeout)
        tools = []
        for t in result.tools:
            dumped = t.model_dump(by_alias=True, exclude_none=True)
            # SDK versions disagree on the key; normalize to inputSchema.
            schema = dumped.pop("input_schema", None) or dumped.get("inputSchema") or {}
            dumped["inputSchema"] = schema
            tools.append(dumped)
        return tools

    async def call_tool(self, name: str, args: dict[str, Any]) -> Any:
        """Call a tool with timeout and retries. Raises ToolCallError on failure."""
        assert self._session is not None, "client not connected"
        last: Exception | None = None
        for attempt in range(self.retries + 1):
            try:
                result = await asyncio.wait_for(
                    self._session.call_tool(name, args), timeout=self.timeout
                )
                # SDK versions disagree on the casing of this field; check both.
                if getattr(result, "is_error", False) or getattr(result, "isError", False):
                    raise ToolCallError(name, "tool_error", str(result.content))
                self.call_log.append({"tool": name, "args": args, "ok": True})
                return result
            except TimeoutError as e:
                last = ToolCallError(name, "timeout", f"exceeded {self.timeout}s")
                _ = e
            except ToolCallError as e:
                self.call_log.append({"tool": name, "args": args, "ok": False, "error": e.kind})
                raise
            except Exception as e:  # noqa: BLE001 - transport errors are non-fatal by design
                last = ToolCallError(name, "transport", f"{type(e).__name__}: {e}")
            if attempt < self.retries:
                await asyncio.sleep(0.5 * (2**attempt))
        assert last is not None
        self.call_log.append({"tool": name, "args": args, "ok": False, "error": "failed"})
        raise last


def connect(target: str | Target, **kwargs: Any) -> MCPClient:
    t = parse_target(target) if isinstance(target, str) else target
    return MCPClient(t, **kwargs)


def fetch_tools(target: str, timeout: float = DEFAULT_TIMEOUT) -> list[dict[str, Any]]:
    """Synchronous facade used by the CLI."""

    async def _run() -> list[dict[str, Any]]:
        async with connect(target, timeout=timeout) as client:
            return await client.list_tools()

    return asyncio.run(_run())
