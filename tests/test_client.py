"""Client integration tests against the local stdio fixture server (plan §2.1)."""

from __future__ import annotations

import pytest

from mcpopt import client as client_mod
from mcpopt.client import ToolCallError, connect, fetch_tools, parse_target


def test_parse_target_npx() -> None:
    t = parse_target("npx:@modelcontextprotocol/server-filesystem /tmp/sandbox")
    assert t.transport == "stdio"
    assert t.command == "npx"
    assert t.args == ["-y", "@modelcontextprotocol/server-filesystem", "/tmp/sandbox"]


def test_parse_target_sse() -> None:
    t = parse_target("https://example.com/sse")
    assert t.transport == "sse" and t.url == "https://example.com/sse"


def test_parse_target_bare_command() -> None:
    t = parse_target("./my-server --flag")
    assert t.transport == "stdio" and t.command == "./my-server" and t.args == ["--flag"]


def test_parse_target_rejects_empty() -> None:
    with pytest.raises(ValueError):
        parse_target("   ")


def test_fetch_tools_sync_facade(messy_target: str) -> None:
    tools = fetch_tools(messy_target)
    assert [t["name"] for t in tools][:2] == ["list_widgets", "search_widgets"]
    assert "inputSchema" in tools[0]


async def test_call_tool_success_logs_once(messy_target: str) -> None:
    async with connect(messy_target) as c:
        await c.call_tool("list_widgets", {"limit": 1})
    assert c.call_log == [{"tool": "list_widgets", "args": {"limit": 1}, "ok": True}]


async def test_error_result_raises_and_is_not_logged_as_ok(messy_target: str) -> None:
    """A tool returning is_error must surface as ToolCallError, never as data.

    Regression guard: Tier A grounding harvests values from call results, so a
    silently-successful error payload would poison the ValuePool.
    """
    async with connect(messy_target) as c:
        with pytest.raises(ToolCallError) as exc:
            await c.call_tool("delete_widget", {"id": "w-001"})
    assert exc.value.kind == "tool_error"
    assert len(c.call_log) == 1
    assert c.call_log[0]["ok"] is False


async def test_missing_tool_retries_then_fails(messy_target: str, monkeypatch) -> None:
    monkeypatch.setattr(client_mod.asyncio, "sleep", lambda *_: _noop())
    async with connect(messy_target, retries=1) as c:
        with pytest.raises(ToolCallError) as exc:
            await c.call_tool("no_such_tool", {})
    assert exc.value.kind in ("transport", "tool_error")


async def _noop() -> None:
    return None


def test_tool_call_error_serializes() -> None:
    e = ToolCallError("t", "timeout", "exceeded 30s")
    assert e.to_dict() == {"tool": "t", "kind": "timeout", "message": "exceeded 30s"}
