"""Golden fixture server: deliberately messy schemas (plan §2, week 1, step 4).

Covers all three messiness classes in one process so the client integration test
stays cheap: missing descriptions, anyOf/oneOf unions, and deep nesting.
Run over stdio: ``python tests/fixtures/servers/messy_server.py``
"""

from __future__ import annotations

import asyncio
from typing import Any

import mcp.types as types
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server

TOOLS: list[dict[str, Any]] = [
    {
        # No description anywhere, params have no descriptions either.
        "name": "list_widgets",
        "description": None,
        "inputSchema": {
            "type": "object",
            "properties": {
                "limit": {"type": "integer", "minimum": 1, "maximum": 100},
                "cursor": {"type": "string"},
            },
        },
    },
    {
        "name": "search_widgets",
        "description": "",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "search text"},
                "status": {"type": "string", "enum": ["open", "closed", "archived"]},
                "since": {"type": "string", "format": "date"},
            },
            "required": ["query"],
        },
    },
    {
        # anyOf union + nullable list-type + oneOf enum branch.
        "name": "get_widget",
        "description": "Fetch one widget.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "id": {"anyOf": [{"type": "string"}, {"type": "integer"}]},
                "owner": {"type": ["string", "null"]},
                "mode": {
                    "oneOf": [
                        {"type": "string", "enum": ["full"]},
                        {"type": "string", "enum": ["summary"]},
                    ]
                },
            },
            "required": ["id"],
        },
    },
    {
        # Deep nesting + array of objects + formats.
        "name": "create_widget",
        "description": "Create a widget.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "widget": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "meta": {
                            "type": "object",
                            "properties": {
                                "owner_email": {"type": "string", "format": "email"},
                                "homepage": {"type": "string", "format": "uri"},
                                "created": {"type": "string", "format": "date-time"},
                            },
                            "required": ["owner_email"],
                        },
                    },
                    "required": ["name"],
                },
                "tags": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "key": {"type": "string"},
                            "value": {"type": "string"},
                        },
                        "required": ["key"],
                    },
                },
            },
            "required": ["widget"],
        },
    },
    {
        "name": "delete_widget",
        "description": "Permanently delete a widget.",
        "inputSchema": {
            "type": "object",
            "properties": {"id": {"type": "string"}},
            "required": ["id"],
        },
    },
]

_WIDGETS = [
    {"id": "w-001", "name": "alpha", "owner": "ana@example.com", "status": "open"},
    {"id": "w-002", "name": "beta", "owner": "bo@example.com", "status": "closed"},
]


async def on_list_tools(ctx: Any, params: Any) -> types.ListToolsResult:
    return types.ListToolsResult(
        tools=[
            types.Tool(
                name=t["name"],
                description=t["description"],
                input_schema=t["inputSchema"],
            )
            for t in TOOLS
        ]
    )


async def on_call_tool(ctx: Any, params: types.CallToolRequestParams) -> types.CallToolResult:
    name = params.name
    arguments = params.arguments or {}
    if name == "delete_widget":
        return types.CallToolResult(
            content=[types.TextContent(type="text", text="destructive calls refused")],
            is_error=True,
        )
    if name in ("list_widgets", "search_widgets"):
        payload = str(_WIDGETS[: arguments.get("limit", 20)])
    elif name == "get_widget":
        payload = str(_WIDGETS[0])
    elif name == "create_widget":
        payload = "ok"
    else:
        return types.CallToolResult(
            content=[types.TextContent(type="text", text=f"unknown tool {name}")],
            is_error=True,
        )
    return types.CallToolResult(content=[types.TextContent(type="text", text=payload)])


server: Server = Server(
    "messy-fixture",
    version="0.1.0",
    on_list_tools=on_list_tools,
    on_call_tool=on_call_tool,
)


async def main() -> None:
    async with stdio_server() as (read, write):
        await server.run(read, write, server.create_initialization_options())


if __name__ == "__main__":
    asyncio.run(main())
