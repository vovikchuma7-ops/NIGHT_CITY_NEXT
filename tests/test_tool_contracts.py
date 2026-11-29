"""Regression tests for strict tool argument validation and registry safety."""
import asyncio

import pytest

from jarvis.core.permissions import Permission
from jarvis.plugins.base import Tool
from jarvis.plugins.registry import PluginRegistry


def test_tool_rejects_unexpected_function_name_argument():
    called = False

    def list_tools():
        nonlocal called
        called = True
        return "ok"

    tool = Tool(
        name="list_tools",
        description="List tools",
        parameters={"type": "object", "properties": {}},
        handler=list_tools,
        permission=Permission.SAFE,
    )

    with pytest.raises(TypeError, match="unexpected argument.*function_name"):
        asyncio.run(tool.invoke({"function_name": "list_tools"}))

    assert called is False


def test_tool_accepts_no_argument_handler():
    tool = Tool(
        name="list_tools",
        description="List tools",
        parameters={"type": "object", "properties": {}},
        handler=lambda: "ok",
        permission=Permission.SAFE,
    )

    assert asyncio.run(tool.invoke({})) == "ok"


def test_tool_reports_missing_required_arguments():
    def lookup(query: str, limit: int = 5):
        return f"{query}:{limit}"

    tool = Tool(
        name="lookup",
        description="Lookup",
        parameters={
            "type": "object",
            "properties": {"query": {"type": "string"}, "limit": {"type": "integer"}},
            "required": ["query"],
        },
        handler=lookup,
        permission=Permission.SAFE,
    )

    with pytest.raises(TypeError, match="missing required argument.*query"):
        asyncio.run(tool.invoke({"limit": 2}))


def test_tool_allows_arbitrary_kwargs_when_handler_declares_them():
    def flexible(query: str, **kwargs):
        return query, kwargs

    tool = Tool(
        name="flexible",
        description="Flexible",
        parameters={"type": "object", "properties": {}},
        handler=flexible,
        permission=Permission.SAFE,
    )

    assert asyncio.run(tool.invoke({"query": "hello", "extra": 1})) == (
        "hello",
        {"extra": 1},
    )


def test_registry_does_not_overwrite_existing_tool_name():
    registry = PluginRegistry.__new__(PluginRegistry)
    registry._tools = {}

    original = Tool(
        name="duplicate",
        description="Original",
        parameters={"type": "object", "properties": {}},
        handler=lambda: "original",
        permission=Permission.SAFE,
        plugin="plugin_a",
    )
    duplicate = Tool(
        name="duplicate",
        description="Replacement",
        parameters={"type": "object", "properties": {}},
        handler=lambda: "replacement",
        permission=Permission.SAFE,
        plugin="plugin_b",
    )

    assert registry.add(original) is True
    assert registry.add(duplicate) is False
    assert registry.get("duplicate") is original
