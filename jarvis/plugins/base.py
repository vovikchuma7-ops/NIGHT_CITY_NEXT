"""Plugin / tool definitions.

A plugin is a Python module in this package that exposes a `register(registry)`
function. Inside, it adds `Tool` objects to the registry — usually built via
the `@tool(...)` decorator.

Each Tool:
  - has a JSON-schema-typed parameter spec
  - declares a Permission level
  - optionally provides a `preview` to display in the confirmation modal
  - has an async-or-sync handler

The orchestrator never calls the handler directly — it goes through
`Tool.invoke(args)` so all calls become awaitable.
"""
from __future__ import annotations

import asyncio
import inspect
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

from ..core.permissions import Permission

ToolHandler = Callable[..., Any | Awaitable[Any]]
PreviewFn = Callable[[dict[str, Any]], str]


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: ToolHandler
    permission: Permission = Permission.SAFE
    preview_fn: PreviewFn | None = None
    plugin: str = ""

    def preview(self, args: dict[str, Any]) -> str:
        if self.preview_fn:
            try:
                return self.preview_fn(args)
            except Exception:  # noqa: BLE001
                pass
        # default preview: name + truncated arg dump
        snippet = ", ".join(f"{k}={_short(v)}" for k, v in (args or {}).items())
        return f"{self.name}({snippet})"

    def validate_args(self, args: dict[str, Any] | None) -> dict[str, Any]:
        """Validate JSON tool arguments against the actual handler signature.

        Tool schemas guide the model, but the Python callable is the final
        contract. Never silently discard unknown arguments.
        """
        if args is None:
            args = {}
        if not isinstance(args, dict):
            raise TypeError(
                f"Invalid arguments for tool '{self.name}': expected an object, "
                f"got {type(args).__name__}."
            )
        invalid_keys = [key for key in args if not isinstance(key, str)]
        if invalid_keys:
            raise TypeError(
                f"Invalid arguments for tool '{self.name}': all argument names "
                "must be strings."
            )

        try:
            signature = inspect.signature(self.handler)
        except (TypeError, ValueError) as exc:
            raise TypeError(
                f"Cannot inspect the handler signature for tool '{self.name}'."
            ) from exc

        parameters = signature.parameters
        accepts_extra = any(
            param.kind is inspect.Parameter.VAR_KEYWORD
            for param in parameters.values()
        )
        accepted = {
            name
            for name, param in parameters.items()
            if param.kind in (
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY,
            )
        }

        unexpected = sorted(set(args) - accepted) if not accepts_extra else []
        missing = sorted(
            name
            for name, param in parameters.items()
            if param.kind in (
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY,
            )
            and param.default is inspect.Parameter.empty
            and name not in args
        )

        positional_only_required = sorted(
            name
            for name, param in parameters.items()
            if param.kind is inspect.Parameter.POSITIONAL_ONLY
            and param.default is inspect.Parameter.empty
        )

        problems: list[str] = []
        if unexpected:
            problems.append(
                "unexpected argument(s): " + ", ".join(unexpected)
            )
        if missing:
            problems.append("missing required argument(s): " + ", ".join(missing))
        if positional_only_required:
            problems.append(
                "handler has unsupported required positional-only parameter(s): "
                + ", ".join(positional_only_required)
            )

        if problems:
            accepted_text = ", ".join(sorted(accepted)) or "(none)"
            if accepts_extra:
                accepted_text += " (plus arbitrary keyword arguments)"
            raise TypeError(
                f"Invalid arguments for tool '{self.name}': "
                + "; ".join(problems)
                + f". Accepted named arguments: {accepted_text}."
            )

        return dict(args)

    async def invoke(self, args: dict[str, Any]) -> Any:
        validated_args = self.validate_args(args)
        result = self.handler(**validated_args)
        if inspect.isawaitable(result):
            return await result
        return result


@dataclass
class PluginInfo:
    name: str
    description: str
    permissions_needed: list[Permission] = field(default_factory=list)
    enabled: bool = True


def _short(v: Any, n: int = 80) -> str:
    s = repr(v)
    return s if len(s) <= n else s[: n - 3] + "..."


# Module-level registration used by @tool decorator
_PENDING: list[Tool] = []


def tool(
    name: str,
    description: str,
    parameters: dict[str, Any] | None = None,
    permission: Permission = Permission.SAFE,
    preview: PreviewFn | None = None,
):
    """Decorator that converts a function into a `Tool`. Plugins call
    `registry.add_pending(<plugin_name>)` after defining their @tool funcs
    to claim everything in the pending list for that plugin.
    """

    def deco(fn: ToolHandler) -> ToolHandler:
        t = Tool(
            name=name,
            description=description,
            parameters=parameters or {"type": "object", "properties": {}},
            handler=fn,
            permission=permission,
            preview_fn=preview,
        )
        _PENDING.append(t)
        # Return the raw function so other tools in the same plugin can call it
        # directly. The Tool object is captured in _PENDING and harvested by
        # `registry.add_pending(plugin_name)`.
        fn._tool = t  # type: ignore[attr-defined]
        return fn

    return deco


def consume_pending(plugin_name: str) -> list[Tool]:
    """Plugins call this in their `register()` to grab tools they defined."""
    global _PENDING
    items = list(_PENDING)
    _PENDING = []
    for t in items:
        t.plugin = plugin_name
    return items
