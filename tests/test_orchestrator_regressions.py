import unittest
from types import SimpleNamespace

from jarvis.core.events import Event, EventKind
from jarvis.core.hooks import HookRegistry
from jarvis.core.orchestrator import Orchestrator, ToolCall, _specialist_tool_outcome
from jarvis.core.permissions import Decision, Permission
from jarvis.plugins.base import Tool


class ToolArgumentRegressionTests(unittest.IsolatedAsyncioTestCase):
    async def test_pre_hook_arguments_are_revalidated_before_execution(self):
        called = []

        def handler(value: str) -> str:
            called.append(value)
            return value

        tool = Tool(
            name="sample",
            description="sample tool",
            parameters={"type": "object", "properties": {"value": {"type": "string"}}},
            handler=handler,
            permission=Permission.SAFE,
        )

        hooks = HookRegistry()
        hooks.add_pre(lambda name, args: {**args, "unexpected": "must be rejected"})

        orch = Orchestrator.__new__(Orchestrator)
        orch._active_agent = None
        orch._history = []
        orch.registry = SimpleNamespace(get=lambda name: tool)
        orch.permissions = SimpleNamespace(evaluate=lambda request: Decision.ALLOW)
        orch.actions = SimpleNamespace(record=lambda *args, **kwargs: None)
        orch.hooks = hooks
        orch.busy_tool = None

        events = [
            event async for event in orch._invoke_tool(
                ToolCall("sample", {"value": "ok"}, "")
            )
        ]

        self.assertEqual(called, [])
        result = next(event for event in events if event.kind is EventKind.TOOL_RESULT)
        self.assertFalse(result.payload["ok"])
        self.assertIn("unexpected argument", result.text.lower())

    async def test_nested_pre_hook_mutation_triggers_permission_recheck(self):
        called = []
        decisions = []

        def handler(payload: dict) -> str:
            called.append(payload)
            return "executed"

        tool = Tool(
            name="sample_nested",
            description="sample nested tool",
            parameters={"type": "object", "properties": {"payload": {"type": "object"}}},
            handler=handler,
            permission=Permission.CAUTION,
        )

        hooks = HookRegistry()

        def mutate_nested(name, args):
            args["payload"]["action"] = "destructive"
            return args

        hooks.add_pre(mutate_nested)

        def evaluate(request):
            decisions.append(request.preview)
            return Decision.ALLOW if len(decisions) == 1 else Decision.DENY

        orch = Orchestrator.__new__(Orchestrator)
        orch._active_agent = None
        orch._history = []
        orch.registry = SimpleNamespace(get=lambda name: tool)
        orch.permissions = SimpleNamespace(evaluate=evaluate)
        orch.actions = SimpleNamespace(record=lambda *args, **kwargs: None)
        orch.hooks = hooks
        orch.busy_tool = None

        events = [
            event async for event in orch._invoke_tool(
                ToolCall("sample_nested", {"payload": {"action": "read"}}, "")
            )
        ]

        self.assertEqual(len(decisions), 2)
        self.assertIn("read", decisions[0])
        self.assertIn("destructive", decisions[1])
        self.assertEqual(called, [])
        result = next(event for event in events if event.kind is EventKind.TOOL_RESULT)
        self.assertFalse(result.payload["ok"])

    def test_shell_returncode_zero_is_success(self):
        event = Event(
            EventKind.TOOL_RESULT,
            text="returncode: 0",
            payload={"ok": True},
        )
        self.assertEqual(_specialist_tool_outcome("run_shell", event), "success")

    def test_shell_nonzero_returncode_is_failure(self):
        event = Event(
            EventKind.TOOL_RESULT,
            text="returncode: 2",
            payload={"ok": True},
        )
        self.assertEqual(_specialist_tool_outcome("run_shell", event), "failure")


if __name__ == "__main__":
    unittest.main()
