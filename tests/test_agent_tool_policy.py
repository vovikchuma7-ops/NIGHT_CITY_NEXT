import unittest
from types import SimpleNamespace
from unittest.mock import patch

from jarvis.agents.base import Agent
from jarvis.agents.manager import ManagerAgent
from jarvis.agents.planner import PlannerAgent
from jarvis.core.events import EventKind
from jarvis.core.orchestrator import Orchestrator, ToolCall


class FakeRegistry:
    def __init__(self):
        self.tools = [
            SimpleNamespace(name="read_file", description="Read", parameters={"type": "object", "properties": {}}),
            SimpleNamespace(name="run_shell", description="Shell", parameters={"type": "object", "properties": {}}),
        ]

    def all_tools(self):
        return self.tools


class AgentToolPolicyTests(unittest.IsolatedAsyncioTestCase):
    def test_none_means_unrestricted_and_empty_means_no_tools(self):
        unrestricted = Agent(name="all", description="all")
        restricted = PlannerAgent()
        self.assertTrue(unrestricted.applies_to("run_shell"))
        self.assertFalse(restricted.applies_to("read_file"))
        self.assertFalse(ManagerAgent().applies_to("read_file"))

    def test_tool_schemas_and_documentation_follow_allowlist(self):
        orch = Orchestrator.__new__(Orchestrator)
        orch.registry = FakeRegistry()
        orch._active_agent = Agent(
            name="file", description="file specialist", tool_allowlist=["read_file"]
        )

        self.assertEqual([s["name"] for s in orch._tool_schemas()], ["read_file"])
        self.assertIn("read_file", orch._tool_documentation())
        self.assertNotIn("run_shell", orch._tool_documentation())

    async def test_disallowed_tool_is_blocked_at_execution_boundary(self):
        orch = Orchestrator.__new__(Orchestrator)
        orch._active_agent = PlannerAgent()
        orch._history = []
        orch.registry = FakeRegistry()

        events = [ev async for ev in orch._invoke_tool(ToolCall("read_file", {}, ""))]
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].kind, EventKind.TOOL_RESULT)
        self.assertFalse(events[0].payload["ok"])
        self.assertTrue(events[0].payload["blocked_by_agent"])
        self.assertIn("read_file", orch._history[-1]["content"])


if __name__ == "__main__":
    unittest.main()
