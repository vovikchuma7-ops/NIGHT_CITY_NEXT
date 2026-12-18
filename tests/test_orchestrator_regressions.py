import unittest
from types import SimpleNamespace

from jarvis.core.events import Event, EventKind
from jarvis.core.hooks import HookRegistry
from jarvis.core.orchestrator import Orchestrator, ToolCall, _specialist_tool_outcome
from jarvis.core.permissions import Decision, Permission
from jarvis.plugins.base import Tool


class AgentPromptRegressionTests(unittest.TestCase):
    def test_system_prompt_contains_only_live_registered_agent_roster(self):
        agents = [
            SimpleNamespace(name="manager", description="Coordinates specialist work."),
            SimpleNamespace(name="code", description="Writes and debugs code."),
            SimpleNamespace(name="critic", description="Reviews completed work."),
        ]
        orch = Orchestrator.__new__(Orchestrator)
        orch.cfg = SimpleNamespace(
            A=SimpleNamespace(persona="You are NIGHT CITY."),
            model=SimpleNamespace(provider="ollama", model="qwen3:4b"),
            permissions=SimpleNamespace(mode="safe"),
        )
        orch.registry = SimpleNamespace(all_tools=lambda: [])
        orch.agents = SimpleNamespace(list=lambda: agents)
        orch.brain = SimpleNamespace(build_system_prompt=lambda persona, tools: persona)
        orch._active_agent = None
        orch._running_summary = ""
        orch._current_plan = ""
        orch._recalled = []

        prompt = orch._system_prompt()

        self.assertIn("Registered NIGHT CITY agents", prompt)
        self.assertIn("- manager: Coordinates specialist work.", prompt)
        self.assertIn("- code: Writes and debugs code.", prompt)
        self.assertIn("- critic: Reviews completed work.", prompt)
        self.assertIn("Do not claim that agents do not exist", prompt)
        self.assertNotIn("- executor:", prompt)


class AgentRuntimeRegressionTests(unittest.TestCase):
    def test_compound_tool_execution_request_bypasses_capability_fast_path(self):
        orch = Orchestrator.__new__(Orchestrator)
        orch.agents = SimpleNamespace(list=lambda: [])
        orch._active_agent = None
        request = (
            "ПРОВЕРКА РЕАЛЬНОГО ВЫПОЛНЕНИЯ — ФИНАЛЬНЫЙ ТЕСТ.\\n"
            "Выполни три действия строго по порядку.\\n"
            "1. Используй web_search и найди официальный сайт документации Ollama.\\n"
            "2. Возьми URL из найденного результата и передай его в web_fetch.\\n"
            "3. Используй run_python для вычисления 12345 * 6789.\\n"
            "Покажи, какие инструменты действительно запускались."
        )
        self.assertTrue(orch._should_use_hybrid(request))
        self.assertIsNone(orch._self_capability_reply(request))

    def test_agent_roster_answer_uses_live_registry_and_live_tool_availability(self):
        agents = [
            SimpleNamespace(
                name="manager",
                description="Coordinates specialist work.",
                tool_allowlist=[],
            ),
            SimpleNamespace(
                name="code",
                description="Writes and debugs code.",
                tool_allowlist=["write_file", "run_python"],
            ),
            SimpleNamespace(
                name="vision",
                description="Screenshot and OCR analysis.",
                tool_allowlist=["screenshot", "screen_ocr"],
            ),
            SimpleNamespace(
                name="executor",
                description="Executes approved plans.",
                tool_allowlist=None,
            ),
        ]
        orch = Orchestrator.__new__(Orchestrator)
        orch.agents = SimpleNamespace(list=lambda: agents)
        orch.registry = SimpleNamespace(
            all_tools=lambda: [SimpleNamespace(name="write_file")]
        )

        answer = orch._agent_roster_reply(
            "Объясни, какие агенты NIGHT CITY зарегистрированы и за что отвечает каждый."
        )

        self.assertIn("зарегистрировано ролей: 4", answer)
        self.assertIn("**manager**", answer)
        self.assertIn("координирует работу специализированных агентов", answer)
        self.assertIn("**code**", answer)
        self.assertIn("читает, пишет, исправляет и запускает код", answer)
        self.assertIn("доступные инструменты: write_file", answer)
        self.assertIn("**vision**", answer)
        self.assertIn("**executor**", answer)
        self.assertIn("доступ ко всем зарегистрированным инструментам", answer)
        self.assertIn("инструменты сейчас не подключены", answer)
        self.assertIn("не отдельные запущенные модели", answer)

    def test_agent_roster_answer_does_not_intercept_unrelated_requests(self):
        orch = Orchestrator.__new__(Orchestrator)
        orch.agents = SimpleNamespace(list=lambda: [])
        self.assertIsNone(orch._agent_roster_reply("Привет, NIGHT CITY"))

    def test_hybrid_specialists_require_at_least_one_registered_tool(self):
        agents = [
            SimpleNamespace(name="code", tool_allowlist=["write_file", "run_python"]),
            SimpleNamespace(name="vision", tool_allowlist=["screenshot"]),
            SimpleNamespace(name="critic", tool_allowlist=[]),
        ]
        orch = Orchestrator.__new__(Orchestrator)
        orch.agents = SimpleNamespace(list=lambda: agents)
        orch.registry = SimpleNamespace(
            all_tools=lambda: [SimpleNamespace(name="write_file")]
        )

        self.assertEqual(orch._hybrid_specialists(), ["code"])


class ToolArgumentRegressionTests(unittest.IsolatedAsyncioTestCase):
    async def test_native_denial_closes_the_correct_call_without_invoking_handler(self):
        calls = []
        tool = Tool(name="sample", description="sample tool", permission=Permission.CAUTION,
                    parameters={"type": "object", "properties": {}}, handler=lambda: calls.append(1))
        orch = Orchestrator.__new__(Orchestrator)
        orch._active_agent = None
        orch._history = []
        orch.registry = SimpleNamespace(get=lambda name: tool)
        orch.permissions = SimpleNamespace(evaluate=lambda request: Decision.DENY)
        orch.actions = SimpleNamespace(record=lambda *args, **kwargs: None)
        events = [e async for e in orch._invoke_tool(ToolCall("sample", {}, "", call_id="call_42"))]
        self.assertTrue(events[-1].payload["denied"])
        self.assertEqual(calls, [])
        self.assertEqual(orch._history, [{"role": "tool", "tool_call_id": "call_42",
                                         "name": "sample", "content": events[-1].text}])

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
