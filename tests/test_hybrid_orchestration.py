import unittest
from types import SimpleNamespace

from jarvis.agents.base import AgentRegistry
from jarvis.agents.code import CodeAgent
from jarvis.agents.file import FileAgent
from jarvis.agents.manager import ManagerAgent
from jarvis.agents.research import ResearchAgent
from jarvis.core.brain import BrainReply, ToolCall
from jarvis.core.events import Event, EventKind
from jarvis.core.orchestrator import (
    Orchestrator, _first_search_result_url, _research_task_requires_page_fetch, _specialist_tool_outcome,
)


class QueueBrain:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    async def chat(self, messages, tool_schemas=None):
        self.calls.append((messages, tool_schemas))
        return self.replies.pop(0)


class FakeMemory:
    def __init__(self):
        self.saved = []

    def append_message(self, role, content):
        self.saved.append((role, content))


class HybridOrchestrationTests(unittest.IsolatedAsyncioTestCase):
    def make_orchestrator(self, brain):
        orch = Orchestrator.__new__(Orchestrator)
        orch.brain = brain
        orch.agents = AgentRegistry()
        orch.agents.add(ManagerAgent())
        orch.agents.add(CodeAgent())
        orch._active_agent = None
        orch._history = []
        orch.registry = SimpleNamespace(all_tools=lambda: [SimpleNamespace(name="write_file")], get=lambda name: None)
        orch.cfg = SimpleNamespace(A=SimpleNamespace(persona="NIGHT CITY"))
        orch.memory = FakeMemory()
        orch._system_prompt = lambda: "specialist system prompt"
        orch._tool_schemas = lambda: []
        async def critic(user_text, final_text):
            return Event(EventKind.INFO, text="CRITIC (pass): VERDICT: PASS", payload={"status": "pass"})
        orch._emit_critic_review = critic
        return orch

    def test_hybrid_detection_only_for_multi_step_requests(self):
        orch = self.make_orchestrator(QueueBrain([]))
        self.assertFalse(orch._should_use_hybrid("What time is it?"))
        self.assertTrue(orch._should_use_hybrid(
            "Please inspect the project, fix the Python code, then run tests and summarize the results."
        ))
        self.assertTrue(orch._should_use_hybrid(
            "1. Find the official Python 3.11 documentation.\n"
            "2. Give the page title and its URL.\n"
            "3. Read the page and list three facts from its content.\n"
            "4. Show which tools were actually called."
        ))
        orch._active_agent = CodeAgent()
        self.assertFalse(orch._should_use_hybrid(
            "Please inspect the project, fix the Python code, then run tests and summarize the results."
        ))

    async def test_manager_plan_is_validated_against_enabled_specialists(self):
        brain = QueueBrain([BrainReply(text='{"tasks":[{"agent":"code","task":"Inspect and test the module","depends_on":[]}]}')])
        orch = self.make_orchestrator(brain)
        plan = await orch._manager_plan("Inspect the module, fix the bug, then test it thoroughly.")
        self.assertEqual(len(plan), 1)
        self.assertEqual(plan[0]["agent"], "code")
        self.assertEqual(brain.calls[0][1], [])

    async def test_manager_plan_accepts_local_model_think_wrapper(self):
        brain = QueueBrain([BrainReply(text='<think>Need inspect and test.</think>\n```json\n{"tasks":[{"agent":"code","task":"Inspect and test the module","depends_on":[]}]}\n```')])
        orch = self.make_orchestrator(brain)
        plan = await orch._manager_plan("Inspect the module, fix the bug, then test it thoroughly.")
        self.assertEqual(plan[0]["agent"], "code")

    async def test_manager_cannot_delegate_to_unregistered_role(self):
        brain = QueueBrain([BrainReply(text='{"tasks":[{"agent":"executor","task":"Run commands","depends_on":[]}]}')])
        orch = self.make_orchestrator(brain)
        plan = await orch._manager_plan("Inspect the project, fix the code, then test it.")
        self.assertIsNone(plan)

    async def test_hybrid_pipeline_runs_manager_specialist_critic_and_final(self):
        brain = QueueBrain([
            BrainReply(text='{"tasks":[{"agent":"code","task":"Review the requested code and report findings","depends_on":[]}]}'),
            BrainReply(text="Inspected the code. No files were changed."),
            BrainReply(text="The code review is complete; no changes were made."),
        ])
        orch = self.make_orchestrator(brain)
        events = [event async for event in orch._handle_hybrid_message(
            "Inspect the project, review the Python code, then test the changes and summarize the outcome."
        )]
        self.assertTrue(any(e.kind == EventKind.PLAN for e in events))
        self.assertTrue(any(e.payload.get("agent") == "code" for e in events))
        self.assertTrue(any(e.kind == EventKind.ASSISTANT for e in events))
        self.assertEqual(events[-1].kind, EventKind.DONE)
        self.assertEqual(len(brain.replies), 0)
        self.assertEqual(orch.memory.saved[-1][0], "assistant")





    async def test_invalid_manager_reply_falls_back_to_explicit_registered_tools(self):
        brain = QueueBrain([BrainReply(text="Hello! I am your AI assistant with a powerful toolkit.")])
        orch = self.make_orchestrator(brain)
        orch.agents.add(ResearchAgent())
        orch.registry = SimpleNamespace(
            all_tools=lambda: [
                SimpleNamespace(name="web_search"),
                SimpleNamespace(name="web_fetch"),
                SimpleNamespace(name="run_python"),
            ],
            get=lambda name: None,
        )
        request = (
            "ПРОВЕРКА РЕАЛЬНОГО ВЫПОЛНЕНИЯ ЗАДАЧ.\n"
            "1. Используй web_search и найди официальную документацию Ollama.\n"
            "2. Открой найденную страницу через web_fetch и извлеки три факта.\n"
            "3. Используй run_python для вычисления 12345 * 6789."
        )
        plan = await orch._manager_plan(request)
        self.assertEqual([task["agent"] for task in plan], ["research", "code"])
        self.assertIn("web_search, web_fetch", plan[0]["task"])
        self.assertIn("run_python", plan[1]["task"])
        self.assertEqual(len(brain.calls), 1)

    async def test_manager_misrouted_explicit_tool_plan_falls_back_to_allowed_roles(self):
        brain = QueueBrain([BrainReply(text='{"tasks":[{"agent":"research","task":"Use web_search","depends_on":[]},{"agent":"file","task":"Use web_fetch","depends_on":[]}]}')])
        orch = self.make_orchestrator(brain)
        orch.agents.add(ResearchAgent())
        orch.agents.add(FileAgent())
        orch.registry = SimpleNamespace(
            all_tools=lambda: [
                SimpleNamespace(name="web_search"),
                SimpleNamespace(name="web_fetch"),
                SimpleNamespace(name="run_python"),
            ],
            get=lambda name: None,
        )
        request = (
            "1. Use web_search to find the official Ollama docs.\n"
            "2. Use web_fetch to read the page.\n"
            "3. Use run_python to calculate 12345 * 6789."
        )
        plan = await orch._manager_plan(request)
        self.assertEqual([task["agent"] for task in plan], ["research", "code"])
        self.assertIn("web_search, web_fetch", plan[0]["task"])
        self.assertIn("run_python", plan[1]["task"])

    async def test_research_auto_fetches_url_returned_by_search_when_model_stops_early(self):
        brain = QueueBrain([
            BrainReply(text="", tool_calls=[
                ToolCall("web_search", {"query": "official Ollama documentation"}, "", "search-call"),
                ToolCall("web_fetch", {"results": []}, "", "premature-fetch"),
            ]),
            BrainReply(text="The fetched page contains three verifiable facts.", tool_calls=[
                ToolCall("web_fetch", {"url": "https://ollama.com/api"}, "", None)
            ]),
        ])
        orch = self.make_orchestrator(brain)
        orch.agents.add(ResearchAgent())
        orch._tool_schemas = lambda: [{"name": "web_search"}, {"name": "web_fetch"}]
        orch.registry = SimpleNamespace(
            all_tools=lambda: [
                SimpleNamespace(name="web_search"),
                SimpleNamespace(name="web_fetch"),
            ],
            get=lambda name: None,
        )
        called = []

        async def fake_invoke(tc):
            called.append((tc.name, tc.args))
            if tc.name == "web_search":
                result = "Found 1 result: Official Ollama docs — https://ollama.com/docs"
            else:
                result = (
                    "WEB_FETCH_EVIDENCE\nHTTP_STATUS: 200\n"
                    "REQUESTED_URL: https://ollama.com/docs\n"
                    "FINAL_URL: https://ollama.com/docs\nCONTENT_CHARS: 120\n"
                    "EXTRACTED_TEXT_BEGIN\nOllama docs page text with three facts.\n"
                    "EXTRACTED_TEXT_END"
                )
            orch._history.append({"role": "user", "content": result})
            yield Event(
                EventKind.TOOL_RESULT,
                text=result,
                payload={"tool": tc.name, "ok": True, "result_text": result},
            )

        orch._invoke_tool = fake_invoke
        events = [event async for event in orch._run_specialist_task(
            "research",
            "Required registered tools, in order: web_search, web_fetch\n"
            "Find official Ollama docs, fetch the returned URL and extract three facts.",
            "1. Use web_search for official Ollama documentation.\n"
            "2. Use web_fetch on the returned URL and extract three facts.",
            [],
        )]
        terminal = next(event for event in events if event.payload.get("task_status"))
        self.assertEqual([name for name, _ in called], ["web_search", "web_fetch"])
        self.assertEqual(called[1][1]["url"], "https://ollama.com/docs")
        self.assertTrue(brain.calls[0][1])
        self.assertEqual(brain.calls[1][1], [])
        self.assertEqual(terminal.payload["task_status"], "COMPLETED")
        self.assertEqual(terminal.payload["tool_successes"], 2)

    async def test_specialist_retries_once_when_required_tool_was_not_called(self):
        brain = QueueBrain([
            BrainReply(text="I will run the calculation now."),
            BrainReply(text="I still cannot call tools."),
        ])
        orch = self.make_orchestrator(brain)
        orch.agents.add(CodeAgent())
        orch.registry = SimpleNamespace(
            all_tools=lambda: [SimpleNamespace(name="run_python")],
            get=lambda name: None,
        )
        events = [event async for event in orch._run_specialist_task(
            "code",
            "Required registered tools, in order: run_python\nCalculate 12345 * 6789.",
            "Use run_python to calculate 12345 * 6789.",
            [],
        )]
        terminal = next(event for event in events if event.payload.get("task_status"))
        self.assertEqual(terminal.payload["task_status"], "UNVERIFIED")
        self.assertEqual(len(brain.calls), 2)
        self.assertIn("Make the actual tool call", brain.calls[1][0][-1]["content"])

    async def test_explicit_fallback_never_invents_unregistered_tools(self):
        brain = QueueBrain([BrainReply(text="Hello! How can I help?")])
        orch = self.make_orchestrator(brain)
        plan = await orch._manager_plan(
            "1. Use web_search to find a page.\n2. Use web_fetch to read it."
        )
        self.assertIsNone(plan)


def test_search_result_url_extraction_uses_only_returned_urls():
    summary = (
        "Found 2 results: "
        "1. Official Ollama docs — https://ollama.com/docs "
        "2. Unrelated result — https://example.test/page"
    )
    assert _first_search_result_url(summary) == "https://ollama.com/docs"
    assert _first_search_result_url(summary, require_ollama=True) == "https://ollama.com/docs"


def test_search_result_url_extraction_rejects_non_ollama_results_when_required():
    summary = "Found 1 result: https://example.test/ollama-documentation"
    assert _first_search_result_url(summary, require_ollama=True) is None


def test_content_based_research_requires_fetching_a_source_page():
    assert _research_task_requires_page_fetch(
        "Find official documentation, read the page and list three facts from its content."
    )
    assert _research_task_requires_page_fetch(
        "Найди документацию, прочитай страницу и приведи три факта из содержимого."
    )
    assert not _research_task_requires_page_fetch(
        "Find official documentation links and list their titles."
    )


def test_soft_tool_errors_do_not_count_as_completed_specialist_evidence():
    failures = [
        ("web_search", "web search failed (duckduckgo): connection refused"),
        ("web_search", "web search (duckduckgo): no results for 'python docs'"),
        ("image_search", "image search: no results for 'x'"),
        ("video_search", "video search failed: timeout"),
        ("web_fetch", "[web_fetch: HTTP 403 for https://example.test — site blocked the fetch]"),
        ("web_fetch", "WEB_FETCH_EVIDENCE\nHTTP_STATUS: 403\nREQUESTED_URL: https://example.test\nFINAL_URL: https://example.test\nCONTENT_CHARS: 0\nFETCH_ERROR: HTTP 403"),
        ("web_fetch", "WEB_FETCH_EVIDENCE\nHTTP_STATUS: 200\nREQUESTED_URL: https://example.test\nFINAL_URL: https://example.test\nCONTENT_CHARS: 0\nFETCH_ERROR: empty readable page"),
        ("listen", "no microphone available: device not found"),
    ]
    for tool_name, result in failures:
        event = Event(EventKind.TOOL_RESULT, text=result, payload={"ok": True})
        assert _specialist_tool_outcome(tool_name, event) == "failure"

    successful = Event(
        EventKind.TOOL_RESULT,
        text="Found 3 results for 'Python 3.11 documentation'.",
        payload={"ok": True},
    )
    assert _specialist_tool_outcome("web_search", successful) == "success"

    fetched = Event(
        EventKind.TOOL_RESULT,
        text=(
            "WEB_FETCH_EVIDENCE\nHTTP_STATUS: 200\n"
            "REQUESTED_URL: https://ollama.com/docs\n"
            "FINAL_URL: https://ollama.com/docs\n"
            "CONTENT_CHARS: 1234\n"
            "EXTRACTED_TEXT_BEGIN\nOllama documentation text\n"
            "EXTRACTED_TEXT_END"
        ),
        payload={"ok": True},
    )
    assert _specialist_tool_outcome("web_fetch", fetched) == "success"


def test_fetch_requires_actual_excerpt_and_keeps_page_text_separate_from_metadata():
    header = "WEB_FETCH_EVIDENCE\nHTTP_STATUS: 200\nCONTENT_CHARS: 200\n"
    for excerpt, expected in [
        ("", "failure"),
        (" \n ", "failure"),
        ("An example request timed out. FETCH_ERROR: is an error label.", "success"),
    ]:
        result = header + "EXTRACTED_TEXT_BEGIN\n" + excerpt + "\nEXTRACTED_TEXT_END"
        event = Event(EventKind.TOOL_RESULT, text=result, payload={"ok": True})
        assert _specialist_tool_outcome("web_fetch", event) == expected


if __name__ == "__main__":
    unittest.main()
