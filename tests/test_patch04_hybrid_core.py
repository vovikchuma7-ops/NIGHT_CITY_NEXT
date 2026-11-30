import unittest
from types import SimpleNamespace

from jarvis.agents.base import AgentRegistry, Agent
from jarvis.agents.manager import ManagerAgent
from jarvis.agents.code import CodeAgent
from jarvis.core.brain import BrainReply, ToolCall
from jarvis.core.events import Event, EventKind
from jarvis.core.orchestrator import Orchestrator


class QueueBrain:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    async def chat(self, messages, tool_schemas=None):
        self.calls.append((messages, tool_schemas))
        return self.replies.pop(0)


class Memory:
    def append_message(self, role, content):
        pass


def make_orch(brain):
    orch = Orchestrator.__new__(Orchestrator)
    orch.brain = brain
    orch.agents = AgentRegistry()
    orch.agents.add(ManagerAgent())
    orch.agents.add(CodeAgent())
    orch._active_agent = None
    orch._history = []
    orch.registry = SimpleNamespace(all_tools=lambda: [SimpleNamespace(name="write_file")], get=lambda name: None)
    orch.cfg = SimpleNamespace(A=SimpleNamespace(persona="NIGHT CITY"))
    orch.memory = Memory()
    orch._system_prompt = lambda: "system"
    orch._tool_schemas = lambda: []
    return orch


class Patch04HybridCoreTests(unittest.IsolatedAsyncioTestCase):
    def test_russian_multistep_detection(self):
        orch = make_orch(QueueBrain([]))
        self.assertTrue(orch._should_use_hybrid(
            "Сначала изучи код, затем исправь ошибку, после этого запусти тесты и подготовь отчёт."
        ))

    def test_short_question_stays_out_of_hybrid(self):
        orch = make_orch(QueueBrain([]))
        self.assertFalse(orch._should_use_hybrid("Сколько времени?"))

    async def test_no_tool_calls_means_unverified(self):
        orch = make_orch(QueueBrain([BrainReply(text="Готово, я всё сделал.")]))
        events = [e async for e in orch._run_specialist_task(
            "code", "Напиши функцию", "Напиши функцию", []
        )]
        terminal = [e for e in events if e.payload.get("task_status")][-1]
        self.assertEqual(terminal.payload["task_status"], "UNVERIFIED")
        self.assertEqual(terminal.payload["tool_calls"], 0)

    async def test_successful_tool_result_means_completed(self):
        orch = make_orch(QueueBrain([
            BrainReply(text="", tool_calls=[ToolCall("safe_tool", {}, call_id="c1")]),
            BrainReply(text="Tool output confirms success."),
        ]))
        async def invoke(tc):
            yield Event(EventKind.TOOL_RESULT, text="ok", payload={"tool": tc.name, "ok": True})
        orch._invoke_tool = invoke
        events = [e async for e in orch._run_specialist_task(
            "code", "Run safe check", "Run safe check", []
        )]
        terminal = [e for e in events if e.payload.get("task_status")][-1]
        self.assertEqual(terminal.payload["task_status"], "COMPLETED")
        self.assertEqual(terminal.payload["tool_successes"], 1)

    async def test_mixed_success_and_denial_means_partial(self):
        orch = make_orch(QueueBrain([
            BrainReply(text="", tool_calls=[
                ToolCall("read_file", {}, call_id="c1"),
                ToolCall("write_file", {}, call_id="c2"),
            ]),
            BrainReply(text="One action succeeded and one was denied."),
        ]))
        async def invoke(tc):
            if tc.name == "read_file":
                yield Event(EventKind.TOOL_RESULT, text="read ok", payload={"tool": tc.name, "ok": True})
            else:
                yield Event(EventKind.TOOL_RESULT, text="denied", payload={
                    "tool": tc.name, "ok": False, "denied": True
                })
        orch._invoke_tool = invoke
        events = [e async for e in orch._run_specialist_task(
            "code", "Read then write", "Read then write", []
        )]
        terminal = [e for e in events if e.payload.get("task_status")][-1]
        self.assertEqual(terminal.payload["task_status"], "PARTIAL")

    async def test_denied_tool_is_blocked(self):
        orch = make_orch(QueueBrain([
            BrainReply(text="", tool_calls=[ToolCall("dangerous_tool", {}, call_id="c1")]),
            BrainReply(text="Action denied.")
        ]))
        async def invoke(tc):
            yield Event(EventKind.TOOL_RESULT, text="denied", payload={
                "tool": tc.name, "ok": False, "denied": True
            })
        orch._invoke_tool = invoke
        events = [e async for e in orch._run_specialist_task(
            "code", "Do restricted action", "Do restricted action", []
        )]
        terminal = [e for e in events if e.payload.get("task_status")][-1]
        self.assertEqual(terminal.payload["task_status"], "BLOCKED")

    async def test_critic_does_not_accept_not_pass(self):
        class CriticBrain:
            async def chat(self, messages, tool_schemas=None):
                return BrainReply(text="VERDICT: NOT PASS\nSomething is wrong.")
        orch = make_orch(CriticBrain())
        orch._critic_agent = SimpleNamespace(system_prompt="critic")
        event = await orch._emit_critic_review("request", "answer")
        self.assertNotEqual(event.payload["status"], "pass")

    async def test_noncompleted_dependency_is_skipped(self):
        # Manager plan has two dependent tasks. First specialist emits no tool call.
        brain = QueueBrain([
            BrainReply(text='{"tasks":[{"agent":"code","task":"Inspect","depends_on":[]},'
                              '{"agent":"code","task":"Fix after inspect","depends_on":[0]}]}'),
            BrainReply(text="I inspected it."),
            BrainReply(text="Final report: first unverified, second skipped."),
            BrainReply(text="VERDICT: NEEDS_WORK\nExecution was not verified."),
        ])
        orch = make_orch(brain)
        orch._critic_agent = SimpleNamespace(system_prompt="critic")
        events = [e async for e in orch._handle_hybrid_message(
            "Сначала изучи код, затем исправь ошибку и проверь результат."
        )]
        blocked = [e for e in events if e.payload.get("task_status") == "BLOCKED"]
        self.assertTrue(blocked)
        critic = [e for e in events if e.payload.get("agent") == "critic"][-1]
        self.assertEqual(critic.payload["status"], "needs_work")


    async def test_nonzero_shell_returncode_is_not_completed(self):
        orch = make_orch(QueueBrain([
            BrainReply(text="", tool_calls=[ToolCall("run_shell", {}, call_id="c1")]),
            BrainReply(text="The command failed."),
        ]))
        async def invoke(tc):
            yield Event(EventKind.TOOL_RESULT, text="$ pytest\nreturncode: 2\n--- stderr ---\nfailed",
                        payload={"tool": tc.name, "ok": True})
        orch._invoke_tool = invoke
        events = [e async for e in orch._run_specialist_task(
            "code", "Run tests", "Run tests", []
        )]
        terminal = [e for e in events if e.payload.get("task_status")][-1]
        self.assertEqual(terminal.payload["task_status"], "FAILED")
        self.assertEqual(terminal.payload["tool_failures"], 1)

    async def test_error_text_returned_without_exception_is_not_completed(self):
        orch = make_orch(QueueBrain([
            BrainReply(text="", tool_calls=[ToolCall("read_file", {}, call_id="c1")]),
            BrainReply(text="The file was missing."),
        ]))
        async def invoke(tc):
            yield Event(EventKind.TOOL_RESULT, text="path does not exist: missing.py",
                        payload={"tool": tc.name, "ok": True})
        orch._invoke_tool = invoke
        events = [e async for e in orch._run_specialist_task(
            "code", "Read missing.py", "Read missing.py", []
        )]
        terminal = [e for e in events if e.payload.get("task_status")][-1]
        self.assertEqual(terminal.payload["task_status"], "FAILED")

    async def test_five_hop_limit_cannot_be_reported_completed(self):
        replies = [
            BrainReply(text="", tool_calls=[ToolCall("safe_tool", {}, call_id=f"c{i}")])
            for i in range(5)
        ]
        orch = make_orch(QueueBrain(replies))
        async def invoke(tc):
            yield Event(EventKind.TOOL_RESULT, text="ok", payload={"tool": tc.name, "ok": True})
        orch._invoke_tool = invoke
        events = [e async for e in orch._run_specialist_task(
            "code", "Do five steps", "Do five steps", []
        )]
        terminal = [e for e in events if e.payload.get("task_status")][-1]
        self.assertEqual(terminal.payload["task_status"], "PARTIAL")

    async def test_state_restored_if_system_prompt_raises(self):
        orch = make_orch(QueueBrain([]))
        original_history = [{"role": "user", "content": "keep"}]
        original_agent = None
        orch._history = original_history
        def broken_prompt():
            raise RuntimeError("prompt failure")
        orch._system_prompt = broken_prompt
        events = [e async for e in orch._run_specialist_task(
            "code", "Inspect", "Inspect", []
        )]
        self.assertIs(orch._history, original_history)
        self.assertIs(orch._active_agent, original_agent)
        terminal = [e for e in events if e.payload.get("task_status")][-1]
        self.assertEqual(terminal.payload["task_status"], "FAILED")


if __name__ == "__main__":
    unittest.main()
