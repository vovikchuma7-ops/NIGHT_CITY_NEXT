import asyncio
import unittest
from types import SimpleNamespace
from starlette.websockets import WebSocketState, WebSocketDisconnect
from jarvis.server.ws import websocket_endpoint
from jarvis.core.hooks import HookRegistry
from jarvis.core.orchestrator import Orchestrator, ToolCall
from jarvis.core.permissions import Decision, Permission
from jarvis.plugins.base import Tool


class Socket:
    def __init__(self, state):
        self.app = SimpleNamespace(state=state)
        self.application_state = WebSocketState.CONNECTED
        self.inbox = asyncio.Queue()
        self.sent = asyncio.Queue()

    async def accept(self):
        pass

    async def send_json(self, msg):
        await self.sent.put(msg)

    async def receive_json(self):
        msg = await self.inbox.get()
        if msg is None:
            raise WebSocketDisconnect()
        return msg

    async def wait_for_text(self, text):
        while text not in (await asyncio.wait_for(self.sent.get(), 3)).get("text", ""):
            pass


class TurnQueueTests(unittest.IsolatedAsyncioTestCase):
    async def test_stop_while_confirming_does_not_continue_to_next_tool(self):
        await self._check_stop("ask")

    async def test_stop_at_second_permission_check_aborts_the_turn(self):
        await self._check_stop("pre_hook")

    async def _check_stop(self, first_value):
        executed = []
        tool = Tool(name="sample", description="sample", permission=Permission.CAUTION,
                    parameters={"type": "object", "properties": {"value": {"type": "string"}}},
                    handler=lambda value: executed.append(value) or "ok")
        orch = Orchestrator.__new__(Orchestrator)
        orch._active_agent, orch._history, orch.busy_tool = None, [], None
        orch.registry = SimpleNamespace(get=lambda name: tool)
        orch.hooks = HookRegistry()
        orch.hooks.add_pre(lambda name, args: {"value": "ask"} if args["value"] == "pre_hook" else args)
        orch.actions = SimpleNamespace(record=lambda *args, **kwargs: None)
        orch.permissions = SimpleNamespace(evaluate=lambda req:
            Decision.ASK if req.args["value"] == "ask" else Decision.ALLOW)

        async def handle(text, attachments=None):
            for value in (first_value, "unexpected") if text == "first" else ("new",):
                async for event in orch._invoke_tool(ToolCall("sample", {"value": value}, "", value)):
                    yield event

        orch.handle_user_message = handle
        cfg = SimpleNamespace(A=SimpleNamespace(name="test"), model=SimpleNamespace(provider="local", model="test"))
        socket = Socket(SimpleNamespace(orchestrator=orch, memory=None, agents=None, cfg=cfg))
        task = asyncio.create_task(websocket_endpoint(socket))
        try:
            await socket.inbox.put({"type": "chat", "text": "first"})
            while True:
                message = await asyncio.wait_for(socket.sent.get(), 3)
                if message["type"] == "confirm_request":
                    break
            await socket.inbox.put({"type": "cancel"})
            await socket.wait_for_text("user request")
            self.assertEqual(executed, [])
            self.assertIsNone(orch.busy_tool)
            await socket.inbox.put({"type": "confirm", "id": message["id"], "approved": True})
            await socket.inbox.put({"type": "chat", "text": "next"})
            await socket.wait_for_text("ok")
            self.assertEqual(executed, ["new"])
        finally:
            await socket.inbox.put(None)
            await asyncio.wait_for(task, 3)

    async def test_cancelled_waiter_never_runs_and_following_turn_can_run(self):
        started = asyncio.Queue()
        release = asyncio.Event()

        async def handle(text, attachments=None):
            await started.put(text)
            await release.wait()
            for event in ():
                yield event

        cfg = SimpleNamespace(A=SimpleNamespace(name="test"), model=SimpleNamespace(provider="local", model="test"))
        state = SimpleNamespace(orchestrator=SimpleNamespace(handle_user_message=handle),
                                memory=None, agents=None, cfg=cfg)
        first, second = Socket(state), Socket(state)
        tasks = [asyncio.create_task(websocket_endpoint(s)) for s in (first, second)]
        try:
            await first.inbox.put({"type":"chat", "text":"first"})
            self.assertEqual(await asyncio.wait_for(started.get(), 3), "first")
            await second.inbox.put({"type":"chat", "text":"cancel me"})
            await second.wait_for_text("очереди")
            self.assertTrue(started.empty())
            await second.inbox.put({"type":"cancel"})
            await second.wait_for_text("user request")
            await second.inbox.put({"type":"chat", "text":"next"})
            await second.wait_for_text("очереди")
            release.set()
            self.assertEqual(await asyncio.wait_for(started.get(), 3), "next")
        finally:
            release.set()
            for socket in (first, second):
                await socket.inbox.put(None)
            await asyncio.wait_for(asyncio.gather(*tasks), 3)
