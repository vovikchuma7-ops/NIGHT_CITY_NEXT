import asyncio
import unittest
from types import SimpleNamespace
from starlette.websockets import WebSocketState, WebSocketDisconnect
from jarvis.server.ws import websocket_endpoint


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
