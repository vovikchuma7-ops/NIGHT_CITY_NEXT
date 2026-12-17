import asyncio
import socket
import unittest
import httpx
from unittest.mock import AsyncMock, Mock, patch

from jarvis.config import Config, LocalProfile, RoutingConfig
from jarvis.core.brain import BrainReply, LLMBrain
from jarvis.core.model_provider import LlamaCppProvider, OllamaProvider, ollama_models
from jarvis.core.model_router import ModelRouter, structured_review


class Provider:
    endpoint = "http://127.0.0.1:9931/v1"
    headers = {}

    def __init__(self, events):
        self.events = events
        self.active = None
        self.busy = False

    async def start(self, p):
        self.active = p
        self.events.append(("start", p.name))
        if self.busy:
            raise RuntimeError("busy")

    async def ready(self, p):
        return p == self.active

    async def stop(self):
        self.events.append(("stop", self.active.name))
        self.active = None


class Brain(LLMBrain):
    async def chat(self, messages, tool_schemas=None):
        assert self.mc.api_key == ""
        return BrainReply(self.mc.model)

    async def chat_stream(self, messages, tool_schemas=None, on_delta=None):
        on_delta(self.mc.model)
        await asyncio.sleep(.02)
        on_delta("end")
        return BrainReply(self.mc.model)


class RouterTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.events = []
        self.small = LocalProfile(name="default", vram_mib=4000)
        self.large = LocalProfile(name="big", gguf="model", projector="vision",
                                  roles=["code", "vision"], vram_mib=9000, vision=True)
        self.cfg = Config(routing=RoutingConfig(enabled=True, profiles=[self.small, self.large]))
        self.providers = {name: Provider(self.events) for name in ("llama.cpp", "ollama")}
        self.free = (7000, 10000)
        self.router = ModelRouter(self.cfg, providers=self.providers, brain_factory=Brain,
                                  memory_probe=lambda: self.free)
        self.addAsyncCleanup(self.router.aclose)

    async def test_sequential_switch_reuse_and_shutdown(self):
        for role in ("chat", "planner", "code", "critic"):
            result = await self.router.chat_for(role, [])
            self.assertEqual(result.text, "big" if role == "code" else "default")
        await self.router.aclose()
        self.assertEqual(self.events, [(op, name) for name in ("default", "big", "default")
                                       for op in ("start", "stop")])
        self.assertTrue((await self.router.chat([])).error)
        self.assertFalse(Config().routing.enabled)

    async def test_stream_owns_slot_to_last_delta(self):
        replies = await asyncio.gather(
            self.router.chat_stream([], on_delta=self.events.append),
            self.router.chat_for("code", []))
        self.assertEqual([r.text for r in replies], ["default", "big"])
        self.assertLess(self.events.index("end"), self.events.index(("start", "big")))

    async def test_low_vram_uses_smaller_profile_and_low_ram_blocks(self):
        self.free = (5000, 5500)
        self.assertEqual((await self.router.chat_for("code", [])).text, "default")
        self.free = (700, 11000)
        self.assertIn("Insufficient", (await self.router.chat_for("code", [])).error)
        self.assertEqual(self.events, [("start", "default"), ("stop", "default")])

    async def test_no_silent_downgrade_for_vision_or_tools(self):
        picture = [{"content": [{"type": "image_url", "image_url": {"url": "data:"}}]}]
        self.assertEqual((await self.router.chat(picture)).text, "big")
        attached = [{"content": "look", "attachments": [{"type": "image", "data_url": "data:"}]}]
        self.assertEqual((await self.router.chat(attached)).text, "big")
        self.large.tools = False
        self.assertIn("No local profile", (await self.router.chat(picture, [{}])).error)

    async def test_cancel_and_resume(self):
        started = asyncio.Event()
        job = asyncio.create_task(self.router.chat_stream([], on_delta=lambda _: started.set()))
        await started.wait()
        job.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await job
        self.assertEqual(self.events[-1], ("stop", "default"))
        self.assertEqual((await self.router.chat_for("code", [])).text, "big")

    async def test_recover_from_failed_start(self):
        self.providers["ollama"].busy = True
        self.assertIn("busy", (await self.router.chat([])).error)
        self.assertEqual(self.events[-1], ("stop", "default"))
        self.assertEqual((await self.router.chat_for("code", [])).text, "big")

    async def test_failed_unload_blocks_second_model(self):
        await self.router.chat([])
        with patch.object(self.providers["ollama"], "stop", AsyncMock(side_effect=TimeoutError)):
            self.assertTrue((await self.router.chat_for("code", [])).error)
            self.assertEqual(self.events, [("start", "default")])
        self.assertEqual((await self.router.chat_for("code", [])).text, "big")

    async def test_foreign_ollama_is_never_adopted(self):
        with patch("jarvis.core.model_provider.ollama_models", AsyncMock(return_value=[{"name": "other"}])):
            for provider in (OllamaProvider(), LlamaCppProvider(self.cfg)):
                with self.assertRaisesRegex(RuntimeError, "busy"):
                    await provider.start(self.small)
                await provider.stop()

    async def test_transient_timeout_retries_but_persistent_timeout_blocks(self):
        response = httpx.Response(200, json={"models": [{"name": "foreign"}]},
                                  request=httpx.Request("GET", "http://127.0.0.1:11434/api/ps"))
        with patch("jarvis.core.model_provider.asyncio.sleep", AsyncMock()), patch.object(
            httpx.AsyncClient, "get", AsyncMock(side_effect=[httpx.ConnectTimeout("busy"), response])
        ):
            self.assertEqual(await ollama_models(), [{"name": "foreign"}])
        with patch("jarvis.core.model_provider.asyncio.sleep", AsyncMock()), patch.object(
            httpx.AsyncClient, "get", AsyncMock(side_effect=httpx.ConnectTimeout("busy"))
        ):
            with self.assertRaises(httpx.ConnectTimeout):
                await ollama_models()

    async def test_manager_schema_only_allows_live_specialists(self):
        self.large.roles.append("manager")
        with patch.object(Brain, "_chat_openai_compatible", AsyncMock(return_value=BrainReply("{}"))) as call:
            await self.router.chat_for("manager", [], roles=["research", "code"])
            schema = call.await_args.kwargs["response_schema"]
            items = schema["properties"]["tasks"]["items"]
            self.assertEqual(items["properties"]["agent"]["enum"], ["research", "code"])
            self.assertEqual(items["required"], ["agent", "task", "depends_on"])

    async def test_critic_rejects_incomplete_or_invalid_json(self):
        messages = [{"role": "system", "content": "Review"}]
        valid = '{"verdict":"PASS","evidence":"stdout matches 42"}'
        brain = Mock()
        for text, finish in [(valid, "length"), ("PASS", "stop"), ("{}", "stop"),
                             ('{"verdict":"PASS","evidence":"  "}', "stop"),
                             ('{"verdict":"other","evidence":"42"}', "stop")]:
            brain._chat_openai_compatible = AsyncMock(return_value=BrainReply(text, finish_reason=finish))
            result = await structured_review(brain, messages)
            self.assertTrue(result.error)
            self.assertFalse(result.text)
        brain._chat_openai_compatible = AsyncMock(return_value=BrainReply(valid, finish_reason="stop"))
        self.assertEqual((await structured_review(brain, messages)).text, "VERDICT: PASS\nstdout matches 42")
        self.assertEqual(messages[0]["content"], "Review")

    async def test_no_foreign_server_on_occupied_port(self):
        with socket.socket() as server, patch("jarvis.core.model_provider.ollama_models",
                                               AsyncMock(return_value=[])):
            server.bind(("127.0.0.1", 0))
            server.listen()
            self.cfg.routing.port = server.getsockname()[1]
            provider = LlamaCppProvider(self.cfg)
            with self.assertRaises(OSError):
                await provider.start(self.large)
            self.assertIsNone(provider.process)

    async def test_pressure_stop_is_latched_even_when_free_memory_recovers(self):
        provider = LlamaCppProvider(self.cfg)
        child = Mock()
        child.poll.return_value = None
        provider.process = child
        with patch("jarvis.core.model_provider.psutil.virtual_memory") as ram:
            ram.return_value.available = 2793 * 2**20
            await provider._watch_ram(child)
            child.terminate.assert_called_once()
            child.poll.return_value = 1
            await provider.stop()
            ram.return_value.available = 8100 * 2**20
            with self.assertRaisesRegex(RuntimeError, "2793 MiB"):
                await provider.start(self.large)
            self.assertIsNone(provider.process)
