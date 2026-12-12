import json
import socket
import unittest
from contextlib import asynccontextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import httpx

from jarvis.plugins import wan_video
from jarvis.plugins.registry import PluginRegistry


class WanVideoTests(unittest.IsolatedAsyncioTestCase):
    def test_opt_in_required(self):
        registry = PluginRegistry(SimpleNamespace())
        with patch.dict("os.environ", {"NIGHT_CITY_WAN_COMFY_ROOT": ""}):
            wan_video.register(registry)
        self.assertIsNone(registry.get("generate_wan_video"))

    async def test_worker_never_starts_or_stops_an_existing_listener(self):
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            listener.listen()
            port = listener.getsockname()[1]
            with patch.object(wan_video.asyncio, "create_subprocess_exec") as start:
                with self.assertRaisesRegex(RuntimeError, "Port .* is unavailable"):
                    async with wan_video._comfy_worker(None, Path("."), "", port, Path("unused")):
                        self.fail("An existing listener must prevent worker startup")
                start.assert_not_called()

    async def test_generated_output_is_importable_as_a_studio_project(self):
        job = "252532fa-3c73-4d51-9b04-97bfd727cf13"
        output = {}

        def handle(request):
            path = request.url.path
            if path == "/prompt":
                graph = json.loads(request.content)["prompt"]
                self.assertEqual(graph["4"]["inputs"]["text"], "paper boat")
                self.assertEqual(graph["8"]["inputs"]["seed"], 42)
                output["filename"] = graph["11"]["inputs"]["filename_prefix"].split("/")[-1] + "_00001_.mp4"
                return httpx.Response(200, json={"prompt_id": job})
            if path == f"/history/{job}":
                return httpx.Response(200, json={job: {"status": {"status_str": "success"},
                    "outputs": {"11": {"images": [
                        {"type": "output", "subfolder": "NIGHT_CITY", "filename": output["filename"]},
                    ]}}}})
            if path == "/view":
                self.assertEqual(request.url.params["filename"], output["filename"])
                return httpx.Response(200, content=b"test mp4")
            self.fail(f"Unexpected request: {request.url}")

        @asynccontextmanager
        async def worker(*args):
            yield

        with TemporaryDirectory() as tmp:
            embedded = Path(tmp, "comfy", "python_embeded")
            embedded.mkdir(parents=True)
            (embedded / "python.exe").touch()
            registry = PluginRegistry(SimpleNamespace(project_root=tmp,
                model=SimpleNamespace(endpoint="http://127.0.0.1:1234")))
            client = httpx.AsyncClient(transport=httpx.MockTransport(handle))
            with (patch.dict("os.environ", {"NIGHT_CITY_WAN_COMFY_ROOT": "comfy"}),
                  patch.object(wan_video.httpx, "AsyncClient", return_value=client),
                  patch.object(wan_video, "_comfy_worker", worker),
                  patch.object(wan_video, "probe", return_value=(1.0625, {"video"}))):
                wan_video.register(registry)
                result = json.loads(await registry.get("generate_wan_video").invoke(
                    {"prompt": "paper boat", "seed": 42}))
            studio = json.loads(Path(result["project"]).read_text(encoding="utf-8"))
            self.assertEqual(studio, {"version": 1, "clips": [
                {"file": result["file"], "start": 0, "end": 1.0625},
            ]})
            self.assertEqual(Path(result["file"]).read_bytes(), b"test mp4")
