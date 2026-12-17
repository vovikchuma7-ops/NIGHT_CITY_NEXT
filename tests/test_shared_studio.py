import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from jarvis.config import Config
from jarvis.core.permissions import Permission
from jarvis.core.timeline import Edit, Timeline, StaleEdit
from jarvis.plugins.registry import PluginRegistry
from jarvis.plugins.video_tools import register
from jarvis.server.routes import router


class SharedStudio(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.cfg = Config(project_root=self.root)
        self.registry = PluginRegistry(self.cfg)
        register(self.registry)
        app = FastAPI()
        app.state.cfg = self.cfg
        app.state.registry = self.registry
        app.include_router(router, prefix="/api")
        self.api = AsyncClient(transport=ASGITransport(app=app), base_url="http://test")
        self.addAsyncCleanup(self.api.aclose)
        self.path = "/api/studio/timeline"

    async def tool(self, name, **args):
        return json.loads(await self.registry.get(name).invoke(args))

    async def test_shared_state_and_conflicts(self):
        self.assertEqual((await self.api.get(self.path)).json()["revision"], 0)
        path = self.root / "data/uploads/a.mp4"
        path.parent.mkdir(parents=True)
        path.touch()
        with patch("jarvis.core.timeline.probe", return_value=(5, {"video"})):
            added = await self.tool("edit_timeline", revision=0, action="add_clip", file="data/uploads/a.mp4")
        self.assertEqual((await self.api.get(self.path)).json(), added)
        change = dict(action="split_clip", index=0, at=2.5, revision=1)
        self.assertEqual((await self.api.post(self.path, json=change)).status_code, 200)
        self.assertEqual((await self.api.post(self.path, json=change)).status_code, 409)
        self.assertEqual((await self.api.post(self.path, json=change, headers={"Origin": "https://other.test"})).status_code, 403)
        self.assertEqual((await self.tool("inspect_media"))["clips"][1]["start"], 2.5)
        with self.assertRaises(StaleEdit):
            await self.tool("render_video", revision=1)
        self.assertEqual(self.registry.get("render_video").permission, Permission.CAUTION)
        fresh = Timeline(self.root)
        self.assertEqual(fresh.state()["revision"], 2)
        self.assertEqual(len(fresh.state(Edit(action="undo", revision=2))["clips"]), 1)
        self.assertEqual(len(fresh.state(Edit(action="redo", revision=3))["clips"]), 2)
        fresh.state(Edit(action="undo", revision=4))
        new = fresh.state(Edit(action="trim_clip", revision=5, index=0, start=1, end=4))
        self.assertFalse(new["redo"])
        self.assertEqual(new["clips"][0]["start"], 1)
        with self.assertRaises(ValueError):
            fresh.state(Edit(action="split_clip", revision=6, index=0, at=4))
        self.assertEqual(fresh.state(), new)

    async def test_invalid_source(self):
        for file in ("data/uploads/missing.mp4", "config.yaml", "../other.mp4", "https://other.test/a"):
            reply = await self.api.post(self.path, json=dict(action="add_clip", file=file, revision=0))
            self.assertEqual(reply.status_code, 400)
        self.assertEqual((await self.api.get(self.path)).json()["revision"], 0)

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "requires FFmpeg")
    async def test_real_import_edit_and_render(self):
        sample = self.root / "sample.mp4"
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i",
                        "testsrc2=size=320x180:rate=25", "-t", "2", "-c:v", "libx264", str(sample)],
                       timeout=30, check=True)
        upload = await self.api.post("/api/upload", files={"file": ("sample.mp4", sample.read_bytes(), "video/mp4")})
        file = upload.json()["url"].replace("/api/files/", "data/")
        self.assertEqual((await self.api.get("/api/studio/media", params={"file": file})).content, sample.read_bytes())
        await self.tool("edit_timeline", action="add_clip", revision=0, file=file)
        await self.tool("edit_timeline", action="split_clip", revision=1, index=0, at=1)
        await self.tool("edit_timeline", action="move_clip", revision=2, index=0, position=1)
        await self.tool("edit_timeline", action="set_effect", revision=3, index=0, effect="mono")
        result = await self.tool("render_video", revision=4)
        self.assertGreater(result["bytes"], 1000)
        self.assertAlmostEqual(result["seconds"], 2, delta=.15)
