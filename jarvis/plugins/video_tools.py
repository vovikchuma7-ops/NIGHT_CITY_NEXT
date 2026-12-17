"""Render a local Video Studio timeline from the NIGHT CITY chat."""
import asyncio
import json
import threading
from pathlib import Path
from uuid import uuid4

from video_studio import render
from ..core.permissions import Permission
from ..core.task_progress import report
from ..core.timeline import Edit, LOCAL_INPUT, StaleEdit, Timeline
from ..utils.security import is_sensitive_path, workspace_path
from .base import PluginInfo, tool


def register(registry):
    root = Path(registry.cfg.project_root)
    studio = Timeline(root)
    registry.services["timeline"] = studio
    render_lock = threading.Lock()
    clip_schema = {
        "type": "object",
        "properties": {
            "file": {"type": "string"},
            "start": {"type": "number"},
            "end": {"type": "number"},
            "effect": {"enum": ["none", "mono", "fade"]},
            "title": {"type": "string"},
        },
        "required": ["file", "start", "end"],
    }

    def export(timeline, cancelled):
        def progress(message):
            if cancelled.is_set():
                raise InterruptedError("Экспорт остановлен")
            report(message)

        with render_lock:
            folder = workspace_path("data/outputs/video", root)
            folder.mkdir(parents=True, exist_ok=True)
            output = folder / f"{uuid4().hex}.mp4"
            duration = render(timeline, output, progress, input_options=LOCAL_INPUT)
            return json.dumps({"file": str(output), "seconds": duration,
                               "bytes": output.stat().st_size}, ensure_ascii=False)

    @tool(name="inspect_media", description="Read Video Studio timeline and revision. "
          "Optionally probe a media file under data/uploads/ or data/outputs/video/.",
          parameters={"type": "object", "properties": {"file": {"type": "string"}}})
    async def inspect_media(file: str | None = None):
        state = await asyncio.to_thread(studio.state)
        if file:
            state["media"] = await asyncio.to_thread(studio.inspect, file)
        return json.dumps(state, ensure_ascii=False)

    @tool(name="edit_timeline", description="Update shared Video Studio. First inspect_media. "
          "Use its revision, zero-based index, source seconds for start/end or split at, "
          "position for move, relative file for add_clip. Does not render.",
          parameters=Edit.model_json_schema(), permission=Permission.CAUTION)
    async def edit_timeline(**args):
        return json.dumps(await asyncio.to_thread(studio.state, Edit(**args)), ensure_ascii=False)

    @tool(name="render_video", description="Export verified MP4 from the shared Video Studio "
          "revision OR a separate list of trimmed workspace clips in seconds.",
          parameters={"type": "object", "properties": {
              "clips": {"type": "array", "items": clip_schema, "minItems": 1},
              "revision": {"type": "integer", "minimum": 1}},
              "oneOf": [{"required": ["clips"]}, {"required": ["revision"]}]}, permission=Permission.CAUTION)
    async def render_video(clips: list | None = None, revision: int | None = None) -> str:
        if revision is not None:
            state = await asyncio.to_thread(studio.state)
            if clips is not None or type(revision) is not int or revision != state["revision"]:
                raise StaleEdit("Укажите только актуальную ревизию таймлайна")
            clips = state["clips"]
            for clip in clips:
                studio.media(clip["file"])
        if not isinstance(clips, list) or not clips:
            raise ValueError("Добавьте хотя бы один клип")
        timeline = []
        for clip in clips:
            path = workspace_path(clip["file"], root)
            if is_sensitive_path(path) or not path.is_file():
                raise ValueError("Выберите доступный медиафайл проекта")
            timeline.append(dict(clip, file=str(path)))
        cancelled = threading.Event()
        try:
            return await asyncio.to_thread(export, timeline, cancelled)
        finally:
            cancelled.set()

    registry.add_pending("video_tools")
    registry.register_plugin(PluginInfo(name="video_tools", description="Local Video Studio export",
                                        permissions_needed=[Permission.CAUTION]))
