"""Render a local Video Studio timeline from the NIGHT CITY chat."""
import asyncio
import json
import threading
from pathlib import Path
from uuid import uuid4

from video_studio import render
from ..core.permissions import Permission
from ..core.task_progress import report
from ..utils.security import is_sensitive_path, workspace_path
from .base import PluginInfo, tool


def register(registry):
    root = Path(registry.cfg.project_root)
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
            options = ("-protocol_whitelist", "file", "-format_whitelist",
                       "mov,matroska,webm,avi,mpegts,mp3,wav,flac,ogg,aac")
            duration = render(timeline, output, progress, input_options=options)
            return json.dumps({"file": str(output), "seconds": duration,
                               "bytes": output.stat().st_size}, ensure_ascii=False)

    @tool(name="render_video", description="Edit local workspace audio/video clips in order. "
          "Trim using seconds, add optional titles, export and verify a new MP4.",
          parameters={"type": "object", "properties": {
              "clips": {"type": "array", "items": clip_schema, "minItems": 1}},
              "required": ["clips"]}, permission=Permission.CAUTION)
    async def render_video(clips: list) -> str:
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
