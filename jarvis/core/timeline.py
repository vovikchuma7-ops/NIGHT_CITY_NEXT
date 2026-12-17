"""Single shared, revisioned sequence for the editor and main-chat tools."""
from __future__ import annotations

from contextlib import closing
import json
from pathlib import Path
import sqlite3
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from video_studio import probe
from ..utils.security import workspace_path, is_sensitive_path

LOCAL_INPUT = ("-protocol_whitelist", "file", "-format_whitelist",
               "mov,matroska,webm,avi,mpegts,mp3,wav,flac,ogg,aac")


class StaleEdit(ValueError):
    pass


class Edit(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, strict=True)
    action: Literal["add_clip", "trim_clip", "split_clip", "move_clip", "add_title",
                    "set_effect", "undo", "redo"]
    revision: int = Field(ge=0)
    index: int | None = Field(None, ge=0)
    file: str | None = None
    start: float | None = Field(None, ge=0)
    end: float | None = Field(None, gt=0)
    at: float | None = Field(None, gt=0)
    position: int | None = Field(None, ge=0)
    title: str | None = Field(None, max_length=256)
    effect: Literal["none", "mono", "fade"] | None = None


class Timeline:
    def __init__(self, root: Path):
        self.root = root.resolve()
        self.path = workspace_path("data/studio/timeline.sqlite3", root)

    def media(self, file):
        if not file or ":" in file or "\\" in file:
            raise ValueError("Нужен относительный путь к медиафайлу")
        path = workspace_path(file, self.root)
        rel = path.relative_to(self.root).as_posix()
        if (not rel.startswith(("data/uploads/", "data/outputs/video/"))
                or is_sensitive_path(path) or not path.is_file()):
            raise ValueError("Исходник недоступен. Импортируйте его в Video Studio.")
        return path

    def inspect(self, file):
        path = self.media(file)
        duration, streams = probe(path, LOCAL_INPUT)
        if not streams.intersection({"video", "audio"}):
            raise ValueError("Нет аудио или видео")
        return {"file": path.relative_to(self.root).as_posix(), "duration": duration,
                "streams": sorted(streams)}

    def _apply(self, clips, edit):
        action = edit.action
        if action == "add_clip":
            if len(clips) >= 128:
                raise ValueError("Слишком много клипов")
            info = self.inspect(edit.file)
            clips.append(dict(info, start=0, end=info["duration"], effect="none", title=""))
            return
        i = edit.index
        if i is None or i >= len(clips):
            raise ValueError("Выберите клип")
        clip = clips[i]
        if action == "trim_clip" and edit.start is not None and edit.end is not None:
            if edit.start < edit.end <= clip["duration"] + .001:
                clip.update(start=edit.start, end=edit.end)
                return
        elif action == "split_clip" and edit.at is not None and len(clips) < 128:
            if clip["start"] < edit.at < clip["end"]:
                clips.insert(i+1, dict(clip, start=edit.at))
                clip["end"] = edit.at
                return
        elif action == "move_clip" and edit.position is not None and edit.position < len(clips):
            clips.insert(edit.position, clips.pop(i))
            return
        elif action in ("set_effect", "add_title"):
            key = "effect" if action == "set_effect" else "title"
            if getattr(edit, key) is not None:
                clip[key] = getattr(edit, key)
                return
        raise ValueError("Проверьте параметры операции и границы клипа")

    def state(self, edit: Edit | None = None):
        if not edit and not self.path.exists():
            return dict(revision=0, clips=[], undo=False, redo=False)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path, timeout=10)) as db, db:
            db.execute("BEGIN IMMEDIATE" if edit else "BEGIN")
            db.execute("CREATE TABLE IF NOT EXISTS edits (id INTEGER PRIMARY KEY, state TEXT NOT NULL)")
            row = db.execute("SELECT id,state FROM edits ORDER BY id DESC LIMIT 1").fetchone()
            revision, state = (row[0], json.loads(row[1])) if row else (0, {"history": [[]], "pos": 0})
            history, pos = state["history"], state["pos"]
            if edit:
                if edit.revision != revision:
                    raise StaleEdit("Таймлайн уже изменён. Обновите проект.")
                if edit.action in ("undo", "redo"):
                    pos += 1 if edit.action == "redo" else -1
                    if not 0 <= pos < len(history):
                        raise ValueError("Нет доступного шага")
                else:
                    clips = [dict(c) for c in history[pos]]
                    self._apply(clips, edit)
                    history = history[max(0, pos-29):pos+1] + [clips]
                    pos = len(history)-1
                revision += 1
                db.execute("INSERT INTO edits VALUES (?, ?)", (revision, json.dumps(
                    dict(history=history, pos=pos), ensure_ascii=False)))
                db.execute("DELETE FROM edits WHERE id < ?", (revision,))
            return dict(revision=revision, clips=history[pos], undo=pos > 0, redo=pos+1 < len(history))
