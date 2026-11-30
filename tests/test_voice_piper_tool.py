"""Regression tests for the voice agent's local Piper integration."""
import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace

from jarvis.plugins import voice_tools_optional
from jarvis.plugins.base import consume_pending


class FakeRegistry:
    def __init__(self, cfg):
        self.cfg = cfg
        self.tools = {}
        self.plugin = None

    def add_pending(self, plugin_name):
        for item in consume_pending(plugin_name):
            self.tools[item.name] = item

    def register_plugin(self, info):
        self.plugin = info


def test_piper_model_registers_voice_agent_speak_without_pyttsx3(tmp_path, monkeypatch):
    model = tmp_path / "ru_RU-irina-medium.onnx"
    model.write_bytes(b"test-model")
    cfg = SimpleNamespace(
        voice=SimpleNamespace(provider="piper", piper_enabled=True, piper_model=str(model)),
        abs_path=lambda _path: model,
    )
    registry = FakeRegistry(cfg)

    def fake_find_spec(name):
        return object() if name == "piper" else None

    monkeypatch.setattr(voice_tools_optional.importlib.util, "find_spec", fake_find_spec)
    monkeypatch.setattr(voice_tools_optional.os, "name", "nt")
    played = []
    fake_winsound = SimpleNamespace(
        SND_MEMORY=1,
        PlaySound=lambda audio, flags: played.append((audio, flags)),
    )
    monkeypatch.setitem(sys.modules, "winsound", fake_winsound)

    from jarvis.server import routes
    monkeypatch.setattr(routes, "_synthesize_with_piper", lambda text, _cfg: b"RIFF-test-wav")

    voice_tools_optional.register(registry)

    assert "speak" in registry.tools
    assert "listen" not in registry.tools
    result = asyncio.run(registry.tools["speak"].invoke({"text": "Привет"}))

    assert "Piper Irina" in result
    assert played == [(b"RIFF-test-wav", fake_winsound.SND_MEMORY)]
    assert registry.plugin is not None
    assert "local Piper Irina TTS" in registry.plugin.description
