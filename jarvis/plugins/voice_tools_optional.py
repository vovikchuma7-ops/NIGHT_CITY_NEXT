"""OPTIONAL: Local microphone capture and system TTS.

Install SpeechRecognition, PyAudio and pyttsx3 from requirements-optional.txt.
Captured audio is transcribed with the shared local faster-whisper model; it is
not sent to Google's cloud speech-recognition service.
"""
from __future__ import annotations

import logging
import os
import tempfile

from ..core.permissions import Permission
from .base import PluginInfo, tool

log = logging.getLogger("jarvis.plugins.voice")


def register(registry):
    # Check imports without loading Whisper weights. The model stays lazy until listen().
    import importlib.util
    try:
        import speech_recognition as sr  # noqa: F401
        _stt_missing = [
            name for name in ("pyaudio", "faster_whisper")
            if importlib.util.find_spec(name) is None
        ]
        _stt_ok = not _stt_missing
    except ImportError:
        _stt_missing = ["SpeechRecognition"]
        _stt_ok = False

    try:
        import pyttsx3  # noqa: F401
        _tts_ok = True
    except ImportError:
        _tts_ok = False

    @tool(
        name="speak",
        description="Speak text aloud via the system's TTS engine (Windows SAPI by default).",
        permission=Permission.CAUTION,
        parameters={
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "required": ["text"],
        },
        preview=lambda a: f"TTS: {a.get('text','')[:60]}",
    )
    def speak(text: str) -> str:
        if not _tts_ok:
            return "pyttsx3 not installed (pip install pyttsx3)"
        import pyttsx3
        engine = pyttsx3.init()
        engine.say(text)
        engine.runAndWait()
        return f"spoke {len(text)} chars"

    @tool(
        name="listen",
        description="Capture a single utterance from the default microphone, return transcript. Requires a microphone.",
        permission=Permission.CAUTION,
        parameters={
            "type": "object",
            "properties": {"timeout": {"type": "integer", "default": 5}},
        },
        preview=lambda a: f"listen up to {a.get('timeout',5)}s",
    )
    def listen(timeout: int = 5) -> str:
        if not _stt_ok:
            return "Local microphone STT dependencies missing: " + ", ".join(_stt_missing) + ". Run install-optional.bat."
        import speech_recognition as sr
        r = sr.Recognizer()
        try:
            with sr.Microphone() as src:
                audio = r.listen(src, timeout=timeout, phrase_time_limit=timeout)
        except OSError as e:
            return f"no microphone available: {e}"
        except AttributeError as e:
            return (
                "backend microphone unavailable (PyAudio not installed). "
                "NIGHT CITY also supports the browser microphone via local /api/stt. "
                f"Detail: {e}"
            )
        wav_path = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                tmp.write(audio.get_wav_data())
                wav_path = tmp.name
            # Reuse the server's cached Whisper instance and lock so microphone
            # capture does not load a second model or race GPU eviction.
            from ..server.routes import (
                _filter_whisper_hallucination,
                _get_whisper_model,
                _whisper_lock,
            )
            voice_cfg = getattr(registry.cfg, "voice", None)
            language = getattr(voice_cfg, "stt_language", "ru")
            with _whisper_lock:
                model = _get_whisper_model()
                segments, _ = model.transcribe(
                    wav_path,
                    language=None if language == "auto" else language,
                    beam_size=1,
                    vad_filter=True,
                    condition_on_previous_text=False,
                    temperature=0.0,
                    initial_prompt=(
                        "Голосовая команда локальному помощнику NIGHT CITY. "
                        "Говорите по-русски; названия программ, файлов и команд "
                        "могут быть на английском. Не добавляйте слова, которых нет в записи."
                    ),
                )
                transcript = " ".join(
                    segment.text.strip() for segment in segments
                ).strip()
            return _filter_whisper_hallucination(transcript) or "(could not understand audio)"
        except Exception as e:  # noqa: BLE001
            log.exception("local Whisper microphone transcription failed")
            return f"Local Whisper STT failed: {e}"
        finally:
            if wav_path:
                try:
                    os.unlink(wav_path)
                except OSError:
                    pass

    @tool(
        name="microphone_status",
        description="Detect whether a microphone is currently available.",
        permission=Permission.SAFE,
        parameters={"type": "object", "properties": {}},
    )
    def microphone_status() -> str:
        if not _stt_ok:
            return "Local microphone STT dependencies missing: " + ", ".join(_stt_missing) + ". Run install-optional.bat."
        import speech_recognition as sr
        try:
            mics = sr.Microphone.list_microphone_names()
        except OSError as e:
            return f"audio backend error: {e}"
        except AttributeError as e:
            # PyAudio missing — backend-side mic enumeration unavailable.
            # NIGHT CITY uses the BROWSER mic via MediaRecorder + local /api/stt, so
            # this tool isn't required for voice input to work.
            return (
                "backend mic enumeration unavailable (PyAudio not installed). "
                "Browser mic via /api/stt is used instead and is independent of this. "
                "To enable backend mic listing: python -m pip install PyAudio. "
                f"(detail: {e})"
            )
        if not mics:
            return "no microphones detected"
        return "microphones detected:\n" + "\n".join(f"- {m}" for m in mics)

    registry.add_pending("voice_tools_optional")
    registry.register_plugin(PluginInfo(
        name="voice_tools_optional",
        description="OPTIONAL voice: TTS, STT, mic detection.",
        permissions_needed=[Permission.CAUTION],
    ))
