"""Optional local microphone capture and system TTS.

Backend microphone capture requires SpeechRecognition, PyAudio and faster-whisper.
Captured audio is transcribed with the shared local Whisper model; it is never
sent to Google's cloud speech-recognition service. Browser STT remains separate.
"""
from __future__ import annotations

import importlib.util
import logging
import os
import tempfile

from ..core.permissions import Permission
from .base import PluginInfo, tool

log = logging.getLogger("jarvis.plugins.voice")


def register(registry):
    # Check imports without loading Whisper weights. The model stays lazy until listen().
    try:
        import speech_recognition as sr  # noqa: F401
        stt_missing = [
            name for name in ("pyaudio", "faster_whisper")
            if importlib.util.find_spec(name) is None
        ]
        stt_ok = not stt_missing
    except ImportError:
        stt_missing = ["SpeechRecognition"]
        stt_ok = False

    try:
        import pyttsx3  # noqa: F401
        tts_ok = True
    except ImportError:
        tts_ok = False

    if tts_ok:
        @tool(
            name="speak",
            description="Speak text aloud via the system TTS engine (Windows SAPI by default).",
            permission=Permission.CAUTION,
            parameters={
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"],
            },
            preview=lambda a: f"TTS: {a.get('text','')[:60]}",
        )
        def speak(text: str) -> str:
            import pyttsx3
            engine = pyttsx3.init()
            engine.say(text)
            engine.runAndWait()
            return f"spoke {len(text)} chars"

    if stt_ok:
        @tool(
            name="listen",
            description="Capture one utterance from the default microphone and transcribe it with local Whisper.",
            permission=Permission.CAUTION,
            parameters={
                "type": "object",
                "properties": {"timeout": {"type": "integer", "default": 5}},
            },
            preview=lambda a: f"listen up to {a.get('timeout',5)}s",
        )
        def listen(timeout: int = 5) -> str:
            import speech_recognition as sr
            r = sr.Recognizer()
            timeout = max(1, min(int(timeout), 30))
            try:
                with sr.Microphone() as src:
                    audio = r.listen(src, timeout=timeout, phrase_time_limit=timeout)
            except sr.WaitTimeoutError:
                return "(no speech detected before timeout)"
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
            description="Detect whether a backend microphone is available.",
            permission=Permission.SAFE,
            parameters={"type": "object", "properties": {}},
        )
        def microphone_status() -> str:
            import speech_recognition as sr
            try:
                mics = sr.Microphone.list_microphone_names()
            except OSError as e:
                return f"audio backend error: {e}"
            except AttributeError as e:
                return (
                    "backend mic enumeration unavailable (PyAudio not installed). "
                    "Browser mic via local /api/stt is independent of this. "
                    f"(detail: {e})"
                )
            if not mics:
                return "no microphones detected"
            return "microphones detected:\\n" + "\\n".join(f"- {m}" for m in mics)

    registry.add_pending("voice_tools_optional")
    available = []
    if tts_ok:
        available.append("system TTS")
    if stt_ok:
        available.append("local Whisper microphone input")
    description = (
        "Optional voice tools: " + ", ".join(available)
        if available else
        "Optional voice tools unavailable; browser microphone STT is independent."
    )
    registry.register_plugin(PluginInfo(
        name="voice_tools_optional",
        description=description,
        permissions_needed=[Permission.CAUTION],
    ))
