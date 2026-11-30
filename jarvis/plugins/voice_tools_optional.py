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
        pyttsx3_ok = True
    except ImportError:
        pyttsx3_ok = False

    # The project voice installer provides Piper + the Irina ONNX model.
    # Register speak() from that local stack even when pyttsx3 is absent;
    # the latter remains a fallback for systems without Piper.
    voice_cfg = getattr(registry.cfg, "voice", None)
    piper_model = getattr(voice_cfg, "piper_model", "") if voice_cfg else ""
    provider = str(getattr(voice_cfg, "provider", "auto") or "auto").lower().strip()
    piper_requested = provider == "piper" or (
        provider == "auto" and bool(getattr(voice_cfg, "piper_enabled", False))
    )
    try:
        piper_ok = bool(
            piper_requested
            and piper_model
            and importlib.util.find_spec("piper") is not None
            and registry.cfg.abs_path(piper_model).is_file()
        )
    except (ImportError, AttributeError, OSError, TypeError):
        piper_ok = False

    tts_ok = piper_ok or pyttsx3_ok
    if tts_ok:
        @tool(
            name="speak",
            description=(
                "Speak text aloud using local Piper Irina when installed; "
                "fall back to Windows system TTS when available."
            ),
            permission=Permission.CAUTION,
            parameters={
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"],
            },
            preview=lambda a: f"TTS: {a.get('text','')[:60]}",
        )
        def speak(text: str) -> str:
            if piper_ok and os.name == "nt":
                try:
                    import winsound
                    from ..server.routes import _synthesize_with_piper
                    audio = _synthesize_with_piper(text, registry.cfg)
                    winsound.PlaySound(audio, winsound.SND_MEMORY)
                    return f"spoke {len(text)} chars with Piper Irina"
                except Exception as e:  # noqa: BLE001
                    log.warning("Piper voice playback failed; trying system TTS: %s", e)
            if pyttsx3_ok:
                import pyttsx3
                engine = pyttsx3.init()
                engine.say(text)
                engine.runAndWait()
                return f"spoke {len(text)} chars with system TTS"
            return "local Piper playback is unavailable on this platform; no system TTS fallback is installed"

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
            return "microphones detected:\n" + "\n".join(f"- {m}" for m in mics)

    registry.add_pending("voice_tools_optional")
    available = []
    if piper_ok:
        available.append("local Piper Irina TTS")
    elif pyttsx3_ok:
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
