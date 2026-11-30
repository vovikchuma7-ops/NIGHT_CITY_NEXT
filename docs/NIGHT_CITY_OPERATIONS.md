# NIGHT CITY — Windows operations guide

This guide describes the checked-in configuration and the intended installation order for the local Windows setup.

## Runtime model and agents

The default configuration points to Ollama at `http://localhost:11434/v1` and selects `qwen3:4b`. This is a configuration choice, not proof that Ollama is reachable. The application health endpoint reports configuration separately from live endpoint reachability.

The registry contains up to 11 lightweight agent roles: manager, planner, executor, research, code, file, system, memory, vision, voice and critic. These are personas coordinated by one orchestrator and one configured model, not 11 independent model servers. Their available tools depend on which plugins actually loaded. HYBRID delegation must only target roles with at least one live allowed tool. CRITIC is intended to review each completed answer.

## Recommended Windows installation

1. Install Python 3.11 and Node.js 20 or later.
2. Run `setup.bat` to create the virtual environment, install core backend dependencies and build the web frontend.
3. Run `install-optional.bat` only if you need local microphone, voice, camera, screenshot, OCR or browser integrations. This installs the lightweight local stack; it deliberately excludes cloud TTS and heavy image/3D dependencies.
4. For the Russian Piper voice, run `install-piper-irina.bat`. It asks before installing and downloads the ONNX voice locally. Read the model's licence notice first: the upstream repository is marked MIT, but the individual Irina model card reports the training dataset licence as unknown.
5. Start the stack with `START_NIGHT_CITY.bat`.
6. Run the read-only diagnostics script from PowerShell:

   ```powershell
   .\scripts\verify_night_city.ps1
   ```

The diagnostics script checks the local Ollama endpoint and configured model, the NIGHT CITY health endpoint, live agent/tool registries, Piper and Whisper packages, voice files, the frontend build and the backend test suite when pytest is installed. It does not install packages or modify project configuration.

## Voice behavior

- Whisper is lazy-loaded on the first transcription to avoid consuming RAM/VRAM during every startup.
- The configured STT language is Russian (`ru`); use `auto` only if multilingual recognition is needed.
- The optional backend microphone tool uses SpeechRecognition + PyAudio for capture, then the shared local faster-whisper model for transcription. It does not send microphone audio to Google's cloud recognizer.
- Piper is local once the engine and voice model are installed.
- Edge TTS and NVIDIA Riva are optional online/cloud providers. They are kept out of the local installer; use `install-cloud-tts.bat` only if you explicitly want those services. Edge TTS sends text to Microsoft's online service.
- The Piper voice model is not committed to Git. It belongs under `data/voices/`, which is local runtime data and excluded from the repository.

## Image and 3D generation

The heavy dependency stack is isolated in `requirements-media.txt` and installed only by the explicit `install-media.bat` script. It may download several gigabytes and consume substantial RAM/VRAM. On a 16 GB RAM machine with HDD storage, keep this optional until the chat, agents, voice and core workflows are stable. Installing these Python packages alone does not download the FLUX/TRELLIS model weights.

## Safety and data

- Keep `permissions.mode: confirm` unless there is a specific reason to change it.
- Do not commit `.env`, databases, logs, local model weights, voice files, generated media or backups.
- Review confirmation prompts before allowing shell commands, package installation, file mutation or system-level actions.
- Do not assume a registered agent has a working microphone, camera, browser or web-search provider; check its live tool availability.
