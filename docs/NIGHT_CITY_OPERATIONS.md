# NIGHT CITY — Windows operations guide

This guide describes the checked-in configuration and the intended installation order for the local Windows setup.

## Runtime model and agents

The default configuration points to Ollama at `http://localhost:11434/v1` and selects `qwen3:4b`. This is a configuration choice, not proof that Ollama is reachable. The application health endpoint reports configuration separately from live endpoint reachability.

The registry contains up to 11 lightweight agent roles: manager, planner, executor, research, code, file, system, memory, vision, voice and critic. These are personas coordinated by one orchestrator and one configured model, not 11 independent model servers. Their available tools depend on which plugins actually loaded. HYBRID delegation must only target roles with at least one live allowed tool. CRITIC is intended to review each completed answer.

## Recommended Windows installation

1. Install Python 3.11 and Node.js 20 or later.
2. Run `setup.bat` to create the virtual environment, install core backend dependencies and build the web frontend.
3. Run `install-optional.bat` only if you need local microphone, voice, camera, screenshot, OCR or browser integrations. This installs the lightweight local stack; it deliberately excludes cloud TTS and heavy image/3D dependencies.
4. If you need OCR, run `install-tesseract.bat` to install the separate Tesseract executable. The Python wrapper alone is not enough.
5. For the Russian Piper voice, run `install-piper-irina.bat`. It asks before installing and downloads the ONNX voice locally. Read the model's licence notice first: the upstream repository is marked MIT, but the individual Irina model card reports the training dataset licence as unknown.
6. Start the stack with `START_NIGHT_CITY.bat`.
7. Run the diagnostics script from PowerShell:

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

## Vision and image/3D generation

The configured default `qwen3:4b` is a text model. Screenshot capture and OCR tools can work independently, but image Q&A and webcam scene analysis require a multimodal model. The optional `install-qwen3-vl.bat` downloads `qwen3-vl:4b` (about 3.3 GB) and can switch the configured chat model only after creating a backup and asking for confirmation. Ollama 0.12.7 or newer is required. The model uses more memory than `qwen3:4b`; on a 16 GB RAM machine, keep the context modest and test performance before making it the everyday default.

The heavy image/3D generation dependency stack is isolated in `requirements-media.txt` and installed only by the explicit `install-media.bat` script. It may download several additional gigabytes and consume substantial RAM/VRAM. Installing these Python packages alone does not download the FLUX/TRELLIS model weights.

## Local Wan video and Video Studio

Video generation is optional. Install portable ComfyUI inside the workspace with the
Wan 2.1 T2V 1.3B diffusion model, the UMT5 XXL text encoder and the Wan 2.1 VAE
used by NIGHT CITY. ComfyUI 0.47.0 with the built-in nodes is the target for this
workflow. Keep FFmpeg and ffprobe on PATH.

Set `$env:NIGHT_CITY_WAN_COMFY_ROOT = "data/models/comfyui-portable-v0.47.0/ComfyUI_windows_portable"`
in the PowerShell session that launches the NIGHT CITY backend. This registers
`generate_wan_video` only for that backend. NIGHT CITY starts a dedicated
ComfyUI process on loopback for each approved job and ends it after retrieving
the file. Its default port is 8191 and can be changed with
`NIGHT_CITY_WAN_COMFY_PORT`. With local Ollama, NIGHT CITY unloads the
configured chat model before generation. Schedule video work separately from
other GPU jobs on this machine.

Ask the main chat to call `generate_wan_video` with a scene description and
review the tool confirmation. The workflow exports a 17-frame, 256 × 256 MP4
and an editable `video-studio.json` under a unique `data/outputs/video` folder.
Use **Открыть** in Video Studio and select that JSON file, or pass it as the
optional argument to `video_studio.py`. Keep the MP4 at the path recorded in the
project file.

## Safety and data

- Keep `permissions.mode: confirm` unless there is a specific reason to change it.
- Do not commit `.env`, databases, logs, local model weights, voice files, generated media or backups.
- Review confirmation prompts before allowing shell commands, package installation, file mutation or system-level actions.
- Do not assume a registered agent has a working microphone, camera, browser or web-search provider; check its live tool availability.
