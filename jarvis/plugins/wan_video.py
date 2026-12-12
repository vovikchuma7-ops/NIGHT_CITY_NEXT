"""Run the local Wan 2.1 workflow on a dedicated ComfyUI instance."""
import asyncio
import json
import os
import re
import socket
import subprocess
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import uuid4

import httpx

from video_studio import probe

from ..core.permissions import Permission
from ..core.task_progress import report
from ..utils.security import workspace_path
from .base import PluginInfo, tool


def _workflow(prompt: str, seed: int, name: str) -> dict:
    def node(kind, **inputs):
        return {"class_type": kind, "inputs": inputs}

    return {
        "1": node("UNETLoader", unet_name="wan2.1_t2v_1.3B_fp16.safetensors", weight_dtype="default"),
        "2": node("CLIPLoader", clip_name="umt5_xxl_fp8_e4m3fn_scaled.safetensors", type="wan", device="default"),
        "3": node("VAELoader", vae_name="wan_2.1_vae.safetensors"),
        "4": node("CLIPTextEncode", clip=["2", 0], text=prompt),
        "5": node("CLIPTextEncode", clip=["2", 0], text="blurry, distorted"),
        "6": node("EmptyHunyuanLatentVideo", width=256, height=256, length=17, batch_size=1),
        "7": node("ModelSamplingSD3", model=["1", 0], shift=8.0),
        "8": node("KSampler", model=["7", 0], positive=["4", 0], negative=["5", 0],
                  latent_image=["6", 0], seed=seed, steps=8, cfg=6.0,
                  sampler_name="uni_pc", scheduler="simple", denoise=1.0),
        "9": node("VAEDecode", samples=["8", 0], vae=["3", 0]),
        "10": node("CreateVideo", images=["9", 0], fps=16.0),
        "11": node("SaveVideo", video=["10", 0], filename_prefix=f"NIGHT_CITY/{name}",
                   format="mp4", codec="h264"),
    }


async def _release_chat_model(client: httpx.AsyncClient, model) -> None:
    endpoint = httpx.URL(model.endpoint)
    if endpoint.host not in {"localhost", "127.0.0.1", "::1"} or endpoint.port != 11434:
        return
    ollama = str(endpoint.copy_with(host="127.0.0.1", path="", query=None))
    response = await client.get(f"{ollama}/api/ps")
    response.raise_for_status()
    active = {entry["name"] for entry in response.json()["models"]}
    if active - {model.model}:
        raise RuntimeError("Unload the other active Ollama models before generating a video.")
    if model.model in active:
        response = await client.post(f"{ollama}/api/generate", json={"model": model.model, "keep_alive": 0})
        response.raise_for_status()


@asynccontextmanager
async def _comfy_worker(client, runtime: Path, base: str, port: int, log_path: Path):
    with socket.socket() as listener:
        try:
            listener.bind(("127.0.0.1", port))
        except OSError as exc:
            raise RuntimeError(f"Port {port} is unavailable. Choose an unused Wan worker port.") from exc
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("xb") as log:
        process = await asyncio.create_subprocess_exec(
            str(runtime / "python_embeded" / "python.exe"), "-s", "ComfyUI/main.py",
            "--windows-standalone-build", "--listen", "127.0.0.1", "--port", str(port),
            "--disable-auto-launch", "--disable-all-custom-nodes", "--disable-dynamic-vram",
            "--disable-async-offload", "--disable-pinned-memory",
            cwd=runtime, stdout=log, stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    try:
        startup = asyncio.timeout(600)
        async with startup:
            while True:
                if process.returncode is not None:
                    raise RuntimeError(f"ComfyUI exited during startup. See {log_path}")
                try:
                    response = await client.get(f"{base}/system_stats", timeout=2)
                    response.raise_for_status()
                    break
                except (httpx.ConnectError, httpx.TimeoutException):
                    await asyncio.sleep(1)
        yield
    except TimeoutError as exc:
        if startup.expired():
            raise RuntimeError(f"ComfyUI startup exceeded 10 minutes. See {log_path}") from exc
        raise
    finally:
        if process.returncode is None:
            try:
                process.terminate()
            except ProcessLookupError:
                pass
            await process.wait()


def register(registry):
    runtime_path = os.getenv("NIGHT_CITY_WAN_COMFY_ROOT", "")
    if not runtime_path:
        return
    port = os.getenv("NIGHT_CITY_WAN_COMFY_PORT", "8191")
    if not port.isdecimal() or not 1 <= int(port) <= 65535:
        raise ValueError("NIGHT_CITY_WAN_COMFY_PORT must be an unused local port")
    port = int(port)
    base = f"http://127.0.0.1:{port}"
    root = Path(registry.cfg.project_root)
    # The runtime is configured by the desktop owner, never by tool arguments.
    runtime = Path(runtime_path)
    if not runtime.is_absolute():
        runtime = workspace_path(runtime, root)
    lock = asyncio.Lock()

    @tool(name="generate_wan_video", description="Generate one short MP4 from a text prompt using local "
          "Wan in ComfyUI and save a Video Studio project. Run once and report the returned paths.",
          parameters={"type": "object", "properties": {
              "prompt": {"type": "string"}, "seed": {"type": "integer", "minimum": 0}},
              "required": ["prompt"]}, permission=Permission.CAUTION)
    async def generate_wan_video(prompt: str, seed: int = 7393) -> str:
        if not isinstance(prompt, str) or not 1 <= len(prompt.strip()) <= 1500:
            raise ValueError("Enter a video prompt between 1 and 1500 characters")
        if type(seed) is not int or not 0 <= seed < 2**63:
            raise ValueError("Invalid video seed")

        async with lock, httpx.AsyncClient(timeout=30, trust_env=False) as client:
            if not (runtime / "python_embeded" / "python.exe").is_file():
                raise RuntimeError(f"Portable ComfyUI Python was not found in {runtime}.")
            await _release_chat_model(client, registry.cfg.model)
            name = uuid4().hex
            log_path = workspace_path(f"data/logs/wan/{name}.log", root)
            report("ComfyUI: starting the dedicated Wan worker")
            async with _comfy_worker(client, runtime, base, port, log_path):
                response = await client.post(f"{base}/prompt", json={"prompt": _workflow(prompt.strip(), seed, name)})
                if response.is_error:
                    raise RuntimeError(f"ComfyUI rejected the Wan workflow: {response.text[:1000]}")
                job = response.json()["prompt_id"]
                if not re.fullmatch(r"[0-9a-fA-F-]{36}", job):
                    raise RuntimeError("Invalid ComfyUI job identifier.")
                report(f"ComfyUI: Wan started ({job})")
                try:
                    async with asyncio.timeout(900):
                        while True:
                            history = await client.get(f"{base}/history/{job}")
                            history.raise_for_status()
                            record = history.json().get(job)
                            if record:
                                break
                            await asyncio.sleep(3)
                except TimeoutError as exc:
                    raise RuntimeError(f"ComfyUI job {job} exceeded 15 minutes. See {log_path}") from exc
                if record["status"]["status_str"] != "success":
                    raise RuntimeError(f"ComfyUI job {job} failed: {str(record['status'])[:1000]}")
                files = record["outputs"]["11"]["images"]
                if len(files) != 1:
                    raise RuntimeError("ComfyUI did not return exactly one Wan artifact.")
                file = files[0]
                if (file["subfolder"] != "NIGHT_CITY" or file["type"] != "output"
                        or not re.fullmatch(rf"{name}_\d+_\.mp4", file["filename"])):
                    raise RuntimeError("ComfyUI returned an unexpected Wan artifact.")
                response = await client.get(f"{base}/view", params=file)
                response.raise_for_status()
                if not 0 < len(response.content) <= 16 * 1024 * 1024:
                    raise RuntimeError("Unexpected size for the generated short MP4.")
            output = workspace_path(f"data/outputs/video/{name}", root)
            output.mkdir(parents=True)
            video = output / "wan.mp4"
            video.write_bytes(response.content)
            seconds, tracks = await asyncio.to_thread(probe, video)
            if "video" not in tracks or seconds <= 0:
                raise RuntimeError("The downloaded file has no readable video track.")
            project = output / "video-studio.json"
            project.write_text(json.dumps({"version": 1, "clips": [
                {"file": str(video), "start": 0, "end": seconds},
            ]}, ensure_ascii=False, indent=2), encoding="utf-8")
            report("ComfyUI: MP4 and Video Studio project saved")
            return json.dumps({"file": str(video), "project": str(project), "seconds": seconds,
                               "bytes": len(response.content), "comfy_job": job, "log": str(log_path)},
                              ensure_ascii=False)

    registry.add_pending("wan_video")
    registry.register_plugin(PluginInfo(name="wan_video", description="Local Wan video generation",
                                        permissions_needed=[Permission.CAUTION]))
