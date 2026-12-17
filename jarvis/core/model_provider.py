"""Lifecycle of local inference engines. Never adopt an existing model or server."""
from __future__ import annotations

import asyncio
import logging
import os
import secrets
import socket
import subprocess
import time
from pathlib import Path
from typing import Protocol

import httpx
import psutil

from ..config import Config, LocalProfile

OLLAMA = "http://127.0.0.1:11434"
HIDDEN = getattr(subprocess, "CREATE_NO_WINDOW", 0)


class ModelProvider(Protocol):
    endpoint: str
    headers: dict[str, str]

    async def start(self, profile: LocalProfile) -> None: ...
    async def ready(self, profile: LocalProfile) -> bool: ...
    async def stop(self) -> None: ...


def available_mib() -> tuple[int, int]:
    output = subprocess.check_output(
        ["nvidia-smi", "-i", "0", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        creationflags=HIDDEN, timeout=6, text=True,
    )
    return psutil.virtual_memory().available // 2**20, int(output.strip())


async def ollama_models() -> list[dict]:
    async with httpx.AsyncClient(trust_env=False, timeout=4) as client:
        for attempt in range(3):
            try:
                r = await client.get(OLLAMA + "/api/ps")
                return r.raise_for_status().json()["models"]
            except httpx.ConnectError:
                return []
            except httpx.TimeoutException:
                if attempt == 2:
                    raise
                await asyncio.sleep(.5)


class OllamaProvider:
    endpoint = OLLAMA + "/v1"

    def __init__(self):
        self.owned = None
        self.headers = {}

    async def ready(self, profile):
        models = await ollama_models()
        return (len(models) == 1 and models[0]["name"] == self.owned == profile.name
                and models[0].get("context_length") == profile.context)

    async def start(self, profile):
        if self.owned or await ollama_models():
            raise RuntimeError("Ollama is busy")
        async with httpx.AsyncClient(trust_env=False, timeout=240) as client:
            tags = (await client.get(OLLAMA + "/api/tags")).raise_for_status().json()
            if not any(m["name"] == profile.name and not m.get("remote_model")
                       for m in tags["models"]):
                raise RuntimeError("Local Ollama model not installed")
            info = (await client.post(OLLAMA + "/api/show", json={"model": profile.name}))
            if info.raise_for_status().json().get("remote_model"):
                raise RuntimeError("Cloud models are disabled")
            self.owned = profile.name
            r = await client.post(OLLAMA + "/api/generate", json={
                "model": profile.name, "stream": False, "keep_alive": "5m",
                "options": {"num_ctx": profile.context},
            })
            r.raise_for_status()
            if not await self.ready(profile):
                raise RuntimeError("Ollama did not confirm requested context")

    async def stop(self):
        if not self.owned:
            return
        async with httpx.AsyncClient(trust_env=False, timeout=60) as client:
            if any(m["name"] == self.owned for m in await ollama_models()):
                r = await client.post(OLLAMA + "/api/generate", json={
                    "model": self.owned, "stream": False, "keep_alive": 0,
                })
                r.raise_for_status()
            for _ in range(60):
                if not any(m["name"] == self.owned for m in await ollama_models()):
                    self.owned = None
                    return
                await asyncio.sleep(.5)
            raise RuntimeError("Ollama unload timed out")


class LlamaCppProvider:
    def __init__(self, cfg: Config, log: Path | None = None):
        self.cfg = cfg
        self.port = cfg.routing.port
        self.endpoint = f"http://127.0.0.1:{self.port}/v1"
        self.process = None
        self._watcher: asyncio.Task | None = None
        self.blocked_reason: str | None = None
        self.headers = {}
        self.log = log or cfg.abs_path("data/logs/llama-server.log")

    def _check_reserve(self):
        if self.blocked_reason:
            raise RuntimeError(self.blocked_reason)
        free = psutil.virtual_memory().available // 2**20
        if free < self.cfg.routing.reserve_ram_mib:
            self.blocked_reason = (
                f"llama.cpp stopped with {free} MiB RAM free. "
                "Free memory and restart NIGHT CITY before retrying."
            )
            raise RuntimeError(self.blocked_reason)

    async def _watch_ram(self, child):
        while self.process is child and child.poll() is None:
            try:
                self._check_reserve()
            except RuntimeError as exc:
                logging.getLogger(__name__).error("%s", exc)
                if child.poll() is None:
                    child.terminate()
                return
            await asyncio.sleep(.5)

    async def ready(self, profile):
        if self.blocked_reason:
            raise RuntimeError(self.blocked_reason)
        if self.process is None or self.process.poll() is not None:
            return False
        async with httpx.AsyncClient(timeout=3, trust_env=False) as client:
            try:
                r = await client.get(self.endpoint + "/models", headers=self.headers)
                if not r.is_success or not any(m["id"] == profile.name for m in r.json()["data"]):
                    return False
            except (httpx.ConnectError, httpx.TimeoutException, httpx.ReadError):
                return False
        if await ollama_models():
            raise RuntimeError("Another model is active in Ollama")
        return True

    async def start(self, profile):
        self._check_reserve()
        if self.process or await ollama_models():
            raise RuntimeError("Local inference engine is busy")
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", self.port))
        exe = self.cfg.abs_path(self.cfg.routing.server).resolve(strict=True)
        if exe.name.lower() not in ("llama-server.exe", "llama-server"):
            raise ValueError("Expected llama-server executable")
        model = self.cfg.abs_path(profile.gguf).resolve(strict=True)
        args = [str(exe), "-m", str(model), "--alias", profile.name,
                "--host", "127.0.0.1", "--port", str(self.port),
                "-c", str(profile.context), "-np", "1", "-ngl", "all",
                "--jinja", "--reasoning", "off", "--no-webui", "--offline",
                "--cors-origins", "localhost", "--reasoning-budget", "0",
                "--cache-ram", "0", "--ctx-checkpoints", "2"]
        if model.stat().st_size > 4 * 2**30:
            args.extend(["--load-mode", "none"])
        if profile.template:
            args.extend(["--chat-template-file", str(self.cfg.abs_path(profile.template).resolve(strict=True))])
        if profile.vision:
            if not profile.projector:
                raise ValueError("Missing vision projector")
            args.extend(["--mmproj", str(self.cfg.abs_path(profile.projector).resolve(strict=True))])
        self.log.parent.mkdir(parents=True, exist_ok=True)
        token = secrets.token_urlsafe(32)
        self.headers = {"Authorization": "Bearer " + token}
        env = {k: v for k, v in os.environ.items() if not k.startswith("LLAMA_")}
        env["LLAMA_API_KEY"] = token
        with self.log.open("ab") as f:
            self.process = subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=f,
                                            stderr=f, creationflags=HIDDEN, env=env)
        self._watcher = asyncio.create_task(self._watch_ram(self.process))
        deadline = time.monotonic() + 480
        while time.monotonic() < deadline:
            if self.blocked_reason:
                raise RuntimeError(self.blocked_reason)
            if self.process.poll() is not None:
                raise RuntimeError(f"llama-server exited ({self.process.returncode}), see {self.log}")
            if await self.ready(profile):
                return
            await asyncio.sleep(.5)
        raise TimeoutError("llama-server startup timed out")

    async def stop(self):
        if self._watcher:
            self._watcher.cancel()
            await asyncio.gather(self._watcher, return_exceptions=True)
            self._watcher = None
        child = self.process
        if child and child.poll() is None:
            child.terminate()
            await asyncio.to_thread(child.wait, timeout=20)
        self.process = None
