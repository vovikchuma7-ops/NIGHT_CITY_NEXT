"""Opt-in, single-resident local routing for the same brain used by chat and agents."""
from __future__ import annotations

import asyncio
import json
import logging

from ..config import Config, LocalProfile
from .brain import BrainReply, LLMBrain, _normalise_messages
from .model_provider import LlamaCppProvider, ModelProvider, OllamaProvider, available_mib

log = logging.getLogger(__name__)


REVIEW_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "properties": {
        "evidence": {"type": "string", "minLength": 1, "maxLength": 480},
        "verdict": {"type": "string", "enum": ["NEEDS_WORK", "PASS"]},
    },
    "required": ["evidence", "verdict"],
}


async def structured_review(brain, messages):
    prompt = [dict(m) for m in messages]
    prompt[0]["content"] += (
        " For this response use JSON instead of a verdict line. In evidence, briefly "
        "state what you verified or which specific claim is unproven (max 480 characters). "
        "Use verdict NEEDS_WORK for an unsupported claim or an unmet requirement, "
        "PASS only when all requested checks are supported. No other output."
    )
    reply = await brain._chat_openai_compatible(prompt, [], response_schema=REVIEW_SCHEMA)
    if reply.error or reply.tool_calls or reply.finish_reason != "stop":
        return BrainReply("", error="Incomplete structured CRITIC review")
    try:
        obj = json.loads(reply.text)
    except (ValueError, TypeError):
        obj = None
    if (not isinstance(obj, dict) or set(obj) != {"verdict", "evidence"}
            or obj["verdict"] not in ("PASS", "NEEDS_WORK")
            or not isinstance(obj["evidence"], str) or not obj["evidence"].strip()
            or len(obj["evidence"]) > 480):
        return BrainReply("", error="Invalid structured CRITIC review")
    return BrainReply(f"VERDICT: {obj['verdict']}\n{obj['evidence']}", raw=reply.raw, finish_reason="stop")


def plan_schema(roles):
    task = {
        "type": "object", "additionalProperties": False,
        "properties": {
            "agent": {"type": "string", "enum": list(roles)},
            "task": {"type": "string", "minLength": 1, "maxLength": 1600},
            "depends_on": {"type": "array", "items": {"type": "integer", "minimum": 0}},
        },
        "required": ["agent", "task", "depends_on"],
    }
    return {"type": "object", "additionalProperties": False, "required": ["tasks"],
            "properties": {"tasks": {"type": "array", "maxItems": 4, "items": task}}}


class ModelRouter(LLMBrain):
    def __init__(self, cfg: Config, *, providers: dict[str, ModelProvider] | None = None,
                 memory_probe=available_mib, brain_factory=LLMBrain):
        if not cfg.routing.profiles:
            raise ValueError("Routing requires local profiles")
        super().__init__(cfg, trust_env=False)
        self.providers = providers or {"ollama": OllamaProvider(), "llama.cpp": LlamaCppProvider(cfg)}
        self._memory = memory_probe
        self._factory = brain_factory
        self._lock = asyncio.Lock()
        self._current: LocalProfile | None = None
        self._provider: ModelProvider | None = None
        self._brain = None
        self._closed = False

    @property
    def supports_vision(self):
        return any(p.vision and (not p.gguf or p.projector) for p in self.cfg.routing.profiles)

    def routing_status(self):
        profile = self._current
        return {
            "active": profile.name if profile else None,
            "context": profile.context if profile else None,
            "engine": ("llama.cpp" if profile.gguf else "ollama") if profile else None,
            "endpoint": self._provider.endpoint if profile else None,
            "profiles": [p.name for p in self.cfg.routing.profiles],
        }

    async def _release(self):
        if self._brain:
            await self._brain.aclose()
            self._brain = None
        if self._provider:
            # Keep ownership on failure. A subsequent call must retry stop before loading.
            self._current = None
            await self._provider.stop()
            self._provider = None

    async def _select(self, role, tools, vision):
        candidates = [p for p in self.cfg.routing.profiles
                      if (not tools or p.tools) and (not vision or p.vision)
                      and (not p.gguf or not p.vision or p.projector)]
        preferred = "vision" if vision else role.lower()
        ordered = [p for p in candidates if preferred in p.roles]
        ordered += [p for p in candidates if "chat" in p.roles and p not in ordered]
        if not ordered:
            raise RuntimeError(f"No local profile supports {preferred} (tools={tools})")
        if self._current == ordered[0] and await self._provider.ready(self._current):
            return self._brain
        await self._release()
        ram, vram = await asyncio.to_thread(self._memory)
        for p in ordered:
            if ram < p.ram_mib or vram < p.vram_mib:
                continue
            engine = "llama.cpp" if p.gguf else "ollama"
            self._provider = self.providers[engine]
            if not await self._provider.ready(p):
                await self._provider.start(p)
            model = self.mc.model_copy(update=dict(
                endpoint=self._provider.endpoint, model=p.name, provider="openai_compatible",
                api_key_env="", reasoning_effort=None, disable_thinking=True,
                max_tokens=min(self.mc.max_tokens, p.context // 2),
            ))
            self._brain = self._factory(self.cfg.model_copy(update={"model": model}), trust_env=False)
            self._brain._client.headers.update(self._provider.headers)
            self._current = p
            log.info("Local route role=%s engine=%s model=%s context=%d free_mib=%d/%d",
                     preferred, engine, p.name, p.context, ram, vram)
            return self._brain
        raise RuntimeError(f"Insufficient memory for {preferred}: RAM {ram}, VRAM {vram} MiB free")

    async def _request(self, role, messages, schemas, *, stream=False, on_delta=None, roles=None):
        vision = any(isinstance(part, dict) and part.get("type") == "image_url"
                     for msg in _normalise_messages(messages) if isinstance(msg.get("content"), list)
                     for part in msg["content"])
        async with self._lock:
            if self._closed:
                return BrainReply("", error="Model router is closed")
            try:
                brain = await self._select(role, bool(schemas), vision)
                if stream:
                    reply = await brain.chat_stream(messages, schemas, on_delta)
                elif role == "manager" and roles and self._current.gguf:
                    reply = await brain._chat_openai_compatible(messages, [], response_schema=plan_schema(roles))
                elif role == "critic" and self._current.gguf and not schemas:
                    reply = await structured_review(brain, messages)
                else:
                    reply = await brain.chat(messages, schemas)
                if reply.error:
                    await self._release()
                return reply
            except asyncio.CancelledError:
                await self._release()
                raise
            except Exception as exc:
                log.exception("Local inference failed")
                try:
                    await self._release()
                except Exception:
                    log.exception("Local model unload failed")
                return BrainReply("", error=f"Local inference failed: {exc}")

    async def chat_for(self, role, messages, tool_schemas=None, *, roles=None):
        return await self._request(role, messages, tool_schemas, roles=roles)

    async def chat(self, messages, tool_schemas=None):
        return await self.chat_for("chat", messages, tool_schemas)

    async def chat_stream(self, messages, tool_schemas=None, on_delta=None):
        return await self._request("chat", messages, tool_schemas, stream=True, on_delta=on_delta)

    async def aclose(self):
        async with self._lock:
            self._closed = True
            try:
                await self._release()
            finally:
                await super().aclose()
