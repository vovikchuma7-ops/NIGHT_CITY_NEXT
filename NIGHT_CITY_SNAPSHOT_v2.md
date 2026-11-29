# Night City — targeted snapshot


## jarvis\core\orchestrator.py

```
"""Orchestrator: drives the chat <-> tool loop.

Owns the LLM brain, plugin registry, permission manager, conversation history,
and the event stream consumed by the UI.
"""
from __future__ import annotations

import asyncio
import logging
import re
import time
from typing import Any, AsyncIterator, TYPE_CHECKING

import json

if TYPE_CHECKING:
    from .semantic_memory import SemanticMemory

from ..agents.base import Agent
from ..agents.critic import CriticAgent
from ..config import Config
from ..plugins.base import Tool
from ..plugins.registry import PluginRegistry
from .brain import BrainReply, LLMBrain, ToolCall
from .events import Event, EventKind
from .task_progress import set_reporter
from .hooks import HookRegistry
from .intent_router import IntentMatch, classify as classify_intent, classify_multi
from .logger import ActionLog
from .memory import Memory
from .permissions import (
    Decision,
    Permission,
    PermissionManager,
    PermissionRequest,
)
from .responses import core_reply
from .style import clean_assistant_text, is_malformed_reply

MEDIA_PREFIX = "__JARVIS_MEDIA__"

log = logging.getLogger("jarvis.orchestrator")

MAX_TOOL_HOPS = 10

# Phrases that indicate the model is *promising* an action without doing it.
# When matched in a text-only assistant reply (no tool calls in the same hop),
# the orchestrator injects one nudge to force follow-through.
PROMISE_RE = re.compile(
    r"\b(?:"
    r"i(?:'|\s*a)?ll\s+(?:try|run|attempt|check|look|do|fix|see|verify|analyze|search|launch|open|test|investigate|diagnose|capture|find|pull|grab|create|build|write|generate|fetch)|"
    r"let\s+me\s+(?:try|run|check|look|verify|see|analyze|search|investigate|diagnose|capture|fetch|test)|"
    r"standing\s+by|one\s+moment|attempting\s+(?:to|another)|"
    r"i'?m\s+(?:going\s+to|about\s+to)|"
    r"shall\s+i\s+(?:try|run|attempt|check|do|fix|see|verify|analyze|search|test)|"
    r"i\s+will\s+now|i'?ll\s+now|running\s+diagnostic"
    r")\b",
    re.IGNORECASE,
)
PROMISE_FOLLOWUP_LIMIT = 1   # at most one auto-nudge per user turn


# Tools whose work is too expensive to throw away when a new chat arrives.
# The WS layer holds new chats until these finish instead of cancelling.
UNINTERRUPTIBLE_TOOLS = frozenset({
    "image_generate",
    "image_to_3d",
    "text_to_3d",
})


class Orchestrator:
    def __init__(
        self,
        cfg: Config,
        brain: LLMBrain,
        registry: PluginRegistry,
        memory: Memory,
        permissions: PermissionManager,
        actions: ActionLog,
        hooks: HookRegistry | None = None,
        semantic: "SemanticMemory | None" = None,
        agents=None,
    ):
        self.cfg = cfg
        self.brain = brain
        self.registry = registry
        self.memory = memory
        self.permissions = permissions
        self.actions = actions
        self.hooks = hooks or HookRegistry()
        self.semantic = semantic
        # Registry of enabled agent personas. The manager uses this registry
        # to delegate only to roles that are actually available at runtime.
        self.agents = agents
        # Long-term memories recalled for the current user turn. Rebuilt each
        # turn and injected into the system prompt by _system_prompt().
        self._recalled: list[dict] = []
        # Rolling summary of compacted older turns (long-session memory).
        self._running_summary: str = ""
        # Plan for the current complex task (autonomous planning). Set per
        # turn, injected into the system prompt to anchor multi-step execution.
        self._current_plan: str = ""
        self._history: list[dict] = []
        self._active_agent: Agent | None = None
        # CRITIC is a mandatory final review role. It uses the same configured
        # model sequentially (no extra model load) and receives no tools.
        self._critic_agent = CriticAgent()
        # Name of the tool currently running, or None when idle. Used by the
        # WS layer to decide whether a new chat message should cancel the
        # in-flight task. Heavy tools (image_generate, image_to_3d,
        # text_to_3d) protect their work via UNINTERRUPTIBLE_TOOLS below.
        self.busy_tool: str | None = None

        # Default emit-hook: lift tool results carrying a __JARVIS_MEDIA__
        # JSON payload into a proper MEDIA event. This is what makes
        # web_search / image_search / video_search render inline.
        self.hooks.add_emit(self._media_emit_hook)

    async def _media_emit_hook(self, tool: str, args: dict, ok: bool, result):
        if not ok or not isinstance(result, str) or not result.startswith(MEDIA_PREFIX):
            return []
        try:
            payload = json.loads(result[len(MEDIA_PREFIX):])
        except Exception:
            return []
        payload["tool"] = tool
        payload["args"] = args
        return [Event(EventKind.MEDIA, text=payload.get("summary", ""), payload=payload)]

    # ------------------------------------------------------------------
    def _system_prompt(self) -> str:
        persona = self.cfg.A.persona.strip()
        runtime = (
            "Runtime context: "
            f"provider={self.cfg.model.provider}; "
            f"model={self.cfg.model.model}; "
            f"image_model={getattr(getattr(self.cfg, 'image_model', None), 'selected', 'flux2-klein')}; "
            f"tools={len(self.registry.all_tools())}; "
            f"permission_mode={self.cfg.permissions.mode}."
        )
        persona = "\n\n".join([persona, runtime])
        if self._active_agent and self._active_agent.system_prompt:
            persona = "\n\n".join(
                [
                    persona,
                    f"Current operating mode: {self._active_agent.name}.",
                    self._active_agent.system_prompt.strip(),
                ]
            )
        if self._running_summary:
            persona = "\n\n".join([
                persona,
                "Summary of earlier conversation (older turns were compacted "
                "to save context):\n" + self._running_summary,
            ])
        if self._current_plan:
            persona = "\n\n".join([
                persona,
                "Your plan for the current task (execute it step by step, "
                "calling the named tools; adapt if a step proves wrong):\n"
                + self._current_plan,
            ])
        mem_block = self._recalled_block()
        if mem_block:
            persona = "\n\n".join([persona, mem_block])
        tools_doc = self._tool_documentation()
        return self.brain.build_system_prompt(persona, tools_doc)

    def _tool_allowed(self, tool_name: str) -> bool:
        """Apply the active specialist's allowlist at the execution boundary."""
        return self._active_agent is None or self._active_agent.applies_to(tool_name)

    def _tool_schemas(self) -> list[dict]:
        return [
            {"name": t.name, "description": t.description, "parameters": t.parameters}
            for t in self.registry.all_tools()
            if self._tool_allowed(t.name)
        ]

    def _tool_documentation(self) -> str:
        lines: list[str] = []
        for tool in self.registry.all_tools():
            if not self._tool_allowed(tool.name):
                continue
            params = tool.parameters.get("properties", {}) or {}
            signature = ", ".join(params.keys())
            lines.append(f"- {tool.name}({signature}): {tool.description}")
        return "\n".join(lines)

    def _recalled_block(self) -> str:
        """Render recalled long-term memories as a system-prompt section."""
        if not self._recalled:
            return ""
        lines = [
            "Relevant long-term memory (recalled for this turn — trust the "
            "live conversation if anything here conflicts):",
        ]
        for m in self._recalled:
            kind = m.get("kind", "fact")
            lines.append(f"- [{kind}] {m.get('text', '').strip()}")
        return "\n".join(lines)

    def _ultimate_on(self, feature: str) -> bool:
        u = getattr(self.cfg, "ultimate", None)
        if u is None or not u.enabled or self.semantic is None:
            return False
        return bool(getattr(u, feature, False))

    async def _recall_for(self, user_text: str) -> list[dict]:
        if not self._ultimate_on("semantic_memory"):
            return []
        try:
            return await self.semantic.recall(user_text)
        except Exception:  # noqa: BLE001
            log.exception("semantic recall failed")
            return []

    async def _maybe_compact_history(self) -> int:
        """Fold older turns into a rolling summary once history grows past the
        configured trigger. Keeps recent turns verbatim. Returns the number of
        messages folded (0 if no compaction happened). Best-effort + gated."""
        u = getattr(self.cfg, "ultimate", None)
        if u is None or not u.enabled or not u.context_compaction:
            return 0
        trigger = max(8, u.compaction_trigger_messages)
        keep = max(4, u.compaction_keep_recent)
        if len(self._history) <= trigger:
            return 0

        # Find a clean exchange boundary at/above the keep window: a real user
        # turn (not a tool result / internal nudge). Cutting there avoids
        # orphaning a tool-result whose tool_call lived in the folded head.
        cut: int | None = None
        for i in range(len(self._history) - keep, 0, -1):
            m = self._history[i]
            content = m.get("content", "")
            if (
                m.get("role") == "user"
                and "tool_call_id" not in m
                and not (isinstance(content, str) and content.startswith("<tool_result"))
                and not (isinstance(content, str) and content.startswith("(internal protocol"))
            ):
                cut = i
                break
        if cut is None or cut < 6:
            return 0

        head = self._history[:cut]
        try:
            summary = await self._summarize(head)
        except Exception:  # noqa: BLE001
            log.exception("history compaction failed")
            return 0
        if not summary:
            return 0

        self._running_summary = summary
        self._history = self._history[cut:]
        log.info(
            "compacted %d msgs into running summary (%d chars); %d kept verbatim",
            len(head), len(summary), len(self._history),
        )
        return len(head)

    async def _summarize(self, msgs: list[dict]) -> str:
        excerpt = _serialize_history(msgs)
        prior = (
            f"Existing notes:\n{self._running_summary}\n\n" if self._running_summary else ""
        )
        prompt = [
            {
                "role": "system",
                "content": (
                    "You compress conversation logs into durable notes. Output "
                    "4-8 terse bullet points capturing: decisions made, facts and "
                    "preferences learned about the user, tasks completed, and open "
                    "threads still in progress. No preamble, no fluff — bullets only."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"{prior}New excerpt to fold in:\n{excerpt}\n\n"
                    "Return the updated consolidated notes."
                ),
            },
        ]
        reply = await self.brain.chat(prompt)
        return clean_assistant_text(reply.text)

    async def _maybe_plan(self, user_text: str) -> str:
        """For a sufficiently complex request, draft a short execution plan
        before touching tools. Returns the plan text (anchored into the system
        prompt for this turn) or "" when planning is off / the task is trivial.
        Best-effort: any failure returns "" and execution proceeds unplanned."""
        u = getattr(self.cfg, "ultimate", None)
        if u is None or not u.enabled or not u.autonomous_planning:
            return ""
        if len((user_text or "").strip()) < max(20, u.plan_min_chars):
            return ""
        prompt = [
            {
                "role": "system",
                "content": (
                    "You are the planning stage of an autonomous assistant that "
                    "has tools. Draft a SHORT plan for the user's request: 2-6 "
                    "numbered steps, each naming the tool to use (if any) and the "
                    "concrete input. No preamble, no final answer — steps only. "
                    "If the request is trivial and needs no tools, reply exactly "
                    "NONE."
                ),
            },
            {"role": "user", "content": user_text.strip()},
        ]
        try:
            reply = await self.brain.chat(prompt)
        except Exception:  # noqa: BLE001
            log.exception("planning failed")
            return ""
        plan = clean_assistant_text(reply.text).strip()
        if not plan or plan.upper().startswith("NONE") or len(plan) < 12:
            return ""
        return plan

    async def _reflect(self, user_text: str, final_text: str) -> str | None:
        """After a planned task finishes, verify completion ONCE. Returns a
        one-line next-action string if work remains, else None. Best-effort."""
        if not self._current_plan:
            return None
        prompt = [
            {
                "role": "system",
                "content": (
                    "You verify whether an assistant fully completed a task. "
                    "Given the user's request, the plan, and the assistant's "
                    "final answer, decide if every step was genuinely carried "
                    "out. If complete, reply exactly DONE. If not, reply with a "
                    "SINGLE sentence naming the one concrete next tool action "
                    "needed. No other output."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"User request:\n{user_text.strip()}\n\n"
                    f"Plan:\n{self._current_plan}\n\n"
                    f"Final answer given:\n{final_text.strip()}"
                ),
            },
        ]
        try:
            reply = await self.brain.chat(prompt)
        except Exception:  # noqa: BLE001
            log.exception("reflection failed")
            return None
        verdict = clean_assistant_text(reply.text).strip()
        if not verdict or verdict.upper().startswith("DONE"):
            return None
        return verdict[:300]

    async def _suggest(self, user_text: str, final_text: str) -> list[str]:
        """Propose 2-3 short next-step follow-ups the user might want next.
        Returns [] when suggestions are off, the reply is trivial, or on any
        failure. Surfaced as clickable chips by the UI."""
        u = getattr(self.cfg, "ultimate", None)
        if u is None or not u.enabled or not u.proactive_suggestions:
            return []
        if len((final_text or "").strip()) < 40:
            return []
        prompt = [
            {
                "role": "system",
                "content": (
                    "You propose what the user might want to do NEXT, given the "
                    "exchange. Output 2-3 suggestions, one per line, each a short "
                    "imperative the user could click to send (max 7 words, no "
                    "numbering, no punctuation at the end). They must be natural "
                    "follow-ups, not restatements. If nothing useful, output NONE."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"User asked:\n{user_text.strip()}\n\n"
                    f"You answered:\n{final_text.strip()}\n\n"
                    "Suggested next steps:"
                ),
            },
        ]
        try:
            reply = await self.brain.chat(prompt)
        except Exception:  # noqa: BLE001
            log.exception("suggestion generation failed")
            return []
        raw = clean_assistant_text(reply.text).strip()
        if not raw or raw.upper().startswith("NONE"):
            return []
        out: list[str] = []
        for line in raw.splitlines():
            s = re.sub(r"^(?:\d+[.)]\s*|[-*•]\s*)", "", line.strip()).strip(" .\t\"'")
            if 2 < len(s) <= 60:
                out.append(s)
        return out[:3]

    async def _auto_remember(self, user_text: str) -> None:
        if not self._ultimate_on("semantic_memory") or not self.cfg.ultimate.auto_remember:
            return
        fact = _extract_durable_fact(user_text)
        if fact is None:
            return
        kind, text = fact
        try:
            wrote = await self.semantic.remember(text, kind=kind, meta={"source": "auto"})
            if wrote:
                log.info("auto-remembered [%s] %s", kind, text[:80])
        except Exception:  # noqa: BLE001
            log.exception("auto-remember failed")

    async def _critic_review(
        self, user_text: str, final_text: str, audit_context: dict[str, Any] | None = None
    ) -> str:
        """Review answer and execution evidence; CRITIC is strictly tool-free."""
        if not final_text.strip():
            return "unavailable: empty answer"
        context = audit_context or {}
        messages = [
            {"role": "system", "content": self._critic_agent.system_prompt + "\n\n"
             "You are an independent reviewer, not an executor. You have no tools. "
             "Review the answer against the request and supplied execution evidence. "
             "Never infer tool execution from an agent's prose. "
             "Return first line exactly VERDICT: PASS or VERDICT: NEEDS_WORK, "
             "then at most three concise evidence-based findings."},
            {"role": "user", "content": (
                "USER REQUEST:\n" + user_text[:6000] + "\n\n"
                "COMPLETED ANSWER:\n" + final_text[:8000] + "\n\n"
                "EXECUTION AUDIT (may be empty for ordinary chat):\n"
                + _to_str(context)[:12000]
            )},
        ]
        try:
            reply = await self.brain.chat(messages, tool_schemas=[])
            review = (reply.text or "").strip()
            if reply.tool_calls:
                log.warning("CRITIC attempted tool calls; ignored (review is tool-free)")
            if not review:
                return "unavailable: CRITIC returned an empty review"
            return review[:2400]
        except Exception as exc:  # noqa: BLE001
            log.exception("CRITIC review failed")
            return f"unavailable: {type(exc).__name__}: {exc}"

    async def _emit_critic_review(
        self, user_text: str, final_text: str, audit_context: dict[str, Any] | None = None
    ) -> Event:
        review = await self._critic_review(user_text, final_text, audit_context)
        first_line = review.splitlines()[0].strip().upper() if review else ""
        if review.lower().startswith("unavailable:"):
            status = "unavailable"
        elif re.fullmatch(r"VERDICT:\s*NEEDS_WORK\b.*", first_line):
            status = "needs_work"
        elif re.fullmatch(r"VERDICT:\s*PASS\b.*", first_line):
            status = "pass"
        else:
            status = "unclear"
        # Deterministic gate: model verdict cannot override execution statuses.
        tasks = (audit_context or {}).get("tasks", [])
        if tasks and any(t.get("status") != "COMPLETED" for t in tasks):
            status = "needs_work"
            review = "VERDICT: NEEDS_WORK\nDeterministic gate: at least one delegated task is not COMPLETED.\n" + review[:1800]
        return Event(
            EventKind.INFO,
            text=f"CRITIC ({status}): {review}",
            payload={"agent": "critic", "status": status, "review": review},
        )

    # ------------------------------------------------------------------
    def _should_use_hybrid(self, user_text: str) -> bool:
        """Detect clearly multi-step requests in English and Russian."""
        if self.agents is None or self._active_agent is not None:
            return False
        text = (user_text or "").strip()
        if len(text) < 45:
            return False
        cues = re.findall(
            r"\b(?:then|afterwards|after that|also|additionally|first|second|finally|"
            r"step\s+\d+|and then|once .*? finished|before .*? do|"
            r"сначала|затем|после этого|потом|также|наконец|перед тем как|"
            r"после завершения|шаг\s*\d+)\b", text, flags=re.IGNORECASE)
        verbs = re.findall(
            r"\b(?:create|build|write|edit|modify|fix|debug|test|run|install|search|"
            r"research|compare|analy[sz]e|inspect|check|find|read|update|organize|"
            r"summari[sz]e|generate|prepare|implement|review|"
            r"создать|создай|написать|напиши|изменить|измени|исправить|исправь|"
            r"отладить|проверить|проверь|запустить|запусти|установить|найти|найди|"
            r"исследовать|сравнить|сравни|проанализировать|изучить|прочитать|"
            r"обновить|организовать|подготовить|реализовать|передать|выполнить|составить)\w*\b",
            text, flags=re.IGNORECASE)
        return len(cues) >= 1 or len(set(v.casefold() for v in verbs)) >= 3

    def _hybrid_specialists(self) -> list[str]:
        """Return enabled specialist roles with explicit tool policies."""
        if self.agents is None:
            return []
        allowed = {"code", "file", "research", "system", "memory", "vision", "voice"}
        result = []
        for agent in self.agents.list():
            if agent.name in allowed and agent.tool_allowlist:
                result.append(agent.name)
        return result

    async def _manager_plan(self, user_text: str, attachments: list[dict] | None = None) -> list[dict] | None:
        """Ask MANAGER for a small JSON plan and validate every field."""
        specialists = self._hybrid_specialists()
        manager = self.agents.get("manager") if self.agents is not None else None
        if manager is None or not specialists:
            return None
        prompt = [
            {"role": "system", "content": (
                manager.system_prompt + "\n\nCreate an execution plan. Return ONLY JSON "
                '{"tasks":[{"agent":"role","task":"concrete assignment","depends_on":[]}]} . '
                "Available specialists: " + ", ".join(specialists) + ". "
                "Use 1 to 4 tasks, ordered by dependency. Dependencies are zero-based indices "
                "of earlier tasks only. Do not assign manager, planner, critic, or executor. "
                'If no specialist work is needed return {"tasks":[]}.'
            )},
            {"role": "user", "content": "USER REQUEST:\n" + user_text[:6000] + (
                "\n\nATTACHMENTS METADATA:\n" + _to_str([
                    {k: str(item.get(k, ""))[:240] for k in ("name", "filename", "type", "mime_type", "size")}
                    for item in (attachments or [])[:8] if isinstance(item, dict)
                ]) if attachments else ""
            )},
        ]
        try:
            reply = await self.brain.chat(prompt, tool_schemas=[])
            raw = (reply.text or "").strip()
            raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.IGNORECASE | re.DOTALL).strip()
            raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.IGNORECASE).strip()
            try:
                data = json.loads(raw)
            except json.JSONDecodeError:
                start, end = raw.find("{"), raw.rfind("}")
                if start < 0 or end <= start:
                    return None
                data = json.loads(raw[start:end + 1])
            tasks = data.get("tasks") if isinstance(data, dict) else None
            if not isinstance(tasks, list) or not 1 <= len(tasks) <= 4:
                return None
            validated = []
            for item in tasks:
                if not isinstance(item, dict):
                    return None
                role = str(item.get("agent", "")).strip().lower()
                task = str(item.get("task", "")).strip()
                deps = item.get("depends_on", [])
                if role not in specialists or not task or len(task) > 1600:
                    return None
                if not isinstance(deps, list) or any(
                    type(d) is not int or d < 0 or d >= len(validated) for d in deps
                ) or len(set(deps)) != len(deps):
                    return None
                validated.append({"agent": role, "task": task, "depends_on": deps})
            return validated
        except Exception:
            log.exception("hybrid manager planning failed; using normal chat path")
            return None

    async def _run_specialist_task(
        self, agent_name: str, task: str, user_text: str, prior_results: list[str]
    ) -> AsyncIterator[Event]:
        """Run one specialist; COMPLETED requires successful tool evidence."""
        agent = self.agents.get(agent_name)
        if agent is None or not agent.tool_allowlist:
            yield Event(EventKind.INFO, text=f"Specialist unavailable: {agent_name}",
                        payload={"agent": agent_name, "task_status": "BLOCKED", "specialist_result": ""})
            return

        previous_agent, previous_history = self._active_agent, self._history
        self._active_agent, self._history = agent, []
        collected: list[str] = []
        tool_calls = successes = blocked = failures = 0
        hop_limit_reached = False
        try:
            prior = "\n\n".join(f"RESULT {i+1}:\n{v[:3000]}" for i, v in enumerate(prior_results))
            messages: list[dict] = [
                {"role": "system", "content": self._system_prompt() + (
                    "\n\nExecute one delegated subtask using only your allowed tools. "
                    "Never claim success without successful tool evidence. Respect permissions."
                )},
                {"role": "user", "content": (
                    "ORIGINAL USER REQUEST:\n" + user_text[:5000] + "\n\nASSIGNMENT:\n" + task
                    + "\n\nEARLIER RESULTS:\n" + (prior or "No prior results.")
                    + "\n\nReport actions, evidence, and blockers."
                )},
            ]
            self._history = messages
            for hop in range(5):
                reply = await self.brain.chat(messages, tool_schemas=self._tool_schemas())
                part = clean_assistant_text(reply.text or "").strip()
                if part:
                    collected.append(part)
                if not reply.tool_calls:
                    break
                tool_calls += len(reply.tool_calls)
                if any(tc.call_id for tc in reply.tool_calls):
                    messages.append({
                        "role": "assistant", "content": reply.raw or part,
                        "tool_calls": [{"id": tc.call_id, "type": "function",
                            "function": {"name": tc.name, "arguments": json.dumps(tc.args, ensure_ascii=False)}}
                            for tc in reply.tool_calls if tc.call_id],
                    })
                else:
                    messages.append({"role": "assistant", "content": reply.raw or part})
                for tc in reply.tool_calls:
                    async for ev in self._invoke_tool(tc):
                        if ev.kind == EventKind.TOOL_RESULT:
                            outcome = _specialist_tool_outcome(tc.name, ev)
                            if outcome == "success":
                                successes += 1
                            elif outcome == "blocked":
                                blocked += 1
                            else:
                                failures += 1
                            collected.append(
                                f"TOOL {tc.name} | outcome={outcome.upper()} | {ev.text[:1200]}"
                            )
                        yield ev
            else:
                hop_limit_reached = True
                collected.append("Stopped at the five-hop safety limit.")

            if hop_limit_reached:
                status = "PARTIAL" if successes else ("BLOCKED" if blocked and not failures else "FAILED")
            elif tool_calls == 0:
                status = "UNVERIFIED"
            elif successes and (blocked or failures):
                status = "PARTIAL"
            elif blocked and not failures and not successes:
                status = "BLOCKED"
            elif failures:
                status = "FAILED"
            elif successes:
                status = "COMPLETED"
            else:
                status = "UNVERIFIED"

            summary = "\n".join(collected).strip() or "No usable result or tool evidence."
            yield Event(EventKind.INFO, text=f"SPECIALIST {agent_name.upper()}: {status}",
                payload={"agent": agent_name, "task_status": status, "tool_calls": tool_calls,
                         "tool_successes": successes, "tool_blocked": blocked, "tool_failures": failures,
                         "result": summary[:5000], "specialist_result": summary[:5000]})
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log.exception("specialist %s failed", agent_name)
            yield Event(EventKind.INFO, text=f"SPECIALIST {agent_name.upper()}: FAILED",
                payload={"agent": agent_name, "task_status": "FAILED",
                         "specialist_result": f"{type(exc).__name__}: {exc}"})
        finally:
            self._history, self._active_agent = previous_history, previous_agent

    async def _handle_hybrid_message(
        self, user_text: str, attachments: list[dict] | None = None
    ) -> AsyncIterator[Event]:
        """MANAGER → dependency-aware specialists → evidence-gated CRITIC → final."""
        plan = await self._manager_plan(user_text, attachments)
        if not plan:
            log.info("hybrid plan unavailable/invalid; caller will use normal chat path")
            return
        plan_lines = [f"{i+1}. [{x['agent']}] {x['task']}" for i, x in enumerate(plan)]
        yield Event(EventKind.INFO, text=f"MANAGER delegated {len(plan)} task(s).",
                    payload={"agent": "manager", "tasks": plan})
        yield Event(EventKind.PLAN, text="\n".join(plan_lines),
                    payload={"steps": plan_lines, "hybrid": True})

        records = []
        result_by_index = {}
        for index, item in enumerate(plan):
            unmet = [d for d in item["depends_on"]
                     if d >= len(records) or records[d]["status"] != "COMPLETED"]
            if unmet:
                record = {"index": index, "agent": item["agent"], "task": item["task"],
                          "depends_on": item["depends_on"], "status": "BLOCKED",
                          "result": f"Skipped: dependency task(s) {unmet} did not complete.",
                          "tool_calls": 0, "tool_successes": 0}
                records.append(record)
                result_by_index[index] = record["result"]
                yield Event(EventKind.INFO, text=f"Task {index+1} BLOCKED by dependencies.",
                            payload={"task_index": index, "task_status": "BLOCKED", "agent": item["agent"]})
                continue
            prior = [result_by_index[d] for d in item["depends_on"] if d in result_by_index]
            terminal = None
            async for event in self._run_specialist_task(item["agent"], item["task"], user_text, prior):
                if event.payload.get("task_status"):
                    terminal = event.payload
                yield event
            terminal = terminal or {"task_status": "UNVERIFIED", "specialist_result": "No terminal event."}
            record = {"index": index, "agent": item["agent"], "task": item["task"],
                      "depends_on": item["depends_on"], "status": terminal["task_status"],
                      "result": terminal.get("specialist_result", ""),
                      "tool_calls": terminal.get("tool_calls", 0),
                      "tool_successes": terminal.get("tool_successes", 0)}
            records.append(record)
            result_by_index[index] = record["result"]

        audit = {"plan": plan, "tasks": records}
        evidence = "\n\n".join(
            f"TASK {r['index']+1} [{r['agent']}] STATUS={r['status']}\n{r['result']}" for r in records)
        synthesis_messages = [
            {"role": "system", "content": self.cfg.A.persona.strip()
             + "\nYou are the final response composer. Use only supplied evidence. "
               "Clearly state task statuses. Never claim an unverified action succeeded."},
            {"role": "user", "content": "USER REQUEST:\n" + user_text[:6000]
             + "\n\nMANAGER PLAN:\n" + _to_str(plan)
             + "\n\nTASK AUDIT:\n" + _to_str(records)[:9000]
             + "\n\nSPECIALIST EVIDENCE:\n" + evidence[:14000]
             + "\n\nWrite the final answer."},
        ]
        try:
            final_reply = await self.brain.chat(synthesis_messages, tool_schemas=[])
            final_text = clean_assistant_text(final_reply.text or "").strip()
            if final_reply.tool_calls:
                log.warning("final synthesis attempted tools; ignored")
        except Exception as exc:
            log.exception("hybrid final synthesis failed")
            final_text = f"Final synthesis failed: {type(exc).__name__}: {exc}\n\n{evidence[:5000]}"
        if not final_text:
            final_text = "No final synthesis was produced. Task audit:\n" + _to_str(records)

        try:
            critic_event = await self._emit_critic_review(user_text, final_text, audit)
        except TypeError:
            critic_event = await self._emit_critic_review(user_text, final_text)
            if any(r["status"] != "COMPLETED" for r in records):
                critic_event.payload.update(status="needs_work",
                    review="VERDICT: NEEDS_WORK\nDeterministic gate: delegated task not COMPLETED.")
        yield critic_event
        if critic_event.payload.get("status") == "needs_work":
            retry_messages = synthesis_messages + [
                {"role": "assistant", "content": final_text},
                {"role": "user", "content": "CRITIC REVIEW:\n"
                 + str(critic_event.payload.get("review", ""))[:1800]
                 + "\nRevise using existing evidence only. Do not rerun tools or claim new actions."},
            ]
            try:
                retry = await self.brain.chat(retry_messages, tool_schemas=[])
                revised = clean_assistant_text(retry.text or "").strip()
                if revised and not retry.tool_calls:
                    final_text = revised
                    yield Event(EventKind.INFO, text="CRITIC requested one revision; evidence was not rerun.")
                    try:
                        second = await self._emit_critic_review(user_text, final_text, audit)
                    except TypeError:
                        second = await self._emit_critic_review(user_text, final_text)
                    if any(r["status"] != "COMPLETED" for r in records):
                        second.payload.update(status="needs_work")
                    yield second
            except Exception:
                log.exception("hybrid final response revision failed")

        self._history.append({"role": "assistant", "content": final_text})
        self.memory.append_message("assistant", final_text)
        yield Event(EventKind.ASSISTANT, text=final_text)
        yield Event(EventKind.DONE)

    def reset(self) -> None:
        self._history.clear()

    def set_agent(self, agent: Agent | None) -> None:
        self._active_agent = agent

    def build_messages(self, user_text: str) -> list[dict[str, str]]:
        msgs: list[dict[str, str]] = [
            {"role": "system", "content": self._system_prompt()}
        ]
        msgs.extend(self._history)
        msgs.append({"role": "user", "content": user_text})
        return msgs

    # ------------------------------------------------------------------
    async def handle_user_message(
        self,
        user_text: str,
        attachments: list[dict] | None = None,
    ) -> AsyncIterator[Event]:
        self.memory.append_message("user", user_text)
        user_msg: dict = {"role": "user", "content": user_text}
        if attachments:
            user_msg["attachments"] = attachments
        self._history.append(user_msg)
        # Clear any plan from a previous turn so it can't leak into the
        # immediate / intent fast-paths (which never re-plan).
        self._current_plan = ""

        # Capture durable self-disclosure ("my name is…", "I prefer…") into
        # long-term semantic memory. Gated + best-effort.
        await self._auto_remember(user_text)

        immediate = core_reply(user_text, self.cfg)
        if immediate:
            yield await self._emit_critic_review(user_text, immediate)
            self._history.append({"role": "assistant", "content": immediate})
            self.memory.append_message("assistant", immediate)
            yield Event(EventKind.ASSISTANT, text=immediate)
            yield Event(EventKind.DONE)
            return

        # Multi-intent fast-path — a COMPOUND request ("1: … 2: … 3: …", or
        # newline / semicolon separated) that decomposes into 2+ deterministic
        # intents is fanned out through the swarm runner. No LLM round-trip,
        # so EVERY command runs (not just the first regex match). This is the
        # fix for "I gave 3 commands but only the image generated".
        multi = classify_multi(user_text)
        if multi is not None:
            from .swarm import SwarmTask, run_swarm
            tasks = [
                SwarmTask(label=m.name, tool=m.tool_call.name, args=m.tool_call.args)
                for m in multi
            ]
            yield Event(
                EventKind.INFO,
                text=f"multi-intent: {len(tasks)} commands → swarm",
            )
            async for ev in run_swarm(self, tasks):
                yield ev
            final = f"Ran {len(tasks)} requests in parallel, sir."
            yield await self._emit_critic_review(user_text, final)
            self._history.append({"role": "assistant", "content": final})
            self.memory.append_message("assistant", final)
            yield Event(EventKind.ASSISTANT, text=final)
            yield Event(EventKind.DONE)
            return

        # Deterministic intent routing — high-confidence search / FS /
        # browser / agent intents fire here BEFORE the LLM ever sees them.
        # This is what prevents the regression where "populate latest news
        # on X" gets answered by `browser_open` instead of `web_search`.
        intent = classify_intent(user_text)
        if intent is not None:
            yield Event(
                EventKind.INFO,
                text=f"intent: {intent.name} → {intent.tool_call.name}",
            )
            async for ev in self._handle_intent(intent):
                yield ev
            return

        # HYBRID orchestration is reserved for clearly multi-step natural-language
        # tasks. Deterministic intents and manually selected agent modes retain
        # their established execution paths.
        if self._should_use_hybrid(user_text):
            hybrid_handled = False
            async for event in self._handle_hybrid_message(user_text, attachments):
                hybrid_handled = True
                yield event
            if hybrid_handled:
                return

        # Fold older turns into a rolling summary once history grows long, so
        # deep sessions don't blow the context window. Gated + best-effort.
        folded = await self._maybe_compact_history()
        if folded:
            yield Event(
                EventKind.INFO,
                text=f"compacted {folded} older messages into memory",
            )

        # Recall relevant long-term memory for the reasoning path only — the
        # immediate/intent paths above never touch the LLM prompt.
        self._recalled = await self._recall_for(user_text)

        # Autonomous planning: for a complex request, draft a plan first and
        # surface it to the UI. The plan is injected into the system prompt so
        # the hop loop executes against it. Gated + best-effort.
        self._current_plan = await self._maybe_plan(user_text)
        if self._current_plan:
            yield Event(
                EventKind.PLAN,
                text=self._current_plan,
                payload={"steps": _plan_steps(self._current_plan)},
            )

        hop = 0
        promise_followups = 0
        reflections = 0
        while hop < MAX_TOOL_HOPS:
            hop += 1
            yield Event(EventKind.THINKING, text="thinking...")

            messages: list[dict] = [
                {"role": "system", "content": self._system_prompt()}
            ]
            messages.extend(self._history)

            # Stream this hop. Bridge sync on_delta callback → async event
            # yield via a queue so consumers see token-by-token output.
            delta_queue: asyncio.Queue = asyncio.Queue()
            done_marker = object()

            def _on_delta(piece: str) -> None:
                try:
                    delta_queue.put_nowait(piece)
                except Exception:  # noqa: BLE001
                    pass

            stream_task = asyncio.create_task(
                self.brain.chat_stream(
                    messages,
                    tool_schemas=self._tool_schemas(),
                    on_delta=_on_delta,
                )
            )

            stream_began = False
            get_task: asyncio.Task | None = None
            try:
                while True:
                    # Race: next delta vs stream completion.
                    get_task = asyncio.create_task(delta_queue.get())
                    done, _ = await asyncio.wait(
                        {get_task, stream_task}, return_when=asyncio.FIRST_COMPLETED
                    )
                    if get_task in done:
                        piece = get_task.result()
                        if not stream_began:
                            stream_began = True
                            yield Event(EventKind.STREAM_BEGIN)
                        yield Event(EventKind.STREAM_DELTA, text=piece)
                    else:
                        get_task.cancel()
                        # Await the cancel so the Queue.get() task is properly
                        # cleaned up — otherwise the GC logs
                        # "Task was destroyed but it is pending" on shutdown.
                        try:
                            await get_task
                        except (asyncio.CancelledError, Exception):
                            pass
                        # Drain any pending deltas before exiting.
                        while not delta_queue.empty():
                            piece = delta_queue.get_nowait()
                            if not stream_began:
                                stream_began = True
                                yield Event(EventKind.STREAM_BEGIN)
                            yield Event(EventKind.STREAM_DELTA, text=piece)
                        break
                reply: BrainReply = stream_task.result()
            except asyncio.CancelledError:
                # Cancel + drain BOTH child tasks so neither leaks as
                # "pending Task destroyed" warnings on GC.
                stream_task.cancel()
                try:
                    await stream_task
                except (asyncio.CancelledError, Exception):
                    pass
                if get_task is not None and not get_task.done():
                    get_task.cancel()
                    try:
                        await get_task
                    except (asyncio.CancelledError, Exception):
                        pass
                raise
            finally:
                if stream_began:
                    yield Event(EventKind.STREAM_END)

            assistant_text = clean_assistant_text(reply.text)
            if not reply.tool_calls and is_malformed_reply(assistant_text, user_text):
                reply, assistant_text = await self._repair_malformed_reply(
                    messages=messages,
                    reply=reply,
                    user_text=user_text,
                )

            if assistant_text and not reply.tool_calls:
                # FOLLOW-THROUGH GUARD: did the model promise an action
                # without calling any tool? Inject ONE nudge to force
                # execution, then re-run the loop. Cap at PROMISE_FOLLOWUP_LIMIT
                # so we never spin forever.
                if (
                    promise_followups < PROMISE_FOLLOWUP_LIMIT
                    and PROMISE_RE.search(assistant_text)
                ):
                    promise_followups += 1
                    self._history.append({"role": "assistant", "content": reply.raw or assistant_text})
                    self.memory.append_message("assistant", assistant_text)
                    # Surface the announcement to the UI (replace streamed partial
                    # with cleaned text), then nudge the model to follow through.
                    yield Event(EventKind.ASSISTANT, text=assistant_text)
                    self._history.append({
                        "role": "user",
                        "content": (
                            "(internal protocol — not from the user) "
                            "You just announced an action ('I'll …' / 'Standing by' / "
                            "'Let me check' / etc.) without executing. Follow through "
                            "NOW: call the appropriate tool to perform the action you "
                            "just promised. Do not respond with words alone."
                        ),
                    })
                    continue  # next hop

                critic_event = await self._emit_critic_review(user_text, assistant_text)
                yield critic_event
                self._history.append({"role": "assistant", "content": reply.raw or assistant_text})
                self.memory.append_message("assistant", assistant_text)
                yield Event(EventKind.ASSISTANT, text=assistant_text)

                # Self-reflection: for a planned task, verify completion ONCE.
                # If a concrete step still remains, inject it and keep going;
                # otherwise close the turn. Capped so it can never spin.
                if self._current_plan and reflections < 1:
                    reflections += 1
                    next_action = await self._reflect(user_text, assistant_text)
                    if next_action:
                        yield Event(EventKind.INFO, text="verifying plan completion")
                        self._history.append({
                            "role": "user",
                            "content": (
                                "(internal protocol — not from the user) "
                                "Self-check on your own plan: the task is not yet "
                                f"complete. Next concrete action: {next_action} "
                                "Execute it now by calling the appropriate tool. "
                                "Do not reply with words alone."
                            ),
                        })
                        continue  # next hop

                chips = await self._suggest(user_text, assistant_text)
                if chips:
                    yield Event(EventKind.SUGGESTIONS, payload={"items": chips})
                yield Event(EventKind.DONE)
                return

            # Native tool calls: append assistant turn with proper tool_calls
            # array so the next round can match tool_call_id → tool result.
            if any(tc.call_id for tc in reply.tool_calls):
                self._history.append({
                    "role": "assistant",
                    "content": reply.raw or assistant_text or "",
                    "tool_calls": [
                        {
                            "id": tc.call_id,
                            "type": "function",
                            "function": {
                                "name": tc.name,
                                "arguments": json.dumps(tc.args, ensure_ascii=False),
                            },
                        }
                        for tc in reply.tool_calls if tc.call_id
                    ],
                })
            else:
                self._history.append({"role": "assistant", "content": reply.raw or assistant_text})

            if not reply.tool_calls:
                fallback = (
                    "I am online, sir, but the local model returned no usable text. "
                    "Give me the order once more and I will re-run it cleanly."
                )
                yield await self._emit_critic_review(user_text, fallback)
                self._history.append({"role": "assistant", "content": fallback})
                self.memory.append_message("assistant", fallback)
                yield Event(EventKind.ASSISTANT, text=fallback)
                yield Event(EventKind.DONE)
                return

            for tc in reply.tool_calls:
                async for ev in self._invoke_tool(tc):
                    yield ev

        yield Event(
            EventKind.ERROR,
            text=f"Tool loop exceeded {MAX_TOOL_HOPS} hops. Stopping.",
        )
        yield Event(EventKind.DONE)

    async def _repair_malformed_reply(
        self,
        messages: list[dict[str, str]],
        reply: BrainReply,
        user_text: str,
    ) -> tuple[BrainReply, str]:
        repair_messages = [
            *messages,
            {"role": "assistant", "content": reply.raw or reply.text or ""},
            {
                "role": "user",
                "content": (
                    "Protocol correction: your previous answer was empty, echoed, "
                    "or malformed. Answer the user's latest message directly now "
                    "in JARVIS mode. No hidden reasoning. One to three polished "
                    "sentences unless the user asked for detail."
                ),
            },
        ]
        repaired = await self.brain.chat(
            repair_messages, tool_schemas=self._tool_schemas()
        )
        repaired_text = clean_assistant_text(repaired.text)
        if repaired.tool_calls or not is_malformed_reply(repaired_text, user_text):
            return repaired, repaired_text
        return reply, clean_assistant_text(reply.text)

    async def _handle_intent(self, intent: IntentMatch) -> AsyncIterator[Event]:
        """Execute a router-classified intent end-to-end.

        Runs the matched tool, surfaces tool/media events, then closes the
        turn with the intent's final prefix. The model is bypassed entirely
        — guaranteeing deterministic routing for high-confidence inputs.
        """
        # Fallback shim: web_search → browser_search if the structured tool
        # is somehow not registered (shouldn't happen in normal setups).
        tc = intent.tool_call
        if self.registry.get(tc.name) is None:
            fallback = {
                "web_search": "browser_search",
                "image_search": "web_search",
                "video_search": "web_search",
                "memory_galaxy": "search_memory",
                "webcam_see": "webcam_snapshot",
                "open_inline": "browser_open",
            }.get(tc.name)
            if fallback and self.registry.get(fallback):
                log.warning("intent tool '%s' missing, falling back to '%s'", tc.name, fallback)
                tc = ToolCall(fallback, tc.args, tc.raw, tc.call_id)

        result_text = ""
        async for ev in self._invoke_tool(tc):
            if ev.kind is EventKind.TOOL_RESULT:
                result_text = ev.text
            yield ev

        final = intent.final_prefix
        if result_text and intent.name not in {"web_search", "image_search", "video_search", "memory_galaxy", "webcam_see", "open_inline", "image_generate", "text_to_3d", "image_to_3d"}:
            # For media intents the result is already rendered as a card in
            # the Media Bay — appending a wall of text below it is noise.
            # For everything else the result IS the substance.
            final = f"{final}\n{result_text}"
        yield await self._emit_critic_review(intent.raw_match or intent.name, final)
        self._history.append({"role": "assistant", "content": final})
        self.memory.append_message("assistant", final)
        yield Event(EventKind.ASSISTANT, text=final)
        yield Event(EventKind.DONE)

    # ------------------------------------------------------------------
    async def _invoke_tool(self, tc: ToolCall) -> AsyncIterator[Event]:
        if not self._tool_allowed(tc.name):
            message = (
                f"Tool blocked: '{tc.name}' is not permitted for the active "
                f"'{self._active_agent.name}' agent role."
            )
            log.warning("agent tool allowlist blocked role=%s tool=%s", self._active_agent.name, tc.name)
            yield Event(
                EventKind.TOOL_RESULT,
                text=message,
                payload={"tool": tc.name, "ok": False, "blocked_by_agent": True},
            )
            self._history.append({
                "role": "user",
                "content": f"<tool_result name=\"{tc.name}\" ok=\"false\">{message}</tool_result>",
            })
            return

        tool: Tool | None = self.registry.get(tc.name)
        if tool is None:
            yield Event(
                EventKind.TOOL_RESULT,
                text=f"unknown tool: {tc.name}",
                payload={"tool": tc.name, "ok": False},
            )
            self._history.append(
                {
                    "role": "user",
                    "content": f"<tool_result name=\"{tc.name}\" ok=\"false\">"
                               f"unknown tool</tool_result>",
                }
            )
            return

        # Validate before showing a confirmation or executing any hooks.
        # This catches malformed model arguments at the tool boundary and
        # returns actionable feedback to the model on the next loop hop.
        try:
            tool_args = tool.validate_args(tc.args)
        except (TypeError, ValueError) as exc:
            message = (
                f"Invalid arguments for tool '{tool.name}': {exc} "
                "Correct the arguments using only the accepted parameter names, "
                "then call the tool again."
            )
            log.warning(
                "tool '%s' rejected model arguments; keys=%s: %s",
                tool.name,
                sorted(k for k in tc.args if isinstance(k, str))
                if isinstance(tc.args, dict) else type(tc.args).__name__,
                exc,
            )
            self.actions.record(
                "failed", tool=tool.name, args=tc.args, ok=False, error=message
            )
            yield Event(
                EventKind.TOOL_RESULT,
                text=message,
                payload={
                    "tool": tool.name,
                    "ok": False,
                    "invalid_arguments": True,
                },
            )
            if tc.call_id:
                self._history.append({
                    "role": "tool",
                    "tool_call_id": tc.call_id,
                    "name": tool.name,
                    "content": message,
                })
            else:
                self._history.append({
                    "role": "user",
                    "content": (
                        f"<tool_result name=\"{tool.name}\" ok=\"false\">"
                        f"{message}</tool_result>"
                    ),
                })
            return

        preview = tool.preview(tool_args)
        req = PermissionRequest(
            tool=tool.name, args=tool_args, permission=tool.permission, preview=preview
        )

        yield Event(
            EventKind.TOOL_PROPOSED,
            text=preview,
            payload={"tool": tool.name, "permission": tool.permission.value, "args": tool_args},
        )

        decision = self.permissions.evaluate(req)
        if decision is Decision.ASK:
            fut: asyncio.Future = asyncio.get_running_loop().create_future()
            yield Event(
                EventKind.CONFIRMATION,
                text=preview,
                confirm_req=req,
                confirm_future=fut,
            )
            try:
                approved = await fut
            except asyncio.CancelledError:
                approved = False
            if not approved:
                decision = Decision.DENY
            else:
                decision = Decision.ALLOW

        if decision is Decision.DENY:
            denial = f"Denied by policy or user: {tool.name}"
            self.actions.record("denied", tool=tool.name, args=tool_args, preview=preview)
            yield Event(
                EventKind.TOOL_RESULT,
                text=denial,
                payload={"tool": tool.name, "ok": False, "denied": True},
            )
            self._history.append(
                {
                    "role": "user",
                    "content": f"<tool_result name=\"{tool.name}\" ok=\"false\">"
                               f"{denial}</tool_result>",
                }
            )
            return

        yield Event(EventKind.TASK_START, text=f"{tool.name}: {preview}")
        t0 = time.perf_counter()

        # Wire a thread-safe progress reporter so tools can push mid-task
        # status updates back to the UI while running in an executor thread.
        loop = asyncio.get_running_loop()
        prog_q: asyncio.Queue = asyncio.Queue()

        def _progress_report(msg: str) -> None:
            loop.call_soon_threadsafe(prog_q.put_nowait, msg)

        set_reporter(_progress_report)

        self.busy_tool = tool.name
        tool_task: asyncio.Task | None = None
        get_task: asyncio.Task | None = None
        try:
            # PRE hooks are trusted extensions, but their output is not: if a
            # hook changes arguments, re-run policy evaluation on the exact
            # operation that will execute.
            args_after_pre = await self.hooks.run_pre(tool.name, dict(tool_args))
            if not isinstance(args_after_pre, dict):
                raise PermissionError("pre-hook returned invalid tool arguments")
            if args_after_pre != tool_args:
                post_preview = tool.preview(args_after_pre)
                post_req = PermissionRequest(
                    tool=tool.name, args=args_after_pre,
                    permission=tool.permission, preview=post_preview,
                    reason="Arguments were modified by a PRE hook; approval must cover the modified operation.",
                )
                post_decision = self.permissions.evaluate(post_req)
                if post_decision is Decision.DENY:
                    raise PermissionError("modified arguments were denied by policy")
                if post_decision is Decision.ASK:
                    post_fut: asyncio.Future = asyncio.get_running_loop().create_future()
                    yield Event(
                        EventKind.CONFIRMATION, text=post_preview,
                        confirm_req=post_req, confirm_future=post_fut,
                    )
                    try:
                        post_approved = await post_fut
                    except asyncio.CancelledError:
                        post_approved = False
                    if not post_approved:
                        raise PermissionError("modified arguments were not approved")

            # Run the tool as an async task so we can concurrently drain the
            # progress queue and emit TASK_PROGRESS events in real-time.
            tool_task = asyncio.ensure_future(tool.invoke(args_after_pre))
            while not tool_task.done():
                if get_task is None or get_task.done():
                    get_task = asyncio.ensure_future(prog_q.get())
                done_set, _ = await asyncio.wait(
                    {tool_task, get_task},
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if get_task in done_set:
                    prog_msg = get_task.result()
                    get_task = None
                    yield Event(EventKind.TASK_PROGRESS, text=prog_msg, payload={"tool": tool.name})
            if get_task is not None and not get_task.done():
                get_task.cancel()
                try:
                    await get_task
                except (asyncio.CancelledError, Exception):
                    pass
            # Drain any remaining progress messages flushed before task finished
            while not prog_q.empty():
                yield Event(EventKind.TASK_PROGRESS, text=prog_q.get_nowait(), payload={"tool": tool.name})

            result = tool_task.result()  # re-raises if tool raised
            # POST hook can mutate result
            result = await self.hooks.run_post(tool.name, args_after_pre, True, result)
            ok = True
            err: str | None = None
        except asyncio.CancelledError:
            for pending_task in (get_task, tool_task):
                if pending_task is not None and not pending_task.done():
                    pending_task.cancel()
                    try:
                        await pending_task
                    except (asyncio.CancelledError, Exception):
                        pass
            raise
        except PermissionError as e:
            result = f"hook denied: {e}"
            ok = False
            err = result
            log.info("tool '%s' blocked by pre-hook: %s", tool.name, e)
        except Exception as e:  # noqa: BLE001
            result = f"{type(e).__name__}: {e}"
            ok = False
            err = result
            log.exception("tool '%s' failed", tool.name)
        finally:
            set_reporter(lambda _: None)  # clear reporter so stale threads don't leak
            self.busy_tool = None

        dt = time.perf_counter() - t0
        self.actions.record(
            "ran" if ok else "failed",
            tool=tool.name,
            args=tool_args,
            ok=ok,
            duration_s=round(dt, 3),
            error=err,
            preview=preview,
        )

        result_text = result if isinstance(result, str) else _to_str(result)

        yield Event(EventKind.TASK_END, text=tool.name, payload={"ok": ok, "duration_s": dt})

        # EMIT hooks: lift media payloads into proper MEDIA events
        for ev in await self.hooks.run_emit(tool.name, tool_args, ok, result_text):
            yield ev

        # Strip the MEDIA prefix from the text we show in the tool feed +
        # the text we hand back to the model — keep the readable summary only.
        display_text = result_text
        history_text = result_text
        if isinstance(result_text, str) and result_text.startswith(MEDIA_PREFIX):
            try:
                payload = json.loads(result_text[len(MEDIA_PREFIX):])
                display_text = payload.get("summary") or display_text
                history_text = payload.get("summary") or history_text
            except Exception:
                pass

        yield Event(
            EventKind.TOOL_RESULT,
            text=display_text,
            payload={"tool": tool.name, "ok": ok, "duration_s": dt},
        )

        # Append a proper tool-result message. With native tool calling we use
        # role="tool" + tool_call_id; otherwise we keep the legacy XML marker
        # that ReAct models expect.
        if tc.call_id:
            self._history.append({
                "role": "tool",
                "tool_call_id": tc.call_id,
                "name": tool.name,
                "content": history_text,
            })
        else:
            marker = (
                f"<tool_result name=\"{tool.name}\" ok=\"{str(ok).lower()}\">"
                f"{history_text}</tool_result>"
            )
            self._history.append({"role": "user", "content": marker})


def _specialist_tool_outcome(tool_name: str, event: Event) -> str:
    """Conservatively classify specialist tool evidence as success/blocked/failure."""
    payload = event.payload or {}
    if payload.get("denied") or payload.get("blocked_by_agent"):
        return "blocked"
    if payload.get("ok") is not True:
        return "failure"

    result = (event.text or "").strip()
    lowered = result.casefold()
    if "timed out" in lowered or "timeout after" in lowered:
        return "failure"

    # Existing shell/code tools report process exit status in their text result.
    if tool_name in {
        "run_shell", "run_powershell", "run_python", "run_python_file",
        "run_node", "code_debug_loop", "pip_install", "npm_install",
    }:
        match = re.search(r"(?im)^\\s*returncode\\s*:\\s*(-?\\d+)\\s*$", result)
        if not match or int(match.group(1)) != 0:
            return "failure"

    failure_prefixes = (
        "not found:", "path does not exist:", "not a directory:",
        "is a directory:", "unsupported language:", "refused:",
        "permission denied:", "error:", "failed:", "exception:",
        "no matches for '",
    )
    if lowered.startswith(failure_prefixes):
        return "failure"
    if tool_name == "which" and not result:
        return "failure"
    return "success"


def _to_str(x: Any) -> str:
    try:
        import json as _json
        return _json.dumps(x, default=str, ensure_ascii=False)
    except Exception:
        return str(x)


def _plan_steps(plan: str) -> list[str]:
    """Split a numbered/bulleted plan into individual step strings for the UI
    checklist. Falls back to non-empty lines if no list markers are found."""
    steps: list[str] = []
    for line in (plan or "").splitlines():
        s = line.strip()
        if not s:
            continue
        s = re.sub(r"^(?:\d+[.)]\s*|[-*•]\s*)", "", s).strip()
        if s:
            steps.append(s)
    return steps[:8]


def _serialize_history(msgs: list[dict]) -> str:
    """Flatten history messages into a plain transcript for summarization.

    Handles string content, multimodal content lists (keeps text parts only),
    and appends the names of any tools the assistant called so the summary can
    note what work was done."""
    lines: list[str] = []
    for m in msgs:
        role = m.get("role", "?")
        content = m.get("content", "")
        if isinstance(content, list):
            parts = [
                p.get("text", "")
                for p in content
                if isinstance(p, dict) and p.get("type") == "text"
            ]
            text = " ".join(t for t in parts if t)
        else:
            text = str(content or "")
        tool_calls = m.get("tool_calls") or []
        if tool_calls:
            names = ", ".join(
                tc.get("function", {}).get("name", "?")
                for tc in tool_calls
                if isinstance(tc, dict)
            )
            if names:
                text = (text + f" [called: {names}]").strip()
        text = text.strip()
        if text:
            lines.append(f"{role}: {text}")
    return "\n".join(lines)


# ── Durable-fact extraction for auto-remember ──────────────────────────────
# Tight patterns: capture self-disclosure worth keeping across sessions
# without hoarding every casual "I'm not sure" line.
_REMEMBER_RE = re.compile(
    r"\b(?:remember|note|don'?t forget|keep in mind)\b(?:\s+that)?\s+(.+)",
    re.IGNORECASE,
)
_PREF_RE = re.compile(
    r"\bi\s+(?:really\s+)?(?:prefer|like|love|hate|dislike|don'?t\s+like|"
    r"can'?t\s+stand|enjoy)\b|\bmy\s+favou?rite\b",
    re.IGNORECASE,
)
_IDENTITY_RE = re.compile(
    r"\b(?:"
    r"my name is|call me|i am called|i'?m called|"
    r"i live in|i'?m from|i was born|"
    r"i work (?:at|as|for|on)|i'?m working on|"
    r"i'?m a |i am a |i'?m an |i am an |"
    r"i use |i'?m using |"
    r"my (?:email|phone|timezone|birthday|address|github|handle|username|"
    r"company|team|role|job|setup|machine|gpu|os|stack) is"
    r")\b",
    re.IGNORECASE,
)


def _extract_durable_fact(user_text: str) -> tuple[str, str] | None:
    """Return (kind, text) if the message contains a durable fact worth
    remembering, else None. `kind` ∈ {fact, preference}."""
    t = (user_text or "").strip()
    if len(t) < 4 or len(t) > 400:
        return None
    m = _REMEMBER_RE.search(t)
    if m and m.group(1).strip():
        return ("fact", m.group(1).strip()[:300])
    if _PREF_RE.search(t):
        return ("preference", t[:300])
    if _IDENTITY_RE.search(t):
        return ("fact", t[:300])
    return None
```

## jarvis\core\brain.py

```
"""LLM brain.

Supports two providers, both via httpx:
  - "anthropic"           : POST <endpoint>/v1/messages
  - "openai_compatible"   : POST <endpoint>/chat/completions   (LM Studio, Ollama, vLLM, OpenAI)

Two tool-calling strategies:
  - native_tool_calls=True  : use the provider's tool / function-calling API
  - native_tool_calls=False : ReAct-style XML tags in plain text (works with any model)

The orchestrator does NOT see the difference — both paths return a list of
`ToolCall` objects (possibly empty) plus a final text reply.
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Callable

import httpx

from ..config import Config

log = logging.getLogger("jarvis.brain")


TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
XML_TOOL_RE = re.compile(
    r"<(?P<name>[a-zA-Z_][\w-]*)>\s*(?P<body>.*?)\s*</(?P=name)>",
    re.DOTALL,
)
THOUGHT_RE = re.compile(r"<thinking>.*?</thinking>", re.DOTALL | re.IGNORECASE)


@dataclass
class ToolCall:
    name: str
    args: dict[str, Any]
    raw: str = ""              # original text (for logging)
    call_id: str | None = None # provider id when native


@dataclass
class BrainReply:
    text: str                       # cleaned final text (no tool tags)
    tool_calls: list[ToolCall] = field(default_factory=list)
    raw: str = ""                   # untouched assistant message
    finish_reason: str | None = None


REACT_INSTRUCTIONS = """\
You have access to tools. To call a tool, output a single block:

<tool_call>
{"name": "<tool_name>", "args": {<json-args>}}
</tool_call>

Never invent tags like <web_search> or <shell_command>. The only valid tool
syntax is the JSON <tool_call> block above.

After you receive the tool result (as a user message), you may call another
tool or write a final reply to the user. Do NOT wrap your final reply in
<tool_call>. Only emit one tool_call per turn. Think briefly inside
<thinking>...</thinking> if you need to plan; that block will be hidden
from the user. Keep replies short and concrete.
"""


class LLMBrain:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.mc = cfg.model
        self._client = httpx.AsyncClient(timeout=self.mc.request_timeout_seconds)

    async def aclose(self) -> None:
        await self._client.aclose()

    # ------------------------------------------------------------------
    def build_system_prompt(self, persona: str, tools_doc: str) -> str:
        parts = [persona.strip()]
        if not self.mc.native_tool_calls:
            parts.append(REACT_INSTRUCTIONS)
        if tools_doc:
            parts.append("Available tools:\n" + tools_doc)
        return "\n\n".join(parts)

    # ------------------------------------------------------------------
    async def chat(
        self,
        messages: list[dict[str, str]],
        tool_schemas: list[dict] | None = None,
    ) -> BrainReply:
        provider = self.mc.provider
        if provider == "anthropic":
            return await self._chat_anthropic(messages, tool_schemas or [])
        return await self._chat_openai_compatible(messages, tool_schemas or [])

    async def chat_stream(
        self,
        messages: list[dict],
        tool_schemas: list[dict] | None = None,
        on_delta: Callable[[str], None] | None = None,
    ) -> BrainReply:
        """Streaming chat — invokes `on_delta(text_chunk)` for each token.

        Tool-call arguments are accumulated transparently. Returns the same
        `BrainReply` shape as `chat()` once the stream finishes.

        Falls back to non-stream on Anthropic provider or when the server
        returns a non-stream response.
        """
        if self.mc.provider == "anthropic":
            # Anthropic streaming wired separately; non-stream path still works.
            return await self._chat_anthropic(messages, tool_schemas or [])
        return await self._chat_openai_compatible_stream(messages, tool_schemas or [], on_delta)

    # ------------------------------------------------------------------
    async def _chat_openai_compatible(
        self,
        messages: list[dict[str, str]],
        tool_schemas: list[dict],
    ) -> BrainReply:
        url = self.mc.endpoint.rstrip("/") + "/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self.mc.api_key:
            headers["Authorization"] = f"Bearer {self.mc.api_key}"
        # OpenRouter requires these headers for proper routing.
        if "openrouter.ai" in self.mc.endpoint:
            headers["HTTP-Referer"] = "http://localhost:7341"
            headers["X-Title"] = "JARVIS_LOCAL"

        norm_msgs = _normalise_messages(messages)

        payload: dict[str, Any] = {
            "model": self.mc.model,
            "messages": norm_msgs,
            "temperature": self.mc.temperature,
            "max_tokens": self.mc.max_tokens,
            "stream": False,
            "frequency_penalty": self.mc.frequency_penalty,
            "presence_penalty":  self.mc.presence_penalty,
        }
        if self.mc.reasoning_effort not in (None, "none", ""):
            payload["reasoning_effort"] = self.mc.reasoning_effort
        if self.mc.native_tool_calls and tool_schemas:
            payload["tools"] = [
                {"type": "function", "function": s} for s in tool_schemas
            ]

        try:
            resp = await self._client.post(url, json=payload, headers=headers)
            resp.raise_for_status()
        except httpx.HTTPStatusError as e:
            body = e.response.text[:500] if e.response else ""
            log.error("LLM HTTP %s: %s — %s", e.response.status_code, e, body)
            return BrainReply(text=f"[brain error] HTTP {e.response.status_code}: {body}", raw=str(e))
        except httpx.HTTPError as e:
            log.error("LLM HTTP error: %s", e)
            return BrainReply(text=f"[brain error] {e}", raw=str(e))

        data = resp.json()
        choice = (data.get("choices") or [{}])[0]
        msg = choice.get("message", {}) or {}
        raw_text: str = msg.get("content") or ""
        finish = choice.get("finish_reason")

        tool_calls: list[ToolCall] = []

        # native tool calls (OpenAI style)
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function", {})
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except json.JSONDecodeError:
                args = {}
            tool_calls.append(
                ToolCall(
                    name=fn.get("name", ""),
                    args=args,
                    raw=json.dumps(fn),
                    call_id=tc.get("id"),
                )
            )

        # ReAct fallback parse
        if not tool_calls:
            tool_calls = _parse_react_tool_calls(raw_text)

        clean_text = _strip_artifacts(raw_text)
        return BrainReply(text=clean_text, tool_calls=tool_calls, raw=raw_text, finish_reason=finish)

    # ------------------------------------------------------------------
    async def _chat_openai_compatible_stream(
        self,
        messages: list[dict[str, Any]],
        tool_schemas: list[dict],
        on_delta: Callable[[str], None] | None = None,
    ) -> BrainReply:
        url = self.mc.endpoint.rstrip("/") + "/chat/completions"
        headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
        if self.mc.api_key:
            headers["Authorization"] = f"Bearer {self.mc.api_key}"
        if "openrouter.ai" in self.mc.endpoint:
            headers["HTTP-Referer"] = "http://localhost:7341"
            headers["X-Title"] = "JARVIS_LOCAL"

        norm_msgs = _normalise_messages(messages)
        payload: dict[str, Any] = {
            "model": self.mc.model,
            "messages": norm_msgs,
            "temperature": self.mc.temperature,
            "max_tokens": self.mc.max_tokens,
            "stream": True,
            "frequency_penalty": self.mc.frequency_penalty,
            "presence_penalty":  self.mc.presence_penalty,
        }
        if self.mc.reasoning_effort not in (None, "none", ""):
            payload["reasoning_effort"] = self.mc.reasoning_effort
        if self.mc.native_tool_calls and tool_schemas:
            payload["tools"] = [{"type": "function", "function": s} for s in tool_schemas]

        text_parts: list[str] = []
        # Accumulate streaming tool_calls keyed by index.
        tc_acc: dict[int, dict[str, Any]] = {}
        finish_reason: str | None = None
        loop_truncated = False

        try:
            async with self._client.stream("POST", url, json=payload, headers=headers) as resp:
                if resp.status_code >= 400:
                    body = (await resp.aread()).decode("utf-8", "replace")[:500]
                    log.error("LLM stream HTTP %s: %s", resp.status_code, body)
                    return BrainReply(text=f"[brain error] HTTP {resp.status_code}: {body}", raw=body)
                async for line in resp.aiter_lines():
                    if not line:
                        continue
                    if line.startswith("data:"):
                        line = line[5:].strip()
                    if not line or line == "[DONE]":
                        continue
                    try:
                        chunk = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    choice = (chunk.get("choices") or [{}])[0]
                    delta = choice.get("delta", {}) or {}
                    if choice.get("finish_reason"):
                        finish_reason = choice["finish_reason"]
                    # Text delta
                    piece = delta.get("content")
                    if piece:
                        text_parts.append(piece)
                        if on_delta:
                            try:
                                on_delta(piece)
                            except Exception:  # noqa: BLE001
                                pass
                        # Loop watchdog: abort if we detect ≥3-fold back-to-back
                        # repetition in the last 240 chars.
                        cut = _detect_repetition_loop("".join(text_parts))
                        if cut is not None:
                            loop_truncated = True
                            full = "".join(text_parts)
                            text_parts = [full[:cut]]
                            finish_reason = finish_reason or "repetition_loop"
                            log.warning("stream aborted: repetition loop at offset %d", cut)
                            break
                    # Tool call deltas
                    for tc in delta.get("tool_calls") or []:
                        idx = tc.get("index", 0)
                        slot = tc_acc.setdefault(idx, {"id": "", "name": "", "args": ""})
                        if tc.get("id"):
                            slot["id"] = tc["id"]
                        fn = tc.get("function") or {}
                        if fn.get("name"):
                            slot["name"] = fn["name"]
                        if fn.get("arguments"):
                            slot["args"] += fn["arguments"]
        except httpx.HTTPError as e:
            log.error("LLM stream HTTP error: %s", e)
            return BrainReply(text=f"[brain error] {e}", raw=str(e))

        if loop_truncated and on_delta:
            # Tell the consumer we cut. Optional — the UI already has the text.
            try:
                on_delta("")  # marker no-op
            except Exception:
                pass

        raw_text = "".join(text_parts)
        tool_calls: list[ToolCall] = []
        for idx in sorted(tc_acc.keys()):
            slot = tc_acc[idx]
            try:
                args = json.loads(slot["args"] or "{}")
            except json.JSONDecodeError:
                args = {}
            tool_calls.append(ToolCall(
                name=slot["name"],
                args=args,
                raw=json.dumps(slot),
                call_id=slot["id"] or None,
            ))

        # ReAct fallback if no native tool calls came through
        if not tool_calls:
            tool_calls = _parse_react_tool_calls(raw_text)

        return BrainReply(
            text=_strip_artifacts(raw_text),
            tool_calls=tool_calls,
            raw=raw_text,
            finish_reason=finish_reason,
        )

    # ------------------------------------------------------------------
    async def _chat_anthropic(
        self,
        messages: list[dict[str, str]],
        tool_schemas: list[dict],
    ) -> BrainReply:
        url = self.mc.endpoint.rstrip("/") + "/v1/messages"
        headers = {
            "Content-Type": "application/json",
            "anthropic-version": "2023-06-01",
        }
        if self.mc.api_key:
            headers["x-api-key"] = self.mc.api_key

        # Anthropic separates system message from messages
        system_text = ""
        conv: list[dict[str, Any]] = []
        for m in messages:
            if m["role"] == "system":
                system_text += ("\n" if system_text else "") + m["content"]
            else:
                conv.append({"role": m["role"], "content": m["content"]})

        payload: dict[str, Any] = {
            "model": self.mc.model,
            "system": system_text,
            "messages": conv,
            "max_tokens": self.mc.max_tokens,
            "temperature": self.mc.temperature,
        }
        if self.mc.native_tool_calls and tool_schemas:
            payload["tools"] = [
                {
                    "name": s["name"],
                    "description": s.get("description", ""),
                    "input_schema": s.get("parameters", {"type": "object"}),
                }
                for s in tool_schemas
            ]

        try:
            resp = await self._client.post(url, json=payload, headers=headers)
            resp.raise_for_status()
        except httpx.HTTPError as e:
            log.error("Anthropic HTTP error: %s", e)
            return BrainReply(text=f"[brain error] {e}", raw=str(e))

        data = resp.json()
        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        for block in data.get("content", []):
            t = block.get("type")
            if t == "text":
                text_parts.append(block.get("text", ""))
            elif t == "tool_use":
                tool_calls.append(
                    ToolCall(
                        name=block.get("name", ""),
                        args=block.get("input", {}) or {},
                        raw=json.dumps(block),
                        call_id=block.get("id"),
                    )
                )

        raw_text = "".join(text_parts)
        if not tool_calls:
            tool_calls = _parse_react_tool_calls(raw_text)

        return BrainReply(
            text=_strip_artifacts(raw_text),
            tool_calls=tool_calls,
            raw=raw_text,
            finish_reason=data.get("stop_reason"),
        )


def _detect_repetition_loop(text: str) -> int | None:
    """Return the cut index (keep text[:cut]) if back-to-back repetition is
    detected in the last 240 chars, else None.

    Examples that trigger:
      "it appears you are holding, it appears you are holding, it appears you are holding"
      "abc abc abc abc"
    """
    # Frequency-count detector. Strict back-to-back matching misses real
    # loops because the last repetition is often truncated mid-phrase
    # ("X, X, X, X" — last X has no trailing punctuation). Instead, count
    # how many times each candidate substring from early-in-the-tail
    # appears anywhere in the tail. ≥4 → loop.
    n = len(text)
    if n < 60:
        return None
    tail = text[-400:]
    base = n - len(tail)
    # Try medium-length probes first; tighter probes catch shorter loops.
    for size in (40, 30, 24, 20, 17, 14):
        if size * 4 > len(tail):
            continue
        # Sample candidate segs from the first ~120 chars of the tail in
        # 5-char steps. Anything that repeats 4+ times anywhere in tail
        # is a clear degenerate loop.
        for start in range(0, min(120, len(tail) - size * 3), 5):
            seg = tail[start:start + size]
            if not seg.strip():
                continue
            tokens = seg.split()
            if len(tokens) < 2 or sum(len(t) for t in tokens) < 8:
                continue
            if tail.count(seg) >= 4:
                # Keep first instance — cut right after it ends.
                first = tail.find(seg)
                return base + first + size


def _normalise_messages(messages: list[dict]) -> list[dict[str, Any]]:
    """Pass through `tool_calls`, `tool_call_id`, `name`, and multimodal
    `content` arrays (text + image_url parts) so multi-hop and vision both
    work with strict OpenAI-compatible servers (Ollama, vLLM, OpenAI)."""
    out: list[dict[str, Any]] = []
    for m in messages:
        entry: dict[str, Any] = {"role": m.get("role", "user")}
        if "content" in m:
            entry["content"] = m["content"]
        # If caller attached images, lift into OpenAI multimodal format.
        attach = m.get("attachments") or []
        if attach:
            parts: list[dict[str, Any]] = []
            if isinstance(entry.get("content"), str) and entry["content"]:
                parts.append({"type": "text", "text": entry["content"]})
            for a in attach:
                if not isinstance(a, dict):
                    continue
                if a.get("type") == "image" and a.get("data_url"):
                    parts.append({"type": "image_url", "image_url": {"url": a["data_url"]}})
            if parts:
                entry["content"] = parts
        for k in ("tool_calls", "tool_call_id", "name"):
            if k in m:
                entry[k] = m[k]
        out.append(entry)
    return out


def _parse_react_tool_calls(text: str) -> list[ToolCall]:
    calls: list[ToolCall] = []
    for m in TOOL_CALL_RE.finditer(text or ""):
        payload = m.group(1).strip()
        try:
            obj = json.loads(payload)
        except json.JSONDecodeError:
            continue
        name = obj.get("name") or obj.get("tool")
        args = obj.get("args") or obj.get("arguments") or {}
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                args = {"_raw": args}
        if name:
            calls.append(ToolCall(name=name, args=args, raw=m.group(0)))
    if calls:
        return calls

    for m in XML_TOOL_RE.finditer(text or ""):
        name = m.group("name").strip()
        if name.lower() in {"thinking", "tool_call"}:
            continue
        body = m.group("body").strip()
        args: dict[str, Any]
        try:
            parsed = json.loads(body)
            args = parsed if isinstance(parsed, dict) else {"_raw": parsed}
        except json.JSONDecodeError:
            args = _args_from_legacy_tool_tag(name, body)
        calls.append(ToolCall(name=name, args=args, raw=m.group(0)))
    return calls


def _args_from_legacy_tool_tag(name: str, body: str) -> dict[str, Any]:
    if name == "web_search":
        return {"query": body, "max_results": 5}
    if name == "web_fetch":
        return {"url": body}
    if name in {"read_file", "list_dir", "scan_project"}:
        return {"path": body}
    if name in {"shell", "run_shell", "shell_command"}:
        return {"command": body}
    return {"_raw": body}


def _strip_artifacts(text: str) -> str:
    if not text:
        return ""
    text = TOOL_CALL_RE.sub("", text)
    text = XML_TOOL_RE.sub(
        lambda m: "" if m.group("name").lower() != "thinking" else m.group(0),
        text,
    )
    text = THOUGHT_RE.sub("", text)
    return text.strip()
```

## jarvis\core\permissions.py

```
"""Permission tiers, denylist, and confirmation contracts.

Every tool declares a `Permission` level. The orchestrator consults the
PermissionManager before executing — which may auto-approve, ask the UI,
or hard-refuse based on the configured mode plus the denylist.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from typing import Any

from ..config import Config


class Permission(str, Enum):
    SAFE = "safe"            # read-only, observation
    CAUTION = "caution"      # mutates local state — files, shell, packages
    DANGEROUS = "dangerous"  # destructive / system-wide / network upload / spending


class Decision(str, Enum):
    ALLOW = "allow"
    ASK = "ask"
    DENY = "deny"


@dataclass
class PermissionRequest:
    tool: str
    args: dict[str, Any]
    permission: Permission
    preview: str
    reason: str = ""


@dataclass
class PermissionResult:
    decision: Decision
    user_reason: str = ""


class PermissionManager:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.mode = cfg.permissions.mode
        # Each entry is (raw_string, optional_compiled_regex). If the user's
        # pattern is not valid regex (e.g. contains Windows backslashes) we
        # fall back to case-insensitive substring matching.
        self._deny: list[tuple[str, re.Pattern | None]] = []
        for raw in cfg.permissions.denylist:
            compiled: re.Pattern | None
            try:
                compiled = re.compile(raw, re.IGNORECASE)
            except re.error:
                compiled = None
            self._deny.append((raw, compiled))

    def is_denylisted(self, text: str) -> str | None:
        """Return matching pattern if `text` hits the denylist, else None."""
        if not text:
            return None
        haystack = text.lower()
        for raw, compiled in self._deny:
            if compiled is not None:
                if compiled.search(text):
                    return raw
            else:
                if raw.lower() in haystack:
                    return raw
        return None

    def evaluate(self, req: PermissionRequest) -> Decision:
        denied = self.is_denylisted(req.preview)
        if denied:
            return Decision.DENY

        # bypass: trust everything except the denylist. User-requested.
        if self.mode == "bypass":
            return Decision.ALLOW

        if req.permission is Permission.SAFE:
            return Decision.ALLOW

        if self.mode == "auto":
            if req.permission is Permission.CAUTION:
                return Decision.ALLOW
            return Decision.ASK  # DANGEROUS always asks
        if self.mode == "safe":
            if req.permission is Permission.CAUTION:
                return Decision.ASK
            return Decision.DENY  # DANGEROUS refused outside explicit override
        # confirm (default)
        return Decision.ASK
```

## jarvis\plugins\base.py

```
"""Plugin / tool definitions.

A plugin is a Python module in this package that exposes a `register(registry)`
function. Inside, it adds `Tool` objects to the registry — usually built via
the `@tool(...)` decorator.

Each Tool:
  - has a JSON-schema-typed parameter spec
  - declares a Permission level
  - optionally provides a `preview` to display in the confirmation modal
  - has an async-or-sync handler

The orchestrator never calls the handler directly — it goes through
`Tool.invoke(args)` so all calls become awaitable.
"""
from __future__ import annotations

import asyncio
import inspect
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

from ..core.permissions import Permission

ToolHandler = Callable[..., Any | Awaitable[Any]]
PreviewFn = Callable[[dict[str, Any]], str]


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: ToolHandler
    permission: Permission = Permission.SAFE
    preview_fn: PreviewFn | None = None
    plugin: str = ""

    def preview(self, args: dict[str, Any]) -> str:
        if self.preview_fn:
            try:
                return self.preview_fn(args)
            except Exception:  # noqa: BLE001
                pass
        # default preview: name + truncated arg dump
        snippet = ", ".join(f"{k}={_short(v)}" for k, v in (args or {}).items())
        return f"{self.name}({snippet})"

    def validate_args(self, args: dict[str, Any] | None) -> dict[str, Any]:
        """Validate JSON tool arguments against the actual handler signature.

        Tool schemas guide the model, but the Python callable is the final
        contract. Never silently discard unknown arguments.
        """
        if args is None:
            args = {}
        if not isinstance(args, dict):
            raise TypeError(
                f"Invalid arguments for tool '{self.name}': expected an object, "
                f"got {type(args).__name__}."
            )
        invalid_keys = [key for key in args if not isinstance(key, str)]
        if invalid_keys:
            raise TypeError(
                f"Invalid arguments for tool '{self.name}': all argument names "
                "must be strings."
            )

        try:
            signature = inspect.signature(self.handler)
        except (TypeError, ValueError) as exc:
            raise TypeError(
                f"Cannot inspect the handler signature for tool '{self.name}'."
            ) from exc

        parameters = signature.parameters
        accepts_extra = any(
            param.kind is inspect.Parameter.VAR_KEYWORD
            for param in parameters.values()
        )
        accepted = {
            name
            for name, param in parameters.items()
            if param.kind in (
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY,
            )
        }

        unexpected = sorted(set(args) - accepted) if not accepts_extra else []
        missing = sorted(
            name
            for name, param in parameters.items()
            if param.kind in (
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY,
            )
            and param.default is inspect.Parameter.empty
            and name not in args
        )

        positional_only_required = sorted(
            name
            for name, param in parameters.items()
            if param.kind is inspect.Parameter.POSITIONAL_ONLY
            and param.default is inspect.Parameter.empty
        )

        problems: list[str] = []
        if unexpected:
            problems.append(
                "unexpected argument(s): " + ", ".join(unexpected)
            )
        if missing:
            problems.append("missing required argument(s): " + ", ".join(missing))
        if positional_only_required:
            problems.append(
                "handler has unsupported required positional-only parameter(s): "
                + ", ".join(positional_only_required)
            )

        if problems:
            accepted_text = ", ".join(sorted(accepted)) or "(none)"
            if accepts_extra:
                accepted_text += " (plus arbitrary keyword arguments)"
            raise TypeError(
                f"Invalid arguments for tool '{self.name}': "
                + "; ".join(problems)
                + f". Accepted named arguments: {accepted_text}."
            )

        return dict(args)

    async def invoke(self, args: dict[str, Any]) -> Any:
        validated_args = self.validate_args(args)
        result = self.handler(**validated_args)
        if inspect.isawaitable(result):
            return await result
        return result


@dataclass
class PluginInfo:
    name: str
    description: str
    permissions_needed: list[Permission] = field(default_factory=list)
    enabled: bool = True


def _short(v: Any, n: int = 80) -> str:
    s = repr(v)
    return s if len(s) <= n else s[: n - 3] + "..."


# Module-level registration used by @tool decorator
_PENDING: list[Tool] = []


def tool(
    name: str,
    description: str,
    parameters: dict[str, Any] | None = None,
    permission: Permission = Permission.SAFE,
    preview: PreviewFn | None = None,
):
    """Decorator that converts a function into a `Tool`. Plugins call
    `registry.add_pending(<plugin_name>)` after defining their @tool funcs
    to claim everything in the pending list for that plugin.
    """

    def deco(fn: ToolHandler) -> ToolHandler:
        t = Tool(
            name=name,
            description=description,
            parameters=parameters or {"type": "object", "properties": {}},
            handler=fn,
            permission=permission,
            preview_fn=preview,
        )
        _PENDING.append(t)
        # Return the raw function so other tools in the same plugin can call it
        # directly. The Tool object is captured in _PENDING and harvested by
        # `registry.add_pending(plugin_name)`.
        fn._tool = t  # type: ignore[attr-defined]
        return fn

    return deco


def consume_pending(plugin_name: str) -> list[Tool]:
    """Plugins call this in their `register()` to grab tools they defined."""
    global _PENDING
    items = list(_PENDING)
    _PENDING = []
    for t in items:
        t.plugin = plugin_name
    return items
```

## jarvis\plugins\registry.py

```
"""Plugin discovery + tool registry."""
from __future__ import annotations

import importlib
import logging
import pkgutil
from typing import Any

from ..config import Config
from . import base as _base
from .base import PluginInfo, Tool

log = logging.getLogger("jarvis.plugins")


class PluginRegistry:
    def __init__(self, cfg: Config, services: dict[str, Any] | None = None):
        self.cfg = cfg
        self._tools: dict[str, Tool] = {}
        self._plugins: dict[str, PluginInfo] = {}
        # services pulled in by plugins (memory, action log, etc.)
        self.services: dict[str, Any] = services or {}

    # ------------------------------------------------------------------
    def add(self, t: Tool) -> bool:
        """Register a tool without silently replacing an existing handler.

        Returns True when added (or when the exact same Tool is registered
        again), and False when a different tool already owns the name.
        """
        existing = self._tools.get(t.name)
        if existing is not None:
            if existing is t:
                return True
            log.error(
                "duplicate tool name '%s' from plugin '%s'; keeping existing "
                "handler from plugin '%s'",
                t.name,
                t.plugin or "(unknown)",
                existing.plugin or "(unknown)",
            )
            return False
        self._tools[t.name] = t
        return True

    def add_pending(self, plugin_name: str) -> None:
        for t in _base.consume_pending(plugin_name):
            self.add(t)

    def register_plugin(self, info: PluginInfo) -> None:
        self._plugins[info.name] = info

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def all_tools(self) -> list[Tool]:
        return list(self._tools.values())

    def plugins(self) -> list[PluginInfo]:
        return list(self._plugins.values())

    # ------------------------------------------------------------------
    def schemas(self) -> list[dict]:
        """JSON schemas suitable for OpenAI / Anthropic native tool calls."""
        return [
            {
                "name": t.name,
                "description": t.description,
                "parameters": t.parameters,
            }
            for t in self._tools.values()
        ]

    def documentation(self) -> str:
        lines: list[str] = []
        for t in self._tools.values():
            params = t.parameters.get("properties", {}) or {}
            sig = ", ".join(params.keys())
            lines.append(f"- {t.name}({sig}): {t.description}")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    def load_all(self) -> None:
        """Import every plugin enabled in config and call its register()."""
        from . import (  # noqa: F401  — ensures package loaded for pkgutil
            base as _b,
        )
        pkg = importlib.import_module("jarvis.plugins")
        prefix = pkg.__name__ + "."
        for mod_info in pkgutil.iter_modules(pkg.__path__):
            modname = mod_info.name
            if modname in {"__init__", "base", "registry"}:
                continue
            toggle = self.cfg.plugins.get(modname)
            if toggle is not None and not toggle.enabled:
                log.info("plugin '%s' disabled in config", modname)
                continue
            try:
                m = importlib.import_module(prefix + modname)
            except Exception as e:  # noqa: BLE001
                log.error("failed to import plugin '%s': %s", modname, e)
                continue
            if not hasattr(m, "register"):
                log.warning("plugin '%s' has no register(registry)", modname)
                continue
            try:
                m.register(self)
                log.info("plugin '%s' loaded", modname)
            except Exception as e:  # noqa: BLE001
                log.error("plugin '%s' register() failed: %s", modname, e)
```

## jarvis\plugins\file_tools.py

```
"""File system tools. Every write performs an automatic timestamped backup."""
from __future__ import annotations

import shutil
from pathlib import Path

from ..core.permissions import Permission
from ..utils import files as F
from ..utils.security import is_sensitive_path
from .base import PluginInfo, tool


def register(registry):
    cfg = registry.cfg
    backup_dir = cfg.abs_path(cfg.backups.dir)
    ignore = cfg.project.ignore_patterns
    # Restrict all file tools to the application/project directory by default.
    # resolve() also prevents symlink-based escapes from this boundary.
    allowed_root = Path(cfg.project_root).resolve()

    def _safe_path(raw: str) -> Path:
        candidate = F.expand(raw)
        try:
            candidate.relative_to(allowed_root)
        except ValueError as exc:
            raise PermissionError(
                f"Access denied: path is outside the NIGHT CITY workspace ({allowed_root})"
            ) from exc
        if is_sensitive_path(candidate):
            raise PermissionError(f"Access denied: sensitive file is protected ({candidate.name})")
        return candidate

    @tool(
        name="list_dir",
        description="List entries in a directory. Optional glob pattern + recursive flag.",
        permission=Permission.SAFE,
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "glob": {"type": "string", "default": "*"},
                "recursive": {"type": "boolean", "default": False},
            },
            "required": ["path"],
        },
    )
    def list_dir(path: str, glob: str = "*", recursive: bool = False) -> str:
        p = _safe_path(path)
        if not p.exists():
            return f"path does not exist: {p}"
        items = F.list_dir(p, glob=glob, recursive=recursive)
        lines = [f"{'D' if x.is_dir() else 'F'} {x.relative_to(p) if recursive else x.name}" for x in items]
        return "\n".join(lines[:500]) or "(empty)"

    @tool(
        name="read_file",
        description="Read a UTF-8 text file. Truncates to max_bytes.",
        permission=Permission.SAFE,
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "max_bytes": {"type": "integer", "default": 200000},
            },
            "required": ["path"],
        },
    )
    def read_file(path: str, max_bytes: int = 200000) -> str:
        p = _safe_path(path)
        if not p.exists():
            return f"path does not exist: {p}"
        if p.is_dir():
            return f"is a directory: {p}"
        return F.read_text(p, max_bytes=max_bytes)

    @tool(
        name="write_file",
        description="Write text to a file. Backs up the existing file first. Creates parent dirs.",
        permission=Permission.CAUTION,
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "content": {"type": "string"},
                "backup": {"type": "boolean", "default": True},
            },
            "required": ["path", "content"],
        },
        preview=lambda a: f"write {len(a.get('content','')):,} chars -> {a.get('path','')}",
    )
    def write_file(path: str, content: str, backup: bool = True) -> str:
        p = _safe_path(path)
        backed = None
        if backup and p.exists() and cfg.backups.enabled:
            backed = F.backup_file(p, backup_dir)
            F.prune_backups(backup_dir, keep=cfg.backups.keep_last)
        n = F.write_text(p, content)
        msg = f"wrote {n} chars to {p}"
        if backed:
            msg += f" (backup: {backed.name})"
        return msg

    @tool(
        name="append_file",
        description="Append text to a file. Creates the file if missing.",
        permission=Permission.CAUTION,
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "content": {"type": "string"},
            },
            "required": ["path", "content"],
        },
        preview=lambda a: f"append {len(a.get('content','')):,} chars -> {a.get('path','')}",
    )
    def append_file(path: str, content: str) -> str:
        p = _safe_path(path)
        backed = None
        if p.exists() and cfg.backups.enabled:
            backed = F.backup_file(p, backup_dir)
            F.prune_backups(backup_dir, keep=cfg.backups.keep_last)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("a", encoding="utf-8") as f:
            f.write(content)
        suffix = f" (backup: {backed.name})" if backed else ""
        return f"appended {len(content)} chars to {p}{suffix}"

    @tool(
        name="search_files",
        description="Search for a substring inside files under a root directory. Honors ignore patterns.",
        permission=Permission.SAFE,
        parameters={
            "type": "object",
            "properties": {
                "root": {"type": "string"},
                "query": {"type": "string"},
                "max_hits": {"type": "integer", "default": 100},
            },
            "required": ["root", "query"],
        },
    )
    def search_files(root: str, query: str, max_hits: int = 100) -> str:
        r = _safe_path(root)
        hits = F.search_in_files(r, query, ignore=ignore, max_hits=max_hits)
        if not hits:
            return f"no matches for '{query}' under {r}"
        return "\n".join(f"{h['path']}:{h['line']}: {h['text']}" for h in hits)

    @tool(
        name="mkdir",
        description="Create a directory (with parents).",
        permission=Permission.CAUTION,
        parameters={
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
        preview=lambda a: f"mkdir {a.get('path','')}",
    )
    def mkdir(path: str) -> str:
        p = _safe_path(path)
        p.mkdir(parents=True, exist_ok=True)
        return f"created {p}"

    @tool(
        name="copy",
        description="Copy a file or directory. Directories copy recursively.",
        permission=Permission.CAUTION,
        parameters={
            "type": "object",
            "properties": {
                "src": {"type": "string"},
                "dst": {"type": "string"},
            },
            "required": ["src", "dst"],
        },
        preview=lambda a: f"copy {a.get('src','')} -> {a.get('dst','')}",
    )
    def copy(src: str, dst: str) -> str:
        s, d = _safe_path(src), _safe_path(dst)
        if d.exists() and d.is_file() and cfg.backups.enabled:
            F.backup_file(d, backup_dir)
        if s.is_dir():
            if d.exists() and any(d.iterdir()):
                raise PermissionError("Refusing to merge-copy over a non-empty destination directory")
            shutil.copytree(s, d, dirs_exist_ok=True)
        else:
            d.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(s, d)
        return f"copied {s} -> {d}"

    @tool(
        name="move",
        description="Move/rename a file or directory.",
        permission=Permission.CAUTION,
        parameters={
            "type": "object",
            "properties": {
                "src": {"type": "string"},
                "dst": {"type": "string"},
            },
            "required": ["src", "dst"],
        },
        preview=lambda a: f"move {a.get('src','')} -> {a.get('dst','')}",
    )
    def move(src: str, dst: str) -> str:
        s, d = _safe_path(src), _safe_path(dst)
        if d.exists():
            if d.is_file() and cfg.backups.enabled:
                F.backup_file(d, backup_dir)
            else:
                raise PermissionError("Refusing to overwrite an existing directory destination")
        d.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(s), str(d))
        return f"moved {s} -> {d}"

    @tool(
        name="delete",
        description="Delete a file or directory. Backed up first if it's a file. DANGEROUS.",
        permission=Permission.DANGEROUS,
        parameters={
            "type": "object",
            "properties": {"path": {"type": "string"}, "recursive": {"type": "boolean", "default": False}},
            "required": ["path"],
        },
        preview=lambda a: f"DELETE {a.get('path','')}",
    )
    def delete(path: str, recursive: bool = False) -> str:
        p = _safe_path(path)
        if not p.exists():
            return f"does not exist: {p}"
        if p.is_file():
            if cfg.backups.enabled:
                F.backup_file(p, backup_dir)
            p.unlink()
            return f"deleted file {p}"
        if recursive:
            raise PermissionError("Recursive directory deletion is disabled until a verified directory-snapshot backup is configured")
        try:
            p.rmdir()
            return f"deleted empty directory {p}"
        except OSError as e:
            return f"refused: directory not empty (set recursive=true). {e}"

    @tool(
        name="stat",
        description="Show size, mtime, and type for a file or directory.",
        permission=Permission.SAFE,
        parameters={
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
    )
    def stat(path: str) -> str:
        p = _safe_path(path)
        if not p.exists():
            return f"does not exist: {p}"
        st = p.stat()
        kind = "dir" if p.is_dir() else "file"
        return f"{kind} {p} | size={st.st_size} | mtime={st.st_mtime}"

    registry.add_pending("file_tools")
    registry.register_plugin(PluginInfo(
        name="file_tools",
        description="Read/write/search files with automatic backups.",
        permissions_needed=[Permission.SAFE, Permission.CAUTION, Permission.DANGEROUS],
    ))
```

## jarvis\plugins\shell_tools.py

```
"""Shell command execution.

run_shell      -- generic command via cmd.exe (Windows) or sh (POSIX)
run_powershell -- PowerShell variant
which          -- locate an executable on PATH
env_var        -- read an environment variable (SAFE)
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path

from ..core.permissions import Permission
from ..utils.shell import run_command
from .base import PluginInfo, tool


def register(registry):
    cfg = registry.cfg
    memory = registry.services.get("memory")
    workspace = Path(cfg.project_root).resolve()

    def _safe_cwd(raw: str) -> str:
        candidate = Path(raw).expanduser().resolve() if raw else workspace
        try:
            candidate.relative_to(workspace)
        except ValueError as exc:
            raise PermissionError(
                f"Working directory is outside the NIGHT CITY workspace: {candidate}"
            ) from exc
        if not candidate.is_dir():
            raise NotADirectoryError(str(candidate))
        return str(candidate)

    def _safe_timeout(value: int) -> int:
        return max(1, min(int(value), 300))

    @tool(
        name="run_shell",
        description="Run a shell command. Returns stdout, stderr, return code. cwd is optional, defaults to project root.",
        permission=Permission.CAUTION,
        parameters={
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "Shell command line."},
                "cwd": {"type": "string", "description": "Working directory.", "default": ""},
                "timeout": {"type": "integer", "default": 60},
            },
            "required": ["command"],
        },
        preview=lambda a: f"shell> {a.get('command','')}",
    )
    async def run_shell(command: str, cwd: str = "", timeout: int = 60) -> str:
        target_cwd = _safe_cwd(cwd)
        res = await run_command(command, cwd=target_cwd, timeout=_safe_timeout(timeout))
        if memory is not None:
            memory.bump_command(command)
        return _format_result(res)

    @tool(
        name="run_powershell",
        description="Run a PowerShell command on Windows.",
        permission=Permission.CAUTION,
        parameters={
            "type": "object",
            "properties": {
                "command": {"type": "string"},
                "cwd": {"type": "string", "default": ""},
                "timeout": {"type": "integer", "default": 60},
            },
            "required": ["command"],
        },
        preview=lambda a: f"PS> {a.get('command','')}",
    )
    async def run_powershell(command: str, cwd: str = "", timeout: int = 60) -> str:
        target_cwd = _safe_cwd(cwd)
        res = await run_command(command, cwd=target_cwd, timeout=_safe_timeout(timeout), shell="powershell")
        if memory is not None:
            memory.bump_command(f"powershell: {command}")
        return _format_result(res)

    @tool(
        name="which",
        description="Locate an executable on PATH. Returns its absolute path or empty string.",
        permission=Permission.SAFE,
        parameters={
            "type": "object",
            "properties": {"name": {"type": "string"}},
            "required": ["name"],
        },
    )
    def which(name: str) -> str:
        return shutil.which(name) or ""

    @tool(
        name="env_var",
        description="Read an environment variable by name.",
        permission=Permission.SAFE,
        parameters={
            "type": "object",
            "properties": {"name": {"type": "string"}},
            "required": ["name"],
        },
    )
    def env_var(name: str) -> str:
        allowed = {"PATH", "PATHEXT", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "COMSPEC", "PYTHONPATH"}
        if name.upper() not in allowed:
            raise PermissionError("Access denied: environment variable is not on the safe allowlist")
        return os.environ.get(name.upper(), "")

    registry.add_pending("shell_tools")
    registry.register_plugin(PluginInfo(
        name="shell_tools",
        description="Shell + PowerShell execution, PATH lookup, env vars.",
        permissions_needed=[Permission.CAUTION],
    ))


def _format_result(res) -> str:
    lines = [f"$ {res.cmd}", f"cwd: {res.cwd}", f"returncode: {res.returncode}"]
    if res.timed_out:
        lines.append("TIMED OUT")
    if res.stdout:
        lines.append("--- stdout ---")
        lines.append(_clip(res.stdout, 4000))
    if res.stderr:
        lines.append("--- stderr ---")
        lines.append(_clip(res.stderr, 4000))
    return "\n".join(lines)


def _clip(s: str, n: int) -> str:
    return s if len(s) <= n else s[:n] + f"\n... [clipped, {len(s)} chars total]"
```

## jarvis\plugins\agent_backend_tools.py

```
"""Bridge to external agentic coding/OS backends.

Supports installed CLIs such as Claude Code, OpenCode, and Codex in their
non-interactive modes. This lets JARVIS delegate long-running implementation
goals to a dedicated agent runner while keeping the HUD as mission control.
"""
from __future__ import annotations

import asyncio
import os
import shutil
import time
import uuid
import zipfile
from pathlib import Path

from ..core.permissions import Permission
from ..utils.security import workspace_path
from .base import PluginInfo, tool


BACKENDS = {
    "aider": {
        "exe": "aider",
        "argv": lambda prompt, max_turns: [
            "aider", "--model", "ollama_chat/qwen2.5-coder:7b",
            "--message", prompt, "--no-auto-commits",
        ],
        "label": "Aider CLI",
    },
    "claude": {
        "exe": "claude",
        "argv": lambda prompt, max_turns: ["claude", "-p", "--max-turns", str(max_turns), prompt],
        "label": "Claude Code CLI",
    },
    "opencode": {
        "exe": "opencode",
        "argv": lambda prompt, max_turns: ["opencode", "-p", prompt, "-q"],
        "label": "OpenCode CLI",
    },
    "codex": {
        "exe": "codex",
        "argv": lambda prompt, max_turns: ["codex", "exec", "--skip-git-repo-check", prompt],
        "label": "Codex CLI",
    },
}

ALIASES = {
    "aider-chat": "aider",
    "claude-code": "claude",
    "claude_code": "claude",
    "claudecode": "claude",
    "open-code": "opencode",
    "open_code": "opencode",
    "openai-codex": "codex",
    "openai_codex": "codex",
}


def register(registry):
    cfg = registry.cfg

    @tool(
        name="agent_backend_status",
        description="Detect installed external agent CLIs that JARVIS can delegate goals to.",
        permission=Permission.SAFE,
        parameters={"type": "object", "properties": {}},
    )
    def agent_backend_status() -> str:
        rows = []
        preferred = _preferred_backend()
        for name, meta in BACKENDS.items():
            path = shutil.which(meta["exe"])
            status = "available" if path else "missing"
            marker = " (preferred)" if preferred == name else ""
            rows.append(f"- {name}: {status}{marker} {path or ''}".rstrip())
        rows.append("")
        rows.append("Set JARVIS_AGENT_BACKEND=aider|claude|opencode|codex to choose one.")
        return "\n".join(rows)

    @tool(
        name="agent_backend_run",
        description="Delegate a goal to an installed external agent CLI and return its output.",
        permission=Permission.DANGEROUS,
        parameters={
            "type": "object",
            "properties": {
                "goal": {"type": "string"},
                "backend": {"type": "string", "default": "auto"},
                "cwd": {"type": "string", "default": ""},
                "max_turns": {"type": "integer", "default": 20},
                "timeout": {"type": "integer", "default": 1800},
            },
            "required": ["goal"],
        },
        preview=lambda a: f"delegate goal to {a.get('backend','auto')}: {a.get('goal','')[:120]}",
    )
    async def agent_backend_run(
        goal: str,
        backend: str = "auto",
        cwd: str = "",
        max_turns: int = 20,
        timeout: int = 1800,
    ) -> str:
        selected = _select_backend(backend)
        if not selected:
            return (
                "No external agent backend is installed. Install one of:\n"
                "- Aider: python -m pip install aider-chat\n"
                "- Claude Code: npm install -g @anthropic-ai/claude-code\n"
                "- OpenCode: npm install -g opencode-ai\n"
                "- Codex CLI: npm install -g @openai/codex"
            )
        meta = BACKENDS[selected]
        command = meta["argv"](_backend_prompt(goal), max_turns)
        try:
            workdir = workspace_path(cwd or cfg.project_root, cfg.project_root)
        except PermissionError as exc:
            return str(exc)
        max_turns = max(1, min(int(max_turns), 30))
        timeout = max(10, min(int(timeout), 1800))
        if not workdir.exists() or not workdir.is_dir():
            return f"Working directory does not exist: {workdir}"

        snapshot = None
        if selected == "aider" and cfg.backups.enabled:
            try:
                snapshot = _snapshot_workspace(cfg.project_root, cfg.abs_path(cfg.backups.dir))
            except OSError as exc:
                return f"Aider was not started: workspace backup failed: {exc}"

        proc = await asyncio.create_subprocess_exec(
            *command,
            cwd=str(workdir),
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout)
        except asyncio.TimeoutError:
            proc.kill()
            await proc.communicate()
            return f"{meta['label']} timed out after {timeout}s."
        out = stdout.decode("utf-8", errors="replace")
        err = stderr.decode("utf-8", errors="replace")
        parts = [
            f"backend: {selected}",
            f"cwd: {workdir}",
            f"returncode: {proc.returncode}",
        ]
        if snapshot:
            parts.append(f"workspace backup: {snapshot}")
        if out.strip():
            parts += ["--- stdout ---", _clip(out)]
        if err.strip():
            parts += ["--- stderr ---", _clip(err)]
        return "\n".join(parts)

    # ─── Parallel-task swarm meta-tool ───────────────────────────────────
    # When the LLM sees a user request that splits cleanly into independent
    # sub-tasks (eg. "search news on X, find images of Y, generate a 3D
    # model of Z"), it can invoke this tool with a list of sub-calls and
    # JARVIS will fan them out concurrently through the orchestrator's
    # normal tool pipeline (permissions + hooks + media emit). Events from
    # each subagent are tagged with a swarm_id so the UI groups them.
    @tool(
        name="parallel_tasks",
        description=(
            "Run independent tool calls sequentially to protect local resources. Use only "
            "when the user's request decomposes into 2+ unrelated tasks "
            "(e.g. 'search news on X, get images of Y, weather in Z'). "
            "Pass a list of {label, tool, args} objects — JARVIS executes "
            "all of them at once via the swarm runner and streams their "
            "results into the Media Bay tagged per-subagent. ONE call per "
            "user request, NEVER nest. Prefer this over sequential tool "
            "calls when tasks are independent."
        ),
        permission=Permission.DANGEROUS,
        parameters={
            "type": "object",
            "properties": {
                "tasks": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": 8,
                    "items": {
                        "type": "object",
                        "properties": {
                            "label": {"type": "string", "description": "Short human-readable card title."},
                            "tool":  {"type": "string", "description": "Name of the tool to run."},
                            "args":  {"type": "object", "description": "Args object for the tool."},
                        },
                        "required": ["label", "tool", "args"],
                    },
                },
            },
            "required": ["tasks"],
        },
        preview=lambda a: (
            f"swarm × {len(a.get('tasks', []))}: "
            + ", ".join(t.get("label", t.get("tool", "?"))
                        for t in (a.get("tasks") or [])[:4])
        ),
    )
    async def parallel_tasks(tasks: list[dict]) -> str:
        # Lookup orchestrator lazily so the import doesn't cycle at module load.
        orch = registry.services.get("orchestrator")
        if orch is None:
            return "swarm unavailable: orchestrator not registered with plugin registry"
        from ..core.swarm import SwarmTask, run_swarm

        normalised: list[SwarmTask] = []
        for raw in tasks:
            try:
                label = str(raw.get("label") or raw.get("tool") or "subtask")[:64]
                tool_name = str(raw.get("tool", "")).strip()
                args = raw.get("args") or {}
                if not tool_name:
                    continue
                if not isinstance(args, dict):
                    continue
                normalised.append(SwarmTask(label=label, tool=tool_name, args=args))
            except Exception:  # noqa: BLE001
                continue

        if not normalised:
            return "swarm: no valid tasks parsed"

        # Drain swarm into the orchestrator's event stream via the active
        # progress reporter. parallel_tasks returns a summary; the real
        # per-task events flow via WS in real time.
        from ..core.task_progress import report as _progress
        ok = 0
        fail = 0
        lines: list[str] = []
        async for ev in run_swarm(orch, normalised, max_concurrency=1):
            # Surface every swarm event back to the user via the progress
            # channel; the WS layer already routes these to the chat info
            # feed. Tool-result events become summary rows.
            if ev.text:
                _progress(ev.text)
            from ..core.events import EventKind
            if ev.kind is EventKind.TOOL_RESULT:
                if ev.payload.get("ok") is False:
                    fail += 1
                    lines.append(f"✗ {ev.swarm_label}: {ev.text[:120]}")
                else:
                    ok += 1
                    lines.append(f"✓ {ev.swarm_label}: {ev.text[:120]}")

        head = f"⌬ Swarm finished — {ok} ok, {fail} failed."
        return head + ("\n" + "\n".join(lines) if lines else "")

    registry.add_pending("agent_backend_tools")
    registry.register_plugin(PluginInfo(
        name="agent_backend_tools",
        description="Delegates goals to external agent CLIs + the parallel_tasks swarm runner.",
        permissions_needed=[Permission.SAFE, Permission.CAUTION, Permission.DANGEROUS],
    ))


def _snapshot_workspace(project_root: Path, backup_root: Path) -> Path:
    """Create a pre-edit ZIP snapshot without secrets, caches, or prior backups."""
    root = Path(project_root).resolve()
    destination_dir = Path(backup_root).resolve() / "agent_snapshots"
    destination_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    archive = destination_dir / f"workspace-{stamp}-{uuid.uuid4().hex[:8]}.zip"
    excluded_dirs = {
        ".git", ".venv", "venv", "node_modules", "__pycache__",
        ".pytest_cache", ".mypy_cache", ".ruff_cache", "agent_snapshots", "backups",
    }
    secret_names = {".env", ".env.local", ".env.production", "secrets.txt", "credentials.json"}
    secret_suffixes = {".pem", ".key", ".p12", ".pfx"}
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in root.rglob("*"):
            rel = path.relative_to(root)
            if any(part.lower() in excluded_dirs for part in rel.parts):
                continue
            if any(part.lower() in secret_names for part in rel.parts):
                continue
            if path.name.lower() in secret_names or path.name.lower().startswith(".env.") or path.suffix.lower() in secret_suffixes:
                continue
            if path.is_file() and not path.is_symlink():
                zf.write(path, rel.as_posix())
    return archive


def _preferred_backend() -> str:
    return _normalize_backend(os.environ.get("JARVIS_AGENT_BACKEND", "auto"))


def _select_backend(requested: str) -> str | None:
    wanted = _normalize_backend(requested or "auto")
    if wanted == "auto":
        preferred = _preferred_backend()
        if preferred in BACKENDS and shutil.which(BACKENDS[preferred]["exe"]):
            return preferred
        for name, meta in BACKENDS.items():
            if shutil.which(meta["exe"]):
                return name
        return None
    if wanted in BACKENDS and shutil.which(BACKENDS[wanted]["exe"]):
        return wanted
    return None


def _normalize_backend(name: str) -> str:
    cleaned = (name or "auto").lower().strip().replace(" ", "-")
    return ALIASES.get(cleaned, cleaned)


def _backend_prompt(goal: str) -> str:
    return (
        "You are running as the external backend for JARVIS_LOCAL on the user's Windows PC. "
        "Complete the requested goal end-to-end in the current project directory. "
        "Inspect before editing, preserve unrelated user changes, run relevant checks, "
        "and stop only when the goal is handled or a concrete blocker remains.\n\n"
        f"Goal:\n{goal.strip()}"
    )


def _clip(text: str, limit: int = 12000) -> str:
    return text if len(text) <= limit else text[:limit] + f"\n... [clipped, {len(text)} chars total]"
```

## jarvis\agents\base.py

```
"""Agent base class.

An Agent is a *persona* the orchestrator can switch to. It supplies:
  - a `name`
  - a `description` shown in the UI
  - a system-prompt addendum that biases the brain toward its domain
  - an optional `tool_allowlist` restricting which tools are exposed
    (`None` means unrestricted; `[]` means no tools)

Agents are lightweight by design — the heavy lifting still happens in the
orchestrator's brain/tool loop. This keeps the architecture composable
without duplicating the inference plumbing per agent.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Agent:
    name: str
    description: str
    system_prompt: str = ""
    # None = unrestricted; an empty list = no tools. Keeping these states
    # distinct is essential for planning/review-only roles.
    tool_allowlist: list[str] | None = None

    def applies_to(self, tool_name: str) -> bool:
        if self.tool_allowlist is None:
            return True
        return tool_name in self.tool_allowlist


class AgentRegistry:
    def __init__(self) -> None:
        self._agents: dict[str, Agent] = {}

    def add(self, a: Agent) -> None:
        self._agents[a.name] = a

    def get(self, name: str) -> Agent | None:
        return self._agents.get(name)

    def list(self) -> list[Agent]:
        return list(self._agents.values())

    def names(self) -> list[str]:
        return list(self._agents.keys())
```

## jarvis\agents\manager.py

```
from .base import Agent


class ManagerAgent(Agent):
    def __init__(self) -> None:
        super().__init__(
            name="manager",
            description="Coordinates the task, selects only registered specialist roles, and tracks dependencies.",
            system_prompt=(
                "You are MANAGER, the task coordinator. Break the request into "
                "clear steps, assign work only to roles present in the live agent "
                "registry, respect dependencies, and report which steps actually ran. "
                "Never invent agents, tool calls, results, or completion status. "
                "Ask for approval before any action requiring permission."
            ),
            tool_allowlist=[],  # coordination/review is reasoning-only
        )
```

## jarvis\main.py

```
"""Entry point: load config, wire services, launch FastAPI server."""
from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

# Force UTF-8 stdout on Windows so the banner renders without cp1252 errors.
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    except Exception:  # noqa: BLE001
        pass

# Cut PyTorch CUDA fragmentation. MUST be set before torch is first imported
# anywhere in the process — heavy models (FLUX, Whisper, SF3D) cycle in/out
# of VRAM and the default allocator fragments enough to OOM at 16 GB.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

from .agents import build_default_registry
from .config import load_config
from .core.brain import LLMBrain
from .core.hooks import HookRegistry
from .core.logger import ActionLog, setup_logging
from .core.memory import Memory
from .core.orchestrator import Orchestrator
from .core.permissions import PermissionManager
from .plugins.registry import PluginRegistry

PROJECT_ROOT = Path(__file__).resolve().parent.parent
WEB_DIST = PROJECT_ROOT / "web" / "dist"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="night-city", description="NIGHT CITY — local AI desktop assistant")
    p.add_argument("--config", "-c", help="Path to config.yaml", default=None)
    p.add_argument("--host", default="127.0.0.1", help="HTTP bind host (default 127.0.0.1)")
    p.add_argument("--port", type=int, default=7341, help="HTTP bind port (default 7341)")
    p.add_argument("--check", action="store_true", help="Boot, log diagnostics, then exit (no server)")
    p.add_argument("--no-browser", action="store_true", help="Don't auto-open the browser")
    return p.parse_args(argv)


def build_services(cfg_path: str | None):
    cfg = load_config(cfg_path)
    logger = setup_logging(cfg)
    actions = ActionLog(cfg)
    memory = Memory(cfg)
    permissions = PermissionManager(cfg)
    brain = LLMBrain(cfg)

    # ULTIMATE: semantic long-term memory. Flag-gated and fully optional —
    # any failure (missing numpy, no embeddings endpoint) degrades to the
    # baseline keyword memory without breaking boot.
    semantic = None
    _ult = getattr(cfg, "ultimate", None)
    if _ult is not None and _ult.enabled and _ult.semantic_memory:
        try:
            from .core.embeddings import EmbeddingClient
            from .core.semantic_memory import SemanticMemory
            semantic = SemanticMemory(cfg, EmbeddingClient(cfg))
            logger.info("semantic memory online — %d facts stored", semantic.count())
        except Exception as e:  # noqa: BLE001
            logger.warning("semantic memory disabled: %s", e)
            semantic = None

    services = {
        "cfg": cfg,
        "memory": memory,
        "permissions": permissions,
        "actions": actions,
        "brain": brain,
        "semantic": semantic,
    }
    registry = PluginRegistry(cfg, services=services)
    registry.load_all()

    hooks = HookRegistry()
    agents = build_default_registry(cfg)
    orchestrator = Orchestrator(
        cfg=cfg,
        brain=brain,
        registry=registry,
        memory=memory,
        permissions=permissions,
        actions=actions,
        hooks=hooks,
        semantic=semantic,
        agents=agents,
    )
    # Expose the orchestrator back to plugins (specifically the parallel_tasks
    # swarm tool, which fans calls out through orchestrator._invoke_tool).
    registry.services["orchestrator"] = orchestrator

    return cfg, logger, brain, registry, memory, permissions, actions, orchestrator, agents


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg, logger, brain, registry, memory, perms, actions, orch, agents = build_services(args.config)

    logger.info("NIGHT CITY booting — provider=%s model=%s endpoint=%s",
                cfg.model.provider, cfg.model.model, cfg.model.endpoint)
    logger.info("plugins=%s tools=%s agents=%s",
                len(registry.plugins()), len(registry.all_tools()), len(agents.list()))

    if args.check:
        print(f"[ok] config loaded from {cfg.project_root}")
        print(f"[ok] plugins: {[p.name for p in registry.plugins()]}")
        print(f"[ok] tools  : {len(registry.all_tools())}")
        print(f"[ok] agents : {agents.names()}")
        print(f"[ok] model  : {cfg.model.provider} :: {cfg.model.model} @ {cfg.model.endpoint}")
        print(f"[ok] memory : {memory.path}")
        print(f"[ok] web dist exists: {WEB_DIST.exists()}")
        return 0

    # Import here so --check works even if FastAPI/uvicorn not installed yet
    import uvicorn
    from .server.app import create_app

    app = create_app(
        cfg=cfg,
        orchestrator=orch,
        registry=registry,
        memory=memory,
        agents=agents,
        web_dist=WEB_DIST if WEB_DIST.exists() else None,
    )

    url = f"http://{args.host}:{args.port}"
    print()
    print("  ╔════════════════════════════════════════════════════════╗")
    print(f"  ║   J . A . R . V . I . S .   online at  {url:<14}     ║")
    print("  ╚════════════════════════════════════════════════════════╝")
    print(f"   model     : {cfg.model.provider} :: {cfg.model.model}")
    print(f"   endpoint  : {cfg.model.endpoint}")
    print(f"   frontend  : {'built (served)' if WEB_DIST.exists() else 'dev mode (run `cd web && npm run dev`)'}")
    print(f"   ws        : ws://{args.host}:{args.port}/ws")
    print()

    if not args.no_browser and WEB_DIST.exists():
        import threading
        import time
        import webbrowser

        def _open():
            time.sleep(0.8)
            try:
                webbrowser.open(url)
            except Exception:  # noqa: BLE001
                pass

        threading.Thread(target=_open, daemon=True).start()

    uvicorn.run(app, host=args.host, port=args.port, log_level="info", access_log=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

## jarvis\config.py

```
"""Configuration loader.

Reads `config.yaml` from the project root, merges in environment variables
from `.env`, validates with Pydantic, and exposes a typed `Config` object.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, field_validator

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.yaml"
DEFAULT_ENV_PATH = PROJECT_ROOT / ".env"


class ModelConfig(BaseModel):
    provider: str = "openai_compatible"
    endpoint: str = "http://localhost:1234/v1"
    model: str = "local-model"
    api_key_env: str = "LLM_API_KEY"
    temperature: float = 0.3
    max_tokens: int = 4096
    request_timeout_seconds: int = 120
    native_tool_calls: bool = False
    reasoning_effort: str | None = None
    # Anti-repetition — light touch. Higher values degrade fluency and can
    # paradoxically push the model into longer loops. Ollama already
    # auto-translates `frequency_penalty` → repeat_penalty internally, so
    # we DO NOT also pass an `options.repeat_penalty` (double-penalty was
    # the cause of stream lag).
    frequency_penalty: float = 0.2
    presence_penalty: float = 0.0
    # Legacy Ollama-style repeat penalty. Kept for backward compat with any
    # cached bytecode that still references it; current brain.py does not
    # send it (frequency_penalty is auto-translated by Ollama server-side).
    repeat_penalty: float = 1.0

    @property
    def api_key(self) -> str:
        return os.environ.get(self.api_key_env, "")


class ImageModelConfig(BaseModel):
    selected: str = "flux2-klein"


class PermissionsConfig(BaseModel):
    mode: str = "confirm"
    denylist: list[str] = Field(default_factory=list)


class UIConfig(BaseModel):
    theme: str = "jarvis"
    emoji: bool = True
    show_status_bar: bool = True
    refresh_interval_ms: int = 1500


class MemoryConfig(BaseModel):
    db_path: str = "data/memory.db"
    auto_remember_user_preferences: bool = True


class LoggingConfig(BaseModel):
    level: str = "INFO"
    file: str = "data/logs/jarvis.log"
    action_log: str = "data/logs/actions.jsonl"


class BackupConfig(BaseModel):
    enabled: bool = True
    dir: str = "data/backups"
    keep_last: int = 50


class CodeExecConfig(BaseModel):
    max_retries: int = 3
    timeout_seconds: int = 60
    workdir: str = "data/sandbox"
    allowed_runtimes: list[str] = Field(default_factory=lambda: ["python", "node"])


class ProjectConfig(BaseModel):
    watch_dirs: list[str] = Field(default_factory=list)
    ignore_patterns: list[str] = Field(default_factory=list)


class PluginToggle(BaseModel):
    model_config = ConfigDict(extra="allow")
    enabled: bool = False
    provider: str | None = None


class AssistantConfig(BaseModel):
    name: str = "NIGHT CITY"
    persona: str = "Ты — NIGHT CITY, локальный ИИ-ассистент. Отвечай по-русски, точно и честно."


class MissionConfig(BaseModel):
    enabled: bool = False
    project_path: str = ""


class UltimateConfig(BaseModel):
    """Master switch + per-feature toggles for the ULTIMATE upgrade.

    Every subsystem added by the upgrade checks its flag here, so the whole
    thing can be reversed at runtime by editing config.yaml — no git needed.
    Set `enabled: false` to fall back to baseline JARVIS behaviour entirely.
    """
    enabled: bool = True

    # — Intelligence —
    semantic_memory: bool = True
    embed_model: str = "text-embedding-3-small"
    # Blank → reuse the main model endpoint. Point elsewhere (e.g. a local
    # Ollama/LM-Studio embeddings server) to decouple embeddings from chat.
    embed_endpoint: str = ""
    recall_k: int = 5
    recall_min_score: float = 0.22
    auto_remember: bool = True
    context_compaction: bool = True
    compaction_trigger_messages: int = 28
    compaction_keep_recent: int = 12
    autonomous_planning: bool = True
    plan_min_chars: int = 60          # only plan for non-trivial requests

    # — Intuitive —
    proactive_suggestions: bool = True

    # — Gorgeous (frontend reads these via /health) —
    reactive_visuals: bool = True


class VoiceConfig(BaseModel):
    wake_word: str = "Привет, NIGHT CITY"

    @field_validator("wake_word")
    @classmethod
    def normalize_wake_word(cls, value: str) -> str:
        value = " ".join(value.split())
        if not value:
            raise ValueError("wake_word must not be blank")
        return value

    provider: str = "auto"  # auto | piper | edge_tts | nvidia_riva
    edge_voice: str = "en-GB-ThomasNeural"
    edge_rate: str = "-6%"
    edge_pitch: str = "+0Hz"
    # Piper (community JARVIS model, closest to Paul Bettany)
    piper_enabled: bool = False
    piper_model: str = "data/voices/ru_RU-irina-medium.onnx"
    piper_speaker: int = 0
    piper_length_scale: float = 1.32
    piper_noise_scale: float = 0.55
    piper_noise_w_scale: float = 0.72
    piper_volume: float = 1.15
    riva_enabled: bool = False
    riva_server: str = "localhost:50051"
    riva_voice: str = "English-US.Female-1"
    riva_language_code: str = "en-US"
    riva_sample_rate_hz: int = 44100
    nvidia_waveglow_model_url: str = (
        "https://catalog.ngc.nvidia.com/orgs/nvidia/teams/tlt-jarvis/"
        "models/speechsynthesis_waveglow?version=deployable_v1.0"
    )


class Config(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True, protected_namespaces=())

    A: AssistantConfig = Field(default_factory=AssistantConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    image_model: ImageModelConfig = Field(default_factory=ImageModelConfig)
    permissions: PermissionsConfig = Field(default_factory=PermissionsConfig)
    ui: UIConfig = Field(default_factory=UIConfig)
    memory: MemoryConfig = Field(default_factory=MemoryConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    backups: BackupConfig = Field(default_factory=BackupConfig)
    code_execution: CodeExecConfig = Field(default_factory=CodeExecConfig)
    project: ProjectConfig = Field(default_factory=ProjectConfig)
    plugins: dict[str, PluginToggle] = Field(default_factory=dict)
    agents: dict[str, PluginToggle] = Field(default_factory=dict)
    mission: MissionConfig = Field(default_factory=MissionConfig)
    voice: VoiceConfig = Field(default_factory=VoiceConfig)
    ultimate: UltimateConfig = Field(default_factory=UltimateConfig)

    project_root: Path = PROJECT_ROOT

    def abs_path(self, rel: str) -> Path:
        p = Path(rel)
        return p if p.is_absolute() else (self.project_root / p)


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in override.items():
        if k in out and isinstance(out[k], dict) and isinstance(v, dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path: Path | None = None) -> Config:
    if DEFAULT_ENV_PATH.exists():
        load_dotenv(DEFAULT_ENV_PATH)

    cfg_path = path or DEFAULT_CONFIG_PATH
    if not cfg_path.exists():
        return Config()

    with cfg_path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    return Config(**raw)
```

## tests\test_tool_contracts.py

```
"""Regression tests for strict tool argument validation and registry safety."""
import asyncio

import pytest

from jarvis.core.permissions import Permission
from jarvis.plugins.base import Tool
from jarvis.plugins.registry import PluginRegistry


def test_tool_rejects_unexpected_function_name_argument():
    called = False

    def list_tools():
        nonlocal called
        called = True
        return "ok"

    tool = Tool(
        name="list_tools",
        description="List tools",
        parameters={"type": "object", "properties": {}},
        handler=list_tools,
        permission=Permission.SAFE,
    )

    with pytest.raises(TypeError, match="unexpected argument.*function_name"):
        asyncio.run(tool.invoke({"function_name": "list_tools"}))

    assert called is False


def test_tool_accepts_no_argument_handler():
    tool = Tool(
        name="list_tools",
        description="List tools",
        parameters={"type": "object", "properties": {}},
        handler=lambda: "ok",
        permission=Permission.SAFE,
    )

    assert asyncio.run(tool.invoke({})) == "ok"


def test_tool_reports_missing_required_arguments():
    def lookup(query: str, limit: int = 5):
        return f"{query}:{limit}"

    tool = Tool(
        name="lookup",
        description="Lookup",
        parameters={
            "type": "object",
            "properties": {"query": {"type": "string"}, "limit": {"type": "integer"}},
            "required": ["query"],
        },
        handler=lookup,
        permission=Permission.SAFE,
    )

    with pytest.raises(TypeError, match="missing required argument.*query"):
        asyncio.run(tool.invoke({"limit": 2}))


def test_tool_allows_arbitrary_kwargs_when_handler_declares_them():
    def flexible(query: str, **kwargs):
        return query, kwargs

    tool = Tool(
        name="flexible",
        description="Flexible",
        parameters={"type": "object", "properties": {}},
        handler=flexible,
        permission=Permission.SAFE,
    )

    assert asyncio.run(tool.invoke({"query": "hello", "extra": 1})) == (
        "hello",
        {"extra": 1},
    )


def test_registry_does_not_overwrite_existing_tool_name():
    registry = PluginRegistry.__new__(PluginRegistry)
    registry._tools = {}

    original = Tool(
        name="duplicate",
        description="Original",
        parameters={"type": "object", "properties": {}},
        handler=lambda: "original",
        permission=Permission.SAFE,
        plugin="plugin_a",
    )
    duplicate = Tool(
        name="duplicate",
        description="Replacement",
        parameters={"type": "object", "properties": {}},
        handler=lambda: "replacement",
        permission=Permission.SAFE,
        plugin="plugin_b",
    )

    assert registry.add(original) is True
    assert registry.add(duplicate) is False
    assert registry.get("duplicate") is original
```

## tests\test_night_city_hardening.py

```
import asyncio
import zipfile
from pathlib import Path

from jarvis.plugins.agent_backend_tools import BACKENDS, _snapshot_workspace
from jarvis.utils.shell import run_argv


def test_aider_backend_uses_local_coder_and_disables_auto_commits():
    argv = BACKENDS["aider"]["argv"]("inspect and fix tests", 5)
    assert argv[0] == "aider"
    assert "ollama_chat/qwen2.5-coder:7b" in argv
    assert "--no-auto-commits" in argv
    assert "--yes-always" not in argv


def test_agent_snapshot_excludes_secrets_and_generated_dirs(tmp_path):
    project = tmp_path / "project"
    (project / "jarvis").mkdir(parents=True)
    (project / "jarvis" / "main.py").write_text("print('ok')", encoding="utf-8")
    (project / "node_modules" / "pkg").mkdir(parents=True)
    (project / "node_modules" / "pkg" / "index.js").write_text("bad", encoding="utf-8")
    (project / ".env").write_text("SECRET=x", encoding="utf-8")
    (project / ".env.development").write_text("SECRET=y", encoding="utf-8")
    (project / "private.pem").write_text("PRIVATE KEY", encoding="utf-8")
    (project / "data" / "backups").mkdir(parents=True)
    (project / "data" / "backups" / "old.zip").write_text("backup", encoding="utf-8")

    archive = _snapshot_workspace(project, tmp_path / "backup-root")
    with zipfile.ZipFile(archive) as zf:
        names = set(zf.namelist())
    assert "jarvis/main.py" in names
    assert not any("node_modules" in n for n in names)
    assert not any(".env" in n for n in names)
    assert not any(n.endswith(".pem") for n in names)
    assert not any("backups/" in n for n in names)


def test_run_argv_does_not_interpret_shell_metacharacters(tmp_path):
    marker = tmp_path / "should_not_exist.txt"
    payload = f"hello; touch {marker}"

    async def run():
        import sys
        return await run_argv(
            [sys.executable, "-c", "import sys; print(sys.argv[1])", payload],
            cwd=tmp_path,
            timeout=10,
        )

    result = asyncio.run(run())
    assert result.returncode == 0
    assert result.stdout.strip() == payload
    assert not marker.exists()
```

## web\package.json

```
{
  "name": "night-city-web",
  "private": true,
  "version": "0.2.0",
  "type": "module",
  "scripts": {
    "test": "node --test tests/wakeWord.test.mjs",
    "dev": "vite",
    "build": "tsc -b && vite build",
    "preview": "vite preview"
  },
  "dependencies": {
    "@react-three/drei": "^9.114.0",
    "@react-three/fiber": "^8.17.10",
    "framer-motion": "^11.11.0",
    "react": "^18.3.1",
    "react-dom": "^18.3.1",
    "three": "^0.169.0",
    "zustand": "^5.0.0"
  },
  "devDependencies": {
    "@types/node": "^25.9.1",
    "@types/react": "^18.3.11",
    "@types/react-dom": "^18.3.0",
    "@types/three": "^0.169.0",
    "@vitejs/plugin-react": "^4.3.2",
    "autoprefixer": "^10.4.20",
    "postcss": "^8.4.47",
    "tailwindcss": "^3.4.13",
    "typescript": "^5.6.2",
    "vite": "^5.4.8"
  }
}
```

## web\vite.config.ts

```
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

const apiTarget = process.env.JARVIS_API ?? "http://127.0.0.1:7341";

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      "/api": { target: apiTarget, changeOrigin: true },
      "/ws":  { target: apiTarget, ws: true, changeOrigin: true },
    },
  },
  build: {
    outDir: "dist",
    sourcemap: false,
    target: "es2020",
  },
});
```

## web\src\lib\ws.ts

```
import { nextId, useStore } from "./store";
import { speak } from "./voice";

type WSMessage = Record<string, any>;

class JarvisWS {
  private ws: WebSocket | null = null;
  private url: string;
  private reconnectTimer: number | null = null;
  private listeners: Set<(m: WSMessage) => void> = new Set();

  constructor(url?: string) {
    const proto = location.protocol === "https:" ? "wss:" : "ws:";
    this.url = url ?? `${proto}//${location.host}/ws`;
  }

  connect() {
    if (this.ws && (this.ws.readyState === WebSocket.OPEN || this.ws.readyState === WebSocket.CONNECTING)) {
      return;
    }
    try {
      this.ws = new WebSocket(this.url);
    } catch (e) {
      console.error("ws connect failed", e);
      this.scheduleReconnect();
      return;
    }
    this.ws.onopen = () => {
      useStore.getState().setConnected(true);
      this.send({ type: "ping" });
    };
    this.ws.onclose = () => {
      useStore.getState().setConnected(false);
      this.scheduleReconnect();
    };
    this.ws.onerror = () => {
      // close handler will fire
    };
    this.ws.onmessage = (ev) => {
      try {
        const msg = JSON.parse(ev.data);
        this.dispatch(msg);
      } catch (e) {
        console.warn("bad ws message", ev.data);
      }
    };
  }

  private scheduleReconnect() {
    if (this.reconnectTimer != null) return;
    this.reconnectTimer = window.setTimeout(() => {
      this.reconnectTimer = null;
      this.connect();
    }, 1500);
  }

  send(msg: WSMessage) {
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      this.ws.send(JSON.stringify(msg));
    }
  }

  subscribe(fn: (m: WSMessage) => void) {
    this.listeners.add(fn);
    return () => this.listeners.delete(fn);
  }

  private streamingId: string | null = null;
  private taskChatId: string | null = null;

  /** Mirror a swarm-tagged event into the SwarmRun store entry. */
  private handleSwarmEvent(m: WSMessage) {
    const sid: string | undefined = m.swarm_id;
    if (!sid) return;
    const runId = sid.split(":")[0];
    const st = useStore.getState();
    if (m.type === "task_start") {
      st.updateSwarmTask(runId, sid, { status: "running", preview: m.text });
    } else if (m.type === "tool_proposed") {
      st.updateSwarmTask(runId, sid, {
        status: "running",
        tool: m.tool,
        preview: m.preview,
      });
    } else if (m.type === "task_progress") {
      st.updateSwarmTask(runId, sid, { preview: m.text });
    } else if (m.type === "tool_result") {
      st.updateSwarmTask(runId, sid, {
        status: m.ok ? "ok" : "fail",
        result: m.text,
        endedAt: Date.now(),
      });
    } else if (m.type === "task_end") {
      // task_end fires for whichever tool completed; the result may already
      // be set. Only mark fail if explicitly ok=false.
      if (m.ok === false) {
        st.updateSwarmTask(runId, sid, { status: "fail", endedAt: Date.now() });
      }
    } else if (m.type === "error") {
      st.updateSwarmTask(runId, sid, {
        status: "fail",
        result: m.text,
        endedAt: Date.now(),
      });
    }
  }

  private dispatch(m: WSMessage) {
    const st = useStore.getState();
    // ── Swarm event routing ────────────────────────────────────────────
    // Every backend event from a parallel_tasks subagent carries swarm_id
    // ("<run_id>:<index>") and swarm_label. We mirror the event into the
    // SwarmRun store entry so the SwarmPanel shows per-task progress in
    // real time, in ADDITION to letting the original event also flow
    // through the normal handlers below (so media still lands in hubs).
    if (m.swarm_id) {
      this.handleSwarmEvent(m);
    }
    // The swarm dispatch announcement creates the run record.
    if (m.type === "info" && m.swarm === true && Array.isArray(m.tasks)) {
      const runId: string = (m.swarm_run_id as string) || nextId();
      st.startSwarm({
        id: runId,
        ts: Date.now(),
        active: true,
        tasks: (m.tasks as { id: string; label: string; tool: string }[]).map((t) => ({
          id: t.id,
          label: t.label,
          tool: t.tool,
          status: "pending",
          startedAt: Date.now(),
        })),
      });
    }
    if (m.type === "info" && m.swarm === true && Array.isArray(m.summary)) {
      // Final summary marker — flip the run to inactive.
      const runId: string | undefined = m.swarm_run_id;
      if (runId) st.finishSwarm(runId);
    }

    switch (m.type) {
      case "pong":
        break;
      case "info":
        st.pushChat({ id: nextId(), role: "info", text: m.text, ts: Date.now() });
        break;
      case "error":
        st.pushChat({ id: nextId(), role: "error", text: m.text, ts: Date.now() });
        st.setOrb("idle");
        break;
      case "user":
        // already pushed locally — but we still respect server echo if needed
        break;
      case "assistant":
        if (this.streamingId) {
          // Stream finished — replace partial with clean final text.
          st.finalizeChat(this.streamingId, m.text);
          this.streamingId = null;
        } else {
          st.pushChat({ id: nextId(), role: "assistant", text: m.text, ts: Date.now() });
        }
        st.setOrb("speaking");
        setTimeout(() => {
          if (useStore.getState().orbState === "speaking") useStore.getState().setOrb("idle");
        }, 2500);
        break;
      case "stream_begin": {
        const id = nextId();
        this.streamingId = id;
        st.pushChat({ id, role: "assistant", text: "", ts: Date.now(), streaming: true });
        st.setOrb("speaking");
        break;
      }
      case "stream_delta":
        if (this.streamingId && typeof m.text === "string") {
          st.appendChatText(this.streamingId, m.text);
        }
        break;
      case "stream_end":
        if (this.streamingId) {
          st.finalizeChat(this.streamingId);
          // keep id so a follow-up `assistant` (clean final) can replace text
        }
        break;
      case "thinking":
        st.setOrb("thinking");
        break;
      case "tool_proposed":
        st.pushTool({
          id: nextId(),
          tool: m.tool,
          permission: m.permission,
          preview: m.preview,
          args: m.args || {},
          status: "proposed",
          ts: Date.now(),
        });
        break;
      case "task_start":
        {
          // text comes as "<tool>: <preview>"
          const toolName = (m.text || "").split(":")[0].trim();
          const tools = useStore.getState().tools.slice().reverse();
          const target = tools.find((t) => t.tool === toolName && t.status === "proposed");
          if (target) {
            st.updateTool(target.id, { status: "running", preview: m.text });
          } else {
            st.pushTool({
              id: nextId(),
              tool: toolName,
              permission: "safe",
              preview: m.text,
              args: {},
              status: "running",
              ts: Date.now(),
            });
          }
          // Friendly voice announcement for long / background tasks
          const TASK_ANNOUNCE: Record<string, string> = {
            image_generate:  "Generating image now, sir. Stand by…",
            image_to_3d:     "Converting image to 3D model, sir. This will take a moment…",
            text_to_3d:      "Generating 3D model from text, sir. Stand by…",
            web_search:      "Searching the web, sir…",
            image_search:    "Searching for images, sir…",
            video_search:    "Searching for videos, sir…",
            browser_open:    "Opening page, sir…",
            run_shell:       "Running command, sir…",
            shell:           "Running command, sir…",
            search_memory:   "Searching memory, sir…",
            memory_galaxy:   "Building memory map, sir…",
          };
          const msg = TASK_ANNOUNCE[toolName];
          if (msg) {
            this.taskChatId = nextId();
            st.pushChat({ id: this.taskChatId, role: "info", text: msg, ts: Date.now() });
            // Speak the announcement so JARVIS confirms it audibly. Honours
            // the global voiceEnabled toggle; mic auto-mutes during TTS via
            // the existing onTtsStart hook so we don't transcribe ourselves.
            speak(msg);
          }
        }
        break;
      case "task_progress": {
        const progressText = m.text || "";
        if (this.taskChatId) {
          st.updateChat(this.taskChatId, progressText);
        } else {
          st.pushChat({ id: nextId(), role: "info", text: progressText, ts: Date.now() });
        }
        break;
      }
      case "task_end": {
        // mark most recent running tool with this name as ok/fail
        const tools = useStore.getState().tools.slice().reverse();
        const target = tools.find((t) => t.status === "running");
        if (target) st.updateTool(target.id, { status: m.ok ? "ok" : "fail" });
        this.taskChatId = null;
        break;
      }
      case "tool_result": {
        const tools = useStore.getState().tools.slice().reverse();
        const target = tools.find((t) => t.tool === m.tool && (t.status === "running" || t.status === "proposed"));
        if (target) {
          st.updateTool(target.id, {
            status: m.ok ? "ok" : "fail",
            result: m.text,
            duration_s: m.duration_s,
          });
        }
        // Live-tick the plan checklist as each tool resolves successfully.
        if (m.ok) st.advancePlan();
        break;
      }
      case "media": {
        const items = Array.isArray(m.items) ? m.items : [];
        const kind = (m.kind || "search") as any;
        const card: any = {
          id: nextId(),
          kind,
          items,
          summary: m.summary || "",
          tool: m.tool,
          query: m.args?.query || m.args?.url,
          ts: Date.now(),
          expanded: kind === "page" ? 0 : null,
        };
        if (kind === "galaxy") {
          card.galaxy = { nodes: items, clusters: m.clusters || [] };
        }
        st.pushMedia(card);
        break;
      }
      case "plan":
        st.setPlan({ text: m.text || "", steps: Array.isArray(m.steps) ? m.steps : [] });
        break;
      case "suggestions":
        st.setSuggestions(Array.isArray(m.items) ? m.items : []);
        break;
      case "confirm_request":
        st.pushConfirm({
          id: m.id,
          tool: m.tool,
          permission: m.permission,
          preview: m.preview,
          args: m.args || {},
        });
        break;
      case "done":
        if (useStore.getState().orbState === "thinking") useStore.getState().setOrb("idle");
        st.completePlan();
        break;
    }
    for (const fn of this.listeners) fn(m);
  }

  chat(text: string) {
    const st = useStore.getState();
    const attachments = st.pendingAttachments.length ? st.pendingAttachments : undefined;
    st.clearPlan();  // retire any prior plan; a fresh one may arrive this turn
    st.clearSuggestions();  // dismiss stale chips the moment a new turn starts
    this.send({ type: "chat", text, attachments });
    if (attachments) st.clearAttachments();
  }
  command(cmd: string) {
    this.send({ type: "command", command: cmd });
  }
  confirm(id: string, approved: boolean) {
    this.send({ type: "confirm", id, approved });
  }
  agent(name: string) {
    this.send({ type: "agent", name });
  }
  cancel() {
    this.send({ type: "cancel" });
  }
}

export const wsClient = new JarvisWS();
```

## web\src\lib\store.ts

```
import { create } from "zustand";
import { persist, createJSONStorage } from "zustand/middleware";

export type OrbState = "idle" | "listening" | "thinking" | "speaking";

export type ChatRole = "user" | "assistant" | "info" | "error";

export interface ChatAttachment {
  type: "image" | "file";
  name: string;
  data_url?: string;  // for images, inline base64
  url?: string;       // for files, server URL
  size?: number;
  mime?: string;
}

export interface ChatEntry {
  id: string;
  role: ChatRole;
  text: string;
  ts: number;
  streaming?: boolean;    // true while tokens still arriving
  attachments?: ChatAttachment[];
}

export interface ToolCall {
  id: string;
  tool: string;
  permission: "safe" | "caution" | "dangerous";
  preview: string;
  args: Record<string, unknown>;
  status: "proposed" | "running" | "ok" | "fail" | "denied";
  result?: string;
  duration_s?: number;
  ts: number;
}

export interface ConfirmRequest {
  id: string;
  tool: string;
  permission: "safe" | "caution" | "dangerous";
  preview: string;
  args: Record<string, unknown>;
}

export interface SystemStats {
  cpu: number;
  cpu_count: number;
  ram: { percent: number; used_gb: number; total_gb: number };
  disk: { percent: number; used_gb: number; total_gb: number };
  net: { sent_mb: number; recv_mb: number };
  os: { system: string; release: string; node: string };
  gpu?: {
    available: boolean;
    name?: string;
    load_percent?: number;
    mem_percent?: number;
    mem_used_gb?: number;
    mem_total_gb?: number;
    temp_c?: number | null;
  };
  battery?: { percent: number; plugged: boolean };
}

export interface Health {
  status: string;
  name: string;
  model: { provider: string; model: string; endpoint: string; configured: boolean };
  image_model?: string;
  plugins: string[];
  tools: number;
  agents: string[];
  permission_mode: string;
  voice?: { wake_word: string };
}

export interface VoiceProfile {
  name: string;
  lang: string;
  tier: "cinematic" | "british" | "fallback" | "offline";
}

export type MediaKind = "search" | "news" | "image" | "images" | "video" | "videos" | "page" | "pdf" | "webcam" | "galaxy" | "model3d";

export interface SwarmSubtask {
  id: string;
  label: string;
  tool?: string;
  status: "pending" | "running" | "ok" | "fail";
  preview?: string;
  result?: string;
  startedAt: number;
  endedAt?: number;
}

export interface SwarmRun {
  id: string;
  tasks: SwarmSubtask[];
  ts: number;
  active: boolean;
}

export interface PlanState {
  text: string;
  steps: string[];
  done: number;       // steps visually checked off so far
  complete: boolean;  // turn finished — all steps resolved
  ts: number;
}

export interface MediaItem {
  url: string;
  title?: string;
  snippet?: string;
  thumbnail?: string;
  source?: string;
  // Video-specific
  embed_url?: string;
  video_id?: string;
  channel?: string;
  duration?: string;
  published?: string;
  views?: string;
  // Image-specific
  width?: number;
  height?: number;
  host?: string;
}

export interface GalaxyNode {
  id: string;
  category: string;
  color: string;
  title: string;
  body: string;
  ts?: number;
  anchor: [number, number, number];
}

export interface GalaxyCluster {
  name: string;
  color: string;
  count: number;
  anchor: [number, number, number];
}

export interface MediaCard {
  id: string;
  kind: MediaKind;
  items: MediaItem[];
  summary: string;
  tool?: string;
  query?: string;
  ts: number;
  pinned?: boolean;
  // For "page" kind a single expanded item is rendered as iframe
  expanded?: number | null;
  // Galaxy-specific payload (only present when kind === "galaxy")
  galaxy?: { nodes: GalaxyNode[]; clusters: GalaxyCluster[] };
}

interface StoreState {
  // connection
  connected: boolean;
  setConnected: (v: boolean) => void;
  // boot
  booted: boolean;
  setBooted: (v: boolean) => void;
  // orb
  orbState: OrbState;
  setOrb: (s: OrbState) => void;
  audioLevel: number;
  setAudioLevel: (v: number) => void;
  // chat
  chat: ChatEntry[];
  pushChat: (e: ChatEntry) => void;
  clearChat: () => void;
  appendChatText: (id: string, piece: string) => void;
  finalizeChat: (id: string, text?: string) => void;
  updateChat: (id: string, text: string) => void;
  // pending attachments (drag-dropped, waiting to send with next message)
  pendingAttachments: ChatAttachment[];
  addAttachment: (a: ChatAttachment) => void;
  removeAttachment: (idx: number) => void;
  clearAttachments: () => void;
  // tools
  tools: ToolCall[];
  pushTool: (t: ToolCall) => void;
  updateTool: (id: string, patch: Partial<ToolCall>) => void;
  clearTools: () => void;
  // confirm
  confirmQueue: ConfirmRequest[];
  pushConfirm: (c: ConfirmRequest) => void;
  popConfirm: (id: string) => void;
  // stats
  stats: SystemStats | null;
  setStats: (s: SystemStats) => void;
  // health
  health: Health | null;
  setHealth: (h: Health) => void;
  // voice
  voiceEnabled: boolean;
  setVoiceEnabled: (v: boolean) => void;
  // Full-duplex barge-in: let the user cut JARVIS off mid-sentence by talking.
  bargeIn: boolean;
  setBargeIn: (v: boolean) => void;
  voiceProfile: VoiceProfile | null;
  setVoiceProfile: (v: VoiceProfile | null) => void;
  micEnabled: boolean;
  setMicEnabled: (v: boolean) => void;
  micStatus: string;
  setMicStatus: (v: string) => void;
  // "dormant" : require wake word
  // "armed"   : follow-up window — anything you say submits
  // "speaking": JARVIS is talking, mic paused
  micMode: "dormant" | "armed" | "speaking";
  setMicMode: (v: StoreState["micMode"]) => void;
  wakeEnabled: boolean;
  setWakeEnabled: (v: boolean) => void;
  // Media Bay
  media: MediaCard[];
  pushMedia: (c: MediaCard) => void;
  removeMedia: (id: string) => void;
  pinMedia: (id: string, pinned: boolean) => void;
  expandMedia: (id: string, idx: number | null) => void;
  clearMedia: () => void;
  // Active fullscreen viewer item (image / video lightbox)
  lightbox: { kind: MediaKind; item: MediaItem } | null;
  setLightbox: (v: StoreState["lightbox"]) => void;
  // URL currently displayed in the themed in-app article reader.
  reader: string | null;
  setReader: (url: string | null) => void;
  // When true, the reader renders inside a draggable Floating panel
  // instead of the modal overlay. Toggled from the reader header.
  readerPinned: boolean;
  setReaderPinned: (v: boolean) => void;
  // Active multi-agent swarm runs (parallel_tasks fan-out).
  swarms: SwarmRun[];
  startSwarm: (run: SwarmRun) => void;
  updateSwarmTask: (runId: string, taskId: string, patch: Partial<SwarmSubtask>) => void;
  finishSwarm: (runId: string) => void;
  dismissSwarm: (runId: string) => void;
  // Autonomous plan for the current complex task (renders as a live checklist).
  plan: PlanState | null;
  setPlan: (p: { text: string; steps: string[] }) => void;
  advancePlan: () => void;
  completePlan: () => void;
  clearPlan: () => void;
  // Proactive next-step suggestions (clickable chips after a turn).
  suggestions: string[];
  setSuggestions: (items: string[]) => void;
  clearSuggestions: () => void;
  terminalOpen: boolean;
  setTerminalOpen: (v: boolean) => void;
  // Shell mode: "full" full HUD, "widget" compact side-panel for at-a-glance
  // results when the main window is collapsed to the system tray.
  shellMode: "full" | "widget";
  setShellMode: (m: StoreState["shellMode"]) => void;
  // Previous session: on a cold launch (reboot / app relaunch) the prior
  // chat/media/tools/swarms are stashed instead of auto-reopening. Restore is
  // on-demand only. Backend/semantic memory is unaffected.
  prevSessionAvailable: boolean;
  restoreLastSession: () => void;
  dismissLastSession: () => void;
}

let _id = 0;
export const nextId = () => `${Date.now().toString(36)}-${(_id++).toString(36)}`;

const BOOT_GREETING_RE =
  /^Good (morning|afternoon|evening), sir\. All systems are online and at your service\.$/;

function isBootGreeting(entry: ChatEntry) {
  return entry.role === "assistant" && BOOT_GREETING_RE.test(entry.text.trim());
}

function dedupeBootGreetings(chat: ChatEntry[]) {
  let seen = false;
  return chat.filter((entry) => {
    if (!isBootGreeting(entry)) return true;
    if (seen) return false;
    seen = true;
    return true;
  });
}

// Session archive. On a cold launch — reboot or app relaunch — the previous
// session is stashed under PREV_SESSION_KEY instead of auto-reopening. We tell
// a cold launch from an in-app reload via SESSION_ALIVE_KEY: sessionStorage is
// wiped when the renderer process dies (quit / reboot) but survives a reload.
const PREV_SESSION_KEY = "jarvis.session.prev.v1";
const SESSION_ALIVE_KEY = "jarvis.session.alive";

export const useStore = create<StoreState>()(persist((set) => ({
  connected: false,
  setConnected: (v) => set({ connected: v }),
  booted: false,
  setBooted: (v) => set({ booted: v }),
  orbState: "idle",
  setOrb: (s) => set({ orbState: s }),
  audioLevel: 0,
  setAudioLevel: (v) => set({ audioLevel: v }),
  chat: [],
  pushChat: (e) =>
    set((st) => {
      if (isBootGreeting(e) && st.chat.some(isBootGreeting)) return {};
      return { chat: [...st.chat, e].slice(-400) };
    }),
  clearChat: () => set({ chat: [] }),
  appendChatText: (id, piece) =>
    set((st) => ({
      chat: st.chat.map((c) => (c.id === id ? { ...c, text: c.text + piece } : c)),
    })),
  finalizeChat: (id, text) =>
    set((st) => ({
      chat: st.chat.map((c) =>
        c.id === id ? { ...c, streaming: false, text: text ?? c.text } : c,
      ),
    })),
  updateChat: (id, text) =>
    set((st) => ({
      chat: st.chat.map((c) => (c.id === id ? { ...c, text } : c)),
    })),
  pendingAttachments: [],
  addAttachment: (a) => set((st) => ({ pendingAttachments: [...st.pendingAttachments, a] })),
  removeAttachment: (idx) =>
    set((st) => ({ pendingAttachments: st.pendingAttachments.filter((_, i) => i !== idx) })),
  clearAttachments: () => set({ pendingAttachments: [] }),
  tools: [],
  pushTool: (t) => set((st) => ({ tools: [...st.tools, t].slice(-60) })),
  updateTool: (id, patch) =>
    set((st) => ({ tools: st.tools.map((t) => (t.id === id ? { ...t, ...patch } : t)) })),
  clearTools: () => set({ tools: [] }),
  confirmQueue: [],
  pushConfirm: (c) => set((st) => ({ confirmQueue: [...st.confirmQueue, c] })),
  popConfirm: (id) => set((st) => ({ confirmQueue: st.confirmQueue.filter((x) => x.id !== id) })),
  stats: null,
  setStats: (s) => set({ stats: s }),
  health: null,
  setHealth: (h) => set({ health: h }),
  voiceEnabled: true,
  setVoiceEnabled: (v) => set({ voiceEnabled: v }),
  bargeIn: true,
  setBargeIn: (v) => set({ bargeIn: v }),
  voiceProfile: null,
  setVoiceProfile: (v) => set({ voiceProfile: v }),
  micEnabled: false,
  setMicEnabled: (v) => set({ micEnabled: v }),
  micStatus: "",
  setMicStatus: (v) => set({ micStatus: v }),
  micMode: "dormant",
  setMicMode: (v) => set({ micMode: v }),
  wakeEnabled: false,
  setWakeEnabled: (v) => set({ wakeEnabled: v }),
  media: [],
  pushMedia: (c) =>
    set((st) => {
      // Check if a card of the same kind (e.g., "image") already exists and is not pinned.
      // If so, we append the items to that existing card instead of creating a new one.
      const existingIdx = st.media.findIndex(m => m.kind === c.kind && !m.pinned);
      
      if (existingIdx !== -1) {
        const next = [...st.media];
        const existingCard = next[existingIdx];
        next[existingIdx] = {
          ...existingCard,
          items: [...existingCard.items, ...c.items],
          ts: Date.now(), // Update timestamp to bring it to top
          summary: c.summary // Update summary to the latest request
        };
        
        // Limit to 30 cards
        if (next.length > 30) {
          const trimmed: MediaCard[] = [];
          let removed = 0;
          for (const m of next) {
            if (!m.pinned && removed < next.length - 30) { removed++; continue; }
            trimmed.push(m);
          }
          return { media: trimmed };
        }
        return { media: next };
      }

      // Standard push if no matching unpinned card found
      const next = [...st.media, c];
      if (next.length > 30) {
        const cutoff = next.length - 30;
        const trimmed: MediaCard[] = [];
        let removed = 0;
        for (const m of next) {
          if (!m.pinned && removed < cutoff) { removed++; continue; }
          trimmed.push(m);
        }
        return { media: trimmed };
      }
      return { media: next };
    }),
  removeMedia: (id) => set((st) => ({ media: st.media.filter((m) => m.id !== id) })),
  pinMedia: (id, pinned) =>
    set((st) => ({ media: st.media.map((m) => (m.id === id ? { ...m, pinned } : m)) })),
  expandMedia: (id, idx) =>
    set((st) => ({ media: st.media.map((m) => (m.id === id ? { ...m, expanded: idx } : m)) })),
  clearMedia: () => set({ media: [] }),
  shellMode: ((): "full" | "widget" => {
    try {
      const v = localStorage.getItem("jarvis.shellMode");
      if (v === "widget" || v === "full") return v;
    } catch { /* noop */ }
    return "full";
  })(),
  setShellMode: (m) => {
    try { localStorage.setItem("jarvis.shellMode", m); } catch { /* noop */ }
    set({ shellMode: m });
  },
  lightbox: null,
  setLightbox: (v) => set({ lightbox: v }),
  reader: null,
  setReader: (url) => set({ reader: url }),
  readerPinned: false,
  setReaderPinned: (v) => set({ readerPinned: v }),
  swarms: [],
  startSwarm: (run) => set((st) => ({ swarms: [...st.swarms, run].slice(-6) })),
  updateSwarmTask: (runId, taskId, patch) =>
    set((st) => ({
      swarms: st.swarms.map((r) =>
        r.id !== runId
          ? r
          : { ...r, tasks: r.tasks.map((t) => (t.id === taskId ? { ...t, ...patch } : t)) },
      ),
    })),
  finishSwarm: (runId) =>
    set((st) => ({
      swarms: st.swarms.map((r) => (r.id === runId ? { ...r, active: false } : r)),
    })),
  dismissSwarm: (runId) =>
    set((st) => ({ swarms: st.swarms.filter((r) => r.id !== runId) })),
  plan: null,
  setPlan: ({ text, steps }) =>
    set({ plan: { text, steps, done: 0, complete: false, ts: Date.now() } }),
  advancePlan: () =>
    set((st) =>
      st.plan && !st.plan.complete
        ? { plan: { ...st.plan, done: Math.min(st.plan.done + 1, st.plan.steps.length) } }
        : {},
    ),
  completePlan: () =>
    set((st) =>
      st.plan
        ? { plan: { ...st.plan, complete: true, done: st.plan.steps.length } }
        : {},
    ),
  clearPlan: () => set({ plan: null }),
  suggestions: [],
  setSuggestions: (items) => set({ suggestions: items.slice(0, 3) }),
  clearSuggestions: () => set({ suggestions: [] }),
  terminalOpen: false,
  setTerminalOpen: (v) => set({ terminalOpen: v }),
  prevSessionAvailable: false,
  restoreLastSession: () => {
    try {
      const raw = localStorage.getItem(PREV_SESSION_KEY);
      if (!raw) { set({ prevSessionAvailable: false }); return; }
      const prev = JSON.parse(raw);
      set({
        chat:   dedupeBootGreetings((prev.chat || []).map((c: ChatEntry) => ({ ...c, streaming: false }))),
        media:  prev.media  || [],
        tools:  prev.tools  || [],
        swarms: (prev.swarms || []).map((s: SwarmRun) => ({ ...s, active: false })),
        prevSessionAvailable: false,
      });
      localStorage.removeItem(PREV_SESSION_KEY);
    } catch { set({ prevSessionAvailable: false }); }
  },
  dismissLastSession: () => {
    try { localStorage.removeItem(PREV_SESSION_KEY); } catch { /* noop */ }
    set({ prevSessionAvailable: false });
  },
}), {
  // Persist only durable, user-meaningful slices. Ephemeral runtime state
  // (orb, audio levels, mic flags, transient overlays, attachments) lives
  // in memory only so refresh starts clean.
  name: "jarvis.store.v1",
  version: 1,
  storage: createJSONStorage(() => localStorage),
  partialize: (state) => ({
    chat:         state.chat,
    media:        state.media,
    tools:        state.tools,
    swarms:       state.swarms,
    voiceEnabled: state.voiceEnabled,
    bargeIn:      state.bargeIn,
    wakeEnabled:  state.wakeEnabled,
    shellMode:    state.shellMode,
  }),
  // After rehydrate, mark streaming chats as finalised (their stream never
  // resumes across a reload) and strip the lightbox/reader overlays.
  onRehydrateStorage: () => (state) => {
    if (!state) return;
    if (state.chat?.length) {
      state.chat = dedupeBootGreetings(state.chat.map((c) => ({ ...c, streaming: false })));
    }
    // Cold launch (reboot / app relaunch) vs in-app reload. No alive marker ⇒
    // fresh process ⇒ don't auto-reopen the prior session; stash it for an
    // on-demand restore and start clean. A reload keeps the marker and the
    // session is left in place as before. Settings/prefs always persist.
    try {
      const alive = sessionStorage.getItem(SESSION_ALIVE_KEY);
      sessionStorage.setItem(SESSION_ALIVE_KEY, "1");
      if (!alive) {
        const hasSession =
          (state.chat?.length || 0) > 0 ||
          (state.media?.length || 0) > 0 ||
          (state.tools?.length || 0) > 0 ||
          (state.swarms?.length || 0) > 0;
        if (hasSession) {
          localStorage.setItem(PREV_SESSION_KEY, JSON.stringify({
            chat:   state.chat   || [],
            media:  state.media  || [],
            tools:  state.tools  || [],
            swarms: state.swarms || [],
          }));
          state.prevSessionAvailable = true;
        }
        state.chat = [];
        state.media = [];
        state.tools = [];
        state.swarms = [];
      }
    } catch { /* noop */ }
  },
}));
```

## START_NIGHT_CITY.bat

```
@echo off
setlocal EnableExtensions
chcp 65001 >nul
title NIGHT CITY 1.0 Launcher

set "ROOT=%~dp0"
set "BACKEND_PORT=7341"
set "OLLAMA_PORT=11434"
set "URL=http://127.0.0.1:7341"

cd /d "%ROOT%" || goto :error

echo ============================================================
echo                 NIGHT CITY 1.0
echo ============================================================
echo.

if not exist "%ROOT%venv\Scripts\python.exe" (
    echo [ERROR] Python environment not found.
    goto :error
)
set "PYTHON=%ROOT%venv\Scripts\python.exe"

if not exist "%ROOT%jarvis\main.py" (
    echo [ERROR] Backend source not found.
    goto :error
)

if not exist "%ROOT%web\dist\index.html" (
    echo [ERROR] Frontend build not found.
    echo Run: cd web ^&^& npm.cmd run build
    goto :error
)

echo [1/4] Checking Ollama...

powershell -NoProfile -Command "if (Test-NetConnection 127.0.0.1 -Port %OLLAMA_PORT% -InformationLevel Quiet) { exit 0 } else { exit 1 }" >nul 2>nul

if errorlevel 1 (
    where ollama.exe >nul 2>nul
    if not errorlevel 1 (
        echo Starting Ollama...
        start "NIGHT CITY - Ollama" /min cmd /c ollama serve
        timeout /t 5 /nobreak >nul
    )
)

powershell -NoProfile -Command "if (Test-NetConnection 127.0.0.1 -Port %OLLAMA_PORT% -InformationLevel Quiet) { exit 0 } else { exit 1 }" >nul 2>nul

if errorlevel 1 (
    echo [WARNING] Ollama is not responding.
    echo NIGHT CITY will start, but AI requests may fail.
) else (
    echo Ollama is available.
    ollama list 2>nul | findstr /i /c:"qwen3:4b" >nul
    if errorlevel 1 (
        echo [WARNING] qwen3:4b was not found.
    ) else (
        echo Model qwen3:4b is installed.
    )
)

echo.
echo [2/4] Checking NIGHT CITY backend...

powershell -NoProfile -Command "if (Test-NetConnection 127.0.0.1 -Port %BACKEND_PORT% -InformationLevel Quiet) { exit 0 } else { exit 1 }" >nul 2>nul

if errorlevel 1 (
    echo Starting backend...
   start "NIGHT CITY - Backend" /D "%ROOT%" "%PYTHON%" -m jarvis.main --host 127.0.0.1 --port %BACKEND_PORT% --no-browser
) else (
    echo Backend is already running.
)

echo.
echo [3/4] Waiting for backend...

powershell -NoProfile -Command "$ok=$false; for($i=0;$i -lt 60;$i++){ if(Test-NetConnection 127.0.0.1 -Port %BACKEND_PORT% -InformationLevel Quiet -WarningAction SilentlyContinue){$ok=$true;break}; Start-Sleep -Seconds 1 }; if($ok){exit 0}else{exit 1}"

if errorlevel 1 (
    echo [ERROR] Backend did not start within 60 seconds.
    echo Check the NIGHT CITY - Backend window.
    goto :error
)

echo.
echo [4/4] Opening NIGHT CITY...
start "" "%URL%"

echo.
echo ============================================================
echo NIGHT CITY IS RUNNING
echo Address: %URL%
echo Keep the Backend window open.
echo ============================================================
echo.
pause
endlocal
exit /b 0

:error
echo.
echo NIGHT CITY launcher encountered an error.
echo Check the messages above.
echo.
pause
exit /b 1
```

## pyproject.toml

(НЕ НАЙДЕН)


## requirements.txt

```
# NIGHT CITY core backend dependencies (lightweight local Ollama setup)
fastapi>=0.110.0
python-multipart>=0.0.9              # /stt route uses UploadFile=File(...); FastAPI imports fail without it
uvicorn[standard]>=0.27.0
websockets>=12.0
httpx>=0.25.0
trafilatura>=2.0.0                # in-app news reader content extraction
pydantic>=2.5.0
pyyaml>=6.0.1
psutil>=5.9.0
python-dotenv>=1.0.0
rich>=13.7.0
```

## config.yaml

```
# =============================================================
#  NIGHT CITY configuration
#  Edit freely. Secrets belong in .env, not here.
# =============================================================

A:
  name: NIGHT CITY
  persona: |
    Ты — NIGHT CITY, локальный ИИ-ассистент пользователя.
    Общайся на русском языке, естественно, ясно и по делу.
    Сначала пойми задачу, затем выбери подходящие доступные инструменты.
    Координируй только реально зарегистрированных агентов. Не выдумывай
    исполнителей, результаты, файлы или выполненные действия.
    Если инструмент недоступен или действие не удалось — прямо сообщи об этом.
    Перед запуском команд, установкой пакетов, изменением или удалением файлов
    обязательно дождись подтверждения пользователя.
    Сохраняй локальные данные пользователя и не отправляй их в облачные сервисы
    без отдельного явного согласия.

model:
  # OpenAI-compatible endpoint example. Point this at Ollama, LM Studio, vLLM,
  # OpenAI, OpenRouter, or another compatible /v1 backend, then set `model`
  # and `api_key_env` to match your provider.
  provider: openai_compatible
  endpoint: http://localhost:11434/v1
  model: qwen3:4b
  api_key_env: OLLAMA_API_KEY
  temperature: 0.3
  max_tokens: 16384
  request_timeout_seconds: 180
  native_tool_calls: true
  reasoning_effort: none

image_model:
  # Selectable in the JARVIS command bar. Options:
  #   flux2-klein
  selected: flux2-klein

permissions:
  # safe    = SAFE auto, CAUTION ask, DANGEROUS refuse unless explicit
  # confirm = SAFE auto, CAUTION ask, DANGEROUS ask with hard warning
  # auto    = SAFE auto, CAUTION auto, DANGEROUS ask
  # bypass  = ALL auto-allowed (denylist remains as last guardrail)
  mode: confirm
  # Patterns matched against the full command/string. Case-insensitive.
  denylist:
    - "rm -rf /"
    - "rm -rf ~"
    - "rm -rf c:"
    - "del /f /s /q c:\\"
    - "format c:"
    - "format /q"
    - "shutdown /s /t 0"
    - "shutdown /r /t 0"
    - "diskpart"
    - "mkfs"
    - "dd if="
    - ":(){:|:&};:"
    - "wmic.*delete"
    - "reg.*delete.*hklm"
    - "net user.*\\/delete"
    - "cipher /w"

ui:
  theme: jarvis
  emoji: true
  show_status_bar: true
  refresh_interval_ms: 1500

voice:
  # Phrase that wakes the microphone (restart backend after changing).
  wake_word: "Привет, NIGHT CITY"
  # JARVIS TTS preference order (auto = first that initialises):
  #   1. piper   — community Paul-Bettany-style model (jgkawell/jarvis).
  #                Closest to the real JARVIS voice. Local, free, fan-use only.
  #                Set piper_enabled: true + install piper-tts to activate.
  #   2. nvidia  — NVIDIA Riva cloud (needs NVIDIA_API_KEY).
  #   3. edge    — Microsoft en-GB-RyanNeural (cinematic British male).
  provider: piper
  edge_voice: en-GB-ThomasNeural    # deeper, more cinematic British male — naturally Bettany-like
  edge_rate: "-6%"                  # slight slow-down for gravitas, not so heavy it muddies
  edge_pitch: "+0Hz"                # native pitch — edge-tts neural models lose fidelity when pitch-shifted

  # Piper TTS (local, closest to MCU JARVIS voice).
  # Install:  pip install piper-tts
  # Model :   huggingface.co/jgkawell/jarvis  →  download en_GB-jarvis-medium.onnx
  #           place at:  data/voices/jarvis.onnx  (+ matching .onnx.json)
  piper_enabled: true
  piper_model:  'data/voices/ru_RU-irina-medium.onnx'  # Place the Russian Irina model here
  piper_speaker: 0
  piper_length_scale: 1.0                     # RESTORED to normal speed (1.0 = standard)
  piper_noise_scale: 0.55                      # lower = smoother, more even tone
  piper_noise_w_scale: 0.72                    # phoneme-timing variability
  piper_volume: 1.15                           # mild boost

  riva_enabled: false
  riva_server: grpc.nvcf.nvidia.com:443
  riva_voice: Magpie-Multilingual.EN-US.Leo
  riva_language_code: en-US
  riva_sample_rate_hz: 44100
  nvidia_waveglow_model_url: https://catalog.ngc.nvidia.com/orgs/nvidia/teams/tlt-jarvis/models/speechsynthesis_waveglow?version=deployable_v1.0

memory:
  db_path: data/memory.db
  auto_remember_user_preferences: true

logging:
  level: INFO
  file: data/logs/jarvis.log
  action_log: data/logs/actions.jsonl

backups:
  enabled: true
  dir: data/backups
  keep_last: 50

code_execution:
  max_retries: 3
  timeout_seconds: 60
  workdir: data/sandbox
  allowed_runtimes: [python, node]

project:
  watch_dirs: []
  ignore_patterns:
    - "**/node_modules/**"
    - "**/.git/**"
    - "**/__pycache__/**"
    - "**/.venv/**"
    - "**/venv/**"
    - "**/dist/**"
    - "**/build/**"

plugins:
  shell_tools:           { enabled: true }
  file_tools:            { enabled: true }
  system_monitor:        { enabled: true }
  code_tools:            { enabled: true }
  memory_tools:          { enabled: true }
  web_tools:             { enabled: false, provider: duckduckgo }
  browser_tools:         { enabled: false }
  agent_backend_tools:   { enabled: true }
  voice_tools_optional:  { enabled: true }
  vision_tools_optional: { enabled: true }
  calendar_optional:     { enabled: false }
  email_optional:        { enabled: false }
  smart_home_optional:   { enabled: false }

agents:
  planner:  { enabled: true }
  executor: { enabled: true }
  research: { enabled: true }
  code:     { enabled: true }
  file:     { enabled: true }
  system:   { enabled: true }
  memory:   { enabled: true }
  vision:   { enabled: true }
  voice:    { enabled: true }
  manager:  { enabled: true }
  critic:   { enabled: true }

mission:
  enabled: false
  project_path: ""

# =============================================================
#  ULTIMATE upgrade — intelligence / intuition / visuals
#  Master switch + per-feature toggles. Set enabled: false to
#  revert NIGHT CITY to baseline behaviour entirely (no git needed).
# =============================================================
ultimate:
  enabled: true

  # — Intelligence: semantic long-term memory —
  # Real cross-session recall via embeddings (not substring match).
  # Ollama users: pull an embed model first, e.g.
  #     ollama pull nomic-embed-text
  # then set embed_model to it. Leave embed_endpoint blank to reuse
  # the main model endpoint. If embeddings are unavailable, recall safely
  # falls back to keyword search — nothing breaks.
  semantic_memory: false
  embed_model: nomic-embed-text
  embed_endpoint: ""
  recall_k: 5
  recall_min_score: 0.22
  auto_remember: true

  # — Intelligence: long-session context compaction —
  context_compaction: true
  compaction_trigger_messages: 28
  compaction_keep_recent: 12

  # — Intelligence: autonomous plan → execute → reflect loop —
  autonomous_planning: true
  plan_min_chars: 60

  # — Intuitive: proactive next-step suggestions —
  proactive_suggestions: true

  # — Gorgeous: voice-reactive HUD visuals (frontend reads via /health) —
  reactive_visuals: true
```
