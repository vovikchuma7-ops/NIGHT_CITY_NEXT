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
