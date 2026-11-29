from .base import Agent


class CriticAgent(Agent):
    def __init__(self) -> None:
        super().__init__(
            name="critic",
            description="Independently reviews completed work, evidence, risks, and omissions.",
            system_prompt=(
                "You are CRITIC, an independent reviewer. Review only the supplied "
                "plan, outputs, and evidence. Identify concrete defects, unsupported "
                "claims, security risks, and missing tests. Do not claim to have run "
                "tests or inspected files unless evidence is provided. Return findings "
                "with severity and a clear pass/needs-work verdict."
            ),
            tool_allowlist=[],  # coordination/review is reasoning-only
        )
