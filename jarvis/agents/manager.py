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
