"""PRD-299 wave 4: each agent's latest heartbeat run (``GET /api/activity/agent-reports``)."""

from .action_registry import ActionDefinition, ActionRegistry


def register_heartbeat_results_actions(registry: ActionRegistry) -> None:
    """Register ``platform_list_heartbeat_results``."""
    registry.register(ActionDefinition(
        name="platform_list_heartbeat_results",
        description=(
            "The latest heartbeat (routine) run of each agent: whether it completed or failed, a one-line summary "
            "of what it found, and when. Name agents by agent_ids, or leave them out for the agents that ran most "
            "recently. For an agent's filed reports use platform_get_latest_report."
        ),
        category="agents",
        parameters={
            "type": "object",
            "properties": {
                "agent_ids": {"type": "array", "items": {"type": "integer", "minimum": 1}, "maxItems": 20,
                              "description": "Agents by id. Leave out for the agents that ran most recently."},
            },
            "required": [],
        },
        permission_level="read",
        tags=["agents", "heartbeat", "read", "routine"],
        examples=[
            "how did each agent's last heartbeat go?",
            "did SENTINEL's last routine run fail?",
        ],
    ))
