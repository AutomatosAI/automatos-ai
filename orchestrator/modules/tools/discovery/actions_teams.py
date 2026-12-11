"""PRD-299 wave 4: the workspace's teams as a platform action (``GET /api/teams``), a read under ``team:read``."""
from .action_registry import ActionDefinition, ActionRegistry


def register_teams_actions(registry: ActionRegistry) -> None:
    """Register ``platform_list_teams``."""
    registry.register(ActionDefinition(
        name="platform_list_teams",
        description=(
            "List the workspace's teams (id, name and the canonical name), the teams agents and documents are "
            "grouped by. Use when asked which teams exist or before naming a team."
        ),
        category="team",
        parameters={"type": "object", "properties": {}, "required": []},
        permission_level="read",
        requires_confirmation=False,
        tags=["team", "teams", "groups", "workspace"],
        examples=["which teams do we have?", "list the teams"],
    ))
