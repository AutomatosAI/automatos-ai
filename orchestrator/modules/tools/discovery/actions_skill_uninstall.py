"""PRD-299 wave 4: ``platform_uninstall_skill``, the switch-off side of ``platform_install_skill``
(``handlers_skill_uninstall``). It does what ``DELETE /api/workspaces/{workspace_id}/skills/{skill_id}`` does.
Destructive: every agent of the workspace that held the skill loses it, so it asks for confirmation.
"""
from .action_registry import ActionDefinition, ActionRegistry


def register_skill_uninstall_actions(registry: ActionRegistry) -> None:
    """Register ``platform_uninstall_skill``."""
    registry.register(ActionDefinition(
        name="platform_uninstall_skill",
        description=(
            "Switch a Marketplace skill off for this workspace. Every agent that had it loses it. Asks for "
            "confirmation. platform_list_workspace_skills gives the id of each skill switched on. To delete one "
            "of the workspace's own skills use platform_delete_workspace_skill."
        ),
        category="marketplace",
        parameters={
            "type": "object",
            "properties": {
                "skill_id": {"type": "integer", "minimum": 1,
                             "description": "ID of the Marketplace skill to switch off."},
            },
            "required": ["skill_id"],
        },
        permission_level="destructive",
        requires_confirmation=True,
        tags=["marketplace", "skills", "uninstall", "disable", "switch off"],
        examples=["uninstall the summarization skill", "switch skill 42 off for this workspace"],
    ))
