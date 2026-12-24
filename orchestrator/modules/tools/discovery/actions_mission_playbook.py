"""PRD-299 wave 4: a completed Mission saved as a Playbook (``POST /api/missions/{mission_id}/save-as-routine``)."""

from .action_registry import ActionDefinition, ActionRegistry


def register_mission_playbook_actions(registry: ActionRegistry) -> None:
    """Register ``platform_save_mission_as_playbook``. Its ActionDefinition is built inside registry.register(...),
    where scripts/check_hierarchy_gate.py reads it."""
    registry.register(ActionDefinition(
        name="platform_save_mission_as_playbook",
        description=(
            "Save a completed Mission as a reusable Playbook: its steps and their order become the Playbook's "
            "steps, with the Mission's goal turned into a {{goal}} input. Give the Playbook a name, and optionally "
            "a description and tags."
        ),
        category="playbooks",
        parameters={
            "type": "object",
            "properties": {
                "mission_id": {"type": "string", "maxLength": 200,
                               "description": ("The completed mission: its id, its card's number (#0188), or its "
                                               "title when one mission has it.")},
                "name": {"type": "string", "minLength": 1, "maxLength": 255,
                         "description": "What the new Playbook is called."},
                "description": {"type": "string", "maxLength": 2000,
                                "description": "What the Playbook is for. Left out, it says which Mission it came from."},
                "tags": {"type": "array", "items": {"type": "string", "maxLength": 50}, "maxItems": 20,
                         "description": "Tags for finding the Playbook later."},
            },
            "required": ["mission_id", "name"],
        },
        permission_level="write",
        requires_confirmation=False,
        tags=["playbooks", "missions", "create", "save"],
        examples=[
            "save mission #0188 as a playbook called Weekly supplier check",
            "turn the mission that just finished into a reusable playbook",
        ],
    ))
