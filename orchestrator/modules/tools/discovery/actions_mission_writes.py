"""PRD-299 wave 4: Mission writes as actions (``handlers_mission_writes``).

``platform_delete_mission`` is ``DELETE /api/missions/{mission_id}``; ``platform_import_mission_plan`` is
``POST /api/missions/import-plan``.
"""

from .action_registry import ActionDefinition, ActionRegistry
from .actions_missions import MISSION_REF_TEXT

_TEXT = "string"
STEP_SCHEMA = {
    "type": "object",
    "properties": {
        "temp_id": {"type": _TEXT, "maxLength": 60, "description": "The step's own id, for dependencies."},
        "title": {"type": _TEXT, "maxLength": 500},
        "description": {"type": _TEXT, "maxLength": 5000},
        "agent_role": {"type": _TEXT, "maxLength": 200},
        "sequence_number": {"type": "integer", "minimum": 1, "maximum": 20},
        "task_type": {"type": _TEXT, "maxLength": 40},
        "verification_criteria": {"type": "array", "items": {"type": _TEXT, "maxLength": 500}, "maxItems": 20},
        "dependencies": {"type": "array", "items": {"type": _TEXT, "maxLength": 60}, "maxItems": 20,
                         "description": "The temp_ids of the steps this one waits for."},
        "complexity": {"type": _TEXT, "enum": ["simple", "moderate", "complex"]},
        "parallel_group": {"type": _TEXT, "maxLength": 60},
        "definition_of_done": {"type": _TEXT, "maxLength": 2000},
    },
    "required": ["title"],
}
PLAN_SCHEMA = {
    "type": "object",
    "properties": {
        "tasks": {"type": "array", "minItems": 1, "maxItems": 20, "items": STEP_SCHEMA},
        "dependencies": {"type": "array", "maxItems": 200, "items": {
            "type": "object",
            "properties": {"from": {"type": _TEXT, "maxLength": 60}, "to": {"type": _TEXT, "maxLength": 60}},
            "required": ["from", "to"],
        }},
    },
    "required": ["tasks"],
}


def register_mission_write_actions(registry: ActionRegistry) -> None:
    """Register ``platform_delete_mission`` and ``platform_import_mission_plan``."""
    registry.register(ActionDefinition(
        name="platform_delete_mission",
        description=(
            "Delete a finished Mission (completed, failed or cancelled) with its steps, events and the board "
            "cards linked to it. This cannot be undone and a person confirms it. A running or paused Mission is "
            "cancelled first with platform_cancel_mission."
        ),
        category="missions",
        parameters={
            "type": "object",
            "properties": {"mission_id": {"type": _TEXT, "maxLength": 200, "description": MISSION_REF_TEXT}},
            "required": ["mission_id"],
        },
        permission_level="destructive",
        requires_confirmation=True,
        tags=["missions", "write", "delete", "destructive"],
        examples=["delete that finished mission", "remove the cancelled mission"],
    ))
    registry.register(ActionDefinition(
        name="platform_import_mission_plan",
        description=(
            "Create a Mission from a plan you already have, kept exactly as given: its steps (title, "
            "description, agent role, order, dependencies) are not re-planned. The Mission waits for a "
            "person's approval before any step runs. To have the planner write the plan from a goal, use "
            "platform_create_mission."
        ),
        category="missions",
        parameters={
            "type": "object",
            "properties": {
                "goal": {"type": _TEXT, "minLength": 1, "maxLength": 10000},
                "plan": PLAN_SCHEMA,
                "config": {"type": "object",
                           "description": "Optional Mission settings; a server key may send none of the owner's."},
            },
            "required": ["goal", "plan"],
        },
        permission_level="write",
        requires_confirmation=False,
        tags=["missions", "write", "create", "plan"],
        examples=["run the plan we agreed exactly as it is", "make a mission from this plan"],
    ))
