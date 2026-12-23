"""PRD-299 wave 4: the ActionDefinition that pauses or resumes a scheduled task.

``PATCH /api/v1/scheduled-tasks/{task_id}/status`` and the pause and resume routes, as an action
(``handlers_scheduled_task_status``). Cancelling stays ``platform_cancel_scheduled_task``'s.
"""

from .action_registry import ActionDefinition, ActionRegistry


def register_scheduled_task_status_actions(registry: ActionRegistry) -> None:
    """Register ``platform_update_scheduled_task_status``."""
    registry.register(ActionDefinition(
        name="platform_update_scheduled_task_status",
        description=(
            "Pause a scheduled task so it stops firing, or resume a paused one so it fires on its schedule "
            "again, by its task_id (platform_list_scheduled_tasks gives the ids). status 'paused' or 'active'. "
            "To stop a scheduled task for good, use platform_cancel_scheduled_task."
        ),
        category="scheduling",
        parameters={
            "type": "object",
            "properties": {
                "task_id": {"type": "integer", "minimum": 1,
                            "description": "The scheduled task's id, as platform_list_scheduled_tasks gives it."},
                "status": {"type": "string", "enum": ["paused", "active"],
                           "description": "paused: stop it firing until it is resumed. active: resume a paused task."},
            },
            "required": ["task_id", "status"],
        },
        permission_level="write",
        requires_confirmation=False,
        tags=["scheduling", "write", "pause", "resume"],
        examples=["pause scheduled task 5", "resume the paused weekly report task"],
    ))
