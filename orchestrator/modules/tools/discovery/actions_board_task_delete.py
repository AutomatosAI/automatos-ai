"""PRD-299 wave 4: the board's Delete as a platform action (``DELETE /api/v1/tasks/{task_id}``)."""

from .action_registry import ActionDefinition, ActionRegistry


def register_board_task_delete_actions(registry: ActionRegistry) -> None:
    """Register ``platform_delete_task``. Its ActionDefinition is built inside registry.register(...), where
    scripts/check_hierarchy_gate.py reads it."""
    registry.register(ActionDefinition(
        name="platform_delete_task",
        description=(
            "Delete a ticket from the board for good, by its number as the board shows it (#0042). A person "
            "confirms it. To stop or close a ticket and keep it, use platform_update_task_status instead."
        ),
        category="tasks",
        parameters={
            "type": "object",
            "properties": {
                "task_id": {"type": "string", "maxLength": 40,
                            "description": "The ticket: its number as the board shows it, e.g. #0042."},
            },
            "required": ["task_id"],
        },
        permission_level="destructive",
        requires_confirmation=True,
        tags=["tasks", "board", "delete"],
        examples=[
            "delete ticket #0042",
            "remove the duplicate card #0117 from the board",
        ],
    ))
