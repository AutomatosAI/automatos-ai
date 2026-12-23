"""PRD-299 wave 4: the period's counts of the agents' reports (``GET /api/reports/stats``)."""

from .action_registry import ActionDefinition, ActionRegistry


def register_report_stats_actions(registry: ActionRegistry) -> None:
    """Register ``platform_get_report_stats``."""
    registry.register(ActionDefinition(
        name="platform_get_report_stats",
        description=(
            "Counts of the reports the workspace's agents filed in a period (1d, 7d, 30d or 90d): the total, how "
            "many are not yet graded and the average grade, by report type and by status."
        ),
        category="reports",
        parameters={
            "type": "object",
            "properties": {
                "period": {"type": "string", "enum": ["1d", "7d", "30d", "90d"], "description": "Default 7d."},
            },
            "required": [],
        },
        permission_level="read",
        tags=["reports", "read", "stats"],
        examples=[
            "how many reports did the agents file this week?",
            "how many reports are still ungraded this month?",
        ],
    ))
