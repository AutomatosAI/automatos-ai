"""PRD-299 wave 4 (analytics): how people rated answers drawn from the knowledge base, as a platform action.

``platform_get_rag_feedback_stats`` reads what GET /api/rag/feedback/stats reads (``handlers_rag_feedback``):
counts only, for Auto, every agent and a server key holding ``analytics:read``.
"""

from .action_registry import ActionDefinition, ActionRegistry

FEEDBACK_STATS_PARAMETERS = {
    "type": "object",
    "properties": {
        "time_range": {
            "type": "string",
            "enum": ["7d", "30d", "90d", "all"],
            "default": "7d",
            "description": "How far back to count. Defaults to 7d.",
        },
    },
    "required": [],
}


def register_rag_feedback_actions(registry: ActionRegistry) -> None:
    """Register the knowledge base's rating counts."""
    registry.register(ActionDefinition(
        name="platform_get_rag_feedback_stats",
        description=(
            "How people rated answers drawn from the knowledge base over the last 7, 30 or 90 days or all time: "
            "the number of ratings, the average rating, the share of thumbs up and thumbs down, and how many "
            "corrections were given."
        ),
        category="analytics",
        parameters=FEEDBACK_STATS_PARAMETERS,
        permission_level="read",
        tags=["analytics", "knowledge", "rag", "feedback", "ratings"],
        examples=["how are people rating the knowledge base answers?", "rag feedback stats"],
    ))
