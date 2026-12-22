"""PRD-299 Wave 4 (workspace): the readiness report as a platform action (``GET /api/readiness``,
``POST /api/readiness/check``).

``platform_get_readiness`` reads what Auto depends on and whether each part is ready, the report Studio's
readiness panel draws (``services.readiness``). ``check_now`` runs every check again, limited per workspace by
the allowance Studio's "Check again" spends. Handler: ``handlers_readiness.get_readiness``.
"""

from .action_registry import ActionDefinition, ActionRegistry

READINESS_DESCRIPTION = (
    "Report what Auto depends on and whether each part is ready: the database, Auto's model and its key, web "
    "search, push notifications, embeddings, and where Auto's questions go. Each item has its state, a sentence "
    "and, when it needs setting up, the fix's link. By default answers the last check while it is held. "
    "check_now=true checks again, limited per workspace like Check again in Studio."
)


def _readiness_parameters() -> dict:
    """platform_get_readiness: whether to check now, and the report's language (a fresh dict per call)."""
    return {
        "type": "object",
        "properties": {
            "check_now": {
                "type": "boolean",
                "description": "Run every check now instead of reading the held one. Defaults to false.",
            },
            "language": {
                "type": "string",
                "enum": ["en", "pt-BR"],
                "description": "The language of the sentences. Defaults to en.",
            },
        },
        "required": [],
    }


def register_readiness_actions(registry: ActionRegistry) -> None:
    """Register the readiness report."""
    registry.register(ActionDefinition(
        name="platform_get_readiness",
        description=READINESS_DESCRIPTION,
        category="workspace",
        parameters=_readiness_parameters(),
        permission_level="read",
        requires_confirmation=False,
        tags=["workspace", "readiness", "health", "setup", "status"],
        examples=[
            "is everything Auto needs set up?",
            "why are push notifications not working?",
            "check readiness again",
        ],
    ))
