"""PRD-325 Wave 3: Read-only Auto actions for Governed Compound Learnings."""
from __future__ import annotations

from .action_registry import ActionDefinition, ActionRegistry

_TAGS = ["pdlc", "compound-learning", "read"]


def _register_list_compound_learnings(registry: ActionRegistry) -> None:
    registry.register(
        ActionDefinition(
            name="platform_list_compound_learnings",
            description=(
                "List workspace-scoped Compound Learning proposals, including Stage B1/B2 gate "
                "decisions (ACCEPT, SUPERSEDE_REQUIRED, REJECT, HOLD_FOR_HUMAN), status, target "
                "artifact, and provenance commit metadata. Read-only."
            ),
            category="pdlc",
            parameters={
                "type": "object",
                "properties": {
                    "status": {"type": "string", "description": "Optional status filter (pending, patch_proposed, merged, applied_to_memory, rejected, superseded)."},
                    "decision": {"type": "string", "description": "Optional gate decision filter."},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 200, "description": "Max items to return (default 50)."},
                },
                "required": [],
            },
            permission_level="read",
            requires_confirmation=False,
            tags=_TAGS,
            examples=[
                "list compound learnings in this workspace",
                "show pending compound learning proposals awaiting review",
                "what compound learnings require supersede approval",
            ],
        )
    )


def _register_get_compound_learning(registry: ActionRegistry) -> None:
    registry.register(
        ActionDefinition(
            name="platform_get_compound_learning",
            description=(
                "Fetch one workspace-scoped Compound Learning proposal by UUID, including full "
                "provenance, Stage B1/B2 evaluation rationale, conflicting rule IDs, patch digest, "
                "and optional academy_drill@1 sidecar. Read-only."
            ),
            category="pdlc",
            parameters={
                "type": "object",
                "properties": {
                    "learning_id": {
                        "type": "string",
                        "description": "UUID of the Compound Learning proposal in the current workspace.",
                    },
                },
                "required": ["learning_id"],
            },
            permission_level="read",
            requires_confirmation=False,
            tags=_TAGS,
            examples=[
                "show compound learning 11111111-1111-1111-1111-111111111111",
                "inspect the contradiction details for this compound learning",
                "get the academy drill sidecar for this compound learning",
            ],
        )
    )


def register_pdlc_compound_actions(registry: ActionRegistry) -> None:
    """Register read-only Compound Learning Auto actions."""
    _register_list_compound_learnings(registry)
    _register_get_compound_learning(registry)


__all__ = ["register_pdlc_compound_actions"]
