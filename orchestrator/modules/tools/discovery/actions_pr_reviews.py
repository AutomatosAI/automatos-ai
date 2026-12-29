"""PRD-323 Wave 2: Read-only Auto actions for Sovereign PR Review Bot runs and config validation."""
from __future__ import annotations

from .action_registry import ActionDefinition, ActionRegistry

_TAGS = ["pdlc", "pr-review", "github", "read"]


def _list_pr_reviews_action() -> ActionDefinition:
    return ActionDefinition(
        name="platform_list_pr_reviews",
        description=(
            "List recent Sovereign PR Review Bot runs and aggregate KPI metrics (total, completed, blocking, "
            "inline/demoted comment counts, inline anchor rate, stale threads resolved) for the current workspace. "
            "Read-only; optionally filter by repository slug (owner/repo) and limit (1..100)."
        ),
        category="pdlc",
        parameters={
            "type": "object",
            "properties": {
                "repo": {"type": "string", "description": "Optional GitHub repository slug (owner/repo)."},
                "limit": {"type": "integer", "minimum": 1, "maximum": 100, "description": "Max runs to return (default 25)."},
            },
            "required": [],
        },
        permission_level="read",
        requires_confirmation=False,
        tags=_TAGS,
        examples=[
            "list recent PR review runs",
            "show our PR review bot metrics for acme/demo",
            "how many blocking PR reviews ran this week",
        ],
    )


def _validate_pr_review_config_action() -> ActionDefinition:
    return ActionDefinition(
        name="platform_validate_pr_review_config",
        description=(
            "Validate a candidate .automatos-review.yaml file under strict YAML 1.2 Core Schema rules "
            "(allowed keys, triggers, lenses, severity bounds, comment cap, safe ignore globs, reserved "
            "check_name prefix, and 32 KB size limit). Returns the normalized config and YAML or the "
            "exact validation error. Read-only; does not write to GitHub."
        ),
        category="pdlc",
        parameters={
            "type": "object",
            "properties": {
                "yaml": {"type": "string", "description": "Candidate .automatos-review.yaml text."},
            },
            "required": ["yaml"],
        },
        permission_level="read",
        requires_confirmation=False,
        tags=[*_TAGS, "config"],
        examples=[
            "validate this .automatos-review.yaml config",
            "check if my PR review bot YAML is valid",
            "lint my automatos review config",
        ],
    )


def register_pr_review_actions(registry: ActionRegistry) -> None:
    """Register ``platform_list_pr_reviews`` and ``platform_validate_pr_review_config``."""
    registry.register(_list_pr_reviews_action())
    registry.register(_validate_pr_review_config_action())


__all__ = ["register_pr_review_actions"]
