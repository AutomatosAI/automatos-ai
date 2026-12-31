"""PRD-323 Wave 2: Read-only Auto actions for Sovereign PR Review Bot runs and config validation."""
from __future__ import annotations

from .action_registry import ActionDefinition, ActionRegistry

_TAGS = ["pdlc", "pr-review", "github", "read"]


def _register_list_pr_reviews(registry: ActionRegistry) -> None:
    registry.register(
        ActionDefinition(
            name="platform_list_pr_reviews",
            description=(
                "List recent Sovereign PR Review Bot runs (the Reviews page) and aggregate KPI metrics (total, completed, blocking, "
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
    )


def _register_validate_pr_review_config(registry: ActionRegistry) -> None:
    registry.register(
        ActionDefinition(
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
    )


def _register_get_pr_review_attestation(registry: ActionRegistry) -> None:
    registry.register(
        ActionDefinition(
            name="platform_get_pr_review_attestation",
            description=(
                "Fetch and verify the PRD-313 Evidence Plane attestation for a Sovereign PR/MR Review Bot run "
                "(GitHub or GitLab): returns diff_sha256, config_digest, attestation_sha256, verdict summary, "
                "resolved thread IDs, and PRD-313 HMAC signature verification status. Read-only."
            ),
            category="pdlc",
            parameters={
                "type": "object",
                "properties": {
                    "run_id": {"type": "string", "description": "UUID of the PR/MR review workflow run."},
                },
                "required": ["run_id"],
            },
            permission_level="read",
            requires_confirmation=False,
            tags=[*_TAGS, "gitlab", "evidence", "audit"],
            examples=[
                "show the evidence attestation for PR review run 11111111-1111-1111-1111-111111111111",
                "verify the PRD-313 audit signature for my latest PR review",
                "get the PR review attestation digest",
            ],
        )
    )


def register_pr_review_actions(registry: ActionRegistry) -> None:
    """Register read-only PR/MR review bot actions."""
    _register_list_pr_reviews(registry)
    _register_validate_pr_review_config(registry)
    _register_get_pr_review_attestation(registry)


__all__ = ["register_pr_review_actions"]
