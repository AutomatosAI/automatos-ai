"""PRD-328 Wave 3 (US-303): Auto Trajectory Inspection & Diagnostics Actions.

Registered in ``ActionRegistry`` and offered under ``playbooks:read``, intentionally kept OUT
of ``LISTED_BY_DEFAULT`` in ``services/mcp_server/catalogue.py`` so the default MCP tool list
stays within its token budget.
"""
from __future__ import annotations

from .action_registry import ActionDefinition, ActionRegistry


def register_trajectories_actions(registry: ActionRegistry) -> None:
    """Register workspace-scoped ATIF v2.0 trajectory actions for Auto."""
    registry.register(ActionDefinition(
        name="platform_trajectories_list",
        category="playbooks",
        permission_level="read",
        description=(
            "List persisted and imported ATIF v2.0 agent trajectories in the current workspace, "
            "including status, runtime (automatos, claude-code, antigravity-cli, codex, cursor-cli, otel), "
            "action/failure counts, interrupted sandbox actions, and token/cost totals."
        ),
        parameters={
            "type": "object",
            "properties": {
                "source_kind": {
                    "type": "string",
                    "description": "Filter by origin kind (mission, workflow_run, pdlc_change, sandbox_session, imported_cli, optional).",
                },
                "source_runtime": {
                    "type": "string",
                    "description": "Filter by runtime name (e.g. automatos, claude-code, antigravity-cli, optional).",
                },
                "status": {
                    "type": "string",
                    "enum": ["completed", "failed", "interrupted", "running"],
                    "description": "Filter by trajectory status (optional).",
                },
                "limit": {
                    "type": "integer",
                    "description": "Max trajectories to return (default 20, max 50).",
                },
            },
            "required": [],
        },
    ))

    registry.register(ActionDefinition(
        name="platform_trajectory_inspect",
        category="playbooks",
        permission_level="read",
        description=(
            "Inspect a single workspace ATIF v2.0 trajectory by ID, returning its redacted metadata, "
            "interrupted sandbox actions, and a compact bounded step/action outline (secrets and PII stripped)."
        ),
        parameters={
            "type": "object",
            "properties": {
                "trajectory_id": {
                    "type": "string",
                    "description": "UUID of the workspace trajectory to inspect.",
                },
                "max_steps": {
                    "type": "integer",
                    "description": "Maximum number of step summaries to include (default 25, max 100).",
                },
            },
            "required": ["trajectory_id"],
        },
    ))

    registry.register(ActionDefinition(
        name="platform_trajectory_diagnose",
        category="playbooks",
        permission_level="read",
        description=(
            "Diagnose recurring canonical tool failures and crashed sandbox actions. Provide trajectory_id "
            "to inspect one trajectory in depth, or omit trajectory_id to compute cross-runtime workspace "
            "analytics via DuckDB."
        ),
        parameters={
            "type": "object",
            "properties": {
                "trajectory_id": {
                    "type": "string",
                    "description": "Optional UUID of a specific trajectory to diagnose.",
                },
                "source_runtime": {
                    "type": "string",
                    "description": "Optional runtime filter when running workspace-wide analytics.",
                },
                "days": {
                    "type": "integer",
                    "description": "Optional lookback window in days for workspace-wide analytics.",
                },
            },
            "required": [],
        },
    ))
