"""PRD-328 Wave 3 (US-303): Auto Trajectory Inspection & Diagnostics Actions."""
from __future__ import annotations

from .action_registry import ActionDefinition, ActionRegistry


def _register_trajectories_list(registry: ActionRegistry) -> None:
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
                "source_kind": {"type": "string", "description": "Filter by origin kind (optional)."},
                "source_runtime": {"type": "string", "description": "Filter by runtime name (optional)."},
                "status": {"type": "string", "enum": ["completed", "failed", "interrupted", "running"]},
                "limit": {"type": "integer", "description": "Max trajectories to return (default 20, max 50)."},
            },
            "required": [],
        },
    ))


def _register_trajectory_inspect(registry: ActionRegistry) -> None:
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
                "trajectory_id": {"type": "string", "description": "UUID of the workspace trajectory to inspect."},
                "max_steps": {"type": "integer", "description": "Max step summaries to include (default 25, max 100)."},
            },
            "required": ["trajectory_id"],
        },
    ))


def _register_trajectory_diagnose(registry: ActionRegistry) -> None:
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
                "trajectory_id": {"type": "string", "description": "Optional UUID of a specific trajectory."},
                "source_runtime": {"type": "string", "description": "Optional runtime filter for workspace analytics."},
                "days": {"type": "integer", "description": "Optional lookback window in days (1-365)."},
            },
            "required": [],
        },
    ))


def register_trajectories_actions(registry: ActionRegistry) -> None:
    """Register workspace-scoped ATIF v2.0 trajectory actions for Auto."""
    _register_trajectories_list(registry)
    _register_trajectory_inspect(registry)
    _register_trajectory_diagnose(registry)
