"""PRD-318 US-101 (D10, D4, D5): workspace-level Composio app action switches.

When an owner or admin switches off actions for a connected app in Tools &
Integrations, ``WorkspaceToolConfig.configuration["disabled_actions"]`` holds
the switched-off action names for that workspace and app.

Rules:
- **Never saved = everything on.** No ``WorkspaceToolConfig`` row, or a row
  without the ``disabled_actions`` key, disables nothing.
- **Legacy ``enabled_actions`` is never enforced (D4).** Before PRD-318 the UI
  showed every switch off, so old ``enabled_actions`` lists may be accidental.
  They are ignored for enforcement and surfaced for review until someone saves.
- **Fail closed on read errors.** Callers enforcing switches for agents must not
  swallow DB/shape errors; :func:`disabled_actions_for_app` lets them propagate.
- **Three-name matching (101.2).** The executor checks the requested name, the
  cached ``original_action``, and the reconstructed ``APP_...`` name; a match on
  any of them refuses the call.
- **Platform jobs unaffected (D5).** Platform jobs run with
  ``skip_validation=True`` and bypass agent action switches.
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, Optional, Set
from uuid import UUID

from sqlalchemy.orm import Session

DISABLED_ACTIONS_KEY = "disabled_actions"
LEGACY_ENABLED_ACTIONS_KEY = "enabled_actions"
ACTION_DISABLED_ERROR_TYPE = "composio_action_disabled"
LEGACY_REVIEW_HEADER = "X-Legacy-Switches-Unreviewed"
LEGACY_REVIEW_MESSAGE = (
    "These switches were saved before they had any effect. "
    "Agents can use every action. Review and save."
)


def normalize_action_name(name: Any) -> str:
    """Upper-cased, trimmed action name, or empty string."""
    return str(name or "").strip().upper()


def _reconstructed_name(app_upper: str, action_upper: str) -> Optional[str]:
    """Build ``APP_ACTION_NAME`` for an unprefixed or space-separated action name."""
    if not app_upper or not action_upper:
        return None
    if action_upper.startswith(f"{app_upper}_"):
        return None
    return f"{app_upper}_{action_upper.replace(' ', '_').replace('-', '_')}"


def _expanded_names(app_upper: str, names: Iterable[Any]) -> Set[str]:
    """Normalize names and include reconstructed ``APP_...`` / underscore variants."""
    expanded: Set[str] = set()
    for raw in names:
        norm = normalize_action_name(raw)
        if not norm:
            continue
        expanded.add(norm)
        underscore = norm.replace("-", "_").replace(" ", "_")
        expanded.add(underscore)
        rebuilt = _reconstructed_name(app_upper, norm)
        if rebuilt:
            expanded.add(rebuilt)
    return expanded


def normalize_disabled_list(raw_actions: Any) -> list[str]:
    """Validate and normalize a ``disabled_actions`` payload into sorted unique uppercase names."""
    if not isinstance(raw_actions, list):
        raise ValueError("disabled_actions must be a list of action names")
    cleaned = {normalize_action_name(item) for item in raw_actions if isinstance(item, str) and item.strip()}
    if any(not isinstance(item, str) for item in raw_actions):
        raise ValueError("disabled_actions entries must be strings")
    return sorted(cleaned)


def has_legacy_unreviewed_switches(config_row: Any) -> bool:
    """True when the row only has a pre-PRD-318 ``enabled_actions`` list and no ``disabled_actions``."""
    if config_row is None:
        return False
    cfg = getattr(config_row, "configuration", None)
    if not isinstance(cfg, dict):
        return False
    return DISABLED_ACTIONS_KEY not in cfg and LEGACY_ENABLED_ACTIONS_KEY in cfg


def disabled_actions_from_config(config_row: Any, app_name: str) -> Set[str]:
    """Extract normalized disabled action names from one ``WorkspaceToolConfig`` row.

    Raises ``ValueError`` if stored ``configuration`` or ``disabled_actions`` is malformed so
    enforcing callers fail closed rather than silently allowing everything.
    """
    if config_row is None:
        return set()
    cfg = getattr(config_row, "configuration", None)
    if cfg is None:
        return set()
    if not isinstance(cfg, dict):
        raise ValueError("WorkspaceToolConfig.configuration must be a JSON object")
    if DISABLED_ACTIONS_KEY not in cfg:
        return set()
    raw = cfg[DISABLED_ACTIONS_KEY]
    if not isinstance(raw, list) or any(not isinstance(item, str) for item in raw):
        raise ValueError("WorkspaceToolConfig.configuration['disabled_actions'] must be a list of strings")
    return _expanded_names(normalize_action_name(app_name), raw)


def disabled_actions_for_app(db: Session, workspace_id: UUID, app_name: str) -> Set[str]:
    """Load the workspace's switched-off action names for ``app_name`` (fail-closed on errors)."""
    from core.models.tool_assignments import WorkspaceToolConfig

    clean_tool_id = str(app_name or "").strip().lower()
    if not clean_tool_id:
        return set()
    row = (
        db.query(WorkspaceToolConfig)
        .filter(
            WorkspaceToolConfig.workspace_id == workspace_id,
            WorkspaceToolConfig.tool_id == clean_tool_id,
        )
        .first()
    )
    return disabled_actions_from_config(row, app_name)


def disabled_actions_by_app(
    db: Session,
    workspace_id: Optional[UUID],
    app_names: Iterable[str],
) -> Dict[str, Set[str]]:
    """Batch-load switched-off actions keyed by uppercase app name (fail-closed on errors)."""
    from core.models.tool_assignments import WorkspaceToolConfig

    clean_ids = sorted({str(a or "").strip().lower() for a in app_names if str(a or "").strip()})
    if not workspace_id or not clean_ids:
        return {}
    rows = (
        db.query(WorkspaceToolConfig)
        .filter(
            WorkspaceToolConfig.workspace_id == workspace_id,
            WorkspaceToolConfig.tool_id.in_(clean_ids),
        )
        .all()
    )
    out: Dict[str, Set[str]] = {}
    for row in rows:
        app_upper = normalize_action_name(row.tool_id)
        disabled = disabled_actions_from_config(row, app_upper)
        if disabled:
            out[app_upper] = disabled
    return out


def is_action_disabled(disabled: Set[str], app_name: str, *candidate_names: Optional[str]) -> bool:
    """True when any candidate action name (or its reconstructed ``APP_...`` form) is switched off."""
    if not disabled:
        return False
    app_upper = normalize_action_name(app_name)
    candidates = _expanded_names(app_upper, (c for c in candidate_names if c))
    return bool(candidates & disabled)


def disabled_refusal(app_name: str, action_name: str) -> Dict[str, Any]:
    """Standard agent refusal payload when a workspace action switch is off."""
    app_upper = normalize_action_name(app_name)
    action_upper = normalize_action_name(action_name)
    return {
        "success": False,
        "error": (
            f"Action '{action_upper}' for {app_upper} is switched off for agents in this workspace. "
            f"Switch it back on in Tools & Integrations ({app_upper}) to allow agents to use it."
        ),
        "error_type": ACTION_DISABLED_ERROR_TYPE,
    }


def resolve_disabled_actions_payload(
    app_name: str,
    payload: Any,
    all_cached_actions: Iterable[str],
) -> tuple[list[str], int]:
    """Parse ``POST /api/tools/{app_name}/actions`` payload into ``(disabled_actions, enabled_count)``.

    Requires either ``disabled_actions`` or ``actions`` in ``payload`` (rejecting empty ``{}``
    so a malformed call cannot silently switch off every action). Handles display-name vs
    reconstructed ``APP_...`` variants consistently for both payload shapes.
    """
    if not isinstance(payload, dict):
        raise ValueError("Request body must be a JSON object")
    app_upper = normalize_action_name(app_name)
    cached_list = [normalize_action_name(a) for a in all_cached_actions if normalize_action_name(a)]

    if DISABLED_ACTIONS_KEY in payload:
        disabled = normalize_disabled_list(payload[DISABLED_ACTIONS_KEY])
        disabled_expanded = _expanded_names(app_upper, disabled)
        if cached_list:
            enabled_count = sum(1 for a in cached_list if not is_action_disabled(disabled_expanded, app_upper, a))
        else:
            raw_actions = payload.get("actions")
            enabled_count = len(raw_actions) if isinstance(raw_actions, list) else 0
        return disabled, enabled_count

    if "actions" not in payload:
        raise ValueError("Payload must include 'disabled_actions' or 'actions'")

    raw_enabled = payload["actions"]
    if not isinstance(raw_enabled, list) or any(not isinstance(item, str) for item in raw_enabled):
        raise ValueError("actions must be a list of strings")
    enabled_expanded = _expanded_names(app_upper, raw_enabled)
    disabled = sorted({
        a for a in cached_list
        if not is_action_disabled(enabled_expanded, app_upper, a)
    })
    enabled_count = len(cached_list) - len(disabled) if cached_list else len({
        normalize_action_name(a) for a in raw_enabled if a.strip()
    })
    return disabled, enabled_count


__all__ = [
    "ACTION_DISABLED_ERROR_TYPE",
    "DISABLED_ACTIONS_KEY",
    "LEGACY_ENABLED_ACTIONS_KEY",
    "LEGACY_REVIEW_HEADER",
    "LEGACY_REVIEW_MESSAGE",
    "disabled_actions_by_app",
    "disabled_actions_for_app",
    "disabled_actions_from_config",
    "disabled_refusal",
    "has_legacy_unreviewed_switches",
    "is_action_disabled",
    "normalize_action_name",
    "normalize_disabled_list",
    "resolve_disabled_actions_payload",
]
