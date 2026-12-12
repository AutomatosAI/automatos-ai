"""PRD-273 US-273-07 (§5.4 step 7) — restore Auto's soul, configuration, and allow-listed
workspace settings (brand kit, orchestrator block without llm/model, voice_live, push).

Writes through ``api/workspaces._merge_orchestrator`` and
``services/orchestrator_auto_agent.sync_auto_configuration`` while preserving the target install's
own provider/model (``llm``, ``model``, ``model_config``) and secret blocks (``byok_overrides``,
``integrations``) (§8-Q7).
"""
from __future__ import annotations

import logging
from copy import deepcopy
from datetime import datetime, timezone
from typing import Any, Dict, Mapping, Optional
from uuid import UUID

from sqlalchemy.orm import Session
from sqlalchemy.orm.attributes import flag_modified

from core.models import Agent
from core.models.workspaces import Workspace
from services.orchestrator_auto_agent import AUTO_CONFIG_FIELDS, auto_row, sync_auto_configuration
from services.workspace_move.auto_part import (
    ALLOWED_SETTINGS_KEYS, ORCHESTRATOR_DROPPED_KEYS, ORCHESTRATOR_KEYS, allowed_settings,
)
from services.workspace_move.rules import scrubbed

logger = logging.getLogger(__name__)


def _ensure_auto_agent(db: Session, workspace_id: UUID) -> Agent:
    """Return the target workspace's Auto agent row, seeding one inside the open transaction."""
    agent = auto_row(db, workspace_id)
    if agent is not None:
        return agent
    from core.seeds.seed_auto_agent import seed_auto_agent

    agent = seed_auto_agent(db, workspace_id)
    db.flush()
    return agent


def _sanitize_orchestrator(incoming_orch: Mapping[str, Any]) -> Dict[str, Any]:
    """Keep only allow-listed orchestrator fields that pass vocabulary/harness validation."""
    from api.workspaces import _ORCHESTRATOR_VOCABULARIES
    from services.harness_mode import validate_harness_update

    clean: Dict[str, Any] = {}
    for key in ORCHESTRATOR_KEYS:
        if key not in incoming_orch or key in ORCHESTRATOR_DROPPED_KEYS:
            continue
        val = incoming_orch[key]
        vocab = _ORCHESTRATOR_VOCABULARIES.get(key)
        if vocab is not None and val not in vocab:
            continue
        if key == "preferred_channel" and val is not None and not isinstance(val, str):
            continue
        if key == "heartbeat" and not isinstance(val, Mapping):
            continue
        if key == "harness":
            try:
                validate_harness_update(val)
            except (TypeError, ValueError):
                continue
        clean[key] = deepcopy(val)
    return clean


def _sanitize_brand_kit(existing: Any, incoming: Any) -> Optional[Dict[str, Any]]:
    """Drop server-managed file paths (logo/font paths) and validate via ``validate_brand_kit``."""
    if not isinstance(incoming, Mapping):
        return None
    from pydantic import ValidationError
    from modules.documents.brand_kit import SERVER_MANAGED_FIELDS, UPDATED_AT_FIELD, validate_brand_kit

    stripped = {k: deepcopy(v) for k, v in incoming.items() if k not in SERVER_MANAGED_FIELDS}
    existing_dict = dict(existing) if isinstance(existing, Mapping) else None
    try:
        validated = validate_brand_kit(stripped, existing_dict)
    except (ValidationError, ValueError, TypeError):
        logger.warning("[workspace-move] skipped invalid incoming brand_kit during import")
        return None
    validated[UPDATED_AT_FIELD] = datetime.now(timezone.utc).isoformat()
    return validated


def _sanitize_voice_live(incoming: Any) -> Optional[Dict[str, Any]]:
    """Validate incoming ``voice_live`` settings through the canonical validator."""
    if not isinstance(incoming, Mapping):
        return None
    from modules.voice.live_settings import validate_voice_live_update

    try:
        return validate_voice_live_update(deepcopy(dict(incoming)))
    except (ValueError, TypeError):
        logger.warning("[workspace-move] skipped invalid incoming voice_live during import")
        return None


def _merge_one_setting(current: Dict[str, Any], key: str, value: Any) -> bool:
    if key == "orchestrator" and isinstance(value, Mapping):
        from api.workspaces import _merge_orchestrator

        existing_orch = current.get("orchestrator") if isinstance(current.get("orchestrator"), Mapping) else {}
        merged = _merge_orchestrator(dict(existing_orch), _sanitize_orchestrator(value))
        for dropped in ORCHESTRATOR_DROPPED_KEYS:
            if dropped in existing_orch:
                merged[dropped] = deepcopy(existing_orch[dropped])
            else:
                merged.pop(dropped, None)
        current["orchestrator"] = merged
        return True
    if key == "brand_kit":
        validated = _sanitize_brand_kit(current.get("brand_kit"), value)
        if validated is None:
            return False
        current["brand_kit"] = validated
        return True
    if key == "voice_live":
        validated = _sanitize_voice_live(value)
        if validated is None:
            return False
        current["voice_live"] = validated
        return True
    current[key] = deepcopy(value)
    return True


def _merge_workspace_settings(workspace: Workspace, incoming: Mapping[str, Any]) -> list[str]:
    current = dict(workspace.settings or {})
    applied_keys: list[str] = []
    for key in ALLOWED_SETTINGS_KEYS:
        if key in incoming and _merge_one_setting(current, key, incoming[key]):
            applied_keys.append(key)
    if applied_keys:
        workspace.settings = current
        flag_modified(workspace, "settings")
    return applied_keys


def _apply_auto_agent(auto_agent: Agent, auto_doc: Optional[Mapping[str, Any]],
                      incoming_orch: Mapping[str, Any]) -> Any:
    source_auto_id = None
    auto_entry = (auto_doc or {}).get("agent") if isinstance(auto_doc, Mapping) else None
    if isinstance(auto_entry, Mapping):
        source_auto_id = auto_entry.get("source_agent_id")
        prompt = auto_entry.get("custom_persona_prompt")
        if isinstance(prompt, str) and prompt.strip():
            auto_agent.custom_persona_prompt = prompt
        if isinstance(auto_entry.get("use_custom_persona"), bool):
            auto_agent.use_custom_persona = auto_entry["use_custom_persona"]
        cfg = auto_entry.get("configuration")
        if isinstance(cfg, Mapping):
            auto_agent.configuration = {**(auto_agent.configuration or {}), **scrubbed(deepcopy(dict(cfg)))}
            flag_modified(auto_agent, "configuration")

    sync_payload = {k: incoming_orch[k] for k in ("personality_mode", *AUTO_CONFIG_FIELDS) if k in incoming_orch}
    if sync_payload:
        sync_auto_configuration(auto_agent, sync_payload)
    return source_auto_id


def apply_workspace_and_auto(
    db: Session,
    workspace_id: UUID,
    workspace_doc: Optional[Mapping[str, Any]],
    auto_doc: Optional[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Apply ``workspace.json`` and ``auto.json`` inside the caller's open transaction."""
    workspace = db.query(Workspace).filter(Workspace.id == workspace_id).first()
    if workspace is None:
        raise ValueError("Target workspace does not exist.")
    incoming_raw = (workspace_doc or {}).get("settings") if isinstance(workspace_doc, Mapping) else {}
    incoming = allowed_settings(incoming_raw if isinstance(incoming_raw, Mapping) else {})
    applied_keys = _merge_workspace_settings(workspace, incoming)
    auto_agent = _ensure_auto_agent(db, workspace_id)
    orch = incoming.get("orchestrator") if isinstance(incoming.get("orchestrator"), Mapping) else {}
    source_auto_id = _apply_auto_agent(auto_agent, auto_doc, orch)
    db.flush()
    return {"auto_agent_id": auto_agent.id, "source_auto_agent_id": source_auto_id, "settings_keys": applied_keys}


def apply_heartbeat_after_commit(workspace_id: UUID, settings: Optional[Mapping[str, Any]]) -> None:
    """Best-effort heartbeat schedule refresh after the Auto category commits."""
    try:
        from services.heartbeats.orchestrator_schedule import apply_saved_heartbeat

        apply_saved_heartbeat(str(workspace_id), dict(settings or {}))
    except (RuntimeError, ValueError, OSError):
        logger.debug("[workspace-move] heartbeat refresh skipped after import for ws=%s", workspace_id, exc_info=True)


__all__ = ["apply_heartbeat_after_commit", "apply_workspace_and_auto"]
