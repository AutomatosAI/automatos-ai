"""PRD-300: the "Model for dashboards" setting, one of Auto's settings (Settings > Auto).

Building a dashboard is the hardest thing Auto is asked to write: feeds against connected apps and a page
document. A workspace may run what is asked on the Dashboards page on a stronger model while Auto's everyday
chat stays on its own.

* Stored in the workspace's settings, beside Auto's other settings that are not on Auto's row:
  ``settings.orchestrator.dashboards_model = {"provider": ..., "model_id": ...}``. Nothing stored is the
  default, "Same as Auto". No migration: ``workspaces.settings`` is JSON.
* On the wire (``GET``/``PUT /api/workspaces/current/orchestrator``) it is ``dashboards_model``: that pair,
  or null. Its default is null; ``stored`` names ``dashboards_model.provider`` and ``dashboards_model.model_id``
  once a model is saved, and both are in ``reset_paths``: a reset of either removes the setting
  (``services.auto_settings_values``). A save sends the pair, or null to go back to "Same as Auto".
* A save is held to the checks a save of Auto's own model runs (``api.orchestrator_model_check``).
* A turn moves onto it only from the Dashboards page, for an owner or admin (``api.chat_dashboards_model``),
  through ``consumers.chatbot.spoken_model.TurnAgents``.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Mapping, Optional

from consumers.chatbot.lean_request import ALLOW_LIST_MODEL_ID_MAX_CHARS, ALLOW_LIST_PROVIDER_MAX_CHARS, TurnModel

logger = logging.getLogger(__name__)

DASHBOARDS_MODEL = "dashboards_model"
PROVIDER = "provider"
MODEL_ID = "model_id"
# The model is one choice: its provider and model are stored, read as stored and reset together.
DASHBOARDS_MODEL_PATHS = (f"{DASHBOARDS_MODEL}.{PROVIDER}", f"{DASHBOARDS_MODEL}.{MODEL_ID}")
NOT_A_MODEL = (
    f'{DASHBOARDS_MODEL} must be null or {{"provider": ..., "model_id": ...}}, the provider up to '
    f"{ALLOW_LIST_PROVIDER_MAX_CHARS} characters and the model id up to {ALLOW_LIST_MODEL_ID_MAX_CHARS}"
)


class DashboardsModelInvalid(ValueError):
    """A saved value that is neither null nor a provider and a model."""


def _text(value: Any, limit: int) -> Optional[str]:
    """``value`` stripped, when it is text of 1 to ``limit`` characters; else None."""
    if not isinstance(value, str):
        return None
    text = value.strip()
    return text if 0 < len(text) <= limit else None


def _pair(value: Any) -> Optional[Dict[str, str]]:
    """A NEW ``{"provider", "model_id"}`` from ``value``, or None when it is not one."""
    if not isinstance(value, Mapping) or set(value) - {PROVIDER, MODEL_ID}:
        return None
    provider = _text(value.get(PROVIDER), ALLOW_LIST_PROVIDER_MAX_CHARS)
    model_id = _text(value.get(MODEL_ID), ALLOW_LIST_MODEL_ID_MAX_CHARS)
    return {PROVIDER: provider, MODEL_ID: model_id} if provider and model_id else None


def checked_dashboards_model(value: Any) -> Optional[Dict[str, str]]:
    """A save's value: None for null ("Same as Auto"), else the pair stripped. Anything else raises
    ``DashboardsModelInvalid`` with the sentence the save answers."""
    if value is None:
        return None
    pair = _pair(value)
    if pair is None:
        raise DashboardsModelInvalid(NOT_A_MODEL)
    return pair


def with_dashboards_model(block: Mapping[str, Any], payload: Mapping[str, Any]) -> Dict[str, Any]:
    """A NEW orchestrator block: ``block`` with the payload's model for dashboards stored, or removed when the
    payload sends null; ``block`` as it is when the payload does not name the setting. The payload was checked."""
    if DASHBOARDS_MODEL not in payload:
        return dict(block)
    rest = {key: value for key, value in block.items() if key != DASHBOARDS_MODEL}
    pair = checked_dashboards_model(payload[DASHBOARDS_MODEL])
    return rest if pair is None else {**rest, DASHBOARDS_MODEL: pair}


def without_dashboards_model(block: Mapping[str, Any]) -> Dict[str, Any]:
    """A NEW orchestrator block with no model for dashboards: "Same as Auto" again."""
    return {key: value for key, value in block.items() if key != DASHBOARDS_MODEL}


def stored_pair(block: Mapping[str, Any]) -> Optional[Dict[str, str]]:
    """The pair the orchestrator block stores, or None when none is (or what is stored is not one)."""
    return _pair(block.get(DASHBOARDS_MODEL)) if isinstance(block, Mapping) else None


def stored_paths(block: Mapping[str, Any]) -> List[str]:
    """The read's ``stored`` paths for the setting: both of the pair's once one is stored."""
    return list(DASHBOARDS_MODEL_PATHS) if stored_pair(block) else []


def turn_model_of(settings: Optional[Mapping[str, Any]]) -> Optional[TurnModel]:
    """The model for dashboards a workspace's settings store, as the model a turn moves to; None for "Same as
    Auto". The provider is lower-cased as a lean request's is; the factory corrects the pair when the turn runs."""
    orchestrator = settings.get("orchestrator") if isinstance(settings, Mapping) else None
    pair = stored_pair(orchestrator if isinstance(orchestrator, Mapping) else {})
    return TurnModel(provider=pair[PROVIDER].lower(), model=pair[MODEL_ID]) if pair else None


__all__ = [
    "DASHBOARDS_MODEL", "DASHBOARDS_MODEL_PATHS", "DashboardsModelInvalid", "NOT_A_MODEL",
    "checked_dashboards_model", "stored_pair", "stored_paths", "turn_model_of", "with_dashboards_model",
    "without_dashboards_model",
]
