"""Beside each of Auto's settings, its default and whether a value is stored (PRD-293 US-207).

``GET /api/workspaces/current/orchestrator`` answers Auto's settings with the defaults filled in, so a
value alone cannot say whether one is stored. Beside the values the read carries:

* ``defaults``: the value each setting takes when nothing is stored, in the values' own shape. Auto's
  model defaults to the install's default (``core.llm.new_agent_model.default_route``); ``llm`` is null
  when that could not be read.
* ``stored``: the path of each setting a value is stored for, in the workspace's settings or on Auto's
  row (``thinking_level``, ``heartbeat.interval_minutes``, ``llm.temperature``). A stored value equal to
  its default is still stored. Auto's row is seeded with its configuration and model settings, so those
  read as stored from the start; Auto's model is stored only once the workspace chose one, not while it
  follows the install's default (``core.llm.auto_model_sync.is_inheriting``).
* ``reset_paths``: the settings a reset takes back to their default (``POST .../orchestrator/reset``,
  for owners and admins, as a save): the stored value is removed from the workspace's settings and from
  Auto's row, so the default applies again. Personality and soul are not among them: the chat speaks with
  the soul on Auto's row, which has no empty state; choosing a personality is how it changes. Nor is the
  output limit: with none stored, an Auto turn takes the agent-run budget, not the figure the read shows.

PRD-300: the model for dashboards (``services.dashboards_model_setting``) is held in the workspace's settings. Its
default is null ("Same as Auto"); ``stored`` names both paths of its pair once one is saved, and a reset of either
path removes it.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Mapping, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field

from services.dashboards_model_setting import DASHBOARDS_MODEL_PATHS, stored_paths, without_dashboards_model
from services.harness_mode import RETIRED_HARNESS_KEYS
from services.orchestrator_auto_agent import (
    AUTO_CONFIG_FIELDS,
    FOLLOWS_INSTALL_DEFAULT,
    LLM_KEYS,
    ROUTE_KEYS,
    auto_llm_view,
)

logger = logging.getLogger(__name__)

ORCHESTRATOR = "orchestrator"
HEARTBEAT = "heartbeat"
HARNESS = "harness"
LLM = "llm"
PERSONALITY_MODE = "personality_mode"
CUSTOM_SOUL = "custom_soul"
HARNESS_MODE = "mode"
SEPARATOR = "."
# The settings held only in the workspace's settings, besides the heartbeat's and HARNESS's.
WORKSPACE_FIELDS = ("preferred_channel",)
# The model settings an Auto turn reads with the same default as the read's when none is stored.
LLM_RESETTABLE = ("temperature",)
# The longest setting path a reset names (``heartbeat.active_hours_start``), with room to spare.
PATH_MAX_LENGTH = 64
# A reset's refusal for a setting it cannot take back (not in ``reset_paths``).
NO_RESET = "This setting has no default to go back to."


def _path(*parts: str) -> str:
    return SEPARATOR.join(parts)


HARNESS_MODE_PATH = _path(HARNESS, HARNESS_MODE)
# Auto's model is one choice: its provider and model together.
ROUTE_PATHS = tuple(_path(LLM, key) for key in ROUTE_KEYS)


class ResetRequest(BaseModel):
    """One of Auto's settings, by its path in the read (``heartbeat.interval_minutes``)."""

    model_config = ConfigDict(extra="forbid")

    path: str = Field(..., min_length=1, max_length=PATH_MAX_LENGTH)


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _without(mapping: Mapping[str, Any], keys: Tuple[str, ...]) -> Dict[str, Any]:
    return {key: value for key, value in mapping.items() if key not in keys}


def orchestrator_block(settings: Optional[Mapping[str, Any]]) -> Mapping[str, Any]:
    """The workspace's stored ``settings.orchestrator``, or {}."""
    return _mapping(_mapping(settings).get(ORCHESTRATOR))


def reset_paths(defaults: Mapping[str, Any]) -> Tuple[str, ...]:
    """Every setting a reset can take back to its default."""
    heartbeat = tuple(_path(HEARTBEAT, key) for key in _mapping(defaults.get(HEARTBEAT)))
    llm = tuple(_path(LLM, key) for key in LLM_RESETTABLE)
    return (*AUTO_CONFIG_FIELDS, *WORKSPACE_FIELDS, *heartbeat, HARNESS_MODE_PATH, *ROUTE_PATHS, *llm,
            *DASHBOARDS_MODEL_PATHS)


def install_default_llm() -> Dict[str, str]:
    """Auto's model when the workspace chose none: the install's default provider and model."""
    from core.llm.new_agent_model import default_route

    provider, model_id = default_route()
    return {"provider": provider, "model_id": model_id}


def llm_defaults() -> Optional[Dict[str, Any]]:
    """Each model setting's default; None when the install's default model could not be read (logged)."""
    try:
        route = install_default_llm()
    except Exception:
        logger.exception("Could not read the install's default model for Auto's settings")
        return None
    fallbacks = {key: value for key, value in auto_llm_view({}).items() if key != FOLLOWS_INSTALL_DEFAULT}
    return {**fallbacks, **route}


def _stored_in_settings(block: Mapping[str, Any], defaults: Mapping[str, Any]) -> List[str]:
    """The paths the workspace's own settings hold a value for."""
    top = [key for key in (PERSONALITY_MODE, *AUTO_CONFIG_FIELDS, *WORKSPACE_FIELDS) if key in block]
    heartbeat = _mapping(block.get(HEARTBEAT))
    beats = [_path(HEARTBEAT, key) for key in _mapping(defaults.get(HEARTBEAT)) if key in heartbeat]
    harness = _mapping(block.get(HARNESS))
    mode = [HARNESS_MODE_PATH] if any(key in harness for key in (HARNESS_MODE, *RETIRED_HARNESS_KEYS)) else []
    return [*top, *beats, *mode, *stored_paths(block)]


def _stored_model(model_config: Mapping[str, Any]) -> List[str]:
    """The model settings Auto's row holds: its model only while it is the workspace's own choice."""
    from core.llm.auto_model_sync import is_inheriting

    chosen = bool(model_config.get("model_id")) and not is_inheriting(model_config)
    rest = [_path(LLM, key) for key in LLM_KEYS if key not in ROUTE_KEYS and key in model_config]
    return [*(ROUTE_PATHS if chosen else ()), *rest]


def _stored_on_auto(auto_agent: Any, view: Mapping[str, Any]) -> List[str]:
    """The paths Auto's row holds a value for; ``view`` is the read's values (the soul as shown)."""
    configuration = _mapping(auto_agent.configuration)
    persona = configuration.get(PERSONALITY_MODE) or auto_agent.custom_persona_prompt
    fields = [key for key in AUTO_CONFIG_FIELDS if configuration.get(key)]
    return [*([PERSONALITY_MODE] if persona else []), *([CUSTOM_SOUL] if view.get(CUSTOM_SOUL) else []),
            *fields, *_stored_model(_mapping(auto_agent.model_config))]


def read_facts(settings: Optional[Mapping[str, Any]], auto_agent: Any, view: Mapping[str, Any],
               defaults: Mapping[str, Any]) -> Dict[str, Any]:
    """``defaults``, ``stored`` and ``reset_paths`` for the read. ``auto_agent`` is None when Auto's row
    could not be read: then only the workspace's settings are reported, and no model default."""
    on_auto = _stored_on_auto(auto_agent, view) if auto_agent is not None else []
    stored = [*_stored_in_settings(orchestrator_block(settings), defaults), *on_auto]
    copied = {key: dict(value) if isinstance(value, Mapping) else value for key, value in defaults.items()}
    return {
        "defaults": {**copied, LLM: llm_defaults() if auto_agent is not None else None},
        "stored": list(dict.fromkeys(stored)),
        "reset_paths": list(reset_paths(defaults)),
    }


def reset_settings(settings: Optional[Mapping[str, Any]], path: str) -> Dict[str, Any]:
    """A NEW settings dict: ``settings`` without the value its orchestrator block stores for ``path``."""
    block = orchestrator_block(settings)
    head, _, key = path.partition(SEPARATOR)
    if head == HEARTBEAT and HEARTBEAT in block:
        block = {**block, HEARTBEAT: _without(_mapping(block[HEARTBEAT]), (key,))}
    elif path == HARNESS_MODE_PATH and HARNESS in block:
        block = {**block, HARNESS: _without(_mapping(block[HARNESS]), (HARNESS_MODE, *RETIRED_HARNESS_KEYS))}
    elif path in DASHBOARDS_MODEL_PATHS:
        block = without_dashboards_model(block)
    else:
        block = _without(block, (path,))
    return {**_mapping(settings), ORCHESTRATOR: block}


def reset_auto_row(auto_agent: Any, path: str) -> None:
    """Take the value Auto's row stores for ``path`` off it: a configuration field is removed, a model
    setting is removed, and the model goes back to following the install's default."""
    from sqlalchemy.orm.attributes import flag_modified

    if path in AUTO_CONFIG_FIELDS:
        auto_agent.configuration = _without(_mapping(auto_agent.configuration), (path,))
        flag_modified(auto_agent, "configuration")
    elif path in ROUTE_PATHS:
        from core.llm.auto_model_sync import inheriting_model_config

        route = install_default_llm()
        auto_agent.model_config = inheriting_model_config(
            _mapping(auto_agent.model_config), (route["provider"], route["model_id"]))
        flag_modified(auto_agent, "model_config")
    elif path.startswith(LLM + SEPARATOR):
        auto_agent.model_config = _without(_mapping(auto_agent.model_config), (path.partition(SEPARATOR)[2],))
        flag_modified(auto_agent, "model_config")
