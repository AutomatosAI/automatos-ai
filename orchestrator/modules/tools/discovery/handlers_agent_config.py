"""Agent-setting handlers for PlatformActionExecutor (PRD-299 wave 4): an agent's persona, model and plugins.

Each calls the functions its route calls, so the route and the action change an agent by one piece of code:

- ``platform_set_agent_persona`` (``PUT /api/agents/{id}/persona``, ``services.agent_persona``): the agent's
  persona (an active global persona or one of this workspace's), its own prompt and whether it speaks with that
  prompt. As on the route, the call replaces all three: a call with no ``persona_id`` leaves the agent with none.
  The workspace's own Auto row is changed only on a person's turn (``_driving_user_id``, which the executor
  stamps): its own prompt is Auto's soul, which the chat speaks with;
- ``platform_set_agent_model_config`` (``PUT /api/agents/{id}/model-config``): the fields the call sends are laid
  over the agent's stored model config, so every key it does not send stays (as the route's form sends back what
  it loaded, the platform-default marker of ``core.llm.auto_model_sync`` included); the whole passes the route's
  own checks (``api.agent_model_config.checked_model_config``) and ``max_tokens`` is held to the model's own
  output limit; then ``services.agent_model_config_save.save_model_config`` stores it as the route does;
- ``platform_set_agent_plugins`` (``PUT /api/agents/{id}/plugins``, ``services.agent_plugin_set``): the agent's
  plugins replaced by the list, in order; each must be switched on for the workspace, and their skills are
  given to the agent.

The bounds hold on every turn (``agent_config_fields``); a server key's call is held to its own rules as well
(``agent_config_key_writes``). A failure the platform did not word reads as a fixed sentence; the detail is in
the log.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional, Tuple
from uuid import UUID

from sqlalchemy.orm import Session

from modules.tools.discovery.agent_config_fields import (
    AGENT_ID, MAX_TOKENS, MODEL_CONFIG, MODEL_FIELDS, SET_PERSONA, SET_PLUGINS, agent_number, as_uuid, call_problem,
    plugin_ids,
)
from modules.tools.discovery.agent_config_key_writes import a_keys_config_write
from services.workspace_prompts.gate import PromptGateRefused

logger = logging.getLogger(__name__)

NOT_HERE = ("Agent id {id} is not in this workspace, so nothing was changed. platform_list_agents gives this "
            "workspace's agents.")
PERSONA_NOT_FOUND = ("No persona with that id can be given to this workspace's agents, so nothing was changed. "
                     "platform_list_personas gives the ones that can.")
AUTOS_SOUL = ("This is Auto's own row: its persona and its own prompt are what the chat speaks with, so only a "
              "person changes them (Settings, or asking Auto in chat). Nothing was changed.")
OVER_THE_LIMIT = ("max_tokens is {asked}, but {model} writes at most {most} tokens in one answer. Give {most} or "
                  "less. Nothing was changed.")
PLUGINS_NOT_ON = ("Not every plugin is switched on for this workspace: {ids}. Switch them on (or leave them out) "
                  "and try again. Nothing was changed.")
WRITE_FAILED = "The agent could not be changed just now, so nothing was changed. Try again later."
PERSONA_SET = "Agent '{name}' now has persona {persona}{custom}."
NO_PERSONA = "no persona"
SPEAKS_CUSTOM = ", and speaks with its own prompt"
MODEL_SET = "Agent '{name}' now runs on {model} (through {provider})."


def _failed(error: str) -> Dict[str, Any]:
    return {"success": False, "error": error}


def _agent(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Tuple[Optional[Any], Optional[str]]:
    """(the agent the call names in this workspace, None), or (None, why not)."""
    from core.models import Agent

    number = agent_number(params.get(AGENT_ID))
    agent = db.query(Agent).filter(Agent.id == number, Agent.workspace_id == workspace_id).first()
    return (agent, None) if agent is not None else (None, NOT_HERE.format(id=number))


def _autos_row_refused(agent: Any, params: Dict[str, Any]) -> bool:
    """Auto's own row is changed only on a person's turn: never a key's, an agent's run or a visitor's."""
    from core.security.surface import keyed_turn
    from services.orchestrator_auto_agent import is_workspace_auto

    if not is_workspace_auto(agent):
        return False
    return keyed_turn() or not params.get("_driving_user_id")


def _persona_message(agent: Any, view: Dict[str, Any]) -> str:
    persona = f"'{view['persona_name']}'" if view.get("persona_name") else NO_PERSONA
    custom = SPEAKS_CUSTOM if view.get("use_custom_persona") else ""
    return PERSONA_SET.format(name=agent.name, persona=persona, custom=custom)


@a_keys_config_write(SET_PERSONA)  # PRD-299: never a protected agent on a key's turn
async def set_agent_persona(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Set an agent's persona, its own prompt and whether it speaks with that prompt (all three, as the route)."""
    from services import agent_persona
    from services.personas import PersonaElsewhere, PersonaNotFound

    problem = call_problem(SET_PERSONA, params)
    if problem:
        return _failed(problem)
    agent, why = _agent(db, workspace_id, params)
    if agent is None:
        return _failed(why)
    if _autos_row_refused(agent, params):
        return _failed(AUTOS_SOUL)
    try:
        agent = agent_persona.set_agent_persona(db, workspace_id, agent, as_uuid(params.get("persona_id")),
                                                params.get("custom_prompt"), bool(params.get("use_custom")))
    except (PersonaNotFound, PersonaElsewhere):
        db.rollback()
        return _failed(PERSONA_NOT_FOUND)
    except PromptGateRefused as refused:  # PRD-307 §4.3: a persona in use is tested before it changes
        db.rollback()
        return _failed(str(refused))
    except Exception:  # noqa: BLE001 — logged; nothing was changed
        db.rollback()
        logger.exception("[agent-config] could not set the persona of agent %s", agent.id)
        return _failed(WRITE_FAILED)
    view = agent_persona.agent_persona_view(db, agent, workspace_id)
    return {"success": True, "persona": view, "message": _persona_message(agent, view)}


def _over_the_limit(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Optional[str]:
    """Why ``max_tokens`` is more than the model writes in one answer; None within its limit or when unset."""
    from api.llm_marketplace import route_for_workspace

    asked = params.get(MAX_TOKENS)
    if asked is None:
        return None
    model = route_for_workspace(db, params["model_id"], params.get("provider"), workspace_id)
    most = int(getattr(model, "max_output_tokens", 0) or 0) if model is not None else 0
    if most > 0 and asked > most:
        return OVER_THE_LIMIT.format(asked=asked, model=params["model_id"], most=most)
    return None


def _checked(db: Session, workspace_id: UUID, agent: Any, params: Dict[str, Any]) -> Tuple[Optional[dict], str]:
    """(the model config as the route stores it, "") or (None, the route's own refusal). The fields the call sends
    are laid over the agent's stored model config: a key it does not send is kept, as the route's form keeps it."""
    from fastapi import HTTPException

    from api.agent_model_config import checked_model_config

    stored = dict(getattr(agent, "model_config", None) or {})
    sent = {field: params[field] for field in sorted(MODEL_FIELDS) if params.get(field) is not None}
    try:
        return checked_model_config(db, workspace_id, agent, {**stored, **sent}), ""
    except HTTPException as refused:
        return None, str(refused.detail)


@a_keys_config_write(MODEL_CONFIG)  # PRD-299: never a protected or session agent on a key's turn
async def set_agent_model_config(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Set an agent's model configuration: the fields sent, over the stored ones, held to the route's checks and
    the model's output limit."""
    from services.agent_model_config_save import save_model_config

    problem = call_problem(MODEL_CONFIG, params)
    if problem:
        return _failed(problem)
    agent, why = _agent(db, workspace_id, params)
    if agent is None:
        return _failed(why)
    try:
        over = _over_the_limit(db, workspace_id, params)
        checked, refusal = (None, over) if over else _checked(db, workspace_id, agent, params)
        if checked is None:
            db.rollback()
            return _failed(refusal)
        stored = save_model_config(db, workspace_id, agent, checked)
    except Exception:  # noqa: BLE001 — logged; nothing was changed
        db.rollback()
        logger.exception("[agent-config] could not set the model of agent %s", agent.id)
        return _failed(WRITE_FAILED)
    return {"success": True, "agent_id": agent.id, "model_config": stored,
            "message": MODEL_SET.format(name=agent.name, model=stored.get("model_id"),
                                        provider=stored.get("provider"))}


@a_keys_config_write(SET_PLUGINS)  # PRD-299: a key's new plugin waits for a person; held again after the yes
async def set_agent_plugins(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Replace an agent's plugins with the list, in order, and give it their skills."""
    from services import agent_plugin_set

    problem = call_problem(SET_PLUGINS, params)
    if problem:
        return _failed(problem)
    agent, why = _agent(db, workspace_id, params)
    if agent is None:
        return _failed(why)
    try:
        done = agent_plugin_set.set_agent_plugins(db, workspace_id, agent.id, plugin_ids(params))
        db.commit()
    except agent_plugin_set.PluginsNotEnabled as refused:
        db.rollback()
        return _failed(PLUGINS_NOT_ON.format(ids=", ".join(str(one) for one in refused.not_enabled)))
    except Exception:  # noqa: BLE001 — logged; nothing was changed
        db.rollback()
        logger.exception("[agent-config] could not set the plugins of agent %s", agent.id)
        return _failed(WRITE_FAILED)
    return agent_plugin_set.answer(agent.id, done)


__all__ = ["AUTOS_SOUL", "NOT_HERE", "OVER_THE_LIMIT", "PERSONA_NOT_FOUND", "PLUGINS_NOT_ON", "WRITE_FAILED",
           "set_agent_model_config", "set_agent_persona", "set_agent_plugins"]
