"""Persona handlers for PlatformActionExecutor (PRD-299 wave 4): the persona routes' work, for Auto, agents and keys.

Each calls ``services.personas``, the functions ``api/personas.py`` calls, so a persona is listed, read, made,
changed and deleted by one piece of code:

- ``platform_list_personas`` (``GET /api/personas``): the platform's active personas and the workspace's own,
  as summaries (no system prompt), one page at a time, with the total that matches;
- ``platform_get_persona`` (``GET /api/personas/{id}``): one persona whole. Another workspace's persona, and an
  inactive one, answer as one that is not there, on every turn;
- ``platform_create_persona``, ``platform_update_persona``, ``platform_delete_persona`` (the workspace persona
  routes): a persona of this workspace's own, made, changed or deleted. A platform persona cannot be changed or
  deleted. The bounds hold on every turn (``persona_key_writes``), and a server key's call is held to its own
  rules there as well.

A widget visitor's turn reads a persona as a summary, never its prompt. A failure the platform did not word
reads as a fixed sentence; the detail is in the log.
"""
from __future__ import annotations

import logging
from typing import Any, Dict
from uuid import UUID

from sqlalchemy.orm import Session

from modules.tools.discovery import persona_key_writes as rules
from modules.tools.discovery.persona_key_writes import CREATE, DELETE, UPDATE, a_keys_persona_write
from services import personas
from services.workspace_prompts.gate import PromptGateRefused

logger = logging.getLogger(__name__)

READ_FAILED = "The personas could not be read just now. Try again later."
WRITE_FAILED = "The persona could not be saved just now, so nothing was changed. Try again later."
NOTHING_TO_CHANGE = ("Nothing was changed: give at least one of name, description, system_prompt, voice_description, "
                     "category or suggested_temperature.")
MADE = ("Persona '{name}' made for this workspace (persona_id {id}). No agent uses it yet: platform_set_agent_persona "
        "gives it to one.")
CHANGED = "Persona '{name}' changed. {count} of this workspace's agents use it and speak with the new words."
DELETED = "Persona '{name}' deleted. {count} of this workspace's agents used it and now have no persona."
ALL = "all"


def _failed(error: str) -> Dict[str, Any]:
    return {"success": False, "error": error}


def _as_a_visitor() -> bool:
    """A widget visitor's turn reads a persona's summary only (a server key holding agents:read reads it whole)."""
    from core.auth.scopes import AGENTS_READ
    from core.security.surface import visitor_view

    return visitor_view(AGENTS_READ)


async def list_personas(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """The personas this workspace can use, by category then name: one page of summaries and the total."""
    problem = rules.list_problem(params)
    if problem:
        return _failed(problem)
    scope = params.get("scope") or ALL
    limit, offset = params.get("limit") or rules.LIMIT_DEFAULT, params.get("offset") or 0
    try:
        found = personas.list_personas(db, workspace_id, params.get("category"), None if scope == ALL else scope)
    except Exception:  # noqa: BLE001 — logged; the caller reads a fixed sentence
        logger.exception("[personas] could not list the personas of workspace %s", workspace_id)
        return _failed(READ_FAILED)
    page = [personas.persona_summary(persona) for persona in found[offset:offset + limit]]
    return {"success": True, "personas": page, "count": len(page), "total": len(found), "offset": offset}


async def get_persona(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """One persona whole by its id; another workspace's, an inactive one and none answer alike."""
    wanted = rules.persona_uuid(params.get("persona_id"))
    if wanted is None:
        return _failed(rules.NOT_AN_ID)
    try:
        persona = personas.get_persona(db, workspace_id, wanted)
    except (personas.PersonaNotFound, personas.PersonaElsewhere):
        return _failed(rules.PERSONA_NOT_FOUND)
    except Exception:  # noqa: BLE001 — logged; the caller reads a fixed sentence
        logger.exception("[personas] could not read persona %s", wanted)
        return _failed(READ_FAILED)
    seen = personas.persona_summary(persona) if _as_a_visitor() else personas.persona_out(persona)
    return {"success": True, "persona": seen}


def _fields(params: Dict[str, Any]) -> Dict[str, Any]:
    return {field: params[field] for field in personas.PERSONA_FIELDS if params.get(field) is not None}


@a_keys_persona_write(CREATE)  # PRD-299: a key's persona is held to the key's rules
async def create_persona(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """A new persona of this workspace's own; no agent is given it."""
    problem = rules.fields_problem(CREATE, params)
    if problem:
        return _failed(problem)
    try:
        persona = personas.create_workspace_persona(db, workspace_id, _fields(params))
    except Exception:  # noqa: BLE001 — logged; nothing was made
        db.rollback()
        logger.exception("[personas] could not make a persona in workspace %s", workspace_id)
        return _failed(WRITE_FAILED)
    return {"success": True, "persona": personas.persona_out(persona),
            "message": MADE.format(name=persona.name, id=persona.id)}


@a_keys_persona_write(UPDATE)  # PRD-299: on a key's turn, never a protected agent's persona
async def update_persona(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """One of this workspace's own personas changed: the fields the call gives."""
    problem = rules.fields_problem(UPDATE, params) or rules.target_problem(db, workspace_id, params)[0]
    if problem:
        return _failed(problem)
    fields = _fields(params)
    if not fields:
        return _failed(NOTHING_TO_CHANGE)
    wanted = rules.persona_uuid(params.get("persona_id"))
    try:
        persona = personas.update_workspace_persona(db, workspace_id, wanted, fields)
        using = personas.agents_using(db, workspace_id, wanted)
    except PromptGateRefused as refused:  # PRD-307 §4.3: agents speak with it, so its new words are tested first
        db.rollback()
        return _failed(str(refused))
    except Exception:  # noqa: BLE001 — logged; nothing was changed
        db.rollback()
        logger.exception("[personas] could not change persona %s", wanted)
        return _failed(WRITE_FAILED)
    return {"success": True, "persona": personas.persona_out(persona), "agents_using_it": using,
            "message": CHANGED.format(name=persona.name, count=using)}


@a_keys_persona_write(DELETE)  # PRD-299: held to the key's rule again on the run after a person's yes
async def delete_persona(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """One of this workspace's own personas deleted; every agent that used it goes back to no persona."""
    problem = rules.fields_problem(DELETE, params) or rules.target_problem(db, workspace_id, params)[0]
    if problem:
        return _failed(problem)
    wanted = rules.persona_uuid(params.get("persona_id"))
    try:
        deleted = personas.delete_workspace_persona(db, workspace_id, wanted)
    except Exception:  # noqa: BLE001 — logged; nothing was deleted
        db.rollback()
        logger.exception("[personas] could not delete persona %s", wanted)
        return _failed(WRITE_FAILED)
    return {"success": True, "persona_id": deleted.persona_id, "name": deleted.name,
            "agents_cleared": deleted.agents_cleared,
            "message": DELETED.format(name=deleted.name, count=deleted.agents_cleared)}


__all__ = ["CHANGED", "DELETED", "MADE", "NOTHING_TO_CHANGE", "READ_FAILED", "WRITE_FAILED", "create_persona",
           "delete_persona", "get_persona", "list_personas", "update_persona"]
