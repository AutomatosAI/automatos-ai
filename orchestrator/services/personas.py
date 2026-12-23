"""Personas (PRD-42 US-013): the one place the persona routes and the persona actions read and write them.

``api/personas.py`` and the platform actions (``modules/tools/discovery/handlers_personas.py``) call these
functions, so a persona is listed, read, made, changed and deleted by the same code whoever asks:

- ``list_personas``: the active global personas and the workspace's own, by category and by scope;
- ``get_persona``: one active persona; a workspace persona of another workspace raises ``PersonaElsewhere``,
  which the route answers 403 and the action answers as one that is not there;
- ``create_workspace_persona``: a persona of the workspace (source and scope ``workspace``, set here);
- ``update_workspace_persona``: the fields the call gives (``None`` keeps a field), on a persona of the
  workspace's own;
- ``delete_workspace_persona``: the workspace's agents that used it go back to no persona, then the persona
  is deleted.

Each write commits, as the routes did. A persona is answered as a dict (``persona_out``, ``persona_summary``)
in the routes' response shapes.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional
from uuid import uuid4

from sqlalchemy import asc, or_
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

GLOBAL, WORKSPACE = "global", "workspace"
DEFAULT_TEMPERATURE = 0.7
SLUG_CHARS = 100  # personas.slug is String(100)
SLUG_SUFFIX_CHARS = 8
# The fields a workspace persona is made and changed by.
PERSONA_FIELDS = ("name", "description", "system_prompt", "voice_description", "category", "suggested_temperature")


class PersonaNotFound(Exception):
    """No such persona here: not there, not active, or (for a change) not a workspace persona of the workspace."""


class PersonaElsewhere(Exception):
    """A workspace persona of another workspace."""


@dataclass(frozen=True)
class Deleted:
    """What a delete did: the persona's id and name, and how many of the workspace's agents it was taken from."""

    persona_id: str
    name: str
    agents_cleared: int


def slugify(name: str) -> str:
    """A slug from a persona's name."""
    slug = name.lower().strip()
    slug = re.sub(r"[^a-z0-9\s-]", "", slug)
    slug = re.sub(r"[\s-]+", "-", slug)
    return slug[:SLUG_CHARS]


def persona_out(persona: Any) -> Dict[str, Any]:
    """One persona whole, as ``GET /api/personas/{id}`` answers it."""
    return {
        "id": str(persona.id),
        "slug": persona.slug,
        "name": persona.name,
        "description": persona.description,
        "system_prompt": persona.system_prompt,
        "voice_description": persona.voice_description,
        "category": persona.category,
        "tags": persona.tags or [],
        "suggested_temperature": persona.suggested_temperature or DEFAULT_TEMPERATURE,
        "suggested_models": persona.suggested_models or [],
        "source": persona.source,
        "source_url": persona.source_url,
        "scope": persona.scope or GLOBAL,
        "workspace_id": str(persona.workspace_id) if persona.workspace_id else None,
        "is_active": persona.is_active if persona.is_active is not None else True,
        "created_at": persona.created_at.isoformat() if persona.created_at else None,
        "updated_at": persona.updated_at.isoformat() if persona.updated_at else None,
    }


def persona_summary(persona: Any) -> Dict[str, Any]:
    """One persona as ``GET /api/personas`` lists it (no system prompt)."""
    return {
        "id": str(persona.id),
        "slug": persona.slug,
        "name": persona.name,
        "description": persona.description,
        "voice_description": persona.voice_description,
        "category": persona.category,
        "suggested_temperature": persona.suggested_temperature or DEFAULT_TEMPERATURE,
        "scope": persona.scope or GLOBAL,
        "is_active": persona.is_active if persona.is_active is not None else True,
    }


def list_personas(db: Session, workspace_id: Any, category: Optional[str] = None,
                  scope: Optional[str] = None) -> List[Any]:
    """The active personas ``workspace_id`` can use, by category then name: the platform's (``scope``
    'global'), the workspace's own ('workspace'), or both (anything else)."""
    from core.models.personas import Persona

    query = db.query(Persona).filter(Persona.is_active == True)  # noqa: E712
    if scope == GLOBAL:
        query = query.filter(Persona.scope == GLOBAL)
    elif scope == WORKSPACE:
        query = query.filter(Persona.scope == WORKSPACE, Persona.workspace_id == workspace_id)
    else:
        query = query.filter(or_(Persona.scope == GLOBAL, Persona.workspace_id == workspace_id))
    if category:
        query = query.filter(Persona.category == category)
    return query.order_by(asc(Persona.category), asc(Persona.name)).all()


def get_persona(db: Session, workspace_id: Any, persona_id: Any) -> Any:
    """The active persona ``persona_id``. Raises ``PersonaNotFound`` when there is none, and
    ``PersonaElsewhere`` for a workspace persona of another workspace."""
    from core.models.personas import Persona

    persona = db.query(Persona).filter(Persona.id == persona_id, Persona.is_active == True).first()  # noqa: E712
    if persona is None:
        raise PersonaNotFound()
    if persona.scope == WORKSPACE and persona.workspace_id != workspace_id:
        raise PersonaElsewhere()
    return persona


def workspace_persona(db: Session, workspace_id: Any, persona_id: Any, *, lock: bool = False) -> Any:
    """The workspace-scoped persona ``persona_id`` of ``workspace_id``, its row held for a change when ``lock``, or
    None."""
    from core.models.personas import Persona

    query = db.query(Persona).filter(
        Persona.id == persona_id, Persona.scope == WORKSPACE, Persona.workspace_id == workspace_id,
    )
    return (query.with_for_update() if lock else query).first()


def agents_using(db: Session, workspace_id: Any, persona_id: Any) -> int:
    """How many of ``workspace_id``'s agents are given the persona ``persona_id``."""
    from core.models.core import Agent

    return db.query(Agent.id).filter(Agent.workspace_id == workspace_id, Agent.persona_id == persona_id).count()


def _suffixed(slug: str) -> str:
    """``slug`` with a random suffix, its base shortened so the whole still fits ``SLUG_CHARS``."""
    base = slug[:SLUG_CHARS - 1 - SLUG_SUFFIX_CHARS]
    return f"{base}-{uuid4().hex[:SLUG_SUFFIX_CHARS]}"


def _unique_slug(db: Session, name: str) -> str:
    from core.models.personas import Persona

    slug = slugify(name)
    if db.query(Persona).filter(Persona.slug == slug).first():
        slug = _suffixed(slug)
    return slug


def _new_persona(workspace_id: Any, fields: Mapping[str, Any], slug: str) -> Any:
    from core.models.personas import Persona

    temperature = fields.get("suggested_temperature")
    return Persona(
        slug=slug,
        name=fields["name"],
        description=fields.get("description"),
        system_prompt=fields.get("system_prompt"),
        voice_description=fields.get("voice_description"),
        category=fields.get("category"),
        suggested_temperature=DEFAULT_TEMPERATURE if temperature is None else temperature,
        source=WORKSPACE,
        scope=WORKSPACE,
        workspace_id=workspace_id,
    )


def create_workspace_persona(db: Session, workspace_id: Any, fields: Mapping[str, Any]) -> Any:
    """A new persona of ``workspace_id`` from ``fields`` (``PERSONA_FIELDS``; ``name`` is required), committed.
    A slug is unique across every persona: when another create takes this one's slug between the check and the
    insert, the insert is made once more under a suffixed slug."""
    persona = _new_persona(workspace_id, fields, _unique_slug(db, fields["name"]))
    db.add(persona)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        persona = _new_persona(workspace_id, fields, _suffixed(slugify(fields["name"])))
        db.add(persona)
        db.commit()
    db.refresh(persona)
    return persona


def update_workspace_persona(db: Session, workspace_id: Any, persona_id: Any, fields: Mapping[str, Any]) -> Any:
    """The workspace persona ``persona_id`` with each of ``PERSONA_FIELDS`` that ``fields`` gives (not None)
    set, committed. Raises ``PersonaNotFound`` when it is not a workspace persona of ``workspace_id``."""
    persona = workspace_persona(db, workspace_id, persona_id)
    if persona is None:
        raise PersonaNotFound()
    for field in PERSONA_FIELDS:
        if fields.get(field) is not None:
            setattr(persona, field, fields[field])
    db.commit()
    db.refresh(persona)
    return persona


def delete_workspace_persona(db: Session, workspace_id: Any, persona_id: Any) -> Deleted:
    """Take the workspace persona ``persona_id`` from every agent of ``workspace_id`` that uses it, delete it
    and commit. Raises ``PersonaNotFound`` when it is not a workspace persona of ``workspace_id``."""
    from core.models.core import Agent

    # Held first, then its agents: the order in which an edit of it holds them, so the two never wait on each other.
    persona = workspace_persona(db, workspace_id, persona_id, lock=True)
    if persona is None:
        raise PersonaNotFound()
    name = persona.name
    cleared = db.query(Agent).filter(Agent.workspace_id == workspace_id, Agent.persona_id == persona_id).update(
        {"persona_id": None, "use_custom_persona": False}, synchronize_session="fetch",
    )
    db.delete(persona)
    db.commit()
    return Deleted(persona_id=str(persona_id), name=name, agents_cleared=int(cleared or 0))


__all__ = ["DEFAULT_TEMPERATURE", "Deleted", "GLOBAL", "PERSONA_FIELDS", "PersonaElsewhere", "PersonaNotFound",
           "WORKSPACE", "agents_using", "create_workspace_persona", "delete_workspace_persona", "get_persona",
           "list_personas", "persona_out", "persona_summary", "slugify", "update_workspace_persona",
           "workspace_persona"]
