"""An agent's persona (PRD-42 US-013): what ``PUT``/``GET /api/agents/{id}/persona`` and the agent actions share.

- ``agent_persona_view``: the agent's persona as the route answers it: the assigned persona's id, name, slug,
  prompt and voice, and the agent's own custom prompt and whether it is used;
- ``set_agent_persona``: give the agent a persona (an active global one, or one of the agent's workspace), a
  custom prompt, or neither, committed. A custom prompt used on a workspace's own Auto row marks Auto's soul
  custom, as Settings does (``mark_soul_custom``).

The caller has already found the agent in its workspace.
"""
from __future__ import annotations

from typing import Any, Dict, Optional

from sqlalchemy.orm import Session

from services.personas import GLOBAL, WORKSPACE, PersonaElsewhere, PersonaNotFound


def _persona(db: Session, persona_id: Any, workspace_id: Optional[Any]) -> Any:
    """The persona ``persona_id``; when ``workspace_id`` is given, only a global one or one of that workspace."""
    from sqlalchemy import or_

    from core.models.personas import Persona

    query = db.query(Persona).filter(Persona.id == persona_id)
    if workspace_id is not None:
        query = query.filter(or_(Persona.scope == GLOBAL, Persona.workspace_id == workspace_id))
    return query.first()


def agent_persona_view(db: Session, agent: Any, workspace_id: Optional[Any] = None) -> Dict[str, Any]:
    """The agent's persona as ``GET /api/agents/{id}/persona`` answers it. With ``workspace_id``, the assigned
    persona's own fields are read only when it is a global persona or one of that workspace."""
    persona = _persona(db, agent.persona_id, workspace_id) if agent.persona_id else None
    return {
        "agent_id": agent.id,
        "persona_id": str(agent.persona_id) if agent.persona_id else None,
        "persona_name": persona.name if persona else None,
        "persona_slug": persona.slug if persona else None,
        "system_prompt": persona.system_prompt if persona else None,
        "voice_description": persona.voice_description if persona else None,
        "custom_persona_prompt": agent.custom_persona_prompt,
        "use_custom_persona": agent.use_custom_persona or False,
    }


def assignable_persona(db: Session, workspace_id: Any, persona_id: Any) -> Any:
    """The active persona ``persona_id`` an agent of ``workspace_id`` may be given. Raises ``PersonaNotFound``
    when there is none, and ``PersonaElsewhere`` for a workspace persona of another workspace."""
    from core.models.personas import Persona

    persona = db.query(Persona).filter(Persona.id == persona_id, Persona.is_active == True).first()  # noqa: E712
    if persona is None:
        raise PersonaNotFound()
    if persona.scope == WORKSPACE and persona.workspace_id != workspace_id:
        raise PersonaElsewhere()
    return persona


def set_agent_persona(db: Session, workspace_id: Any, agent: Any, persona_id: Any, custom_prompt: Optional[str],
                      use_custom: bool) -> Any:
    """Set ``agent``'s persona to ``persona_id`` (None clears it), its custom prompt to ``custom_prompt`` and
    whether it uses that prompt, and commit. Raises as ``assignable_persona`` for a persona it may not have."""
    from services.orchestrator_auto_agent import mark_soul_custom

    if persona_id:
        assignable_persona(db, workspace_id, persona_id)
    agent.persona_id = persona_id
    agent.custom_persona_prompt = custom_prompt
    agent.use_custom_persona = use_custom
    if use_custom:
        mark_soul_custom(agent)  # Auto's own row: Settings shows the soul the chat speaks with
    db.commit()
    db.refresh(agent)
    return agent


__all__ = ["agent_persona_view", "assignable_persona", "set_agent_persona"]
