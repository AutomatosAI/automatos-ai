"""PRD-299 wave 4 (agents, part a): the rows the persona and agent-setting tests work with, seeded and removed.

- ``engine_for_tests``: the module-scoped engine conftest's ``new_session`` binds to;
- ``persona``: a persona in the category 'kitchen-<tag>', a workspace's own or the platform's, by plain SQL;
- ``give_persona``, ``hold_plugin``: an agent given a persona, or holding a Marketplace plugin;
- ``on_a_keys_turn``, ``off_a_keys_turn``: a handler entered on a server key's turn as the granted run enters
  it, or on any other turn, each on a session of its own;
- ``drop_kitchen``: every row the tests leave (personas first), then the catalogue rows carrying the tag.
"""
from __future__ import annotations

import asyncio
import uuid
from typing import Any, Iterable, Optional, Sequence
from uuid import UUID

from sqlalchemy import text

from tests.helpers_prd299_w3_catalogue_writes import drop_catalogue

A_KEY = "sdk:00000000-0000-4000-8000-000000000299"


def engine_for_tests() -> Any:
    """An engine on the test database."""
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    return create_engine(get_database_url(), pool_pre_ping=True)


def persona(s: Any, tag: str, name: str, *, ws: Optional[str] = None, active: bool = True) -> str:
    """A persona named '<name> <tag>' in the category 'kitchen-<tag>': ``ws``'s own when given, else a platform
    one; its id."""
    persona_id = str(uuid.uuid4())
    s.execute(text(
        "INSERT INTO personas (id, slug, name, description, system_prompt, voice_description, category, scope, "
        "workspace_id, is_active, suggested_temperature) VALUES (CAST(:id AS uuid), :slug, :name, 'For the pass.', "
        ":prompt, 'Calm.', :category, :scope, CAST(:ws AS uuid), :active, 0.5)"),
        {"id": persona_id, "slug": f"{name.lower().replace(' ', '-')}-{tag}", "name": f"{name} {tag}",
         "prompt": f"Speak as {name}.", "category": f"kitchen-{tag}", "scope": "workspace" if ws else "global",
         "ws": ws, "active": active})
    return persona_id


def give_persona(s: Any, agent_id: int, persona_id: Optional[str]) -> None:
    """Agent ``agent_id`` is given the persona (None: none)."""
    s.execute(text("UPDATE agents SET persona_id = CAST(:p AS uuid) WHERE id = :a"), {"p": persona_id, "a": agent_id})


def hold_plugin(s: Any, agent_id: int, plugin_id: str, priority: int = 0) -> None:
    """Agent ``agent_id`` holds the Marketplace plugin."""
    s.execute(text("INSERT INTO agent_assigned_plugins (agent_id, plugin_id, priority) "
                   "VALUES (:a, CAST(:p AS uuid), :r)"), {"a": agent_id, "p": plugin_id, "r": priority})


def on_a_keys_turn(new_session: Any, ws: str, handler: Any, params: dict, scopes: Sequence[str]) -> Any:
    """The handler, entered on a server key's turn as the granted run enters it; committed after."""
    from core.security.surface import SERVER_KEY, turn_surface

    s = new_session()
    try:
        with turn_surface(SERVER_KEY, scopes, key=A_KEY):
            answer = asyncio.run(handler(s, UUID(ws), params))
        s.commit()
        return answer
    finally:
        s.close()


def off_a_keys_turn(new_session: Any, ws: str, handler: Any, params: dict) -> Any:
    """The handler on any other turn (no surface set: Auto's or an agent's)."""
    s = new_session()
    try:
        return asyncio.run(handler(s, UUID(ws), params))
    finally:
        s.close()


def drop_kitchen(new_session: Any, workspaces: Iterable[str], tag: str) -> None:
    """The personas the tests leave (agents let go of them first), then every other row and the workspaces."""
    workspaces = tuple(workspaces)
    s = new_session.sweep()
    for ws in workspaces:
        s.execute(text("UPDATE agents SET persona_id = NULL WHERE workspace_id = CAST(:w AS uuid)"), {"w": ws})
        s.execute(text("DELETE FROM personas WHERE workspace_id = CAST(:w AS uuid)"), {"w": ws})
    s.commit()
    s.close()
    drop_catalogue(new_session, workspaces, tag)
    s = new_session.sweep()
    s.execute(text("DELETE FROM personas WHERE workspace_id IS NULL AND slug LIKE :t"), {"t": f"%{tag}"})
    s.commit()
    s.close()


__all__ = ["A_KEY", "drop_kitchen", "engine_for_tests", "give_persona", "hold_plugin", "off_a_keys_turn",
           "on_a_keys_turn", "persona"]
