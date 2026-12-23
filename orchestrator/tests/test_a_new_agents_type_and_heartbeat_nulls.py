"""platform_create_agent's agent_type, and a heartbeat field sent as null.

- ``agent_type`` went into the row unchecked. Null reached a NOT NULL column and the
  call failed with no reason given; any other text was stored. A missing or null type
  is now the default ('chatbot'), and one outside the declared set is refused, saying
  which types there are, before anything is made.
- platform_configure_agent_heartbeat read a field as sent whenever its key was there:
  null switched the heartbeat (or auto_act) off, was stored as the text 'None' for a
  channel, prompt or checklist, and failed an interval. A field sent as null is now not
  sent: what was saved stays.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace as NS
from uuid import UUID

import pytest
from sqlalchemy import text


# ── the new agent's type ─────────────────────────────────────────────────────

@pytest.fixture
def cafe(db_session, seed_workspace, monkeypatch):
    from config import config

    monkeypatch.setattr(config, "AUTH_EDITION", "local")  # no plan limit in the way
    return NS(db=db_session, ws=UUID(seed_workspace()))


def _create(cafe, **params):
    from modules.tools.discovery import handlers_agents

    return asyncio.run(handlers_agents.create_agent(cafe.db, cafe.ws, {"name": "Roaster", **params}))


def _types(cafe):
    return [row.agent_type for row in cafe.db.execute(
        text("SELECT agent_type FROM agents WHERE workspace_id = :w"), {"w": cafe.ws})]


@pytest.mark.parametrize("params", [{}, {"agent_type": None}], ids=["none given", "null"])
def test_a_new_agent_with_no_type_is_a_chatbot(cafe, params):
    made = _create(cafe, **params)

    assert made["success"] is True and _types(cafe) == ["chatbot"]


def test_a_type_outside_the_declared_set_is_refused_and_nothing_is_made(cafe):
    refused = _create(cafe, agent_type="ephemeral")

    assert refused == {"success": False, "error": ("agent_type must be one of chatbot, worker, researcher, "
                                                   "coder; 'ephemeral' is not one. No agent was created.")}
    assert _types(cafe) == []


def test_a_declared_type_is_kept(cafe):
    assert _create(cafe, agent_type="researcher")["success"] is True and _types(cafe) == ["researcher"]


# ── the heartbeat ────────────────────────────────────────────────────────────

class _Db:
    def flush(self):
        pass


SAVED = {"enabled": True, "auto_act": True, "interval_minutes": 30, "notification_channel": "slack",
         "prompt": "Check the board.", "checklist": "- the board"}


@pytest.fixture
def heartbeat(monkeypatch):
    """An agent with a saved heartbeat; the flag write is recorded."""
    from modules.tools.discovery import handlers_assignments

    agent = NS(id=325, name="Analyst", configuration={"heartbeat": dict(SAVED)})
    monkeypatch.setattr(handlers_assignments, "resolve_agent", lambda db, ws, params: (agent, None))
    monkeypatch.setattr("sqlalchemy.orm.attributes.flag_modified", lambda row, key: None)
    return agent


def _configure(**params):
    from modules.tools.discovery import handlers_assignments

    return asyncio.run(handlers_assignments.configure_agent_heartbeat(_Db(), "ws-b2", {"agent_id": 325, **params}))


def test_a_null_field_beside_a_change_leaves_the_saved_value(heartbeat):
    reply = _configure(enabled=None, auto_act=None, notification_channel=None, prompt=None, checklist=None,
                       interval_minutes=45)

    assert reply["success"] is True and reply["changes"] == ["interval -> 45m"]
    assert heartbeat.configuration["heartbeat"] == {**SAVED, "interval_minutes": 45}


def test_only_nulls_change_nothing_and_say_so(heartbeat):
    reply = _configure(enabled=None, interval_minutes=None, active_hours_start=None)

    assert reply["success"] is False and reply["current_heartbeat"] == SAVED
    assert heartbeat.configuration["heartbeat"] == SAVED
