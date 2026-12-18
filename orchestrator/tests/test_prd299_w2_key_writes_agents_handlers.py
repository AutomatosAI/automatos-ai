"""PRD-299 wave 2 (agents): the agents writes that wait for a person, and the gate, on a server key's turn.

platform_delete_agent asks for confirmation and platform_configure_agent_heartbeat waits for a person
(WAITS_FOR_A_PERSON): neither runs on a key's call, and that flow is tested with the approvals. Here each
handler is called directly on a server key's turn, as it runs once a person says yes:

- the delete removes only an unprotected agent of the key's workspace; Auto is refused, another
  workspace's agent answers as not found, and an agent's ticket stays on the board with no agent;
- the heartbeat sets only the timer and the prompt, within the handler's bounds, recorded as configured
  by the key; the owner's dials are refused by name; a person's change later takes the key's mark off;
- the hierarchy gate lets a server key's call change an unprotected agent of its workspace and nothing
  else, lends it nobody's standing, and a widget's turn keeps its refusal;
- a protected agent is never asked about on a key's turn: the confirmation card's lookup names it refused;
- every field each action takes is either the key's or refused by name;
- a key sets an agent's thinking level (the owner's word, 18 Dec 2026), and one outside off, low, medium and
  high is refused with nothing changed;
- a field a key sends as null is not sent: it changes nothing the rules did not judge (a heartbeat's dials,
  a session agent's model, a new agent's type), and a null never turns a refused call into an allowed one.

The route's writes are in tests/test_prd299_w2_key_writes_agents.py.
"""
from __future__ import annotations

import asyncio
import json
from uuid import UUID

import pytest
from sqlalchemy import text

from tests.helpers_prd299 import make_workspace
from tests.helpers_prd299_agents import HEARTBEAT, SESSION, WRITE, agent_row, drop, seed

KEY = "sdk:00000000-0000-4000-8000-000000000299"
DEFAULT_AGENT_TYPE = "chatbot"  # create_agent's own default


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    yield eng
    eng.dispose()


@pytest.fixture
def kitchen(new_session):
    ws, other = make_workspace(new_session, "prd299-agents-h"), make_workspace(new_session, "prd299-agents-h-other")
    ids, elsewhere = seed(new_session, ws), seed(new_session, other, prefix="Elsewhere ")
    yield {"ws": ws, "ids": ids, "elsewhere": elsewhere, "new_session": new_session}
    drop(new_session, ws)
    drop(new_session, other)


def _on_the_keys_turn(handler, kitchen, params):
    from core.security.surface import SERVER_KEY, turn_surface

    s = kitchen["new_session"]()
    try:
        with turn_surface(SERVER_KEY, WRITE, key=KEY):
            return asyncio.run(handler(s, UUID(kitchen["ws"]), params))
    finally:
        s.close()


def _heartbeat(kitchen, agent="baker"):
    return agent_row(kitchen["new_session"], kitchen["ids"][agent]).configuration["heartbeat"]


def test_the_delete_removes_an_unprotected_agent_of_the_keys_workspace_and_leaves_its_ticket_unowned(kitchen):
    from modules.tools.discovery.handlers_agents import delete_agent

    baker = kitchen["ids"]["baker"]
    s = kitchen["new_session"]()
    ticket = s.execute(text(
        "INSERT INTO board_tasks (workspace_id, title, status, priority, assigned_agent_id, workspace_seq, "
        "created_by_type, created_by_id) VALUES (CAST(:w AS uuid), 'Proof the rye', 'assigned', 'medium', :a, 1, "
        "'api_key', :k) RETURNING id"), {"w": kitchen["ws"], "a": baker, "k": KEY}).scalar()
    s.commit()
    s.close()
    deleted = _on_the_keys_turn(delete_agent, kitchen, {"agent_id": baker})
    assert deleted["success"] is True and deleted["deleted_agent"] == {"id": baker, "name": "Baker"}
    assert agent_row(kitchen["new_session"], baker) is None  # its heartbeat lived on its row
    s = kitchen["new_session"]()
    assert s.execute(text("SELECT assigned_agent_id FROM board_tasks WHERE id = :t"), {"t": ticket}).first() == (None,)
    s.close()


def test_the_delete_never_removes_auto_or_another_workspaces_agent(kitchen):
    from core.security.server_key_agents import PROTECTED_REFUSAL
    from modules.tools.discovery.handlers_agents import delete_agent

    for params in ({"agent_id": kitchen["ids"]["auto"]}, {"agent_name": "Auto"}, {"agent_id": kitchen["ids"]["admins"]}):
        assert _on_the_keys_turn(delete_agent, kitchen, params) == {"success": False, "error": PROTECTED_REFUSAL}
    theirs = kitchen["elsewhere"]["baker"]
    assert _on_the_keys_turn(delete_agent, kitchen, {"agent_id": theirs}) == {"success": False,
                                                                              "error": "Agent not found"}
    for agent in (kitchen["ids"]["auto"], kitchen["ids"]["admins"], theirs):
        assert agent_row(kitchen["new_session"], agent) is not None


def test_a_keys_heartbeat_sets_the_timer_and_prompt_within_bounds_recorded_as_the_keys(kitchen):
    from modules.tools.discovery.agent_key_writes import CONFIGURED_BY
    from modules.tools.discovery.handlers_assignments import HEARTBEAT_MIN_MINUTES, configure_agent_heartbeat

    set_ = _on_the_keys_turn(configure_agent_heartbeat, kitchen, {
        "agent_id": kitchen["ids"]["baker"], "enabled": True, "interval_minutes": 1, "prompt": "Check the rye.",
        "checklist": "Starter fed?", "active_hours_start": "06:00", "active_hours_end": "14:00"})
    assert set_["success"] is True
    stored = _heartbeat(kitchen)
    assert stored["interval_minutes"] == HEARTBEAT_MIN_MINUTES and stored[CONFIGURED_BY] == KEY
    assert (stored["prompt"], stored["checklist"]) == ("Check the rye.", "Starter fed?")
    kept = {name: HEARTBEAT[name] for name in ("auto_act", "notification_channel")}
    assert {name: stored[name] for name in kept} == kept  # the owner's dials, as the owner set them
    assert not {"origin_surface", "origin_scopes"} & set(stored)  # its later runs are the workspace's own


@pytest.mark.parametrize("dial,value", [("auto_act", True), ("proactive_level", "autonomous"),
                                        ("notification_channel", "email")])
def test_a_heartbeats_owner_dials_are_refused_by_name_and_nothing_changes(kitchen, dial, value):
    from modules.tools.discovery.agent_key_writes import REFUSED_FIELDS
    from modules.tools.discovery.handlers_assignments import configure_agent_heartbeat

    refused = _on_the_keys_turn(configure_agent_heartbeat, kitchen, {
        "agent_id": kitchen["ids"]["baker"], "prompt": "Act on everything.", dial: value})
    assert (refused["success"], refused["error"], refused["refused_field"]) == (False, REFUSED_FIELDS[dial], dial)
    assert _heartbeat(kitchen) == HEARTBEAT


def test_autos_heartbeat_is_never_a_keys_and_a_persons_change_takes_the_keys_mark_off(kitchen):
    from core.security.server_key_agents import PROTECTED_REFUSAL
    from modules.tools.discovery.agent_key_writes import CONFIGURED_BY
    from modules.tools.discovery.handlers_assignments import configure_agent_heartbeat

    auto = _on_the_keys_turn(configure_agent_heartbeat, kitchen, {"agent_id": kitchen["ids"]["auto"], "prompt": "x"})
    assert auto == {"success": False, "error": PROTECTED_REFUSAL}
    _on_the_keys_turn(configure_agent_heartbeat, kitchen, {"agent_id": kitchen["ids"]["baker"], "prompt": "Key's."})
    assert _heartbeat(kitchen)[CONFIGURED_BY] == KEY
    s = kitchen["new_session"]()
    asyncio.run(configure_agent_heartbeat(s, UUID(kitchen["ws"]), {"agent_id": kitchen["ids"]["baker"],
                                                                   "prompt": "The owner's."}))
    s.commit()
    s.close()
    assert CONFIGURED_BY not in _heartbeat(kitchen) and _heartbeat(kitchen)["prompt"] == "The owner's."


def _decide(kitchen, agent_id, target_type=None, surface=None, scopes=WRITE):
    from core.security.hierarchy_permissions import TARGET_AGENT, can_actor_modify
    from core.security.surface import turn_surface

    s = kitchen["new_session"]()
    try:
        with turn_surface(surface, scopes, key=KEY if surface else None):
            return can_actor_modify(s, actor_agent_id=None, target_type=target_type or TARGET_AGENT,
                                    workspace_id=UUID(kitchen["ws"]), target_id=agent_id)
    finally:
        s.close()


def test_the_gate_opens_an_unprotected_agent_of_the_keys_workspace_and_nothing_else(kitchen):
    from core.security.hierarchy_permissions import TARGET_HEARTBEAT, TARGET_TASK, TARGET_TOOL_ASSIGNMENT
    from core.security.surface import SERVER_KEY

    ids = kitchen["ids"]
    for target in (None, TARGET_HEARTBEAT, TARGET_TOOL_ASSIGNMENT):
        decision = _decide(kitchen, ids["baker"], target, SERVER_KEY)
        assert (decision.allowed, decision.bypass, decision.escalation_target) == (True, False, None)
    assert {_decide(kitchen, ids[who], None, SERVER_KEY).reason for who in ("auto", "admins")} == {"protected_agent"}
    elsewhere = _decide(kitchen, kitchen["elsewhere"]["baker"], None, SERVER_KEY)
    missing = _decide(kitchen, 2_147_480_000, None, SERVER_KEY)
    assert (elsewhere.allowed, elsewhere.reason, elsewhere.message) == (False, missing.reason, missing.message)
    assert _decide(kitchen, None, None, SERVER_KEY).reason == "missing_target"
    assert _decide(kitchen, 1, TARGET_TASK, SERVER_KEY).reason == "anonymous_actor"  # only agents are opened


def test_a_widgets_turn_and_no_turn_keep_the_refusal_of_a_call_no_agent_makes(kitchen):
    from core.security.surface import WIDGET

    for surface, scopes in ((WIDGET, ("chat", "agents:write")), (None, ())):
        decision = _decide(kitchen, kitchen["ids"]["baker"], None, surface, scopes)
        assert (decision.allowed, decision.reason) == (False, "anonymous_actor")


def test_a_protected_agent_is_never_asked_about_on_a_keys_turn(kitchen):
    from core.security.server_key_agents import PROTECTED_REFUSAL
    from core.security.surface import SERVER_KEY, turn_surface
    from modules.tools.execution.subject_targets import missing_targets_error, resolve_targets

    s = kitchen["new_session"]()
    ws = UUID(kitchen["ws"])
    try:
        with turn_surface(SERVER_KEY, WRITE, key=KEY):
            found, missing = resolve_targets(s, ws, {"agent_id": kitchen["ids"]["auto"]}, "platform_delete_agent")
            baker, none = resolve_targets(s, ws, {"agent_id": kitchen["ids"]["baker"]}, "platform_delete_agent")
        outside, nothing = resolve_targets(s, ws, {"agent_id": kitchen["ids"]["auto"]}, "platform_delete_agent")
    finally:
        s.close()
    assert found == [] and missing_targets_error("platform_delete_agent", missing)["error"] == PROTECTED_REFUSAL
    assert [t.name for t in baker] == ["Baker"] and none == []
    assert [t.name for t in outside] == ["Auto"] and nothing == []


@pytest.mark.parametrize("action", ["platform_create_agent", "platform_update_agent", "platform_delete_agent",
                                    "platform_assign_skill_to_agent", "platform_unassign_skill_from_agent",
                                    "platform_configure_agent_heartbeat"])
def test_every_field_an_action_takes_is_the_keys_or_refused_by_name(action):
    from modules.tools.discovery.agent_key_writes import (
        KEY_FIELDS, NOT_A_KEYS_FIELD, REFUSED_FIELDS, declared_fields, field_refusal,
    )

    taken = declared_fields(action)
    assert KEY_FIELDS[action] <= taken, action
    for field in sorted(taken - KEY_FIELDS[action]):
        refused = field_refusal(action, {field: "x"})
        assert refused is not None and refused["refused_field"] == field, (action, field)
        assert refused["error"] == REFUSED_FIELDS.get(field, NOT_A_KEYS_FIELD.format(field=field))
    assert all(field_refusal(action, {field: "x"}) is None for field in KEY_FIELDS[action])


def test_a_key_sets_an_agents_thinking_level_and_keeps_the_rest_of_its_configuration(kitchen):
    """The owner's word, 18 Dec 2026: a key may set an agent's thinking level, as it may its model."""
    from modules.tools.discovery.handlers_agents import update_agent

    baker = kitchen["ids"]["baker"]
    done = _on_the_keys_turn(update_agent, kitchen, {"agent_id": baker, "thinking_level": "low"})
    assert done["success"] is True and done["changes"] == ["thinking level: off → low"]
    configuration = agent_row(kitchen["new_session"], baker).configuration
    assert configuration["thinking_level"] == "low" and configuration["heartbeat"] == dict(HEARTBEAT)


@pytest.mark.parametrize("level", ["max", "minimal", "HIGH"])
def test_a_keys_thinking_level_outside_the_four_is_refused_and_nothing_changes(kitchen, level):
    from core.thinking_level import LEVEL_REFUSED
    from modules.tools.discovery.handlers_agents import update_agent

    baker = kitchen["ids"]["baker"]
    done = _on_the_keys_turn(update_agent, kitchen, {"agent_id": baker, "new_name": "Head Baker", "thinking_level": level})
    assert done["success"] is False and LEVEL_REFUSED in done["error"]
    row = agent_row(kitchen["new_session"], baker)
    assert row.name == "Baker" and "thinking_level" not in (row.configuration or {})


def test_an_agent_a_key_made_says_so():
    from modules.tools.discovery.agent_made_by import made_by

    assert made_by(KEY) == f"{KEY}: made by a server key"
    assert made_by("platform").startswith("platform:")


def _set_heartbeat(kitchen, heartbeat):
    s = kitchen["new_session"]()
    s.execute(text("UPDATE agents SET configuration = CAST(:c AS json) WHERE id = :a"),
              {"c": json.dumps({"heartbeat": heartbeat}), "a": kitchen["ids"]["baker"]})
    s.commit()
    s.close()


def test_a_heartbeat_field_a_key_sends_as_null_leaves_the_owners_setting_as_it_was(kitchen):
    from modules.tools.discovery.handlers_assignments import configure_agent_heartbeat

    _set_heartbeat(kitchen, {**HEARTBEAT, "auto_act": True})
    set_ = _on_the_keys_turn(configure_agent_heartbeat, kitchen, {
        "agent_id": kitchen["ids"]["baker"], "enabled": True, "auto_act": None, "notification_channel": None})
    assert set_["success"] is True
    stored = _heartbeat(kitchen)
    assert (stored["auto_act"], stored["notification_channel"]) == (True, HEARTBEAT["notification_channel"])


def test_a_null_heartbeat_field_a_key_may_set_stores_nothing(kitchen):
    from modules.tools.discovery.handlers_assignments import configure_agent_heartbeat

    set_ = _on_the_keys_turn(configure_agent_heartbeat, kitchen, {
        "agent_id": kitchen["ids"]["baker"], "prompt": "Check the ovens.", "active_hours_start": None})
    assert set_["success"] is True
    stored = _heartbeat(kitchen)
    assert stored["prompt"] == "Check the ovens." and "active_hours_start" not in stored


def test_a_null_never_turns_a_refused_heartbeat_into_an_allowed_one(kitchen):
    from modules.tools.discovery.agent_key_writes import REFUSED_FIELDS
    from modules.tools.discovery.handlers_assignments import configure_agent_heartbeat

    refused = _on_the_keys_turn(configure_agent_heartbeat, kitchen, {
        "agent_id": kitchen["ids"]["baker"], "auto_act": True, "notification_channel": None, "prompt": None})
    assert (refused["success"], refused["error"]) == (False, REFUSED_FIELDS["auto_act"])
    assert _heartbeat(kitchen) == HEARTBEAT


def test_a_null_model_from_a_key_leaves_a_session_agents_model_as_it_was(kitchen, monkeypatch):
    from config import config
    from modules.tools.discovery.handlers_agents import update_agent

    monkeypatch.setattr(config, "CLI_RUNTIME_ENABLED", True, raising=False)
    writer = kitchen["ids"]["writer"]
    changed = _on_the_keys_turn(update_agent, kitchen, {"agent_id": writer, "model": None, "provider": None,
                                                        "system_prompt": "Write short."})
    assert changed["success"] is True
    row = agent_row(kitchen["new_session"], writer)
    assert (row.custom_persona_prompt, row.configuration) == ("Write short.", SESSION)


def test_a_null_type_from_a_key_makes_the_default_agent(kitchen):
    from modules.tools.discovery.handlers_agents import create_agent

    made = _on_the_keys_turn(create_agent, kitchen, {"name": "Night Porter", "agent_type": None})
    assert made["success"] is True
    s = kitchen["new_session"]()
    try:
        kind = s.execute(text("SELECT agent_type FROM agents WHERE id = :a"), {"a": made["agent"]["id"]}).scalar()
    finally:
        s.close()
    assert kind == DEFAULT_AGENT_TYPE
