"""PRD-299 wave 3 (governance): a server key holding governance:write asks for a blueprint to be made or changed.

``platform_create_blueprint`` and ``platform_update_blueprint`` wait for a person on every call of a key's
(``WAITS_FOR_A_PERSON``). ``modules/tools/discovery/governance_key_writes.py`` holds the rule a key's call meets
before anybody is asked, and again on the run after the yes. Here, through POST /api/v1/mcp with real keys:

- a call the rule passes waits for a person: one approval row, its card says what is approved (the blueprint's
  name, the tags it will require, a rename's new name), and no blueprint is made or changed; an agent's turn's
  card is as before;
- is_default and each owner's limit (enforce_mode, allowed_models, max_budget_per_run, min_tools,
  require_system_prompt) are refused by name, any other rules key by its sentence, and nobody is asked;
- the workspace's default blueprint, and another workspace's, are never asked about;
- a key without governance:write is refused;
- the handler, entered on a key's turn as the granted run enters it, makes the blueprint, keeps the owner's
  limits on an update, and still refuses what the rule refuses; off a key's turn it runs as before.
"""
from __future__ import annotations

import asyncio
import json
import uuid
from types import SimpleNamespace as NS

import pytest
from sqlalchemy import text

from core.security.server_key_scopes import SERVER_KEY_REFUSAL
from tests.helpers_prd299 import call_tool, drop_workspace, make_workspace, mint_server_key, route_client, tool_json, tool_text
from tests.helpers_prd299_agents import count
from tests.helpers_prd299_w2_playbooks import no_redis

WRITE = ("mcp:connect", "governance:write")
READ_ONLY = ("mcp:connect", "governance:read")
CREATE, UPDATE = "platform_create_blueprint", "platform_update_blueprint"
TABLES = ("tool_execution_logs", "approval_grants", "agent_blueprints", "sdk_api_keys")
GRANTS = "SELECT count(*) FROM approval_grants WHERE workspace_id = CAST(:w AS uuid)"
BLUEPRINTS = "SELECT count(*) FROM agent_blueprints WHERE workspace_id = CAST(:w AS uuid)"
OWNERS = {"enforce_mode": "strict", "allowed_models": ["gpt-4o"], "required_tags": ["menu"]}
DEFAULT_NAME, SIDE_NAME, THEIR_NAME = "House standard", "Pastry standard", "Harbour standard"
A_KEY = "sdk:00000000-0000-4000-8000-000000000301"


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    yield eng
    eng.dispose()


def _blueprint(new_session, ws, name, rules, is_default=False):
    s = new_session()
    try:
        found = s.execute(text(
            "INSERT INTO agent_blueprints (workspace_id, name, rules, is_default) "
            "VALUES (CAST(:w AS uuid), :n, CAST(:r AS jsonb), :d) RETURNING id"),
            {"w": ws, "n": name, "r": json.dumps(rules), "d": is_default}).scalar()
        s.commit()
    finally:
        s.close()
    return str(found)


def _stored(new_session, blueprint_id):
    s = new_session()
    try:
        return s.execute(text("SELECT name, rules, is_default FROM agent_blueprints WHERE id = CAST(:i AS uuid)"),
                         {"i": blueprint_id}).first()
    finally:
        s.close()


@pytest.fixture
def house(new_session, monkeypatch):
    monkeypatch.setattr("modules.tools.execution.tool_grants._notify_approval_pending", lambda grant, ws: None)
    no_redis(monkeypatch)
    ws, other = make_workspace(new_session, "prd299-gov-writes"), make_workspace(new_session, "prd299-gov-writes-b")
    ids = NS(default=_blueprint(new_session, ws, DEFAULT_NAME, OWNERS, is_default=True),
             side=_blueprint(new_session, ws, SIDE_NAME, OWNERS),
             theirs=_blueprint(new_session, other, THEIR_NAME, {}))
    key = mint_server_key(new_session, ws, WRITE)
    yield NS(ws=ws, other=other, ids=ids, key=key["key"], client=route_client(monkeypatch), new_session=new_session)
    drop_workspace(new_session, ws, TABLES)
    drop_workspace(new_session, other, TABLES)


def _run(house, action, params, key=None):
    return call_tool(house.client, key or house.key, "run_action", {"action": action, "params": params})


def _refused(house, action, params):
    """The sentence a refused call reads; no approval made and no blueprint added."""
    reply = _run(house, action, params)
    assert reply["isError"] is True, tool_text(reply)
    assert count(house.new_session, GRANTS, w=house.ws) == 0
    assert count(house.new_session, BLUEPRINTS, w=house.ws) == 2
    return tool_text(reply)


def _waits(house, action, params):
    reply = _run(house, action, params)
    assert reply["isError"] is False, tool_text(reply)
    answer = tool_json(reply)
    assert (answer["waiting_on_a_person"], answer["action"]) == (True, action)
    assert count(house.new_session, GRANTS, w=house.ws) == 1
    s = house.new_session()
    try:
        return s.execute(text("SELECT reason, details FROM approval_grants WHERE workspace_id = CAST(:w AS uuid)"),
                         {"w": house.ws}).first()
    finally:
        s.close()


def test_a_new_blueprint_waits_for_a_person_and_its_card_names_it_with_its_tags(house):
    grant = _waits(house, CREATE, {"name": "Bakery standard", "rules": {"required_tags": ["bread", "rye"]}})
    assert " on 'Bakery standard' (a new blueprint), required tags: bread, rye: " in grant.reason
    assert grant.details["params"]["rules"] == {"required_tags": ["bread", "rye"]}
    assert count(house.new_session, BLUEPRINTS, w=house.ws) == 2  # nothing made before the yes


def test_a_new_blueprint_without_tags_says_so_on_its_card(house):
    grant = _waits(house, CREATE, {"name": "Bakery standard"})
    assert " on 'Bakery standard' (a new blueprint), required tags: none: " in grant.reason


def test_a_change_waits_for_a_person_and_its_card_names_the_stored_blueprint_its_new_name_and_tags(house):
    grant = _waits(house, UPDATE, {"blueprint_id": house.ids.side, "name": "Cake standard",
                                   "rules": {"required_tags": ["cake"]}})
    said = f" on '{SIDE_NAME}' (blueprint #{house.ids.side}), renamed to 'Cake standard', required tags: cake: "
    assert said in grant.reason
    assert _stored(house.new_session, house.ids.side).rules == OWNERS  # unchanged before the yes
    assert _stored(house.new_session, house.ids.side).name == SIDE_NAME


def test_an_agents_turn_card_for_a_blueprint_is_as_before(house):
    """Off a server key's turn the blueprint call's card names nothing of its own and refuses no id."""
    from modules.tools.execution.subject_targets import resolve_targets

    s = house.new_session()
    try:
        for raw in (house.ids.side, str(uuid.uuid4()), "not-an-id"):
            assert resolve_targets(s, uuid.UUID(house.ws), {"blueprint_id": raw, "name": "Renamed"}, UPDATE) == ([], [])
        assert resolve_targets(s, uuid.UUID(house.ws), {"name": "Bakery", "rules": {}}, CREATE) == ([], [])
    finally:
        s.close()


def test_is_default_and_each_owners_limit_are_refused_by_name_and_nobody_is_asked(house):
    from modules.tools.discovery.governance_key_writes import DEFAULT_REFUSED, OWNERS_LIMITS

    assert _refused(house, CREATE, {"name": "Bakery", "is_default": True}) == DEFAULT_REFUSED
    assert _refused(house, UPDATE, {"blueprint_id": house.ids.side, "is_default": False}) == DEFAULT_REFUSED
    for rule, sentence in OWNERS_LIMITS.items():
        assert _refused(house, CREATE, {"name": "Bakery", "rules": {rule: 1}}) == sentence, rule
        assert _refused(house, UPDATE, {"blueprint_id": house.ids.side, "rules": {rule: 1}}) == sentence, rule


def test_any_other_rule_and_a_rule_out_of_its_shape_are_refused(house):
    from modules.tools.discovery.governance_key_writes import NOT_A_KEYS_RULE, TAGS_SHAPE

    said = _refused(house, CREATE, {"name": "Bakery", "rules": {"notes": "x"}})
    assert said == NOT_A_KEYS_RULE.format(rule="notes")
    assert _refused(house, CREATE, {"name": "Bakery", "rules": {"required_tags": "bread"}}) == TAGS_SHAPE


def test_the_default_blueprint_and_another_workspaces_are_never_asked_about(house):
    from modules.tools.discovery.governance_key_writes import DEFAULT_HELD, NOT_FOUND

    assert _refused(house, UPDATE, {"blueprint_id": house.ids.default, "name": "Mine now"}) == DEFAULT_HELD
    assert _refused(house, UPDATE, {"blueprint_id": house.ids.theirs, "name": "Mine now"}) == NOT_FOUND
    assert _stored(house.new_session, house.ids.theirs).name == THEIR_NAME


def test_a_key_without_governance_write_is_refused(house):
    reader = mint_server_key(house.new_session, house.ws, READ_ONLY)["key"]
    for action, params in ((CREATE, {"name": "Bakery"}), (UPDATE, {"blueprint_id": house.ids.side})):
        reply = _run(house, action, params, key=reader)
        assert (reply["isError"], tool_text(reply)) == (True, SERVER_KEY_REFUSAL), action
    assert count(house.new_session, GRANTS, w=house.ws) == 0


def _on_a_keys_turn(handler, ws, params):
    """The handler as the granted run enters it: on a server key's turn, on a session of its own."""
    from core.database.database import SessionLocal
    from core.security.surface import SERVER_KEY, turn_surface

    db = SessionLocal()
    try:
        with turn_surface(SERVER_KEY, frozenset(WRITE), key=A_KEY):
            return asyncio.run(handler(db, uuid.UUID(ws), params))
    finally:
        db.close()


def test_the_granted_run_makes_the_blueprint_and_keeps_the_owners_limits_on_a_change(house):
    from modules.tools.discovery.handlers_governance import create_blueprint, update_blueprint

    made = _on_a_keys_turn(create_blueprint, house.ws, {"name": "Bakery", "rules": {"required_tags": ["bread"]}})
    assert made["success"] is True and made["blueprint"]["is_default"] is False
    assert _stored(house.new_session, made["blueprint"]["id"]).rules == {"required_tags": ["bread"]}
    changed = _on_a_keys_turn(update_blueprint, house.ws, {"blueprint_id": house.ids.side,
                                                           "rules": {"required_tags": ["cake"]}})
    assert changed["success"] is True
    assert _stored(house.new_session, house.ids.side).rules == {**OWNERS, "required_tags": ["cake"]}


def test_the_granted_run_still_refuses_what_the_rule_refuses(house):
    from modules.tools.discovery.governance_key_writes import DEFAULT_HELD, OWNERS_LIMITS
    from modules.tools.discovery.handlers_governance import create_blueprint, update_blueprint

    held = _on_a_keys_turn(update_blueprint, house.ws, {"blueprint_id": house.ids.default, "name": "Mine"})
    assert held["error"] == DEFAULT_HELD and _stored(house.new_session, house.ids.default).name == DEFAULT_NAME
    limit = _on_a_keys_turn(create_blueprint, house.ws, {"name": "Strict", "rules": {"enforce_mode": "strict"}})
    assert limit["error"] == OWNERS_LIMITS["enforce_mode"]
    assert count(house.new_session, BLUEPRINTS, w=house.ws) == 2


def test_off_a_keys_turn_the_handlers_run_as_before(house):
    from core.database.database import SessionLocal
    from modules.tools.discovery.handlers_governance import update_blueprint

    db = SessionLocal()
    try:
        answer = asyncio.run(update_blueprint(db, uuid.UUID(house.ws), {"blueprint_id": house.ids.side,
                                                                         "rules": {"enforce_mode": "advisory"}}))
    finally:
        db.close()
    assert answer["success"] is True
    assert _stored(house.new_session, house.ids.side).rules == {"enforce_mode": "advisory"}
