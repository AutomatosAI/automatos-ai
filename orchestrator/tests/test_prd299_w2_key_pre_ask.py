"""PRD-299 US-202: on a server key's turn, nobody is asked about a call the key's own rules refuse.

A key's call that waits for a person raises its approval before its handler runs, so the handler's rules for
a key would speak only after a person had said yes. ``modules/tools/execution/key_pre_ask.py`` puts such a
call to those rules first. Here:

- every waiting action a key is offered has its rule, or names the one target the card looks up;
- through the route, a call a rule refuses is answered with the rule's own sentence and makes no approval:
  a heartbeat that sets the owner's dial, a delete of Auto, a timer that fires too often, a timer on a
  Playbook the key may not change, a Playbook delete by name alone;
- a call the rules pass waits for a person as before, with one approval made;
- a memory's delete is refused before the ask when it names none, one the key may not forget, or when the
  store cannot be read (the rule itself, on a key's turn, with the store's read stood in);
- off a key's turn nothing is checked.
"""
from __future__ import annotations

import asyncio
from uuid import UUID, uuid4

import pytest

from modules.tools.execution.key_pre_ask import ASKED_BY_ITS_TARGET, RULES, refused_before_the_ask
from tests.helpers_prd299 import (
    call_tool,
    drop_workspace,
    make_workspace,
    mint_server_key,
    route_client,
    tool_json,
    tool_text,
)
from tests.helpers_prd299_agents import WRITE as AGENTS_WRITE, count, drop, seed
from tests.helpers_prd299_w2_playbooks import TABLES as PLAYBOOK_TABLES, WRITE as PLAYBOOKS_WRITE, no_redis, seed_shelf

GRANTS = "SELECT count(*) FROM approval_grants WHERE workspace_id = CAST(:w AS uuid)"
HEARTBEAT, DELETE_AGENT = "platform_configure_agent_heartbeat", "platform_delete_agent"
SCHEDULE, DELETE_PLAYBOOK, DELETE_MEMORY = ("platform_schedule_playbook", "platform_delete_playbook",
                                            "platform_delete_memory")
MEMORY_WRITE = ("mcp:connect", "memory:write")
A_KEY = "sdk:00000000-0000-4000-8000-000000000299"
WEEKLY = "0 9 * * 1"


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    yield eng
    eng.dispose()


def _quiet(monkeypatch):
    """No notice goes out for an approval a test raises, and the write limit finds no Redis (CI has none)."""
    monkeypatch.setattr("modules.tools.execution.tool_grants._notify_approval_pending", lambda grant, ws: None)
    no_redis(monkeypatch)


@pytest.fixture
def kitchen(new_session, monkeypatch):
    _quiet(monkeypatch)
    ws = make_workspace(new_session, "prd299-pre-ask-agents")
    ids = seed(new_session, ws)
    key = mint_server_key(new_session, ws, AGENTS_WRITE)
    yield {"ws": ws, "ids": ids, "key": key["key"], "client": route_client(monkeypatch), "new_session": new_session}
    drop(new_session, ws)


@pytest.fixture
def shelf(new_session, monkeypatch):
    _quiet(monkeypatch)
    shelf = seed_shelf(new_session)
    key = mint_server_key(new_session, shelf["ws"], PLAYBOOKS_WRITE)
    yield {**shelf, "key": key["key"], "client": route_client(monkeypatch), "new_session": new_session}
    for ws in (shelf["ws"], shelf["other"]):
        drop_workspace(new_session, ws, ("approval_grants", *PLAYBOOK_TABLES))


def _run(place, action, params):
    return call_tool(place["client"], place["key"], "run_action", {"action": action, "params": params})


def _refused(place, action, params):
    """The sentence the key reads for a call that is refused, with no approval made for it."""
    reply = _run(place, action, params)
    assert reply["isError"] is True, tool_text(reply)
    assert count(place["new_session"], GRANTS, w=place["ws"]) == 0
    return tool_text(reply)


def _waits(place, action, params):
    reply = _run(place, action, params)
    assert reply["isError"] is False, tool_text(reply)
    answer = tool_json(reply)
    assert (answer["waiting_on_a_person"], answer["status"], answer["action"]) == (True, "pending", action)
    assert count(place["new_session"], GRANTS, w=place["ws"]) == 1


def test_every_waiting_action_a_key_is_offered_is_checked_before_anything_is_asked():
    """A waiting action offered later without its rule fails here, not in front of a person."""
    from core.security.server_key_actions import OFFERED, WAITS_FOR_A_PERSON, WAITS_WHEN_ITS_CALL_SAYS
    from core.security.server_key_route_actions import LIVE_ON_A_KEYS_CALL
    from modules.tools.discovery.action_registry import ActionRegistry
    from modules.tools.discovery.platform_actions import register_all_actions

    registry = ActionRegistry()
    register_all_actions(registry)
    registry._initialized = True
    waits = {action.name for action in registry.get_all()
             if action.name in OFFERED and (action.requires_confirmation or action.name in WAITS_FOR_A_PERSON
                                            or action.name in WAITS_WHEN_ITS_CALL_SAYS)}
    # PRD-300 (15 Dec 2026): what the owner lets a key's call run though a chat asks about it is asked of nobody.
    assert waits - LIVE_ON_A_KEYS_CALL == set(RULES) | ASKED_BY_ITS_TARGET
    assert LIVE_ON_A_KEYS_CALL <= waits
    assert not set(RULES) & ASKED_BY_ITS_TARGET


def test_every_rule_kept_in_its_categorys_module_is_there():
    """Wave 3: a waiting action's rule may live in its category's own module (``RULE_HOMES``). Each such
    module loads and holds the rule, so a call never finds its rule missing."""
    import importlib
    import inspect

    from modules.tools.execution.key_pre_ask import KEY_RULE, RULE_HOMES

    assert set(RULE_HOMES) <= set(RULES)
    for action, home in sorted(RULE_HOMES.items()):
        rule = getattr(importlib.import_module(home), KEY_RULE, None)
        assert inspect.iscoroutinefunction(rule), f"{action}: {home} has no async {KEY_RULE}"


def test_every_action_that_waits_when_its_call_says_so_has_its_judge():
    """Wave 3: an action on ``WAITS_WHEN_ITS_CALL_SAYS`` is judged call by call in its category's module.
    Each is an offered write that does not already wait on every call; off a key's turn nothing waits."""
    import importlib

    from core.security.server_key_actions import OFFERED, WAITS_FOR_A_PERSON, WAITS_WHEN_ITS_CALL_SAYS
    from modules.tools.discovery.action_registry import get_action_registry
    from modules.tools.execution.key_waits import KEY_WAITS, WHEN_HOMES, this_call_waits

    assert set(WHEN_HOMES) == WAITS_WHEN_ITS_CALL_SAYS <= OFFERED
    assert not WAITS_WHEN_ITS_CALL_SAYS & WAITS_FOR_A_PERSON
    for action, home in sorted(WHEN_HOMES.items()):
        definition = get_action_registry().get(action)
        assert definition is not None and not definition.requires_confirmation, action
        assert definition.permission_level != "read", action
        assert callable(getattr(importlib.import_module(home), KEY_WAITS, None)), f"{action}: {home}"
        assert this_call_waits(None, UUID(int=299), action, {"publish_immediately": True}) is False, action


def test_a_heartbeat_that_sets_the_owners_dial_is_refused_and_nobody_is_asked(kitchen):
    from modules.tools.discovery.agent_key_writes import REFUSED_FIELDS

    baker = kitchen["ids"]["baker"]
    for field, value in (("auto_act", True), ("proactive_level", "high"), ("notification_channel", "slack")):
        said = _refused(kitchen, HEARTBEAT, {"agent_id": baker, "enabled": True, "interval_minutes": 60,
                                             field: value})
        assert said == REFUSED_FIELDS[field], field


def test_a_delete_of_auto_is_refused_and_nobody_is_asked(kitchen):
    from core.security.server_key_agents import PROTECTED_REFUSAL

    assert _refused(kitchen, DELETE_AGENT, {"agent_id": kitchen["ids"]["auto"]}) == PROTECTED_REFUSAL
    assert _refused(kitchen, HEARTBEAT, {"agent_id": kitchen["ids"]["auto"], "enabled": True}) == PROTECTED_REFUSAL


def test_a_heartbeat_the_rules_pass_waits_for_a_person(kitchen):
    _waits(kitchen, HEARTBEAT, {"agent_id": kitchen["ids"]["baker"], "enabled": True, "interval_minutes": 60,
                                "prompt": "Check the proofing room."})


def test_a_timer_the_rules_refuse_is_never_asked_about(shelf):
    from modules.tools.discovery import playbook_key_fields as fields
    from modules.tools.discovery.timer_target import NOT_FOUND

    often = "*/5 * * * *"
    said = _refused(shelf, SCHEDULE, {"playbook_id": shelf["menu"], "cron_expression": often})
    assert said == fields.TIMER_TOO_OFTEN.format(minutes=fields.KEY_TIMER_MIN_INTERVAL_MINUTES, cron=often)
    for theirs in ("house", "elsewhere"):
        said = _refused(shelf, SCHEDULE, {"playbook_id": shelf[theirs], "cron_expression": WEEKLY})
        assert said == NOT_FOUND.format(said=f"#{shelf[theirs]}"), theirs


def test_a_playbook_delete_by_name_alone_is_refused_before_anybody_is_asked(shelf):
    from core.security.playbook_key_targets import NO_TARGET, SAYS

    assert _refused(shelf, DELETE_PLAYBOOK, {"playbook_name": "Weekly menu"}) == SAYS[NO_TARGET]


def test_a_timer_the_rules_pass_waits_for_a_person(shelf):
    _waits(shelf, SCHEDULE, {"playbook_id": shelf["menu"], "cron_expression": WEEKLY})


def _memory_rule(monkeypatch, outcome, params):
    """The memory rule on a key's turn, the store's read stood in by ``outcome`` (an error is raised)."""
    from core.security.surface import SERVER_KEY, turn_surface

    async def may_forget(memory_id, workspace_id):
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr("modules.tools.discovery.memory_key_writes.a_key_may_forget", may_forget)
    with turn_surface(SERVER_KEY, MEMORY_WRITE, key=A_KEY):
        return asyncio.run(refused_before_the_ask(None, uuid4(), DELETE_MEMORY, params))


def test_a_memory_the_key_may_not_forget_is_never_asked_about(monkeypatch):
    from modules.memory.forget import NOT_FOUND_ERROR
    from modules.tools.discovery.memory_key_writes import MEMORY_ID_REQUIRED, MEMORY_UNREAD

    named = {"memory_id": str(uuid4())}
    assert _memory_rule(monkeypatch, True, {}) == {"success": False, "error": MEMORY_ID_REQUIRED}
    assert _memory_rule(monkeypatch, False, named) == {"success": False, "error": NOT_FOUND_ERROR}
    unread = _memory_rule(monkeypatch, RuntimeError("store at 10.0.0.7 refused the read"), named)
    assert unread == {"success": False, "error": MEMORY_UNREAD}
    assert _memory_rule(monkeypatch, True, named) is None


def test_off_a_keys_turn_and_for_unreadable_parameters_nothing_is_checked(monkeypatch):
    from core.security.surface import SERVER_KEY, turn_surface

    ws = UUID(int=299)
    for action in sorted(RULES):
        assert asyncio.run(refused_before_the_ask(None, ws, action, {"agent_id": 1})) is None, action
    with turn_surface(SERVER_KEY, AGENTS_WRITE, key=A_KEY):
        assert asyncio.run(refused_before_the_ask(None, ws, DELETE_AGENT, '{"agent_id": 1}')) is None
        assert asyncio.run(refused_before_the_ask(None, ws, "platform_update_agent", {"agent_id": 1})) is None
