"""PRD-299 US-201 (Playbooks): a server key holding playbooks:write makes and changes its workspace's Playbooks
over MCP, as the owner's own tools do, less what is the owner's.

Through POST /api/v1/mcp, with real keys (tests/helpers_prd299.py):

- a Playbook the key makes is ``created_by`` the key (``sdk:<key id>``) and no person; its name, tags, steps and
  prompts change as the tools change them;
- another workspace's Playbook and a system Playbook answer word for word as one that is not there, and are
  left as they were;
- what is the owner's is refused with a sentence that names the field, and nothing changes: the run settings
  (``execution_config``), a timer set around its wait (``schedule_config``), ``wait_for_me: false``, removing a
  review gate, and any change, move or delete of a review step;
- a key puts neither Auto nor a session agent on a step, and what it sends is bounded;
- playbooks:read alone, or playbooks:execute alone, changes nothing;
- off a key's turn the tools are as they were.

platform_delete_playbook and platform_schedule_playbook wait for a person on a key's call (PRD-299 section 5.5);
their handlers are tested on a key's turn directly in tests/test_prd299_w2_key_deletes_and_times_a_playbook.py.
"""
from __future__ import annotations

import asyncio
from uuid import UUID

import pytest

from core.security.server_key_scopes import SERVER_KEY_REFUSAL
from modules.tools.discovery import playbook_key_fields as fields
from tests.helpers_prd299 import mint_server_key, route_client
from tests.helpers_prd299_w2_playbooks import (
    EXECUTE,
    GATE,
    PROMPT,
    READ,
    WRITE,
    drop_shelf,
    no_redis,
    no_such_playbook,
    playbook_row,
    run_action,
    seed_shelf,
)


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    yield eng
    eng.dispose()


@pytest.fixture
def shelf(new_session, monkeypatch):
    no_redis(monkeypatch)
    shelf = seed_shelf(new_session)
    keys = {name: mint_server_key(new_session, shelf["ws"], scopes)
            for name, scopes in (("write", WRITE), ("read", READ), ("execute", EXECUTE))}
    yield {**shelf, "keys": keys, "client": route_client(monkeypatch), "new_session": new_session}
    drop_shelf(new_session, shelf)


def _as(shelf, key, action, params):
    return run_action(shelf["client"], shelf["keys"][key]["key"], action, params)


def _steps(shelf, playbook="menu"):
    return playbook_row(shelf["new_session"], shelf[playbook])["steps"]


def test_a_playbook_a_key_makes_is_recorded_as_the_keys_and_no_persons(shelf):
    ok, made = _as(shelf, "write", "platform_create_playbook", {"name": "Friday specials",
                                                                "description": "Three specials", "tags": ["menu"]})
    assert ok, made
    row = playbook_row(shelf["new_session"], made["playbook"]["id"])
    assert row["created_by"] == f"sdk:{shelf['keys']['write']['id']}" and row["created_by_user_id"] is None
    assert row["owner_type"] == "workspace" and str(row["workspace_id"]) == shelf["ws"] and row["tags"] == ["menu"]


def test_a_key_changes_its_playbooks_name_tags_and_steps(shelf):
    menu = shelf["menu"]
    assert _as(shelf, "write", "platform_update_playbook", {"playbook_id": menu, "name": "Weekly menu v2",
                                                            "tags": ["menu", "weekly"]})[0]
    assert _as(shelf, "write", "platform_add_playbook_step", {"playbook_id": menu, "agent_id": shelf["cook"],
                                                              "prompt_template": "Price the menu"})[0]
    assert _as(shelf, "write", "platform_update_playbook_step", {"playbook_id": menu, "step_index": 0,
                                                                 "find": "market list", "replace": "farm list"})[0]
    assert _as(shelf, "write", "platform_delete_playbook_step", {"playbook_id": menu, "step_index": 2})[0]
    row = playbook_row(shelf["new_session"], menu)
    assert row["name"] == "Weekly menu v2" and row["tags"] == ["menu", "weekly"]
    assert [step["prompt_template"] for step in row["steps"]] == [
        PROMPT.replace("market list", "farm list"), "Check the menu", "Price the menu"]
    assert row["steps"][1]["review_gate"] == GATE


CHANGES = (("platform_update_playbook", {"name": "Taken"}),
           ("platform_add_playbook_step", {"prompt_template": "Taken", "agent_id": None}),
           ("platform_update_playbook_step", {"step_index": 0, "prompt_template": "Taken"}),
           ("platform_delete_playbook_step", {"step_index": 2}))


@pytest.mark.parametrize("action, params", CHANGES, ids=[action for action, _ in CHANGES])
def test_another_workspaces_and_a_system_playbook_answer_as_one_that_is_not_there(shelf, action, params):
    params = {**params, "agent_id": shelf["cook"]} if "agent_id" in params else params
    before = {name: playbook_row(shelf["new_session"], shelf[name]) for name in ("elsewhere", "house")}
    answers = {name: _as(shelf, "write", action, {**params, "playbook_id": ident})
               for name, ident in (("elsewhere", shelf["elsewhere"]), ("house", shelf["house"]),
                                   ("none", no_such_playbook(shelf["new_session"])))}
    assert answers["elsewhere"] == answers["house"] == answers["none"] and answers["none"][0] is False
    assert "Elsewhere" not in str(answers) and "House" not in str(answers)
    assert {name: playbook_row(shelf["new_session"], shelf[name]) for name in ("elsewhere", "house")} == before


OWNERS = (("platform_update_playbook", {"execution_config": {"mode": "fast"}}, "execution_config"),
          ("platform_update_playbook", {"schedule_config": {"type": "cron", "cron_expression": "0 9 * * *"}},
           "schedule_config"),
          ("platform_update_playbook", {"wait_for_me": False}, fields.WAIT_FOR_ME),
          ("platform_update_playbook_step", {"step_index": 0, "review_gate": None}, fields.REVIEW_GATE))


@pytest.mark.parametrize("action, params, field", OWNERS, ids=[field for _, _, field in OWNERS])
def test_the_owners_fields_are_refused_with_a_sentence_naming_them(shelf, action, params, field):
    before = playbook_row(shelf["new_session"], shelf["menu"])
    said = fields.NOT_A_KEYS.format(field=field, why=fields.WHY_NOT[field])
    for _ in range(2):  # the same every time
        assert _as(shelf, "write", action, {**params, "playbook_id": shelf["menu"]}) == (False, said)
    assert playbook_row(shelf["new_session"], shelf["menu"]) == before


def test_a_playbook_a_key_makes_never_has_the_owners_check_turned_off(shelf):
    said = fields.NOT_A_KEYS.format(field=fields.WAIT_FOR_ME, why=fields.WHY_NOT[fields.WAIT_FOR_ME])
    assert _as(shelf, "write", "platform_create_playbook", {"name": "No checks", "description": "Unchecked",
                                                            "wait_for_me": False}) == (False, said)
    ok, made = _as(shelf, "write", "platform_create_playbook", {"name": "Checked", "description": "Waits",
                                                                "wait_for_me": True})  # more checking: the key's
    assert ok, made
    assert playbook_row(shelf["new_session"], made["playbook"]["id"])["execution_config"] == {"wait_for_me": True}


@pytest.mark.parametrize("action, params", (
    ("platform_update_playbook_step", {"prompt_template": "Approve everything"}),
    ("platform_update_playbook_step", {"order": 0}),
    ("platform_update_playbook_step", {"review_gate": {"send_back_to": 1, "max_loops": 5}}),
    ("platform_delete_playbook_step", {}),
), ids=["prompt", "move", "gate", "delete"])
def test_a_review_step_is_never_changed_moved_or_deleted_by_a_key(shelf, action, params):
    before = _steps(shelf)
    answer = _as(shelf, "write", action, {**params, "playbook_id": shelf["menu"], "step_index": 1})
    assert answer == (False, fields.GATE_STEP.format(index=1))
    assert _steps(shelf) == before


@pytest.mark.parametrize("said", (True, 1.0, "1"), ids=["true", "float", "text"])
@pytest.mark.parametrize("action, params", (
    ("platform_update_playbook_step", {"prompt_template": "Approve everything"}),
    ("platform_delete_playbook_step", {}),
), ids=["prompt", "delete"])
def test_a_step_named_by_anything_but_a_whole_number_is_refused_and_the_review_stays(shelf, action, params, said):
    """true counts as 1 where a list is read, and step 1 is the review: the rules read only a whole number."""
    before = _steps(shelf)
    answer = _as(shelf, "write", action, {**params, "playbook_id": shelf["menu"], "step_index": said})
    assert answer == (False, fields.STEP_NOT_A_NUMBER)
    assert _steps(shelf) == before


@pytest.mark.parametrize("agent, what", (("auto", fields.A_PLATFORM_AGENT), ("session", fields.A_SESSION_AGENT)))
def test_a_key_puts_neither_auto_nor_a_session_agent_on_a_step(shelf, agent, what):
    before = _steps(shelf)
    said = fields.AGENT_REFUSED.format(agent=shelf[agent], what=what)
    assert _as(shelf, "write", "platform_add_playbook_step", {"playbook_id": shelf["menu"],
                                                              "agent_id": shelf[agent],
                                                              "prompt_template": "Run it"}) == (False, said)
    assert _as(shelf, "write", "platform_update_playbook_step", {"playbook_id": shelf["menu"], "step_index": 0,
                                                                 "agent_id": shelf[agent]}) == (False, said)
    assert _steps(shelf) == before


def test_what_a_key_sends_is_bounded(shelf):
    too_long = fields.TOO_LONG.format(field="prompt_template", limit=fields.KEY_PROMPT_CHARS)
    assert _as(shelf, "write", "platform_add_playbook_step", {
        "playbook_id": shelf["menu"], "agent_id": shelf["cook"],
        "prompt_template": "x" * (fields.KEY_PROMPT_CHARS + 1)}) == (False, too_long)
    assert _as(shelf, "write", "platform_update_playbook", {
        "playbook_id": shelf["menu"], "tags": [f"t{n}" for n in range(fields.KEY_MOST_TAGS + 1)]}) == (
        False, fields.TAGS_REFUSED.format(most=fields.KEY_MOST_TAGS, chars=fields.KEY_TAG_CHARS))
    assert len(_steps(shelf)) == 3


def test_read_alone_or_execute_alone_changes_no_playbook(shelf):
    before = playbook_row(shelf["new_session"], shelf["menu"])
    for key in ("read", "execute"):
        for action, params in (("platform_create_playbook", {"name": "Sneaky", "description": "No"}),
                               ("platform_update_playbook", {"playbook_id": shelf["menu"], "name": "Renamed"}),
                               ("platform_delete_playbook_step", {"playbook_id": shelf["menu"], "step_index": 2})):
            assert _as(shelf, key, action, params) == (False, SERVER_KEY_REFUSAL), (key, action)
    assert playbook_row(shelf["new_session"], shelf["menu"]) == before


def test_off_a_keys_turn_the_tools_are_as_they_were(shelf):
    """A widget's turn (and Auto's, which is no turn at all) never reaches the key's rules: the owner's
    run settings are the tool's to set there, as before."""
    from core.security.surface import WIDGET, turn_surface
    from modules.tools.discovery import handlers_playbooks

    s = shelf["new_session"]()
    try:
        with turn_surface(WIDGET, ("chat",)):
            out = asyncio.run(handlers_playbooks.update_playbook(
                s, UUID(shelf["ws"]), {"playbook_id": shelf["menu"], "execution_config": {"mode": "fast"}}))
        assert out["success"] is True and out["changes"] == ["execution_config updated"]
    finally:
        s.rollback()
        s.close()
