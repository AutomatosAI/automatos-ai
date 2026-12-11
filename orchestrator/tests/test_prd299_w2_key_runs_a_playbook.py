"""PRD-299 US-201 (Playbooks): a server key holding playbooks:execute starts its workspace's Playbook over MCP,
and the run comes out as the key's run on its REST route does (``POST /api/workflow-recipes/{id}/execute``).

Through POST /api/v1/mcp, with real keys, and the launch alone stood in for (``get_playbook_engine``):

- the run's row has the same recorded columns as the REST route's for the same key: ``triggered_by`` api_key,
  the key named in its metadata, pending at step 0; the Playbook's use is counted, and the run's card is made
  as the route makes it;
- it is launched as the workspace's own: no key's turn, no mark (``as_the_workspaces_own``);
- what the run spends counts against the key's tokens a minute (``services.key_limits``);
- no watch is made for it (a key has no chat to report to), and its card's number is in the answer only for a
  key that reads the board too (tasks:read);
- playbooks:write alone starts no run; a key never turns the owner's check off for its run; another
  workspace's Playbook starts nothing and answers as one that is not there;
- a ``playbook_id`` in any form but a whole number or a string of digits starts nothing, whatever
  ``playbook_name`` the call also sends; a string of digits starts that Playbook.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace
from uuid import UUID

import pytest
from sqlalchemy import text

from core.security.server_key_scopes import SERVER_KEY_REFUSAL
from modules.tools.discovery import playbook_key_fields as fields
from modules.tools.discovery.playbook_key_writes import PLAYBOOK_NOT_FOUND
from tests.helpers_prd299 import mint_server_key, route_client
from tests.helpers_prd299_w2_playbooks import (
    EXECUTE,
    WRITE,
    drop_shelf,
    misspelled_ids,
    no_redis,
    no_such_playbook,
    playbook_row,
    run_action,
    runs_of,
    seed_shelf,
)

RUN = "platform_execute_playbook"
TOKENS = 700


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    yield eng
    eng.dispose()


class _Engine:
    """The one launcher, standing in: what each launch was asked, and the turn it was asked on."""

    def __init__(self):
        self.launches = []

    def launch(self, **asked):
        from core.security.surface import keyed_turn, server_key_turn, stamp_origin

        self.launches.append({**asked, "server_key_turn": server_key_turn(), "keyed_turn": keyed_turn(),
                              "origin": stamp_origin(None)})


@pytest.fixture
def shelf(new_session, monkeypatch):
    no_redis(monkeypatch)
    launcher, watches = _Engine(), []
    monkeypatch.setattr("services.playbook_engine.get_playbook_engine", lambda: launcher)
    monkeypatch.setattr("modules.tools.discovery.handlers_watches.auto_create_watch",
                        lambda *args, **kwargs: watches.append(kwargs))
    shelf = seed_shelf(new_session)
    keys = {"execute": mint_server_key(new_session, shelf["ws"], EXECUTE),
            "board": mint_server_key(new_session, shelf["ws"], (*EXECUTE, "tasks:read")),
            "write": mint_server_key(new_session, shelf["ws"], WRITE)}
    yield {**shelf, "keys": keys, "client": route_client(monkeypatch), "new_session": new_session,
           "launcher": launcher, "watches": watches}
    drop_shelf(new_session, shelf)


def _run(shelf, key="execute", **params):
    return run_action(shelf["client"], shelf["keys"][key]["key"], RUN, {"playbook_id": shelf["menu"], **params})


def _rest_run(shelf, key="execute"):
    """The same key's run on its REST route, as the route's key gate hands it over."""
    from api.workflow_recipes import execute_recipe

    minted = shelf["keys"][key]
    ctx = SimpleNamespace(workspace_id=UUID(shelf["ws"]), auth_type="sdk_key", api_key_id=minted["id"],
                          user=SimpleNamespace(id=f"sdk:{minted['id']}", email=None))
    s = shelf["new_session"]()
    try:
        return asyncio.run(execute_recipe(str(shelf["menu"]), ctx=ctx, body={}, db=s))
    finally:
        s.close()


def _card(new_session, execution_id):
    s = new_session()
    try:
        return dict(s.execute(text(
            "SELECT created_by_type, source_type, tags, assigned_agent_id FROM board_tasks WHERE source_id = :e"),
            {"e": execution_id}).mappings().first() or {})
    finally:
        s.close()


def test_a_keys_run_over_mcp_is_recorded_as_its_run_on_the_rest_route(shelf):
    ok, started = _run(shelf)
    assert ok, started
    rest = _rest_run(shelf)
    over_mcp, over_rest = runs_of(shelf["new_session"], [shelf["menu"]])
    assert over_mcp["execution_id"] == started["execution_id"]
    assert over_rest["execution_id"] == rest["recipe_execution_id"]
    same = ("recipe_id", "workspace_id", "status", "input_data", "current_step", "triggered_by", "execution_metadata")
    assert {c: over_mcp[c] for c in same} == {c: over_rest[c] for c in same}
    assert over_mcp["triggered_by"] == "api_key" and over_mcp["status"] == "pending"
    assert over_mcp["execution_metadata"]["api_key"] == f"sdk:{shelf['keys']['execute']['id']}"
    assert playbook_row(shelf["new_session"], shelf["menu"])["use_count"] == 2
    card = _card(shelf["new_session"], over_mcp["execution_id"])
    assert card == _card(shelf["new_session"], over_rest["execution_id"]) and card["tags"] == ["recipe", "api_key"]


def test_a_keys_run_is_launched_as_the_workspaces_own_with_no_mark(shelf):
    assert _run(shelf)[0]
    (launch,) = shelf["launcher"].launches
    assert launch["server_key_turn"] is False and launch["keyed_turn"] is False and launch["origin"] == {}
    assert launch["recipe_id"] == shelf["menu"] and str(launch["workspace_id"]) == shelf["ws"]


def test_what_a_keys_run_spends_counts_against_its_tokens_a_minute(shelf):
    from services.key_limits import tokens_last_minute

    ok, started = _run(shelf)
    assert ok, started
    minted = shelf["keys"]["execute"]
    s = shelf["new_session"]()
    try:
        s.execute(text(
            "INSERT INTO llm_usage (workspace_id, model_id, provider, tier, execution_id, input_tokens, "
            "output_tokens, total_tokens, input_cost, output_cost, total_cost, created_at) VALUES "
            "(CAST(:ws AS uuid), 'm', 'p', 'direct', :ex, 0, :t, :t, 0, 0, 0, now())"),
            {"ws": shelf["ws"], "ex": started["execution_id"], "t": TOKENS})
        s.commit()
        assert tokens_last_minute(s, shelf["ws"], f"sdk:{minted['id']}", minted["id"]) == TOKENS
        assert tokens_last_minute(s, shelf["ws"], f"sdk:{shelf['keys']['board']['id']}",
                                  shelf["keys"]["board"]["id"]) == 0
    finally:
        s.close()


def test_no_watch_is_made_and_the_card_number_comes_only_with_tasks_read(shelf):
    ok, plain = _run(shelf)
    assert ok, plain
    ok, with_board = _run(shelf, key="board")
    assert ok, with_board
    assert shelf["watches"] == []
    assert "number" not in plain and "number" in with_board


def test_write_alone_starts_no_run(shelf):
    assert _run(shelf, key="write") == (False, SERVER_KEY_REFUSAL)
    assert runs_of(shelf["new_session"], [shelf["menu"]]) == [] and shelf["launcher"].launches == []


def test_a_key_never_turns_the_owners_check_off_for_its_run(shelf):
    said = fields.NOT_A_KEYS.format(field=fields.WAIT_FOR_ME, why=fields.WHY_NOT[fields.WAIT_FOR_ME])
    assert _run(shelf, wait_for_me=False) == (False, said)
    assert runs_of(shelf["new_session"], [shelf["menu"]]) == []
    ok, waits = _run(shelf, wait_for_me=True)  # more checking is the key's to ask for
    assert ok, waits
    assert runs_of(shelf["new_session"], [shelf["menu"]])[0]["execution_metadata"]["wait_for_me"] is True


def test_another_workspaces_playbook_starts_nothing_and_answers_as_one_that_is_not_there(shelf):
    theirs = _run(shelf, playbook_id=shelf["elsewhere"])
    assert theirs == _run(shelf, playbook_id=no_such_playbook(shelf["new_session"])) and theirs[0] is False
    assert "Elsewhere" not in str(theirs)
    assert runs_of(shelf["new_session"], [shelf["elsewhere"]]) == [] and shelf["launcher"].launches == []


@pytest.mark.parametrize("which", ("house", "elsewhere"))
def test_a_run_of_an_id_in_another_form_starts_nothing(shelf, which):
    """The name is the key's own Playbook's; the id, read as the database would read it, is not."""
    for said in misspelled_ids(shelf[which]):
        assert _run(shelf, playbook_id=said, playbook_name="Weekly menu") == (False, PLAYBOOK_NOT_FOUND), said
    assert runs_of(shelf["new_session"], [shelf["menu"], shelf["house"], shelf["elsewhere"]]) == []
    assert shelf["launcher"].launches == []


def test_a_run_named_by_its_id_in_digits_starts_that_playbook(shelf):
    ok, started = _run(shelf, playbook_id=str(shelf["menu"]))
    assert ok, started
    (launch,) = shelf["launcher"].launches
    assert launch["recipe_id"] == shelf["menu"] and started["playbook_id"] == shelf["menu"]
