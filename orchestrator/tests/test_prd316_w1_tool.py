"""PRD-316 Wave 1 (§5): ``platform_propose_change``, the agent's way to ask for a change, against Postgres.

It files a request on a ticket and nothing more. The person it works for is kept with the request, so they cannot
approve their own medium or high-risk change through an agent. It is offered only where an Executor is connected, and
no tool signs, approves or reads a signature.
"""
# ruff: noqa: F811 -- the fixtures are imported, then named as arguments
from __future__ import annotations

import asyncio

from modules.tools.discovery.change_categories import CHANGES_ACTION_CATEGORY, change_categories_hidden
from modules.tools.discovery.handlers_changes import NOT_ALLOWED, propose_change
from services.changes.executors import NONE_HERE
from services.changes.signing import ASKED_FOR_IT
from tests.helpers_prd316 import board, db_session  # noqa: F401

TOOL = "platform_propose_change"


def _call(board, person=None, **params):
    server_side = {"_agent_id": 7, "_agent_name": "Ops", "_driving_user_id": person.pk if person else None}
    return asyncio.run(propose_change(board.db, board.ws, {**server_side, **params}))


def _asks(board, **changed):
    wanted = board.wanted(**changed)
    return {**{k: v for k, v in wanted.items() if k != "params"}, "values": wanted["params"]}


def test_with_no_template_it_says_what_can_be_asked_for_and_files_nothing(board):
    assert _call(board, board.editor) == {"success": False, "error": NONE_HERE}
    board.introduce()
    answer = _call(board, board.editor)
    assert (answer["success"], answer["filed"]) == (True, False)
    assert [t["name"] for t in answer["executors"][0]["templates"]] == ["scale-service"]
    assert board.work()["requests"] == []


def test_it_files_the_request_with_the_agent_and_the_person_it_works_for(board):
    board.introduce()
    answer = _call(board, board.editor, **_asks(board))
    assert answer["filed"] is True and "Nothing has been changed yet" in answer["message"], answer
    row = board.row(answer["change"]["id"])
    assert (row.state, row.asked_by_agent, row.asked_by_user) == ("requested", 7, board.editor.pk)
    assert board.work()["requests"][0]["proposed_by"] == "agent:7"


def test_the_person_behind_the_agent_cannot_approve_what_it_asked_for(board):
    from tests.helpers_prd316 import template

    board.register(board.owner)
    board.introduce(board.owner, templates=[template(risk="medium")])
    change_id = _call(board, board.owner, **_asks(board))["change"]["id"]
    board.draft(change_id, "medium")
    answer = board.sign(board.owner, change_id)
    assert (answer.status_code, answer.json()["detail"]) == (403, ASKED_FOR_IT.format(risk="medium"))


def test_a_person_who_may_not_ask_gains_nothing_through_an_agent(board):
    board.introduce()
    for role in ("viewer", None):
        assert _call(board, board.person(role), **_asks(board)) == {"success": False, "error": NOT_ALLOWED}
    assert board.work()["requests"] == []


def test_a_wrong_value_is_said_in_the_same_turn(board):
    board.introduce()
    many = _call(board, board.editor, **_asks(board, params={"replicas": 99, "service": "payments-api", "tag": "v1"}))
    assert many == {"success": False, "error": "replicas must be a whole number from 2 to 20."}
    assert "yes" in _call(board, board.editor, **_asks(board), yes=True)["error"]
    assert board.work()["requests"] == []


def test_it_is_hidden_until_an_executor_with_a_working_key_is_connected(board):
    from core.models.sdk_api_keys import SdkApiKey
    from core.models.workspaces import Workspace

    here = board.db.get(Workspace, board.ws)
    assert change_categories_hidden(here, board.db) == (CHANGES_ACTION_CATEGORY,)
    board.introduce()
    assert change_categories_hidden(here, board.db) == ()
    board.db.query(SdkApiKey).filter(SdkApiKey.id == board.api_key).update({"is_active": False})
    board.db.commit()
    assert change_categories_hidden(here, board.db) == (CHANGES_ACTION_CATEGORY,)
    assert change_categories_hidden(None, board.db) == (CHANGES_ACTION_CATEGORY,)


def test_no_other_tool_touches_a_change_and_no_key_or_room_member_who_may_not_ask_reaches_this_one():
    from core.security.server_key_excluded import EXCLUDED
    from modules.tools.discovery import get_action_registry

    assert [a.name for a in get_action_registry().get_by_category(CHANGES_ACTION_CATEGORY)] == [TOOL]
    assert TOOL in EXCLUDED
