"""PRD-299: what find_action answers a server key. No database.

Most of what a key may call is not in its tool list (tests/test_prd299_mcp_default_list.py), so this answer
is where its client reads how to call an action:

- each match carries the schema ``?tools=all`` lists for the action, not the short form of the search's own
  rows (each parameter's type and description);
- the answer is one the route can write whole: the route cuts a text past its bound wherever that falls, so
  the last rows are left out first and the note says how many.
"""
from __future__ import annotations

import json

from modules.tools.discovery.handlers_capabilities import _match_row
from services.key_scope_choices import key_scope_choices
from services.mcp_server import runner
from services.mcp_server.catalogue import FIND_LIMIT_MAX, LISTED_BY_DEFAULT, action_tool, callable_actions
from services.session_tools import MAX_TOOL_RESULT_CHARS
from services.session_tools_rpc import render_result

FOUND = {"success": True, "query": "zzqx", "ranker": "semantic", "catalog_size": 3}


def _widest():
    scopes = next(preset.scopes for preset in key_scope_choices().presets if preset.id == "read_and_write")
    return callable_actions(scopes)


def _rows(actions):
    return [runner._for_the_key(_match_row(action, True)) for action in actions]


def _text(answer) -> str:
    return render_result(answer)["content"][0]["text"]


def test_every_match_carries_the_schema_the_full_list_gives_its_action():
    actions = _widest()
    assert len([action for action in actions if action.name not in LISTED_BY_DEFAULT]) > 200
    for action, row in zip(actions, _rows(actions)):
        assert row["params"] == action_tool(action)["inputSchema"], action.name
        assert row["call_with"].startswith(f"run_action(action='{action.name}'"), action.name


def test_the_short_form_left_out_what_a_client_needs_to_call_some_of_them():
    """Why the row is whole: these are parameters whose allowed values the short form does not hold."""
    by_name = {action.name: action for action in _widest()}
    for name, parameter in (("platform_list_tasks", "status"), ("platform_create_agent", "agent_type")):
        short = _match_row(by_name[name], True)["params"]["properties"][parameter]
        whole = runner._for_the_key(_match_row(by_name[name], True))["params"]["properties"][parameter]
        assert "enum" not in short and whole["enum"], name


def test_a_match_asked_for_without_its_parameters_is_answered_none():
    action = _widest()[0]
    assert "params" not in runner._for_the_key(_match_row(action, False))


def test_a_few_matches_are_all_answered_and_the_note_is_the_plain_one():
    rows = _rows(_widest()[:3])
    answer = runner._fitted(FOUND, rows)
    assert answer["matches"] == rows and answer["note"] == runner.FIND_NOTE
    assert json.loads(_text(answer))["matches"] == rows


def test_the_largest_matches_are_cut_to_what_the_route_writes_whole():
    """The 25 largest rows of the widest key are past the route's bound together: the answer keeps the
    leading ones, says how many it left out, and is written whole."""
    rows = sorted(_rows(_widest()), key=lambda row: len(json.dumps(row)), reverse=True)[:FIND_LIMIT_MAX]
    assert len(json.dumps({**FOUND, "matches": rows}, indent=2)) > MAX_TOOL_RESULT_CHARS
    answer = runner._fitted(FOUND, rows)
    kept = len(answer["matches"])
    assert 1 <= kept < len(rows) and answer["matches"] == rows[:kept]
    assert answer["note"] == f"{runner.FIND_NOTE} {runner.FIND_LEFT_OUT.format(left=len(rows) - kept)}"
    text = _text(answer)
    assert len(text) <= MAX_TOOL_RESULT_CHARS and not text.endswith("(truncated)")
    assert json.loads(text)["matches"] == rows[:kept]
    one_more = runner._answer(FOUND, rows, kept + 1)
    assert len(json.dumps(one_more, indent=2)) > MAX_TOOL_RESULT_CHARS - runner.FIND_ANSWER_ROOM


def test_one_match_is_answered_whatever_its_size_and_none_is_none():
    row = {"action": "platform_list_tasks", "params": {"properties": {"x": {"description": "y" * 50_000}}}}
    assert runner._fitted(FOUND, [row, row])["matches"] == [row]
    assert runner._fitted(FOUND, []) == {**FOUND, "matches": [], "note": runner.FIND_NOTE}
