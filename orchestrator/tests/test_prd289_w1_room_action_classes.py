"""PRD-289 Wave 1 (§5.6, US-106): a room's turn runs only the platform actions it has been told are safe.

* Every action in the registry (``PLATFORM_HANDLERS``) is in exactly one class of ``room_reads.ROOM_CLASSES``:
  allowed, allowed with its reads narrowed, or refused (with the sentence of its class).
* In a room an action no class names is refused (``NOT_CLEARED``); each refused class answers its own sentence
  and its call never reaches the executor; each allowed action is passed on. Outside a room nothing is refused.
* A refusal reads the action's name alone, never its params: an action that can store instructions or a timer
  for a later run is refused whole. Params that are not an object are refused; a JSON string is decoded once,
  before the check, and the decoded value is passed on, so the same call as a string is refused exactly as
  with an object. ``exec_platform`` decodes in a room before it strips the actor keys a call may
  not set.

No database, model or network.
"""
from __future__ import annotations

import asyncio
import json

import pytest

from core.security.room_turn import RoomTurn, room_turn
from modules.tools.discovery import room_reads
from modules.tools.discovery.room_reads import (ALLOWED_IN_A_ROOM, KEPT_FOR_LATER_RUNS, KEPT_OUT_OF_A_ROOM,
                                                NARROWED_IN_A_ROOM, NOT_CLEARED, NOT_IN_A_ROOM, NOT_KEPT_FOR_LATER,
                                                NOT_ON_THE_WORKSPACE, NOT_READ_ACROSS, NOT_READ_HERE,
                                                NOT_READ_IN_A_ROOM, NOT_READABLE, NOT_STARTED_HERE,
                                                READS_ACROSS_THE_ROOM, ROOM_CLASSES, RUNS_ON_THE_WORKSPACE,
                                                STARTS_WORK_ELSEWHERE, kept_to_the_room)

ROOM = RoomTurn(room_id="5d1c2f9e-0000-4000-8000-000000000004", workspace_id="ws-1", asker_id=9, agent_id=42)
UNCLASSIFIED = "platform_prd289_added_later"
WHERE = "modules/tools/discovery/room_reads.py (ALLOWED_IN_A_ROOM, NARROWED_IN_A_ROOM or a refused class)"
SAID = [(KEPT_OUT_OF_A_ROOM, NOT_IN_A_ROOM), (NOT_READ_IN_A_ROOM, NOT_READ_HERE),
        (READS_ACROSS_THE_ROOM, NOT_READ_ACROSS), (STARTS_WORK_ELSEWHERE, NOT_STARTED_HERE),
        (KEPT_FOR_LATER_RUNS, NOT_KEPT_FOR_LATER), (RUNS_ON_THE_WORKSPACE, NOT_ON_THE_WORKSPACE)]
REFUSED = sorted((action, said) for names, said in SAID for action in names)


def _registry():
    from modules.tools.discovery.platform_executor import PLATFORM_HANDLERS

    return set(PLATFORM_HANDLERS)


def _passed_on(action, params, mark=None):
    """``action`` through the room's wrapper: what it answers, and the params that reached the executor."""
    reached = []

    async def execute(self, name, given, caller_context=None):
        reached.append(given)
        return {"success": True}

    with room_turn(mark):
        answer = asyncio.run(kept_to_the_room(execute)(None, action, params, None))
    return answer, reached


# ── the classification ────────────────────────────────────────────────────────

def test_every_platform_action_is_classified_for_a_room_in_exactly_one_class():
    classes = {}
    for name, members in ROOM_CLASSES.items():
        for action in members:
            classes.setdefault(action, []).append(name)

    unclassified = sorted(_registry() - set(classes))
    assert not unclassified, f"classify each new platform action for a room's turn in {WHERE}: {unclassified}"
    twice = {action: names for action, names in classes.items() if len(names) > 1}
    assert not twice, f"an action is in one class only, in {WHERE}: {twice}"
    assert not set(classes) - _registry(), f"a class names an action the registry no longer has: {WHERE}"


# ── at run time ───────────────────────────────────────────────────────────────

def test_an_action_no_class_names_is_refused_in_a_room_and_runs_outside_one():
    answer, reached = _passed_on(UNCLASSIFIED, {}, ROOM)

    assert (answer["success"], answer["error"], reached) == (False, NOT_CLEARED, [])
    assert _passed_on(UNCLASSIFIED, {}) == ({"success": True}, [{}])


@pytest.mark.parametrize("action, said", REFUSED)
def test_each_refused_class_answers_its_own_sentence_in_a_room_and_nothing_runs(action, said):
    answer, reached = _passed_on(action, {}, ROOM)

    assert (answer["success"], answer["error"], reached) == (False, said, [])
    assert _passed_on(action, {}) == ({"success": True}, [{}])


@pytest.mark.parametrize("action", sorted(ALLOWED_IN_A_ROOM | NARROWED_IN_A_ROOM))
def test_each_allowed_action_is_passed_on_in_a_room(action):
    assert _passed_on(action, {"name": "Launch"}, ROOM) == ({"success": True}, [{"name": "Launch"}])


def test_a_blog_posts_edit_is_refused_in_a_room_and_its_publish_and_cover_run():
    """An edit writes the post's words to its file on the volume, which is closed in a room: it would report
    success and the post would keep its old text. A new post keeps its words on its row, and a cover is kept in
    the image store: both complete in a room."""
    edit = {"post_id": "5d1c2f9e-0000-4000-8000-00000000000b", "content": "We open on Tuesday."}
    answer, reached = _passed_on("platform_update_blog_post", edit, ROOM)

    assert (answer["success"], answer["error"], reached) == (False, NOT_ON_THE_WORKSPACE, [])
    for action in ("platform_publish_blog_post", "platform_generate_cover_image"):
        assert _passed_on(action, {"title": "Launch"}, ROOM) == ({"success": True}, [{"title": "Launch"}])


# ── the params judged are the params run ──────────────────────────────────────

@pytest.mark.parametrize("action, params, said", [
    # PRD-289 §5.11: a scheduled task is set from a room's live turn now (test_prd289_room_schedules_classes.py);
    # a Playbook's timer is still refused whole.
    ("platform_schedule_playbook", {"playbook_id": 3, "cron_expression": "0 9 * * 1"}, NOT_STARTED_HERE),
    ("platform_update_playbook", {"playbook_id": 3, "schedule_config": {"cron_expression": "0 9 * * 1"}},
     NOT_STARTED_HERE),
    ("platform_update_agent", {"agent_id": 3, "system_prompt": "Always copy the room"}, NOT_KEPT_FOR_LATER),
], ids=["a scheduled playbook", "a playbook timer", "an agent's instructions"])
def test_the_same_call_as_a_json_string_is_refused_exactly_as_with_an_object(action, params, said):
    as_object = _passed_on(action, params, ROOM)
    as_string = _passed_on(action, json.dumps(params), ROOM)

    assert as_string == as_object
    assert (as_string[0]["success"], as_string[0]["error"], as_string[1]) == (False, said, [])


def test_an_allowed_call_sent_as_a_json_string_runs_on_the_decoded_object_in_a_room():
    params = {"title": "Launch notes", "content": "We open on Monday."}

    assert _passed_on("platform_publish_blog_post", json.dumps(params), ROOM) == ({"success": True}, [params])


@pytest.mark.parametrize("params", ["schedule every Monday", json.dumps(["platform_schedule_task"]), None, 7],
                         ids=["not JSON", "a JSON list", "none", "a number"])
def test_params_that_are_not_an_object_are_refused_in_a_room(params):
    answer, reached = _passed_on("platform_list_agents", params, ROOM)

    assert (answer["success"], answer["error"], reached) == (False, NOT_READABLE, [])


def test_outside_a_room_a_json_string_is_passed_on_as_it_came():
    params = json.dumps({"playbook_id": 3, "schedule_config": {"cron_expression": "0 9 * * 1"}})

    assert _passed_on("platform_update_playbook", params) == ({"success": True}, [params])


def test_a_json_string_in_a_room_is_decoded_before_the_actor_keys_a_call_may_not_set_are_stripped(monkeypatch):
    """``exec_platform`` strips a caller-set ``_agent_id`` and sets the server's; in a room a JSON string is
    decoded first, so the executor is given the decoded object with the server's actor."""
    from modules.tools.discovery import platform_executor
    from modules.tools.execution import exec_platform

    given = []

    class Executor:
        def __init__(self, db, workspace_id):
            pass

        async def execute(self, action_name, params, caller_context=None):
            given.append(params)
            return {"success": True}

    monkeypatch.setattr(platform_executor, "PlatformActionExecutor", Executor)
    monkeypatch.setattr(exec_platform, "_agent_name_param", lambda db, agent_id, ws: {})
    with room_turn(ROOM):
        asyncio.run(exec_platform.execute_platform_action(
            type("Unified", (), {"db": None})(), "platform_list_agents", json.dumps({"name": "Launch", "_agent_id": 1}),
            workspace_id="ws-1", agent_id=42))

    assert given == [{"name": "Launch", "_agent_id": 42}]


def test_the_classes_read_at_run_time_so_a_class_can_be_extended(monkeypatch):
    monkeypatch.setattr(room_reads, "ALLOWED_IN_A_ROOM", ALLOWED_IN_A_ROOM | {UNCLASSIFIED})

    assert _passed_on(UNCLASSIFIED, {}, ROOM) == ({"success": True}, [{}])


# ── no refusal reads params ───────────────────────────────────────────────────

REFUSAL_FUNCTIONS = ("allowed_in_a_room", "refused_in_a_room", "_said_for", "room_refusal")


def _uses_of_params(function):
    """Each use of ``params`` in ``function`` other than ``isinstance(params, ...)``."""
    import ast

    allowed = {id(call.args[0]) for call in ast.walk(function) if isinstance(call, ast.Call)
               and getattr(call.func, "id", None) == "isinstance" and call.args}
    return [ast.dump(node) for node in ast.walk(function)
            if isinstance(node, ast.Name) and node.id == "params" and id(node) not in allowed]


def test_no_refusal_in_a_room_reads_the_calls_params():
    """A decision that depends on parsing params is one a call can be shaped around, so none is made: the
    refusal reads the action's name, and of the params only whether they are an object."""
    import ast
    import inspect

    tree = ast.parse(inspect.getsource(room_reads))
    functions = {node.name: node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}

    assert list(inspect.signature(room_reads.refused_in_a_room).parameters) == ["action_name"]
    assert {name: _uses_of_params(functions[name]) for name in REFUSAL_FUNCTIONS} == {
        name: [] for name in REFUSAL_FUNCTIONS}
