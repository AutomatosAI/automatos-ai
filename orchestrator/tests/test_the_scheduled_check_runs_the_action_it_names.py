"""The orchestrator heartbeat's tool calls run, and only what worked is listed as done.

The tick handed ``platform_execute``, the dispatcher its model is told to use, to an executor that knows actions
and not the dispatcher: every such call came back "unknown action", and was still listed in ``actions_taken``.
A call now runs the action it names. At the levels that only report, an action that would change something is
answered with why it did not run. The executor is a recorded fake; the action registry is the real one.
"""
from __future__ import annotations

import asyncio
import json
import uuid
from types import SimpleNamespace as NS
from unittest.mock import MagicMock

import pytest

from services import orchestrator_heartbeat_tools as tools

WS = str(uuid.uuid4())
LISTED = {"success": True, "result": {"tasks": []}}
READ, WRITE, REPORT, NOTE = (
    "platform_list_tasks", "platform_create_task", "platform_submit_report", "platform_send_notification")


@pytest.fixture
def ran(monkeypatch):
    """Every call that reached the executor, as (tool, parameters, workspace); each answers ``ran.answer``."""
    seen = NS(calls=[], answer=LISTED)

    class Executor:
        def __init__(self, db):
            pass

        async def execute_tool(self, tool_name, parameters, workspace_id=None):
            seen.calls.append((tool_name, parameters, str(workspace_id)))
            if isinstance(seen.answer, Exception):
                raise seen.answer
            return seen.answer

    monkeypatch.setattr("modules.tools.execution.unified_executor.UnifiedToolExecutor", Executor)
    return seen


def _call(name, arguments, call_id="call_1"):
    sent = arguments if isinstance(arguments, str) else json.dumps(arguments)
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": sent}}


def _named(action, params=None):
    return _call("platform_execute", {"action": action, "params": params or {}})


def _turn(*calls, level="notify"):
    """The answers the model reads, parsed, and the actions listed as taken."""
    response = NS(content="", tool_calls=list(calls))
    messages, taken = asyncio.run(tools.run_tool_turn(MagicMock(), WS, response, level))
    assert [m["role"] for m in messages] == ["assistant"] + ["tool"] * len(calls)
    assert [m["tool_call_id"] for m in messages[1:]] == [c["id"] for c in calls]
    return [json.loads(m["content"]) for m in messages[1:]], taken


@pytest.mark.parametrize("params", [{"status": "review"}, json.dumps({"status": "review"})])
def test_the_dispatcher_runs_the_action_it_names_and_lists_it_under_that_name(ran, params):
    arguments = {"action": READ, "params": params}
    answers, taken = _turn(_call("platform_execute", arguments))

    assert ran.calls == [("platform_execute", arguments, WS)]
    assert answers == [LISTED] and taken == [{"tool": READ, "params": {"status": "review"}}]


def test_a_tool_called_by_its_own_name_runs_too(ran):
    assert _turn(_call(READ, {"status": "review"}))[1] == [{"tool": READ, "params": {"status": "review"}}]


@pytest.mark.parametrize("answer", [
    {"success": False, "error": "No such ticket"}, {"error": "refused"}, RuntimeError("connection to db-1 lost")])
def test_a_call_that_did_not_work_is_answered_and_never_listed_as_done(ran, answer):
    ran.answer = answer
    [said], taken = _turn(_named(READ))

    assert len(ran.calls) == 1 and taken == [] and said["error"]
    assert "db-1" not in said["error"]  # the model is told it failed, never the exception's text


@pytest.mark.parametrize("level", ["silent", "notify", "a level nobody knows"])
@pytest.mark.parametrize("call", [_named(WRITE, {"title": "Chase it"}), _call(WRITE, {"title": "Chase it"})])
def test_a_level_that_only_reports_changes_nothing(ran, level, call):
    [said], taken = _turn(call, level=level)

    assert ran.calls == [] and taken == []
    assert said["error"] == tools.ONLY_REPORTS.format(action=WRITE)


@pytest.mark.parametrize("level", ["act_notify", "autonomous"])
def test_a_level_that_acts_makes_the_change(ran, level):
    assert _turn(_named(WRITE, {"title": "Chase it"}), level=level)[1] == [
        {"tool": WRITE, "params": {"title": "Chase it"}}]


@pytest.mark.parametrize("level, action, runs", [
    ("silent", REPORT, True), ("silent", NOTE, False), ("notify", REPORT, True), ("notify", NOTE, True)])
def test_a_check_that_only_reports_may_still_report(ran, level, action, runs):
    _turn(_call(action, {"title": "Two tickets wait"}), level=level)
    assert len(ran.calls) == int(runs)


@pytest.mark.parametrize("call", [
    _call("composio_execute", {"action": "GMAIL_SEND_EMAIL"}), _named("composio_execute"), _named("platform_no_such"),
    _call("platform_execute", {}), _call("platform_execute", "{not json")])
def test_a_call_the_check_does_not_offer_or_cannot_read_runs_nothing_and_is_answered(ran, call):
    [said], taken = _turn(call, level="autonomous")
    assert ran.calls == [] and taken == [] and said["error"]


def test_a_later_call_runs_after_one_that_failed(ran):
    answers, taken = _turn(_named(WRITE), {**_named(READ), "id": "call_2"})
    assert "error" in answers[0] and answers[1] == LISTED and [t["tool"] for t in taken] == [READ]


def test_older_exchanges_are_dropped_whole_so_no_answer_loses_its_call():
    preamble = [{"role": "system"}, {"role": "user"}]
    exchange = [{"role": "assistant"}, {"role": "tool"}, {"role": "tool"}]

    assert tools.latest_exchanges([*preamble, *exchange * 2]) == [*preamble, *exchange * 2]
    assert tools.latest_exchanges([*preamble, *exchange * 4]) == [*preamble, *exchange * 2]
