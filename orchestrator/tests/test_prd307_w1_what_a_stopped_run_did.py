"""PRD-307 Wave 1 (§10.3 item 8): what a run a spending limit stopped had done, and who starts it again.

The run's tool calls are noted as they end, whatever way the tool was called. Only a run that surely changed nothing,
stopped for the first time, comes back by itself. No database.
"""
from __future__ import annotations

import asyncio

import pytest

from services.budgets.stopped_work import (
    ALREADY_DID, CANNOT_TELL, OUTCOME_UNKNOWN, STOPPED_BEFORE, noted, noting_calls, one_more_stop, stops_of,
    why_a_person_decides)

WORKED = {"success": True}


def _made(*calls):
    """What a run that made ``calls`` (name, arguments, result) is noted to have done."""
    async def run():
        with noting_calls() as made:
            for name, args, result in calls:
                async def tool(_name, _args, _call_id, _ws, result=result):
                    if isinstance(result, Exception):
                        raise result
                    return result

                try:
                    await noted(tool)(name, args, "call_1", "ws")
                except RuntimeError:
                    pass
        return made

    return asyncio.run(run())


@pytest.mark.parametrize("name, args, action", [
    ("platform_execute", {"action": "platform_create_task", "params": {}}, "platform_create_task"),
    ("composio_execute", {"action": "GMAIL_SEND_EMAIL"}, "GMAIL_SEND_EMAIL"),
    ("SLACK_SEND_MESSAGE", {"action": "not the tool's"}, "SLACK_SEND_MESSAGE"),
    ("memory", {"command": "create"}, "memory_create"),
])
def test_a_change_is_noted_under_the_action_that_ran_and_a_person_decides(name, args, action):
    made = _made((name, args, WORKED))
    assert made == [{"action": action, "success": True}]
    assert why_a_person_decides(made, 0) == ALREADY_DID.format(calls=action)


@pytest.mark.parametrize("name, args, result", [
    ("platform_list_tasks", {}, WORKED),
    ("memory", {"command": "view"}, WORKED),
    ("GMAIL_FETCH_EMAILS", {}, WORKED),
    ("SLACK_SEND_MESSAGE", {}, {"success": False}),
])
def test_a_run_that_only_read_or_whose_change_failed_comes_back_by_itself(name, args, result):
    assert why_a_person_decides(_made((name, args, result)), 0) is None


@pytest.mark.parametrize("result", [RuntimeError("the connection dropped"), {"success": False, OUTCOME_UNKNOWN: True},
                                    {"answer": "sent?"}])
def test_a_change_nobody_can_tell_the_outcome_of_is_a_persons(result):
    assert "SLACK_SEND_MESSAGE" in why_a_person_decides(_made(("SLACK_SEND_MESSAGE", {}, result)), 0)


def test_nothing_recorded_is_not_nothing_done():
    assert why_a_person_decides(None, 0) == CANNOT_TELL
    assert why_a_person_decides([], 0) is None


def test_the_second_stop_is_a_persons_whatever_it_did():
    record = one_more_stop({"run_id": "r"})
    assert record == {"run_id": "r", "limit_stops": 1} and stops_of(None) == 0
    assert why_a_person_decides([], stops_of(record)) == STOPPED_BEFORE


def test_a_run_inside_another_tells_the_outer_one_what_it_did():
    with noting_calls() as outer:
        with noting_calls() as inner:
            inner.append({"action": "SLACK_SEND_MESSAGE", "success": True})
        assert outer == inner
