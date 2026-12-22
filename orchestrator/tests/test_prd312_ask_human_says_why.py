"""PRD-312 US-312-03: ``platform_ask_human`` parks a ticket's question and nothing else.

* The action offers the one subject that can be parked, and says to ask directly in chat or a Room.
* Every refusal says no question was filed: ``parked`` False, and the person's own words in ``owner_reason``, while
  ``error`` stays the model's.
"""
from __future__ import annotations

import asyncio
from uuid import UUID

import pytest

from core.models.core import BoardTask
from modules.tools.discovery.action_registry import get_action_registry
from modules.tools.discovery.ask_ticket_numbers import NOT_ON_THE_BOARD
from modules.tools.discovery.handlers_asks import (
    NO_QUESTION, NO_TICKET_NAMED, ONLY_ON_A_TICKET, TICKET_FINISHED, ask_human,
)
from modules.tools.execution.owner_reasons import OWNER_REASON, SENT_WRONG

WS = UUID("00000000-0000-0000-0000-000000000312")


def _ask(db, ws, **params):
    return asyncio.run(ask_human(db, ws, params))


def _is_refusal(answer, reason: str) -> None:
    assert answer["success"] is False and answer["parked"] is False, answer
    assert answer[OWNER_REASON] == reason and answer["error"] and answer["error"] != reason


def test_the_action_offers_only_a_ticket_and_says_to_ask_in_the_reply():
    action = get_action_registry().get("platform_ask_human")
    assert action.parameters["properties"]["subject_type"]["enum"] == ["board_task"]
    assert "ask the person directly in your reply" in action.description


@pytest.mark.parametrize("params, reason", [
    ({"subject_type": "incident", "subject_id": "1", "question": "Which?"}, SENT_WRONG),
    ({"subject_type": "board_task", "question": "Which?"}, NO_TICKET_NAMED),
    ({"subject_type": "playbook_run", "subject_id": "1"}, NO_QUESTION),
    ({"subject_type": "playbook_run", "subject_id": "1", "question": "Which?", "options": "a"}, SENT_WRONG),
    ({"subject_type": "playbook_run", "subject_id": "1", "question": "Which?"}, ONLY_ON_A_TICKET),
    ({"subject_type": "tool_call", "subject_id": "1", "question": "Which?"}, ONLY_ON_A_TICKET),
])
def test_a_call_that_is_no_ticket_question_is_refused_in_the_persons_words(params, reason):
    _is_refusal(_ask(None, WS, **params), reason)


def test_a_ticket_that_is_missing_or_finished_says_so(db_session, seed_workspace):
    ws = UUID(seed_workspace())
    done = BoardTask(workspace_id=ws, title="Ship it", status="done", description="Done.", workspace_seq=77)
    db_session.add(done)
    db_session.flush()

    asked = {"subject_type": "board_task", "question": "Which box?"}
    _is_refusal(_ask(db_session, ws, subject_id="#9999999", **asked), NOT_ON_THE_BOARD)
    _is_refusal(_ask(db_session, ws, subject_id="#0077", **asked), TICKET_FINISHED)
