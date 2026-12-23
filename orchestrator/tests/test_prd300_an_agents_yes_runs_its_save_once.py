"""PRD-300 §5.9 (23 Dec 2026): a person's yes on an agent's dashboard save runs that save once.

The gate consults the card a person approved for exactly this call. For an agent's save, change of title or
audience, restore and small change, that yes is single-use (``tool_grants.consume_tool_grant(single_use=True)``,
which claims it on its run): the same save again raises a new card, so each run has a person's yes and that person
is counted among the people answerable for it. A person's own call keeps its card's window as before.

No database, model or network: the store of yeses is stood in for, keeping a single-use one for one run.
"""
from __future__ import annotations

import uuid
from types import SimpleNamespace

import pytest

from modules.tools.discovery import confirmation_gate as gate
from modules.tools.discovery import dashboard_standing as standing
from modules.tools.discovery.platform_executor import Cleared
from modules.tools.discovery.record_tool_agent import CALLING_AGENT_KEY
from modules.tools.execution import key_asks, tool_grants

WS = uuid.uuid4()
SAVES = sorted(standing.LIVE_ON_THE_CALL | {standing.CHANGE})
ON_A_TICKET = {"board_task_id": 9, CALLING_AGENT_KEY: 41}
A_PERSONS_CALL = {"conversation_id": "c", "user_id": "user_1"}
CARD = {"success": False, "requires_confirmation": True}


@pytest.fixture
def one_yes(monkeypatch):
    """One approved card for the call; a single-use one is claimed by its first run. Answers the ``single_use``
    each consult asked with."""
    kept, asked = [SimpleNamespace(id=5)], []

    def consume(db, workspace_id, *, action, params, permission_level=None, single_use=False):
        asked.append(single_use)
        if not kept:
            return None
        return kept.pop() if single_use else kept[0]

    monkeypatch.setattr(tool_grants, "consume_tool_grant", consume)
    monkeypatch.setattr(key_asks, "opens_on_this_call", lambda *args: True)
    monkeypatch.setattr(gate, "asks_its_person", lambda context: False)
    monkeypatch.setattr(gate, "_the_cards_ask", lambda call, action_def, card_subject: CARD)
    return asked


def _at_the_gate(action, context):
    action_def = SimpleNamespace(name=action, requires_confirmation=True, permission_level=None, description="")
    call = gate._Call(None, WS, action, {"dashboard_id": "d-1", "title": "Orders"}, context)
    return gate._the_gate(call, Cleared(action_def, False, None, False), "")


@pytest.mark.parametrize("action", SAVES)
def test_the_same_save_by_an_agent_again_raises_a_new_card(one_yes, action):
    first = _at_the_gate(action, ON_A_TICKET)
    again = _at_the_gate(action, ON_A_TICKET)

    assert first.approved_via_grant_id == 5
    assert again == CARD
    assert one_yes == [True, True]


def test_a_persons_card_keeps_its_window(one_yes):
    first = _at_the_gate(standing.SAVE, A_PERSONS_CALL)
    again = _at_the_gate(standing.SAVE, A_PERSONS_CALL)

    assert (first.approved_via_grant_id, again.approved_via_grant_id) == (5, 5)
    assert one_yes == [False, False]
