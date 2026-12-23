"""PRD-300 §5.9 (the owner's decision of 23 Dec 2026): an agent's dashboard save goes live only from a manager's chat.

* An owner's or admin's own instruction to Auto in a chat saves with no card (the instruction is the approval).
* The same save made by an agent, on a ticket a manager filed, a Playbook run a manager started, a Mission, a schedule,
  a session's task or an editor's ticket, waits for a person's yes on a card, whoever asked for the work and whatever
  the autonomy setting. So do its change of title or audience (showing a dashboard to the workspace included), its
  restore and its small change.
* A server key's save is still stored on its own call; an agent's reads and trials still follow who asked for the
  work (tests/test_prd300_agents_act_on_a_managers_work.py).

No database, model or network: who asked for the work is stood in for, and never decides a save.
"""
from __future__ import annotations

import uuid
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from core.security.surface import SERVER_KEY, turn_surface
from modules.tools.discovery import dashboard_standing as standing
from modules.tools.discovery.confirmation_gate import _the_gate_asks
from modules.tools.discovery.platform_executor import Cleared
from modules.tools.discovery.record_tool_agent import CALLING_AGENT_KEY

WS = uuid.uuid4()
AGENT = 41
KEY = "sdk:00000000-0000-4000-8000-000000000302"
SAVES = sorted(standing.LIVE_ON_THE_CALL | {standing.CHANGE})
NAMED = {CALLING_AGENT_KEY: AGENT}
WORK = {
    "a ticket a manager filed": {"board_task_id": 9},
    "an editor's ticket": {"board_task_id": 10},
    "a ticket a key filed": {"board_task_id": 11},
    "a session's task": {"session_task_id": 12},
    "a Playbook run a manager started": {"playbook_execution_id": "run-1"},
    "a Mission": {"field_context": {"run_id": "m-1", "field_id": "f"}},
    "a schedule": dict(standing.SCHEDULED_RUN),
}
A_MANAGERS_CHAT = {"conversation_id": "c", "user_id": "user_1", "driving_user_id": "1"}


@pytest.fixture(autouse=True)
def asked_by_a_manager(monkeypatch):
    """Every piece of work here was asked for by a manager: that no longer lets an agent's save skip its card."""
    monkeypatch.setattr(standing, "asked_by_a_manager", lambda db, ws, context: True)


def _cleared(action, *, full_autonomy=False, human_directed=False):
    action_def = SimpleNamespace(name=action, requires_confirmation=action != standing.CHANGE, permission_level=None)
    return Cleared(action_def, full_autonomy, None, human_directed)


@pytest.mark.parametrize("work", sorted(WORK))
@pytest.mark.parametrize("action", SAVES)
def test_an_agents_save_on_any_work_waits_for_a_card(work, action):
    context = {**WORK[work], **NAMED}

    assert standing.refused_before_a_card(MagicMock(), WS, action, context) is None
    assert standing.live_on_the_call(MagicMock(), WS, action, context) is False
    assert standing.an_agents_save_asks(action, context) is True
    for full_autonomy in (False, True):
        assert _the_gate_asks(_cleared(action, full_autonomy=full_autonomy), context) is True


@pytest.mark.parametrize("action", sorted(standing.LIVE_ON_THE_CALL))
def test_a_managers_own_instruction_in_a_chat_saves_with_no_card(action):
    assert standing.an_agents_save_asks(action, A_MANAGERS_CHAT) is False
    assert standing.live_on_the_call(MagicMock(), WS, action, A_MANAGERS_CHAT) is False
    assert _the_gate_asks(_cleared(action, human_directed=True), A_MANAGERS_CHAT) is False
    assert _the_gate_asks(_cleared(action), A_MANAGERS_CHAT) is True  # someone else's turn in the chat asks


@pytest.mark.parametrize("action", SAVES)
def test_a_keys_own_save_is_still_stored_on_its_call(action):
    with turn_surface(SERVER_KEY, ("dashboards:write",), key=KEY):
        assert standing.live_on_the_call(MagicMock(), WS, action, None) is True
        assert standing.an_agents_save_asks(action, None) is False


def test_the_other_dashboard_tools_are_not_saves():
    others = standing.MAKER_ACTIONS - set(SAVES)
    assert all(standing.an_agents_save_asks(action, {**WORK["a schedule"], **NAMED}) is False for action in others)
