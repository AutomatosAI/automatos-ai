"""PRD-289 §5.3, §5.11: a schedule is set from a room's live turn, and the room's later run never waits for a person.

* ``platform_schedule_task`` and ``platform_cancel_scheduled_task``, ``platform_create_watch`` and
  ``platform_cancel_watch`` are allowed in a room's live turn and refused in its later run, with their own
  sentence; outside a room they run as before.
* In a later run no call carries a person key it was handed: no person drives it.
* In a later run, a call that would wait on a card or a question is refused with one sentence, and no grant is
  made: the card's two entries (``attach_ask_grant``, ``issue_tool_grant``) refuse; a yes given in the live turn
  is keyed apart, so it is never consumed by a later run; an owner-only call and an app send ask there
  (``asks_its_person``) and are refused by the same entries.
* The policy gate's ask is a refusal in a later run, and its admin gate judges the room's asker.

No database: the seams are called directly, and what would write a grant is recorded. Not run locally: CI is
the first run.
"""
from __future__ import annotations

import asyncio

import pytest

from core.security.room_turn import NO_ONE_TO_ASK, RoomTurn, in_a_later_room_run, room_turn
from modules.tools.discovery import owner_only
from modules.tools.discovery.room_reads import (NOT_FROM_A_LATER_RUN, PERSON_PARAMS, ROOM_CLASSES,
                                                STARTED_FROM_A_LIVE_TURN, kept_to_the_room, read_as_the_room,
                                                room_refusal)
from modules.tools.execution import tool_grants

ROOM_ID = "5d1c2f9e-0000-4000-8000-000000000289"
LIVE = RoomTurn(room_id=ROOM_ID, workspace_id="ws-1", asker_id=9, agent_id=42)
LATER = RoomTurn(room_id=ROOM_ID, workspace_id="ws-1", asker_id=9, agent_id=42, later=True)
SCHEDULE, CANCEL = "platform_schedule_task", "platform_cancel_scheduled_task"
ASK = {"success": False, "requires_confirmation": True, "action": "platform_invite_member", "message": "asks"}


def _passed_on(action, params, mark=None):
    """``action`` through the room's wrapper: what it answers, and the calls that reached the executor."""
    reached = []

    async def execute(self, name, given, caller_context=None):
        reached.append(name)
        return {"success": True}

    with room_turn(mark):
        answer = asyncio.run(kept_to_the_room(execute)(None, action, params, None))
    return answer, reached


# ── the class ─────────────────────────────────────────────────────────────────

def test_setting_and_cancelling_a_schedule_or_a_watch_are_their_own_class():
    assert STARTED_FROM_A_LIVE_TURN == {SCHEDULE, CANCEL, "platform_create_watch", "platform_cancel_watch",
                                        "platform_ask_agent", "platform_reply_to_ask"}
    assert ROOM_CLASSES["allowed in the live turn, refused in a later run"] == STARTED_FROM_A_LIVE_TURN


def test_a_schedule_is_set_from_a_rooms_live_turn():
    assert _passed_on(SCHEDULE, {"task_type": "one_shot"}, LIVE) == ({"success": True}, [SCHEDULE])


@pytest.mark.parametrize("action", sorted(STARTED_FROM_A_LIVE_TURN))
def test_a_later_run_sets_and_cancels_nothing_and_says_so(action):
    answer, reached = _passed_on(action, {"task_id": 1}, LATER)

    assert (answer["success"], answer["error"], reached) == (False, NOT_FROM_A_LATER_RUN, [])
    with room_turn(LATER):
        assert room_refusal(action, {"task_id": 1})["error"] == NOT_FROM_A_LATER_RUN
    with room_turn(LIVE):
        assert room_refusal(action, {"task_id": 1}) is None


@pytest.mark.parametrize("action", sorted(STARTED_FROM_A_LIVE_TURN))
def test_outside_a_room_scheduling_runs_as_before(action):
    assert _passed_on(action, {"task_id": 1}) == ({"success": True}, [action])


def test_only_a_later_marks_run_is_a_later_run():
    with room_turn(LATER):
        assert in_a_later_room_run()
    with room_turn(LIVE):
        assert not in_a_later_room_run()
    assert not in_a_later_room_run()


# ── no person rides a later run ───────────────────────────────────────────────

def test_a_later_run_carries_no_person_key_on_any_call():
    params = {"name": "Launch", **{key: 9 for key in PERSON_PARAMS}}

    with room_turn(LATER):
        later = read_as_the_room("platform_list_agents", dict(params))
    with room_turn(LIVE):
        live = read_as_the_room("platform_list_agents", dict(params))

    assert later == {"name": "Launch"}
    assert live == params


# ── no card is raised in a later run ──────────────────────────────────────────

@pytest.fixture
def grants(monkeypatch):
    """Every grant ``issue_tool_grant`` would write, recorded instead."""
    import core.services.approval_grants as approval_grants

    made = []

    def _create(db, **fields):
        made.append(fields)
        return type("Grant", (), {"id": len(made), "status": "pending"})()

    monkeypatch.setattr(approval_grants, "create_grant", _create)
    return made


def test_a_later_run_issues_no_grant(grants):
    with room_turn(LATER):
        grant = tool_grants.issue_tool_grant(None, "ws-1", action="platform_invite_member", params={"email": "a@b"},
                                             permission_level="write", caller_context={})

    assert grant is None and grants == []


def test_a_later_runs_card_is_a_refusal_and_parks_nothing(monkeypatch):
    issued = []
    monkeypatch.setattr(tool_grants, "issue_tool_grant", lambda *a, **kw: issued.append(kw))

    with room_turn(LATER):
        later = tool_grants.attach_ask_grant(None, "ws-1", action="platform_invite_member", params={}, ask=dict(ASK))
    with room_turn(LIVE):
        live = tool_grants.attach_ask_grant(None, "ws-1", action="platform_invite_member", params={}, ask=dict(ASK))

    assert later["success"] is False and later["error"] == NO_ONE_TO_ASK
    assert later["action"] == "platform_invite_member" and "requires_confirmation" not in later
    assert live["requires_confirmation"] is True
    assert len(issued) == 1  # the live turn's card only


def test_a_yes_given_in_the_live_turn_is_keyed_apart_from_a_later_run():
    with room_turn(LIVE):
        live = tool_grants.asked_in_a_room()
    with room_turn(LATER):
        later = tool_grants.asked_in_a_room()

    assert live == [f"room:{ROOM_ID}", "asker:9"]
    assert later == [*live, "later"]
    assert tool_grants.asked_in_a_room() == []


def test_an_owner_only_call_and_an_app_send_ask_in_a_later_run_and_nowhere_new():
    with room_turn(LATER):
        assert owner_only.asks_its_person({})
    with room_turn(LIVE):
        assert not owner_only.asks_its_person({})
        assert owner_only.asks_its_person({"driving_user_id": 9})
    assert not owner_only.asks_its_person({})


# ── the policy gate ───────────────────────────────────────────────────────────

@pytest.fixture
def gate(monkeypatch):
    """A Balanced workspace whose policy asks before an app send, and whose asker is not an admin."""
    import core.security.driving_user as driving_user
    from modules.policy import gate as gate_mod
    from modules.policy import policy_document as pd
    from modules.policy.budget import BudgetDecision
    from modules.policy.gate import PolicyGate

    class _Admin:
        permission_level, admin_only, super_admin_only, requires_confirmation = "write", True, False, False

    g = PolicyGate(db="fake-db")
    monkeypatch.setattr(g, "_lookup_action", lambda name: _Admin() if name == "platform_prd289_admin" else None)
    monkeypatch.setattr(g, "_full_autonomy", lambda ws: False)
    monkeypatch.setattr(gate_mod._policy_doc, "load_policy_document",
                        lambda db, ws: pd.PolicyDocument(pd.BALANCED, False, {}))
    monkeypatch.setattr(gate_mod._budget, "check_budget", lambda db, ws, **kw: BudgetDecision(True, "test budget"))
    seen = []

    def _is_admin(db, ws, ctx):
        seen.append((ctx or {}).get("driving_user_id"))
        return False

    monkeypatch.setattr(driving_user, "driver_is_workspace_admin", _is_admin)
    g.admins_seen = seen
    return g


def _check(gate, name, mark, *, is_composio=None, ctx=None):
    from modules.policy.gate import ToolCall

    call = ToolCall(tool_name=name, parameters={}, workspace_id="ws-1", caller_context=ctx or {},
                    is_composio=is_composio)
    with room_turn(mark):
        return gate.check(call)


def test_an_app_send_the_gate_would_ask_about_is_refused_in_a_later_run(gate):
    from modules.policy.gate import NO_ONE_TO_ASK_CODE
    from modules.policy.types import Decision

    live = _check(gate, "GMAIL_SEND_EMAIL", LIVE, is_composio=True, ctx={"driving_user_id": 9})
    later = _check(gate, "GMAIL_SEND_EMAIL", LATER, is_composio=True)
    outside = _check(gate, "GMAIL_SEND_EMAIL", None, is_composio=True)

    assert live.decision is Decision.ASK
    assert later.decision is Decision.DENY and later.error.code == NO_ONE_TO_ASK_CODE
    assert later.error.message_for_model == NO_ONE_TO_ASK
    assert outside.decision is Decision.ASK


def test_the_admin_gate_judges_the_person_a_later_run_is_for(gate):
    from modules.policy.types import Decision

    later = _check(gate, "platform_prd289_admin", LATER)

    assert later.decision is Decision.DENY and later.error.code == "admin_required"
    assert gate.admins_seen == [LATER.asker_id]
