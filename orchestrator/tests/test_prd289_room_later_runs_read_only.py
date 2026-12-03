"""PRD-289 §5.11: a room's later run reads and reports, and does nothing else.

It may read what the room may read and post its one reply into the room. It writes nothing, starts nothing, and
has nobody's admin authority:

* every admin, owner and super-admin judgement answers no under a later mark, before any fallback: with the
  workspace's ``agents_inherit_admin`` policy on and with the full-autonomy dial on, and for an asker who is the
  workspace's owner;
* a platform action runs only when it is on the later run's list of reads (``READ_IN_A_LATER_RUN``), by its name:
  each member a read by its registry and callable in a room. A registry read not on it (a fetch, a web search, a
  wait, a package search) or added later is refused with one sentence, every write too, and no app action runs;
* a Watch's escalation raises no card and changes nothing;
* the room's re-check is read again just before the run's post: when it fails, nothing is posted and the task is
  paused with the reason.

The live turn is unchanged. Real Postgres where a run or the platform executor is exercised; the seams alone
otherwise. Not run locally: CI is the first run.
"""
from __future__ import annotations

import asyncio
import uuid
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import pytest
from sqlalchemy import text

from core.security.room_turn import RoomTurn, current_room_turn, room_turn
from modules.tools.discovery.room_reads import (ALLOWED_IN_A_ROOM, LATER_READS_ONLY, NARROWED_IN_A_ROOM,
                                                READ_IN_A_LATER_RUN, kept_to_the_room, read_by_its_registry,
                                                room_refusal)
from tests.helpers_prd289_rooms import db_session, rooms_on, settle, world  # noqa: F401
from tests.helpers_prd289_schedules import a_row, quiet, tasks, the_row  # noqa: F401

FIXTURES = (db_session, rooms_on, world, tasks, quiet)
ROOM_ID = "5d1c2f9e-0000-4000-8000-000000000290"
LIVE = RoomTurn(room_id=ROOM_ID, workspace_id="ws-1", asker_id=9, agent_id=42)
LATER = RoomTurn(room_id=ROOM_ID, workspace_id="ws-1", asker_id=9, agent_id=42, later=True)
ADMIN_PROBE = "platform_prd289_later_admin_probe"
ADDED_LATER = "platform_prd289_later_added_read"
WRITE = "platform_send_notification"
SAID = "Checklist: 3 of 5 done."


def _registry():
    from modules.tools.discovery import get_action_registry

    live = get_action_registry()
    live.get_all()
    return live


# ── nobody's admin authority ──────────────────────────────────────────────────

@pytest.fixture
def everyone_is_an_admin(monkeypatch):
    """Every admin judgement would say yes: the driver is an owner, and the judgements are recorded."""
    import core.security.driving_user as driving_user

    seen = []

    def _yes(db, ws, ctx):
        seen.append((ctx or {}).get("driving_user_id"))
        return True

    monkeypatch.setattr(driving_user, "driver_is_workspace_admin", _yes)
    return seen


def test_the_asker_is_no_admin_in_a_later_run(everyone_is_an_admin):
    from modules.tools.discovery.room_reads import asker_is_an_admin

    with room_turn(LATER):
        later = asker_is_an_admin(None, "ws-1", {"system_role": "super_admin"})
    with room_turn(LIVE):
        live = asker_is_an_admin(None, "ws-1", {})

    assert (later, live) == (False, True)
    assert everyone_is_an_admin == [LIVE.asker_id]


def test_no_one_is_a_super_admin_in_a_later_run():
    from modules.tools.discovery.super_admin_caller import caller_is_super_admin

    with room_turn(LATER):
        later = caller_is_super_admin({"system_role": "super_admin"})
    with room_turn(LIVE):
        live = caller_is_super_admin({"system_role": "super_admin"})

    assert (later, live) == (False, True)


@pytest.mark.parametrize("ctx", [None, {}, {"driving_user_id": 9, "system_role": "super_admin"}],
                         ids=["no context", "an empty context", "an owner's context"])
def test_the_executors_admin_predicate_says_no_in_a_later_run_with_the_dial_and_the_policy_on(
        everyone_is_an_admin, ctx):
    from modules.tools.discovery.platform_executor import PlatformActionExecutor

    executor = PlatformActionExecutor(None, "ws-1")
    executor._agent_inherits_admin = lambda: True
    executor._workspace_has_admin_owner = lambda: True

    with room_turn(LATER):
        assert executor._caller_is_admin(ctx, True) is False
        listed = executor._listed_for_the_caller("platform_list_tools", {"_caller_is_admin": True}, ctx, True)

    assert (listed["_caller_is_admin"], listed["_caller_is_super_admin"]) == (False, False)
    assert everyone_is_an_admin == []


@pytest.fixture
def open_gate(monkeypatch, everyone_is_an_admin):
    """A policy gate on a workspace whose policy lets agents inherit admin, dialled to full autonomy, with an
    admin owner: every fallback would admit the call."""
    from modules.policy import gate as gate_mod
    from modules.policy import policy_document as pd
    from modules.policy.budget import BudgetDecision
    from modules.policy.gate import PolicyGate

    class _Admin:
        permission_level, admin_only, super_admin_only, requires_confirmation = "read", True, False, False

    class _SuperAdmin(_Admin):
        admin_only, super_admin_only = False, True

    probes = {"platform_prd289_admin": _Admin(), "platform_prd289_super_admin": _SuperAdmin()}
    g = PolicyGate(db="fake-db")
    monkeypatch.setattr(g, "_lookup_action", probes.get)
    monkeypatch.setattr(g, "_full_autonomy", lambda ws: True)
    monkeypatch.setattr(g, "_workspace_has_admin_owner", lambda ws: True)
    monkeypatch.setattr(gate_mod._policy_doc, "load_policy_document",
                        lambda db, ws: pd.PolicyDocument(pd.BALANCED, True, {}))
    monkeypatch.setattr(gate_mod._budget, "check_budget", lambda db, ws, **kw: BudgetDecision(True, "test budget"))
    g.admins_seen = everyone_is_an_admin
    return g


def _checked(gate, name, mark, ctx):
    from modules.policy.gate import ToolCall

    with room_turn(mark):
        return gate.check(ToolCall(tool_name=name, parameters={}, workspace_id="ws-1", caller_context=ctx))


@pytest.mark.parametrize("ctx", [None, {"driving_user_id": 9, "system_role": "super_admin"}],
                         ids=["no context: the inherit-admin fallback", "an owner's context"])
def test_the_gates_admin_judgement_is_no_in_a_later_run_before_any_fallback(open_gate, ctx):
    from modules.policy.types import Decision

    later = _checked(open_gate, "platform_prd289_admin", LATER, ctx)

    assert later.decision is Decision.DENY and later.error.code == "admin_required"
    assert open_gate.admins_seen == []
    live = _checked(open_gate, "platform_prd289_admin", LIVE, {"driving_user_id": 9})
    assert live.decision is not Decision.DENY


def test_the_gates_super_admin_judgement_is_no_in_a_later_run(open_gate):
    from modules.policy.types import Decision

    owner = {"driving_user_id": 9, "system_role": "super_admin"}
    later = _checked(open_gate, "platform_prd289_super_admin", LATER, owner)
    live = _checked(open_gate, "platform_prd289_super_admin", LIVE, owner)

    assert later.decision is Decision.DENY and later.error.code == "super_admin_required"
    assert live.decision is not Decision.DENY


@pytest.fixture
def admin_probe(monkeypatch):
    """An admin-only read allowed in a room and listed for a later run, with a recorded handler: the admin gate,
    not the list, is what answers it there."""
    from modules.tools.discovery import room_reads
    from modules.tools.discovery.action_registry import ActionDefinition

    live = _registry()
    monkeypatch.setitem(live._actions, ADMIN_PROBE, ActionDefinition(
        name=ADMIN_PROBE, description="PRD-289 probe", category="t", permission_level="read",
        parameters={"type": "object", "properties": {}, "required": []}, admin_only=True))
    monkeypatch.setattr(room_reads, "ALLOWED_IN_A_ROOM", room_reads.ALLOWED_IN_A_ROOM | {ADMIN_PROBE})
    monkeypatch.setattr(room_reads, "READ_IN_A_LATER_RUN", room_reads.READ_IN_A_LATER_RUN | {ADMIN_PROBE})
    return AsyncMock(return_value={"success": True})


def _run_as(world, mark, handler):
    from modules.tools.discovery.platform_executor import PlatformActionExecutor

    executor = PlatformActionExecutor(world.db, world.home)
    executor._full_autonomy = lambda: True
    executor._agent_inherits_admin = lambda: True
    executor._handlers[ADMIN_PROBE] = handler
    with room_turn(mark):
        return asyncio.run(executor.execute(ADMIN_PROBE, {}, {"driving_user_id": mark.asker_id}))


def test_the_admin_gate_refuses_the_workspace_owners_later_run(world, admin_probe):
    """The owner may run an admin-only read in the room's live turn; their later run may not, with the dial and
    the inherit-admin policy on."""
    def mark(later):
        return RoomTurn(room_id=str(world.room.id), workspace_id=str(world.home), asker_id=world.boss.pk,
                        agent_id=world.scout, later=later)

    later = _run_as(world, mark(True), admin_probe)

    assert later["success"] is False and later.get("permission_denied") is True
    admin_probe.assert_not_called()
    assert _run_as(world, mark(False), admin_probe) == {"success": True}


# ── no writes ─────────────────────────────────────────────────────────────────

def test_every_action_a_later_run_may_call_is_a_read_by_its_registry():
    registry = _registry()
    with room_turn(LATER):
        allowed = sorted(action.name for action in registry.get_all() if room_refusal(action.name, {}) is None)

    assert allowed, "a later run may still read"
    assert [name for name in allowed if registry.get(name).permission_level != "read"] == []


@pytest.mark.parametrize("name", [WRITE, "platform_upload_document", "platform_delete_document",
                                  "platform_invite_member", "platform_field_query"])
def test_a_write_allowed_in_the_live_turn_is_refused_in_a_later_run_by_its_name(name):
    reached = []

    async def execute(self, action, given, caller_context=None):
        reached.append(action)
        return {"success": True}

    assert _registry().get(name).permission_level != "read"
    with room_turn(LATER):
        later = asyncio.run(kept_to_the_room(execute)(None, name, {}, None))
    with room_turn(LIVE):
        live = room_refusal(name, {})

    assert (later["success"], later["error"], reached) == (False, LATER_READS_ONLY, [])
    assert live is None


def _through_the_room(name, mark):
    """``name`` called through the room's wrapper under ``mark``: its answer, and the actions that reached the
    executor."""
    reached = []

    async def execute(self, action, given, caller_context=None):
        reached.append(action)
        return {"success": True}

    with room_turn(mark):
        answer = asyncio.run(kept_to_the_room(execute)(None, name, {}, None))
    return answer, reached


def test_every_read_a_later_run_makes_is_a_registry_read_a_room_may_call():
    _registry()
    listed = sorted(READ_IN_A_LATER_RUN)

    assert listed, "a later run may still read"
    assert [name for name in listed if not read_by_its_registry(name)] == []
    assert [name for name in listed if name not in ALLOWED_IN_A_ROOM | NARROWED_IN_A_ROOM] == []


@pytest.mark.parametrize("name", ["platform_web_fetch", "platform_web_search", "platform_wait_for_task",
                                  "platform_search_packages"])
def test_a_registry_read_not_listed_is_refused_in_a_later_run_and_called_in_the_live_turn(name):
    """A fetch or a search sends words the model chose to an outside service, with nobody watching; a later run
    waits for no one. Each is a read by its registry, allowed in the room's live turn, and refused, before anything
    runs, in a later run, because it is not on the list."""
    _registry()
    assert read_by_its_registry(name) and name in ALLOWED_IN_A_ROOM
    assert name not in READ_IN_A_LATER_RUN

    later, reached_later = _through_the_room(name, LATER)
    live, reached_live = _through_the_room(name, LIVE)

    assert (later["success"], later["error"], reached_later) == (False, LATER_READS_ONLY, [])
    assert live == {"success": True} and reached_live == [name]


def test_a_listed_read_runs_in_a_later_run():
    assert "platform_list_agents" in READ_IN_A_LATER_RUN

    assert _through_the_room("platform_list_agents", LATER) == ({"success": True}, ["platform_list_agents"])


def test_a_read_added_later_is_refused_in_a_later_run_until_it_is_listed(monkeypatch):
    """A new action its registry marks a read and a room may call is still refused in a later run: the list names
    what a later run reads, and nothing else is read there."""
    from modules.tools.discovery import room_reads
    from modules.tools.discovery.action_registry import ActionDefinition

    monkeypatch.setitem(_registry()._actions, ADDED_LATER, ActionDefinition(
        name=ADDED_LATER, description="PRD-289 probe", category="t", permission_level="read",
        parameters={"type": "object", "properties": {}, "required": []}))
    monkeypatch.setattr(room_reads, "ALLOWED_IN_A_ROOM", room_reads.ALLOWED_IN_A_ROOM | {ADDED_LATER})
    assert read_by_its_registry(ADDED_LATER)

    later, reached = _through_the_room(ADDED_LATER, LATER)

    assert (later["success"], later["error"], reached) == (False, LATER_READS_ONLY, [])
    assert _through_the_room(ADDED_LATER, LIVE) == ({"success": True}, [ADDED_LATER])


def test_an_action_the_registry_cannot_name_is_not_a_read(monkeypatch):
    import modules.tools.discovery as discovery

    def _broken():
        raise RuntimeError("registry down")

    assert read_by_its_registry("platform_prd289_unknown") is False
    monkeypatch.setattr(discovery, "get_action_registry", _broken)
    assert read_by_its_registry("platform_list_agents") is False


def test_no_app_action_runs_in_a_later_run():
    from core.composio.room_files import no_workspace_files_in_a_room

    execute = AsyncMock(return_value={"success": True})
    wrapped = no_workspace_files_in_a_room(execute)

    with room_turn(LATER):
        later = asyncio.run(wrapped(None, action="GMAIL_FETCH_EMAILS", params={"max_results": 1}))
    execute.assert_not_called()
    with room_turn(LIVE):
        live = asyncio.run(wrapped(None, action="GMAIL_FETCH_EMAILS", params={"max_results": 1}))

    assert (later["success"], later["error"]) == (False, LATER_READS_ONLY)
    assert live == {"success": True}


# ── no escalation ─────────────────────────────────────────────────────────────

@pytest.fixture
def escalation(monkeypatch):
    """What an escalation would write or send, recorded."""
    import services.escalation_service as escalation_service
    import services.watch_notifications as watch_notifications
    from services.watch_service import WatchService

    done = NS(cards=[], events=[], sent=AsyncMock(return_value=True))
    monkeypatch.setattr(escalation_service, "escalate_watch", lambda db, ws, watch, reason: done.cards.append(reason))
    monkeypatch.setattr(WatchService, "ingest", staticmethod(lambda db, watch, **kw: done.events.append(kw)))
    monkeypatch.setattr(WatchService, "transition", staticmethod(lambda db, watch, status, **kw: None))
    monkeypatch.setattr(watch_notifications, "dispatch_watch_notification", done.sent)
    return done


def _a_watch():
    return NS(id=7, workspace_id="ws-1", target_type="board_task", target_id="12", actions_taken=0,
              status="escalated", title="Ticket 12")


def test_a_later_run_escalates_nothing(escalation):
    from services.watch_actions import escalate_watch_now

    with room_turn(LATER):
        asyncio.run(escalate_watch_now(None, _a_watch(), reason="stuck"))

    assert (escalation.cards, escalation.events) == ([], [])
    escalation.sent.assert_not_called()


def test_a_watch_that_is_no_rooms_still_escalates(escalation):
    from services.watch_actions import escalate_watch_now

    asyncio.run(escalate_watch_now(None, _a_watch(), reason="stuck"))

    assert escalation.cards == ["stuck"] and len(escalation.events) == 1
    escalation.sent.assert_awaited_once()


# ── the re-check before the post ──────────────────────────────────────────────

@pytest.fixture
def leaves_mid_run(monkeypatch):
    """The agent's run, during which the person the task was set for leaves the room; events recorded."""
    import modules.agents.factory.agent_factory as factory_mod
    import services.board_events as board_events
    from services.rooms import members

    runs = []

    class _Factory:
        def __init__(self, db_session=None):
            self.db = db_session

        async def execute_with_prompt(self, **kwargs):
            turn = current_room_turn()
            runs.append(turn)
            members.mark_left(self.db, uuid.UUID(turn.room_id), user_id=turn.asker_id)
            return {"response": SAID}

    monkeypatch.setattr(factory_mod, "AgentFactory", _Factory)
    monkeypatch.setattr(board_events, "notify_room_event", lambda db, **kw: None)
    return runs


def test_a_room_task_whose_person_left_during_the_run_posts_nothing_and_is_paused(tasks, quiet, leaves_mid_run):
    from services.rooms.later_runs import ASKER_LEFT
    from services.rooms.schedules import PAUSED_ERROR
    from services.scheduled_task_service import ScheduledTaskService

    world = tasks
    task_id = a_row(world, origin=world.room.id, payload={"origin_room": {"asker_id": world.ed.pk}})
    settle(world.db)

    asyncio.run(ScheduledTaskService._deliver(world.db, the_row(world, task_id), task_id))

    assert len(leaves_mid_run) == 1
    row = the_row(world, task_id)
    assert (row.status, row.last_error) == ("paused", PAUSED_ERROR.format(reason=ASKER_LEFT))
    posts = world.db.execute(text("SELECT count(*) FROM messages WHERE chat_id = :c"), {"c": world.room.id})
    assert posts.scalar_one() == 0
