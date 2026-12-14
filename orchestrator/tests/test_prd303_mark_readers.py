"""PRD-303 §5.5: every reader of the room turn's mark, with a turn a product's end user asked for.

The mark (``core.security.room_turn.RoomTurn``) names the end user by their consent record and names no person.
Each reader that assumed a person finds none and refuses, or answers no; none falls back to a default user, the
workspace's owner or admin authority:

* the mark itself: never a person and an end user both; ``nobodys_authority``; the turn runs for no person;
* every admin, owner and super-admin judgement says no before any fallback (the room predicate, the executor's,
  the policy gate's, the super-admin caller's), and the gate's ask is a refusal: nobody is there to say yes;
* a card is never parked (``tool_grants``), and a card's key names the end user, never a person;
* the turn runs reads only (D4): a write a person's live turn may make with no card (a ticket filed or changed, a
  notification), a tool outside the platform that is not known to only read, and an app action are each refused
  in words before anything runs; a read still runs;
* schedules, Watches, asks of another agent and tickets handed to an agent need a person: refused, in words;
* a built-in module tool reads as no one, and writes nothing;
* the room's field keeps no asker, a turn carrying app context keeps nothing, and no message is the asker's words;
* the chat service binds no viewer and no driving user;
* the turn's input names the end user by their display name and offers no ask tools.

No database and no model: the seams alone. Not run locally: CI is the first run.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace as NS

import pytest

from core.security.room_turn import (RoomTurn, asked_by_an_end_user, current_room_turn, nobodys_authority,
                                     room_turn, turn_person)

WS = "ws-1"
ROOM_ID = "5d1c2f9e-0000-4000-8000-000000000303"
RECORD = "7b0e3c1a-0000-4000-8000-000000000303"
END_USER = RoomTurn(room_id=ROOM_ID, workspace_id=WS, asker_id=None, agent_id=42, end_user_record_id=RECORD,
                    message_id="0d6f4a1e-0000-4000-8000-000000000303")
PERSON = RoomTurn(room_id=ROOM_ID, workspace_id=WS, asker_id=9, agent_id=42,
                  message_id="0d6f4a1e-0000-4000-8000-000000000303")
OWNER = {"driving_user_id": 9, "system_role": "super_admin"}


# ── the mark ──────────────────────────────────────────────────────────────────

def test_a_mark_names_a_person_or_an_end_user_never_both():
    with pytest.raises(ValueError):
        RoomTurn(room_id=ROOM_ID, workspace_id=WS, asker_id=9, agent_id=42, end_user_record_id=RECORD)


def test_an_end_users_turn_has_nobodys_authority_and_runs_for_no_person():
    with room_turn(END_USER):
        seen = (asked_by_an_end_user(), nobodys_authority(), turn_person(9), current_room_turn().later)
    with room_turn(PERSON):
        persons = (asked_by_an_end_user(), nobodys_authority(), turn_person(9))

    assert seen == (True, True, None, False)
    assert persons == (False, False, 9)
    assert turn_person(9) == 9 and nobodys_authority() is False


# ── nobody's admin authority ──────────────────────────────────────────────────

@pytest.fixture
def everyone_is_an_admin(monkeypatch):
    """Every admin judgement would say yes; the judgements made are recorded."""
    import core.security.driving_user as driving_user

    seen = []

    def _yes(db, ws, ctx):
        seen.append((ctx or {}).get("driving_user_id"))
        return True

    monkeypatch.setattr(driving_user, "driver_is_workspace_admin", _yes)
    return seen


def test_the_end_user_is_no_admin_and_holds_no_workspace_permission(everyone_is_an_admin):
    from modules.tools.discovery.room_reads import asker_has_workspace_permission, asker_is_an_admin

    with room_turn(END_USER):
        admin = asker_is_an_admin(None, WS, OWNER)
        permitted = asker_has_workspace_permission("fake-db", WS, "agents:execute", OWNER)
    with room_turn(PERSON):
        persons = asker_is_an_admin(None, WS, {})

    assert (admin, permitted, persons) == (False, False, True)
    assert everyone_is_an_admin == [PERSON.asker_id]


def test_no_one_is_a_super_admin_in_an_end_users_turn():
    from modules.tools.discovery.super_admin_caller import caller_is_super_admin

    with room_turn(END_USER):
        assert caller_is_super_admin(OWNER) is False
    with room_turn(PERSON):
        assert caller_is_super_admin(OWNER) is True


@pytest.mark.parametrize("ctx", [None, {}, OWNER], ids=["no context", "an empty context", "an owner's context"])
def test_the_executors_admin_predicate_says_no_with_the_dial_and_the_policy_on(everyone_is_an_admin, ctx):
    from modules.tools.discovery.platform_executor import PlatformActionExecutor

    executor = PlatformActionExecutor(None, WS)
    executor._agent_inherits_admin = lambda: True
    executor._workspace_has_admin_owner = lambda: True

    with room_turn(END_USER):
        assert executor._caller_is_admin(ctx, True) is False
        listed = executor._listed_for_the_caller("platform_list_tools", {"_caller_is_admin": True}, ctx, True)

    assert (listed["_caller_is_admin"], listed["_caller_is_super_admin"]) == (False, False)
    assert everyone_is_an_admin == []


@pytest.fixture
def open_gate(monkeypatch, everyone_is_an_admin):
    """A policy gate on a Balanced workspace whose policy lets agents inherit admin, dialled to full autonomy,
    with an admin owner: every fallback would admit the call."""
    from modules.policy import gate as gate_mod
    from modules.policy import policy_document as pd
    from modules.policy.budget import BudgetDecision
    from modules.policy.gate import PolicyGate

    class _Admin:
        permission_level, admin_only, super_admin_only, requires_confirmation = "read", True, False, False

    class _SuperAdmin(_Admin):
        admin_only, super_admin_only = False, True

    probes = {"platform_prd303_admin": _Admin(), "platform_prd303_super_admin": _SuperAdmin()}
    g = PolicyGate(db="fake-db")
    monkeypatch.setattr(g, "_lookup_action", probes.get)
    monkeypatch.setattr(g, "_full_autonomy", lambda ws: True)
    monkeypatch.setattr(g, "_workspace_has_admin_owner", lambda ws: True)
    monkeypatch.setattr(gate_mod._policy_doc, "load_policy_document",
                        lambda db, ws: pd.PolicyDocument(pd.BALANCED, True, {}))
    monkeypatch.setattr(gate_mod._budget, "check_budget", lambda db, ws, **kw: BudgetDecision(True, "test budget"))
    g.admins_seen = everyone_is_an_admin
    return g


@pytest.fixture
def asking_gate(monkeypatch):
    """A Balanced workspace whose policy asks before an app send (the PRD-289 schedules seam's gate)."""
    import core.security.driving_user as driving_user
    from modules.policy import gate as gate_mod
    from modules.policy import policy_document as pd
    from modules.policy.budget import BudgetDecision
    from modules.policy.gate import PolicyGate

    g = PolicyGate(db="fake-db")
    monkeypatch.setattr(g, "_lookup_action", lambda name: None)
    monkeypatch.setattr(g, "_full_autonomy", lambda ws: False)
    monkeypatch.setattr(gate_mod._policy_doc, "load_policy_document",
                        lambda db, ws: pd.PolicyDocument(pd.BALANCED, False, {}))
    monkeypatch.setattr(gate_mod._budget, "check_budget", lambda db, ws, **kw: BudgetDecision(True, "test budget"))
    monkeypatch.setattr(driving_user, "driver_is_workspace_admin", lambda db, ws, ctx: False)
    return g


def _checked(gate, name, mark, ctx, is_composio=None):
    from modules.policy.gate import ToolCall

    with room_turn(mark):
        return gate.check(ToolCall(tool_name=name, parameters={}, workspace_id=WS, caller_context=ctx,
                                   is_composio=is_composio))


@pytest.mark.parametrize("ctx", [None, OWNER], ids=["no context: the inherit-admin fallback", "an owner's context"])
def test_the_gates_admin_judgement_is_no_before_any_fallback(open_gate, ctx):
    from modules.policy.types import Decision

    refused = _checked(open_gate, "platform_prd303_admin", END_USER, ctx)

    assert refused.decision is Decision.DENY and refused.error.code == "admin_required"
    assert open_gate.admins_seen == []


def test_the_gates_super_admin_judgement_is_no(open_gate):
    from modules.policy.types import Decision

    refused = _checked(open_gate, "platform_prd303_super_admin", END_USER, OWNER)
    persons = _checked(open_gate, "platform_prd303_super_admin", PERSON, OWNER)

    assert refused.decision is Decision.DENY and refused.error.code == "super_admin_required"
    assert persons.decision is not Decision.DENY


def test_an_app_send_the_gate_would_ask_about_is_refused(asking_gate):
    from core.security.room_turn import NO_ONE_TO_ASK
    from modules.policy.gate import NO_ONE_TO_ASK_CODE
    from modules.policy.types import Decision

    persons = _checked(asking_gate, "GMAIL_SEND_EMAIL", PERSON, {"driving_user_id": 9}, is_composio=True)
    refused = _checked(asking_gate, "GMAIL_SEND_EMAIL", END_USER, None, is_composio=True)

    assert persons.decision is Decision.ASK
    assert refused.decision is Decision.DENY and refused.error.code == NO_ONE_TO_ASK_CODE
    assert refused.error.message_for_model == NO_ONE_TO_ASK


# ── no card is parked, and a card's key names no person ──────────────────────

def test_no_card_is_parked_and_the_cards_key_names_the_end_user():
    from modules.tools.execution.tool_grants import asked_in_a_room, no_one_to_ask

    with room_turn(END_USER):
        parked, key = no_one_to_ask(), asked_in_a_room()
    with room_turn(PERSON):
        persons = (no_one_to_ask(), asked_in_a_room())

    assert parked is True
    assert key == [f"room:{ROOM_ID}", f"asker:eu:{RECORD}"]
    assert persons == (False, [f"room:{ROOM_ID}", "asker:9"])


# ── an end user's turn runs reads only (D4: no message in a room causes an action in the workspace) ─────────────

def _through_the_room(name, mark, params):
    """``name`` called through the room's wrapper on the platform executor under ``mark``: its answer, and the
    actions that reached the executor."""
    from modules.tools.discovery.room_reads import kept_to_the_room

    reached = []

    async def execute(self, action, given, caller_context=None):
        reached.append(action)
        return {"success": True}

    with room_turn(mark):
        answer = asyncio.run(kept_to_the_room(execute)(None, name, params, None))
    return answer, reached


@pytest.mark.parametrize("name", ["platform_create_task", "platform_update_task", "platform_send_notification"])
def test_a_write_that_needs_no_approval_is_refused_in_an_end_users_turn_in_words_and_nothing_runs(name):
    """A ticket filed, or changed, or a notification sent: each a write a person's live turn in a room may make
    with no card, whatever the lean agent was granted. In an end user's turn it is refused before anything runs."""
    from modules.tools.discovery.room_reads import (ALLOWED_IN_A_ROOM, READ_IN_A_LATER_RUN, READS_ONLY_FOR_AN_END_USER,
                                                    room_refusal)

    assert name in ALLOWED_IN_A_ROOM and name not in READ_IN_A_LATER_RUN
    params = {"title": "Swap my Tuesday shift", "description": "From the app's group chat."}

    answer, reached = _through_the_room(name, END_USER, params)
    with room_turn(PERSON):
        persons = room_refusal(name, params)

    assert (answer["success"], answer["error"], reached) == (False, READS_ONLY_FOR_AN_END_USER, [])
    assert persons is None  # a person's live turn is unchanged


def test_a_read_still_runs_in_an_end_users_turn():
    assert _through_the_room("platform_list_agents", END_USER, {}) == ({"success": True}, ["platform_list_agents"])


def test_no_tool_outside_the_platform_and_no_app_action_runs_in_an_end_users_turn():
    from unittest.mock import AsyncMock

    from core.composio.room_files import no_workspace_files_in_a_room
    from modules.tools.discovery.later_run_tools import reads_only_in_a_later_run
    from modules.tools.discovery.room_reads import READS_ONLY_FOR_AN_END_USER

    reached = []

    async def execute_tool(self, tool_name, parameters, **kwargs):
        reached.append(tool_name)
        return {"success": True}

    app = AsyncMock(return_value={"success": True})
    with room_turn(END_USER):
        tool = asyncio.run(reads_only_in_a_later_run(execute_tool)(None, "create_pdf", {"title": "rota"}))
        narrowed = asyncio.run(reads_only_in_a_later_run(execute_tool)(None, "semantic_search", {"query": "rota"}))
        sent = asyncio.run(no_workspace_files_in_a_room(app)(None, action="GMAIL_SEND_EMAIL", params={"to": "x"}))

    assert tool == {"success": False, "error": READS_ONLY_FOR_AN_END_USER, "tool": "create_pdf"}
    assert narrowed == {"success": True} and reached == ["semantic_search"]
    assert (sent["success"], sent["error"]) == (False, READS_ONLY_FOR_AN_END_USER)
    app.assert_not_called()


# ── what needs a person is refused ────────────────────────────────────────────

@pytest.mark.parametrize("action", ["platform_schedule_task", "platform_create_watch", "platform_ask_agent",
                                    "platform_reply_to_ask"])
def test_work_that_runs_for_a_person_is_refused_in_words(action):
    from modules.tools.discovery.room_reads import NOT_FOR_AN_END_USER, allowed_in_a_room, room_refusal

    with room_turn(END_USER):
        allowed, refusal = allowed_in_a_room(action), room_refusal(action, {})
    with room_turn(PERSON):
        persons = allowed_in_a_room(action)

    assert (allowed, persons) == (False, True)
    assert refusal["success"] is False and refusal["error"] == NOT_FOR_AN_END_USER


def test_the_ask_tools_are_not_offered_and_find_no_room():
    from modules.tools.discovery.actions_room_asks import in_a_live_room_turn
    from modules.tools.discovery.room_ask_parts import here

    with room_turn(END_USER):
        offered = in_a_live_room_turn()
        found = here("fake-db", WS, {"_agent_id": 42})

    assert (offered, found) == (False, None)
    with room_turn(PERSON):
        assert in_a_live_room_turn() is True


def test_an_ask_chain_has_no_person_in_an_end_users_turn():
    from services.rooms.ask_replies import _same_person
    from services.rooms.ask_store import chain_of

    ask = NS(root_user_id=9)

    assert chain_of("fake-db", END_USER) is None
    assert _same_person(ask, END_USER) is False
    assert _same_person(ask, PERSON) is True


def test_a_schedule_and_a_watch_are_refused_with_no_asker():
    from modules.tools.discovery import room_schedules, room_watches

    with room_turn(END_USER):
        payload = room_schedules.room_schedule_payload()

    assert payload is None
    assert room_schedules.why_not_here("fake-db", WS, END_USER, {}) == room_schedules.NO_ASKER_HERE
    assert room_watches.why_not_watched("fake-db", WS, END_USER, {}) == room_watches.NO_ASKER_HERE


def test_a_ticket_handed_to_an_agent_is_refused_without_reading_anyones_permission(monkeypatch):
    from services.rooms import later_runs
    from services.rooms.ticket_handoff import (CANNOT_RUN_AGENTS, CREATE_ACTION, MISSING_CONFIRMATION,
                                               prepare_room_handoff_filing, room_ticket_asks)

    read = []
    monkeypatch.setattr(later_runs, "may_run_agents", lambda db, ws, user_id: read.append(user_id) or True)
    call = NS(action=CREATE_ACTION, params={"agent_id": 7}, db="fake-db", workspace_id=WS, caller_context=OWNER)

    with room_turn(END_USER):
        asked = room_ticket_asks(call, None)
        _planning, filed = prepare_room_handoff_filing("fake-db", WS, {"_room_handoff_grant_id": "g-1"}, 7, None)

    assert asked == {"success": False, "error": CANNOT_RUN_AGENTS, "permission_denied": True,
                     "required_permission": "agents:execute"}
    assert filed == MISSING_CONFIRMATION
    assert read == []


# ── a built-in module tool reads as no one ────────────────────────────────────

@pytest.mark.parametrize("permission, reads", [("read", True), ("write", False)])
def test_a_built_in_tool_reads_as_no_one_and_writes_nothing(permission, reads):
    from services.module_host.built_in.tools import NO_ASKER, _resolve_caller

    with room_turn(END_USER):
        user_id, super_admin, role, error = _resolve_caller("fake-db", WS, {}, NS(permission=permission))

    assert (user_id, super_admin, role) == (None, False, None)
    assert error == (None if reads else NO_ASKER)


def test_a_person_key_a_call_carries_is_dropped():
    from modules.tools.discovery.room_reads import read_as_the_room

    params = {"q": "night shift", "_driving_user_id": 9, "_driving_super_admin": True, "_user_id": 9}
    with room_turn(END_USER):
        cleaned = read_as_the_room("platform_search_documents", params)

    assert cleaned == {"q": "night shift"}


def test_no_message_is_the_end_users_words():
    from sqlalchemy import false

    from modules.tools.discovery.room_reads import the_askers_words

    with room_turn(END_USER):
        (clause,) = the_askers_words(ROOM_ID)

    assert clause.compare(false())


# ── the room's field ──────────────────────────────────────────────────────────

def test_the_fields_entry_names_no_asker():
    from modules.context.adapters.room_field import asker_of

    with room_turn(END_USER):
        assert asker_of(ROOM_ID) is None
    with room_turn(PERSON):
        assert asker_of(ROOM_ID) == 9


def test_a_turn_with_app_context_keeps_nothing_in_the_field(monkeypatch):
    from modules.tools.discovery import handlers_room_field as handlers
    from services.rooms.field_turn import field_turn

    monkeypatch.setattr(handlers, "_store", lambda: object())
    with room_turn(END_USER), field_turn(END_USER.message_id, closed=True) as closed:
        kept = asyncio.run(handlers.keep_in_the_room("fake-db", END_USER, key="level", value="3", kind="fact"))

    assert kept == {"success": False, "error": handlers.NOT_WITH_APP_CONTEXT}
    assert closed.take_a_write() is False
    with field_turn(END_USER.message_id) as open_turn:
        assert open_turn.closed is False


# ── the chat service and the turn's input ─────────────────────────────────────

def test_the_chat_service_binds_no_viewer_and_no_driving_user():
    from consumers.chatbot.service import StreamingChatService

    service = object.__new__(StreamingChatService)
    service.widget_mode = False
    with room_turn(END_USER):
        service._bind_turn_person(5)

    assert (service._viewer_subject_id, service._driving_user_id) == (None, None)


def test_the_turns_input_names_the_end_user_by_their_display_name():
    from core.models.rooms import MENTION_AGENT, MENTION_END_USER, MENTION_USER
    from services.rooms.roster import Roster, RosterEntry
    from services.rooms.turn_input import UNNAMED_PERSON, Asked, _asker_name, _asker_role, end_user_names

    roster = Roster(entries=(
        RosterEntry(kind=MENTION_USER, id=9, name="Owner", role="owner", added_at=None),
        RosterEntry(kind=MENTION_AGENT, id=42, name="Coach", role="member", added_at=None),
        RosterEntry(kind=MENTION_END_USER, id=RECORD, name="Ana", role="member", added_at=None,
                    end_user_id="player-7"),
    ))
    asked = Asked(message=NS(author_agent_id=None), asker_id=None, end_user_record_id=RECORD)
    names = ({9: "Owner"}, {42: "Coach"}, end_user_names(roster))

    assert end_user_names(roster) == {RECORD: "Ana"}
    assert _asker_name(names, asked) == "Ana"
    assert _asker_role(roster, asked) == "member of the app, room member"
    gone = Asked(message=NS(author_agent_id=None), asker_id=None, end_user_record_id="someone-who-left")
    assert _asker_name(names, gone) == UNNAMED_PERSON
    assert _asker_role(roster, gone) == "member of the app"


def test_an_end_user_is_labelled_a_member_of_the_app_never_a_person():
    """An agent whose instructions trust the workspace's people must be able to tell an end user from one: their
    lines, their entry among the members and the note each say "member of the app"; a person's still say
    "person"."""
    from core.models.rooms import MENTION_AGENT, MENTION_END_USER, MENTION_USER
    from services.rooms.roster import Roster, RosterEntry
    from services.rooms.turn_input import APP_MEMBER_LINE, Asked, conversation, members_line, request

    roster = Roster(entries=(
        RosterEntry(kind=MENTION_USER, id=9, name="Owner", role="owner", added_at=None),
        RosterEntry(kind=MENTION_AGENT, id=42, name="Coach", role="member", added_at=None),
        RosterEntry(kind=MENTION_END_USER, id=RECORD, name="Ana", role="member", added_at=None,
                    end_user_id="player-7"),
    ))
    rows = [NS(author_agent_id=None, author_user_id=9, author_end_user_record_id=None, source=None, mentions=None,
               parts=[{"type": "text", "text": "rota is up"}]),
            NS(author_agent_id=None, author_user_id=None, author_end_user_record_id=RECORD, source=None, mentions=None,
               parts=[{"type": "text", "text": "thanks"}])]
    names = ({9: "Owner"}, {42: "Coach"}, {RECORD: "Ana"})
    asked = Asked(message=rows[1], asker_id=None, end_user_record_id=RECORD)
    persons = Asked(message=rows[0], asker_id=9)

    block = str(conversation(rows, 42, names, "m1"))
    note = request(roster, asked, "Ana", "m1", "Coach")["parts"][0]["text"]
    persons_note = request(roster, persons, "Owner", "m1", "Coach")["parts"][0]["text"]

    assert members_line(roster) == ('"Owner" (person, room owner); "Coach" (agent, room member); '
                                    '"Ana" (member of the app, room member)')
    assert '["Ana", member of the app]: thanks' in block and '["Owner", person]: rota is up' in block
    assert "(member of the app, room member)" in note and APP_MEMBER_LINE in note
    assert "(person, room owner)" in persons_note and APP_MEMBER_LINE not in persons_note


def test_the_mark_is_what_the_turn_producer_sets_for_an_end_users_post():
    from services.rooms.turns import AgentCall, RoomTurnPlan, _lean_request, turn_mark_of

    plan = RoomTurnPlan(workspace_id=WS, room_id=ROOM_ID, message_id=END_USER.message_id, asker_id=None,
                        asker_is_super_admin=False, agents=(), end_user_record_id=RECORD, runs_as_user_id=5,
                        app_context="level 3")
    call = AgentCall(agent_id=42, name="Coach")

    mark = turn_mark_of(plan, call)
    lean = _lean_request(plan)

    assert (mark.asker_id, mark.end_user_record_id, mark.later) == (None, RECORD, False)
    assert (lean.server_key, lean.end_user, lean.app_context) == (True, None, "level 3")


def test_the_readers_that_ask_only_whether_a_room_turn_runs_read_it_as_one():
    """Every reader that asks only whether a room's turn runs (no memory written, no other conversation, no
    viewer) treats an end user's turn as a room's turn, as it does a person's."""
    from core.security.end_user_turn import (IN_A_ROOM, reads_no_other_conversation, stores_no_memory, turn_viewer,
                                             why_nothing_is_kept)
    from core.security.room_turn import in_a_room_turn

    with room_turn(END_USER):
        seen = (in_a_room_turn(), stores_no_memory(), reads_no_other_conversation(), turn_viewer("user:5"),
                why_nothing_is_kept())

    assert seen == (True, True, True, None, IN_A_ROOM)
