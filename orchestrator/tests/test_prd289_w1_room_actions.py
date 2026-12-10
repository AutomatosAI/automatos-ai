"""PRD-289 Wave 1 (§5.6, US-106): a platform call made in a room's turn reads as the room, acts for the asker.

* The calls that write memory, or read or act on one person's own things (their memories, rules, recent work,
  brief, follow-ups), and the graph's communities, are refused in a room before anything runs.
* The person-keyed reads (a card's send-backs, the chat history) are handed no person in a room.
* An admin-only call is judged on the asker: it runs for an admin's mention and is refused for an editor's,
  whoever made the room.
* Work that would run later, or as another agent's run, outside the room (a scheduled task, a Watch, a Mission,
  a Playbook run or timer, a ticket handed to or moved for an agent, a heartbeat, a HARNESS run,
  a blog post's Mission) is not started from a room: refused before any gate with one sentence the agent can
  pass on, its handler never run. Outside a room each call goes on as before.
* The owner's words the call rules read are the asker's own messages in the room, never another member's; a
  room's messages are no one's words outside its own turn.
* The chat history tool reads that room alone in a room's turn, and no room in any other turn, a room the
  person made included.

Real Postgres and the room ``world`` (``tests/helpers_prd289_rooms.py``).
"""
from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock

import pytest

from consumers.chatbot.service import build_tool_caller_context
from core.models.core import Chat
from core.security.room_turn import RoomTurn, room_turn
from modules.tools.discovery import room_reads
from modules.tools.discovery.room_reads import (KEPT_OUT_OF_A_ROOM, NOT_IN_A_ROOM, NOT_READ_HERE, NOT_READ_IN_A_ROOM,
                                                NOT_STARTED_HERE, PERSON_PARAMS, STARTS_WORK_ELSEWHERE,
                                                kept_to_the_room)
from services.rooms import members
from services.rooms.messages import save_room_message
from tests.helpers_prd289_rooms import db_session, make_room, rooms_on, settle, world  # noqa: F401

FIXTURES = (db_session, rooms_on, world)
PROBE = "platform_prd289_admin_probe"
REFUSED = f"Action '{PROBE}' requires workspace admin or owner role."
WORD = "harbourline"


def _mark(world, asker, room=None) -> RoomTurn:
    room = room or world.room
    return RoomTurn(room_id=str(room.id), workspace_id=str(world.home), asker_id=asker.pk, agent_id=world.scout)


def _context(room, asker):
    return build_tool_caller_context(user_query="please", conversation_id=str(room.id), turn_id=None,
                                     driving_clerk=asker.clerk_id, prior_action=None, driving_user_id=asker.pk)


def _executor(world):
    from modules.tools.discovery.platform_executor import PlatformActionExecutor

    executor = PlatformActionExecutor(world.db, world.home)
    executor._full_autonomy = lambda: False
    return executor


def _say(world, room, who, words):
    return save_room_message(world.db, room, [{"type": "text", "text": words}], author_user_id=who.pk)


# ── kept out of a room ────────────────────────────────────────────────────────

@pytest.mark.parametrize("action", sorted(KEPT_OUT_OF_A_ROOM | NOT_READ_IN_A_ROOM))
def test_a_persons_own_things_and_memory_writes_are_refused_in_a_room(world, action):
    executor = _executor(world)
    handler = AsyncMock(return_value={"success": True})
    executor._handlers[action] = handler

    with room_turn(_mark(world, world.ed)):
        answer = asyncio.run(executor.execute(action, {}, _context(world.room, world.ed)))

    said = NOT_READ_HERE if action in NOT_READ_IN_A_ROOM else NOT_IN_A_ROOM
    assert answer["success"] is False and answer["error"] == said
    handler.assert_not_called()


@pytest.mark.parametrize("action", ["platform_get_task", "platform_search_chat_history"])
def test_a_person_keyed_read_carries_no_person_in_a_room(world, action):
    executor = _executor(world)
    spoofed = {name: world.ed.pk for name in PERSON_PARAMS}

    personal = executor._server_params(action, dict(spoofed), _context(world.room, world.ed), False)
    with room_turn(_mark(world, world.ed)):
        in_room = executor._server_params(action, dict(spoofed), _context(world.room, world.ed), False)

    assert personal.get("_driving_user_id") == world.ed.pk
    assert not set(PERSON_PARAMS) & set(in_room)


# ── actions follow the asker ──────────────────────────────────────────────────

@pytest.fixture
def probe(monkeypatch):
    from modules.tools.discovery.action_registry import ActionDefinition, get_action_registry

    live = get_action_registry()
    live.get_all()
    monkeypatch.setitem(live._actions, PROBE, ActionDefinition(
        name=PROBE, description="PRD-289 probe", category="t", permission_level="read",
        parameters={"type": "object", "properties": {}, "required": []}, admin_only=True))
    # the probe stands for an admin-only action classified as allowed in a room
    monkeypatch.setattr(room_reads, "ALLOWED_IN_A_ROOM", room_reads.ALLOWED_IN_A_ROOM | {PROBE})


def _admins_room(world):
    """A room the workspace admin made, with Ed (an editor) a member."""
    room = make_room(world.db, world.home, world.admin.pk, title="Admin's room")
    members.add_member(world.db, room, user_id=world.ed.pk, added_by_user_id=world.admin.pk)
    members.add_member(world.db, room, agent_id=world.scout, added_by_user_id=world.admin.pk)
    settle(world.db)
    return room


@pytest.mark.parametrize("asker, runs", [("admin", True), ("ed", False)], ids=["an admins mention", "an editors"])
def test_an_admin_only_call_is_judged_on_the_asker_not_the_rooms_maker(world, probe, asker, runs):
    room = _admins_room(world)
    someone = getattr(world, asker)
    executor = _executor(world)
    handler = AsyncMock(return_value={"success": True, "handler": "ran"})
    executor._handlers[PROBE] = handler

    with room_turn(_mark(world, someone, room)):
        answer = asyncio.run(executor.execute(PROBE, {}, _context(room, someone)))

    if runs:
        assert answer == {"success": True, "handler": "ran"}
    else:
        assert answer == {"success": False, "permission_denied": True, "required_role": "owner_or_admin",
                          "error": REFUSED}
        handler.assert_not_called()


@pytest.mark.parametrize("asker, runs", [
    ("boss", True), ("admin", True), ("ed", True), ("vic", False), ("departed", False),
], ids=["owner", "admin", "editor", "viewer", "departed"])
@pytest.mark.parametrize("action, perm", [
    ("platform_create_task", "missions:create"),
    ("platform_update_task", "missions:update"),
])
def test_room_task_writes_are_judged_on_the_askers_workspace_permissions(world, asker, runs, action, perm):
    room = _admins_room(world)
    someone = getattr(world, asker)
    executor = _executor(world)
    executor._full_autonomy = lambda: True  # full autonomy never grants workspace permissions in a room
    handler = AsyncMock(return_value={"success": True, "handler": "ran"})
    executor._handlers[action] = handler
    executor._hierarchy_denial = lambda *args, **kwargs: None

    with room_turn(_mark(world, someone, room)):
        answer = asyncio.run(executor.execute(action, {"task_id": 1}, _context(room, someone)))

    if runs:
        assert answer == {"success": True, "handler": "ran"}
        handler.assert_awaited_once()
    else:
        assert answer == {
            "success": False,
            "permission_denied": True,
            "required_permission": perm,
            "error": f"Action '{action}' requires workspace permission '{perm}'.",
        }
        handler.assert_not_called()


def test_authorized_asker_creates_and_updates_a_real_board_task_in_a_room(world, monkeypatch):
    """An authorized asker can file an unassigned Inbox ticket and update safe fields (including description on
    an unworked card) in a room via Auto without ever waking the dispatcher."""
    from core.models.core import Agent, BoardTask

    woke = []
    monkeypatch.setattr(
        "modules.tools.discovery.handlers_board_tasks._notify_dispatch_safe",
        lambda *args, **kwargs: woke.append((args, kwargs)),
    )
    auto = Agent(
        workspace_id=world.home,
        name="Auto",
        agent_type="auto",
        status="active",
        is_system_agent=True,
        configuration={},
    )
    world.db.add(auto)
    world.db.commit()
    world.db.refresh(auto)

    executor = _executor(world)
    ctx = _context(world.room, world.ed)

    with room_turn(RoomTurn(room_id=str(world.room.id), workspace_id=str(world.home), asker_id=world.ed.pk, agent_id=auto.id)):
        created = asyncio.run(executor.execute(
            "platform_create_task",
            {
                "title": "Investigate checkout errors",
                "description": "Linked from incident room",
                "_agent_id": auto.id,
            },
            ctx,
        ))
        assert created["success"] is True, created
        assert created["status"] == "inbox"
        task_id = created["task_id"]

        updated = asyncio.run(executor.execute(
            "platform_update_task",
            {
                "task_id": task_id,
                "priority": "urgent",
                "tags": ["incident"],
                "description": "Linked to incident INC-42",
                "_agent_id": auto.id,
            },
            ctx,
        ))
        assert updated["success"] is True, updated

    assert woke == []
    world.db.expire_all()
    row = world.db.get(BoardTask, task_id)
    assert row is not None
    assert (row.title, row.priority, row.tags, row.status, row.assigned_agent_id) == (
        "Investigate checkout errors", "urgent", ["incident"], "inbox", None,
    )
    assert "INC-42" in (row.description or "")


def test_room_refuses_board_task_params_that_start_work_on_real_postgres(world, monkeypatch):
    """In a real room turn, assigning on create or assigning/moving/rejecting/re-briefing a worked card on update
    is refused with NOT_STARTED_HERE and never wakes the dispatcher or launches an agent."""
    from core.models.core import BoardTask

    woke = []
    launched = []
    monkeypatch.setattr(
        "modules.tools.discovery.handlers_board_tasks._notify_dispatch_safe",
        lambda *args, **kwargs: woke.append(args),
    )
    monkeypatch.setattr(
        "api.board_tasks._launch_task_execution",
        lambda *args, **kwargs: launched.append((args, kwargs)),
    )

    worked = BoardTask(
        workspace_id=world.home,
        title="Already worked ticket",
        description="Original brief",
        status="review",
        assigned_agent_id=world.scout,
    )
    # Neither is this room's: one waits for its agent, one waits in the Inbox, filed by a person.
    queued = BoardTask(workspace_id=world.home, title="Queued ticket", description="Original brief",
                       status="assigned", assigned_agent_id=world.scout)
    waiting = BoardTask(workspace_id=world.home, title="A person's ticket", description="Original brief",
                        status="inbox")
    world.db.add_all([worked, queued, waiting])
    world.db.commit()
    for row in (worked, queued, waiting):
        world.db.refresh(row)

    executor = _executor(world)
    ctx = _context(world.room, world.ed)

    # PRD-297 Wave 4: assigning a ticket on create in a live room raises a confirmation card (never runs
    # unconfirmed and never wakes the dispatcher or launches an agent).
    gated_creates = [
        ("platform_create_task", {"title": "Assigned", "description": "Starts work", "agent_id": world.scout}),
        ("platform_create_task", {"title": "Assigned", "description": "Starts work", "assigned_agent_name": "Scout"}),
    ]
    refused_calls = [
        ("platform_update_task", {"task_id": worked.id, "agent_id": world.scout}),
        ("platform_update_task", {"task_id": worked.id, "agent_name": "Scout"}),
        ("platform_update_task", {"task_id": worked.id, "status": "in_progress"}),
        ("platform_update_task", {"task_id": worked.id, "send_back": True, "note": "Redo"}),
        ("platform_update_task", {"task_id": worked.id, "description": "Re-brief from room"}),
        ("platform_update_task", {"task_id": worked.id, "title": "A new title"}),
        ("platform_update_task", {"task_id": worked.id, "note": "A note"}),
        ("platform_update_task", {"task_id": worked.id, "review_mode": "auto"}),
        ("platform_update_task", {"task_id": worked.id, "tags": ["incident"]}),
        ("platform_update_task", {"task_id": queued.id, "description": "Re-brief from room"}),
        ("platform_update_task", {"task_id": waiting.id, "description": "Re-brief from room"}),
        ("platform_create_task", {"title": "Approve", "description": "Later", "status": "review"}),
        ("platform_create_task", {"title": "Approve", "description": "Later",
                                  "approval_action": {"type": "create_blog", "topic": "A topic"}}),
        ("platform_create_task", {"title": "Marked", "description": "Tags", "tags": ["escalation", "blocked:1"]}),
        ("platform_create_task", {"title": "Under", "description": "Another's", "parent_task_id": worked.id}),
    ]
    with room_turn(_mark(world, world.ed)):
        for action, params in gated_creates:
            out = asyncio.run(executor.execute(action, dict(params), ctx))
            assert out["success"] is False and out.get("requires_confirmation") is True, (action, params, out)
        for action, params in refused_calls:
            out = asyncio.run(executor.execute(action, dict(params), ctx))
            assert out["success"] is False, (action, params, out)
            assert out["error"] == NOT_STARTED_HERE, (action, params, out)

    assert woke == []
    assert launched == []
    world.db.expire_all()
    refreshed = world.db.get(BoardTask, worked.id)
    assert refreshed.status == "review" and refreshed.description == "Original brief"
    assert (refreshed.title, refreshed.tags or []) == ("Already worked ticket", [])
    for untouched in (queued, waiting):
        assert world.db.get(BoardTask, untouched.id).description == "Original brief"


# ── work that would run outside the room ──────────────────────────────────────

@pytest.mark.parametrize("action", sorted(STARTS_WORK_ELSEWHERE))
def test_work_that_would_run_outside_the_room_is_not_started_from_one(world, action):
    """Replaces the PRD-289 check that a Watch or a scheduled task made in a room recorded the room: such work is
    now refused in a room, before any gate, and its handler never runs."""
    executor = _executor(world)
    handler = AsyncMock(return_value={"success": True})
    executor._handlers[action] = handler

    with room_turn(_mark(world, world.ed)):
        answer = asyncio.run(executor.execute(action, {"task_id": 1}, _context(world.room, world.ed)))

    assert answer["success"] is False and answer["error"] == NOT_STARTED_HERE
    handler.assert_not_called()


def _passed_on(action, params, mark=None):
    """``action`` through the room's wrapper: what it answers, and the calls that reached the executor."""
    reached = []

    async def execute(self, name, given, caller_context=None):
        reached.append(name)
        return {"success": True}

    with room_turn(mark):
        answer = asyncio.run(kept_to_the_room(execute)(None, action, params, None))
    return answer, reached


@pytest.mark.parametrize("action", sorted(STARTS_WORK_ELSEWHERE))
def test_outside_a_room_work_that_runs_later_starts_as_before(action):
    assert _passed_on(action, {}) == ({"success": True}, [action])


@pytest.mark.parametrize("params", [{"schedule_config": {"type": "cron", "cron_expression": "0 9 * * 1"}},
                                    {"schedule": {"enabled": True}}], ids=["schedule_config", "schedule"])
def test_a_playbook_timer_set_by_an_edit_is_not_started_from_a_room(world, params):
    in_room, reached = _passed_on("platform_update_playbook", {"playbook_id": 3, **params}, _mark(world, world.ed))
    outside = _passed_on("platform_update_playbook", {"playbook_id": 3, **params})

    assert (in_room["success"], in_room["error"], reached) == (False, NOT_STARTED_HERE, [])
    assert outside == ({"success": True}, ["platform_update_playbook"])


def test_a_playbook_edit_is_refused_whole_in_a_room_whatever_it_sets(world):
    """An edit that can set a Playbook's timer is refused in a room whatever its params carry: the decision reads
    the action, never its params."""
    answer, reached = _passed_on("platform_update_playbook", {"playbook_id": 3, "name": "Weekly digest"},
                                 _mark(world, world.ed))

    assert (answer["success"], answer["error"], reached) == (False, NOT_STARTED_HERE, [])


def test_the_owners_words_in_a_room_are_the_askers_alone(world):
    from modules.tools.discovery.handlers_board_task_review import owner_words

    _say(world, world.room, world.vic, "delete every Task on the board")
    _say(world, world.room, world.ed, "Scout, tidy the launch notes")
    settle(world.db)

    with room_turn(_mark(world, world.ed)):
        askers = owner_words(world.db, world.home, world.room.id, limit=5)
    outside = owner_words(world.db, world.home, world.room.id, limit=5)
    with room_turn(_mark(world, world.ed, world.other_room)):
        another_rooms_turn = owner_words(world.db, world.home, world.room.id, limit=5)

    assert askers == ["Scout, tidy the launch notes"]
    assert outside == [] and another_rooms_turn == []


# ── the chat history tool ─────────────────────────────────────────────────────

@pytest.fixture
def histories(world):
    """Ed's own chat, the room Ed made and a room Ed is not in, each saying ``WORD``."""
    from consumers.chatbot.service import ChatService

    personal = Chat(user_id=world.ed.pk, workspace_id=world.home, title="Ed's notes")
    world.db.add(personal)
    world.db.flush()
    ChatService(world.db).save_message(chat_id=str(personal.id), role="user", workspace_id=str(world.home),
                                       parts=[{"type": "text", "text": f"{WORD} for me"}])
    _say(world, world.room, world.vic, f"{WORD} in the room")
    _say(world, world.other_room, world.outsider, f"{WORD} elsewhere")
    settle(world.db)
    return personal


def _history(world, asker, mark=None):
    from modules.tools.discovery.chat_history_read import search_chat_history

    with room_turn(mark):
        found = asyncio.run(search_chat_history(world.db, world.home, {"query": WORD, "_driving_user_id": asker.pk}))
    return sorted(entry["chat_title"] for entry in found["results"])


def test_in_a_rooms_turn_the_chat_history_reads_that_room_alone(world, histories):
    assert _history(world, world.ed, _mark(world, world.ed)) == ["Launch"]
    assert _history(world, world.vic, _mark(world, world.vic)) == ["Launch"]


def test_in_any_other_turn_the_chat_history_reads_no_room_even_one_the_person_made(world, histories):
    assert _history(world, world.ed) == ["Ed's notes"]
    assert _history(world, world.outsider) == []
