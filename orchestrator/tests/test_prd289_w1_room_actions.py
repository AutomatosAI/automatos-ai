"""PRD-289 Wave 1 (§5.6, US-106): a platform call made in a room's turn reads as the room, acts for the asker.

* The calls that write memory, or read or act on one person's own things (their memories, rules, recent work,
  brief, follow-ups), and the graph's communities, are refused in a room before anything runs.
* The person-keyed reads (a card's send-backs, the chat history) are handed no person in a room.
* An admin-only call is judged on the asker: it runs for an admin's mention and is refused for an editor's,
  whoever made the room.
* A scheduled task or a Watch made in a room's turn records the room as its chat and the answering agent as
  its owner, never an agent the model names.
* The owner's words the call rules read are the asker's own messages in the room, never another member's; a
  room's messages are no one's words outside its own turn.
* The chat history tool reads that room alone in a room's turn, and no room in any other turn, a room the
  person made included.

Real Postgres and the room ``world`` (``tests/helpers_prd289_rooms.py``).
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import pytest

from consumers.chatbot.service import build_tool_caller_context
from core.models.core import Chat
from core.security.room_turn import RoomTurn, room_turn
from modules.tools.discovery.room_reads import (KEPT_OUT_OF_A_ROOM, NOT_IN_A_ROOM, NOT_READ_HERE, NOT_READ_IN_A_ROOM,
                                                PERSON_PARAMS)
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


def _through_the_runtime(world, action, monkeypatch):
    """``action`` called by the scout's runtime in the room's turn, the model naming another agent; the
    params its handler gets."""
    from modules.tools.discovery.platform_executor import PlatformActionExecutor
    from modules.tools.execution.exec_platform import execute_platform_action

    seen = []

    async def handed(self, action_name, params, caller_context=None):
        seen.append(self._server_params(action_name, params, caller_context, False))
        return {"success": True}

    monkeypatch.setattr(PlatformActionExecutor, "execute", handed)
    with room_turn(_mark(world, world.ed)):
        asyncio.run(execute_platform_action(NS(db=world.db), action, {"_agent_id": 1, "_origin_chat_id": "x"},
                                            workspace_id=world.home, caller_context=_context(world.room, world.ed),
                                            agent_id=world.scout))
    return seen[0]


@pytest.mark.parametrize("action", ["platform_create_watch", "platform_schedule_task"])
def test_a_watch_or_a_scheduled_task_records_the_room_and_the_answering_agent(world, monkeypatch, action):
    from modules.tools.discovery.handlers_watches import _origin_chat_id, _owner_agent_id

    params = _through_the_runtime(world, action, monkeypatch)

    assert str(_origin_chat_id(params)) == str(world.room.id)
    assert _owner_agent_id(params) == world.scout


def test_a_scheduled_task_made_in_a_room_is_saved_for_the_room_and_the_agent(world, monkeypatch):
    from modules.tools.discovery.handlers_scheduling import schedule_task
    from services.scheduled_task_service import ScheduledTaskService

    params = _through_the_runtime(world, "platform_schedule_task", monkeypatch)
    created = []

    async def create_task(self, **kwargs):
        created.append(kwargs)
        return {"success": True}

    monkeypatch.setattr(ScheduledTaskService, "create_task", create_task)
    asyncio.run(schedule_task(world.db, world.home, {**params, "task_type": "reminder",
                                                     "description": "check the launch", "schedule": "in 1 hour"}))

    assert created and str(created[0]["origin_chat_id"]) == str(world.room.id)
    assert created[0]["created_by_agent_id"] == world.scout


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
