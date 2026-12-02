"""PRD-289 Wave 1 (§5.6, US-106): a turn in a room keeps no memory and reads no one's.

What is said in a room stays in the room. An agent's turn there (``core.security.room_turn``):

* **writes no durable memory**: no distil after the reply, no L2 row or mirror, no daily log, no L1 session,
  no memory-tool write, no captured tool outcome, no on-demand checkpoint, no flywheel ingest. Each write a
  chat turn can make reaches no store; on a person's turn, each one does (the same harness as PRD-274's).
* **reads no one's**: there is no viewer, so no person's private memory or standing rule, the asker's own
  included, while the turn still acts for the asker; no other conversation of the workspace and no daily
  log.

No real model, provider or database.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import pytest

from consumers.chatbot.lean_request import LeanRequest
from core.security.end_user_turn import IN_A_ROOM, keys_own_turn
from core.security.room_turn import RoomTurn, room_turn
from tests.test_afp_keys_own_turn_stores_no_memory import (ASKED, PERSONS_LEAN_REQUEST, SAID, _memory_plane,
                                                           _post_response, _section_for, _settled, _turn_service)
from tests.test_afp_keys_own_turn_stores_no_memory import no_live_eval  # noqa: F401 - fixture used by name
from tests.test_afp_product_turn_holds import WS, _checkpoint_seams, _every_write, _Plane, _smart_memory

ASKER, OTHER_PERSON = 9, 12
ROOM = RoomTurn(room_id="5d1c2f9e-0000-4000-8000-000000000001", workspace_id=WS, asker_id=ASKER, agent_id=42)
PERSON = LeanRequest()
FIXTURES = (no_live_eval,)


def _private(owner: int, words: str) -> dict:
    return {"memory": words, "metadata": {"scope": "private", "owner": f"user:{owner}"}}


# ── no durable memory ─────────────────────────────────────────────────────────

@pytest.mark.parametrize("in_a_room", [True, False], ids=["in a room", "a persons turn"])
def test_every_write_a_turn_can_make_reaches_no_store_in_a_room(monkeypatch, in_a_room):
    """The behavioural guard: a person's turn reaches every exit, so the test sees each one; the same turn in
    a room reaches none."""
    from modules.memory import tool_outcome_capture
    from services import knowledge_flywheel

    plane = _Plane(monkeypatch)
    db = _checkpoint_seams(monkeypatch, {"chat-1": plane.chat()})
    manager = _smart_memory(plane.service)
    monkeypatch.setattr("consumers.chatbot.smart_memory.get_smart_memory_manager", lambda: manager)
    monkeypatch.setattr(knowledge_flywheel, "flywheel_enabled", lambda db, ws: plane.written.append(("flywheel",)))
    monkeypatch.setattr(tool_outcome_capture, "_SEEN_HASHES", type(tool_outcome_capture._SEEN_HASHES)())

    async def turn():
        with keys_own_turn(PERSON), room_turn(ROOM if in_a_room else None):
            await _every_write(plane, db, manager)

    asyncio.run(turn())
    exits = {w[0] for w in plane.written}
    assert exits == (set() if in_a_room else {"durable", "l2", "session", "summary", "flywheel"})


@pytest.mark.asyncio
async def test_everything_after_a_rooms_reply_writes_no_memory(no_live_eval):
    _store, service, written = _memory_plane()
    with room_turn(ROOM):
        assert await _post_response(service, PERSONS_LEAN_REQUEST) == []
    await _settled()
    assert written == []


@pytest.mark.asyncio
async def test_a_rooms_turn_distils_nothing_after_its_reply():
    store = AsyncMock(return_value=True)
    with room_turn(ROOM):
        frames = [c async for c in _turn_service(store)._remember_the_turn(ASKED, SAID, ROOM.room_id, ASKER)]
    assert frames == []
    store.assert_not_awaited()


def test_the_memory_tool_saves_nothing_in_a_room_and_says_so(monkeypatch):
    from modules.memory.memory_tool import DurableMemoryStoreBackend, MemoryNotKept, MemoryToolBackend

    plane = _Plane(monkeypatch)
    plane.service.delete_long_term = AsyncMock()
    tool = MemoryToolBackend(DurableMemoryStoreBackend(plane.service), workspace_id=WS)
    with room_turn(ROOM):
        said = asyncio.run(tool.handle({"command": "create", "path": "/memories/plan.md", "file_text": "Week 1"}))
        with pytest.raises(MemoryNotKept, match=IN_A_ROOM):
            asyncio.run(DurableMemoryStoreBackend(plane.service).put_text(WS, "/memories/plan.md", "Week 1"))
    assert said.startswith("Error: memory is not kept on this turn")
    assert plane.written == [] and plane.service.delete_long_term.await_count == 0


def test_a_rooms_turn_captures_no_tool_outcome():
    from modules.memory import tool_outcome_capture as capture

    failed = {"tool_name": "composio_execute", "parameters": {"action": "ROOM_PROBE"},
              "result": {"success": False, "error": "a room's probe failed"}, "workspace_id": WS}

    async def turn():
        with room_turn(ROOM):
            return capture.capture_tool_outcome(**failed, agent_id=42)

    assert asyncio.run(turn()) is None


def test_a_rooms_turn_makes_no_checkpoint(monkeypatch):
    from modules.memory.thread_checkpoint import NOT_IN_A_ROOM
    from modules.tools.discovery.handlers_workspace import checkpoint_thread

    plane = _Plane(monkeypatch)
    db = _checkpoint_seams(monkeypatch, {ROOM.room_id: plane.chat(ROOM.room_id)})
    with room_turn(ROOM):
        answer = asyncio.run(checkpoint_thread(db, WS, {"_origin_chat_id": ROOM.room_id}))
    assert answer == {"success": False, "error": NOT_IN_A_ROOM} and plane.written == []


# ── no one's memory is read ───────────────────────────────────────────────────

def test_a_rooms_turn_has_no_viewer_and_still_acts_for_the_asker():
    from consumers.chatbot.service import StreamingChatService

    service = object.__new__(StreamingChatService)
    service.widget_mode = False
    with room_turn(ROOM):
        service._bind_turn_person(ASKER)
    in_room = (service._viewer_subject_id, service._driving_user_id)
    service._bind_turn_person(ASKER)
    assert in_room == (None, ASKER)
    assert service._viewer_subject_id is not None  # a person's own turn still reads as them


def test_a_rooms_turn_reads_no_other_conversation_and_no_daily_log(monkeypatch):
    from tests.test_afp_keys_own_turn_stores_no_memory import DAILY_LOG, DURABLE_FACT, OTHER_CONVERSATION

    with room_turn(ROOM):
        text, router, smart = _section_for(monkeypatch, PERSONS_LEAN_REQUEST)
    assert router.calls == [] and smart.daily_logs == 0
    assert [recall["chat_transcripts"] for recall in smart.recalls] == [False]
    assert DURABLE_FACT in text and OTHER_CONVERSATION not in text and DAILY_LOG not in text


def test_a_memory_search_in_a_room_gives_no_persons_private_memory():
    """A's private rule is not given to the turn B asked for, nor is B's own: a room has no viewer."""
    from modules.tools.discovery.handlers_search import _memories_in_tiers

    shared = {"memory": "Lessons are 40 minutes long", "metadata": {"scope": "workspace"}}
    rows = [shared, _private(OTHER_PERSON, "A: always copy me on pricing"), _private(ASKER, "B: call me Bea")]

    async def search_long_term(**kwargs):
        return [] if kwargs.get("agent_id") else rows

    service = NS(search_long_term=search_long_term)
    db = NS(query=lambda *a: NS(filter=lambda *a: NS(limit=lambda n: NS(all=lambda: []), scalar=lambda: 0)))
    with room_turn(ROOM):
        found, _read, _total = asyncio.run(_memories_in_tiers(db, service, WS, "pricing", 10))
    assert [m["memory"] for m in found] == [shared["memory"]]


@pytest.mark.parametrize("content_type", ["transcript", "exchange"])
def test_a_memory_search_in_a_room_gives_no_stored_chat_transcript(content_type):
    """A stored record of another conversation is not read in front of the room; the same search on a
    person's turn still returns it."""
    from modules.tools.discovery.handlers_search import _memories_in_tiers

    shared = {"memory": "Lessons are 40 minutes long", "metadata": {"scope": "workspace"}}
    record = {"memory": "Ed: my review is on Friday", "metadata": {"scope": "workspace", "content_type": content_type}}

    async def search_long_term(**kwargs):
        return [] if kwargs.get("agent_id") else [shared, record]

    service = NS(search_long_term=search_long_term)
    db = NS(query=lambda *a: NS(filter=lambda *a: NS(limit=lambda n: NS(all=lambda: []), scalar=lambda: 0)))
    with room_turn(ROOM):
        in_a_room, _read, _total = asyncio.run(_memories_in_tiers(db, service, WS, "review", 10))
    outside, _read, _total = asyncio.run(_memories_in_tiers(db, service, WS, "review", 10))
    assert [m["memory"] for m in in_a_room] == [shared["memory"]]
    assert [m["memory"] for m in outside] == [shared["memory"], record["memory"]]


@pytest.mark.parametrize("command", [{"command": "view", "path": "/memories/plan.md"},
                                     {"command": "view", "path": "/memories"},
                                     {"command": "delete", "path": "/memories/plan.md"}],
                         ids=["view a file", "list the folder", "delete a file"])
def test_the_memory_tool_reads_lists_and_deletes_nothing_in_a_room(monkeypatch, command):
    """In a room the memory tool's view, listing and delete reach no store, as its writes do not."""
    from modules.memory.memory_tool import DurableMemoryStoreBackend, MemoryToolBackend

    plane = _Plane(monkeypatch)
    plane.service.search_long_term = AsyncMock(return_value=[{"memory": "Week 1", "metadata": {"path": "/memories/plan.md"}}])
    plane.service.delete_long_term = AsyncMock()
    tool = MemoryToolBackend(DurableMemoryStoreBackend(plane.service), workspace_id=WS)
    with room_turn(ROOM):
        said = asyncio.run(tool.handle(command))
    assert said.startswith("Error:")
    assert plane.service.search_long_term.await_count == 0 and plane.service.delete_long_term.await_count == 0


@pytest.mark.parametrize("call", ["get_text", "list_paths", "delete"])
def test_the_memory_store_refuses_a_rooms_read_list_or_delete_and_serves_any_other_turn(monkeypatch, call):
    from modules.memory.memory_tool import NOT_READ_IN_A_ROOM, DurableMemoryStoreBackend, MemoryNotKept

    plane = _Plane(monkeypatch)
    plane.service.search_long_term = AsyncMock(return_value=[])
    plane.service.delete_long_term = AsyncMock()
    store = DurableMemoryStoreBackend(plane.service)
    with room_turn(ROOM), pytest.raises(MemoryNotKept, match=NOT_READ_IN_A_ROOM):
        asyncio.run(getattr(store, call)(WS, "/memories/plan.md"))
    assert plane.service.search_long_term.await_count == 0 and plane.service.delete_long_term.await_count == 0
    asyncio.run(getattr(store, call)(WS, "/memories/plan.md"))
    assert plane.service.search_long_term.await_count == 1


NOTES = [{"memory": "Ed's pay review notes", "metadata": {"scope": "workspace", "memory_path": "/memories/pay.md"}},
         {"memory": "Scout's scratch", "metadata": {"scope": "workspace", "category": "memory_tool"}},
         {"memory": "Scout's draft", "category": "memory_tool", "metadata": {"scope": "workspace"}}]


def test_a_memory_search_in_a_room_gives_none_of_the_memory_tools_notes():
    """Notes the memory tool kept in other turns, personal ones included, are not found in a room, by its path tag
    or its category; the same search on a person's turn still finds them."""
    from modules.tools.discovery.room_reads import seen_in_a_room

    shared = {"memory": "Lessons are 40 minutes long", "metadata": {"scope": "workspace"}}
    with room_turn(ROOM):
        in_a_room = seen_in_a_room([shared, *NOTES])

    assert [m["memory"] for m in in_a_room] == [shared["memory"]]
    assert seen_in_a_room([shared, *NOTES]) == [shared, *NOTES]


@pytest.mark.parametrize("kept_from_the_turn", [True, False])
def test_the_memory_tool_and_the_search_read_one_rule_for_the_notes(monkeypatch, kept_from_the_turn):
    """The tool's commands and the search's filter both read ``notes_kept_from_this_turn``: they cannot drift."""
    from modules.memory import memory_tool
    from modules.tools.discovery.room_reads import seen_in_a_room

    monkeypatch.setattr(memory_tool, "notes_kept_from_this_turn", lambda: kept_from_the_turn)
    plane = _Plane(monkeypatch)
    plane.service.search_long_term = AsyncMock(return_value=[])
    with room_turn(ROOM):
        found = seen_in_a_room(NOTES)
        if kept_from_the_turn:
            with pytest.raises(memory_tool.MemoryNotKept):
                asyncio.run(memory_tool.DurableMemoryStoreBackend(plane.service).get_text(WS, "/memories/pay.md"))
        else:
            asyncio.run(memory_tool.DurableMemoryStoreBackend(plane.service).get_text(WS, "/memories/pay.md"))

    assert found == ([] if kept_from_the_turn else NOTES)
