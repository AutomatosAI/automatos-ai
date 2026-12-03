"""PRD-289 Wave 3 (§5.8, US-302): an agent asked to summarise a room keeps the summary in the room's field.

``platform_room_summary`` (``actions_room_field``, ``handlers_room_field.room_summary``). Proven here:

* it is a registered write the platform runs, promoted, taking ``summary`` alone; the hierarchy gate accounts
  for it; it is kept to the room's field in a room (``KEPT_IN_THE_ROOMS_FIELD``);
* it is offered only in a room's turn when the room's field has the store its write uses (the handler's own
  test): no surface outside a room carries it, and a room whose field backend is not the vector field is
  never offered it only to refuse it;
* in a room's turn it keeps the summary as an entry of kind ``summary`` in that room's field, as the mark's
  agent (any member agent, not only Auto) and from the message the turn answers, and in no other room;
* outside a room's turn it is refused and nothing is kept anywhere; a call for another workspace than the
  mark's runs nothing; a summary past the entry bound, an empty one, and one past the turn's writes are
  refused;
* the room's note tells the agent to keep a summary it is asked for with this action, on its first line (the
  note keeps its three lines), and says nothing of it where fields are off.

No database, model or network.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace as NS
from typing import Any, Dict, List

import pytest

from config import config
from core.security.room_turn import RoomTurn, room_turn
from modules.context.adapters.room_field import KIND_SUMMARY
from modules.tools.discovery import room_reads
from modules.tools.discovery.action_registry import ActionRegistry, action_is_available
from modules.tools.discovery.actions_room_field import register_room_field_actions
from modules.tools.discovery.handlers_room_field import (NO_MORE, NO_ROOM_HERE, NOT_THIS_WORKSPACE, SUMMARY_KEY,
                                                         TOO_LONG, KEY_MAX_CHARS, room_summary)
from services.rooms import field as room_field_service
from services.rooms.field_turn import field_turn
from tests.helpers_prd289_field import FakeQdrant, adapter, rooms

ACTION = "platform_room_summary"
WS = "8f3e0c1a-0000-4000-8000-000000000001"
ROOM_A, ROOM_B = "5d1c2f9e-0000-4000-8000-00000000000a", "5d1c2f9e-0000-4000-8000-00000000000b"
NOT_AUTO = 77
IN_A = RoomTurn(room_id=ROOM_A, workspace_id=WS, asker_id=9, agent_id=NOT_AUTO)
SUMMARY = "We agreed to open on Monday. Vic owns the menu; the price list is still open."
QDRANT = "http://qdrant.invalid:6333"


class Db:
    def __init__(self) -> None:
        self.commits = 0

    def commit(self) -> None:
        self.commits += 1


def run(coro: Any) -> Any:
    return asyncio.run(coro)


@pytest.fixture
def store(monkeypatch):
    """The rooms' fields over a fake Qdrant; the rooms' marks stood in for (every room exists, and is found
    marked once its mark is set)."""
    client = FakeQdrant()
    inner = adapter(client)
    marked: List[str] = []
    monkeypatch.setattr(config, "QDRANT_URL", QDRANT, raising=False)
    monkeypatch.setattr(room_field_service, "shared_room_field", lambda: rooms(inner))
    monkeypatch.setattr(room_field_service, "mark_the_room", lambda db, room_id: marked.append(str(room_id)) or True)
    monkeypatch.setattr(room_field_service, "room_is_marked",
                        lambda db, room_id, lock=False: str(room_id) in marked)
    return NS(client=client, marked=marked, db=Db())


def _summarise(mark: Any, params: Dict[str, Any], db: Any, workspace: str = WS) -> Dict[str, Any]:
    with room_turn(mark):
        return run(room_summary(db, workspace, params))


def _entries(client: FakeQdrant, room: str) -> List[Dict[str, Any]]:
    return [p for p in client.payloads() if p.get("room_id") == room]


def _registry() -> ActionRegistry:
    registry = ActionRegistry()
    registry._initialized = True  # only this action
    register_room_field_actions(registry)
    return registry


# ── the action ────────────────────────────────────────────────────────────────

def test_it_is_a_promoted_write_the_platform_runs_taking_the_summary_alone():
    from modules.tools.discovery import get_action_registry
    from modules.tools.discovery.platform_executor import PLATFORM_HANDLERS

    action = get_action_registry().get(ACTION)

    assert (action.permission_level, action.promoted) == ("write", True)
    assert set(action.parameters["properties"]) == {"summary"} and action.parameters["required"] == ["summary"]
    assert not action.admin_only and not action.super_admin_only
    assert PLATFORM_HANDLERS[ACTION] is room_summary


def test_the_hierarchy_gate_accounts_for_it():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "scripts" / "check_hierarchy_gate.py"
    spec = importlib.util.spec_from_file_location("check_hierarchy_gate", path)
    gate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gate)

    assert gate.collect_registrations()[ACTION].permission_level == "write"
    assert ACTION in gate.ALLOW_LIST
    assert gate.main() == 0


def test_in_a_room_it_is_kept_to_the_rooms_field():
    assert ACTION in room_reads.KEPT_IN_THE_ROOMS_FIELD and ACTION in room_reads.NARROWED_IN_A_ROOM
    assert ACTION not in room_reads.ALLOWED_IN_A_ROOM | room_reads.KEPT_FOR_LATER_RUNS


# ── where it is offered ──────────────────────────────────────────────────────

@pytest.mark.parametrize("mark, url, has_store, offered", [
    (IN_A, QDRANT, True, True), (None, QDRANT, True, False), (IN_A, "", False, False),
    (IN_A, QDRANT, False, False),
], ids=["a room's turn", "any other turn", "a room on an install without fields",
        "a room whose field backend is not the vector field"])
def test_it_is_offered_only_in_a_rooms_turn_where_the_field_has_its_store(monkeypatch, mark, url, has_store,
                                                                          offered):
    monkeypatch.setattr(config, "QDRANT_URL", url, raising=False)
    store = rooms(adapter(FakeQdrant())) if has_store else None
    monkeypatch.setattr(room_field_service, "shared_room_field", lambda: store)
    registry = _registry()
    with room_turn(mark):
        available = action_is_available(registry.get(ACTION))
        tools = [t["function"]["name"] for t in registry.to_openai_tools(include_super_admin=True)]

    assert available is offered and (ACTION in tools) is offered


# ── a room's turn ─────────────────────────────────────────────────────────────

def test_in_a_room_the_summary_is_kept_in_its_field_as_a_summary(store):
    with field_turn("message-3"):
        answer = _summarise(IN_A, {"summary": SUMMARY}, store.db)

    assert answer["success"] is True and answer["kind"] == KIND_SUMMARY
    (entry,) = _entries(store.client, ROOM_A)
    assert (entry["kind"], entry["key"], entry["value"]) == (KIND_SUMMARY, SUMMARY_KEY, SUMMARY)
    assert (entry["agent_id"], entry["message_id"], entry["room_workspace_id"]) == (NOT_AUTO, "message-3", WS)
    assert _entries(store.client, ROOM_B) == [] and store.marked == [ROOM_A] and store.db.commits == 2


def test_outside_a_room_it_is_refused_and_nothing_is_kept(store):
    answer = _summarise(None, {"summary": SUMMARY}, store.db)

    assert answer == {"success": False, "error": NO_ROOM_HERE}
    assert store.client.calls == [] and store.marked == [] and store.db.commits == 0


def test_a_call_for_another_workspace_than_the_marks_keeps_nothing(store):
    answer = _summarise(IN_A, {"summary": SUMMARY}, store.db, workspace="ws-other")

    assert answer == {"success": False, "error": NOT_THIS_WORKSPACE} and store.client.calls == []


@pytest.mark.parametrize("summary, said", [
    ("", "summary is required"),
    ("s" * (config.ROOM_FIELD_ENTRY_MAX_CHARS + 1),
     TOO_LONG.format(key=KEY_MAX_CHARS, value=config.ROOM_FIELD_ENTRY_MAX_CHARS)),
], ids=["empty", "past the entry bound"])
def test_a_summary_that_cannot_be_kept_is_refused(store, summary, said):
    assert _summarise(IN_A, {"summary": summary}, store.db) == {"success": False, "error": said}
    assert store.client.named("upsert") == []


def test_a_summary_counts_against_the_turns_writes(store, monkeypatch):
    monkeypatch.setattr(config, "ROOM_FIELD_WRITES_PER_TURN", 1)
    with field_turn("message-4"):
        first = _summarise(IN_A, {"summary": SUMMARY}, store.db)
        second = _summarise(IN_A, {"summary": f"{SUMMARY} Also: Tuesday."}, store.db)

    assert first["success"] is True and second == {"success": False, "error": NO_MORE.format(limit=1)}


# ── the room's note ───────────────────────────────────────────────────────────

def _note(monkeypatch: Any, url: str, backend: str = "vector_field") -> str:
    from services.rooms.turn_input import Asked, request

    monkeypatch.setattr(config, "QDRANT_URL", url, raising=False)
    monkeypatch.setattr(config, "SHARED_CONTEXT_BACKEND", backend, raising=False)
    asked = Asked(message=NS(parts=[{"type": "text", "text": "summarise the room"}], source=None), asker_id=5)
    return request(NS(people=[]), asked, "Ed", "m4rk")["parts"][0]["text"]


def test_the_note_tells_the_agent_to_keep_a_summary_it_is_asked_for(monkeypatch):
    note = _note(monkeypatch, QDRANT)

    first = note.splitlines()[0]
    assert len(note.splitlines()) == 3 and "summarise the room" in first and ACTION in first
    assert "write it for all of them" in first


def test_without_fields_the_note_says_nothing_of_a_summary(monkeypatch):
    assert ACTION not in _note(monkeypatch, "")


def test_the_note_says_nothing_of_a_summary_when_the_action_is_not_offered(monkeypatch):
    """The note and the action agree: with the field's backend not the vector one the action is not offered
    (``offered_in_a_room``), so the note must not name it."""
    assert ACTION not in _note(monkeypatch, QDRANT, backend="redis")
