"""PRD-289 Wave 3 (§5.8, US-301): a room's field in the field's store, apart from every other field.

A room's entries live in the Mission field's own collection, written and ranked by the same adapter. Proven
here, over a Qdrant that applies filters as Qdrant does (``tests/helpers_prd289_field.py``):

* an entry carries its room (``room_id``), the room's workspace (``room_workspace_id``), its kind, author and
  message, and none of the keys any other read filters on (``field_id``, ``workspace_id``, ``subject_id``);
* a field is made by its first entry; the same words again reinforce the entry already there;
* a room's search returns its own entries and nothing else: not another room's, not a Mission's, not the
  workspace's; and it sends no query telemetry (the room's words stay in the room);
* every read that names a Mission's field or spans a workspace returns none of a room's entries, even asked
  for the room's own id: a Mission's query, the workspace recall (the field tools outside a room, the
  ``field_memory`` section, match signals, the field digest), the Mission field's view and the workspace
  view (``get_patterns``, ``get_workspace_patterns``: the Missions API and the promotion job), the Mission
  export and scroll, ``context_exists``, ``measure_stability``; and nothing that writes by those keys
  (``destroy_context``, ``archive_into_workspace``, ``erase_subject``) touches a room's entry;
* a workspace's erase, its GDPR export and its move carry its rooms' entries as they carry its Missions',
  and no other workspace's;
* deleting a room's field deletes its entries only; a store that does not answer raises;
* with room entries in the collection, a Mission's field writes, reads and exports exactly as before.

No database, model or network.
"""
from __future__ import annotations

import asyncio
from typing import Any

import pytest

from config import config
from modules.context.adapters import vector_field
from modules.context.adapters.room_field import (KIND_FINDING, KIND_SUMMARY, RoomFieldEntry, export_with_rooms)
from modules.context.adapters.vector_field import SHARED_COLLECTION
from tests.helpers_prd289_field import FakeQdrant, StoreDown, adapter, quiet_telemetry, rooms

WS, AWAY = "8f3e0c1a-0000-4000-8000-000000000001", "8f3e0c1a-0000-4000-8000-000000000002"
ROOM_A, ROOM_B = "5d1c2f9e-0000-4000-8000-00000000000a", "5d1c2f9e-0000-4000-8000-00000000000b"
ROOM_AWAY = "5d1c2f9e-0000-4000-8000-00000000000c"
MISSION_FIELD = "1b7e4d2c-0000-4000-8000-0000000000f1"
SECRET = "roomonlywords"
MISSION_KEYS = {"field_id", "workspace_id", "subject_id", "mission_id", "task_id", "agent_id", "key", "value",
                "strength", "created_at", "last_accessed", "access_count", "expired_at", "content_hash"}


def run(coro: Any) -> Any:
    return asyncio.run(coro)


def _entry(room: str, value: str, *, workspace: str = WS, kind: str = KIND_FINDING, key: str = "launch",
           message: str = "m-1") -> RoomFieldEntry:
    return RoomFieldEntry(room_id=room, workspace_id=workspace, key=key, value=value, kind=kind, agent_id=42,
                          message_id=message)


@pytest.fixture
def seeded(monkeypatch):
    """A Mission's pattern (workspace ``WS``) and three rooms' entries (two in ``WS``, one in ``AWAY``), all
    sharing the words "launch plan"."""
    quiet_telemetry(monkeypatch)
    client = FakeQdrant()
    inner = adapter(client)
    run(inner.inject(MISSION_FIELD, "launch", "launch plan for the shop", agent_id=3,
                     provenance={"workspace_id": WS, "mission_id": "mission-1", "subject_id": "user:7"}))
    field = rooms(inner)
    run(field.write(_entry(ROOM_A, f"launch plan {SECRET} in room a")))
    run(field.write(_entry(ROOM_B, "launch plan in room b")))
    run(field.write(_entry(ROOM_AWAY, "launch plan away", workspace=AWAY)))
    return client, inner, field


def _room_points(client: FakeQdrant, room: str) -> list:
    return [p for p in client.payloads() if p.get("room_id") == room]


# ── an entry and its field ────────────────────────────────────────────────────

def test_a_room_entry_carries_its_room_and_none_of_the_keys_other_reads_filter_on(seeded):
    client, _, _ = seeded
    (entry,) = _room_points(client, ROOM_A)

    assert entry["room_id"] == ROOM_A and entry["room_workspace_id"] == WS
    assert (entry["kind"], entry["agent_id"], entry["message_id"]) == (KIND_FINDING, 42, "m-1")
    assert not {"field_id", "workspace_id", "subject_id"} & set(entry)


def test_a_rooms_field_is_made_by_its_first_entry_with_its_indexes():
    client = FakeQdrant()
    field = rooms(adapter(client))

    assert run(field.has_entries(ROOM_A)) is False
    run(field.write(_entry(ROOM_A, "the launch is on Monday")))

    assert run(field.has_entries(ROOM_A)) is True and run(field.has_entries(ROOM_B)) is False
    assert {c["field"] for c in client.named("create_payload_index")} == {"room_id", "room_workspace_id"}
    assert [c["collection"] for c in client.named("upsert")] == [SHARED_COLLECTION]


def test_the_same_words_again_reinforce_the_entry_already_there():
    client = FakeQdrant()
    field = rooms(adapter(client))
    run(field.write(_entry(ROOM_A, "the launch is on Monday")))
    run(field.write(_entry(ROOM_A, "the launch is on Monday", message="m-2")))

    (entry,) = _room_points(client, ROOM_A)
    assert entry["access_count"] == 1 and len(client.named("upsert")) == 1


def test_the_same_words_in_another_room_are_that_rooms_own_entry():
    client = FakeQdrant()
    field = rooms(adapter(client))
    run(field.write(_entry(ROOM_A, "the launch is on Monday")))
    run(field.write(_entry(ROOM_B, "the launch is on Monday")))

    assert len(_room_points(client, ROOM_A)) == 1 and len(_room_points(client, ROOM_B)) == 1


def test_a_summary_is_kept_as_its_kind():
    client = FakeQdrant()
    run(rooms(adapter(client)).write(_entry(ROOM_A, "We agreed Monday.", kind=KIND_SUMMARY, key="summary")))

    assert _room_points(client, ROOM_A)[0]["kind"] == KIND_SUMMARY


# ── a room's reads ────────────────────────────────────────────────────────────

def test_a_rooms_search_returns_its_own_entries_and_no_other(seeded):
    _, _, field = seeded

    found = run(field.search(ROOM_A, "launch plan", 10))

    assert [row["value"] for row in found] == [f"launch plan {SECRET} in room a"]
    assert all(SECRET not in row["value"] for row in run(field.search(ROOM_B, "launch plan", 10)))
    assert run(field.search("5d1c2f9e-0000-4000-8000-0000000000ff", "launch plan", 10)) == []


def test_a_rooms_search_sends_no_query_telemetry(seeded, monkeypatch):
    from core.observability import substrate_metrics

    sent = []
    monkeypatch.setattr(substrate_metrics, "record_substrate_search_nowait", lambda **kwargs: sent.append(kwargs))
    run(seeded[2].search(ROOM_A, "launch plan", 10))

    assert sent == []


def test_a_rooms_stability_counts_its_own_entries(seeded):
    stats = run(seeded[2].stability(ROOM_A))

    assert (stats["pattern_count"], stats["active_patterns"]) == (1, 1) and stats["avg_strength"] > 0


# ── every other read: none returns a room's entry ─────────────────────────────

READS = {
    "a Mission's query": lambda inner: inner.query(MISSION_FIELD, "launch plan", agent_id=3),
    "a query naming the room's id as a field": lambda inner: inner.query(ROOM_A, "launch plan", agent_id=3),
    "the workspace recall": lambda inner: inner.query_workspace(WS, "launch plan", 3),
    "the Mission field's view": lambda inner: inner.get_patterns(MISSION_FIELD),
    "the view naming the room's id": lambda inner: inner.get_patterns(ROOM_A),
    "the workspace view": lambda inner: inner.get_workspace_patterns(WS),
    "the Mission export": lambda inner: inner.export_workspace(WS),
    "the stability naming the room's id": lambda inner: inner.measure_stability(ROOM_A),
    "the field's existence naming the room's id": lambda inner: inner.context_exists(ROOM_A),
}


async def _scrolled(inner: Any) -> list:
    return [line async for page in inner.scroll_workspace(WS) for line in page]


@pytest.mark.parametrize("read", sorted(READS))
def test_no_read_by_a_field_or_a_workspace_returns_a_rooms_entry(seeded, read):
    _, inner, _ = seeded

    assert SECRET not in repr(run(READS[read](inner)))


def test_the_workspace_scroll_returns_its_missions_patterns_only(seeded):
    lines = run(_scrolled(seeded[1]))

    assert [line["value"] for line in lines] == ["launch plan for the shop"]


def test_the_room_id_names_no_field_to_any_other_read(seeded):
    _, inner, _ = seeded

    assert run(inner.context_exists(ROOM_A)) is False
    assert run(inner.measure_stability(ROOM_A))["pattern_count"] == 0


@pytest.mark.parametrize("change", ["destroy the room's id as a field", "archive the Mission's field",
                                    "erase a person's patterns"])
def test_nothing_that_writes_by_a_field_or_a_workspace_touches_a_rooms_entry(seeded, change):
    client, inner, _ = seeded
    before = _room_points(client, ROOM_A)
    action = {"destroy the room's id as a field": lambda: inner.destroy_context(ROOM_A),
              "archive the Mission's field": lambda: inner.archive_into_workspace(MISSION_FIELD, WS),
              "erase a person's patterns": lambda: inner.erase_subject(WS, "user:7")}[change]
    run(action())

    assert _room_points(client, ROOM_A) == before


# ── a workspace's erase, export and move ──────────────────────────────────────

def test_a_workspaces_erase_deletes_its_rooms_entries_and_no_other_workspaces(seeded):
    client, inner, _ = seeded

    erased = run(inner.erase_workspace(WS))

    assert erased == 3
    assert [p["room_id"] for p in client.payloads()] == [ROOM_AWAY]


def test_a_workspaces_export_carries_its_rooms_entries_after_its_missions(seeded):
    _, inner, _ = seeded

    lines = run(export_with_rooms(inner, WS))

    assert lines[0]["value"] == "launch plan for the shop" and "room_id" not in lines[0]
    assert sorted((line["room_id"], line["kind"]) for line in lines[1:]) == [(ROOM_A, KIND_FINDING),
                                                                              (ROOM_B, KIND_FINDING)]
    assert not {"field_id", "workspace_id", "subject_id", "content_hash"} & set(lines[1])


def test_the_gdpr_export_reads_the_rooms_entries_with_the_missions(seeded, monkeypatch):
    from services import gdpr_service

    _, inner, _ = seeded
    monkeypatch.setattr(config, "QDRANT_URL", "http://qdrant.invalid:6333", raising=False)
    monkeypatch.setattr(vector_field, "VectorFieldSharedContext", lambda: inner)

    lines = gdpr_service._export_field_memory(WS)

    assert {line.get("room_id") for line in lines} == {None, ROOM_A, ROOM_B}


def test_a_workspaces_move_carries_its_rooms_entries_after_its_missions(seeded, monkeypatch):
    from services.workspace_move import memory as move_memory

    _, inner, _ = seeded
    monkeypatch.setattr(vector_field, "VectorFieldSharedContext", lambda: inner)

    async def lines() -> list:
        return [line async for page in move_memory.field_pages(WS) for line in page]

    moved = run(lines())

    assert moved[0]["field_id"] == MISSION_FIELD
    assert sorted(line["room_id"] for line in moved[1:]) == [ROOM_A, ROOM_B]


# ── deleting a room's field ───────────────────────────────────────────────────

def test_deleting_a_rooms_field_deletes_its_entries_only(seeded):
    client, _, field = seeded

    assert run(field.delete(ROOM_A)) == 1
    assert _room_points(client, ROOM_A) == [] and len(_room_points(client, ROOM_B)) == 1
    assert [p for p in client.payloads() if p.get("field_id") == MISSION_FIELD]


@pytest.mark.parametrize("call, work", [("delete", lambda f: f.delete(ROOM_A)),
                                        ("scroll", lambda f: f.has_entries(ROOM_A))],
                         ids=["a delete", "the has-entries read"])
def test_a_store_that_does_not_answer_raises(call, work):
    client = FakeQdrant(fail={call})

    with pytest.raises(StoreDown):
        run(work(rooms(adapter(client))))


# ── a Mission's field, with room entries beside it ────────────────────────────

def test_a_missions_field_writes_reads_and_exports_as_before_beside_room_entries(seeded):
    client, inner, _ = seeded
    run(inner.inject(MISSION_FIELD, "pricing", "launch plan prices", agent_id=3, provenance={"workspace_id": WS}))

    mission = [p for p in client.payloads() if p.get("field_id") == MISSION_FIELD]
    assert len(mission) == 2 and all(set(p) == MISSION_KEYS for p in mission)
    found = run(inner.query(MISSION_FIELD, "launch plan", agent_id=3))
    assert sorted(row["value"] for row in found) == ["launch plan for the shop", "launch plan prices"]
    assert [c["filter"].must[0].key for c in client.named("query_points")] == ["field_id"]
    assert sorted(line["key"] for line in run(inner.export_workspace(WS))) == ["launch", "pricing"]
