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
* an entry names the person whose turn wrote it, from the room's mark alone (``asker_id``);
* a room's field holds at most ``config.ROOM_FIELD_MAX_ENTRIES``: decayed entries go first, then the weakest
  (oldest first on a tie), never the room's current summary;
* an entry decayed below the archival line does not count as an entry (``has_entries``), as a read drops it;
* a room's search does not write its words to the log; a Mission's query still does;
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
    assert {c["field"] for c in client.named("create_payload_index")} == {"room_id", "room_workspace_id", "asker_id"}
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


# ── who asked for an entry (F2) ───────────────────────────────────────────────

def test_an_entry_names_the_asker_of_the_rooms_mark_and_no_one_without_it():
    from core.security.room_turn import RoomTurn, room_turn

    client = FakeQdrant()
    field = rooms(adapter(client))
    with room_turn(RoomTurn(room_id=ROOM_A, workspace_id=WS, asker_id=9, agent_id=42)):
        run(field.write(_entry(ROOM_A, "asked for by nine")))
        run(field.write(_entry(ROOM_B, "a room the mark does not name")))
    run(field.write(_entry(ROOM_A, "no mark at all")))

    asker = {p["value"]: p["asker_id"] for p in client.payloads()}
    assert asker == {"asked for by nine": 9, "a room the mark does not name": None, "no mark at all": None}


def test_a_persons_entries_are_deleted_by_workspace_and_asker():
    from core.security.room_turn import RoomTurn, room_turn

    client = FakeQdrant()
    field = rooms(adapter(client))
    for room, asker, workspace in ((ROOM_A, 9, WS), (ROOM_B, 9, WS), (ROOM_A, 8, WS), (ROOM_AWAY, 9, AWAY)):
        with room_turn(RoomTurn(room_id=room, workspace_id=workspace, asker_id=asker)):
            run(field.write(_entry(room, f"{room} {asker}", workspace=workspace)))

    assert run(field.delete_asked_by(WS, 9)) == 2
    assert sorted((p["room_id"], p["asker_id"]) for p in client.payloads()) == [(ROOM_A, 8), (ROOM_AWAY, 9)]


# ── the cap (F4) ──────────────────────────────────────────────────────────────

LONG_AGO = "2020-01-01T00:00:00+00:00"


def _set(client: FakeQdrant, value: str, **payload: Any) -> None:
    (point,) = [p for p in client.points.values() if p.payload["value"] == value]
    point.payload = {**point.payload, **payload}


def _values(client: FakeQdrant, room: str) -> list:
    return sorted(p["value"] for p in _room_points(client, room))


@pytest.fixture
def capped(monkeypatch):
    """Room A's field capped at three, holding three entries."""
    monkeypatch.setattr(config, "ROOM_FIELD_MAX_ENTRIES", 3)
    client = FakeQdrant()
    field = rooms(adapter(client))
    for n in range(3):
        run(field.write(_entry(ROOM_A, f"entry {n}")))
    return client, field


def test_at_the_cap_a_decayed_entry_goes_before_any_other(capped):
    client, field = capped
    _set(client, "entry 2", last_accessed=LONG_AGO, strength=0.01)

    run(field.write(_entry(ROOM_A, "entry 3")))

    assert _values(client, ROOM_A) == ["entry 0", "entry 1", "entry 3"]


def test_at_the_cap_the_weakest_goes_oldest_first_on_a_tie(capped):
    client, field = capped
    seen = _room_points(client, ROOM_A)[0]["last_accessed"]  # one age for all: the tie is on strength alone
    _set(client, "entry 0", strength=0.9, created_at="2026-01-03T00:00:00+00:00", last_accessed=seen)
    _set(client, "entry 1", strength=0.5, created_at="2026-01-02T00:00:00+00:00", last_accessed=seen)
    _set(client, "entry 2", strength=0.5, created_at="2026-01-01T00:00:00+00:00", last_accessed=seen)

    run(field.write(_entry(ROOM_A, "entry 3")))

    assert _values(client, ROOM_A) == ["entry 0", "entry 1", "entry 3"]


def test_at_the_cap_the_rooms_current_summary_is_never_removed(capped):
    client, field = capped
    _set(client, "entry 0", kind=KIND_SUMMARY, strength=0.05, created_at="2026-01-02T00:00:00+00:00")
    _set(client, "entry 1", kind=KIND_SUMMARY, strength=0.06, created_at="2026-01-01T00:00:00+00:00")
    _set(client, "entry 2", strength=0.9)

    run(field.write(_entry(ROOM_A, "entry 3")))

    assert _values(client, ROOM_A) == ["entry 0", "entry 2", "entry 3"]


def test_below_the_cap_nothing_is_removed_and_one_count_is_made(capped, monkeypatch):
    client, field = capped
    monkeypatch.setattr(config, "ROOM_FIELD_MAX_ENTRIES", 5)
    client.calls.clear()

    run(field.write(_entry(ROOM_A, "entry 3")))

    assert len(_room_points(client, ROOM_A)) == 4 and len(client.named("count")) == 1
    assert client.named("delete") == []


def test_the_cap_is_one_rooms_alone(capped):
    client, field = capped
    run(field.write(_entry(ROOM_B, "room b keeps its own")))

    assert len(_room_points(client, ROOM_A)) == 3 and len(_room_points(client, ROOM_B)) == 1


# ── decayed entries are no entries (F5) ───────────────────────────────────────

def test_a_room_whose_entries_have_all_decayed_has_no_entries():
    client = FakeQdrant()
    field = rooms(adapter(client))
    run(field.write(_entry(ROOM_A, "long forgotten")))
    _set(client, "long forgotten", last_accessed=LONG_AGO, strength=0.01)

    assert run(field.has_entries(ROOM_A)) is False
    assert run(field.search(ROOM_A, "long forgotten", 5)) == []


# ── a room's words stay out of the log (F8) ───────────────────────────────────

def test_a_rooms_search_does_not_log_its_words_and_a_missions_query_still_does(seeded, caplog):
    import logging

    _, inner, field = seeded
    caplog.set_level(logging.INFO, logger=vector_field.logger.name)

    run(field.search(ROOM_A, f"launch plan {SECRET}", 10))
    room_lines = [r.getMessage() for r in caplog.records if r.name == vector_field.logger.name]
    caplog.clear()
    run(inner.query(MISSION_FIELD, "launch plan missionwords", agent_id=3))
    mission_lines = [r.getMessage() for r in caplog.records if r.name == vector_field.logger.name]

    assert room_lines and not any(SECRET in line or "launch plan" in line for line in room_lines)
    assert any("missionwords" in line for line in mission_lines)


# ── one RoomField per process: its indexes made once (F9a) ────────────────────

def test_the_turns_rooms_field_is_one_instance_and_makes_its_indexes_once(monkeypatch):
    from types import SimpleNamespace as NS

    from modules.context import factory
    from services.rooms import field as room_field_service

    client = FakeQdrant()
    inner = adapter(client)
    monkeypatch.setattr(config, "QDRANT_URL", "http://qdrant.invalid:6333", raising=False)
    monkeypatch.setattr(factory, "get_shared_context", lambda: NS(_inner=inner))
    monkeypatch.setattr(room_field_service, "_shared", [])

    first, second = room_field_service.shared_room_field(), room_field_service.shared_room_field()
    run(first.write(_entry(ROOM_A, "one")))
    run(second.write(_entry(ROOM_A, "two")))

    assert first is second
    assert len(client.named("create_payload_index")) == 3
