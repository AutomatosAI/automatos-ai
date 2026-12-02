"""PRD-289 Wave 1 (US-110): a room's changes write audit rows, and never a message's text.

Making a room, adding a member, removing one, leaving (with the hand-over it causes), renaming and
deleting each write one ``audit_logs`` row: the person who acted, the action, the room as the resource,
and who or which agent joined or went in ``details``. A refused change writes none. Posting writes none,
and no row anywhere holds a message's text. A change whose row cannot be written is rolled back whole
and answered 503.

Real Postgres, the real routers and permission gate (``tests/helpers_prd289_rooms.py``).
"""
from __future__ import annotations

import json

import pytest
from sqlalchemy import text

from core.workspaces.audit import AuditService
from services.rooms.audit import NOT_SAVED
from tests.helpers_prd289_rooms import (  # noqa: F401 - fixtures used by name
    agent, as_, count, db_session, rooms_on, settle, world,
)

FIXTURES = (db_session, rooms_on, world)
_SQL = text("SELECT action, user_id, resource_type, resource_id, resource_name, details FROM audit_logs "
            "WHERE workspace_id = CAST(:w AS uuid) AND action LIKE 'room:%' ORDER BY id")


def _rows(world):
    return world.db.execute(_SQL, {"w": str(world.home)}).fetchall()


def _only(world):
    rows = _rows(world)
    assert len(rows) == 1, rows
    return rows[0]


def test_making_a_room_writes_who_made_it_and_its_first_members(world):
    made = as_(world, "ed").post("/api/rooms", json={
        "title": "Plans", "members": [{"type": "user", "id": world.vic.pk}, {"type": "agent", "id": world.scout}]}).json()

    row = _only(world)
    assert (row.action, row.user_id, row.resource_type, row.resource_id, row.resource_name) == (
        "room:created", world.ed.pk, "room", made["id"], "Plans")
    assert row.details == {"roomKind": "channel", "members": [
        {"type": "user", "id": world.ed.pk, "role": "owner"}, {"type": "user", "id": world.vic.pk, "role": "member"},
        {"type": "agent", "id": world.scout, "role": "member"}]}


def test_adding_and_removing_write_who_acted_and_who_joined_or_went(world):
    helper = agent(world.db, world.home, "Helper")
    settle(world.db)

    as_(world, "boss").post(f"/api/rooms/{world.room.id}/members", json={"type": "agent", "id": helper})
    as_(world, "ed").delete(f"/api/rooms/{world.room.id}/members", params={"type": "user", "id": world.vic.pk})

    added, removed = _rows(world)
    assert (added.action, added.user_id, added.resource_id) == ("room:member_added", world.boss.pk, str(world.room.id))
    assert added.details == {"member": {"type": "agent", "id": helper, "role": "member"}}
    assert (removed.action, removed.user_id) == ("room:member_removed", world.ed.pk)
    assert removed.details == {"member": {"type": "user", "id": world.vic.pk}, "newOwnerUserId": None}


def test_leaving_writes_the_member_and_the_new_owner(world):
    as_(world, "ed").post(f"/api/rooms/{world.room.id}/leave")

    row = _only(world)
    assert (row.action, row.user_id) == ("room:member_left", world.ed.pk)
    assert row.details == {"member": {"type": "user", "id": world.ed.pk}, "newOwnerUserId": world.vic.pk}


def test_renaming_and_deleting_are_written_and_the_row_outlives_the_room(world):
    room_id = world.room.id  # read before the row is deleted: the expired object cannot load it after
    as_(world, "ed").patch(f"/api/rooms/{room_id}", json={"title": "Launch day"})
    as_(world, "boss").delete(f"/api/rooms/{room_id}")

    renamed, deleted = _rows(world)
    assert (renamed.action, renamed.user_id, renamed.details) == (
        "room:renamed", world.ed.pk, {"from": "Launch", "to": "Launch day"})
    assert (deleted.action, deleted.user_id, deleted.resource_id) == ("room:deleted", world.boss.pk, str(room_id))
    assert count(world.db, "SELECT count(*) FROM chats WHERE id = :c", c=world.room.id) == 0


def test_a_refused_change_and_a_post_write_no_row_and_no_row_holds_a_messages_text(world):
    as_(world, "ed").post(f"/api/rooms/{world.room.id}/members", json={"type": "user", "id": world.stranger.pk})
    as_(world, "vic").patch(f"/api/rooms/{world.room.id}", json={"title": "Mine"})
    as_(world, "ed").post(f"/api/rooms/{world.room.id}/messages", json={"content": "the secret launch date"})

    assert _rows(world) == []
    as_(world, "ed").post(f"/api/rooms/{world.room.id}/leave")
    assert all("secret" not in json.dumps(row.details) for row in _rows(world))
    assert count(world.db, "SELECT count(*) FROM audit_logs WHERE workspace_id = CAST(:w AS uuid) "
                 "AND details::text LIKE '%secret%'", w=str(world.home)) == 0


@pytest.mark.parametrize("change", [
    lambda w: as_(w, "ed").post("/api/rooms", json={"title": "Unsaved"}),
    lambda w: as_(w, "ed").post(f"/api/rooms/{w.room.id}/members", json={"type": "user", "id": w.outsider.pk}),
    lambda w: as_(w, "ed").post(f"/api/rooms/{w.room.id}/leave"),
    lambda w: as_(w, "ed").patch(f"/api/rooms/{w.room.id}", json={"title": "Unsaved"}),
    lambda w: as_(w, "ed").delete(f"/api/rooms/{w.room.id}"),
], ids=["create", "add", "leave", "rename", "delete"])
def test_a_change_whose_row_cannot_be_written_is_rolled_back_whole(world, monkeypatch, change):
    def _failed(self, *args, **kwargs):
        self.db.rollback()  # what AuditService.log does when its write fails
        return None

    monkeypatch.setattr(AuditService, "log", _failed)
    before = _shown_state(world)

    answer = change(world)

    assert (answer.status_code, answer.json()["detail"]) == (503, NOT_SAVED)
    assert _shown_state(world) == before


def _shown_state(world):
    db = world.db
    return (
        count(db, "SELECT count(*) FROM chats WHERE workspace_id = CAST(:w AS uuid) AND kind = 'room'", w=str(world.home)),
        count(db, "SELECT count(*) FROM chat_members WHERE workspace_id = CAST(:w AS uuid) AND left_at IS NULL",
              w=str(world.home)),
        count(db, "SELECT count(*) FROM chats WHERE workspace_id = CAST(:w AS uuid) AND title IN ('Launch', 'Unsaved')",
              w=str(world.home)),
    )
