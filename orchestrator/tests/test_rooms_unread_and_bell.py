"""Issue #1806: persistent room read watermarks (``last_read_at``), batched ``unreadCount``, and
Notification Bell emission for room ``@mentions``.

Real Postgres, the real routers and permission gate (``tests/helpers_prd289_rooms.py``).
"""
from __future__ import annotations

import importlib.util
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import event, text

from api import notifications as notifications_api
from api import rooms as rooms_api
from api import rooms_members as rooms_members_api
from config import config
from core.auth.hybrid import get_request_context_hybrid
from core.database.database import get_db
from core.models.rooms import MEMBER_ROLE_MEMBER, ChatMember
from services.notification_events import room_mention
from services.rooms import members
from services.rooms.access import ROOM_NOT_FOUND
from services.rooms.messages import save_room_message
from tests.helpers_prd289_rooms import (  # noqa: F401 - fixtures used by name
    as_, clerk_ctx, count, db_session, make_room, rooms_on, settle, world,
)

FIXTURES = (db_session, rooms_on, world)
ORCH = Path(__file__).resolve().parents[1]
MIGRATION = ORCH / "alembic" / "versions" / "rooms_member_last_read_at_20261210.py"
NOTIF_REVISION = ORCH / "alembic" / "versions" / "prd128_notifications.py"
READ_CODES = {
    "ed": 200, "vic": 200, "watcher": 200,
    "outsider": 404, "boss": 404, "stranger": 404,
    "server_key": 403, "widget_key": 403, "departed": 403,
}


def _load_module(path: Path):
    spec = importlib.util.spec_from_file_location(f"mod_{path.stem}_{uuid.uuid4().hex[:6]}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _ensure_notifications_table(db) -> None:
    exists = db.execute(text("SELECT to_regclass('notifications') IS NOT NULL")).scalar()
    if exists:
        return
    mod = _load_module(NOTIF_REVISION)
    stmts: list[str] = []
    mod.op = NS(execute=stmts.append)
    mod.upgrade()
    for stmt in stmts:
        db.execute(text(stmt))


def _bell_client(world, who: str) -> TestClient:
    who_obj = getattr(world, who)
    ws = world.away if who == "stranger" else world.home
    ctx = clerk_ctx(ws, who_obj)
    app = FastAPI()
    app.include_router(rooms_api.router)
    app.include_router(rooms_members_api.router)
    app.include_router(notifications_api.router)
    app.dependency_overrides[get_request_context_hybrid] = lambda: ctx
    app.dependency_overrides[get_db] = lambda: world.db
    return TestClient(app)


def _rooms_by_id(world, who: str) -> dict:
    res = as_(world, who).get("/api/rooms")
    assert res.status_code == 200, res.text
    return {room["id"]: room for room in res.json()["rooms"]}


def _column_info(db):
    return db.execute(text(
        "SELECT data_type, is_nullable FROM information_schema.columns "
        "WHERE table_name = 'chat_members' AND column_name = 'last_read_at'"
    )).first()


# --------------------------------------------------------------------------- migration


def test_migration_upgrade_downgrade_and_idempotency(db_session):
    mod = _load_module(MIGRATION)
    assert mod.revision == "rooms_member_last_read_at_20261210"
    assert mod.down_revision == "prd297_w3_room_kind_crews_20261210"
    assert "last_read_at" in ChatMember.__table__.columns
    assert ChatMember.__table__.columns["last_read_at"].nullable is True

    mod.op = NS(execute=lambda sql: db_session.execute(text(sql)))
    mod.downgrade()
    assert _column_info(db_session) is None

    mod.upgrade()
    assert _column_info(db_session) == ("timestamp with time zone", "YES")

    # Idempotent re-run succeeds without error.
    mod.upgrade()
    assert _column_info(db_session) == ("timestamp with time zone", "YES")


# --------------------------------------------------------------------------- POST /api/rooms/{id}/read


@pytest.mark.parametrize("caller, code", sorted(READ_CODES.items()))
def test_who_reaches_mark_room_read(world, caller, code):
    res = as_(world, caller).post(f"/api/rooms/{world.room.id}/read")

    assert res.status_code == code, res.text
    if code == 200:
        body = res.json()
        assert body["roomId"] == str(world.room.id)
        assert body["lastReadAt"] is not None
    elif code == 404:
        assert res.json()["detail"] == ROOM_NOT_FOUND


def test_mark_room_read_is_404_when_rooms_disabled(world, monkeypatch):
    monkeypatch.setattr(config, "ROOMS_ENABLED", False)
    res = as_(world, "ed").post(f"/api/rooms/{world.room.id}/read")
    assert (res.status_code, res.json()["detail"]) == (404, "Not found")


def test_mark_room_read_sets_only_callers_watermark_monotonically(world):
    future = datetime.now(timezone.utc) + timedelta(hours=2)
    world.db.execute(
        text("UPDATE chat_members SET last_read_at = :ts WHERE chat_id = :c AND user_id = :u"),
        {"ts": future, "c": world.room.id, "u": world.ed.pk},
    )
    settle(world.db)

    res = as_(world, "ed").post(f"/api/rooms/{world.room.id}/read")
    assert res.status_code == 200
    stored_ed = world.db.execute(
        text("SELECT last_read_at FROM chat_members WHERE chat_id = :c AND user_id = :u AND left_at IS NULL"),
        {"c": world.room.id, "u": world.ed.pk},
    ).scalar_one()
    stored_vic = world.db.execute(
        text("SELECT last_read_at FROM chat_members WHERE chat_id = :c AND user_id = :u AND left_at IS NULL"),
        {"c": world.room.id, "u": world.vic.pk},
    ).scalar_one()
    assert stored_ed == future
    assert stored_vic is None


# --------------------------------------------------------------------------- batched unreadCount


def test_unread_count_excludes_own_messages_and_pre_join_history(world):
    # Backdate a message before vic's membership created_at.
    old = save_room_message(world.db, world.room, [{"type": "text", "text": "before join"}],
                            author_user_id=world.ed.pk)
    world.db.execute(text("UPDATE messages SET created_at = :t WHERE id = :id"),
                     {"t": datetime(2019, 1, 1, 0, 0), "id": old.id})
    # Two messages after join: one by ed, one by agent scout, plus one by vic herself.
    save_room_message(world.db, world.room, [{"type": "text", "text": "from ed"}], author_user_id=world.ed.pk)
    save_room_message(world.db, world.room, [{"type": "text", "text": "from scout"}], author_agent_id=world.scout)
    save_room_message(world.db, world.room, [{"type": "text", "text": "from vic"}], author_user_id=world.vic.pk)
    settle(world.db)

    vic_rooms = _rooms_by_id(world, "vic")
    ed_rooms = _rooms_by_id(world, "ed")
    assert vic_rooms[str(world.room.id)]["unreadCount"] == 2  # ed + scout; not own, not pre-join
    assert ed_rooms[str(world.room.id)]["unreadCount"] == 2  # scout + vic; not own

    # Vic marks room read -> her unreadCount drops to 0; ed's stays 2.
    assert as_(world, "vic").post(f"/api/rooms/{world.room.id}/read").status_code == 200
    assert _rooms_by_id(world, "vic")[str(world.room.id)]["unreadCount"] == 0
    assert _rooms_by_id(world, "ed")[str(world.room.id)]["unreadCount"] == 2

    # A new message after mark-read increments vic's unreadCount to 1.
    later = save_room_message(world.db, world.room, [{"type": "text", "text": "after read"}],
                              author_user_id=world.ed.pk)
    world.db.execute(text("UPDATE messages SET created_at = :t WHERE id = :id"),
                     {"t": datetime.utcnow() + timedelta(seconds=5), "id": later.id})
    settle(world.db)
    assert _rooms_by_id(world, "vic")[str(world.room.id)]["unreadCount"] == 1


def test_list_rooms_unread_counts_uses_constant_query_count(world):
    extra_rooms = []
    for idx in range(5):
        rm = make_room(world.db, world.home, world.ed.pk, title=f"Batch {idx}")
        members.add_member(world.db, rm, user_id=world.vic.pk, role=MEMBER_ROLE_MEMBER, added_by_user_id=world.ed.pk)
        save_room_message(world.db, rm, [{"type": "text", "text": f"hi {idx}"}], author_user_id=world.ed.pk)
        extra_rooms.append(rm)
    settle(world.db)

    engine = world.db.get_bind()

    def _count_queries(limit: int) -> tuple[int, list]:
        queries: list[str] = []

        def _track(_conn, _cursor, statement, *_args):
            queries.append(statement)

        event.listen(engine, "before_cursor_execute", _track)
        try:
            res = as_(world, "vic").get("/api/rooms", params={"limit": limit})
            assert res.status_code == 200
            return len(queries), res.json()["rooms"]
        finally:
            event.remove(engine, "before_cursor_execute", _track)

    # Warm up once (permission/user cache), then compare 1 room vs 6+ rooms.
    assert as_(world, "vic").get("/api/rooms", params={"limit": 1}).status_code == 200
    q_one, rooms_one = _count_queries(1)
    q_many, rooms_many = _count_queries(20)
    assert len(rooms_one) == 1
    assert len(rooms_many) >= 6
    assert q_many == q_one
    unread_by_title = {r["title"]: r["unreadCount"] for r in rooms_many}
    assert all(unread_by_title[f"Batch {idx}"] == 1 for idx in range(5))


# --------------------------------------------------------------------------- bell notifications on @mentions


def test_room_mention_emits_bell_notification_respecting_mute_self_and_isolation(world, monkeypatch):
    _ensure_notifications_table(world.db)
    settle(world.db)
    monkeypatch.setattr(room_mention, "deliver_later", lambda _ev: None)

    # Watcher mutes the room; vic stays unmuted.
    watcher_m = members.person_membership(world.db, world.room.id, world.watcher.pk)
    members.set_muted(world.db, watcher_m, True)
    settle(world.db)

    # Ed mentions vic twice, watcher (muted), and himself (author).
    res = as_(world, "ed").post(
        f"/api/rooms/{world.room.id}/messages",
        json={
            "content": "Hey @Vic @Watcher please review the release checklist",
            "mentions": [
                {"type": "user", "id": world.vic.pk},
                {"type": "user", "id": world.vic.pk},
                {"type": "user", "id": world.watcher.pk},
                {"type": "user", "id": world.ed.pk},
            ],
        },
    )
    assert res.status_code == 201, res.text

    # Vic sees exactly 1 bell row pointing to the room.
    vic_bell = _bell_client(world, "vic").get("/api/notifications").json()
    assert vic_bell["total"] == 1
    row = vic_bell["notifications"][0]
    assert row["event_type"] == "room_mention"
    assert row["link_type"] == "room"
    assert row["link_id"] == str(world.room.id)
    assert row["title"] == "Ed mentioned you in Launch"
    assert "release checklist" in (row["message"] or "")
    assert row["agent_id"] is None

    # Watcher (muted), Ed (self-mention), Outsider (non-member), Stranger (other workspace) see 0.
    for other in ("watcher", "ed", "outsider", "stranger"):
        other_bell = _bell_client(world, other).get("/api/notifications").json()
        assert other_bell["total"] == 0, other


def test_agent_message_mentioning_person_emits_bell_notification_with_agent_metadata(world):
    _ensure_notifications_table(world.db)
    settle(world.db)

    save_room_message(
        world.db,
        world.room,
        [{"type": "text", "text": "@Vic deployment is ready for sign-off"}],
        author_agent_id=world.scout,
        mentions=[{"type": "user", "id": world.vic.pk}],
    )
    settle(world.db)

    vic_bell = _bell_client(world, "vic").get("/api/notifications").json()
    assert vic_bell["total"] == 1
    row = vic_bell["notifications"][0]
    assert (row["event_type"], row["link_type"], row["link_id"]) == ("room_mention", "room", str(world.room.id))
    assert row["title"] == "Scout mentioned you in Launch"
    assert (row["agent_id"], row["agent_name"]) == (world.scout, "Scout")
    assert "deployment is ready" in (row["message"] or "")
