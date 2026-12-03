"""Shared fixtures for the PRD-289 Wave 1 room route tests (``test_prd289_w1_room_*``).

Real Postgres (the schema ``create_all`` built). The session joins the test's transaction by SAVEPOINT
(the ``test_prd266_editors_answer.py`` fixture): a route's commit reaches the last savepoint only and a
route's rollback cannot take the seed with it; everything rolls back at the end.

The routes run through the real routers (``api/rooms.py``, ``api/rooms_members.py``) and the real
permission gate, which reads the member rows; the caller stands in for the hybrid dependency.

``world`` is two workspaces. In ``home``:

=============  ===============  ==========================================
person         workspace role   in the room ``room``
=============  ===============  ==========================================
``ed``         editor           its owner (made it)
``vic``        viewer           member
``watcher``    editor           viewer
``outsider``   editor           not a member
``boss``       owner            not a member (holds ``rooms:manage``)
``admin``      admin            not a member (holds ``rooms:manage``)
``departed``   editor, left     member, no longer active in the workspace
=============  ===============  ==========================================

and an agent ``scout`` (a member), a second room ``other_room`` (``outsider`` owns it; ``ed`` is not in
it). In ``away``: ``stranger`` (its owner), whose context is ``away``'s, and an agent ``elsewhere``.

``agent_scheduled_tasks`` is raw DDL (alembic prd77 and the columns added after it) that the test schema's
``create_all`` never builds, and a real install always has: a room's delete cancels the room's tasks in it
(``services.rooms.schedules.cancel_the_rooms_tasks``). ``world`` makes a temporary table of the migrations' shape
(``scheduled_tasks_table``), which shadows any real one and goes with the test's transaction. ``watches`` is a
model table: ``create_all`` builds it.
"""
from __future__ import annotations

import json
import uuid
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace as NS
from typing import Any, Optional

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import text

from api.widgets.auth import WidgetAuthContext
from config import config
from core.auth.dependencies import RequestContext, UserContext
from core.auth.hybrid import get_request_context_hybrid
from core.database.database import get_db
from core.models.core import Chat
from core.models.rooms import (
    CHAT_KIND_ROOM, MEMBER_ROLE_MEMBER, MEMBER_ROLE_OWNER, MEMBER_ROLE_VIEWER, ROOM_KIND_CHANNEL,
)
from services.rooms import members

HELLO = [{"type": "text", "text": "hello room"}]
# ``agent_scheduled_tasks`` as the migrations leave it (prd77, calendar_scheduled_board_tasks, prd205_auto_speaks,
# prd268_w3_follow_ups), as a temporary table; the foreign keys are left out.
SCHEDULED_TASKS = """
    CREATE TEMP TABLE agent_scheduled_tasks (
        id SERIAL PRIMARY KEY, workspace_id UUID NOT NULL, created_by_agent_id INTEGER,
        target_agent_id INTEGER, task_type VARCHAR(20) NOT NULL DEFAULT 'one_shot',
        description TEXT NOT NULL, schedule VARCHAR(100) NOT NULL, max_runs INTEGER,
        run_count INTEGER NOT NULL DEFAULT 0, status VARCHAR(20) NOT NULL DEFAULT 'active',
        last_run_at TIMESTAMPTZ, next_run_at TIMESTAMPTZ, last_error TEXT,
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(), updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        created_by_user_id VARCHAR(255), deliver_as VARCHAR(20) NOT NULL DEFAULT 'chat', payload JSONB,
        origin_chat_id UUID, for_user_id INTEGER,
        CONSTRAINT ck_scheduled_task_deliver_as CHECK (deliver_as IN ('chat', 'board_task', 'follow_up')))
"""
FIRST_JOINED = datetime(2020, 1, 1, 9, 0, tzinfo=timezone.utc)  # before any test's own now()


@pytest.fixture
def db_session(test_engine):
    """The suite's transactional session, joined by SAVEPOINT (overrides conftest's where imported)."""
    from sqlalchemy.orm import Session

    connection = test_engine.connect()
    transaction = connection.begin()
    session = Session(bind=connection, join_transaction_mode="create_savepoint")
    yield session
    session.close()
    transaction.rollback()
    connection.close()


def settle(db) -> None:
    """Release the seed's savepoint: a route's rollback never reaches it."""
    db.commit()


def scheduled_tasks_table(db) -> None:
    """A fresh temporary ``agent_scheduled_tasks`` (``SCHEDULED_TASKS``) on ``db``'s connection."""
    db.execute(text("DROP TABLE IF EXISTS pg_temp.agent_scheduled_tasks"))
    db.execute(text(SCHEDULED_TASKS))


@pytest.fixture
def rooms_on(monkeypatch):
    """Rooms switched on, on an edition with many people (CI runs the local edition)."""
    monkeypatch.setattr(config, "ROOMS_ENABLED", True)
    monkeypatch.setattr(config, "AUTH_EDITION", "saas")


def person(db, workspace_id=None, role: Optional[str] = None, *, active: bool = True, name: Optional[str] = None) -> NS:
    """A users row with a Clerk id; a ``role`` member of ``workspace_id`` when a role is given."""
    tag = uuid.uuid4().hex[:12]
    email, clerk_id = f"prd289-rooms-{tag}@example.invalid", f"user_prd289_rooms_{tag}"
    pk = db.execute(text(
        "INSERT INTO users (username, email, name, is_active, clerk_user_id) VALUES (:u, :e, :n, true, :c) RETURNING id"),
        {"u": f"prd289-rooms-{tag}", "e": email, "n": name, "c": clerk_id}).scalar_one()
    if role:
        db.execute(text("INSERT INTO workspace_members (workspace_id, user_id, role, is_active) "
                        "VALUES (CAST(:ws AS uuid), :uid, :role, :active)"),
                   {"ws": str(workspace_id), "uid": pk, "role": role, "active": active})
    return NS(pk=pk, email=email, clerk_id=clerk_id, workspace_id=workspace_id)


def agent(db, workspace_id, name: str = "Scout", *, status: str = "active", configuration: Any = None,
          system: bool = False, slug: Optional[str] = None) -> int:
    """An agents row (``workspace_id`` None and ``system`` for a platform agent)."""
    return db.execute(text(
        "INSERT INTO agents (name, agent_type, workspace_id, status, configuration, is_system_agent, slug) "
        "VALUES (:n, 'custom', CAST(:w AS uuid), :s, CAST(:c AS jsonb), :sys, :slug) RETURNING id"),
        {"n": name, "w": None if workspace_id is None else str(workspace_id), "s": status,
         "c": json.dumps(configuration or {}), "sys": system, "slug": slug}).scalar_one()


def clerk_ctx(workspace_id, someone) -> RequestContext:
    """The context the Clerk lane binds for ``someone`` in ``workspace_id``."""
    user = UserContext(id=someone.clerk_id, email=someone.email, system_role="user", clerk_user_id=someone.clerk_id)
    return RequestContext(workspace_id=workspace_id, user=user, auth_type="clerk")


def server_key_ctx(workspace_id) -> RequestContext:
    """A server key's context (``core.auth.hybrid._resolve_sdk_key_context``)."""
    return RequestContext(workspace_id=workspace_id, user=UserContext(id=f"sdk:{uuid.uuid4()}", system_role="service"),
                          auth_type="sdk_key", api_key_id=str(uuid.uuid4()))


def widget_key_ctx(workspace_id) -> WidgetAuthContext:
    """A widget key's context (``api.widgets.auth``)."""
    return WidgetAuthContext(workspace_id=workspace_id, api_key_id=uuid.uuid4(), permissions=["chat"])


def client(db, ctx) -> TestClient:
    """A client on the room routers, as ``ctx``."""
    from api import rooms, rooms_members

    app = FastAPI()
    app.include_router(rooms.router)
    app.include_router(rooms_members.router)
    app.dependency_overrides[get_request_context_hybrid] = lambda: ctx
    app.dependency_overrides[get_db] = lambda: db
    return TestClient(app)


def make_room(db, workspace_id, owner_pk, title: Optional[str] = None) -> Chat:
    """A room made directly, with its maker as owner."""
    room = Chat(user_id=owner_pk, workspace_id=workspace_id, title=title or f"room-{uuid.uuid4().hex[:8]}",
                kind=CHAT_KIND_ROOM, room_kind=ROOM_KIND_CHANNEL)
    db.add(room)
    db.flush()
    members.add_member(db, room, user_id=owner_pk, role=MEMBER_ROLE_OWNER, added_by_user_id=owner_pk)
    return room


def stagger(db, rows) -> None:
    """Give memberships one after another their own times, in the order given, minutes apart.
    ``created_at`` defaults to ``clock_timestamp()``, so rows added in one transaction keep their order;
    a test still names it, so "oldest first" never rests on how close two inserts were."""
    for minute, row in enumerate(rows):
        db.execute(text("UPDATE chat_members SET created_at = :t WHERE id = :id"),
                   {"t": FIRST_JOINED + timedelta(minutes=minute), "id": row.id})
    db.expire_all()


def _people(db, home, away) -> NS:
    return NS(ed=person(db, home, "editor", name="Ed"), vic=person(db, home, "viewer", name="Vic"),
              watcher=person(db, home, "editor", name="Wat"), outsider=person(db, home, "editor", name="Out"),
              boss=person(db, home, "owner", name="Boss"), admin=person(db, home, "admin", name="Adm"),
              departed=person(db, home, "editor", active=False, name="Gone"),
              stranger=person(db, away, "owner", name="Stranger"))


@pytest.fixture
def world(db_session, seed_workspace, rooms_on) -> NS:
    """The two workspaces, their people, agents and rooms (see the module docstring)."""
    db = db_session
    scheduled_tasks_table(db)
    home, away = uuid.UUID(seed_workspace()), uuid.UUID(seed_workspace())
    w = NS(db=db, home=home, away=away, **vars(_people(db, home, away)))
    w.scout, w.elsewhere = agent(db, home, "Scout"), agent(db, away, "Elsewhere")
    w.room = make_room(db, home, w.ed.pk, title="Launch")
    rows = members.active_members(db, w.room.id)
    for who, role in ((w.vic, MEMBER_ROLE_MEMBER), (w.watcher, MEMBER_ROLE_VIEWER), (w.departed, MEMBER_ROLE_MEMBER)):
        rows.append(members.add_member(db, w.room, user_id=who.pk, role=role, added_by_user_id=w.ed.pk))
    rows.append(members.add_member(db, w.room, agent_id=w.scout, added_by_user_id=w.ed.pk))
    stagger(db, rows)
    w.other_room = make_room(db, home, w.outsider.pk, title="Elsewhere in home")
    settle(db)
    return w


def as_(world, who: str) -> TestClient:
    """A client as one of ``world``'s callers, by name: a person, ``server_key`` or ``widget_key``."""
    if who == "server_key":
        return client(world.db, server_key_ctx(world.home))
    if who == "widget_key":
        return client(world.db, widget_key_ctx(world.home))
    someone = getattr(world, who)
    return client(world.db, clerk_ctx(someone.workspace_id, someone))


def count(db, sql: str, **params) -> int:
    return db.execute(text(sql), params).scalar_one()


__all__ = [
    "HELLO",
    "SCHEDULED_TASKS",
    "agent",
    "as_",
    "clerk_ctx",
    "client",
    "count",
    "db_session",
    "make_room",
    "person",
    "rooms_on",
    "scheduled_tasks_table",
    "server_key_ctx",
    "settle",
    "stagger",
    "widget_key_ctx",
    "world",
]
