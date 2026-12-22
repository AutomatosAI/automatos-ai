"""PRD-293 US-113 (D31): an owner or admin sets where a workspace event goes, from Settings → Notifications.

``PUT`` and ``GET /api/notification-preferences`` on Postgres through a ``TestClient``, as
``test_prd266_push_preferences.py`` does. Proven here:

* An admin's save of "Heartbeat complete" to Slack writes the workspace's row (``user_id IS NULL``), and the
  dispatcher's plan for a heartbeat raised with no person then sends it to Slack.
* An editor's same save is refused (403, with the sentence) and writes nothing.
* An editor's save of a person's event (Mission complete) writes their own row, as before.
* A request mixing both is refused whole for an editor: nothing is half saved. An admin's writes each part
  where it belongs.
* An editor may send a workspace event's rows back exactly as stored beside a push switch (the phone app
  does): that is no change, and their push row is saved.
* The read shows a workspace event's workspace row, not the person's leftover row for it.

CI's test database has no ``notification_preferences`` or ``notifications``, so the fixture runs the real
``prd128_notifications`` revision's DDL inside the test's transaction, which is rolled back with it.
"""
from __future__ import annotations

import importlib.util
import os
import sys
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from sqlalchemy import text

# Blessed preamble: dummy POSTGRES_* satisfies the config import chain when the suite's
# own environment does not set it (CI does, and these defaults never override it).
os.environ.setdefault("POSTGRES_USER", "test")
os.environ.setdefault("POSTGRES_PASSWORD", "test")
os.environ.setdefault("POSTGRES_HOST", "127.0.0.1")
os.environ.setdefault("POSTGRES_PORT", "59432")
os.environ.setdefault("POSTGRES_DB", "test")

ORCH = Path(__file__).resolve().parents[1]
if str(ORCH) not in sys.path:
    sys.path.insert(0, str(ORCH))

from core.services.notification_dispatcher import NotificationDispatcher, _Notice  # noqa: E402
from core.services.notification_preference_scope import WORKSPACE_EVENTS_REFUSED  # noqa: E402

PREFERENCES = "/api/notification-preferences"
PREFERENCES_REVISION = ORCH / "alembic" / "versions" / "prd128_notifications.py"


# --------------------------------------------------------------------------- fixtures


@pytest.fixture
def db_session(test_engine):
    """The suite's transactional session, joined by SAVEPOINT (overrides conftest's here): the PUT commits."""
    from sqlalchemy.orm import Session

    connection = test_engine.connect()
    transaction = connection.begin()
    session = Session(bind=connection, join_transaction_mode="create_savepoint")
    yield session
    session.close()
    transaction.rollback()
    connection.close()


def _settle(db) -> None:
    db.commit()


def _revision_statements(path: Path) -> list:
    spec = importlib.util.spec_from_file_location(f"revision_{path.stem}", path)
    revision = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(revision)
    statements: list = []
    revision.op = SimpleNamespace(execute=statements.append)
    revision.upgrade()
    return statements


@pytest.fixture(autouse=True)
def preferences_table(db_session):
    for statement in _revision_statements(PREFERENCES_REVISION):
        db_session.execute(text(statement))
    _settle(db_session)


@pytest.fixture
def ws(seed_workspace, db_session) -> uuid.UUID:
    workspace_id = uuid.UUID(seed_workspace())
    _settle(db_session)
    return workspace_id


@pytest.fixture
def make_client(db_session):
    """A client on the preference routes, ``ctx`` standing in for the request context."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from api import notifications
    from core.auth.hybrid import get_request_context_hybrid
    from core.database.database import get_db

    def _make(ctx):
        app = FastAPI()
        app.include_router(notifications.preferences_router)
        app.dependency_overrides[get_db] = lambda: db_session
        app.dependency_overrides[get_request_context_hybrid] = lambda: ctx
        return TestClient(app)

    return _make


def _clerk(db, workspace_id, role):
    """A Clerk caller holding ``role`` in the workspace: ``(client ctx, users.id)``."""
    from core.auth.dependencies import RequestContext, UserContext

    tag = uuid.uuid4().hex[:12]
    email, clerk_id = f"prd293-us113-{tag}@t.test", f"user_prd293us113{tag}"
    pk = db.execute(
        text("INSERT INTO users (username, email, is_active, clerk_user_id) VALUES (:u, :e, true, :c) RETURNING id"),
        {"u": f"prd293-us113-{tag}", "e": email, "c": clerk_id},
    ).scalar()
    db.execute(text("INSERT INTO workspace_members (workspace_id, user_id, role, is_active) "
                    "VALUES (CAST(:ws AS uuid), :uid, :role, true)"),
               {"ws": str(workspace_id), "uid": pk, "role": role})
    _settle(db)
    user = UserContext(id=clerk_id, email=email, clerk_user_id=clerk_id)
    return RequestContext(workspace_id=workspace_id, user=user, auth_type="clerk"), pk


def _row(event_type, destination, enabled=True) -> dict:
    return {"event_type": event_type, "destination": destination, "enabled": enabled, "channel_connection_id": None}


def _rows(db, workspace_id) -> set:
    """Every stored row, ``(user_id, event_type, destination, enabled)``."""
    found = db.execute(text(
        "SELECT user_id, event_type, destination, enabled FROM notification_preferences "
        "WHERE workspace_id = CAST(:ws AS uuid)"), {"ws": str(workspace_id)}).fetchall()
    return {tuple(row) for row in found}


def _put(client, rows):
    return client.put(PREFERENCES, json={"preferences": rows})


def _seed_workspace_row(db, workspace_id, event_type, destination):
    db.execute(text("INSERT INTO notification_preferences (workspace_id, user_id, event_type, destination, enabled) "
                    "VALUES (CAST(:ws AS uuid), NULL, :e, :d, true)"),
               {"ws": str(workspace_id), "e": event_type, "d": destination})
    _settle(db)


# --------------------------------------------------------------------------- a workspace event


def test_an_admins_heartbeat_choice_is_the_workspaces_row_and_the_dispatcher_sends_there(ws, db_session, make_client):
    ctx, _pk = _clerk(db_session, ws, "admin")

    response = _put(make_client(ctx), [_row("heartbeat_complete", "slack")])

    assert response.status_code == 200, response.text
    assert _rows(db_session, ws) == {(None, "heartbeat_complete", "slack", True)}
    notice = _Notice(event_type="heartbeat_complete", title="Heartbeat", message=None, link_type=None, link_id=None,
                     agent_id=None, agent_name=None, status="ok", user_id=None, severity=None)
    with patch.object(NotificationDispatcher, "_load_auto_reporting", lambda self: {}):
        prefs, quiet = NotificationDispatcher(db_session, ws)._plan(notice)
    assert quiet is False
    assert [(p["destination"], p["enabled"]) for p in prefs] == [("slack", True)]


def test_an_editors_heartbeat_choice_is_refused_and_writes_nothing(ws, db_session, make_client):
    ctx, _pk = _clerk(db_session, ws, "editor")

    response = _put(make_client(ctx), [_row("heartbeat_complete", "slack")])

    assert response.status_code == 403
    assert response.json()["detail"] == WORKSPACE_EVENTS_REFUSED
    assert _rows(db_session, ws) == set()


def test_an_editors_own_event_still_writes_their_own_row(ws, db_session, make_client):
    ctx, pk = _clerk(db_session, ws, "editor")

    assert _put(make_client(ctx), [_row("mission_complete", "slack")]).status_code == 200

    assert _rows(db_session, ws) == {(pk, "mission_complete", "slack", True)}


@pytest.mark.parametrize("role, allowed", [("editor", False), ("admin", True)])
def test_a_request_mixing_both_is_refused_whole_for_an_editor_and_split_for_an_admin(
    ws, db_session, make_client, role, allowed,
):
    ctx, pk = _clerk(db_session, ws, role)

    response = _put(make_client(ctx), [_row("mission_complete", "slack"), _row("heartbeat_complete", "slack")])

    if allowed:
        assert response.status_code == 200
        assert _rows(db_session, ws) == {(pk, "mission_complete", "slack", True), (None, "heartbeat_complete", "slack", True)}
    else:
        assert response.status_code == 403
        assert _rows(db_session, ws) == set()


def test_an_editor_may_send_a_workspace_row_back_unchanged_beside_their_push_switch(ws, db_session, make_client):
    _seed_workspace_row(db_session, ws, "question_pending", "in_app")
    ctx, pk = _clerk(db_session, ws, "editor")

    response = _put(make_client(ctx), [_row("question_pending", "push", False), _row("question_pending", "in_app")])

    assert response.status_code == 200, response.text
    assert _rows(db_session, ws) == {(None, "question_pending", "in_app", True), (pk, "question_pending", "push", False)}


# --------------------------------------------------------------------------- the read


def test_the_read_shows_the_workspaces_row_for_a_workspace_event(ws, db_session, make_client):
    _seed_workspace_row(db_session, ws, "heartbeat_complete", "slack")
    ctx, pk = _clerk(db_session, ws, "editor")
    db_session.execute(text("INSERT INTO notification_preferences (workspace_id, user_id, event_type, destination, enabled) "
                            "VALUES (CAST(:ws AS uuid), :uid, 'heartbeat_complete', 'telegram', true)"),
                       {"ws": str(ws), "uid": pk})
    _settle(db_session)

    body = make_client(ctx).get(PREFERENCES).json()

    heartbeat = [(r["destination"], r["enabled"]) for r in body["preferences"] if r["event_type"] == "heartbeat_complete"]
    assert heartbeat == [("slack", True)]
