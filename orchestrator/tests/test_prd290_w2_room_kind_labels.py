"""PRD-290 Wave 2 (US-201, §5.4) — what a room shows for its kind: ``roomKindLabel``, decided on the server.

* A room of core's kinds answers core's label (``Channel``, ``Stand-up``).
* A room of a module's kind answers the label the module's rooms file gives the kind, in the caller's list and in
  the room itself; still so once the module is off, while its package is stored.
* A module kind whose package the install does not hold shows the kind's own name, the part after ``/``: never the
  whole ``<module id>/<name>``.

Real Postgres (local edition), in a transaction rolled back at the end. The module is added and switched on through
the real module host (Wave 1).
"""
from __future__ import annotations

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api import rooms as rooms_api
from config import config
from core.auth.hybrid import get_request_context_hybrid
from core.database.database import get_db
from services.module_host import entitlement, switching
from services.module_host.entitlement import ProviderRegistry
from services.module_host.packages import Actor
from services.rooms.kinds import kind_label
from tests import helpers_prd288_w1_modules as h
from tests import helpers_prd290_w1_brings as b
from tests import helpers_prd290_w2_rooms as r


@pytest.fixture
def db(test_engine, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(config, "AUTOMATOS_VERSION", "dev")
    monkeypatch.setattr(config, "ROOMS_ENABLED", True)
    monkeypatch.setattr(entitlement, "REGISTRY", ProviderRegistry())
    session, finish = h.savepoint_session(test_engine)
    yield session
    finish()


@pytest.fixture
def ws(db):
    return h.workspace(db)


@pytest.fixture
def crew(db, ws):
    b.auto(db, ws)
    db.commit()
    module = r.crew_with_rooms()
    module.package = b.add(db, ws, module)
    return module


@pytest.fixture
def owner(db, ws):
    ctx, _pk = h.member(db, ws, "owner")
    return ctx


def _client(db, ctx) -> TestClient:
    app = FastAPI()
    app.include_router(rooms_api.router)
    app.dependency_overrides[get_db] = lambda: db
    app.dependency_overrides[get_request_context_hybrid] = lambda: ctx
    return TestClient(app)


def _make(db, ctx, kind) -> str:
    answer = _client(db, ctx).post("/api/rooms", json={"title": "Review of the night", "roomKind": kind})
    assert answer.status_code == 201, answer.text
    return answer.json()["id"]


def _labels(db, ctx, room_id):
    """The room's label as it reads alone, and as the caller's list shows it."""
    alone = _client(db, ctx).get(f"/api/rooms/{room_id}")
    listed = _client(db, ctx).get("/api/rooms")
    assert alone.status_code == 200 and listed.status_code == 200, (alone.text, listed.text)
    (summary,) = [item for item in listed.json()["rooms"] if item["id"] == room_id]
    return alone.json()["roomKindLabel"], summary["roomKindLabel"]


@pytest.mark.parametrize("kind, label", [("channel", "Channel"), ("standup", "Stand-up")])
def test_a_room_of_core_s_kinds_shows_core_s_label(db, owner, kind, label):
    room_id = _make(db, owner, kind)

    assert _labels(db, owner, room_id) == (label, label)


def test_a_room_of_a_module_s_kind_shows_the_kind_s_label_on_and_off(db, ws, crew, owner):
    switching.switch_on(db, Actor(workspace_id=ws, user_id=None), crew.package, [])
    room_id = _make(db, owner, f"{crew.id}/review")
    while_on = _labels(db, owner, room_id)
    switching.switch_off(db, Actor(workspace_id=ws, user_id=None), crew.package)

    assert while_on == ("Review", "Review")
    assert _labels(db, owner, room_id) == ("Review", "Review")


def test_a_module_kind_the_install_holds_no_package_for_shows_its_own_name(db):
    kind = f"{h.module_id()}/night-watch"

    assert kind_label(db, kind) == "night-watch"


def test_a_kind_the_module_does_not_declare_shows_its_own_name(db, crew):
    assert kind_label(db, f"{crew.id}/standup") == "standup"
