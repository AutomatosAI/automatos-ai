"""PRD-290 Wave 2 (US-201, §5.4, D7) — a room of a module's kind.

* ``GET /api/rooms/kinds`` offers core's kinds, then the kinds of the modules on in the workspace; a module that is
  not on offers none.
* ``POST /api/rooms`` with ``roomKind`` ``<module id>/<name>`` makes the room only while the module is on (422 and
  nothing made otherwise, before it is switched on and after it is switched off), with the person as its owner and
  the kind's agents (the workspace's copies of the named documents) and Auto as members.
* An agent the kind names that the workspace has no copy of, or whose copy is paused, is left out, and ``leftOut``
  names it with the reason; so is an agent past the room's limits.
* A room of the kind made while the module was on is still read once the module is off.
* A key cannot make a room of any kind (the route asks for a person).

Real Postgres (local edition: one person, so a room holds its maker and agents), in a transaction rolled back at the
end. The module is added and switched on through the real module host (Wave 1).
"""
from __future__ import annotations

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import text

from api import rooms as rooms_api
from config import config
from core.auth.hybrid import get_request_context_hybrid
from core.models.core import Agent
from core.database.database import get_db
from services.module_host import entitlement, switching
from services.module_host.entitlement import ProviderRegistry
from services.module_host.packages import Actor
from services.rooms.kind_rooms import ROOM_FULL
from services.rooms.kinds import MODULE_OFF, NOT_HERE, NO_SUCH_KIND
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
def auto(db, ws):
    row = b.auto(db, ws)
    db.commit()
    return row


@pytest.fixture
def crew(db, ws, auto):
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


def _on(db, ws, crew):
    switching.switch_on(db, Actor(workspace_id=ws, user_id=None), crew.package, [])


def _off(db, ws, crew):
    switching.switch_off(db, Actor(workspace_id=ws, user_id=None), crew.package)


def _make(db, ctx, kind, **body):
    return _client(db, ctx).post("/api/rooms", json={"title": "Review of the night", "roomKind": kind, **body})


def _agents(answer) -> dict:
    return {member["name"]: member["id"] for member in answer["members"] if member["type"] == "agent"}


def _rooms_of_kind(db, ws, kind) -> int:
    return db.execute(text("SELECT count(*) FROM chats WHERE workspace_id = CAST(:w AS uuid) AND room_kind = :k"),
                      {"w": str(ws), "k": kind}).scalar_one()


# --------------------------------------------------------------------------- what the Rooms page offers


def test_the_kinds_offered_are_core_s_then_those_of_the_modules_on(db, ws, crew, owner):
    before = _client(db, owner).get("/api/rooms/kinds").json()["kinds"]
    _on(db, ws, crew)
    after = _client(db, owner).get("/api/rooms/kinds").json()["kinds"]

    assert [kind["name"] for kind in before] == ["channel", "standup"]
    assert after[:2] == before
    assert [{k: item[k] for k in ("name", "label", "module", "auto", "agents")} for item in after[2:]] == [
        {"name": f"{crew.id}/review", "label": "Review", "module": crew.id, "auto": True, "agents": 2},
        {"name": f"{crew.id}/watch", "label": "Watch", "module": crew.id, "auto": False, "agents": 1},
    ]
    assert [item["is_custom_crew"] for item in after[2:]] == [False, False]
    assert [item["suggestion_changed"] for item in after[2:]] == [False, False]
    assert [m["name"] for m in after[2]["crew"]] == ["Watchkeeper", "Mate", "Auto"]
    assert [m["name"] for m in after[3]["crew"]] == ["Watchkeeper"]


# --------------------------------------------------------------------------- making one


def test_a_room_of_the_kind_gets_the_kind_s_agents_and_auto(db, ws, crew, auto, owner):
    _on(db, ws, crew)
    copies = b.copies(db, ws, crew.id)

    answer = _make(db, owner, f"{crew.id}/review")

    assert answer.status_code == 201, answer.text
    room = answer.json()
    assert (room["roomKind"], room["myRole"], room["leftOut"]) == (f"{crew.id}/review", "owner", [])
    assert _agents(room) == {"Watchkeeper": copies["Watchkeeper"].id, "Mate": copies["Mate"].id, "Auto": auto.id}


def test_a_kind_without_auto_adds_only_its_agents(db, ws, crew, owner):
    _on(db, ws, crew)

    room = _make(db, owner, f"{crew.id}/watch").json()

    assert set(_agents(room)) == {"Watchkeeper"}


def test_an_agent_the_person_lists_too_is_added_once(db, ws, crew, owner):
    _on(db, ws, crew)
    watch = b.copies(db, ws, crew.id)["Watchkeeper"].id

    answer = _make(db, owner, f"{crew.id}/watch", members=[{"type": "agent", "id": watch}])

    assert answer.status_code == 201, answer.text
    assert list(_agents(answer.json()).values()) == [watch]


def test_of_two_copies_of_one_agent_the_kind_adds_the_first_made(db, ws, crew, owner):
    _on(db, ws, crew)
    first = db.get(Agent, b.copies(db, ws, crew.id)["Watchkeeper"].id)
    second = Agent(name=first.name, agent_type=first.agent_type, owner_type="workspace", owner_id=str(ws),
                   workspace_id=ws, slug=f"second-{first.id}", status="active", cloned_from_id=first.cloned_from_id)
    db.add(second)
    db.flush()
    # Rewriting the first copy moves its row after the second in the table, so an unordered read finds the second.
    db.execute(text("UPDATE agents SET description = 'rewritten' WHERE id = :id"), {"id": first.id})
    db.commit()

    room = _make(db, owner, f"{crew.id}/watch").json()

    assert second.id > first.id
    assert _agents(room) == {"Watchkeeper": first.id}


def test_a_paused_or_missing_agent_is_left_out_and_reported(db, ws, crew, owner):
    _on(db, ws, crew)
    copies = b.copies(db, ws, crew.id)
    db.execute(text("UPDATE agents SET status = 'paused' WHERE id = :id"), {"id": copies["Mate"].id})
    # No longer a copy of the module's document: the workspace has no copy of it now.
    db.execute(text("UPDATE agents SET cloned_from_id = NULL WHERE id = :id"), {"id": copies["Watchkeeper"].id})
    db.commit()

    room = _make(db, owner, f"{crew.id}/review").json()

    assert set(_agents(room)) == {"Auto"}
    left = {item["name"]: item["reason"] for item in room["leftOut"]}
    assert set(left) == {"Watchkeeper", "Mate"}
    assert left["Watchkeeper"] == NOT_HERE
    assert left["Mate"].startswith("Mate is paused")


def test_an_agent_past_the_room_s_limit_is_left_out_and_the_room_is_made(db, ws, crew, owner, monkeypatch):
    _on(db, ws, crew)
    monkeypatch.setattr(config, "ROOM_MAX_AGENT_MEMBERS", 2)

    answer = _make(db, owner, f"{crew.id}/review")

    assert answer.status_code == 201, answer.text
    assert set(_agents(answer.json())) == {"Watchkeeper", "Mate"}
    assert answer.json()["leftOut"] == [{"name": "Auto", "reason": ROOM_FULL.format(limit=2, what="agents")}]


def test_a_kind_the_module_does_not_have_is_refused(db, ws, crew, owner):
    _on(db, ws, crew)

    answer = _make(db, owner, f"{crew.id}/standup")

    assert (answer.status_code, answer.json()["detail"]) == (
        422, NO_SUCH_KIND.format(module=crew.id, name="standup"))


# --------------------------------------------------------------------------- only while the module is on


def test_no_room_of_the_kind_is_made_before_the_module_is_on(db, ws, crew, owner):
    kind = f"{crew.id}/review"

    answer = _make(db, owner, kind)

    assert (answer.status_code, answer.json()["detail"]) == (422, MODULE_OFF.format(kind=kind, module=crew.id))
    assert _rooms_of_kind(db, ws, kind) == 0


def test_with_the_module_off_no_new_room_is_made_and_the_old_one_is_still_read(db, ws, crew, owner):
    kind = f"{crew.id}/review"
    _on(db, ws, crew)
    made = _make(db, owner, kind).json()
    _off(db, ws, crew)

    refused = _make(db, owner, kind)
    read = _client(db, owner).get(f"/api/rooms/{made['id']}")
    offered = _client(db, owner).get("/api/rooms/kinds").json()["kinds"]

    assert refused.status_code == 422
    assert _rooms_of_kind(db, ws, kind) == 1
    assert read.status_code == 200 and read.json()["roomKind"] == kind
    assert [item["name"] for item in offered] == ["channel", "standup"]


def test_a_key_makes_no_room_of_the_kind(db, ws, crew):
    _on(db, ws, crew)

    answer = _make(db, h.server_key(ws), f"{crew.id}/review")

    assert answer.status_code == 403
    assert _rooms_of_kind(db, ws, f"{crew.id}/review") == 0
