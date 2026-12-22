"""PRD-290 Wave 2 (US-203, §5.6) — what a page's room and ticket buttons open, decided on the server per viewer.

``GET /api/modules/{module_id}/pages/{page_id}/opens?record=<id>`` answers, for the record named, each of the page's
room and ticket buttons the caller may open, by the button's id, with the id the record's field holds:

* a member of the room gets the room button, with the room's id; a person who is not a member does not;
* a person who may read the board (``missions:read``) gets the ticket button for a ticket of their workspace; a
  ticket of another workspace, or a field holding no ticket's id, gives no button;
* with rooms off, no room button; for a record that is not there, no button at all;
* a server key is refused (403), as on every page route.

Since PRD-300 Wave 2 the page is an A2UI message and each button's target its ``open_room`` or ``open_ticket``
event; the answer names each button by its id (no hyphen in an A2UI id).

Real Postgres (local edition), rolled back at the end; the module is stored and switched on through the module host.
"""
from __future__ import annotations

import uuid

import pytest

from config import config
from core.models.core import BoardTask, Chat
from core.models.module_host import ModuleRecord
from core.models.rooms import CHAT_KIND_ROOM, MEMBER_ROLE_OWNER, ROOM_KIND_CHANNEL
from services.module_host import entitlement
from services.module_host.entitlement import ProviderRegistry
from services.rooms import members
from tests import helpers_prd288_w1_modules as h
from tests import helpers_prd288_w3_page_versions as p

PAGE = p.ONE_PAGE
# The list page's columns: fields of this test's records file, which has no ``severity`` (p.LIST_COLUMNS names it).
LIST_COLUMNS = ("summary", "status")


def _records_file():
    fields = [{"name": "summary", "label": "Summary", "type": "text", "required": True},
              {"name": "status", "label": "Status", "type": "choice", "choices": ["open", "closed"],
               "required": True},
              {"name": "room", "label": "Room", "type": "text"},
              {"name": "ticket", "label": "Ticket", "type": "number"}]
    return {"format": "automatos-records/v1",
            "types": [{"name": "incident", "label": "Incident", "title": "summary", "fields": fields}],
            "actions": [{"name": "close", "label": "Close", "type": "incident", "set": {"status": "closed"}}]}


def _one_page():
    """The record's page, in A2UI (PRD-300 Wave 2): a Record and a Button for its room and one for its ticket."""
    return p.page([
        {"id": "root", "component": "Stack", "children": ["one", "to_room", "to_ticket"]},
        {"id": "one", "component": "Record", "type": "incident", "fields": ["summary", "status"]},
        {"id": "to_room", "component": "Button", "label": "Open the room",
         "action": {"event": {"name": "open_room", "context": {"field": "room"}}}},
        {"id": "to_ticket", "component": "Button", "label": "Open the ticket",
         "action": {"event": {"name": "open_ticket", "context": {"field": "ticket"}}}},
    ])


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
def owner(db, ws):
    return h.member(db, ws, "owner")


@pytest.fixture
def mid(db, ws, owner):
    return p.install_on(db, ws, owner[1], records=_records_file(), listed=p.list_page(LIST_COLUMNS), one=_one_page())


def _room(db, ws, owner_pk) -> Chat:
    room = Chat(user_id=owner_pk, workspace_id=ws, title=f"room-{uuid.uuid4().hex[:8]}", kind=CHAT_KIND_ROOM,
                room_kind=ROOM_KIND_CHANNEL)
    db.add(room)
    db.flush()
    members.add_member(db, room, user_id=owner_pk, role=MEMBER_ROLE_OWNER, added_by_user_id=owner_pk)
    db.commit()
    return room


def _ticket(db, ws) -> int:
    task = BoardTask(workspace_id=ws, title="Look at the night's alerts")
    db.add(task)
    db.commit()
    return task.id


def _record(db, ws, mid, **data) -> str:
    record = ModuleRecord(workspace_id=ws, module_id=mid, type="incident",
                          data={"summary": "Disk full", "status": "open", **data})
    db.add(record)
    db.commit()
    return str(record.id)


def _opens(db, ctx, mid, record_id):
    answer = p.client_factory(db)(ctx).get(p.page_url(mid, PAGE, "/opens"), params={"record": record_id})
    assert answer.status_code == 200, answer.text
    return answer.json()["opens"]


def test_a_member_of_the_room_gets_both_buttons_with_the_ids_the_fields_hold(db, ws, owner, mid):
    room, ticket = _room(db, ws, owner[1]), _ticket(db, ws)
    record = _record(db, ws, mid, room=str(room.id), ticket=ticket)

    assert _opens(db, owner[0], mid, record) == {"to_room": {"room": str(room.id)}, "to_ticket": {"ticket": ticket}}


def test_a_viewer_who_is_not_in_the_room_does_not_get_its_button(db, ws, owner, mid):
    room, ticket = _room(db, ws, owner[1]), _ticket(db, ws)
    record = _record(db, ws, mid, room=str(room.id), ticket=ticket)
    viewer, _pk = h.member(db, ws, "viewer")

    assert _opens(db, viewer, mid, record) == {"to_ticket": {"ticket": ticket}}


def test_a_ticket_of_another_workspace_or_no_ticket_id_gives_no_button(db, ws, owner, mid):
    elsewhere = _ticket(db, h.workspace(db))
    foreign = _record(db, ws, mid, ticket=elsewhere)
    not_an_id = _record(db, ws, mid, ticket=-3)

    assert _opens(db, owner[0], mid, foreign) == {}
    assert _opens(db, owner[0], mid, not_an_id) == {}


def test_a_room_of_another_workspace_gives_no_button(db, ws, owner, mid):
    other = h.workspace(db)
    room = _room(db, other, owner[1])
    record = _record(db, ws, mid, room=str(room.id))

    assert _opens(db, owner[0], mid, record) == {}


def test_with_rooms_off_there_is_no_room_button(db, ws, owner, mid, monkeypatch):
    room = _room(db, ws, owner[1])
    record = _record(db, ws, mid, room=str(room.id))
    monkeypatch.setattr(config, "ROOMS_ENABLED", False)

    assert _opens(db, owner[0], mid, record) == {}


def test_a_record_that_is_not_there_opens_nothing(db, ws, owner, mid):
    assert _opens(db, owner[0], mid, str(uuid.uuid4())) == {}
    assert _opens(db, owner[0], mid, "not-a-record") == {}


def test_a_server_key_is_refused(db, ws, mid):
    answer = p.client_factory(db)(h.server_key(ws)).get(p.page_url(mid, PAGE, "/opens"),
                                                        params={"record": str(uuid.uuid4())})

    assert answer.status_code == 403
