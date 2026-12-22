"""PRD-312 US-312-02: a module's record made from a person's chat is kept with the room the call names.

* ``room_id`` stands beside the data and is checked: a room of this workspace, of the module's own kinds, that the
  person asking is in. Naming a room inside ``data`` stays refused.
* A room the person may not use is one sentence, whether it exists or not.
* In a room's turn that room always wins.
* A module's own code (``ModuleRecordsReach.create``) is held to the same check.
"""
from __future__ import annotations

import asyncio
import uuid

import pytest

from config import config
from core.models.core import Chat
from core.models.rooms import CHAT_KIND_ROOM, MEMBER_ROLE_OWNER, ROOM_KIND_CHANNEL
from core.security.room_turn import RoomTurn, room_turn
from modules.tools.discovery import handlers_module_records as tools
from services.module_host import entitlement
from services.module_host.built_in.tools import ModuleRecordsReach
from services.module_host.entitlement import ProviderRegistry
from services.module_host.records import declared as declared_module
from services.module_host.records.access import Caller
from services.module_host.records.reach import RecordsProblem
from services.module_host.records.record_rooms import ANOTHER_ROOM, NO_ROOM_FIELD, NO_SUCH_ROOM, WRONG_KIND
from services.module_host.records.written import ROOM_CORE_FILLS
from services.rooms import members
from tests import helpers_prd288_w1_modules as h
from tests import helpers_prd290_w1_brings as b
from tests import helpers_prd312 as inc


@pytest.fixture
def db(test_engine, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "saas")
    monkeypatch.setattr(config, "AUTOMATOS_VERSION", "dev")
    monkeypatch.setattr(config, "ROOMS_ENABLED", True)
    monkeypatch.setattr(entitlement, "REGISTRY", ProviderRegistry())
    declared_module.clear_cache()
    session, finish = h.savepoint_session(test_engine)
    yield session
    finish()
    declared_module.clear_cache()


@pytest.fixture
def ws(db):
    return h.workspace(db)


@pytest.fixture
def owner(db, ws):
    return h.member(db, ws, "owner")[1]


@pytest.fixture
def auto(db, ws):
    row = b.auto(db, ws)
    db.commit()
    return row


@pytest.fixture
def module(db, ws, auto):
    return inc.switched_on(db, ws, inc.incident_module())


def _room(db, ws, person: int, kind: str) -> str:
    room = Chat(user_id=person, workspace_id=ws, title="Checkout outage", kind=CHAT_KIND_ROOM, room_kind=kind)
    db.add(room)
    db.flush()
    members.add_member(db, room, user_id=person, role=MEMBER_ROLE_OWNER, added_by_user_id=person)
    db.commit()
    return str(room.id)


def _create(db, ws, person: int, agent, module, *, kind: str = "incident", data=None, **params):
    asked = inc.asked_by(person, _agent_id=agent.id, module_id=module.id, type=kind,
                         data=data or {"title": "Payments failing"}, **params)
    return asyncio.run(tools.create_module_record(db, ws, asked))


def test_a_record_made_in_chat_is_kept_with_the_room_it_names(db, ws, owner, auto, module):
    room = _room(db, ws, owner, f"{module.id}/review")
    made = _create(db, ws, owner, auto, module, room_id=room)
    assert made["success"] is True, made
    assert made[tools.RECORD_DATA_KEY]["data"]["room"] == {"member": True, "title": "Checkout outage"}


@pytest.mark.parametrize("room_id", [None, "", "  "])
def test_a_record_that_names_no_room_is_made_without_one(db, ws, owner, auto, module, room_id):
    made = _create(db, ws, owner, auto, module, room_id=room_id)
    assert made["success"] is True and "room" not in made[tools.RECORD_DATA_KEY]["data"], made


def test_a_room_the_person_may_not_use_is_one_sentence(db, ws, owner, auto, module):
    _ctx, colleague = h.member(db, ws, "owner")
    away = h.workspace(db)
    not_theirs = [_room(db, ws, colleague, f"{module.id}/review"), _room(db, away, owner, ROOM_KIND_CHANNEL),
                  str(uuid.uuid4()), "not-a-room"]
    for room_id in not_theirs:
        refused = _create(db, ws, owner, auto, module, room_id=room_id)
        assert refused["success"] is False and refused["error"] == NO_SUCH_ROOM, (room_id, refused)


def test_a_room_of_another_kind_and_a_type_that_keeps_none_are_refused(db, ws, owner, auto, module):
    plain = _room(db, ws, owner, ROOM_KIND_CHANNEL)
    kinds = f"{module.id}/review or {module.id}/watch"
    assert _create(db, ws, owner, auto, module, room_id=plain)["error"] == WRONG_KIND.format(kinds=kinds)
    own = _room(db, ws, owner, f"{module.id}/watch")
    assert _create(db, ws, owner, auto, module, kind="note", room_id=own)["error"] == NO_ROOM_FIELD.format(type="Note")


def test_a_room_named_inside_the_data_is_still_refused(db, ws, owner, auto, module):
    room = _room(db, ws, owner, f"{module.id}/review")
    refused = _create(db, ws, owner, auto, module, data={"title": "Forged", "room": room})
    assert refused["success"] is False and ROOM_CORE_FILLS.format(name='"room"') in refused["error"]


def test_in_a_rooms_turn_that_room_wins(db, ws, owner, auto, module):
    here, there = (_room(db, ws, owner, f"{module.id}/review") for _ in range(2))
    with room_turn(RoomTurn(room_id=here, workspace_id=str(ws), asker_id=owner, agent_id=auto.id)):
        assert _create(db, ws, owner, auto, module, room_id=here)["success"] is True
        assert _create(db, ws, owner, auto, module, room_id=there)["error"] == ANOTHER_ROOM


def test_a_modules_own_code_is_held_to_the_same_check(db, ws, owner, auto, module):
    records = ModuleRecordsReach(db=db, workspace_id=ws, module_id=module.id, caller=Caller(role="owner"),
                                 user_id=owner, super_admin=False, agent_id=auto.id, agent_name="Auto", room_id=None)
    room = _room(db, ws, owner, f"{module.id}/review")
    made = records.create("incident", {"title": "Payments failing"}, room_id=room)
    assert made["data"]["room"] == {"member": True, "title": "Checkout outage"}
    with pytest.raises(RecordsProblem) as refused:
        records.create("incident", {"title": "Payments failing"}, room_id=str(uuid.uuid4()))
    assert NO_SUCH_ROOM in str(refused.value)
