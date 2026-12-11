"""PRD-297 Wave 1 (US-103): a record field of type ``room``.

* Declaration rules: ``room`` is accepted in ``automatos-records/v1``; never ``required``, never ``written_by``,
  no ``default``, and no declared action may set it.
* Described pages: a ``Button`` whose action is the A2UI event ``open_room`` with ``{"field": f}`` (PRD-300 Wave 2;
  ``"open": {"room": {"field": f}}`` in ``automatos-page/v1``) accepts a ``room`` field.
* Writes: core fills ``room`` when a record is created during a room turn, leaves it empty outside a room, and
  refuses data naming a ``room`` field on create or change (for persons, agents, and module keys alike).
* Reads & page opens: a member of the room sees ``{"member": True, "title": <room title>}`` and the page's room
  button opens the room; a non-member sees ``{"member": False, "title": None}`` (no id or title leak) and the
  button is omitted.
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
from services.module_host.entitlement import ProviderRegistry
from services.module_host.errors import ManifestRefused
from services.module_host.page_meaning import check_meaning
from services.module_host.page_opens import page_opens
from services.module_host.records import declared as declared_module
from services.module_host.records.fields import FIELD_ROOM, Unfit, fits, stored_value
from services.module_host.records.written import ROOM_CORE_FILLS
from services.rooms import members
from tests import helpers_prd288_w1_modules as h
from tests import helpers_prd288_w3_page_versions as p
from tests import helpers_prd288_w3_records as rec
from tests import helpers_prd288_w3_records_http as rh
from tests import helpers_prd290_w1_brings as b

ROOM_DOC = {
    "format": "automatos-records/v1",
    "types": [
        {
            "name": "incident",
            "label": "Incident",
            "title": "title",
            "fields": [
                {"name": "title", "label": "Title", "type": "text", "required": True},
                {"name": "status", "label": "Status", "type": "choice", "choices": ["open", "closed"], "default": "open"},
                {"name": "room", "label": "Room", "type": "room"},
            ],
        }
    ],
    "actions": [
        {
            "name": "retitle",
            "label": "Retitle",
            "type": "incident",
            "set": {"title": "Updated"},
        }
    ],
}

OPEN_ROOM = {"event": {"name": "open_room", "context": {"field": "room"}}}
ONE_PAGE = p.page([
    {"id": "root", "component": "Stack", "children": ["one", "to_room"]},
    {"id": "one", "component": "Record", "type": "incident", "fields": ["title", "room"]},
    {"id": "to_room", "component": "Button", "label": "Open the room", "action": OPEN_ROOM},
])


@pytest.fixture(autouse=True)
def _clear_declared_cache():
    declared_module.clear_cache()
    yield
    declared_module.clear_cache()


# ── pure declaration & described-page meaning tests ───────────────────────────


def test_room_field_declaration_and_stored_value_rules() -> None:
    """A ``room`` field parses cleanly and accepts canonical UUID strings."""
    decl = rec.declared({rec.RECORDS_FILE: ROOM_DOC})
    room_field = decl.type("incident").field("room")
    assert room_field is not None and room_field.type == FIELD_ROOM
    uid = str(uuid.uuid4())
    assert stored_value(room_field, uid.upper()) == uid
    assert fits(room_field, uid)
    with pytest.raises(Unfit):
        stored_value(room_field, "not-a-uuid")


@pytest.mark.parametrize(
    "extra, said",
    [
        ({"required": True}, "required"),
        ({"written_by": "module"}, "written_by"),
        ({"default": str(uuid.uuid4())}, "default"),
    ],
)
def test_room_field_is_never_required_written_by_or_defaulted(extra: dict, said: str) -> None:
    """``room`` fields follow the same declaration constraints as ``maker`` fields."""
    doc = {
        **ROOM_DOC,
        "types": [
            {
                **ROOM_DOC["types"][0],
                "fields": [
                    ROOM_DOC["types"][0]["fields"][0],
                    ROOM_DOC["types"][0]["fields"][1],
                    {**ROOM_DOC["types"][0]["fields"][2], **extra},
                ],
            }
        ],
    }
    with pytest.raises(ManifestRefused) as refused:
        rec.declared({rec.RECORDS_FILE: doc})
    assert '"room"' in refused.value.message and f"with {said}" in refused.value.message


def test_action_cannot_set_a_room_field() -> None:
    """No declared action may set a ``room`` field."""
    doc = {
        **ROOM_DOC,
        "actions": [{"name": "set_room", "label": "Set room", "type": "incident", "set": {"room": str(uuid.uuid4())}}],
    }
    with pytest.raises(ManifestRefused) as refused:
        rec.declared({rec.RECORDS_FILE: doc})
    assert '"room"' in refused.value.message and "room field" in refused.value.message


def test_described_page_open_room_button_accepts_room_field() -> None:
    """``Button`` whose action is ``open_room`` with ``{field: "room"}`` passes the page's meaning check."""
    decl = rec.declared({rec.RECORDS_FILE: ROOM_DOC})
    components = [
        {"id": "rec", "component": "Record", "type": "incident", "fields": ["title", "room"]},
        {"id": "open_room", "component": "Button", "label": "Open room", "action": OPEN_ROOM},
    ]
    check_meaning(components, decl, frozenset({"incident"}), "pages/incident.json")


# ── DB + room turn + page_opens + member vs non-member visibility ─────────────


def test_room_field_filled_in_room_turn_empty_outside_and_scoped_by_membership(test_engine, monkeypatch) -> None:
    """Core fills ``room`` in a room turn, leaves it empty outside, refuses caller input, and gates title & button."""
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(config, "AUTOMATOS_VERSION", "dev")
    monkeypatch.setattr(config, "ROOMS_ENABLED", True)
    monkeypatch.setattr(entitlement, "REGISTRY", ProviderRegistry())

    db, finish = h.savepoint_session(test_engine)
    try:
        ws = h.workspace(db)
        owner_ctx, owner_pk = h.member(db, ws, "owner")
        outsider_ctx, _outsider_pk = h.member(db, ws, "viewer")
        room = Chat(
            user_id=owner_pk,
            workspace_id=ws,
            title="Launch",
            kind=CHAT_KIND_ROOM,
            room_kind=ROOM_KIND_CHANNEL,
        )
        db.add(room)
        db.flush()
        members.add_member(db, room, user_id=owner_pk, role=MEMBER_ROLE_OWNER, added_by_user_id=owner_pk)
        db.commit()

        mid = p.install_on(db, ws, owner_pk, records=ROOM_DOC, listed=p.list_page(("title",)), one=ONE_PAGE)
        auto = b.auto(db, ws)
        db.commit()
        owner_client = rh.client(db, owner_ctx)
        outsider_client = rh.client(db, outsider_ctx)

        # 1. Creating via HTTP route outside a room leaves room absent, and naming room is refused (422).
        refused = owner_client.post(rh.url(mid, "/incident"), json={"data": {"title": "Forged", "room": str(room.id)}})
        assert refused.status_code == 422
        assert refused.json()["detail"] == ROOM_CORE_FILLS.format(name='"room"')

        outside = owner_client.post(rh.url(mid, "/incident"), json={"data": {"title": "Outside incident"}})
        assert outside.status_code == 201, outside.text
        assert "room" not in outside.json()["data"]

        # 2. Creating via record tool inside a room turn fills the room field automatically.
        turn = RoomTurn(room_id=str(room.id), workspace_id=str(ws), asker_id=owner_pk, agent_id=auto.id)
        said = {"_driving_user_id": owner_pk, "_turn_id": f"turn-{uuid.uuid4().hex}", "_agent_id": auto.id}
        with room_turn(turn):
            created = asyncio.run(
                tools.create_module_record(
                    db, ws, {**said, "module_id": mid, "type": "incident", "data": {"title": "In room"}}
                )
            )
        assert created["success"] is True, created
        record_id = created[tools.RECORD_DATA_KEY]["id"]
        assert created[tools.RECORD_DATA_KEY]["data"]["room"] == {"member": True, "title": "Launch"}

        # Changing a record naming the room field is refused.
        patch_refused = owner_client.patch(rh.url(mid, f"/incident/{record_id}"), json={"data": {"room": None}})
        assert patch_refused.status_code == 422
        assert patch_refused.json()["detail"] == ROOM_CORE_FILLS.format(name='"room"')

        # 3. Member vs non-member reads over HTTP: member sees title; non-member sees only that there is a room.
        member_read = owner_client.get(rh.url(mid, f"/incident/{record_id}")).json()
        assert member_read["data"]["room"] == {"member": True, "title": "Launch"}

        outsider_read = outsider_client.get(rh.url(mid, f"/incident/{record_id}")).json()
        assert outsider_read["data"]["room"] == {"member": False, "title": None}
        assert str(room.id) not in str(outsider_read)
        assert "Launch" not in str(outsider_read)

        # 4. Page button opens the room for a member, and is omitted for a non-member.
        assert page_opens(db, owner_ctx, mid, p.ONE_PAGE, record_id) == {"to_room": {"room": str(room.id)}}
        assert page_opens(db, outsider_ctx, mid, p.ONE_PAGE, record_id) == {}

        # 5. Inside a room turn of another room (room A), a record from private room B must NOT leak room B's title
        #    even when the asker is a member of both rooms; room A's own records still show room A's title.
        wider = Chat(
            user_id=owner_pk,
            workspace_id=ws,
            title="General Ops",
            kind=CHAT_KIND_ROOM,
            room_kind=ROOM_KIND_CHANNEL,
        )
        db.add(wider)
        db.flush()
        members.add_member(db, wider, user_id=owner_pk, role=MEMBER_ROLE_OWNER, added_by_user_id=owner_pk)
        db.commit()

        turn_wider = RoomTurn(room_id=str(wider.id), workspace_id=str(ws), asker_id=owner_pk, agent_id=auto.id)
        with room_turn(turn_wider):
            in_wider = asyncio.run(
                tools.create_module_record(
                    db, ws, {**said, "module_id": mid, "type": "incident", "data": {"title": "In wider"}}
                )
            )
            listed = asyncio.run(
                tools.list_module_records(db, ws, {**said, "module_id": mid, "type": "incident"})
            )
        assert in_wider["success"] is True, in_wider
        assert listed["success"] is True, listed
        by_title = {item["data"]["title"]: item["data"].get("room") for item in listed[tools.RECORD_DATA_KEY]}
        assert by_title["In room"] == {"member": False, "title": None}
        assert by_title["In wider"] == {"member": True, "title": "General Ops"}
        assert "Launch" not in str(listed)
    finally:
        finish()
