"""PRD-312 US-312-02: ``platform_create_room``, a room made from a person's own chat.

* The room is the asker's: they own it, a module's kind adds its agents, and the answer has the room's url.
* A ticket's room is linked both ways, opened once, and never found for someone who is not in it.
* Nobody's call, a role without ``rooms:create``, an install without rooms, a kind that is not here and another
  workspace's ticket each make nothing and say why in the person's words.
* A reply may say "opened" or "linked" only when the call did that.
"""
from __future__ import annotations

import asyncio

import pytest

from config import config
from core.models.core import Chat
from core.models.rooms import CHAT_KIND_ROOM
from core.security.server_key_excluded import A_PERSON_ONLY, EXCLUDED
from modules.tools.discovery.action_registry import get_action_registry
from modules.tools.discovery.handlers_rooms import (
    KIND_REASON, MAY_NOT_REASON, NO_ASKER_REASON, OFF_REASON, TAKEN_REASON, TICKET_REASON, create_room,
)
from modules.tools.execution.owner_reasons import OWNER_REASON, SENT_WRONG
from services.module_host import entitlement
from services.module_host.entitlement import ProviderRegistry
from services.rooms.members import person_membership
from tests import helpers_prd288_w1_modules as h
from tests import helpers_prd290_w1_brings as b
from tests import helpers_prd312 as inc
from tests.helpers_receipts_rule import call, line, unbacked

ACTION = "platform_create_room"


@pytest.fixture
def db(test_engine, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "saas")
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
def editor(db, ws):
    return h.member(db, ws, "editor")[1]


def _make(db, ws, user_id, **params):
    return asyncio.run(create_room(db, ws, inc.asked_by(user_id, **params)))


def _rooms(db, ws) -> int:
    return db.query(Chat).filter(Chat.workspace_id == ws, Chat.kind == CHAT_KIND_ROOM).count()


def test_a_plain_room_is_the_askers_and_the_answer_links_to_it(db, ws, editor):
    made = _make(db, ws, editor, title="  Launch   team ")

    assert made["success"] is True, made
    assert (made["title"], made["room_kind"]) == ("Launch team", "channel")
    assert made["url"] == f"/rooms?room={made['room_id']}"
    assert "linked_task" not in made and "already_there" not in made
    assert person_membership(db, made["room_id"], editor).role == "owner"
    assert [member["type"] for member in made["members"]] == ["user"]


def test_a_modules_kind_adds_its_agents(db, ws, editor):
    b.auto(db, ws)
    db.commit()
    module = inc.switched_on(db, ws, inc.incident_module())
    made = _make(db, ws, editor, title="Checkout outage", room_kind=f"{module.id}/review")

    assert made["success"] is True, made
    assert {"Watchkeeper", "Mate", "Auto"} <= {member["name"] for member in made["members"]}
    assert made["left_out"] == []


def test_a_tickets_room_is_linked_both_ways_and_opened_once(db, ws, editor):
    task = inc.ticket(db, ws, 42)
    made = _make(db, ws, editor, link_task_id="#0042")
    again = _make(db, ws, editor, link_task_id="42")

    assert made["success"] is True and made["linked_task"]["id"] == task.id, made
    db.refresh(task)
    assert made["room_id"] in str(task.runtime_ref)
    assert again["room_id"] == made["room_id"] and again["already_there"] is True
    assert _rooms(db, ws) == 1


def test_a_tickets_room_is_not_shown_to_someone_who_is_not_in_it(db, ws, editor):
    inc.ticket(db, ws, 42)
    made = _make(db, ws, editor, link_task_id="#0042")
    _ctx, other = h.member(db, ws, "editor")

    refused = _make(db, ws, other, link_task_id="#0042")
    assert refused["success"] is False and refused[OWNER_REASON] == TAKEN_REASON
    assert made["room_id"] not in str(refused) and _rooms(db, ws) == 1


@pytest.mark.parametrize("params, reason", [
    ({}, SENT_WRONG),
    ({"title": "x" * 1000}, SENT_WRONG),
    ({"title": 7}, SENT_WRONG),
    ({"title": "Launch", "room_kind": 7}, SENT_WRONG),
    ({"title": "Launch", "room_kind": "acme.nothere/incident"}, KIND_REASON),
    ({"title": "Launch", "room_kind": "party"}, KIND_REASON),
    ({"link_task_id": "#9999999"}, TICKET_REASON),
])
def test_a_call_that_can_make_no_room_makes_none_and_says_why(db, ws, editor, params, reason):
    refused = _make(db, ws, editor, **params)
    assert refused["success"] is False and refused[OWNER_REASON] == reason, refused
    assert _rooms(db, ws) == 0


def test_a_refused_kind_names_the_kinds_the_workspace_can_make(db, ws, editor):
    b.auto(db, ws)
    db.commit()
    module = inc.switched_on(db, ws, inc.incident_module())
    said = _make(db, ws, editor, title="Launch", room_kind="incident")["error"]
    assert "channel" in said and f"{module.id}/review" in said


def test_another_workspaces_ticket_is_not_found(db, ws, editor):
    inc.ticket(db, h.workspace(db), 42)
    refused = _make(db, ws, editor, link_task_id="#0042")
    assert refused[OWNER_REASON] == TICKET_REASON and _rooms(db, ws) == 0


def test_nobodys_call_and_a_viewers_call_make_none(db, ws):
    _ctx, viewer = h.member(db, ws, "viewer")
    _ctx, stranger = h.member(db, h.workspace(db), "owner")

    assert _make(db, ws, None, title="Launch")[OWNER_REASON] == NO_ASKER_REASON
    assert _make(db, ws, viewer, title="Launch")[OWNER_REASON] == MAY_NOT_REASON
    assert _make(db, ws, stranger, title="Launch")[OWNER_REASON] == MAY_NOT_REASON
    assert _rooms(db, ws) == 0


def test_the_one_person_of_a_local_install_makes_rooms_without_a_member_row(db, ws, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    pk, _email, _clerk = h.person(db)
    assert _make(db, ws, pk, title="Launch")["success"] is True


def test_without_rooms_the_action_is_not_offered_and_refuses(db, ws, editor, monkeypatch):
    action = get_action_registry().get(ACTION)
    assert action.is_available() is True
    monkeypatch.setattr(config, "ROOMS_ENABLED", False)
    assert action.is_available() is False
    assert _make(db, ws, editor, title="Launch")[OWNER_REASON] == OFF_REASON


def test_a_server_key_never_makes_a_room():
    assert EXCLUDED[ACTION] == A_PERSON_ONLY


MADE = {"success": True, "room_id": "r1"}
LINKED = {**MADE, "linked_task": {"id": 1}}
THERE = {**LINKED, "already_there": True}


@pytest.mark.parametrize("said, answer, backed", [
    ("I've opened the room.", MADE, True),
    ("I've opened the room.", LINKED, True),
    ("I've opened the room.", THERE, False),
    ("I've linked the ticket to the room.", LINKED, True),
    ("I've linked the ticket to the room.", MADE, False),
    ("I've linked the ticket to the room.", THERE, False),
    ("I've created the room.", MADE, True),
    ("I've created the room.", THERE, False),
])
def test_a_reply_says_opened_or_linked_only_when_the_call_did_it(said, answer, backed):
    assert (not unbacked(said, call(ACTION, {}, answer))) is backed


def test_a_modules_own_open_tool_backs_the_room_it_opened():
    assert not unbacked("I've opened the incident room.", call("m_acme__desk__open_incident"))


@pytest.mark.parametrize("said", [
    "I've opened a ticket for this.", "I've opened the report.", "I've opened an incident in the War Room.",
    "I've opened the ticket with a room link."])
def test_opening_anything_else_is_never_taken_out_of_a_reply(said):
    assert line(said, call("platform_create_task")) is None


def test_an_apps_own_open_action_backs_no_room():
    assert unbacked("I've opened the room.", call("GITHUB_OPEN_PULL_REQUEST"))


def test_a_room_nobody_opened_is_taken_out():
    assert line("I've opened the incident room.", call("platform_create_task")) is not None
