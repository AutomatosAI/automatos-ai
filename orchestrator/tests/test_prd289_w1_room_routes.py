"""PRD-289 Wave 1 (US-103, §5.2): the room routes, who reaches each, and what the reads answer.

* **Who reaches each route**, for a workspace owner (``boss``, who holds ``rooms:manage`` and is in no
  room), an editor who owns the room (``ed``), a viewer who is a member (``vic``), an editor who is the
  room's viewer (``watcher``), an editor in no room (``outsider``), a member who left the workspace
  (``departed``), another workspace's owner (``stranger``), a server key and a widget key; and every
  route answers 404 while ``ROOMS_ENABLED`` is off.
* **Make a room**: the maker is its owner, its first members are written, and a refused member or a room
  past a limit writes nothing (all or nothing).
* **The list**: the caller's rooms only, most recent activity first, with the counts of members still
  active in the workspace and the latest message (the newest of several).
* **A room and its messages**: members with names and room roles, the caller's role; messages oldest
  first within a page, paged back by ``before``, with authors (null when there is none); messages that
  share one ``created_at`` are paged by id, none twice and none skipped.
* **Search**: over the rooms the caller is an active member of, and no others; from the last 30 days
  unless ``days`` says otherwise (at most 365); a message whose ``parts`` is no array is passed over.

Real Postgres, the real routers and permission gate (``tests/helpers_prd289_rooms.py``).
"""
from __future__ import annotations

import json
import uuid
from datetime import datetime, timedelta

import pytest
from fastapi import HTTPException
from sqlalchemy import text

from api.rooms_common import PEOPLE_ONLY, the_person
from config import config
from consumers.chatbot.service import ChatService
from core.models.rooms import MEMBER_ROLE_OWNER
from core.security.surface import WIDGET, turn_surface
from services.rooms import eligibility, reads
from services.rooms.access import ROOM_NOT_FOUND
from services.rooms.messages import save_room_message
from tests.helpers_prd289_rooms import (  # noqa: F401 - fixtures used by name
    HELLO, agent, as_, clerk_ctx, count, db_session, rooms_on, settle, world,
)

FIXTURES = (db_session, rooms_on, world)


def _fresh_agent(w) -> int:
    made = agent(w.db, w.home, "Helper")
    settle(w.db)
    return made


ROUTES = {
    "create": lambda c, w: c.post("/api/rooms", json={"title": "New room"}),
    "list": lambda c, w: c.get("/api/rooms"),
    "search": lambda c, w: c.get("/api/rooms/search", params={"q": "hello"}),
    "get": lambda c, w: c.get(f"/api/rooms/{w.room.id}"),
    "messages": lambda c, w: c.get(f"/api/rooms/{w.room.id}/messages"),
    "post": lambda c, w: c.post(f"/api/rooms/{w.room.id}/messages", json={"content": "hello"}),
    "add": lambda c, w: c.post(f"/api/rooms/{w.room.id}/members", json={"type": "agent", "id": _fresh_agent(w)}),
    "remove": lambda c, w: c.delete(f"/api/rooms/{w.room.id}/members", params={"type": "agent", "id": w.scout}),
    "leave": lambda c, w: c.post(f"/api/rooms/{w.room.id}/leave"),
    "rename": lambda c, w: c.patch(f"/api/rooms/{w.room.id}", json={"title": "Renamed"}),
    "delete": lambda c, w: c.delete(f"/api/rooms/{w.room.id}"),
}

KEYS = {"server_key": 403, "widget_key": 403, "departed": 403}
OPEN_TO_ALL = {"ed": 200, "vic": 200, "watcher": 200, "outsider": 200, "boss": 200, "stranger": 200, **KEYS}
MEMBERS_ONLY = {"ed": 200, "vic": 200, "watcher": 200, "outsider": 404, "boss": 404, "stranger": 404, **KEYS}
MANAGERS = {"ed": 200, "vic": 403, "watcher": 403, "outsider": 404, "boss": 200, "stranger": 404, **KEYS}
EXPECTED = {
    "create": {**OPEN_TO_ALL, "vic": 403, "ed": 201, "watcher": 201, "outsider": 201, "boss": 201, "stranger": 201},
    "list": OPEN_TO_ALL,
    "search": OPEN_TO_ALL,
    "get": MEMBERS_ONLY,
    "messages": MEMBERS_ONLY,
    # A room viewer reads and does not post, whatever their workspace role.
    "post": {**MEMBERS_ONLY, "ed": 201, "vic": 201, "watcher": 403},
    "add": {**MANAGERS, "ed": 201, "boss": 201},
    "remove": MANAGERS,
    "leave": MEMBERS_ONLY,
    "rename": MANAGERS,
    "delete": MANAGERS,
}
MATRIX = [(route, caller, code) for route, codes in EXPECTED.items() for caller, code in codes.items()]


# --------------------------------------------------------------------------- who reaches each route


@pytest.mark.parametrize("route, caller, code", MATRIX, ids=[f"{r}-{c}" for r, c, _ in MATRIX])
def test_who_reaches_each_route(world, route, caller, code):
    answer = ROUTES[route](as_(world, caller), world)

    assert answer.status_code == code, answer.text
    if code == 404:
        assert answer.json()["detail"] == ROOM_NOT_FOUND


@pytest.mark.parametrize("route", sorted(ROUTES))
def test_every_route_is_not_found_while_rooms_are_off(world, monkeypatch, route):
    monkeypatch.setattr(config, "ROOMS_ENABLED", False)

    for caller in ("ed", "boss", "server_key"):
        answer = ROUTES[route](as_(world, caller), world)
        assert (answer.status_code, answer.json()["detail"]) == (404, "Not found")


def test_a_widget_turn_is_no_person_on_the_routes_that_open_no_room(world):
    with turn_surface(WIDGET, scopes=("chat",)), pytest.raises(HTTPException) as refused:
        the_person(world.db, clerk_ctx(world.home, world.ed))
    assert (refused.value.status_code, refused.value.detail) == (403, PEOPLE_ONLY)


# --------------------------------------------------------------------------- make a room


def test_the_maker_owns_the_new_room_with_its_first_members(world):
    answer = as_(world, "ed").post("/api/rooms", json={
        "title": "  Standup  ", "roomKind": "standup",
        "members": [{"type": "user", "id": world.vic.pk, "role": "viewer"}, {"type": "agent", "id": world.scout}]})

    assert answer.status_code == 201, answer.text
    room = answer.json()
    assert (room["title"], room["roomKind"], room["myRole"]) == ("Standup", "standup", MEMBER_ROLE_OWNER)
    # One transaction makes them all, so they joined at one instant: compared as a set.
    assert {(m["type"], m["id"], m["role"], m["name"]) for m in room["members"]} == {
        ("user", world.ed.pk, "owner", "Ed"), ("user", world.vic.pk, "viewer", "Vic"),
        ("agent", world.scout, "member", "Scout")}
    assert (room["memberCount"], room["peopleCount"], room["agentCount"]) == (3, 2, 1)
    assert count(world.db, "SELECT count(*) FROM chats WHERE id = CAST(:id AS uuid) AND kind = 'room' AND user_id = :u",
                 id=room["id"], u=world.ed.pk) == 1


def test_the_maker_listed_among_the_members_is_still_its_one_owner(world):
    answer = as_(world, "ed").post("/api/rooms", json={"title": "Me", "members": [{"type": "user", "id": world.ed.pk}]})

    assert [(m["id"], m["role"]) for m in answer.json()["members"]] == [(world.ed.pk, "owner")]


@pytest.mark.parametrize("members, reason", [
    (lambda w: [{"type": "user", "id": w.vic.pk}, {"type": "user", "id": w.stranger.pk}], eligibility.NOT_IN_WORKSPACE),
    (lambda w: [{"type": "agent", "id": w.scout}, {"type": "agent", "id": w.elsewhere}], eligibility.NOT_AN_AGENT_HERE),
    (lambda w: [{"type": "agent", "id": w.scout}, {"type": "agent", "id": w.scout}], "A member is listed twice."),
    (lambda w: [{"type": "agent", "id": w.scout, "role": "owner"}], eligibility.AGENT_ROLE),
], ids=["person of another workspace", "agent of another workspace", "listed twice", "agent as owner"])
def test_a_refused_first_member_makes_no_room(world, members, reason):
    answer = as_(world, "ed").post("/api/rooms", json={"title": "Half-made", "members": members(world)})

    assert (answer.status_code, answer.json()["detail"]) == (422, reason)
    assert count(world.db, "SELECT count(*) FROM chats WHERE title = 'Half-made' AND workspace_id = CAST(:w AS uuid)",
                 w=str(world.home)) == 0


def test_a_new_room_past_a_limit_is_refused_and_nothing_is_written(world, monkeypatch):
    monkeypatch.setattr(config, "ROOM_MAX_MEMBERS", 2)
    too_many = [{"type": "user", "id": world.vic.pk}, {"type": "agent", "id": world.scout}]
    answer = as_(world, "ed").post("/api/rooms", json={"title": "Crowded", "members": too_many})

    assert (answer.status_code, answer.json()["detail"]) == (422, "A room holds at most 2 members.")
    monkeypatch.setattr(config, "ROOM_MAX_MEMBERS", 50)
    monkeypatch.setattr(config, "ROOM_MAX_AGENT_MEMBERS", 1)
    agents = [{"type": "agent", "id": world.scout}, {"type": "agent", "id": _fresh_agent(world)}]
    answer = as_(world, "ed").post("/api/rooms", json={"title": "Crowded", "members": agents})

    assert (answer.status_code, answer.json()["detail"]) == (422, "A room holds at most 1 agents.")
    assert count(world.db, "SELECT count(*) FROM chats WHERE title = 'Crowded' AND workspace_id = CAST(:w AS uuid)",
                 w=str(world.home)) == 0


@pytest.mark.parametrize("body", [{"title": "   "}, {"title": "x" * 256}, {"title": "Kind", "roomKind": "war-room"},
                                  {"title": "Who", "members": [{"type": "team", "id": 1}]}])
def test_a_malformed_room_is_refused(world, body):
    assert as_(world, "ed").post("/api/rooms", json=body).status_code == 422


# --------------------------------------------------------------------------- the list


def test_the_list_is_the_callers_rooms_with_counts_and_the_latest_message(world):
    newer = as_(world, "ed").post("/api/rooms", json={"title": "Newer"}).json()
    save_room_message(world.db, world.room, [{"type": "text", "text": "first words"}], author_user_id=world.ed.pk)
    save_room_message(world.db, world.room, HELLO, author_user_id=world.vic.pk)  # the older room is now the latest
    settle(world.db)

    rooms = as_(world, "ed").get("/api/rooms").json()["rooms"]

    assert [r["id"] for r in rooms] == [str(world.room.id), newer["id"]]  # never other_room: ed is not in it
    launch = rooms[0]
    assert (launch["title"], launch["myRole"]) == ("Launch", "owner")
    # ed, vic, watcher and Scout; departed is out of the workspace, so out of the room's count
    assert (launch["memberCount"], launch["peopleCount"], launch["agentCount"]) == (4, 3, 1)
    assert launch["lastMessage"]["text"] == "hello room"
    assert launch["lastMessage"]["author"] == {"type": "user", "id": world.vic.pk, "name": "Vic"}
    assert rooms[1]["lastMessage"] is None


# --------------------------------------------------------------------------- a room and its messages


def test_a_room_shows_its_members_still_in_the_workspace_and_the_callers_role(world):
    room = as_(world, "watcher").get(f"/api/rooms/{world.room.id}").json()

    assert room["myRole"] == "viewer"
    assert [(m["type"], m["id"], m["role"]) for m in room["members"]] == [
        ("user", world.ed.pk, "owner"), ("user", world.vic.pk, "member"), ("user", world.watcher.pk, "viewer"),
        ("agent", world.scout, "member")]


def test_messages_page_back_oldest_first_with_their_authors(world):
    for n in range(7):
        save_room_message(world.db, world.room, [{"type": "text", "text": f"m{n}"}],
                          author_user_id=world.ed.pk if n % 2 else None, author_agent_id=None if n % 2 else world.scout)
    settle(world.db)
    c = as_(world, "vic")

    first = c.get(f"/api/rooms/{world.room.id}/messages", params={"limit": 3}).json()
    second = c.get(f"/api/rooms/{world.room.id}/messages", params={"limit": 3, "before": first["nextBefore"]}).json()
    third = c.get(f"/api/rooms/{world.room.id}/messages", params={"limit": 3, "before": second["nextBefore"]}).json()

    texts = [[m["parts"][0]["text"] for m in page["messages"]] for page in (first, second, third)]
    assert texts == [["m4", "m5", "m6"], ["m1", "m2", "m3"], ["m0"]]
    assert (first["hasMore"], second["hasMore"], third["hasMore"], third["nextBefore"]) == (True, True, False, None)
    assert first["messages"][1]["author"] == {"type": "user", "id": world.ed.pk, "name": "Ed"}
    assert first["messages"][0]["author"] == {"type": "agent", "id": world.scout, "name": "Scout"}
    shape = first["messages"][0]
    assert set(shape) == {"id", "role", "author", "mentions", "replyTo", "parts", "attachments", "source", "createdAt",
                          "ask"}
    assert shape["createdAt"].endswith("+00:00") and shape["mentions"] == [] and shape["replyTo"] is None
    assert shape["ask"] is None


def test_a_message_with_no_author_shows_none(world):
    ChatService(world.db).save_message(chat_id=str(world.room.id), role="system", parts=HELLO,
                                       workspace_id=str(world.home))
    settle(world.db)

    messages = as_(world, "ed").get(f"/api/rooms/{world.room.id}/messages").json()["messages"]

    assert messages[-1]["author"] is None


def test_a_cursor_from_another_room_is_refused(world):
    elsewhere = save_room_message(world.db, world.other_room, HELLO, author_user_id=world.outsider.pk)
    settle(world.db)

    for before in (str(elsewhere.id), str(uuid.uuid4()), "not-an-id"):
        answer = as_(world, "ed").get(f"/api/rooms/{world.room.id}/messages", params={"before": before})
        assert answer.status_code == 422, before


def test_messages_that_share_one_time_are_paged_by_id_none_twice_none_skipped(world):
    saved = [save_room_message(world.db, world.room, [{"type": "text", "text": f"t{n}"}], author_user_id=world.ed.pk)
             for n in range(5)]
    world.db.execute(text("UPDATE messages SET created_at = :t WHERE chat_id = :c"),
                     {"t": datetime(2026, 1, 1, 12, 0), "c": world.room.id})
    settle(world.db)
    c, pages, before = as_(world, "vic"), [], None
    for _ in range(3):
        page = c.get(f"/api/rooms/{world.room.id}/messages",
                     params={"limit": 2, **({"before": before} if before else {})}).json()
        pages.append([m["id"] for m in page["messages"]])
        before = page["nextBefore"]

    every = sorted(str(m.id) for m in saved)
    assert [i for page in reversed(pages) for i in page] == every  # by id, oldest page first
    assert before is None


@pytest.mark.parametrize("limit", [0, 101])
def test_a_page_is_bounded(world, limit):
    assert as_(world, "ed").get(f"/api/rooms/{world.room.id}/messages", params={"limit": limit}).status_code == 422


# --------------------------------------------------------------------------- search


def test_search_reaches_the_callers_rooms_only(world):
    save_room_message(world.db, world.room, [{"type": "text", "text": "the budget is due"}], author_user_id=world.vic.pk)
    save_room_message(world.db, world.other_room, [{"type": "text", "text": "secret budget"}],
                      author_user_id=world.outsider.pk)
    personal = ChatService(world.db).create_chat(user_id=world.ed.pk, title="mine", workspace_id=str(world.home))
    ChatService(world.db).save_message(chat_id=str(personal.id), role="user",
                                       parts=[{"type": "text", "text": "my budget"}], workspace_id=str(world.home))
    settle(world.db)

    found = as_(world, "ed").get("/api/rooms/search", params={"q": "budget"}).json()

    assert [(r["roomId"], r["text"]) for r in found["results"]] == [(str(world.room.id), "the budget is due")]
    assert found["results"][0]["author"]["id"] == world.vic.pk
    as_(world, "vic").post(f"/api/rooms/{world.room.id}/leave")
    assert as_(world, "vic").get("/api/rooms/search", params={"q": "budget"}).json()["results"] == []


def _said_days_ago(world, words, days):
    said = save_room_message(world.db, world.room, [{"type": "text", "text": words}], author_user_id=world.vic.pk)
    world.db.execute(text("UPDATE messages SET created_at = :t WHERE id = :id"),
                     {"t": datetime.utcnow() - timedelta(days=days), "id": said.id})
    return str(said.id)


def _found(world, words, **window):
    return [r["messageId"] for r in reads.search_messages(world.db, world.home, world.ed.pk, words, 20, **window)["results"]]


def test_search_looks_back_thirty_days_unless_told_and_never_past_a_year(world):
    recent, older, ancient = (_said_days_ago(world, "quarterly figures", days) for days in (2, 45, 400))

    assert _found(world, "quarterly") == [recent]
    assert _found(world, "quarterly", days=60) == [recent, older]
    assert _found(world, "quarterly", days=1000) == [recent, older]  # capped at SEARCH_DAYS_MAX
    assert (reads.SEARCH_DAYS_DEFAULT, reads.SEARCH_DAYS_MAX) == (30, 365)
    assert ancient


def test_search_passes_over_a_message_whose_parts_is_no_array(world):
    odd = save_room_message(world.db, world.room, [{"type": "text", "text": "budget odd"}], author_user_id=world.vic.pk)
    world.db.execute(text("UPDATE messages SET parts = CAST(:p AS jsonb) WHERE id = :id"),
                     {"p": json.dumps({"text": "budget as an object"}), "id": odd.id})
    plain = save_room_message(world.db, world.room, [{"type": "text", "text": "budget plain"}], author_user_id=world.vic.pk)

    assert _found(world, "budget") == [str(plain.id)]


def test_search_treats_wildcards_as_text_and_needs_words(world):
    save_room_message(world.db, world.room, [{"type": "text", "text": "plain words"}], author_user_id=world.vic.pk)
    settle(world.db)

    assert as_(world, "ed").get("/api/rooms/search", params={"q": "%"}).json()["results"] == []
    assert as_(world, "ed").get("/api/rooms/search", params={"q": "   "}).status_code == 422


def test_core_kind_create_honors_agent_ids_and_deduplicates_with_members(world):
    helper = _fresh_agent(world)
    answer = as_(world, "ed").post("/api/rooms", json={
        "title": "Agent IDs channel",
        "roomKind": "channel",
        "members": [{"type": "agent", "id": world.scout}],
        "agentIds": [world.scout, helper],
    })

    assert answer.status_code == 201, answer.text
    room = answer.json()
    assert (room["peopleCount"], room["agentCount"]) == (1, 2)
    assert {m["id"] for m in room["members"] if m["type"] == "agent"} == {world.scout, helper}


def test_search_and_previews_filter_strictly_to_text_parts(world):
    from services.rooms.views import parts_text, preview

    mixed = [
        {"type": "reasoning", "reasoning": "secret chain", "text": "hidden reasoning token"},
        {"type": "narration", "narration": "running tool", "text": "hidden narration token"},
        {"type": "receipts", "receipts": [{"tool": "x"}], "text": "hidden receipt token"},
        {"type": "removed", "text": "hidden removed token"},
        {"type": "text", "text": "Visible answer"},
    ]
    assert parts_text(mixed) == "Visible answer"
    assert preview(mixed) == "Visible answer"

    non_text_only = save_room_message(
        world.db, world.room,
        [{"type": "reasoning", "text": "non_text_needle"}, {"type": "narration", "text": "non_text_needle"}],
        author_agent_id=world.scout,
    )
    mixed_msg = save_room_message(world.db, world.room, mixed, author_agent_id=world.scout)
    settle(world.db)

    # Search must never match non-text parts even when they carry a "text" key.
    assert as_(world, "ed").get("/api/rooms/search", params={"q": "non_text_needle"}).json()["results"] == []
    assert as_(world, "ed").get("/api/rooms/search", params={"q": "hidden reasoning"}).json()["results"] == []
    assert as_(world, "ed").get("/api/rooms/search", params={"q": "hidden narration"}).json()["results"] == []
    assert as_(world, "ed").get("/api/rooms/search", params={"q": "hidden receipt"}).json()["results"] == []

    # Matching text part returns only text-part content in snippet and room list preview.
    found = as_(world, "ed").get("/api/rooms/search", params={"q": "Visible answer"}).json()["results"]
    assert [(r["messageId"], r["text"]) for r in found] == [(str(mixed_msg.id), "Visible answer")]
    rooms = as_(world, "ed").get("/api/rooms").json()["rooms"]
    this_room = next(r for r in rooms if r["id"] == str(world.room.id))
    assert this_room["lastMessage"]["text"] == "Visible answer"
    assert non_text_only.id != mixed_msg.id
