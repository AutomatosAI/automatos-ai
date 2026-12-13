"""PRD-303 US-C1, D2, D3, D10, §5.1 to §5.3: a product's server key makes, reads, changes and deletes its rooms.

* **The switch**: every route is 404 unless ``ROOMS_ENABLED`` and ``PRODUCTS_ENABLED`` are both on.
* **Making a room**: a title and its first members, end users (each with a display name) and lean agents of the
  key's workspace; ``room_kind`` product; ``chats.user_id`` the key's service user; one audit row naming the key,
  never a person and never a display name. An end user with no consent on record, or whose erase has started,
  is 409; an agent that is not lean, another workspace's, a member listed twice, a member of a kind a key may not
  add (a person), a bad display name and a room past either limit are 422, and nothing is written.
* **Members**: added (201), already a member (409), renamed, removed (their display name goes with them), and
  404 for one who is not a member.
* **Display names**: at least one visible letter or digit, no default-ignorable code point; distinct among the
  room's active end users after NFC and case folding: two in one request 422, a name another member holds 409 on
  an add and on a rename, with its own message; free again once its holder leaves.
* **Deleting**: the room, its messages and memberships.
* **The two families stay apart** (``services.rooms.access``): a key's routes find no room of the workspace's
  people, nor another workspace's room (404, never 403); the people's routes find no product room (404), Studio's
  room list and search show none, and a holder of ``rooms:manage`` can still delete one (D10).

Real Postgres, the real routers; the key's scope dependencies answer as a real key's context
(``tests/helpers_prd303_rooms.py``). Not run locally: CI is the first run.
"""
from __future__ import annotations

import uuid

import pytest
from sqlalchemy import text

from config import config
from core.models.core import Chat
from services.rooms.messages import save_room_message
from tests.helpers_prd289_rooms import HELLO, count, db_session, rooms_on, settle, world  # noqa: F401
from tests.helpers_prd303_rooms import (  # noqa: F401 - fixtures used by name
    ROUTE, an_agent, consent, end_user, make_product_room, people_client, product, product_client, products_on,
    server_key, service_user_of,
)

FIXTURES = (db_session, rooms_on, world, products_on, product)
GOOD_NAMES = ["Ana", "Zoë", "José María", "O'Brien-Smith", "Dr. Ana 2", "李小龙", "Ζωή", "Ana-Lú", "4"]
BAD_NAMES = ["", " Ana", "Ana ", "Ana\nB", "Ana\tB", "Ana [x]", "Ana (x)", "<Ana>", "Ana{", "Ana!", "Ana@x",
             "A" * 41, "Ana_B",
             # no visible letter or digit: punctuation or marks alone, and the default-ignorable code points that
             # show as nothing (Hangul fillers, the combining grapheme joiner, a variation selector)
             ".", "'-'", "\u0301", "\u3164", "\u115f", "\u1160", "\uffa0", "\u034f", "\u3164\u3164",
             "Ana\u3164", "Ana\u034f", "Ana\ufe0f", "Ana\u200b"]


def _audits(db, room_id, action=None):
    rows = db.execute(text(
        "SELECT action, user_id, actor_type, details FROM audit_logs WHERE resource_id = :r"),
        {"r": str(room_id)}).all()
    return [row for row in rows if action is None or row.action == action]


def _product_rooms(world) -> int:
    return count(world.db, "SELECT count(*) FROM chats WHERE room_kind = 'product' AND workspace_id = :w",
                 w=world.home)


def _member_row(db, room_id, record_id):
    return db.execute(text("SELECT display_name, left_at FROM chat_members WHERE chat_id = :c AND "
                           "end_user_record_id = CAST(:r AS uuid) ORDER BY created_at DESC LIMIT 1"),
                      {"c": room_id, "r": record_id}).one()


# --------------------------------------------------------------------------- the switch


@pytest.mark.parametrize("setting", ["ROOMS_ENABLED", "PRODUCTS_ENABLED"])
def test_every_route_is_not_found_unless_both_switches_are_on(world, product, monkeypatch, setting):
    room = make_product_room(product)
    monkeypatch.setattr(config, setting, False)
    calls = [("post", ROUTE, {"title": "x", "members": []}), ("get", f"{ROUTE}/{room['id']}", None),
             ("post", f"{ROUTE}/{room['id']}/members", end_user("player-8", "Bo")),
             ("patch", f"{ROUTE}/{room['id']}/members", {"endUserId": "player-7", "name": "Bo"}),
             ("delete", f"{ROUTE}/{room['id']}", None),
             ("get", f"{ROUTE}/{room['id']}/messages?endUserId=player-7", None),
             ("post", f"{ROUTE}/{room['id']}/messages", {"endUserId": "player-7", "content": "hi"}),
             ("post", f"{ROUTE}/{room['id']}/agent-posts", {"agentId": product.coach.public_id, "instruction": "x"})]
    for method, path, body in calls:
        kwargs = {"json": body} if body is not None else {}
        assert getattr(product.client, method)(path, **kwargs).status_code == 404, (method, path)
    removed = product.client.delete(f"{ROUTE}/{room['id']}/members", params={"type": "end_user", "id": "player-7"})
    assert removed.status_code == 404


# --------------------------------------------------------------------------- making a room


def test_a_key_makes_a_product_room_with_end_users_and_lean_agents(world, product):
    db = world.db
    room = make_product_room(product, end_user("player-7", "Ana"), end_user("player-8", "Bo"),
                             an_agent(product.coach.public_id), title="  Coaching  ")

    assert (room["title"], room["roomKind"]) == ("Coaching", "product")
    assert (room["memberCount"], room["endUserCount"], room["agentCount"]) == (3, 2, 1)
    shown = {(m["type"], m["id"]): m for m in room["members"]}
    assert shown[("end_user", "player-7")]["name"] == "Ana" and shown[("end_user", "player-7")]["role"] == "member"
    coach = shown[("agent", product.coach.public_id)]
    assert (coach["name"], coach["role"], coach["status"], coach["canAnswer"]) == ("Coach", "member", "active", True)
    assert all(isinstance(m["id"], str) for m in room["members"])  # no internal number leaves for a member

    row = db.execute(text("SELECT user_id, kind, room_kind FROM chats WHERE id = CAST(:c AS uuid)"),
                     {"c": room["id"]}).one()
    assert (row.user_id, row.kind, row.room_kind) == (service_user_of(db, product.key), "room", "product")
    assert count(db, "SELECT count(*) FROM chat_members WHERE chat_id = CAST(:c AS uuid) AND user_id IS NOT NULL",
                 c=room["id"]) == 0  # no person is a member of a product room (D2)

    (created,) = _audits(db, room["id"], "room:created")
    assert (created.user_id, created.actor_type) == (None, "api_key")
    assert created.details["asked_by"] == f"sdk:{product.key.api_key_id}"
    assert "Ana" not in str(created.details) and "Bo" not in str(created.details)


def test_the_room_reads_back_as_it_was_made(product):
    room = make_product_room(product)
    read = product.client.get(f"{ROUTE}/{room['id']}")
    assert read.status_code == 200
    assert read.json() == {**room, "turnInFlight": False}


@pytest.mark.parametrize("name", GOOD_NAMES)
def test_a_display_name_of_any_alphabet_is_taken(product, name):
    room = make_product_room(product, end_user("player-7", name))
    assert room["members"][0]["name"] == name


def test_a_names_length_is_counted_after_nfc(world, product):
    """Forty letters typed decomposed (each "e" and its combining accent: 80 code points) are forty once composed:
    taken on a create, an add and a rename. Forty-one composed are refused."""
    forty = "e\u0301" * 40
    room = make_product_room(product, end_user("player-7", forty))
    path = f"{ROUTE}/{room['id']}/members"
    added = product.client.post(path, json=end_user("player-8", "a\u0301" * 40))
    renamed = product.client.patch(path, json={"endUserId": "player-7", "name": "o\u0301" * 40})
    too_long = product.client.patch(path, json={"endUserId": "player-7", "name": "o\u0301" * 41})

    assert room["members"][0]["name"] == "\u00e9" * 40
    assert added.status_code == 201 and added.json()["name"] == "\u00e1" * 40
    assert renamed.status_code == 200 and renamed.json()["name"] == "\u00f3" * 40
    assert too_long.status_code == 422


@pytest.mark.parametrize("name", BAD_NAMES, ids=range(len(BAD_NAMES)))
def test_a_bad_display_name_is_refused_and_nothing_is_written(world, product, name):
    made = product.client.post(ROUTE, json={"title": "x", "members": [end_user("player-7", name)]})
    assert made.status_code == 422
    assert _product_rooms(world) == 0


def test_an_end_user_with_no_consent_or_whose_erase_started_is_409(world, product):
    unknown = product.client.post(ROUTE, json={"title": "x", "members": [end_user("player-9", "Cy")]})
    world.db.execute(text("UPDATE end_users SET erasing_at = now() WHERE id = CAST(:r AS uuid)"),
                     {"r": product.records["player-8"]})
    settle(world.db)
    erasing = product.client.post(ROUTE, json={"title": "x", "members": [end_user("player-8", "Bo")]})

    assert (unknown.status_code, erasing.status_code) == (409, 409)
    assert "consent" in unknown.json()["detail"]
    assert _product_rooms(world) == 0


def _erase_begins_after_the_check(monkeypatch) -> None:
    """``end_user_join`` finds the consent record, then the end user's erase marks its start before the membership
    is written: the join must read the record again in its own transaction."""
    import api.product_rooms as routes

    checked = routes.end_user_join

    def _then_erase(db, workspace_id, end_user_id, display_name):
        join = checked(db, workspace_id, end_user_id, display_name)
        db.execute(text("UPDATE end_users SET erasing_at = now() WHERE id = CAST(:r AS uuid)"),
                   {"r": str(join.record_id)})
        return join

    monkeypatch.setattr(routes, "end_user_join", _then_erase)


def test_a_room_made_while_an_end_users_erase_begins_is_409_and_left_behind_nowhere(world, product, monkeypatch):
    _erase_begins_after_the_check(monkeypatch)
    made = product.client.post(ROUTE, json={"title": "x", "members": [end_user("player-7", "Ana"),
                                                                      an_agent(product.coach.public_id)]})

    assert made.status_code == 409 and "consent" in made.json()["detail"]
    assert _product_rooms(world) == 0
    assert count(world.db, "SELECT count(*) FROM chat_members WHERE end_user_record_id = CAST(:r AS uuid)",
                 r=product.records["player-7"]) == 0


def test_a_member_added_while_their_erase_begins_is_409_and_not_added(world, product, monkeypatch):
    room = make_product_room(product)
    _erase_begins_after_the_check(monkeypatch)
    added = product.client.post(f"{ROUTE}/{room['id']}/members", json=end_user("player-8", "Bo"))

    assert added.status_code == 409 and "consent" in added.json()["detail"]
    assert count(world.db, "SELECT count(*) FROM chat_members WHERE chat_id = CAST(:c AS uuid) AND "
                           "end_user_record_id = CAST(:r AS uuid)", c=room["id"], r=product.records["player-8"]) == 0


def test_an_agent_that_is_not_a_lean_agent_of_the_workspace_is_refused(world, product):
    from tests.helpers_prd303_rooms import lean_agent

    full = lean_agent(world.db, world.home, "Full", configuration={})
    settle(world.db)
    for public_id in (full.public_id, product.elsewhere.public_id, str(uuid.uuid4())):
        made = product.client.post(ROUTE, json={"title": "x", "members": [an_agent(public_id)]})
        assert made.status_code == 422, public_id
    assert _product_rooms(world) == 0


@pytest.mark.parametrize("member", [
    {"type": "user", "id": "9"},
    {"type": "agent", "id": "42"},
    {"type": "agent", "id": "not-a-uuid"},
    {"type": "end_user", "id": "player 7", "name": "Ana"},
    {"type": "end_user", "id": "player-7"},
    {"type": "agent", "id": "00000000-0000-4000-8000-000000000303", "name": "Coach"},
], ids=["a person", "an internal agent id", "not a public id", "a bad end-user id", "no name", "a named agent"])
def test_a_member_a_key_may_not_name_is_422(product, member):
    assert product.client.post(ROUTE, json={"title": "x", "members": [member]}).status_code == 422


def test_a_member_listed_twice_is_refused(product):
    twice = [end_user("player-7", "Ana"), end_user("player-7", "Ann")]
    assert product.client.post(ROUTE, json={"title": "x", "members": twice}).status_code == 422
    agents = [an_agent(product.coach.public_id), an_agent(product.coach.public_id.upper())]
    assert product.client.post(ROUTE, json={"title": "x", "members": agents}).status_code == 422


def test_two_end_users_given_one_display_name_in_one_request_is_422(world, product):
    from services.rooms.product_rooms import NAME_LISTED_TWICE

    same = [end_user("player-7", "Ana"), end_user("player-8", "ANA")]
    made = product.client.post(ROUTE, json={"title": "x", "members": same})

    assert made.status_code == 422 and made.json()["detail"] == NAME_LISTED_TWICE
    assert _product_rooms(world) == 0


@pytest.mark.parametrize("taken", ["Ana", "ana", "ANA"])
def test_a_display_name_another_member_holds_is_409_on_an_add(world, product, taken):
    from services.rooms.product_rooms import NAME_TAKEN

    room = make_product_room(product)  # player-7 is "Ana"
    added = product.client.post(f"{ROUTE}/{room['id']}/members", json=end_user("player-8", taken))

    assert added.status_code == 409 and added.json()["detail"] == NAME_TAKEN
    assert count(world.db, "SELECT count(*) FROM chat_members WHERE chat_id = CAST(:c AS uuid) AND "
                           "end_user_record_id = CAST(:r AS uuid)", c=room["id"], r=product.records["player-8"]) == 0
    assert product.client.post(f"{ROUTE}/{room['id']}/members", json=end_user("player-8", "Bo")).status_code == 201


def test_names_are_compared_after_nfc_and_case_folding(product):
    from services.rooms.product_rooms import NAME_TAKEN

    room = make_product_room(product, end_user("player-7", "Zoë"))  # composed: U+00EB
    added = product.client.post(f"{ROUTE}/{room['id']}/members", json=end_user("player-8", "ZOE\u0308"))

    assert added.status_code == 409 and added.json()["detail"] == NAME_TAKEN


def test_a_display_name_another_member_holds_is_409_on_a_rename(world, product):
    from services.rooms.product_rooms import NAME_TAKEN

    room = make_product_room(product, end_user("player-7", "Ana"), end_user("player-8", "Bo"))
    path = f"{ROUTE}/{room['id']}/members"

    taken = product.client.patch(path, json={"endUserId": "player-8", "name": "aNA"})
    own = product.client.patch(path, json={"endUserId": "player-7", "name": "ANA"})

    assert taken.status_code == 409 and taken.json()["detail"] == NAME_TAKEN
    assert _member_row(world.db, room["id"], product.records["player-8"]).display_name == "Bo"
    assert own.status_code == 200 and own.json()["name"] == "ANA"  # their own name, written another way


def test_a_name_is_free_again_once_its_holder_leaves(product):
    room = make_product_room(product, end_user("player-7", "Ana"), end_user("player-8", "Bo"))
    path = f"{ROUTE}/{room['id']}/members"

    assert product.client.delete(path, params={"type": "end_user", "id": "player-7"}).status_code == 200
    renamed = product.client.patch(path, json={"endUserId": "player-8", "name": "Ana"})

    assert renamed.status_code == 200 and renamed.json()["name"] == "Ana"


def test_the_room_limits_count_end_users_and_agents(world, product, monkeypatch):
    monkeypatch.setattr(config, "ROOM_MAX_MEMBERS", 2)
    monkeypatch.setattr(config, "ROOM_MAX_AGENT_MEMBERS", 1)
    three = [end_user("player-7", "Ana"), end_user("player-8", "Bo"), an_agent(product.coach.public_id)]
    two_agents = [an_agent(product.coach.public_id), an_agent(product.helper.public_id)]

    assert product.client.post(ROUTE, json={"title": "x", "members": three}).status_code == 422
    assert product.client.post(ROUTE, json={"title": "x", "members": two_agents}).status_code == 422
    room = make_product_room(product, end_user("player-7", "Ana"), an_agent(product.coach.public_id))
    over = product.client.post(f"{ROUTE}/{room['id']}/members", json=end_user("player-8", "Bo"))
    assert over.status_code == 422


# --------------------------------------------------------------------------- members


def test_members_are_added_renamed_and_removed(world, product):
    db = world.db
    room = make_product_room(product)
    path = f"{ROUTE}/{room['id']}/members"

    added = product.client.post(path, json=end_user("player-8", "Bo"))
    again = product.client.post(path, json=end_user("player-8", "Bob"))
    helper = product.client.post(path, json=an_agent(product.helper.public_id))
    renamed = product.client.patch(path, json={"endUserId": "player-8", "name": "Bobby"})

    assert added.status_code == 201 and added.json()["id"] == "player-8" and added.json()["name"] == "Bo"
    assert again.status_code == 409
    assert helper.status_code == 201 and helper.json()["id"] == product.helper.public_id
    assert renamed.status_code == 200 and renamed.json()["name"] == "Bobby"

    removed = product.client.delete(path, params={"type": "end_user", "id": "player-8"})
    gone = product.client.delete(path, params={"type": "agent", "id": product.helper.public_id})
    assert removed.json() == {"removed": True, "type": "end_user", "id": "player-8"}
    assert gone.json() == {"removed": True, "type": "agent", "id": product.helper.public_id}
    left = _member_row(db, room["id"], product.records["player-8"])
    assert left.display_name is None and left.left_at is not None  # the name went with the membership
    actions = [row.action for row in _audits(db, room["id"])]
    assert sorted(actions) == sorted(["room:created", "room:member_added", "room:member_added", "room:renamed",
                                      "room:member_removed", "room:member_removed"])
    assert all(row.actor_type == "api_key" and row.user_id is None for row in _audits(db, room["id"]))


def test_one_who_is_not_a_member_is_not_found(product):
    room = make_product_room(product)
    path = f"{ROUTE}/{room['id']}/members"

    assert product.client.delete(path, params={"type": "end_user", "id": "player-8"}).status_code == 404
    assert product.client.delete(path, params={"type": "end_user", "id": "nobody"}).status_code == 404
    assert product.client.delete(path, params={"type": "agent", "id": product.helper.public_id}).status_code == 404
    assert product.client.patch(path, json={"endUserId": "player-8", "name": "Bo"}).status_code == 404
    assert product.client.delete(path, params={"type": "user", "id": "9"}).status_code == 422
    assert product.client.patch(path, json={"endUserId": "player-7", "name": "Ana [x]"}).status_code == 422


def test_a_member_added_after_an_erase_started_is_409(world, product):
    room = make_product_room(product)
    world.db.execute(text("UPDATE end_users SET erasing_at = now() WHERE id = CAST(:r AS uuid)"),
                     {"r": product.records["player-8"]})
    settle(world.db)
    added = product.client.post(f"{ROUTE}/{room['id']}/members", json=end_user("player-8", "Bo"))
    assert added.status_code == 409


# --------------------------------------------------------------------------- deleting


def test_a_key_deletes_its_room_with_its_messages_and_memberships(world, product):
    db = world.db
    room = make_product_room(product)
    deleted = product.client.delete(f"{ROUTE}/{room['id']}")

    assert deleted.json() == {"deleted": True, "id": room["id"]}
    for table, column in (("chats", "id"), ("chat_members", "chat_id"), ("messages", "chat_id")):
        assert count(db, f"SELECT count(*) FROM {table} WHERE {column} = CAST(:c AS uuid)", c=room["id"]) == 0  # noqa: S608
    (row,) = _audits(db, room["id"], "room:deleted")
    assert (row.actor_type, row.user_id) == ("api_key", None)
    assert product.client.get(f"{ROUTE}/{room['id']}").status_code == 404


# --------------------------------------------------------------------------- the two families stay apart


def test_a_key_finds_no_room_of_the_workspaces_people(world, product):
    people_room = str(world.room.id)
    assert product.client.get(f"{ROUTE}/{people_room}").status_code == 404
    assert product.client.post(f"{ROUTE}/{people_room}/members", json=end_user("player-7", "Ana")).status_code == 404
    assert product.client.delete(f"{ROUTE}/{people_room}").status_code == 404
    assert product.client.get(f"{ROUTE}/{people_room}/messages", params={"endUserId": "player-7"}).status_code == 404
    assert count(world.db, "SELECT count(*) FROM chats WHERE id = :c", c=world.room.id) == 1


def test_another_workspaces_key_finds_no_room(world, product):
    room = make_product_room(product)
    theirs = product_client(world.db, server_key(world.db, world.away))
    settle(world.db)

    assert theirs.get(f"{ROUTE}/{room['id']}").status_code == 404
    assert theirs.delete(f"{ROUTE}/{room['id']}").status_code == 404
    assert theirs.get(f"{ROUTE}/{uuid.uuid4()}").status_code == 404
    assert theirs.get(f"{ROUTE}/not-a-room").status_code == 404


def test_the_peoples_routes_find_no_product_room(world, product):
    room = make_product_room(product)
    for who in ("ed", "boss", "admin"):
        client = people_client(world, who)
        assert client.get(f"/api/rooms/{room['id']}").status_code == 404, who
        assert client.get(f"/api/rooms/{room['id']}/messages").status_code == 404, who
        assert client.post(f"/api/rooms/{room['id']}/messages", json={"parts": HELLO}).status_code == 404, who
        assert client.post(f"/api/rooms/{room['id']}/members",
                           json={"type": "user", "id": world.vic.pk}).status_code == 404, who
        assert client.patch(f"/api/rooms/{room['id']}", json={"title": "Mine"}).status_code == 404, who


def test_studios_room_list_and_search_show_no_product_room(world, product):
    room = make_product_room(product)
    save_room_message(world.db, world.db.get(Chat, uuid.UUID(room["id"])),
                      [{"type": "text", "text": "findme product words"}],
                      author_end_user_record_id=uuid.UUID(product.records["player-7"]))
    settle(world.db)
    for who in ("boss", "admin", "ed"):
        client = people_client(world, who)
        listed = client.get("/api/rooms").json()["rooms"]
        found = client.get("/api/rooms/search", params={"q": "findme"}).json()["results"]
        assert room["id"] not in {r["id"] for r in listed}, who
        assert found == [], who


def test_a_manager_can_still_delete_a_product_room_from_the_people_side(world, product):
    room = make_product_room(product)
    editor = people_client(world, "ed").delete(f"/api/rooms/{room['id']}")
    boss = people_client(world, "boss").delete(f"/api/rooms/{room['id']}")

    assert editor.status_code == 404  # no rooms:manage: the room does not exist for them
    assert boss.json() == {"deleted": True, "id": room["id"]}
    assert count(world.db, "SELECT count(*) FROM chats WHERE id = CAST(:c AS uuid)", c=room["id"]) == 0
    assert _audits(world.db, room["id"], "room:deleted")[0].user_id == world.boss.pk
