"""PRD-289 Wave 1 (US-103, §5.1, §5.2, §5.10): managing a room, and the four room permissions.

* **The role table**: owner and admin hold ``rooms:*``; an editor creates, reads and posts; a viewer reads
  and posts. Nobody else holds any.
* **Who can be added**: a person active in this workspace now; never another workspace's person, one
  who left this workspace, or anyone at all on an edition with one person (``local``, D10). An agent of
  this workspace that is active, Auto included; never another workspace's, a platform agent, an inactive
  one or a session agent. An agent is a ``member``. Someone already in the room is 409.
* **Limits**: ``ROOM_MAX_MEMBERS`` and ``ROOM_MAX_AGENT_MEMBERS`` count the members shown; past either the
  add is refused and nothing is written.
* **Leaving and removing**: a member leaves; the last owner leaving hands the room to the longest-standing
  ``member`` left (a room viewer never, so with only viewers left nobody is promoted); a room with only
  agents, or only viewers, stays and ``rooms:manage`` manages it. Removing someone who is not a member
  is 404.
* **The override**: ``rooms:manage`` manages any room of the workspace without being in it, and reading
  still needs membership.
* **Rename and delete**: a title is trimmed and bounded; deleting removes the messages and memberships.

Real Postgres, the real routers and permission gate (``tests/helpers_prd289_rooms.py``).
"""
from __future__ import annotations

import pytest

from config import config
from core.models.rooms import MEMBER_ROLE_OWNER
from modules.policy.roles import WorkspaceRole, workspace_has_permission
from services.rooms import eligibility, members
from services.rooms.access import OWNER_ONLY
from services.rooms.messages import save_room_message
from tests.helpers_prd289_rooms import (  # noqa: F401 - fixtures used by name
    HELLO, agent, as_, count, db_session, make_room, person, rooms_on, settle, world,
)

FIXTURES = (db_session, rooms_on, world)
ROOM_PERMISSIONS = ("rooms:create", "rooms:read", "rooms:post", "rooms:manage")
HELD = {
    WorkspaceRole.OWNER: set(ROOM_PERMISSIONS),
    WorkspaceRole.ADMIN: set(ROOM_PERMISSIONS),
    WorkspaceRole.EDITOR: {"rooms:create", "rooms:read", "rooms:post"},
    WorkspaceRole.VIEWER: {"rooms:read", "rooms:post"},
}


def _add(world, who, member):
    return as_(world, who).post(f"/api/rooms/{world.room.id}/members", json=member)


def _shown(world, who="ed"):
    return {(m["type"], m["id"]): m["role"] for m in as_(world, who).get(f"/api/rooms/{world.room.id}").json()["members"]}


# --------------------------------------------------------------------------- the role table


@pytest.mark.parametrize("role", list(WorkspaceRole))
def test_each_role_holds_exactly_its_room_permissions(role):
    assert {p for p in ROOM_PERMISSIONS if workspace_has_permission(role.value, p)} == HELD[role]


def test_no_role_and_an_unknown_role_hold_none():
    assert not any(workspace_has_permission(role, p) for role in (None, "", "guest") for p in ROOM_PERMISSIONS)


# --------------------------------------------------------------------------- who can be added


def test_a_person_of_this_workspace_and_an_agent_are_added(world):
    newcomer = person(world.db, world.home, "viewer", name="New")
    settle(world.db)

    added = _add(world, "ed", {"type": "user", "id": newcomer.pk, "role": "viewer"})
    helper = agent(world.db, world.home, "Helper")
    settle(world.db)
    with_agent = _add(world, "ed", {"type": "agent", "id": helper})

    assert (added.status_code, with_agent.status_code) == (201, 201), (added.text, with_agent.text)
    assert _shown(world)[("user", newcomer.pk)] == "viewer" and _shown(world)[("agent", helper)] == "member"
    assert with_agent.json()["myRole"] == MEMBER_ROLE_OWNER


def test_the_workspaces_own_auto_is_added(world):
    auto = agent(world.db, world.home, "Auto", system=True, slug=f"auto-{world.home}")
    settle(world.db)

    assert _add(world, "ed", {"type": "agent", "id": auto}).status_code == 201


@pytest.mark.parametrize("make, reason", [
    (lambda w: {"type": "user", "id": w.stranger.pk}, eligibility.NOT_IN_WORKSPACE),
    (lambda w: {"type": "user", "id": person(w.db, w.home, "editor", active=False).pk}, eligibility.NOT_IN_WORKSPACE),
    (lambda w: {"type": "user", "id": person(w.db).pk}, eligibility.NOT_IN_WORKSPACE),
    (lambda w: {"type": "agent", "id": w.elsewhere}, eligibility.NOT_AN_AGENT_HERE),
    (lambda w: {"type": "agent", "id": agent(w.db, None, "Platform", system=True)}, eligibility.NOT_AN_AGENT_HERE),
    (lambda w: {"type": "agent", "id": agent(w.db, w.home, "Asleep", status="inactive")}, eligibility.NOT_AN_AGENT_HERE),
    (lambda w: {"type": "agent", "id": agent(w.db, w.home, "Session", configuration={"runtime": "cli"})},
     eligibility.SESSION_AGENT),
    (lambda w: {"type": "agent", "id": 2_000_000_000}, eligibility.NOT_AN_AGENT_HERE),
    (lambda w: {"type": "agent", "id": agent(w.db, w.home, "Boss bot"), "role": "owner"}, eligibility.AGENT_ROLE),
    (lambda w: {"type": "user", "id": w.outsider.pk, "role": "admin"}, eligibility.UNKNOWN_ROLE),
], ids=["another workspace's person", "left the workspace", "in no workspace", "another workspace's agent",
        "platform agent", "inactive agent", "session agent", "no such agent", "agent as owner", "unknown role"])
def test_who_may_not_be_added_is_refused_and_nothing_is_written(world, make, reason):
    member = make(world)
    settle(world.db)
    before = count(world.db, "SELECT count(*) FROM chat_members WHERE chat_id = :c", c=world.room.id)

    answer = _add(world, "ed", member)

    assert (answer.status_code, answer.json()["detail"]) == (422, reason)
    assert count(world.db, "SELECT count(*) FROM chat_members WHERE chat_id = :c", c=world.room.id) == before


def test_someone_already_in_the_room_is_a_conflict(world):
    for member in ({"type": "user", "id": world.vic.pk}, {"type": "agent", "id": world.scout}):
        assert _add(world, "ed", member).status_code == 409


def test_on_an_edition_with_one_person_no_person_is_added_and_agents_are(world, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    helper = agent(world.db, world.home, "Helper")
    settle(world.db)

    person_refused = _add(world, "ed", {"type": "user", "id": world.outsider.pk})
    made = as_(world, "ed").post("/api/rooms", json={"title": "Solo", "members": [{"type": "user", "id": world.vic.pk}]})
    solo = as_(world, "ed").post("/api/rooms", json={"title": "Solo", "members": [{"type": "agent", "id": helper}]})

    assert (person_refused.status_code, person_refused.json()["detail"]) == (422, eligibility.ONE_PERSON_EDITION)
    assert (made.status_code, made.json()["detail"]) == (422, eligibility.ONE_PERSON_EDITION)
    assert solo.status_code == 201
    assert {(m["type"], m["role"]) for m in solo.json()["members"]} == {("user", "owner"), ("agent", "member")}


# --------------------------------------------------------------------------- limits


def test_an_add_past_the_member_limit_is_refused(world, monkeypatch):
    monkeypatch.setattr(config, "ROOM_MAX_MEMBERS", 4)  # ed, vic, watcher, Scout are shown; departed is not
    answer = _add(world, "ed", {"type": "user", "id": world.outsider.pk})

    assert (answer.status_code, answer.json()["detail"]) == (422, "A room holds at most 4 members.")
    assert ("user", world.outsider.pk) not in _shown(world)
    monkeypatch.setattr(config, "ROOM_MAX_MEMBERS", 5)
    assert _add(world, "ed", {"type": "user", "id": world.outsider.pk}).status_code == 201


def test_an_add_past_the_agent_limit_is_refused(world, monkeypatch):
    monkeypatch.setattr(config, "ROOM_MAX_AGENT_MEMBERS", 1)
    helper = agent(world.db, world.home, "Helper")
    settle(world.db)

    answer = _add(world, "ed", {"type": "agent", "id": helper})

    assert (answer.status_code, answer.json()["detail"]) == (422, "A room holds at most 1 agents.")
    assert _add(world, "ed", {"type": "user", "id": world.outsider.pk}).status_code == 201  # people still fit


# --------------------------------------------------------------------------- leaving and removing


def test_the_last_owner_leaving_hands_the_room_to_the_longest_standing_person(world):
    answer = as_(world, "ed").post(f"/api/rooms/{world.room.id}/leave")

    assert answer.json() == {"left": True, "newOwnerUserId": world.vic.pk}  # departed joined later and is out
    assert _shown(world, "vic") == {("user", world.vic.pk): "owner", ("user", world.watcher.pk): "viewer",
                                    ("agent", world.scout): "member"}
    assert as_(world, "ed").get(f"/api/rooms/{world.room.id}").status_code == 404


def test_a_room_viewer_is_never_promoted_even_before_a_newer_member(world):
    members.mark_left(world.db, world.room.id, user_id=world.vic.pk)
    newcomer = person(world.db, world.home, "editor", name="Newer")
    members.add_member(world.db, world.room, user_id=newcomer.pk, added_by_user_id=world.ed.pk)  # after watcher
    settle(world.db)

    answer = as_(world, "ed").post(f"/api/rooms/{world.room.id}/leave")

    assert answer.json() == {"left": True, "newOwnerUserId": newcomer.pk}
    assert _shown(world, "watcher")[("user", world.watcher.pk)] == "viewer"


def test_with_only_viewers_left_nobody_is_promoted_and_rooms_manage_still_manages(world):
    members.mark_left(world.db, world.room.id, user_id=world.vic.pk)
    settle(world.db)

    answer = as_(world, "ed").post(f"/api/rooms/{world.room.id}/leave")

    assert answer.json() == {"left": True, "newOwnerUserId": None}
    assert _shown(world, "watcher") == {("user", world.watcher.pk): "viewer", ("agent", world.scout): "member"}
    assert as_(world, "boss").patch(f"/api/rooms/{world.room.id}", json={"title": "Kept"}).status_code == 200


def test_a_member_who_is_not_the_last_owner_leaves_and_nothing_else_changes(world):
    answer = as_(world, "watcher").post(f"/api/rooms/{world.room.id}/leave")

    assert answer.json() == {"left": True, "newOwnerUserId": None}
    assert _shown(world)[("user", world.ed.pk)] == "owner" and ("user", world.watcher.pk) not in _shown(world)


def test_removing_the_last_owner_hands_the_room_over_too(world):
    answer = as_(world, "boss").delete(f"/api/rooms/{world.room.id}/members", params={"type": "user", "id": world.ed.pk})

    assert (answer.status_code, answer.json()) == (
        200, {"id": str(world.room.id), "removed": {"type": "user", "id": world.ed.pk}})  # boss is no member
    assert _shown(world, "vic")[("user", world.vic.pk)] == "owner"


def test_a_room_left_to_its_agents_stays_and_only_rooms_manage_manages_it(world):
    for who in ("ed", "vic", "watcher"):
        assert as_(world, who).post(f"/api/rooms/{world.room.id}/leave").status_code == 200

    assert count(world.db, "SELECT count(*) FROM chats WHERE id = :c", c=world.room.id) == 1
    assert as_(world, "ed").patch(f"/api/rooms/{world.room.id}", json={"title": "Mine?"}).status_code == 404
    renamed = as_(world, "boss").patch(f"/api/rooms/{world.room.id}", json={"title": "Agents only"})
    assert (renamed.status_code, renamed.json()) == (200, {"id": str(world.room.id), "title": "Agents only"})
    assert count(world.db, "SELECT count(*) FROM chat_members WHERE chat_id = :c AND left_at IS NULL "
                 "AND agent_id = :a", c=world.room.id, a=world.scout) == 1
    assert count(world.db, "SELECT count(*) FROM chat_members WHERE chat_id = :c AND left_at IS NULL "
                 "AND user_id IS NOT NULL", c=world.room.id) == 1  # departed's row: out of the workspace


def test_removing_a_member_ends_their_membership_and_someone_who_is_none_is_404(world):
    gone = as_(world, "ed").delete(f"/api/rooms/{world.room.id}/members", params={"type": "agent", "id": world.scout})
    again = as_(world, "ed").delete(f"/api/rooms/{world.room.id}/members", params={"type": "agent", "id": world.scout})
    never = as_(world, "ed").delete(f"/api/rooms/{world.room.id}/members",
                                    params={"type": "user", "id": world.outsider.pk})

    assert gone.status_code == 200 and ("agent", world.scout) not in _shown(world)
    assert [(r.status_code, r.json()["detail"]) for r in (again, never)] == [(404, "Not a member of this room.")] * 2


# --------------------------------------------------------------------------- the override


def test_rooms_manage_manages_any_room_without_being_in_it_and_reads_none(world):
    helper = agent(world.db, world.home, "Helper")
    settle(world.db)

    for who in ("boss", "admin"):
        assert as_(world, who).patch(f"/api/rooms/{world.room.id}", json={"title": f"by {who}"}).status_code == 200
    assert _add(world, "admin", {"type": "agent", "id": helper}).status_code == 201
    assert as_(world, "boss").get(f"/api/rooms/{world.room.id}").status_code == 404
    assert as_(world, "boss").get(f"/api/rooms/{world.room.id}/messages").status_code == 404


def test_a_manager_who_is_no_member_is_answered_only_what_their_call_changed(world):
    helper = agent(world.db, world.home, "Helper")
    settle(world.db)
    c, room_key = as_(world, "admin"), str(world.room.id)

    added = c.post(f"/api/rooms/{room_key}/members", json={"type": "agent", "id": helper})
    removed = c.delete(f"/api/rooms/{room_key}/members", params={"type": "agent", "id": helper})
    renamed = c.patch(f"/api/rooms/{room_key}", json={"title": "  Ops  "})

    assert (added.status_code, added.json()) == (
        201, {"id": room_key, "member": {"type": "agent", "id": helper, "role": "member"}})
    assert (removed.status_code, removed.json()) == (200, {"id": room_key, "removed": {"type": "agent", "id": helper}})
    assert (renamed.status_code, renamed.json()) == (200, {"id": room_key, "title": "Ops"})


def test_a_member_who_manages_is_answered_the_room_as_it_is_now(world):
    helper = agent(world.db, world.home, "Helper")
    settle(world.db)
    c, room_key = as_(world, "ed"), str(world.room.id)

    added = c.post(f"/api/rooms/{room_key}/members", json={"type": "agent", "id": helper}).json()
    removed = c.delete(f"/api/rooms/{room_key}/members", params={"type": "agent", "id": helper}).json()
    renamed = c.patch(f"/api/rooms/{room_key}", json={"title": "Ops"}).json()

    assert ("agent", helper) in {(m["type"], m["id"]) for m in added["members"]} and added["myRole"] == "owner"
    assert ("agent", helper) not in {(m["type"], m["id"]) for m in removed["members"]}
    assert (renamed["id"], renamed["title"], renamed["myRole"]) == (room_key, "Ops", "owner")
    assert ("user", world.vic.pk) in {(m["type"], m["id"]) for m in renamed["members"]}


def test_a_member_id_past_the_integer_column_is_refused(world):
    answer = as_(world, "ed").delete(f"/api/rooms/{world.room.id}/members", params={"type": "user", "id": 2**31})

    assert answer.status_code == 422


def test_a_member_who_is_not_the_owner_is_told_why(world):
    answer = as_(world, "vic").patch(f"/api/rooms/{world.room.id}", json={"title": "Mine now"})

    assert (answer.status_code, answer.json()["detail"]) == (403, OWNER_ONLY)


def test_a_room_owner_who_is_a_workspace_viewer_still_manages_their_room(world):
    owned = make_room(world.db, world.home, world.vic.pk, title="Vic's")
    settle(world.db)

    answer = as_(world, "vic").patch(f"/api/rooms/{owned.id}", json={"title": "Vic's room"})

    assert (answer.status_code, answer.json()["title"]) == (200, "Vic's room")


def test_the_override_stops_at_the_workspace(world):
    away_room = make_room(world.db, world.away, world.stranger.pk)
    settle(world.db)

    assert as_(world, "boss").delete(f"/api/rooms/{away_room.id}").status_code == 404
    assert count(world.db, "SELECT count(*) FROM chats WHERE id = :c", c=away_room.id) == 1


# --------------------------------------------------------------------------- rename and delete


def test_a_rename_is_trimmed_and_bounded(world):
    c = as_(world, "ed")

    assert c.patch(f"/api/rooms/{world.room.id}", json={"title": "  Launch day  "}).json()["title"] == "Launch day"
    assert [c.patch(f"/api/rooms/{world.room.id}", json={"title": t}).status_code for t in ("  ", "x" * 256)] == [422, 422]
    assert count(world.db, "SELECT count(*) FROM chats WHERE id = :c AND title = 'Launch day'", c=world.room.id) == 1


def test_delete_removes_the_room_its_messages_and_memberships(world):
    save_room_message(world.db, world.room, HELLO, author_user_id=world.vic.pk)
    settle(world.db)
    room_id = world.room.id  # read before the row is deleted: the expired object cannot load it after

    answer = as_(world, "ed").delete(f"/api/rooms/{room_id}")

    assert answer.json() == {"deleted": True, "id": str(room_id)}
    for table in ("chats WHERE id", "messages WHERE chat_id", "chat_members WHERE chat_id"):
        assert count(world.db, f"SELECT count(*) FROM {table} = :c", c=room_id) == 0, table
    assert as_(world, "vic").get(f"/api/rooms/{room_id}").status_code == 404


# --------------------------------------------------------------------------- PRD-303: a product room's rules


def _a_product_room(world):
    import uuid

    from core.models.core import Chat
    from core.models.rooms import CHAT_KIND_ROOM, ROOM_KIND_PRODUCT

    room = Chat(user_id=world.boss.pk, workspace_id=world.home, title=f"product-{uuid.uuid4().hex[:8]}",
                kind=CHAT_KIND_ROOM, room_kind=ROOM_KIND_PRODUCT)
    world.db.add(room)
    world.db.flush()
    members.add_member(world.db, room, agent_id=world.scout)
    settle(world.db)
    return room


def test_a_person_names_no_end_user_and_adds_no_one_to_a_product_room(world):
    product_room = _a_product_room(world)

    end_user = _add(world, "ed", {"type": "end_user", "id": 1})
    for who in ("ed", "boss", "admin"):  # rooms:manage manages any room of the people, never a product's
        added = as_(world, who).post(f"/api/rooms/{product_room.id}/members", json={"type": "user", "id": world.vic.pk})
        assert added.status_code == 404, who
        removed = as_(world, who).delete(f"/api/rooms/{product_room.id}/members",
                                         params={"type": "agent", "id": world.scout})
        assert removed.status_code == 404, who

    assert end_user.status_code == 422
    assert count(world.db, "SELECT count(*) FROM chat_members WHERE chat_id = :c AND left_at IS NULL",
                 c=product_room.id) == 1


def test_a_person_may_not_be_a_member_of_a_product_room_through_its_key_routes():
    from pydantic import ValidationError

    from api.product_rooms_models import ProductMember

    with pytest.raises(ValidationError):
        ProductMember(type="user", id="9")
