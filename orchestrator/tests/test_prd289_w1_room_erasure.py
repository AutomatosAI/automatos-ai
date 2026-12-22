"""PRD-289 Wave 1 (§5.11, US-109): erasing a person removes the text of their messages in rooms and
leaves a "removed" line; it never deletes a room other people are in.

``services.rooms.erasure.erase_person_from_rooms`` runs before the person's ``users`` row is deleted
(``services.workspace_purge._delete_person``, the one place a person's row is deleted), in the same
transaction. Proven here:

* their message in a room keeps its row and place: ``parts`` is exactly ``[{"type": "removed"}]``,
  ``attachments`` empty, ``mentions``, ``author_user_id``, ``retrieval_context`` and ``context_trace``
  cleared; everyone else's messages keep their words; the agent's reply to their message loses its
  retrieval and context traces (the retrieval trace holds the question), a reply to anyone else keeps
  them;
* a mention of them in someone else's message is gone, the other mentions kept in order; a list left
  empty is NULL;
* their memberships are gone;
* a room they created passes to another active person (an owner or member, active in the workspace):
  a room owner first, else the longest-standing member; never a room viewer. A room where nothing is
  anyone else's (no other person ever a member, no other person's message) is deleted. A room that
  holds something of someone else's but has no such person (everyone else left, or only viewers are
  left) stays, its creator's row passed to the workspace's owner; when the workspace's owner is the
  person erased, it is deleted with them;
* the routes' rule for leaving holds: in a room they were in, with people left and no room owner among
  those still active in the workspace, the longest-standing ``member`` becomes its owner, in the same
  transaction; with an owner left, nobody is promoted; a room viewer, and a person no longer active in
  the workspace, are never promoted;
* their personal chats are untouched by the step (the ``users`` row's cascade takes them, as today);
* end to end, a purge that deletes its owner's row leaves their room in another workspace standing,
  handed over, its one other person now its room owner, with the removed line; without the step the row's cascade would delete that room.

Real Postgres. Not run locally: CI is the first run.
"""
from __future__ import annotations

import json
import uuid
from types import SimpleNamespace as NS

import pytest
from sqlalchemy import text

from core.models.core import Chat
from core.models.rooms import (
    CHAT_KIND_ROOM, MEMBER_ROLE_MEMBER, MEMBER_ROLE_OWNER, MEMBER_ROLE_VIEWER, ROOM_KIND_CHANNEL, ROOM_KIND_STANDUP,
)
from services.rooms import members
from services.rooms.erasure import MESSAGE_PART_REMOVED, erase_person_from_rooms
from services.rooms.messages import save_room_message
from tests.helpers_prd289_rooms import stagger

REMOVED = [{"type": MESSAGE_PART_REMOVED}]


def _say(words):
    return [{"type": "text", "text": words}]


def _person(db) -> int:
    tag = uuid.uuid4().hex[:10]
    return db.execute(text("INSERT INTO users (username, email, is_active) VALUES (:u, :e, true) RETURNING id"),
                      {"u": f"prd289e-{tag}", "e": f"prd289e-{tag}@example.invalid"}).scalar_one()


def _room(db, workspace, creator, kind=ROOM_KIND_CHANNEL):
    room = Chat(user_id=creator, workspace_id=workspace, title=f"room-{uuid.uuid4().hex[:8]}",
                kind=CHAT_KIND_ROOM, room_kind=kind)
    db.add(room)
    db.flush()
    return room


def _message(db, message_id):
    return db.execute(text("SELECT parts, attachments, mentions, author_user_id, author_agent_id, "
                           "retrieval_context, context_trace FROM messages WHERE id = :id"), {"id": message_id}).one()


def _owner_of(db, chat_id):
    return db.execute(text("SELECT user_id FROM chats WHERE id = :id"), {"id": chat_id}).scalar()


def _role_of(db, chat_id, user_id):
    return members.person_membership(db, chat_id, user_id).role


def _active_in(db, workspace, user_id, active=True):
    db.execute(text("INSERT INTO workspace_members (workspace_id, user_id, role, is_active) "
                    "VALUES (CAST(:w AS uuid), :u, 'member', :a)"), {"w": str(workspace), "u": user_id, "a": active})


def _no_longer_active_in(db, workspace, user_id):
    db.execute(text("UPDATE workspace_members SET is_active = false WHERE workspace_id = CAST(:w AS uuid) "
                    "AND user_id = :u"), {"w": str(workspace), "u": user_id})


@pytest.fixture
def world(db_session, seed_workspace):
    """Ana (to be erased) made a room with Ben and Cy and an agent, a solo room, a room everyone else
    left, and has a personal chat; she is also in Ben's room. Each said something; Ben mentioned her.
    Wanda owns the workspace and is in none of its rooms."""
    db = db_session
    workspace = uuid.UUID(seed_workspace())
    ana, ben, cy, wanda = _person(db), _person(db), _person(db), _person(db)
    db.execute(text("UPDATE workspaces SET owner_id = :o WHERE id = CAST(:w AS uuid)"), {"o": wanda, "w": str(workspace)})
    for person in (ana, ben, cy):
        _active_in(db, workspace, person)
    agent = db.execute(text("INSERT INTO agents (name, agent_type, workspace_id, status, configuration) "
                            "VALUES ('Scout', 'custom', CAST(:w AS uuid), 'active', CAST('{}' AS jsonb)) RETURNING id"),
                       {"w": str(workspace)}).scalar_one()
    shared, solo, deserted = _room(db, workspace, ana), _room(db, workspace, ana, ROOM_KIND_STANDUP), _room(db, workspace, ana)
    bens = _room(db, workspace, ben)
    members.add_member(db, shared, user_id=ana, role=MEMBER_ROLE_OWNER)
    members.add_member(db, shared, user_id=cy)                 # the longest-standing person after Ana
    members.add_member(db, shared, user_id=ben, role=MEMBER_ROLE_OWNER)  # a room owner: Ben is the heir
    members.add_member(db, shared, agent_id=agent)
    members.add_member(db, solo, user_id=ana, role=MEMBER_ROLE_OWNER)
    members.add_member(db, solo, agent_id=agent)
    members.add_member(db, deserted, user_id=ana, role=MEMBER_ROLE_OWNER)
    members.add_member(db, deserted, user_id=cy)
    members.mark_left(db, deserted.id, user_id=cy)
    members.add_member(db, bens, user_id=ben, role=MEMBER_ROLE_OWNER)
    members.add_member(db, bens, user_id=ana)
    personal = Chat(user_id=ana, workspace_id=workspace, title=f"personal-{uuid.uuid4().hex[:8]}")
    db.add(personal)
    db.flush()

    hers = save_room_message(db, shared, _say("my salary is in the doc"), author_user_id=ana,
                             mentions=[{"type": "user", "id": ben}, {"type": "agent", "id": agent}])
    db.execute(text("UPDATE messages SET attachments = CAST(:a AS jsonb), retrieval_context = CAST(:r AS jsonb), "
                    "context_trace = CAST(:t AS jsonb) WHERE id = :id"),
               {"a": json.dumps([{"name": "payslip.pdf"}]), "r": json.dumps({"document_ids": [1]}),
                "t": json.dumps({"mode": "room"}), "id": hers.id})
    in_bens = save_room_message(db, bens, _say("count me in"), author_user_id=ana)
    bens_words = save_room_message(db, shared, _say("thanks Ana"), author_user_id=ben,
                                   mentions=[{"type": "agent", "id": agent}, {"type": "user", "id": ana},
                                             {"type": "user", "id": cy}])
    only_her = save_room_message(db, bens, _say("Ana?"), author_user_id=ben, mentions=[{"type": "user", "id": ana}])
    reply = save_room_message(db, shared, _say("noted"), author_agent_id=agent, reply_to_message_id=hers.id)
    db.flush()
    return NS(db=db, workspace=workspace, ana=ana, ben=ben, cy=cy, wanda=wanda, agent=agent, shared=shared, solo=solo,
              deserted=deserted, bens=bens, personal=personal, hers=hers, in_bens=in_bens,
              bens_words=bens_words, only_her=only_her, reply=reply)


def test_her_words_in_rooms_become_the_removed_line(world):
    erase_person_from_rooms(world.db, world.ana)

    for message_id in (world.hers.id, world.in_bens.id):
        row = _message(world.db, message_id)
        assert row.parts == REMOVED
        assert (row.attachments, row.mentions, row.author_user_id, row.author_agent_id) == ([], None, None, None)
        assert (row.retrieval_context, row.context_trace) == (None, None)
    reply = world.db.execute(text("SELECT reply_to_message_id, parts FROM messages WHERE id = :id"),
                             {"id": world.reply.id}).one()
    assert (reply.reply_to_message_id, reply.parts) == (world.hers.id, _say("noted"))


def _traced(db, message_id):
    db.execute(text("UPDATE messages SET retrieval_context = CAST(:r AS jsonb), context_trace = CAST(:t AS jsonb) "
                    "WHERE id = :id"), {"r": json.dumps({"query": "what is my salary"}),
                                        "t": json.dumps({"mode": "room"}), "id": message_id})


def test_the_traces_on_the_agents_reply_to_her_go_and_a_reply_to_someone_else_keeps_its(world):
    to_ben = save_room_message(world.db, world.shared, _say("sure"), author_agent_id=world.agent,
                               reply_to_message_id=world.bens_words.id)
    for message_id in (world.reply.id, to_ben.id):
        _traced(world.db, message_id)

    erased = erase_person_from_rooms(world.db, world.ana)

    reply, kept = _message(world.db, world.reply.id), _message(world.db, to_ben.id)
    assert (reply.retrieval_context, reply.context_trace, reply.parts) == (None, None, _say("noted"))
    assert (kept.retrieval_context, kept.context_trace) == ({"query": "what is my salary"}, {"mode": "room"})
    assert erased.reply_traces_cleared == 1


def test_a_reply_in_another_room_keeps_its_traces(world):
    """A reply's traces go only when it answers her message in the same room."""
    elsewhere = save_room_message(world.db, world.bens, _say("seen"), author_agent_id=world.agent)
    world.db.execute(text("UPDATE messages SET reply_to_message_id = :hers WHERE id = :id"),
                     {"hers": world.hers.id, "id": elsewhere.id})
    for message_id in (world.reply.id, elsewhere.id):
        _traced(world.db, message_id)

    erased = erase_person_from_rooms(world.db, world.ana)

    kept = _message(world.db, elsewhere.id)
    assert (kept.retrieval_context, kept.context_trace) == ({"query": "what is my salary"}, {"mode": "room"})
    assert _message(world.db, world.reply.id).retrieval_context is None
    assert erased.reply_traces_cleared == 1


def test_mentions_of_her_go_and_the_rest_stay_in_order(world):
    erase_person_from_rooms(world.db, world.ana)

    assert _message(world.db, world.bens_words.id).mentions == [{"type": "agent", "id": world.agent},
                                                                {"type": "user", "id": world.cy}]
    assert _message(world.db, world.bens_words.id).parts == _say("thanks Ana")
    assert _message(world.db, world.only_her.id).mentions is None


def _ids(*rows):
    """The rows' ids, read before the step under test may delete a row (its object can then never load)."""
    return [row.id for row in rows]


def test_her_rooms_pass_to_an_owner_or_go_when_she_was_their_only_person(world):
    shared, bens, solo, deserted = _ids(world.shared, world.bens, world.solo, world.deserted)

    erased = erase_person_from_rooms(world.db, world.ana)

    assert _owner_of(world.db, shared) == world.ben          # a room owner before the longest-standing
    assert _owner_of(world.db, bens) == world.ben
    assert _owner_of(world.db, solo) is None                 # deleted, its messages and members with it
    assert _owner_of(world.db, deserted) == world.wanda      # Cy was in it: it stays, the workspace owner's
    assert (erased.rooms_handed_over, erased.rooms_deleted) == (2, 1)
    assert members.is_active_agent(world.db, shared, world.agent)


def test_a_room_she_had_left_that_holds_others_words_stays_with_the_workspace_owner(world):
    room = _room(world.db, world.workspace, world.ana)
    members.add_member(world.db, room, user_id=world.ana, role=MEMBER_ROLE_OWNER)
    members.add_member(world.db, room, user_id=world.cy)
    theirs = save_room_message(world.db, room, _say("the plan is in the doc"), author_user_id=world.cy)
    members.mark_left(world.db, room.id, user_id=world.cy)
    members.mark_left(world.db, room.id, user_id=world.ana)

    erase_person_from_rooms(world.db, world.ana)

    assert _owner_of(world.db, room.id) == world.wanda
    assert _message(world.db, theirs.id).parts == _say("the plan is in the doc")
    assert members.person_membership(world.db, room.id, world.wanda) is None  # the creator's row only


def test_with_no_heir_in_a_workspace_she_owns_the_room_goes_with_her(world):
    world.db.execute(text("UPDATE workspaces SET owner_id = :o WHERE id = CAST(:w AS uuid)"),
                     {"o": world.ana, "w": str(world.workspace)})

    deserted, shared = _ids(world.deserted, world.shared)

    erase_person_from_rooms(world.db, world.ana)

    assert _owner_of(world.db, deserted) is None
    assert _owner_of(world.db, shared) == world.ben


def test_a_room_viewer_is_never_promoted_nor_inherits(world):
    room = _room(world.db, world.workspace, world.ana)
    rows = [members.add_member(world.db, room, user_id=world.ana, role=MEMBER_ROLE_OWNER),
            members.add_member(world.db, room, user_id=world.ben, role=MEMBER_ROLE_VIEWER),  # before Cy
            members.add_member(world.db, room, user_id=world.cy)]
    stagger(world.db, rows)

    erase_person_from_rooms(world.db, world.ana)

    assert (_role_of(world.db, room.id, world.ben), _role_of(world.db, room.id, world.cy)) == (
        MEMBER_ROLE_VIEWER, MEMBER_ROLE_OWNER)
    assert _owner_of(world.db, room.id) == world.cy


def test_with_only_viewers_left_nobody_is_promoted_and_the_workspace_owner_inherits(world):
    room = _room(world.db, world.workspace, world.ana)
    members.add_member(world.db, room, user_id=world.ana, role=MEMBER_ROLE_OWNER)
    members.add_member(world.db, room, user_id=world.ben, role=MEMBER_ROLE_VIEWER)

    erased = erase_person_from_rooms(world.db, world.ana)

    assert _role_of(world.db, room.id, world.ben) == MEMBER_ROLE_VIEWER
    assert _owner_of(world.db, room.id) == world.wanda
    assert erased.owners_promoted == 0


def test_with_a_room_owner_left_nobody_is_promoted(world):
    erased = erase_person_from_rooms(world.db, world.ana)

    assert _role_of(world.db, world.shared.id, world.cy) == MEMBER_ROLE_MEMBER
    assert _role_of(world.db, world.shared.id, world.ben) == MEMBER_ROLE_OWNER
    assert erased.owners_promoted == 0


def test_without_an_owner_the_longest_standing_person_inherits_and_becomes_its_owner(world):
    members.mark_left(world.db, world.shared.id, user_id=world.ben)

    erased = erase_person_from_rooms(world.db, world.ana)

    assert _owner_of(world.db, world.shared.id) == world.cy
    assert _role_of(world.db, world.shared.id, world.cy) == MEMBER_ROLE_OWNER
    assert erased.owners_promoted == 1


def test_a_room_she_owned_but_did_not_create_gets_an_owner(world):
    room = _room(world.db, world.workspace, world.ben)
    members.add_member(world.db, room, user_id=world.ana, role=MEMBER_ROLE_OWNER)
    members.add_member(world.db, room, user_id=world.ben)

    erase_person_from_rooms(world.db, world.ana)

    assert _role_of(world.db, room.id, world.ben) == MEMBER_ROLE_OWNER
    assert _owner_of(world.db, room.id) == world.ben


def test_a_person_no_longer_active_in_the_workspace_is_never_promoted(world):
    members.mark_left(world.db, world.shared.id, user_id=world.ben)
    _no_longer_active_in(world.db, world.workspace, world.cy)

    erased = erase_person_from_rooms(world.db, world.ana)

    assert _role_of(world.db, world.shared.id, world.cy) == MEMBER_ROLE_MEMBER
    assert erased.owners_promoted == 0
    assert _owner_of(world.db, world.shared.id) == world.wanda  # Cy is no heir either: the workspace owner is


def test_her_memberships_go_and_her_personal_chat_is_left_to_the_cascade(world):
    erase_person_from_rooms(world.db, world.ana)

    left = world.db.execute(text("SELECT count(*) FROM chat_members WHERE user_id = :u"), {"u": world.ana}).scalar()
    assert left == 0
    assert _owner_of(world.db, world.personal.id) == world.ana


def test_the_user_row_can_then_go_and_the_shared_rooms_stay(world):
    shared, bens, personal = _ids(world.shared, world.bens, world.personal)
    erase_person_from_rooms(world.db, world.ana)
    # workspace_members.user_id has no ON DELETE (core/workspaces/models.py): the purge deletes the
    # workspace's member rows before the person's row, so the test does too.
    world.db.execute(text("DELETE FROM workspace_members WHERE user_id = :u"), {"u": world.ana})
    world.db.execute(text("DELETE FROM users WHERE id = :u"), {"u": world.ana})

    assert _owner_of(world.db, shared) == world.ben and _owner_of(world.db, bens) == world.ben
    assert _owner_of(world.db, personal) is None
    count = world.db.execute(text("SELECT count(*) FROM messages WHERE chat_id = :c"), {"c": shared}).scalar()
    assert count == 3


def test_a_person_in_no_room_changes_nothing(world):
    nobody = _person(world.db)
    assert erase_person_from_rooms(world.db, nobody).counts() == {}


# --------------------------------------------------------------------------- PRD-303: an end user's erase


def test_an_end_users_erase_leaves_the_same_removed_line_and_never_touches_a_persons_words(world, monkeypatch):
    """The full end-user erase is ``tests/test_prd303_end_user_erasure.py``; here, its line is a person's line, and
    neither erase reaches what is the other's."""
    from core.models.rooms import ROOM_KIND_PRODUCT
    from services.rooms import product_erasure

    monkeypatch.setattr(product_erasure, "clear_fields", lambda marked: 0)
    records = [uuid.UUID(str(world.db.execute(text(
        "INSERT INTO end_users (id, workspace_id, end_user_id) VALUES (gen_random_uuid(), CAST(:w AS uuid), :e) "
        "RETURNING id"), {"w": str(world.workspace), "e": end_user_id}).scalar_one())) for end_user_id in ("p-7", "p-8")]
    product = _room(world.db, world.workspace, world.ben, ROOM_KIND_PRODUCT)
    for record, name in zip(records, ("Ana", "Bo")):
        members.add_member(world.db, product, end_user_record_id=record, display_name=name)
    theirs = save_room_message(world.db, product, _say("my salary is in the doc"), author_end_user_record_id=records[0])
    world.db.flush()

    erased = product_erasure.erase_end_user_from_product_rooms(world.db, records[0])

    assert _message(world.db, theirs.id).parts == REMOVED  # the same line a person's erase leaves
    assert (erased.messages_erased, erased.rooms_deleted) == (1, 0)  # Bo is still in the room: it stays
    assert _message(world.db, world.hers.id).parts == _say("my salary is in the doc")  # a person's words: kept
    assert erase_person_from_rooms(world.db, world.ana).messages_removed == 2  # hers, in her rooms only


# --------------------------------------------------------------------------- end to end, through the purge


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    yield eng
    eng.dispose()


def _run(new_session, sql, **params):
    s = new_session()
    try:
        result = s.execute(text(sql), params)
        row = result.fetchone() if result.returns_rows else None
        s.commit()
        return row
    finally:
        s.close()


def test_a_purge_that_deletes_its_owner_leaves_their_room_elsewhere_standing(new_session, monkeypatch):
    from config import config
    from services import gdpr_service, workspace_purge

    async def kept_sign_in(clerk_user_id):
        return True

    monkeypatch.setattr(config, "AUTH_EDITION", "saas")
    monkeypatch.setattr(workspace_purge, "_build_s3_client", lambda: None)
    monkeypatch.setattr(gdpr_service, "_erase_durable_memory", lambda ws, subject_id=None: 0)
    monkeypatch.setattr(gdpr_service, "_erase_field_memory", lambda ws, subject_id=None: 0)
    monkeypatch.setattr(workspace_purge, "_delete_clerk_user", kept_sign_in)
    tag = uuid.uuid4().hex[:8]
    ana = _run(new_session, "INSERT INTO users (username, email) VALUES (:u, :e) RETURNING id",
               u=f"prd289p-a-{tag}", e=f"prd289p-a-{tag}@example.invalid").id
    ben = _run(new_session, "INSERT INTO users (username, email) VALUES (:u, :e) RETURNING id",
               u=f"prd289p-b-{tag}", e=f"prd289p-b-{tag}@example.invalid").id
    gone, other = str(uuid.uuid4()), str(uuid.uuid4())
    _run(new_session, "INSERT INTO workspaces (id, name, owner_id, deleted_at) VALUES (CAST(:id AS uuid), "
         "'prd289 gone', :o, now())", id=gone, o=ana)
    _run(new_session, "INSERT INTO workspaces (id, name) VALUES (CAST(:id AS uuid), 'prd289 other')", id=other)
    room, message = str(uuid.uuid4()), str(uuid.uuid4())
    _run(new_session, "INSERT INTO chats (id, user_id, workspace_id, title, visibility, kind, room_kind) VALUES "
         "(CAST(:id AS uuid), :u, CAST(:w AS uuid), 'ops', 'private', 'room', 'channel')", id=room, u=ana, w=other)
    _run(new_session, "INSERT INTO workspace_members (workspace_id, user_id, role, is_active) VALUES "
         "(CAST(:w AS uuid), :u, 'member', true)", w=other, u=ben)
    for person, role in ((ana, MEMBER_ROLE_OWNER), (ben, MEMBER_ROLE_MEMBER)):
        _run(new_session, "INSERT INTO chat_members (id, chat_id, workspace_id, user_id, role) VALUES "
             "(CAST(:id AS uuid), CAST(:c AS uuid), CAST(:w AS uuid), :u, :r)",
             id=str(uuid.uuid4()), c=room, w=other, u=person, r=role)
    _run(new_session, "INSERT INTO messages (id, chat_id, workspace_id, role, parts, author_user_id) VALUES "
         "(CAST(:id AS uuid), CAST(:c AS uuid), CAST(:w AS uuid), 'user', CAST(:p AS jsonb), :u)",
         id=message, c=room, w=other, p=json.dumps(_say("my number is 555")), u=ana)
    try:
        result = workspace_purge.purge_workspace_sync(uuid.UUID(gone))

        assert result.skipped_reason is None and result.rows_deleted.get("users") == 1
        assert _run(new_session, "SELECT count(*) AS n FROM users WHERE id = :u", u=ana).n == 0
        assert _run(new_session, "SELECT user_id FROM chats WHERE id = CAST(:c AS uuid)", c=room).user_id == ben
        promoted = _run(new_session, "SELECT role FROM chat_members WHERE chat_id = CAST(:c AS uuid) AND user_id = :u",
                        c=room, u=ben)
        assert promoted.role == MEMBER_ROLE_OWNER   # she was its one owner: Ben is its owner now
        said = _run(new_session, "SELECT parts, author_user_id FROM messages WHERE id = CAST(:m AS uuid)", m=message)
        assert (said.parts, said.author_user_id) == (REMOVED, None)
    finally:
        s = new_session.sweep()
        s.execute(text("DELETE FROM chats WHERE workspace_id = CAST(:w AS uuid)"), {"w": other})
        s.execute(text("DELETE FROM workspace_members WHERE workspace_id = CAST(:w AS uuid)"), {"w": other})
        s.execute(text("DELETE FROM workspaces WHERE id = ANY(CAST(:ws AS uuid[]))"), {"ws": [gone, other]})
        s.execute(text("DELETE FROM users WHERE id = ANY(:u)"), {"u": [ana, ben]})
        s.commit()
        s.close()
