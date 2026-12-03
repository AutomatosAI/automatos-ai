"""PRD-291 (D27): the run feed (``GET /api/activity/feed``) lists its reader's own chats and the workspace's
visitor conversations (``services.activity_chat_reader``).

* A member gets their own chats (``chats.user_id`` is theirs), each with its link (``source_url``), and the
  workspace's visitor conversations: a widget conversation (``widget_key_id``), a server key's conversation (its
  service user owns it, ``sdk_api_keys.service_user_id``), an end user's conversation (``end_user_id``) and a call
  on the phone lane (``voice_calls.fallback_chat_id`` on a row with no minted ``chat_id``). A visitor conversation
  carries a link only for the person whose chat it is.
* Another member's own chat, and a member's own call (a minted row), are in no one else's feed, with or without
  ``agent_id``, and in no total.
* A caller that is no person (no principal, a server key) gets the visitor conversations alone, as does Auto's
  feed tool called for no one; called for a person, the tool lists that person's chats too.
* Another workspace's chats are in no one's feed; rooms stay out.

Real Postgres (the schema ``create_all`` built), inside the suite's rolled-back transaction (``db_session``).
Not run locally: CI is the first run.
"""
from __future__ import annotations

import asyncio
import uuid
from datetime import datetime, timedelta
from types import SimpleNamespace as NS

import pytest
from sqlalchemy import text

from api.activity import get_activity_feed
from core.auth.server_key_gate import SDK_KEY_AUTH_TYPE
from core.models.core import Agent, Chat, Message
from core.models.rooms import CHAT_KIND_ROOM, ROOM_KIND_CHANNEL
from core.models.voice_calls import VoiceCall
from services.chat_answered_by import ANSWERED_BY_FIELD, LAST_AGENT_FIELD, LAST_AGENT_NAME_FIELD

WIDE_PAGE = 50
NOW = datetime.utcnow().replace(microsecond=0)
VISITOR_REF = "visitor-42"


def _person(db) -> int:
    tag = uuid.uuid4().hex[:10]
    return db.execute(text("INSERT INTO users (username, email, is_active) VALUES (:u, :e, true) RETURNING id"),
                      {"u": f"prd291c-{tag}", "e": f"prd291c-{tag}@example.invalid"}).scalar_one()


def _service_user_of_a_server_key(db, ws) -> int:
    """A server key of workspace ``ws`` and the service user its chat turns run as (never a member)."""
    person = _person(db)
    db.execute(text(
        "INSERT INTO sdk_api_keys (id, workspace_id, name, key_prefix, key_hash, key_type, service_user_id) "
        "VALUES (gen_random_uuid(), CAST(:ws AS uuid), 'product', 'ak_', :digest, 'server', :person)"),
        {"ws": str(ws), "digest": uuid.uuid4().hex, "person": person})
    return person


def _answered(agent_id) -> dict:
    """The record a chat holds once ``agent_id`` answered in it (``services.chat_answered_by``)."""
    return {LAST_AGENT_FIELD: agent_id, LAST_AGENT_NAME_FIELD: f"Agent {agent_id}", ANSWERED_BY_FIELD: [agent_id]}


def _chat(db, ws, owner, hours, last_context=None, **columns) -> str:
    """A chat of ``owner``'s in workspace ``ws`` (its message is there), last touched ``hours`` ago."""
    tag = uuid.uuid4().hex[:10]
    at = NOW - timedelta(hours=hours)
    chat = Chat(user_id=owner, workspace_id=ws, title=f"Talk {tag}", last_context=last_context or {},
                created_at=at, updated_at=at, **columns)
    db.add(chat)
    db.flush()
    db.add(Message(chat_id=chat.id, workspace_id=ws, role="user", parts=[{"type": "text", "text": "hello"}]))
    db.flush()
    return str(chat.id)


def _call(db, ws, person, *, bound_chat, fallback_chat) -> None:
    """A ``voice_calls`` row: a minted call holds its bound thread, a call on the phone lane holds none."""
    db.add(VoiceCall(call_id=f"call-{uuid.uuid4().hex[:12]}", workspace_id=ws, user_id=person,
                     chat_id=bound_chat, fallback_chat_id=fallback_chat, status="started"))
    db.flush()


@pytest.fixture
def world(db_session, seed_workspace):
    """Workspace W with members Ann and Bob and agent A; workspace V apart.

    W holds: Ann's chat and Bob's chat, each answered by A; Ann's own call (a minted row; its turns fell to a
    per-call chat); a call on the phone lane, attributed to Ann as the steward; a widget conversation answered
    by A; a server key's own conversation; an end user's conversation; a room of Ann's. V holds Ann's chat and a
    widget conversation.
    """
    db = db_session
    w, v = uuid.UUID(seed_workspace()), uuid.UUID(seed_workspace())
    ann, bob, host = _person(db), _person(db), _person(db)
    agent = Agent(name="Analyst", agent_type="custom", workspace_id=w, status="active")
    db.add(agent)
    db.flush()
    chats = NS(
        ann=_chat(db, w, ann, 1, _answered(agent.id)), bob=_chat(db, w, bob, 2, _answered(agent.id)),
        ann_call=_chat(db, w, ann, 3), phone=_chat(db, w, ann, 4),
        widget=_chat(db, w, host, 5, _answered(agent.id), widget_key_id=uuid.uuid4()),
        product=_chat(db, w, _service_user_of_a_server_key(db, w), 6),
        end_user=_chat(db, w, _person(db), 7, end_user_id=VISITOR_REF),
        room=_chat(db, w, ann, 8, kind=CHAT_KIND_ROOM, room_kind=ROOM_KIND_CHANNEL),
    )
    _call(db, w, ann, bound_chat=chats.ann, fallback_chat=chats.ann_call)
    _call(db, w, ann, bound_chat=None, fallback_chat=chats.phone)
    elsewhere = {_chat(db, v, ann, 1, _answered(agent.id)), _chat(db, v, host, 2, widget_key_id=uuid.uuid4())}
    return NS(db=db, w=w, ann=ann, bob=bob, agent=agent, chats=chats, elsewhere=elsewhere,
              visitors={chats.widget, chats.product, chats.end_user, chats.phone})


def _as(world, person) -> NS:
    return NS(workspace_id=world.w, user=NS(id=person))


def _feed(world, ctx, agent_id=None) -> dict:
    return get_activity_feed(type="chat", status=None, period="7d", limit=WIDE_PAGE, offset=0, agent_id=agent_id,
                             db=world.db, ctx=ctx)


def _ids(feed) -> set:
    return {item["id"] for item in feed["items"]}


def _links(feed) -> dict:
    return {item["id"]: item["source_url"] for item in feed["items"]}


# --------------------------------------------------------------------------- a member's feed


def test_a_phone_lane_call_whose_row_holds_no_workspace_is_a_visitor_conversation_too(world):
    """A call that arrived with no mint row keeps no workspace on its ``voice_calls`` row; its chat is in W."""
    late = _chat(world.db, world.w, world.ann, 9)
    _call(world.db, None, world.ann, bound_chat=None, fallback_chat=late)

    assert late in _ids(_feed(world, _as(world, world.bob)))


def test_a_member_gets_their_own_chats_with_their_links_and_the_visitor_conversations(world):
    c = world.chats
    feed = _feed(world, _as(world, world.ann))

    assert _ids(feed) == {c.ann, c.ann_call} | world.visitors
    assert feed["total"] == len(world.visitors) + 2
    links = _links(feed)
    assert links[c.ann] == f"/chat/{c.ann}" and links[c.ann_call] == f"/chat/{c.ann_call}"
    assert links[c.phone] == f"/chat/{c.phone}", "the steward opens the phone call's chat as their own"


def test_another_member_gets_neither_that_chat_nor_that_call_and_counts_neither(world):
    c = world.chats
    feed = _feed(world, _as(world, world.bob))

    assert _ids(feed) == {c.bob} | world.visitors
    assert c.ann not in _ids(feed) and c.ann_call not in _ids(feed)
    assert feed["total"] == len(world.visitors) + 1


def test_a_visitor_conversation_is_in_every_members_feed_with_a_link_only_for_its_owner(world):
    c = world.chats
    for person in (world.ann, world.bob):
        links = _links(_feed(world, _as(world, person)))
        assert world.visitors <= set(links)
        assert links[c.widget] is None and links[c.product] is None and links[c.end_user] is None
    assert _links(_feed(world, _as(world, world.bob)))[c.phone] is None


# --------------------------------------------------------------------------- with agent_id


def test_with_agent_id_the_readers_chat_the_agent_answered_is_listed_and_another_members_is_not(world):
    c = world.chats
    ann_feed = _feed(world, _as(world, world.ann), agent_id=world.agent.id)
    bob_feed = _feed(world, _as(world, world.bob), agent_id=world.agent.id)

    assert _ids(ann_feed) == {c.ann, c.widget} and ann_feed["total"] == 2
    assert _ids(bob_feed) == {c.bob, c.widget} and bob_feed["total"] == 2


# --------------------------------------------------------------------------- a caller that is no person


@pytest.mark.parametrize("caller", ["no principal", "server key"])
def test_a_caller_that_is_no_person_gets_the_visitor_conversations_alone(world, caller):
    ctx = (NS(workspace_id=world.w) if caller == "no principal"
           else NS(workspace_id=world.w, auth_type=SDK_KEY_AUTH_TYPE, api_key_id=uuid.uuid4(), user=NS(id=world.ann)))
    feed = _feed(world, ctx)

    assert _ids(feed) == world.visitors
    assert feed["total"] == len(world.visitors)
    assert all(link is None for link in _links(feed).values())


def test_autos_feed_tool_lists_the_askers_chats_and_for_no_one_the_visitor_conversations_alone(world):
    from modules.tools.discovery.handlers_activity import get_activity_feed as feed_tool
    from modules.tools.discovery.platform_executor import _DRIVER_AWARE_ACTIONS

    for_ann = asyncio.run(feed_tool(world.db, world.w, {"type": "chat", "_driving_user_id": world.ann}))
    for_no_one = asyncio.run(feed_tool(world.db, world.w, {"type": "chat"}))

    assert {item["id"] for item in for_ann["items"]} == {world.chats.ann, world.chats.ann_call} | world.visitors
    assert {item["id"] for item in for_no_one["items"]} == world.visitors
    assert "platform_get_activity_feed" in _DRIVER_AWARE_ACTIONS, "the person is the server's, never the model's"


# --------------------------------------------------------------------------- scoping


def test_another_workspaces_chats_and_rooms_are_in_no_ones_feed(world):
    for ctx in (_as(world, world.ann), _as(world, world.bob), NS(workspace_id=world.w)):
        ids = _ids(_feed(world, ctx))
        assert ids, "the workspace's own chats must show, or the test proves nothing"
        assert not ids & world.elsewhere
        assert world.chats.room not in ids
