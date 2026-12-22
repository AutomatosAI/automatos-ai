"""PRD-289 Wave 2 (D14, US-205): what the room and the read show of agents' asks.

* ``GET /api/rooms/{id}/messages`` (and the single-message shape): a message that is an ask carries ``ask``
  ``{id, state, reason, to: {type, id, name}, waits, replyMessageId}``; every other message ``"ask": null``; the
  asks of a page are read in ONE query. The reply is an ordinary message whose ``replyTo`` is the ask's message.
* ``GET /api/rooms/asks?agent_id=&limit=&before=``: one agent's asks, sent and received, newest first (read along
  its sent and its received index, each cut at the page, then merged), only from
  rooms the caller is an active member of, whatever their role (an owner or an admin of the workspace who is not
  in the room sees nothing of it); another workspace's agent, nothing; a server key and a widget key refused;
  404 while rooms are off. No ask text. Paged by ``before`` (an ask id) and ``limit``.

Real Postgres, the room ``world``. Not run locally: CI is the first run.
"""
from __future__ import annotations

import json

import pytest
from sqlalchemy import event, text

from config import config
from core.models.agent_asks import ASK_ANSWERED, ASK_REFUSED, ASK_WAITING, REASON_HOP_LIMIT
from core.models.rooms import CHAT_KIND_ROOM
from services.rooms import members, reads
from services.rooms.messages import save_room_message
from tests.helpers_prd289_asks import BODY, an_ask, ask_tables, asks, posted  # noqa: F401
from tests.helpers_prd289_rooms import as_, db_session, rooms_on, settle, world  # noqa: F401
from tests.helpers_prd289_turns import turns  # noqa: F401

FIXTURES = (db_session, rooms_on, world, turns, asks, ask_tables)
ASK_KEYS = {"id", "state", "reason", "to", "waits", "replyMessageId"}
ROW_KEYS = {"id", "direction", "other", "room", "state", "createdAt", "answeredAt"}


def _page(world, who="ed", **params):
    return as_(world, who).get(f"/api/rooms/{world.room.id}/messages", params=params).json()


def _asks_of(world, who, agent_id, **params):
    return as_(world, who).get("/api/rooms/asks", params={"agent_id": agent_id, **params})


# ── the ask field ─────────────────────────────────────────────────────────────

def test_a_message_that_is_an_ask_carries_it_and_every_other_message_carries_null(world, asks):
    root = posted(world)
    ask = an_ask(world, from_agent=world.scout, to_agent=asks.ada, root=root, waits=True)

    shown = {m["id"]: m for m in _page(world)["messages"]}

    assert shown[str(ask.message_id)]["ask"] == {
        "id": str(ask.id), "state": ASK_WAITING, "reason": None, "to": {"type": "agent", "id": asks.ada, "name": "Ada"},
        "waits": True, "replyMessageId": None}
    assert shown[root]["ask"] is None
    assert set(shown[str(ask.message_id)]["ask"]) == ASK_KEYS


def test_an_answered_ask_names_its_reply_and_the_reply_answers_the_asks_message(world, asks):
    root = posted(world)
    ask = an_ask(world, from_agent=world.scout, to_agent=asks.ada, root=root, state=ASK_ANSWERED)
    reply = save_room_message(world.db, world.room, [{"type": "text", "text": "Ten euros."}], author_agent_id=asks.ada,
                              reply_to_message_id=ask.message_id)
    world.db.execute(text("UPDATE agent_asks SET reply_message_id = :r WHERE id = :id"), {"r": reply.id, "id": ask.id})
    settle(world.db)

    shown = {m["id"]: m for m in _page(world)["messages"]}

    assert shown[str(ask.message_id)]["ask"]["replyMessageId"] == str(reply.id)
    assert shown[str(reply.id)]["replyTo"] == str(ask.message_id) and shown[str(reply.id)]["ask"] is None


def test_a_refused_ask_shows_its_reason_code(world, asks):
    root = posted(world)
    ask = an_ask(world, from_agent=world.scout, to_agent=asks.ada, root=root, state=ASK_REFUSED,
                 reason=REASON_HOP_LIMIT)

    shown = _page(world)["messages"]

    [line] = [m["ask"] for m in shown if m["id"] == str(ask.message_id)]
    assert (line["state"], line["reason"]) == (ASK_REFUSED, REASON_HOP_LIMIT)


def test_the_asks_of_a_page_are_read_in_one_query(world, asks):
    root = posted(world)
    for to_agent in (asks.ada, asks.bo, asks.ada):
        an_ask(world, from_agent=world.scout, to_agent=to_agent, root=root)
    statements = []

    def _seen(conn, cursor, statement, parameters, context, executemany):
        if "agent_asks" in statement:
            statements.append(statement)

    engine = world.db.get_bind()
    event.listen(engine, "before_cursor_execute", _seen)
    try:
        page = reads.messages_page(world.db, world.room, limit=50)
    finally:
        event.remove(engine, "before_cursor_execute", _seen)

    assert len(statements) == 1
    assert sum(1 for m in page["messages"] if m["ask"] is not None) == 3


def test_the_single_message_shape_carries_the_field(world, asks):
    answer = as_(world, "ed").post(f"/api/rooms/{world.room.id}/messages", json={"content": "hello"}).json()

    assert answer["ask"] is None


# ── GET /api/rooms/asks ───────────────────────────────────────────────────────

def _two_asks(world, asks):
    """Scout asked Ada; Bo asked Scout (later); in the room."""
    root = posted(world)
    sent = an_ask(world, from_agent=world.scout, to_agent=asks.ada, root=root)
    received = an_ask(world, from_agent=asks.bo, to_agent=world.scout, root=root, state=ASK_ANSWERED)
    return sent, received


def test_a_member_reads_an_agents_asks_sent_and_received_newest_first_and_no_text(world, asks):
    sent, received = _two_asks(world, asks)

    answer = _asks_of(world, "ed", world.scout)

    assert answer.status_code == 200, answer.text
    body = answer.json()
    assert [row["id"] for row in body["asks"]] == [str(received.id), str(sent.id)]
    assert (body["hasMore"], body["nextBefore"]) == (False, None)
    first, second = body["asks"]
    assert set(first) == ROW_KEYS
    assert (first["direction"], first["other"], first["state"]) == (
        "received", {"type": "agent", "id": asks.bo, "name": "Bo"}, ASK_ANSWERED)
    assert (second["direction"], second["other"]["id"]) == ("sent", asks.ada)
    assert first["room"] == {"id": str(world.room.id), "title": "Launch"}
    assert BODY not in json.dumps(body) and "ask 1" not in json.dumps(body)


@pytest.mark.parametrize("who", ["outsider", "boss", "admin"])
def test_someone_not_in_the_room_sees_none_of_its_asks_whatever_their_role(world, asks, who):
    _two_asks(world, asks)

    answer = _asks_of(world, who, world.scout)

    assert answer.status_code == 200 and answer.json() == {"asks": [], "hasMore": False, "nextBefore": None}


def test_an_agent_of_another_workspace_shows_nothing(world, asks):
    _two_asks(world, asks)

    assert _asks_of(world, "stranger", world.scout).json()["asks"] == []
    assert _asks_of(world, "ed", world.elsewhere).json()["asks"] == []


def test_a_member_who_left_the_room_sees_its_asks_no_more(world, asks):
    _two_asks(world, asks)
    members.mark_left(world.db, world.room.id, user_id=world.vic.pk)
    settle(world.db)

    assert _asks_of(world, "vic", world.scout).json()["asks"] == []


@pytest.mark.parametrize("who, code", [("server_key", 403), ("widget_key", 403), ("departed", 403)])
def test_keys_and_people_gone_from_the_workspace_are_refused(world, asks, who, code):
    assert _asks_of(world, who, world.scout).status_code == code


def test_the_read_is_not_found_while_rooms_are_off(world, asks, monkeypatch):
    monkeypatch.setattr(config, "ROOMS_ENABLED", False)

    for who in ("ed", "boss", "server_key"):
        answer = _asks_of(world, who, world.scout)
        assert (answer.status_code, answer.json()["detail"]) == (404, "Not found")


def test_the_read_pages_back_by_before_under_the_same_rule(world, asks):
    root = posted(world)
    made = [an_ask(world, from_agent=world.scout, to_agent=asks.ada, root=root) for _ in range(5)]

    first = _asks_of(world, "ed", world.scout, limit=2).json()
    second = _asks_of(world, "ed", world.scout, limit=2, before=first["nextBefore"]).json()
    third = _asks_of(world, "ed", world.scout, limit=2, before=second["nextBefore"]).json()

    newest_first = [str(ask.id) for ask in reversed(made)]
    assert [row["id"] for page in (first, second, third) for row in page["asks"]] == newest_first
    assert (first["hasMore"], second["hasMore"], third["hasMore"], third["nextBefore"]) == (True, True, False, None)


def test_an_agent_that_sent_and_received_reads_both_in_one_order_page_by_page(world, asks):
    """Scout sends and receives in turn; pages of two read every ask once, newest first, across both."""
    root = posted(world)
    made = []
    for n in range(7):
        sender, receiver = (world.scout, asks.ada) if n % 2 == 0 else (asks.bo, world.scout)
        made.append(an_ask(world, from_agent=sender, to_agent=receiver, root=root))

    pages, before = [], None
    for _ in range(4):
        page = _asks_of(world, "ed", world.scout, limit=2, **({"before": before} if before else {})).json()
        pages.append(page)
        before = page["nextBefore"]

    shown = [(row["id"], row["direction"]) for page in pages for row in page["asks"]]
    assert shown == [(str(ask.id), "sent" if n % 2 == 0 else "received") for n, ask in reversed(list(enumerate(made)))]
    assert [page["hasMore"] for page in pages] == [True, True, True, False] and pages[-1]["nextBefore"] is None


def test_the_agents_asks_are_read_along_its_sent_and_received_indexes(world, asks):
    from services.rooms.ask_views import _AGENT_ASKS_SQL

    _two_asks(world, asks)
    world.db.execute(text("SET LOCAL enable_seqscan = off"))
    world.db.execute(text("SET LOCAL enable_bitmapscan = off"))

    plan = "\n".join(world.db.execute(text(f"EXPLAIN {_AGENT_ASKS_SQL.text}"), {  # noqa: S608 — a fixed query
        "kind": CHAT_KIND_ROOM, "ws": str(world.home), "me": world.ed.pk, "agent": world.scout, "before": None,
        "lim": 3}).scalars().all())

    assert "ix_agent_asks_from_agent" in plan and "ix_agent_asks_to_agent" in plan, plan


def test_a_cursor_that_is_no_id_is_refused_and_one_the_caller_cannot_see_pages_nothing(world, asks):
    _, received = _two_asks(world, asks)

    assert _asks_of(world, "ed", world.scout, before="not-an-id").status_code == 422
    assert _asks_of(world, "outsider", world.scout, before=str(received.id)).json()["asks"] == []


@pytest.mark.parametrize("agent_id", [0, -1, 2**31])
def test_an_agent_id_out_of_range_is_refused(world, asks, agent_id):
    assert _asks_of(world, "ed", agent_id).status_code == 422
