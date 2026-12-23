"""PRD-303 US-C2, US-C3, US-C4, §5.4 to §5.6: reading and posting in a product's room, and an agent's post.

* **Reading** (``GET .../messages?endUserId=``): a page for an end user who is an active member, consent on
  record and no erase started; anyone else gets the room's 404. Members are named as the product knows them.
* **An end user's post**: saved with them as its author. Mentions name agents by public id and end users by
  end-user id, each a member now (422 otherwise, nothing saved), each agent a lean agent. With no agent
  mentioned, the saved message (201); with agents, their turns as the room's stream, each for the end user, as the
  key's service user, with no person's authority (the mark names the end user, no person), as a product's turn
  (``server_key``, no end user's own memory), with the post's app context in that turn's prompt only.
* **App context** is checked before anything is saved (422 past ``APP_CONTEXT_MAX_CHARS``), is in no saved
  message and no page, and a turn carrying it keeps nothing in the room's field.
* **No private memory** (US-C2): the room turn reads none of the asker's one-to-one memory.
* **An agent's post** (``POST .../agent-posts``): one reply posted by an agent member, its ``source`` naming the
  key; the instruction is the turn's request and is saved nowhere; the turn runs as a later run does. The
  ``Idempotency-Key`` is required: the same key and body answer the posted message again and start nothing; the
  same key with another body is 409; an agent that is not a member is 404 and frees the key; a busy room is 503
  and frees the key; a turn that posted nothing is 503 and the same key runs it again; a second post for a room
  with one waiting is 503 at once; any other failure frees the key and is raised; a replay whose message is gone is
  404; a reply saved by a request that died before recording it is answered as a replay, not posted again.
* **An erase that begins meanwhile**: a post checked before it saves nothing (404); a turn running when it begins
  saves no reply.
* **What leaves core is text**: a page shows text parts, the "removed" line and ``{origin}`` only; the stream a post
  answers carries the turn's start (the agent's public id), its text, errors in fixed words and its end with the
  saved id (``tests/test_prd303_product_stream.py``: withdrawn text, error words, lean read again).

Real Postgres and the real routers; the agent is the PRD-289 stand-in (``tests/helpers_prd289_turns.py``), which
also records what each turn was given. Not run locally: CI is the first run.
"""
from __future__ import annotations

import asyncio
import json
import uuid
from contextlib import asynccontextmanager
from types import SimpleNamespace as NS

import pytest
from sqlalchemy import text

from api.agent_execute import REPLAYED_HEADER
from api.rooms_turns import MESSAGE_ID_HEADER
from config import config
from tests.helpers_prd289_rooms import count, db_session, rooms_on, settle, world  # noqa: F401
from tests.helpers_prd289_turns import RAISE, FakeAgent, Kept, data_frames, frames
from tests.helpers_prd303_rooms import (  # noqa: F401 - fixtures used by name
    ROUTE, an_agent, end_user, make_product_room, product, products_on, service_user_of,
)

FIXTURES = (db_session, rooms_on, world, products_on, product)
APP_CONTEXT = {"level": 3, "streak": "9 days"}
RENDERED = json.dumps(APP_CONTEXT, ensure_ascii=False, sort_keys=True)
INSTRUCTION = "Cheer the room on: someone just hit a nine-day streak."


class _Recorded(FakeAgent):
    """The PRD-289 stand-in, also recording the turn's lean request and whether its field turn is closed."""

    def __init__(self, db, workspace_id, calls, script, seen):
        super().__init__(db, workspace_id, calls, script)
        self._seen = seen

    async def stream_response_with_agent(self, *, lean_request=None, **kwargs):
        from core.security.end_user_turn import stores_no_memory
        from services.rooms.field_turn import current_field_turn

        self._seen.append(NS(lean=lean_request, field_closed=current_field_turn().closed,
                             stores_nothing=stores_no_memory()))
        async for chunk in super().stream_response_with_agent(**kwargs):
            yield chunk


@pytest.fixture
def product_turns(world, product, monkeypatch) -> NS:
    """The turns' session is the test's; each agent is a recording stand-in."""
    calls, script, seen = [], {}, []
    monkeypatch.setattr("services.rooms.turns.SessionLocal", lambda: Kept(world.db))
    monkeypatch.setattr("services.rooms.turns.streaming_service",
                        lambda db, workspace_id: _Recorded(db, workspace_id, calls, script, seen))
    return NS(calls=calls, script=script, seen=seen)


def _messages(product, room, end_user_id="player-7", **params):
    return product.client.get(f"{ROUTE}/{room['id']}/messages", params={"endUserId": end_user_id, **params})


def _post(product, room, **body):
    return product.client.post(f"{ROUTE}/{room['id']}/messages", json={"endUserId": "player-7", **body})


def _agent_post(product, room, key="post-1", **body):
    sent = {"agentId": product.coach.public_id, "instruction": INSTRUCTION, **body}
    headers = {"Idempotency-Key": key} if key is not None else {}
    return product.client.post(f"{ROUTE}/{room['id']}/agent-posts", json=sent, headers=headers)


def _rows(db, room):
    return db.execute(text(
        "SELECT id, author_agent_id, author_user_id, author_end_user_record_id, parts, mentions, source, "
        "context_trace FROM messages WHERE chat_id = CAST(:c AS uuid) ORDER BY created_at, id"),
        {"c": room["id"]}).all()


def _said_anywhere(rows, words):
    return any(words in json.dumps([r.parts, r.mentions, r.source, r.context_trace], default=str) for r in rows)


# --------------------------------------------------------------------------- reading


def test_an_end_user_reads_their_rooms_messages(product, product_turns):
    room = make_product_room(product)
    _post(product, room, content="hello coach")

    page = _messages(product, room)

    assert page.status_code == 200
    body = page.json()
    assert (body["hasMore"], body["nextBefore"]) == (False, None)
    (message,) = body["messages"]
    assert message["author"] == {"type": "end_user", "id": "player-7", "name": "Ana"}
    assert message["parts"] == [{"type": "text", "text": "hello coach"}] and message["role"] == "user"


def test_anyone_but_an_active_member_with_consent_gets_the_rooms_404(world, product):
    room = make_product_room(product)
    not_in_it = _messages(product, room, "player-8")
    unknown = _messages(product, room, "player-9")
    world.db.execute(text("UPDATE end_users SET erasing_at = now() WHERE id = CAST(:r AS uuid)"),
                     {"r": product.records["player-7"]})
    settle(world.db)
    erasing = _messages(product, room)
    posted = _post(product, room, content="hi")

    assert [r.status_code for r in (not_in_it, unknown, erasing, posted)] == [404, 404, 404, 404]
    assert {r.json()["detail"] for r in (not_in_it, unknown, erasing)} == {"Room not found"}
    assert _rows(world.db, room) == []


# --------------------------------------------------------------------------- an end user's post


def test_a_post_with_no_agent_mentioned_is_saved_and_answered(world, product, product_turns):
    room = make_product_room(product, end_user("player-7", "Ana"), end_user("player-8", "Bo"),
                             an_agent(product.coach.public_id))
    posted = _post(product, room, content="nice one", mentions=[{"type": "end_user", "id": "player-8"}])

    assert posted.status_code == 201
    body = posted.json()
    assert body["author"] == {"type": "end_user", "id": "player-7", "name": "Ana"}
    assert body["mentions"] == [{"type": "end_user", "id": "player-8"}]
    (row,) = _rows(world.db, room)
    assert (str(row.author_end_user_record_id), row.author_user_id, row.author_agent_id) == (
        product.records["player-7"], None, None)
    assert row.mentions == [{"type": "end_user", "id": product.records["player-8"]}]  # as core keeps it
    assert product_turns.calls == []


def test_a_mention_starts_the_agents_turn_for_the_end_user_as_the_keys_service_user(world, product, product_turns):
    room = make_product_room(product)
    answer = _post(product, room, content="how am I doing?", appContext=APP_CONTEXT,
                   mentions=[{"type": "agent", "id": product.coach.public_id}])

    assert answer.status_code == 200, answer.text
    asked = answer.headers[MESSAGE_ID_HEADER]
    (start,) = data_frames(answer.text, "room-turn")
    assert (start["data"]["agentName"], start["data"]["replyTo"]) == ("Coach", asked)
    (call,) = product_turns.calls
    assert (call["chat_id"], call["agent_id"], call["user_id"], call["is_super_admin"]) == (
        room["id"], product.coach.id, service_user_of(world.db, product.key), False)
    mark = call["mark"]
    assert (mark.asker_id, mark.end_user_record_id, mark.later, mark.message_id) == (
        None, product.records["player-7"], False, asked)
    (seen,) = product_turns.seen
    assert (seen.lean.server_key, seen.lean.end_user, seen.lean.app_context) == (True, None, RENDERED)
    assert seen.field_closed is True and seen.stores_nothing is True
    replies = [r for r in _rows(world.db, room) if r.author_agent_id is not None]
    assert [(r.author_agent_id, r.parts[0]["text"]) for r in replies] == [(product.coach.id, f"answer from "
                                                                                            f"{product.coach.id}")]


def test_the_turns_input_names_the_end_user_by_their_display_name(product, product_turns):
    room = make_product_room(product)
    _post(product, room, content="how am I doing?", mentions=[{"type": "agent", "id": product.coach.public_id}])

    (call,) = product_turns.calls
    said = str(call["messages"])
    assert '"Ana"' in said and "how am I doing?" in said  # the name, quoted as every member's is
    assert product.records["player-7"] not in said  # the consent record's id is never shown to the model


def test_app_context_is_in_no_saved_message_and_no_page(world, product, product_turns):
    room = make_product_room(product)
    secret = "streak-secret-9d"
    _post(product, room, content="hi", appContext={"marker": secret},
          mentions=[{"type": "agent", "id": product.coach.public_id}])
    _post(product, room, content="and again", appContext=secret)

    assert not _said_anywhere(_rows(world.db, room), secret)
    assert secret not in _messages(product, room).text
    assert product_turns.seen[0].lean.app_context == json.dumps({"marker": secret})


def test_app_context_past_its_limit_is_refused_before_anything_is_saved(world, product, product_turns, monkeypatch):
    monkeypatch.setattr(config, "APP_CONTEXT_MAX_CHARS", 10)
    room = make_product_room(product)
    refused = _post(product, room, content="hi", appContext="x" * 11,
                    mentions=[{"type": "agent", "id": product.coach.public_id}])

    assert refused.status_code == 422 and "limit is 10" in refused.json()["detail"]
    assert _rows(world.db, room) == [] and product_turns.calls == []


@pytest.mark.parametrize("mention, status", [
    ({"type": "end_user", "id": "player-8"}, 422),
    ({"type": "end_user", "id": "player-9"}, 422),
    ({"type": "agent", "id": "00000000-0000-4000-8000-000000000303"}, 422),
    ({"type": "agent", "id": "42"}, 422),
    ({"type": "user", "id": "9"}, 422),
], ids=["an end user not in the room", "an unknown end user", "an agent not in the room", "an internal id",
        "a person"])
def test_a_mention_of_no_member_is_refused_and_nothing_is_saved(world, product, product_turns, mention, status):
    room = make_product_room(product)
    refused = _post(product, room, content="hi", mentions=[mention])

    assert refused.status_code == status
    assert _rows(world.db, room) == [] and product_turns.calls == []


def test_an_agent_that_is_no_longer_lean_is_refused_and_nothing_is_saved(world, product, product_turns,
                                                                        monkeypatch):
    room = make_product_room(product)
    monkeypatch.setattr(config, "LEAN_TURNS_ENABLED", False)
    refused = _post(product, room, content="hi", mentions=[{"type": "agent", "id": product.coach.public_id}])

    assert refused.status_code == 422
    assert _rows(world.db, room) == [] and product_turns.calls == []


# --------------------------------------------------------------------------- an agent's post


def test_an_agent_posts_once_as_itself_and_the_instruction_is_saved_nowhere(world, product, product_turns):
    room = make_product_room(product)
    posted = _agent_post(product, room, appContext=APP_CONTEXT)

    assert posted.status_code == 201, posted.text
    body = posted.json()
    assert body["author"] == {"type": "agent", "id": product.coach.public_id, "name": "Coach"}
    assert body["source"] == {"origin": "product_post"}  # its origin alone: the key's id stays in core
    assert REPLAYED_HEADER not in posted.headers
    (row,) = _rows(world.db, room)
    assert str(row.id) == body["id"] and row.author_agent_id == product.coach.id
    assert row.source["api_key_id"] == str(product.key.api_key_id)  # saved: which key asked (§5.6)
    assert not _said_anywhere([row], INSTRUCTION) and not _said_anywhere([row], RENDERED)

    (call,) = product_turns.calls
    assert INSTRUCTION in str(call["messages"])  # the turn's request, marked as the product's words
    mark = call["mark"]
    assert (mark.asker_id, mark.end_user_record_id, mark.later, mark.message_id) == (None, None, True, None)
    assert call["user_id"] == service_user_of(world.db, product.key)
    (seen,) = product_turns.seen
    assert (seen.lean.server_key, seen.lean.end_user, seen.lean.app_context) == (True, None, RENDERED)


def test_the_same_key_and_body_answer_the_posted_message_and_start_nothing(world, product, product_turns):
    room = make_product_room(product)
    first = _agent_post(product, room)
    again = _agent_post(product, room)

    assert (first.status_code, again.status_code) == (201, 201)
    assert again.json() == first.json()
    assert again.headers[REPLAYED_HEADER] == "true"
    assert len(product_turns.calls) == 1 and len(_rows(world.db, room)) == 1


def test_the_same_key_with_another_body_is_refused(world, product, product_turns):
    room = make_product_room(product)
    _agent_post(product, room)
    other = _agent_post(product, room, instruction="Something else entirely.")

    assert other.status_code == 409
    assert len(product_turns.calls) == 1 and len(_rows(world.db, room)) == 1


@pytest.mark.parametrize("key", [None, "", "has a space", "x" * 300], ids=["none", "empty", "space", "too long"])
def test_the_idempotency_key_is_required_and_checked(world, product, product_turns, key):
    room = make_product_room(product)
    refused = _agent_post(product, room, key=key)

    assert refused.status_code == 422
    assert product_turns.calls == [] and _rows(world.db, room) == []


def test_an_agent_that_is_not_a_member_is_404_and_the_key_is_free_again(world, product, product_turns):
    room = make_product_room(product)
    refused = _agent_post(product, room, agentId=product.helper.public_id)
    assert refused.status_code == 404 and product_turns.calls == []

    added = product.client.post(f"{ROUTE}/{room['id']}/members", json=an_agent(product.helper.public_id))
    assert added.status_code == 201
    retried = _agent_post(product, room, agentId=product.helper.public_id)
    assert retried.status_code == 201 and retried.json()["author"]["id"] == product.helper.public_id


def test_a_busy_room_is_503_posts_nothing_and_frees_the_key(world, product, product_turns, monkeypatch):
    from services.rooms import turns as room_turns

    room = make_product_room(product)

    @asynccontextmanager
    async def _busy(plan):
        raise room_turns.RoomBusy()
        yield  # pragma: no cover - never reached

    with monkeypatch.context() as patched:
        patched.setattr(room_turns, "holding_the_room", _busy)
        busy = _agent_post(product, room)
    assert busy.status_code == 503 and product_turns.calls == [] and _rows(world.db, room) == []

    retried = _agent_post(product, room)
    assert retried.status_code == 201 and REPLAYED_HEADER not in retried.headers


def test_a_turn_that_posted_nothing_is_503_and_the_same_key_runs_it_again(world, product, product_turns):
    room = make_product_room(product)
    product_turns.script[product.coach.id] = RAISE
    failed = _agent_post(product, room)
    assert failed.status_code == 503 and _rows(world.db, room) == []

    product_turns.script.clear()
    retried = _agent_post(product, room)
    assert retried.status_code == 201 and len(product_turns.calls) == 2
    assert len(_rows(world.db, room)) == 1


def test_a_second_agent_post_to_a_room_with_one_waiting_is_busy_at_once_and_frees_its_key(world, product,
                                                                                           product_turns):
    """An agent post runs its turn on the route's worker thread. While one waits for the room or runs, another for
    the same room is "busy" at once: it holds no thread waiting, starts nothing, and its key is free to retry."""
    from api.product_rooms_posts import ROOM_BUSY
    from services.rooms import in_flight

    room = make_product_room(product)
    assert in_flight.take_agent_post(room["id"])  # the first post, waiting for the room
    try:
        busy = _agent_post(product, room, key="post-2")
    finally:
        in_flight.free_agent_post(room["id"])

    assert busy.status_code == 503 and busy.json()["detail"] == ROOM_BUSY
    assert product_turns.calls == [] and _rows(world.db, room) == []
    retried = _agent_post(product, room, key="post-2")
    assert retried.status_code == 201 and REPLAYED_HEADER not in retried.headers
    assert in_flight.take_agent_post(room["id"])  # the place was given back after the post
    in_flight.free_agent_post(room["id"])


def test_any_other_failure_frees_the_key_and_is_raised(world, product, product_turns, monkeypatch):
    """A failure the route does not answer itself (neither "busy" nor a refusal) is raised as it is; the key's row
    is not left running until its time runs out, so the same key runs the post again."""
    import api.product_rooms_posts as posts
    from services.rooms import in_flight

    room = make_product_room(product)

    async def _broken(plan):
        raise RuntimeError("the queue is down")

    with monkeypatch.context() as patched:
        patched.setattr(posts, "post_once", _broken)
        with pytest.raises(RuntimeError, match="the queue is down"):
            _agent_post(product, room)
    assert count(world.db, "SELECT count(*) FROM chat_turn_keys WHERE api_key_id = CAST(:k AS uuid)",
                 k=str(product.key.api_key_id)) == 0
    assert in_flight.take_agent_post(room["id"])  # the room's place was given back
    in_flight.free_agent_post(room["id"])

    retried = _agent_post(product, room)
    assert retried.status_code == 201 and len(_rows(world.db, room)) == 1


def test_a_replay_whose_message_is_gone_is_not_found(world, product, product_turns):
    from api.product_rooms_posts import MESSAGE_GONE

    room = make_product_room(product)
    first = _agent_post(product, room)
    world.db.execute(text("DELETE FROM messages WHERE id = CAST(:m AS uuid)"), {"m": first.json()["id"]})
    settle(world.db)
    again = _agent_post(product, room)

    assert again.status_code == 404 and again.json()["detail"] == MESSAGE_GONE
    assert len(product_turns.calls) == 1


def test_a_reply_saved_by_a_request_that_died_before_recording_it_is_answered_not_posted_again(world, product,
                                                                                            product_turns):
    """The process died after the agent's reply was saved and before its key was marked done: the key's row still
    reads as running, and past ``INFLIGHT_TTL_S`` it is presumed dead. A retry finds the reply by its marker (made
    from the key and the Idempotency-Key, never shown to a product) and answers it as a replay; nothing runs."""
    from services.chat_turns import INFLIGHT_TTL_S

    room = make_product_room(product)
    first = _agent_post(product, room, key="crash-1")
    world.db.execute(text(
        "UPDATE chat_turn_keys SET state = 'running', answer_message_id = NULL, "
        "created_at = now() - make_interval(secs => :s) WHERE idempotency_key = 'crash-1'"), {"s": INFLIGHT_TTL_S + 60})
    settle(world.db)

    again = _agent_post(product, room, key="crash-1")
    other_key = _agent_post(product, room, key="crash-2")

    assert first.status_code == 201 and again.status_code == 201
    assert again.headers.get(REPLAYED_HEADER) == "true" and again.json()["id"] == first.json()["id"]
    assert other_key.status_code == 201 and REPLAYED_HEADER not in other_key.headers
    assert len(product_turns.calls) == 2 and len(_rows(world.db, room)) == 2
    (marked,) = [r for r in _rows(world.db, room) if str(r.id) == first.json()["id"]]
    assert marked.source.get("post_key") and "post_key" not in json.dumps(again.json())
    state = world.db.execute(text("SELECT state, answer_message_id FROM chat_turn_keys "
                                  "WHERE idempotency_key = 'crash-1'")).one()
    assert (state.state, str(state.answer_message_id)) == ("done", first.json()["id"])


# --------------------------------------------------------------------------- an erase that begins meanwhile


def test_an_erase_that_begins_after_the_post_is_checked_saves_nothing(world, product, product_turns, monkeypatch):
    """The erase marks its start on the end user's consent record and then removes their words. A post checked
    before the mark is read again, in the transaction that saves it (``record_held``): once the mark is there,
    nothing is saved and the answer is the room's 404."""
    import api.product_rooms_posts as posts

    room = make_product_room(product)
    checked = posts.internal_mentions

    def _erase_begins(db, the_room, refs):
        db.execute(text("UPDATE end_users SET erasing_at = now() WHERE id = CAST(:r AS uuid)"),
                   {"r": product.records["player-7"]})
        return checked(db, the_room, refs)

    monkeypatch.setattr(posts, "internal_mentions", _erase_begins)
    refused = _post(product, room, content="my salary is 40k")

    assert refused.status_code == 404 and refused.json()["detail"] == "Room not found"
    assert _rows(world.db, room) == [] and product_turns.calls == []


def test_a_turn_running_when_its_askers_erase_begins_posts_no_reply(world, product, product_turns):
    room = make_product_room(product)

    def _erase_begins(db):
        db.execute(text("UPDATE end_users SET erasing_at = now() WHERE id = CAST(:r AS uuid)"),
                   {"r": product.records["player-7"]})
        db.commit()

    product_turns.script[product.coach.id] = _erase_begins
    answer = _post(product, room, content="how am I doing?", mentions=[{"type": "agent", "id": product.coach.public_id}])

    assert answer.status_code == 200 and len(product_turns.calls) == 1
    assert [r for r in _rows(world.db, room) if r.author_agent_id is not None] == []  # no reply, and no note
    (end,) = data_frames(answer.text, "room-turn-end")
    assert end["data"] == {"agentId": product.coach.public_id, "messageId": None}


# --------------------------------------------------------------------------- what leaves core is text


def test_a_page_shows_text_parts_and_a_source_of_its_origin_alone(world, product, product_turns):
    """An agent's saved reply holds its receipts, reasoning and narration as parts of their own, and a ``source``
    may hold internal ids. A product relays a page to its end users: it is shown the text parts and the "removed"
    line, each as ``{type, text}`` or ``{type}``, and ``{origin}``; never attachments."""
    from core.models.core import Chat
    from services.rooms.messages import save_room_message

    room = make_product_room(product)
    chat = world.db.get(Chat, uuid.UUID(room["id"]))
    parts = [{"type": "receipts", "receipts": [{"tool": "platform_list_tasks", "ok": True}]},
             {"type": "reasoning", "reasoning": "the rota lives on ticket 42"},
             {"type": "narration", "narration": "Looking at the board."},
             {"type": "text", "text": "Your shift moved to Tuesday.", "providerMetadata": {"id": "internal"}}]
    save_room_message(world.db, chat, parts, author_agent_id=product.coach.id,
                      source={"origin": "turn_error", "label": "Error", "code": "turn_failed", "agent_id": 42,
                              "api_key_id": str(product.key.api_key_id)},
                      attachments=[{"path": "/workspace/rota.xlsx"}])
    save_room_message(world.db, chat, [{"type": "removed"}],
                      author_end_user_record_id=uuid.UUID(product.records["player-7"]))
    settle(world.db)

    page = _messages(product, room).json()["messages"]
    (agents,) = [m for m in page if m["author"]["type"] == "agent"]
    (removed,) = [m for m in page if m["author"]["type"] == "end_user"]

    assert agents["parts"] == [{"type": "text", "text": "Your shift moved to Tuesday."}]
    assert agents["source"] == {"origin": "turn_error"} and "attachments" not in agents
    assert removed["parts"] == [{"type": "removed"}] and removed["source"] is None
    shown = json.dumps([agents, removed])
    for kept in ("ticket 42", "Looking at the board", "platform_list_tasks", "internal", "rota.xlsx",
                 str(product.key.api_key_id)):
        assert kept not in shown


def test_the_stream_a_post_answers_carries_only_what_shows_a_reply_being_written(world, product, product_turns):
    """A product's stream: the turn starting (the agent by its public id), the reply's text, and the turn ending
    with the id of what it saved. The chat-id, finish, usage, reasoning and every other frame stay in core."""
    room = make_product_room(product)
    answer = _post(product, room, content="how am I doing?", mentions=[{"type": "agent", "id": product.coach.public_id}])

    shown = frames(answer.text)
    (start,) = data_frames(answer.text, "room-turn")
    (end,) = data_frames(answer.text, "room-turn-end")
    reply = [r for r in _rows(world.db, room) if r.author_agent_id is not None]

    assert {prefix for prefix, _payload in shown} <= {"d", "0", "e"}
    assert [payload["type"] for prefix, payload in shown if prefix == "d"] == ["room-turn", "room-turn-end"]
    assert start["data"] == {"agentId": product.coach.public_id, "agentName": "Coach",
                             "replyTo": answer.headers[MESSAGE_ID_HEADER]}
    assert [payload for prefix, payload in shown if prefix == "0"] == [f"answer from {product.coach.id}"]
    assert end["data"] == {"agentId": product.coach.public_id, "messageId": str(reply[0].id)}


def test_a_failed_turns_error_reaches_the_product_in_words(world, product, product_turns):
    room = make_product_room(product)
    product_turns.script[product.coach.id] = RAISE
    answer = _post(product, room, content="how am I doing?", mentions=[{"type": "agent", "id": product.coach.public_id}])

    errors = [payload for prefix, payload in frames(answer.text) if prefix == "e"]
    (end,) = data_frames(answer.text, "room-turn-end")
    (note,) = [r for r in _rows(world.db, room) if r.author_agent_id is not None]

    assert errors and all(set(error) <= {"message", "code"} and error["message"] for error in errors)
    assert end["data"] == {"agentId": product.coach.public_id, "messageId": str(note.id)}  # the failure's note


# --------------------------------------------------------------------------- no private memory (US-C2)


def test_a_room_turn_reads_none_of_its_askers_one_to_one_memory():
    """The end user's own memory lives in their namespace (``mem:{ws}:end_user:{id}``), read only on their own
    one-to-one turn (``end_user_turn``). A room turn they asked for runs as a product's turn naming no end user, so
    a search of the workspace's memory never names their namespace, and the turn has no viewer."""
    from core.security.end_user_turn import EndUser, end_user_turn, keys_own_turn, turn_viewer
    from core.security.room_turn import room_turn
    from services.rooms.turns import AgentCall, RoomTurnPlan, _lean_request, turn_mark_of
    from tests.test_afp_w3_end_user_recall import THEIRS, WORKSPACE, WS, _namespaces, _store

    plan = RoomTurnPlan(workspace_id=WS, room_id="5d1c2f9e-0000-4000-8000-000000000303", message_id=None,
                        asker_id=None, asker_is_super_admin=False, agents=(AgentCall(agent_id=42, name="Coach"),),
                        end_user_record_id="7b0e3c1a-0000-4000-8000-000000000303", runs_as_user_id=5,
                        app_context="level 3")
    lean = _lean_request(plan)
    store, filters = _store()

    with room_turn(turn_mark_of(plan, plan.agents[0])), keys_own_turn(lean):
        asyncio.run(store.search("my streak", WORKSPACE, workspace_id=WS))
        viewer = turn_viewer("user:5")
    with end_user_turn(EndUser(WS, "player-7")):  # their own one-to-one turn does read it
        asyncio.run(store.search("my streak", WORKSPACE, workspace_id=WS))

    assert lean.end_user is None and viewer is None
    assert _namespaces(filters[0]) == {WORKSPACE}
    assert THEIRS in _namespaces(filters[1])
