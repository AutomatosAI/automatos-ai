"""PRD-289 Wave 1 (US-104, §5.3, D4): people talk in a room and no agent runs.

* Ten messages from two people, with no mention, start no agent turn: neither entry point an agent's
  turn runs through (``StreamingChatService.stream_response_with_agent``, chat's;
  ``AgentFactory.execute_with_prompt``, the board's, a schedule's and a channel's) is ever called. A
  message whose TEXT names an agent (``@Scout``) starts none either: a mention is data, never text.
* Each message is saved with its author, and every member reads each, with its author.
* A message is answered in the shape the message list uses; ``content`` alone is one text part.
* A room message is bounded text parts only: a part with a ``url``, an ``attachment_id``, another type,
  an extra field or blank text, too many parts, an over-long message, and a body with a field it does not
  name are each refused (422) and nothing is saved. A stored row's parts are shown unchanged.
* A mention of a member is saved with the message (each member once, in order); a mention of anyone who
  is not a member now (no member, another workspace's agent, a member who left the workspace) is refused
  and nothing is saved. A room viewer cannot post. A reply names a message of the same room only.

Real Postgres, the real routers and permission gate (``tests/helpers_prd289_rooms.py``).
"""
from __future__ import annotations

import pytest
from sqlalchemy import text

from api.rooms import VIEWERS_READ
from api.rooms_models import PARTS_IN_ONE_MESSAGE_MAX
from consumers.chatbot.service import StreamingChatService
from modules.agents.factory.agent_factory import AgentFactory
from services.rooms.mentions import NOT_A_MEMBER
from services.rooms.messages import save_room_message
from tests.helpers_prd289_rooms import (  # noqa: F401 - fixtures used by name
    as_, count, db_session, rooms_on, settle, world,
)

FIXTURES = (db_session, rooms_on, world)


@pytest.fixture
def agent_runs(monkeypatch):
    """Every call into the two agent entry points, recorded (and none expected)."""
    calls = []

    def _recorded(name):
        def _entry(*args, **kwargs):
            calls.append(name)
            raise AssertionError(f"an agent ran: {name}")
        return _entry

    monkeypatch.setattr(StreamingChatService, "stream_response_with_agent", _recorded("stream_response_with_agent"))
    monkeypatch.setattr(AgentFactory, "execute_with_prompt", _recorded("execute_with_prompt"))
    return calls


def _messages(world, who="ed"):
    return as_(world, who).get(f"/api/rooms/{world.room.id}/messages", params={"limit": 100}).json()["messages"]


def _count(world) -> int:
    return count(world.db, "SELECT count(*) FROM messages WHERE chat_id = :c", c=world.room.id)


def _post(world, who, **body):
    return as_(world, who).post(f"/api/rooms/{world.room.id}/messages", json=body)


# --------------------------------------------------------------------------- no agent runs


def test_ten_messages_from_two_people_start_no_agent_and_every_member_reads_each(world, agent_runs):
    said = []
    for n in range(10):
        who = ("ed", "vic")[n % 2]
        text = f"@Scout can you look at item {n}?" if n == 4 else f"item {n}"
        answer = _post(world, who, content=text)
        assert answer.status_code == 201, answer.text
        said.append((who, text, answer.json()["id"]))

    assert agent_runs == []
    assert _count(world) == 10
    authors = {"ed": world.ed.pk, "vic": world.vic.pk}
    for reader in ("ed", "vic", "watcher"):
        read = _messages(world, reader)
        assert [(m["id"], m["parts"][0]["text"]) for m in read] == [(mid, text) for _, text, mid in said]
        assert [m["author"]["id"] for m in read] == [authors[who] for who, _, _ in said]
        assert {m["role"] for m in read} == {"user"} and all(m["mentions"] == [] for m in read)


def test_a_message_is_answered_as_the_list_shows_it(world, agent_runs):
    answer = _post(world, "vic", content="  standup in five  ")

    posted = answer.json()
    assert answer.status_code == 201
    assert posted["author"] == {"type": "user", "id": world.vic.pk, "name": "Vic"}
    assert posted["parts"] == [{"type": "text", "text": "  standup in five  "}]
    assert posted == _messages(world)[-1]
    assert agent_runs == []


def test_parts_are_saved_as_sent(world):
    parts = [{"type": "text", "text": "see"}, {"type": "text", "text": "this"}]
    assert _post(world, "ed", parts=parts).json()["parts"] == parts


# --------------------------------------------------------------------------- mentions


def test_a_mention_of_members_is_saved_once_each_in_order(world, monkeypatch):
    # PRD-289 US-105: a mention of an agent answers with its turns' stream; the turns are not this test's.
    async def _no_turns(plan, progress):
        return
        yield  # an async generator that yields nothing

    async def _nothing_after(**_ended):
        return None

    monkeypatch.setattr("api.rooms_turns.produce", _no_turns)
    monkeypatch.setattr("api.rooms_turns.after_the_turns", lambda plan, progress: _nothing_after)
    mentions = [{"type": "user", "id": world.vic.pk}, {"type": "agent", "id": world.scout},
                {"type": "user", "id": world.vic.pk}]

    answer = _post(world, "ed", content="over to you", mentions=mentions)
    posted = _messages(world)[-1]

    assert answer.headers["X-Room-Message-Id"] == posted["id"]
    assert posted["mentions"] == [{"type": "user", "id": world.vic.pk}, {"type": "agent", "id": world.scout}]
    assert count(world.db, "SELECT count(*) FROM messages WHERE chat_id = :c AND mentions IS NOT NULL",
                 c=world.room.id) == 1


@pytest.mark.parametrize("mention", [
    lambda w: {"type": "user", "id": w.outsider.pk},
    lambda w: {"type": "user", "id": w.departed.pk},
    lambda w: {"type": "agent", "id": w.elsewhere},
    lambda w: {"type": "user", "id": w.stranger.pk},
], ids=["workspace member not in the room", "member who left the workspace", "another workspace's agent",
        "another workspace's person"])
def test_a_mention_of_a_non_member_is_refused_and_nothing_is_saved(world, agent_runs, mention):
    answer = _post(world, "ed", content="hello?", mentions=[{"type": "agent", "id": world.scout}, mention(world)])

    assert (answer.status_code, answer.json()["detail"]) == (422, NOT_A_MEMBER)
    assert _count(world) == 0 and agent_runs == []


@pytest.mark.parametrize("mentions", [[{"type": "team", "id": 1}], [{"type": "agent", "id": 0}], "@Scout"])
def test_a_malformed_mention_is_refused(world, mentions):
    assert _post(world, "ed", content="hello", mentions=mentions).status_code == 422
    assert _count(world) == 0


# --------------------------------------------------------------------------- refused posts


def test_a_room_viewer_cannot_post(world):
    answer = _post(world, "watcher", content="may I?")

    assert (answer.status_code, answer.json()["detail"]) == (403, VIEWERS_READ)
    assert _count(world) == 0


@pytest.mark.parametrize("body", [{}, {"content": "   "}, {"parts": [{"type": "text", "text": ""}]},
                                  {"content": "x" * 20001}])
def test_a_message_without_text_or_with_too_much_is_refused(world, body):
    assert _post(world, "ed", **body).status_code == 422
    assert _count(world) == 0


TEN_THOUSAND_AND_ONE = "y" * 10001


@pytest.mark.parametrize("body", [
    {"parts": [{"type": "text", "text": "see", "url": "https://example.invalid/x"}]},
    {"parts": [{"type": "text", "text": "see", "attachment_id": "a1"}]},
    {"parts": [{"type": "file", "url": "https://example.invalid/x", "mediaType": "image/png", "filename": "x.png"}]},
    {"parts": [{"type": "text", "text": "see", "note": "extra"}]},
    {"parts": [{"type": "text", "text": "  "}]},
    {"parts": [{"type": "text"}]},
    {"parts": [{"type": "text", "text": "a"}] * (PARTS_IN_ONE_MESSAGE_MAX + 1)},
    {"parts": [{"type": "text", "text": TEN_THOUSAND_AND_ONE}, {"type": "text", "text": TEN_THOUSAND_AND_ONE}]},
    {"content": "see", "attachment_ids": ["a1"]},
    {"content": "see", "parts": [{"type": "text", "text": "this"}]},
], ids=["url", "attachment_id", "file part", "extra field", "blank text", "no text", "too many parts",
        "over-long message", "attachment ids beside content", "parts and content"])
def test_a_room_message_takes_bounded_text_parts_only(world, body):
    answer = _post(world, "ed", **body)

    assert answer.status_code == 422, answer.text
    assert _count(world) == 0


def test_text_parts_and_content_are_saved_as_text_parts_only(world):
    _post(world, "ed", parts=[{"type": "text", "text": "first"}, {"type": "text", "text": "second"}])
    _post(world, "vic", content="third")

    stored = world.db.execute(text("SELECT parts FROM messages WHERE chat_id = :c ORDER BY created_at"),
                              {"c": world.room.id}).scalars().all()
    assert stored == [[{"type": "text", "text": "first"}, {"type": "text", "text": "second"}],
                      [{"type": "text", "text": "third"}]]


def test_a_stored_rows_parts_are_shown_unchanged(world):
    removed = save_room_message(world.db, world.room, [{"type": "removed"}], author_user_id=world.vic.pk)
    settle(world.db)

    shown = {m["id"]: m["parts"] for m in _messages(world)}

    assert shown[str(removed.id)] == [{"type": "removed"}]


def test_a_reply_names_a_message_of_this_room_only(world):
    first = _post(world, "vic", content="question").json()
    elsewhere = as_(world, "outsider").post(f"/api/rooms/{world.other_room.id}/messages", json={"content": "x"}).json()

    reply = _post(world, "ed", content="answer", replyTo=first["id"])
    stray = _post(world, "ed", content="answer", replyTo=elsewhere["id"])

    assert (reply.status_code, reply.json()["replyTo"]) == (201, first["id"])
    assert stray.status_code == 422
    assert _count(world) == 2
