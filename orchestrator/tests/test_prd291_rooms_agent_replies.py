"""PRD-291 US-307 (§4.11, D24; PRD-289 §5.5, D15): one agent's replies in rooms, ``GET /api/rooms/replies``.

* A member reads the messages the agent wrote in their rooms, newest first, each ``{id, room: {id, title},
  createdAt, excerpt}``, whatever their room role.
* Only from the rooms of this workspace the caller is an active member of: a room they are not in gives nothing,
  for a workspace owner and an admin too; a member who left gets nothing more from it; a membership row in a room of
  another workspace gives nothing. The rule is in the query, before the limit.
* Another workspace's agent, an unknown id and an agent with no reply the caller may see are the same empty page.
* What is not a reply is left out: an ask's own message, the note under an ask that was not taken, a failed or
  stopped turn's note, a turn's text in place of an answer it never got, a message with no words, a person's message.
  Every reply listed is a message the room's own read shows, and its excerpt is the room's own preview of it.
* Paging by ``before`` neither repeats nor skips (same-time replies too); a ``before`` that is no id is refused as
  the asks read refuses its own; a cursor the caller cannot see pages nothing.
* ``agent_id`` and ``limit`` are bounded; a server key, a widget key and a person gone from the workspace are refused;
  the route is 404 while rooms are off, and ``/replies`` is never read as a room's id.

Real Postgres and the room ``world`` (``tests/helpers_prd289_rooms.py``). Traced by hand, not run locally: CI is
the first run.
"""
from __future__ import annotations

import uuid
from datetime import datetime, timedelta

import pytest
from sqlalchemy import text

from api.rooms_models import ID_MAX
from config import config
from consumers.chatbot.empty_completion import NOTHING_SAID
from consumers.chatbot.turn_errors import TURN_ERROR_ORIGIN
from services.rooms import members
from services.rooms.ask_delivery import NOTE_ORIGIN
from services.rooms.messages import save_room_message
from services.rooms.reply_views import NOT_A_MESSAGE, REPLY_EXCERPT_MAX_CHARS
from services.rooms.views import preview
from tests.helpers_prd289_asks import an_ask, ask_tables, posted  # noqa: F401 - fixtures used by name
from tests.helpers_prd289_rooms import (  # noqa: F401 - fixtures used by name
    agent, as_, db_session, make_room, rooms_on, settle, world,
)

FIXTURES = (db_session, rooms_on, world, ask_tables)
pytestmark = pytest.mark.usefixtures("ask_tables")  # the read looks in ``agent_asks`` for an ask's own message

FIRST_SAID = datetime(2026, 12, 1, 9, 0)  # naive UTC, as ``messages.created_at`` is
EMPTY = {"replies": [], "hasMore": False, "nextBefore": None}
ROW_KEYS = {"id", "room", "createdAt", "excerpt", "parts"}


def said(world, words: str = "The survey says ten euros.", *, by=None, room=None, minute: int = 0,
         source=None, parts=None) -> str:
    """A message the agent (Scout unless ``by``) wrote in the room (Launch unless ``room``), ``minute`` minutes after
    ``FIRST_SAID``, committed; its id."""
    saved = save_room_message(world.db, room or world.room, parts or [{"type": "text", "text": words}],
                              author_agent_id=by or world.scout, source=source)
    world.db.execute(text("UPDATE messages SET created_at = :t WHERE id = :id"),
                     {"t": FIRST_SAID + timedelta(minutes=minute), "id": saved.id})
    settle(world.db)
    return str(saved.id)


def _replies(world, who: str = "ed", agent_id=None, **params):
    asked = world.scout if agent_id is None else agent_id  # 0 is an id to ask for, not "none given"
    return as_(world, who).get("/api/rooms/replies", params={"agent_id": asked, **params})


def _page(world, who: str = "ed", agent_id=None, **params) -> dict:
    answer = _replies(world, who, agent_id, **params)
    assert answer.status_code == 200, answer.text
    return answer.json()


def _ids(page: dict) -> list:
    return [row["id"] for row in page["replies"]]


def _scout_in_the_other_room(world) -> None:
    """Scout joins ``other_room`` (the outsider's; Ed is not in it)."""
    members.add_member(world.db, world.other_room, agent_id=world.scout, added_by_user_id=world.outsider.pk)
    settle(world.db)


# ── who sees what ─────────────────────────────────────────────────────────────

@pytest.mark.parametrize("who", ["ed", "vic", "watcher"])
def test_a_member_reads_the_agents_replies_in_their_rooms_newest_first_whatever_their_role(world, who):
    older = said(world, "First finding.", minute=1)
    newer = said(world, "Second finding.", minute=2)

    page = _page(world, who)

    assert _ids(page) == [newer, older]
    assert (page["hasMore"], page["nextBefore"]) == (False, None)
    first = page["replies"][0]
    assert set(first) == ROW_KEYS
    assert first["room"] == {"id": str(world.room.id), "title": "Launch"}
    assert first["excerpt"] == "Second finding."
    assert first["createdAt"].startswith("2026-12-01T09:02:00")


@pytest.mark.parametrize("who", ["outsider", "boss", "admin"])
def test_someone_not_in_the_room_gets_none_of_its_replies_whatever_their_workspace_role(world, who):
    said(world, minute=1)

    assert _page(world, who) == EMPTY


def test_a_room_the_caller_is_not_in_gives_nothing_and_the_rule_runs_before_the_limit(world):
    in_launch = said(world, "In Launch.", minute=1)
    _scout_in_the_other_room(world)
    in_the_other = said(world, "In the other room.", room=world.other_room, minute=2)  # Scout's newest

    limited = _page(world, "ed", limit=1)  # filtered after the limit, this page would be empty
    assert (_ids(limited), limited["hasMore"], limited["nextBefore"]) == ([in_launch], False, None)
    assert _ids(_page(world, "ed")) == [in_launch]
    assert _ids(_page(world, "outsider")) == [in_the_other]


def test_a_member_who_left_the_room_gets_its_replies_no_more(world):
    said(world, minute=1)
    members.mark_left(world.db, world.room.id, user_id=world.vic.pk)
    settle(world.db)

    assert _page(world, "vic") == EMPTY
    assert len(_page(world, "ed")["replies"]) == 1


def test_a_membership_row_in_another_workspaces_room_gives_nothing(world):
    """Ed holds a membership row in a room of ``away``; asking from ``home``, Ed reads nothing of it."""
    theirs = make_room(world.db, world.away, world.stranger.pk, title="Away room")
    world.db.execute(text(
        "INSERT INTO chat_members (id, chat_id, workspace_id, user_id, role) "
        "VALUES (CAST(:id AS uuid), :chat, CAST(:ws AS uuid), :user, 'member')"),
        {"id": str(uuid.uuid4()), "chat": theirs.id, "ws": str(world.away), "user": world.ed.pk})
    away_reply = said(world, "Away words.", by=world.elsewhere, room=theirs, minute=1)

    assert _page(world, "ed", world.elsewhere) == EMPTY
    assert _ids(_page(world, "stranger", world.elsewhere)) == [away_reply]  # the same read, from its own workspace


def test_another_workspaces_agent_an_unknown_id_and_an_agent_with_no_replies_are_all_the_same_empty_page(world):
    theirs = make_room(world.db, world.away, world.stranger.pk, title="Away room")
    said(world, "Away words.", by=world.elsewhere, room=theirs, minute=1)
    quiet = agent(world.db, world.home, "Quiet")
    members.add_member(world.db, world.room, agent_id=quiet, added_by_user_id=world.ed.pk)
    said(world, minute=2)
    settle(world.db)

    for agent_id in (world.elsewhere, ID_MAX, quiet):
        assert _page(world, "ed", agent_id) == EMPTY


# ── what a reply is ───────────────────────────────────────────────────────────

def test_what_is_not_a_reply_is_left_out(world):
    reply = said(world, "The survey says ten euros.", minute=1)
    said(world, "This reply did not come through.", source={"origin": TURN_ERROR_ORIGIN}, minute=2)
    said(world, "Ada could not take this ask, so it did not answer.", source={"origin": NOTE_ORIGIN}, minute=3)
    said(world, NOTHING_SAID, minute=4)
    said(world, parts=[{"type": "removed"}], minute=5)
    said(world, parts=[{"type": "text", "text": "  \n "}], minute=6)
    said(world, parts=[{"type": "reasoning", "text": "internal thought"}], minute=7)
    said(world, parts=[{"type": "narration", "text": "Checking files..."}], minute=8)
    posted(world, "Scout, thanks")  # a person's message

    assert _ids(_page(world)) == [reply]


def test_non_text_parts_never_bleed_into_reply_excerpts_or_no_answer_filter(world):
    reply = said(
        world,
        parts=[
            {"type": "reasoning", "text": NOTHING_SAID},
            {"type": "narration", "text": "Looking up the status..."},
            {"type": "text", "text": "All systems nominal."},
        ],
        minute=1,
    )

    rows = _page(world)["replies"]
    assert [(r["id"], r["excerpt"]) for r in rows] == [(reply, "All systems nominal.")]
    assert rows[0]["parts"] == [
        {"type": "reasoning", "reasoning": NOTHING_SAID},
        {"type": "narration", "narration": "Looking up the status..."},
        {"type": "text", "text": "All systems nominal."},
    ]


def test_an_asks_own_message_is_not_a_reply_and_the_answer_to_it_is(world):
    ada = agent(world.db, world.home, "Ada")
    members.add_member(world.db, world.room, agent_id=ada, added_by_user_id=world.ed.pk)
    ask = an_ask(world, from_agent=world.scout, to_agent=ada, root=posted(world))
    answer = save_room_message(world.db, world.room, [{"type": "text", "text": "Ten euros."}], author_agent_id=ada,
                               reply_to_message_id=ask.message_id)
    settle(world.db)

    assert _page(world) == EMPTY  # Scout wrote only the ask
    assert _ids(_page(world, "ed", ada)) == [str(answer.id)]


def test_each_reply_is_a_message_the_rooms_own_read_shows_with_the_rooms_own_preview(world):
    long_words = "word " * 100
    said(world, "Short.", minute=1)
    said(world, long_words, minute=2)

    shown = {m["id"]: m for m in as_(world, "ed").get(f"/api/rooms/{world.room.id}/messages").json()["messages"]}
    replies = _page(world)["replies"]

    assert {row["id"] for row in replies} <= set(shown)
    for row in replies:
        assert row["excerpt"] == preview(shown[row["id"]]["parts"], REPLY_EXCERPT_MAX_CHARS)
    assert len(replies[0]["excerpt"]) == REPLY_EXCERPT_MAX_CHARS and replies[0]["excerpt"].endswith("…")


# ── paging ────────────────────────────────────────────────────────────────────

def test_the_read_pages_back_by_before_and_neither_repeats_nor_skips(world):
    made = [(said(world, f"Reply {n}.", minute=minute), minute) for n, minute in enumerate((1, 2, 2, 3, 3))]

    pages, before = [], None
    for _ in range(3):
        page = _page(world, limit=2, **({"before": before} if before else {}))
        pages.append(page)
        before = page["nextBefore"]

    newest_first = [mid for mid, _ in sorted(made, key=lambda pair: (pair[1], uuid.UUID(pair[0])), reverse=True)]
    assert [rid for page in pages for rid in _ids(page)] == newest_first
    assert [page["hasMore"] for page in pages] == [True, True, False] and pages[-1]["nextBefore"] is None


def test_a_cursor_that_is_no_id_is_refused_and_one_the_caller_cannot_see_pages_nothing(world):
    said(world, minute=1)
    _scout_in_the_other_room(world)
    unseen = said(world, "In the other room.", room=world.other_room, minute=2)

    refused = _replies(world, before="not-an-id")
    assert (refused.status_code, refused.json()["detail"]) == (422, NOT_A_MESSAGE)
    assert _page(world, before=unseen) == EMPTY
    assert _page(world, before=str(uuid.uuid4())) == EMPTY


# ── bounds, gates and the switch ──────────────────────────────────────────────

@pytest.mark.parametrize("agent_id", [0, -1, ID_MAX + 1, "scout", "1.5"])
def test_an_agent_id_out_of_bounds_is_refused(world, agent_id):
    assert _replies(world, agent_id=agent_id).status_code == 422


@pytest.mark.parametrize("limit", [0, 101, "many"])
def test_a_limit_out_of_bounds_is_refused(world, limit):
    assert _replies(world, limit=limit).status_code == 422


def test_the_route_needs_an_agent_and_is_never_read_as_a_rooms_id(world):
    answer = as_(world, "ed").get("/api/rooms/replies")

    assert answer.status_code == 422  # under /{room_id} it would be 404 "Room not found"


@pytest.mark.parametrize("who", ["server_key", "widget_key", "departed"])
def test_keys_and_people_gone_from_the_workspace_are_refused(world, who):
    said(world, minute=1)

    assert _replies(world, who).status_code == 403


def test_the_read_is_not_found_while_rooms_are_off(world, monkeypatch):
    monkeypatch.setattr(config, "ROOMS_ENABLED", False)

    for who in ("ed", "boss", "server_key"):
        answer = _replies(world, who)
        assert (answer.status_code, answer.json()["detail"]) == (404, "Not found")
