"""PRD-289 Wave 4 (US-402, D12): a person mentioned in a room gets one push on each phone, and only then.

From the message to the sender, on Postgres, with the real announcer
(``services.notification_events.room_mention``), the real fan-out (``services.push.fanout.deliver``) and
the real rules (``services.push.room_rules``); a fake sender records what Expo would be sent and a fake
Redis holds the once-only marks. The announcer's hand-off to the push threads is recorded, and each
event handed over is then delivered on the test's own session.

* A mentioned member, active in the workspace, not the author, who has not muted the room, gets one
  push per phone: "Ed mentioned you in Launch" under the rooms label, with the room's id, the message's
  id and the event kind; never the message's text, in the lines or the data.
* Nothing for: a person who is not a member, a member who left, a member no longer active in the
  workspace, the author, a member who muted the room (and again after unmuting), a phone whose app did
  not register the ``room_mention`` category, a person whose push switch for it is off, the workspace's
  quiet hours, rooms switched off.
* Once: a person mentioned twice gets one push; two phones get one each; a second delivery of the same
  mention (a retry) sends nothing more; without Redis nothing is sent.
* Bell row (Issue #1806): a mention writes one in-app ``notifications`` row per mentioned active,
  unmuted room member (not the author), linked to the room (``link_type='room'``), while the notification
  dispatcher still refuses a ``room_mention`` raised through it (no bell row, no external channel).
* What the lock screen shows: under the workspace's redaction switch (``push.redact_questions``) the
  generic line under the rooms label, naming neither the author nor the room, for a person's or an
  agent's mention; a person with no display name is ``UNNAMED_PERSON``, never their username (which can
  be an email address), while the room's own name lookup (``names_of``) still answers the username.
* The post: ``POST /api/rooms/{room_id}/messages`` hands one event per mentioned person to the push
  threads after the commit (an agent mentioned too is no push); a sender that fails, or a hand-off that
  raises, never fails the post; while rooms are off every room route is 404, so nothing is posted or
  pushed.

CI's test database has no ``notifications`` or ``notification_preferences`` (no model), so the rig runs
``prd128_notifications``' own DDL inside the test's transaction, rolled back with it.
"""
from __future__ import annotations

import asyncio
import importlib.util
import json
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, MagicMock

import pytest
from sqlalchemy import text

from config import config
from core.models.mobile_devices import MobileDevice
from core.models.rooms import MEMBER_ROLE_MEMBER
from core.services import notification_dispatcher
from core.services.notification_dispatcher import NotificationDispatcher
from services.notification_events import room_mention
from services.push import fanout, room_rules
from services.push.fanout import PushEvent
from services.push.payload import ROOM_MENTION_LINE, with_redact_questions
from services.push.sender import TICKET_OK, PushTicket
from services.rooms import members
from services.rooms.messages import save_room_message
from services.rooms.roster import UNNAMED_PERSON, names_of
from tests.helpers_prd289_rooms import (  # noqa: F401 - fixtures used by name
    as_, count, db_session, person, rooms_on, settle, world,
)

FIXTURES = (db_session, rooms_on, world)
ORCH = Path(__file__).resolve().parents[1]
PREFERENCES_REVISION = ORCH / "alembic" / "versions" / "prd128_notifications.py"
SECRET = "the launch moves to Friday"
PUSH_KEY = "pk-w4rm"  # under 10 characters: gitleaks' generic-api-key never matches it
ROOM_MENTION = "room_mention"


class _FakeSender:
    """Accepts every message with a fresh ticket id, and remembers what was sent."""

    def __init__(self):
        self.sent = []

    def send(self, messages, /):
        self.sent.extend(messages)
        return [PushTicket(to=m.to, status=TICKET_OK, ticket_id=str(uuid.uuid4())) for m in messages]

    def receipts(self, ticket_ids, /):
        return {}


class _FailingSender(_FakeSender):
    def send(self, messages, /):
        raise RuntimeError("Expo is down")


class _FakeRedis:
    """``SET NX EX`` and nothing else."""

    def __init__(self):
        self.marks = {}

    def set(self, key, value, nx=False, ex=None):
        if nx and key in self.marks:
            return None
        self.marks[key] = (value, ex)
        return True


class _Lent:
    """The test's session, lent to ``deliver``: its close is a no-op (the test's transaction outlives it)."""

    def __init__(self, db):
        self._db = db

    def __getattr__(self, name):
        return getattr(self._db, name)

    def close(self):
        return None


def _revision_statements(path: Path) -> list:
    spec = importlib.util.spec_from_file_location(f"revision_{path.stem}_{uuid.uuid4().hex[:6]}", path)
    revision = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(revision)
    statements: list = []
    revision.op = NS(execute=statements.append)
    revision.upgrade()
    return statements


def _notification_tables(db) -> None:
    """The bell's tables, made inside the test's transaction when the database has none."""
    there = db.execute(text("SELECT to_regclass('notification_preferences') IS NOT NULL "
                            "AND to_regclass('notifications') IS NOT NULL")).scalar()
    if not there:
        for statement in _revision_statements(PREFERENCES_REVISION):
            db.execute(text(statement))


@pytest.fixture
def rig(world, monkeypatch):
    """The bell's tables, a fake sender and Redis, and the announcer's hand-off recorded (``rig.handed``)."""
    _notification_tables(world.db)
    settle(world.db)
    state = NS(sender=_FakeSender(), redis=_FakeRedis(), handed=[])
    monkeypatch.setattr(room_rules, "_platform_redis", lambda: state.redis)
    monkeypatch.setattr(room_mention, "deliver_later", state.handed.append)
    return state


def _phone(world, who: str, categories=(ROOM_MENTION,)) -> str:
    """An active iPhone of ``who`` in the home workspace with push on; its Expo token."""
    tag = uuid.uuid4().hex[:12]
    token = f"ExponentPushToken[{tag}]"
    world.db.add(MobileDevice(workspace_id=world.home, user_id=getattr(world, who).pk, kind="clerk",
                              status="active", install_id=f"prd289w4-{tag}", platform="ios", locale="en",
                              expo_push_token=token, push_enabled=True, push_key=PUSH_KEY, events=[],
                              push_categories=list(categories)))
    world.db.flush()
    settle(world.db)
    return token


def _user(world, who: str) -> dict:
    return {"type": "user", "id": getattr(world, who).pk}


def _say(world, mentions, author: str = "ed"):
    """A message in the room by ``author`` with these mentions, saved and committed."""
    saved = save_room_message(world.db, world.room, [{"type": "text", "text": SECRET}],
                              author_user_id=getattr(world, author).pk, mentions=mentions)
    settle(world.db)
    return saved


def _announce(world, saved, author: str = "ed") -> int:
    return room_mention.announce(workspace_id=world.home, room_id=world.room.id, message_id=saved.id,
                                 author_user_id=getattr(world, author).pk, mentions=saved.mentions)


def _deliver(world, rig, event, sender=None) -> dict:
    return fanout.deliver(event, sender=sender or rig.sender, session_factory=lambda: _Lent(world.db))


def _deliver_handed(world, rig) -> list:
    counts = [_deliver(world, rig, event) for event in rig.handed]
    rig.handed.clear()
    return counts


def _event(world, saved, who: str) -> PushEvent:
    return PushEvent(workspace_id=str(world.home), event_type=ROOM_MENTION, link_type="room",
                     link_id=str(world.room.id), message_id=str(saved.id), user_id=getattr(world, who).pk)


def _mention_and_push(world, rig, *mentioned: str, author: str = "ed"):
    saved = _say(world, [_user(world, who) for who in mentioned], author=author)
    _announce(world, saved, author=author)
    _deliver_handed(world, rig)
    return saved


def _to(rig) -> list:
    return [message.to for message in rig.sender.sent]


# --------------------------------------------------------------------------- who gets it


def test_a_mentioned_member_gets_one_push_naming_the_author_and_the_room(world, rig):
    token = _phone(world, "vic")

    saved = _mention_and_push(world, rig, "vic")

    (message,) = rig.sender.sent
    assert message.to == token
    assert (message.title, message.body) == ("Rooms", "Ed mentioned you in Launch")
    assert (message.channel_id, message.category_id) == ("rooms", "automatos.open")
    data = dict(message.data)
    assert (data["type"], data["link_type"], data["link_id"], data["message_id"]) == (
        ROOM_MENTION, "room", str(world.room.id), str(saved.id))
    assert str(world.home) == data["workspace_id"] and "notification_id" not in data


def test_the_push_holds_no_message_text(world, rig):
    _phone(world, "vic")

    _mention_and_push(world, rig, "vic")

    (message,) = rig.sender.sent
    for shown in (message.title, message.body, json.dumps(dict(message.data))):
        assert SECRET not in shown and "Friday" not in shown


@pytest.mark.parametrize("who", ["outsider", "boss"])
def test_a_person_who_is_not_a_member_gets_nothing(world, rig, who):
    _phone(world, who)
    saved = _say(world, [_user(world, who)])  # the server-checked list never names them; the rule holds anyway

    assert _deliver(world, rig, _event(world, saved, who))["sent"] == 0
    assert rig.sender.sent == []


def test_a_member_who_left_before_the_push_gets_nothing(world, rig):
    _phone(world, "vic")
    saved = _say(world, [_user(world, "vic")])
    members.mark_left(world.db, world.room.id, user_id=world.vic.pk)
    settle(world.db)

    _announce(world, saved)
    _deliver_handed(world, rig)

    assert rig.sender.sent == []


def test_a_member_no_longer_active_in_the_workspace_gets_nothing(world, rig):
    _phone(world, "vic")
    saved = _say(world, [_user(world, "vic")])
    world.db.execute(text("UPDATE workspace_members SET is_active = false WHERE workspace_id = CAST(:w AS uuid) "
                          "AND user_id = :u"), {"w": str(world.home), "u": world.vic.pk})
    settle(world.db)

    _announce(world, saved)
    _deliver_handed(world, rig)

    assert rig.sender.sent == []


def test_a_departed_member_still_on_the_rooms_roll_gets_nothing(world, rig):
    _phone(world, "departed")

    _deliver(world, rig, _event(world, _say(world, [_user(world, "departed")]), "departed"))

    assert rig.sender.sent == []


def test_the_author_mentioning_themselves_gets_nothing(world, rig):
    _phone(world, "ed")
    saved = _say(world, [_user(world, "ed")])

    assert _announce(world, saved) == 0 and rig.handed == []
    _deliver(world, rig, _event(world, saved, "ed"))  # handed over regardless, the rule refuses it
    assert rig.sender.sent == []


def test_a_member_who_muted_the_room_gets_nothing_and_after_unmuting_does(world, rig):
    token = _phone(world, "vic")
    membership = members.person_membership(world.db, world.room.id, world.vic.pk)
    members.set_muted(world.db, membership, True)
    settle(world.db)

    _mention_and_push(world, rig, "vic")
    assert rig.sender.sent == []

    members.set_muted(world.db, members.person_membership(world.db, world.room.id, world.vic.pk), False)
    settle(world.db)
    _mention_and_push(world, rig, "vic")
    assert _to(rig) == [token]


def test_a_phone_whose_app_did_not_register_room_mentions_gets_nothing(world, rig):
    _phone(world, "vic", categories=())
    _phone(world, "vic", categories=("suggestion",))

    _mention_and_push(world, rig, "vic")

    assert rig.sender.sent == []


def test_a_person_whose_push_switch_for_mentions_is_off_gets_nothing(world, rig):
    _phone(world, "vic")
    world.db.execute(text(
        "INSERT INTO notification_preferences (workspace_id, user_id, event_type, destination, enabled) "
        "VALUES (CAST(:w AS uuid), :u, :e, 'push', false)"), {"w": str(world.home), "u": world.vic.pk, "e": ROOM_MENTION})
    settle(world.db)

    _mention_and_push(world, rig, "vic")

    assert rig.sender.sent == []


def test_the_workspaces_quiet_hours_hold_it(world, rig):
    _phone(world, "vic")
    now = datetime.now(timezone.utc)
    window = {"enabled": True, "timezone": "UTC", "start": (now - timedelta(hours=1)).strftime("%H:%M"),
              "end": (now + timedelta(hours=1)).strftime("%H:%M")}
    world.db.execute(text("UPDATE workspaces SET settings = CAST(:s AS jsonb) WHERE id = CAST(:w AS uuid)"),
                     {"s": json.dumps({"auto_reporting": {"enabled": True, "quiet_hours": window}}),
                      "w": str(world.home)})
    settle(world.db)

    _mention_and_push(world, rig, "vic")

    assert rig.sender.sent == []


def test_while_rooms_are_off_nothing_is_handed_over_or_sent(world, rig, monkeypatch):
    _phone(world, "vic")
    saved = _say(world, [_user(world, "vic")])
    monkeypatch.setattr(config, "ROOMS_ENABLED", False)

    assert _announce(world, saved) == 0 and rig.handed == []
    assert _deliver(world, rig, _event(world, saved, "vic"))["devices"] == 0
    assert rig.sender.sent == []


# --------------------------------------------------------------------------- once


def test_a_person_mentioned_twice_in_one_message_gets_one_push(world, rig):
    token = _phone(world, "vic")
    saved = _say(world, [_user(world, "vic"), _user(world, "vic")])

    assert _announce(world, saved) == 1
    _deliver_handed(world, rig)

    assert _to(rig) == [token]


def test_each_phone_gets_one_push(world, rig):
    first, second = _phone(world, "vic"), _phone(world, "vic")

    _mention_and_push(world, rig, "vic")

    assert sorted(_to(rig)) == sorted([first, second])


def test_a_retried_delivery_of_the_same_mention_sends_nothing_more(world, rig):
    token = _phone(world, "vic")
    saved = _say(world, [_user(world, "vic")])

    _announce(world, saved)
    _announce(world, saved)  # handed over twice: a retry
    counts = _deliver_handed(world, rig)

    assert _to(rig) == [token]
    assert [c["sent"] for c in counts] == [1, 0]
    assert list(rig.redis.marks) == [room_rules.claim_key(saved.id, world.vic.pk)]
    assert rig.redis.marks[room_rules.claim_key(saved.id, world.vic.pk)][1] == room_rules.CLAIM_TTL_SECONDS


def test_each_mentioned_person_gets_their_own_push(world, rig):
    vic, watcher = _phone(world, "vic"), _phone(world, "watcher")

    _mention_and_push(world, rig, "vic", "watcher")

    assert sorted(_to(rig)) == sorted([vic, watcher])


def test_without_redis_nothing_is_sent(world, rig, monkeypatch):
    _phone(world, "vic")
    monkeypatch.setattr(room_rules, "_platform_redis", lambda: None)

    _mention_and_push(world, rig, "vic")

    assert rig.sender.sent == []


def test_a_mention_writes_one_bell_row_for_unmuted_member(world, rig):
    _phone(world, "vic")

    _mention_and_push(world, rig, "vic")

    assert len(rig.sender.sent) == 1
    assert count(world.db, "SELECT count(*) FROM notifications WHERE event_type = :e AND user_id = :u "
                           "AND link_type = 'room' AND link_id = :r",
                 e=ROOM_MENTION, u=world.vic.pk, r=str(world.room.id)) == 1


def test_the_dispatcher_refuses_a_mention_and_the_announcers_path_still_pushes(world, rig, monkeypatch):
    token = _phone(world, "vic")
    handed, sent = MagicMock(return_value=True), AsyncMock(return_value=True)
    monkeypatch.setattr(fanout, "hand_over", handed)
    monkeypatch.setattr(notification_dispatcher, "send_workspace_notification", sent)

    result = asyncio.run(NotificationDispatcher(world.db, world.home).dispatch(
        event_type=ROOM_MENTION, title="Ed mentioned you in Launch", message=SECRET, link_type="room",
        link_id=str(world.room.id), user_id=world.vic.pk, severity="urgent"))

    assert result == {"dispatched_to": []}
    handed.assert_not_called()
    sent.assert_not_awaited()
    assert count(world.db, "SELECT count(*) FROM notifications WHERE event_type = :e", e=ROOM_MENTION) == 0
    assert rig.sender.sent == []

    _mention_and_push(world, rig, "vic")

    assert _to(rig) == [token]
    assert count(world.db, "SELECT count(*) FROM notifications WHERE event_type = :e AND user_id = :u",
                 e=ROOM_MENTION, u=world.vic.pk) == 1


# --------------------------------------------------------------------------- what the lock screen shows


def _redact(world) -> None:
    world.db.execute(text("UPDATE workspaces SET settings = CAST(:s AS jsonb) WHERE id = CAST(:w AS uuid)"),
                     {"s": json.dumps(with_redact_questions({}, True)), "w": str(world.home)})
    settle(world.db)


def _shown(message) -> str:
    return f"{message.title} {message.body}"


def test_under_redaction_a_persons_mention_shows_the_generic_line_without_author_or_room(world, rig):
    _phone(world, "vic")
    _redact(world)

    _mention_and_push(world, rig, "vic")

    (message,) = rig.sender.sent
    assert (message.title, message.body) == ("Rooms", ROOM_MENTION_LINE)
    assert "Ed" not in _shown(message).split() and "Launch" not in _shown(message)


def test_under_redaction_an_agents_mention_names_neither_the_agent_nor_the_room(world, rig):
    _phone(world, "vic")
    _redact(world)
    saved = save_room_message(world.db, world.room, [{"type": "text", "text": SECRET}],
                              author_agent_id=world.scout, mentions=[_user(world, "vic")])
    settle(world.db)

    room_mention.announce(workspace_id=world.home, room_id=world.room.id, message_id=saved.id,
                          author_user_id=None, mentions=saved.mentions)
    _deliver_handed(world, rig)

    (message,) = rig.sender.sent
    assert (message.title, message.body) == ("Rooms", ROOM_MENTION_LINE)
    assert "Scout" not in _shown(message) and "Launch" not in _shown(message)


def test_an_author_with_no_display_name_is_unnamed_never_their_username(world, rig):
    _phone(world, "vic")
    unnamed = person(world.db, world.home, "editor")
    world.db.execute(text("UPDATE users SET username = email WHERE id = :u"), {"u": unnamed.pk})
    members.add_member(world.db, world.room, user_id=unnamed.pk, role=MEMBER_ROLE_MEMBER, added_by_user_id=world.ed.pk)
    world.unnamed = unnamed
    settle(world.db)

    _mention_and_push(world, rig, "vic", author="unnamed")

    (message,) = rig.sender.sent
    assert message.body == f"{UNNAMED_PERSON} mentioned you in Launch"
    assert unnamed.email not in _shown(message) and "@" not in _shown(message)
    assert names_of(world.db, [unnamed.pk], [])[0] == {unnamed.pk: unnamed.email}  # the room's own screens


# --------------------------------------------------------------------------- the post


def _post(world, who: str, mentions):
    return as_(world, who).post(f"/api/rooms/{world.room.id}/messages",
                                json={"content": SECRET, "mentions": mentions})


def test_the_post_hands_one_event_per_mentioned_person_after_the_commit(world, rig):
    answer = _post(world, "ed", [_user(world, "vic"), _user(world, "watcher")])

    assert answer.status_code == 201, answer.text
    message_id = answer.json()["id"]
    assert sorted((event.user_id, event.message_id) for event in rig.handed) == sorted(
        [(world.vic.pk, message_id), (world.watcher.pk, message_id)])
    for event in rig.handed:
        assert (event.event_type, event.link_type, event.link_id) == (ROOM_MENTION, "room", str(world.room.id))
        assert event.notification_id is None and str(event.workspace_id) == str(world.home)
    assert count(world.db, "SELECT count(*) FROM messages WHERE id = CAST(:m AS uuid)", m=message_id) == 1


def test_a_post_that_mentions_nobody_hands_nothing_over(world, rig):
    assert _post(world, "ed", []).status_code == 201
    assert rig.handed == []


def test_a_failing_sender_never_fails_the_post(world, rig, monkeypatch):
    _phone(world, "vic")
    failing = _FailingSender()
    monkeypatch.setattr(room_mention, "deliver_later", lambda event: _deliver(world, rig, event, sender=failing))

    answer = _post(world, "ed", [_user(world, "vic")])

    assert answer.status_code == 201, answer.text
    assert count(world.db, "SELECT count(*) FROM messages WHERE id = CAST(:m AS uuid)", m=answer.json()["id"]) == 1


def test_a_hand_off_that_raises_never_fails_the_post(world, rig, monkeypatch):
    def _refuse(event):
        raise RuntimeError("the push threads are gone")

    monkeypatch.setattr(room_mention, "deliver_later", _refuse)

    answer = _post(world, "ed", [_user(world, "vic")])

    assert answer.status_code == 201, answer.text


def test_while_rooms_are_off_the_post_is_not_found_and_nothing_is_handed_over(world, rig, monkeypatch):
    monkeypatch.setattr(config, "ROOMS_ENABLED", False)

    answer = _post(world, "ed", [_user(world, "vic")])

    assert (answer.status_code, answer.json()["detail"]) == (404, "Not found")
    assert rig.handed == []
