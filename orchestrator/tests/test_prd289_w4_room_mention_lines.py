"""PRD-289 Wave 4 (US-402): the ``room_mention`` push type, what it says, and who may register for it.

No database:

* ``room_mention`` is the fifth push type and its one event: its own Android channel, the Open category,
  a generic line, a push for the one person it names, reaching those whose role reads rooms; an optional
  type (only phones whose app registered it get it).
* The Expo message: a person's mention is titled with the rooms label and carries no AI badge; an agent's
  carries its name and the badge. The body is the lines the fan-out read, never the message's text; the
  data is the signed payload with the message's id unsigned.
* The lines are one bounded line each: control and format characters dropped, runs of space made one.
* The announcer names each person once, never the author and never an agent.
* ``POST /api/v1/mobile/devices`` takes ``room_mention`` in ``push_categories``, with ``suggestion`` or
  alone, and refuses a type named twice.
* A ``room_mention`` preference row is only ever a push row.
"""
from __future__ import annotations

import uuid
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from api.mobile_devices import RegisterDeviceRequest
from modules.policy.ai_disclosure import badge_for
from services.notification_events.room_mention import mentioned_people
from services.push import payload as push_payload
from services.push.payload import RoomLines, build_payload, push_type_for, to_message, verify_signature
from services.push.preferences import push_row_allowed
from services.push.recipients import NAMED_PERSON_TYPES, ROLE_RULES
from services.push.room_rules import AUTHOR_NAME_MAX_CHARS, MENTIONED_FORMAT, mentions_person, one_line
from services.push.suggestion_rules import category_filters

PUSH_KEY = "pk-w4ln"  # under 10 characters: gitleaks' generic-api-key never matches it
WS = uuid.UUID("2b0c4c8e-2f6a-4d3e-9a7b-1c2d3e4f5a6c")
ROOM = uuid.UUID("3c0c4c8e-2f6a-4d3e-9a7b-1c2d3e4f5a6d")
MESSAGE = uuid.UUID("4d0c4c8e-2f6a-4d3e-9a7b-1c2d3e4f5a6e")
NOW = datetime(2026, 12, 3, tzinfo=timezone.utc)


def _payload() -> dict:
    return build_payload(PUSH_KEY, event_type="room_mention", workspace_id=WS, link_type="room", link_id=ROOM,
                         message_id=MESSAGE, now=NOW)


def _device(locale: str = "en") -> SimpleNamespace:
    return SimpleNamespace(expo_push_token="ExpoTok1", locale=locale)


def _register(**extra):
    return RegisterDeviceRequest(install_id="prd289w4-install-0001", platform="ios", app_version="1.9.0",
                                 locale="en-IE", timezone="Europe/Dublin", **extra)


# --------------------------------------------------------------------------- the type


def test_room_mention_is_the_fifth_push_type_and_its_one_event():
    assert push_payload.PUSH_TYPE_EVENTS["room_mention"] == ("room_mention",)
    assert push_type_for("room_mention") == "room_mention"
    assert push_payload.CHANNEL_BY_TYPE["room_mention"] == "rooms"
    assert push_payload.GENERIC_LINES["room_mention"] == "You were mentioned in a room"
    assert "room_mention" in push_payload.OPTIONAL_PUSH_TYPES and "room_mention" in NAMED_PERSON_TYPES


def test_only_a_phone_whose_app_registered_room_mentions_is_asked_for():
    (only,) = category_filters("room_mention")
    assert "push_categories" in str(only)


@pytest.mark.parametrize("role, reaches", [("owner", True), ("admin", True), ("editor", True), ("viewer", True),
                                           ("guest", False), ("", False)])
def test_a_mention_reaches_a_role_that_reads_rooms(role, reaches):
    assert ROLE_RULES["room_mention"](role) is reaches


# --------------------------------------------------------------------------- the payload and the message


def test_the_payload_links_the_room_and_carries_the_message_id_unsigned():
    data = _payload()

    assert (data["type"], data["link_type"], data["link_id"], data["message_id"]) == (
        "room_mention", "room", str(ROOM), str(MESSAGE))
    assert set(data) == {"v", "type", "workspace_id", "link_type", "link_id", "message_id", "iat", "sig"}
    assert verify_signature(PUSH_KEY, data, NOW)
    assert verify_signature(PUSH_KEY, {**data, "message_id": "another"}, NOW)  # not signed, as a brief's


def test_a_persons_mention_is_titled_with_the_rooms_label_and_no_ai_badge():
    lines = RoomLines(title="Rooms", body="Ed mentioned you in Launch")

    message = to_message(_device(), _payload(), event_type="room_mention", room_lines=lines)

    assert (message.title, message.body) == ("Rooms", "Ed mentioned you in Launch")
    assert badge_for("en") not in message.title.split()
    assert (message.channel_id, message.category_id) == ("rooms", "automatos.open")


def test_an_agents_mention_carries_its_name_and_the_ai_badge():
    lines = RoomLines(title="Scout", body="Scout mentioned you in Launch", ai=True)

    message = to_message(_device("pt-PT"), _payload(), event_type="room_mention", room_lines=lines)

    assert message.title == f"Scout · {badge_for('pt-PT')}"


def test_without_lines_a_mention_shows_its_generic_line():
    message = to_message(_device(), _payload(), event_type="room_mention")

    assert message.body == "You were mentioned in a room"


def test_lines_handed_to_another_push_type_are_not_used():
    review = build_payload(PUSH_KEY, event_type="review_pending", workspace_id=WS, link_type="task", link_id=7,
                           now=NOW)

    message = to_message(_device(), review, event_type="review_pending",
                         room_lines=RoomLines(title="Rooms", body="Ed mentioned you in Launch"))

    assert message.body == push_payload.REVIEW_LINE


# --------------------------------------------------------------------------- the lines


@pytest.mark.parametrize("given, shown", [
    ("Ed", "Ed"),
    ("  Ed \n\t Smith  ", "Ed Smith"),
    ("Ed\x00\x07‮​Smith", "EdSmith"),
    ("\x1b[31m", "[31m"),
    ("", None),
    ("‮", None),
    (None, None),
    (42, None),
])
def test_a_name_is_one_plain_line(given, shown):
    assert one_line(given, AUTHOR_NAME_MAX_CHARS) == shown


def test_a_long_name_is_bounded_with_an_ellipsis():
    shown = one_line("x" * 500, AUTHOR_NAME_MAX_CHARS)

    assert len(shown) == AUTHOR_NAME_MAX_CHARS and shown.endswith("…")


def test_the_body_names_the_author_and_the_room_only():
    assert MENTIONED_FORMAT.format(author="Ed", room="Launch") == "Ed mentioned you in Launch"


def test_a_mention_names_a_person_by_their_id_only():
    mentions = [{"type": "agent", "id": 7}, {"type": "user", "id": 8}]

    assert mentions_person(mentions, 8) and not mentions_person(mentions, 7)
    assert not mentions_person([{"type": "user", "id": True}], 1)
    assert not mentions_person([{"type": "user", "id": "8"}], 8)
    assert not mentions_person(None, 8) and not mentions_person("user 8", 8)


# --------------------------------------------------------------------------- who the announcer names


def test_the_announcer_names_each_person_once_never_the_author_nor_an_agent():
    mentions = [{"type": "user", "id": 9}, {"type": "agent", "id": 3}, {"type": "user", "id": 9},
                {"type": "user", "id": 5}, {"type": "user", "id": 2}, {"type": "user", "id": True}]

    assert mentioned_people(mentions, author_user_id=5) == (2, 9)
    assert mentioned_people(None, author_user_id=5) == ()
    assert mentioned_people([{"type": "agent", "id": 3}], author_user_id=5) == ()


# --------------------------------------------------------------------------- registration


@pytest.mark.parametrize("categories", [["room_mention"], ["suggestion", "room_mention"], ["room_mention", "suggestion"]])
def test_a_phone_registers_room_mentions_alone_or_with_suggestions(categories):
    assert _register(push_categories=categories).push_categories == categories


@pytest.mark.parametrize("categories", [["room_mention", "room_mention"], ["suggestion", "suggestion"],
                                        ["room_mention", "suggestion", "room_mention"], ["Room_mention"],
                                        ["rooms"]])
def test_a_type_named_twice_or_unknown_is_refused(categories):
    with pytest.raises(ValidationError):
        _register(push_categories=categories)


# --------------------------------------------------------------------------- the switch


def test_a_room_mention_preference_row_is_only_ever_a_push_row():
    assert push_row_allowed("room_mention", "push")
    for destination in ("in_app", "telegram", "slack", "webhook", "email"):
        assert not push_row_allowed("room_mention", destination)
