"""PRD-293 US-113 (D16, D31): the events Settings → Notifications offers, served from one server list.

Proven here, without a database:

* Every event the dispatcher accepts (``VALID_EVENT_TYPES``) is served once, in one group, except the
  events that are only ever a phone's push switch (``PUSH_ROW_ONLY_EVENTS``). A new dispatcher event that
  the list does not serve fails this test, so the screen cannot drift from the dispatcher.
* "Heartbeat complete" is offered: heartbeat reports go where it is sent (D31).
* Every group and event has a plain label; the outside destinations are the dispatcher's.
* ``GET /api/notification-preferences/events`` marks an outside destination with no connected channel
  ``connected: false`` and the others true, and is gated for members (``members:read``).
* ``connected_platforms`` follows the channel sender's own rule (``channels.sender.route_for``).
* Every event is the workspace's choice or a person's (``scope``), "Heartbeat complete" the workspace's; the
  read serves each scope and whether the caller may change the workspace's (``workspace:manage``).
* ``GET /api/notification-preferences`` lists only stored rows, so an event with none reads as not set
  (the dispatcher rings the bell for it), in the screen's order; a workspace event reads as the workspace's
  row, never the person's leftover one.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from uuid import uuid4

# Blessed preamble: dummy POSTGRES_* satisfies the config import chain; nothing here reaches a database.
os.environ.setdefault("POSTGRES_USER", "test")
os.environ.setdefault("POSTGRES_PASSWORD", "test")
os.environ.setdefault("POSTGRES_HOST", "localhost")
os.environ.setdefault("POSTGRES_PORT", "5432")
os.environ.setdefault("POSTGRES_DB", "test")

from api import notifications as notifications_api  # noqa: E402
from core.services import notification_dispatcher as nd  # noqa: E402
from core.services.notification_catalogue import (  # noqa: E402
    CATALOGUE_EVENT_TYPES,
    DESTINATIONS,
    EVENT_GROUPS,
    OUTSIDE_DESTINATIONS,
    PERSON,
    WORKSPACE,
    WORKSPACE_EVENT_TYPES,
)
from core.services.notification_channels import connected_platforms  # noqa: E402
from services.push.preferences import PUSH_ROW_ONLY_EVENTS  # noqa: E402

NOTIFICATIONS_API = Path(notifications_api.__file__)
ROUTE_FOR = "channels.sender.route_for"


def _read(connected: frozenset[str], manager: bool = False):
    with patch.object(notifications_api, "connected_platforms", return_value=connected) as asked, \
            patch.object(notifications_api, "workspace_permission_granted", return_value=manager) as granted:
        body = notifications_api.list_notification_events(ctx=SimpleNamespace(workspace_id=uuid4()), db=MagicMock())
    assert granted.call_args.args[2] == "workspace:manage"
    return body, asked


# ------------------------------------------------------------------------- one list


def test_every_dispatcher_event_is_served_once_in_a_group_or_is_a_push_switch_only():
    served = [event.event_type for group in EVENT_GROUPS for event in group.events]

    assert len(served) == len(set(served)), "an event is served in more than one place"
    assert not set(served) & PUSH_ROW_ONLY_EVENTS
    missing = nd.VALID_EVENT_TYPES - set(served) - PUSH_ROW_ONLY_EVENTS
    assert not missing, f"dispatcher events the Notifications list does not serve: {sorted(missing)}"
    assert set(served) <= nd.VALID_EVENT_TYPES, "the list serves an event the dispatcher refuses"
    assert tuple(served) == CATALOGUE_EVENT_TYPES


def test_heartbeat_complete_is_offered_where_heartbeat_reports_go():
    assert "heartbeat_complete" in CATALOGUE_EVENT_TYPES


def test_every_event_is_the_workspaces_or_a_persons_and_heartbeats_are_the_workspaces():
    scopes = {event.event_type: event.scope for group in EVENT_GROUPS for event in group.events}

    assert set(scopes.values()) == {WORKSPACE, PERSON}
    assert WORKSPACE_EVENT_TYPES == {e for e, scope in scopes.items() if scope == WORKSPACE}
    # Raised with no person (services/heartbeats/notification.py, api/board_tasks.py, services/billing/notices.py).
    assert {"heartbeat_complete", "task_complete", "billing_payment_failed"} <= WORKSPACE_EVENT_TYPES
    # Raised to a person (the Mission's creator, the watch's creator, the suggestion's person).
    assert not {"mission_complete", "watch_escalation", "suggestion_ready"} & WORKSPACE_EVENT_TYPES


def test_every_group_and_event_has_a_plain_label():
    assert len({group.id for group in EVENT_GROUPS}) == len(EVENT_GROUPS)
    for group in EVENT_GROUPS:
        assert group.label.strip() and group.events
        for event in group.events:
            assert event.label.strip() and event.description.strip(), event.event_type


def test_the_outside_destinations_are_the_dispatchers_and_every_destination_is_accepted():
    assert OUTSIDE_DESTINATIONS == nd.EXTERNAL_DESTINATIONS
    assert {d.value for d in DESTINATIONS} <= notifications_api._VALID_DESTINATIONS
    assert "push" not in {d.value for d in DESTINATIONS}


# ------------------------------------------------------------------------- the read


def test_the_read_marks_an_outside_destination_with_no_channel_as_not_connected():
    body, asked = _read(frozenset({"slack"}))

    assert asked.call_args.args[2] == sorted(OUTSIDE_DESTINATIONS)
    connected = {d.value: d.connected for d in body.destinations}
    assert connected == {
        "in_app": True, "telegram": False, "slack": True, "discord": False, "whatsapp": False, "webhook": False, "silent": True,
    }
    assert {d.value for d in body.destinations if d.outside} == OUTSIDE_DESTINATIONS


def test_the_read_serves_the_groups_in_order_with_their_labels():
    body, _ = _read(frozenset())

    assert [(g.id, g.label) for g in body.groups] == [(g.id, g.label) for g in EVENT_GROUPS]
    assert [e.event_type for g in body.groups for e in g.events] == list(CATALOGUE_EVENT_TYPES)
    assert all(not d.connected for d in body.destinations if d.outside)


def test_the_read_says_whose_choice_each_event_is_and_whether_the_caller_may_change_the_workspaces():
    member, _ = _read(frozenset())
    manager, _ = _read(frozenset(), manager=True)

    scopes = {e.event_type: e.scope for g in member.groups for e in g.events}
    assert scopes["heartbeat_complete"] == WORKSPACE and scopes["mission_complete"] == PERSON
    assert member.can_change_workspace is False
    assert manager.can_change_workspace is True


def _stored(user_id, event_type, destination):
    return {"user_id": user_id, "event_type": event_type, "destination": destination, "enabled": True,
            "channel_connection_id": None}


def test_the_preferences_read_lists_only_stored_rows_so_an_event_with_none_reads_as_not_set():
    stored = [_stored(None, "mission_step_complete", "silent"), _stored(7, "mission_complete", "telegram")]

    rows = notifications_api._merge_preference_rows(stored, 7)

    # The screen's order: mission_step_complete before mission_complete; nothing added.
    assert [(r.event_type, r.destination) for r in rows] == [
        ("mission_step_complete", "silent"), ("mission_complete", "telegram"),
    ]
    assert notifications_api._merge_preference_rows([], 7) == []


def test_a_workspace_event_reads_as_the_workspaces_row_never_the_persons_leftover_one():
    stored = [_stored(None, "heartbeat_complete", "slack"), _stored(7, "heartbeat_complete", "telegram"),
              _stored(7, "question_pending", "push")]

    rows = notifications_api._merge_preference_rows(stored, 7)

    assert [(r.event_type, r.destination) for r in rows] == [
        ("question_pending", "push"), ("heartbeat_complete", "slack"),
    ]


def test_the_read_is_for_members_of_the_workspace():
    source = NOTIFICATIONS_API.read_text(encoding="utf-8")
    pattern = re.compile(
        r'@preferences_router\.get\(\s*"/events"[^@]*?require_workspace_permission\("members:read"\)', re.S
    )
    assert pattern.search(source)


def test_connected_platforms_follows_the_senders_route():
    def route_for(db, workspace_id, platform, target):
        assert target is None
        return object() if platform == "telegram" else None

    with patch(ROUTE_FOR, side_effect=route_for):
        assert connected_platforms(MagicMock(), "ws-1", ["slack", "telegram", "webhook"]) == frozenset({"telegram"})
