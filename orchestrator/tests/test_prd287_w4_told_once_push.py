"""PRD-287 Wave 4, US-406 (D11): ``model_stopped_working`` is one notification type, registered everywhere
types are listed, pushed as a "needs you" push to the owners and admins one by one.

* Registered: the dispatcher's event types, the ``needs_answer`` push type, its generic line, the per-person
  push switches (it follows the person's ``approval_pending`` switch until it has its own).
* The push carries the event's type and where it opens (``link_type`` ``model_key`` or ``model``, ``link_id``
  the provider), in the signed payload every needs-you push has; never the notice's words, never a key.
* A person who switched the approval push off is not pushed it; one with no switch is.
* The owners and admins (``recipients.workspace_admins``) are read from the workspace's own rows: an owner,
  its admins; never an editor, a viewer, an inactive member or another workspace's admin.
* Each person gets their own dispatch (``user_id``); a workspace whose notice fails is logged and the next
  workspace is still sent its own; from an event loop the notice goes to a thread, never blocking the loop.
"""
from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from core.llm import model_notice
from services.push import payload
from tests.helpers_prd287_w4_notice import RAW_KEY, dispatched, member, no_local_operator, owner

EVENT = "model_stopped_working"
WS = "6f1c0a5e-0000-4000-8000-000000000406"


# ── registered everywhere types are listed ──────────────────────────────────


def test_the_event_is_registered_where_every_type_is_listed():
    from core.services.notification_dispatcher import VALID_EVENT_TYPES
    from services.push.preferences import PUSH_SWITCH_EVENTS, push_types

    assert model_notice.EVENT_TYPE == EVENT
    assert EVENT in VALID_EVENT_TYPES
    assert payload.push_type_for(EVENT) == payload.NEEDS_ANSWER
    assert EVENT in payload.PUSH_EVENT_TYPES
    assert payload.GENERIC_LINES[EVENT] == payload.MODEL_STOPPED_LINE == "A model or key stopped working"
    assert payload.FOLLOWS_SWITCH[EVENT] == "approval_pending"
    assert EVENT in PUSH_SWITCH_EVENTS and EVENT in push_types()["needs_answer"]


# ── the push ────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("notice", [model_notice.key_notice("openai", "Team key"),
                                    model_notice.model_notice("openrouter", "Gone Model", 2)])
def test_the_push_is_a_needs_you_push_that_says_where_it_opens_and_nothing_else(notice):
    signed = payload.build_payload("push-k1", event_type=EVENT, workspace_id=WS, notification_id="n-406",
                                   link_type=notice.link_type, link_id=notice.link_id,
                                   now=datetime(2026, 12, 3, tzinfo=timezone.utc))
    phone = SimpleNamespace(expo_push_token="ExponentPushToken[w4]", locale="en-IE")
    message = payload.to_message(phone, signed, event_type=EVENT)

    assert {key: signed[key] for key in ("type", "workspace_id", "notification_id", "link_type", "link_id")} == {
        "type": "needs_answer", "workspace_id": WS, "notification_id": "n-406",
        "link_type": notice.link_type, "link_id": notice.link_id}
    assert "question" not in signed and "grant_id" not in signed and "sig" in signed
    assert message.body == "A model or key stopped working" and message.channel_id == "questions"
    words = repr(signed) + message.title + message.body
    assert notice.message not in words and "Team key" not in words and RAW_KEY not in words


class _Switches:
    """The fan-out's session: its push-switch query answers ``rows`` (person, enabled, event)."""

    def __init__(self, rows):
        self.rows, self.asked = rows, []

    def execute(self, _statement, params):
        self.asked.append(params)
        return SimpleNamespace(fetchall=lambda: list(self.rows))


def test_a_person_who_switched_the_approval_push_off_is_not_pushed_it():
    from services.push.fanout import _switched_off

    db = _Switches([(7, False, "approval_pending"), (8, False, "approval_pending"), (8, True, EVENT)])

    off = _switched_off(db, SimpleNamespace(event_type=EVENT, workspace_id=WS), [7, 8, 9])

    assert off == {7}, "8's own switch for the event wins; 9 has none, so the default (on) holds"
    assert db.asked[0]["events"] == [EVENT, "approval_pending"]


def test_the_switch_shown_for_the_event_is_the_approval_switch_until_it_has_its_own():
    from services.push.preferences import with_push_defaults

    def shown(rows):
        return next(row["enabled"] for row in with_push_defaults(rows)
                    if row["event_type"] == EVENT and row["destination"] == "push")

    approval_off = {"event_type": "approval_pending", "destination": "push", "enabled": False,
                    "channel_connection_id": None}
    assert shown([approval_off]) is False
    assert shown([]) is True


# ── who ─────────────────────────────────────────────────────────────────────


def test_the_owners_and_admins_are_the_workspaces_own(db_session, seed_workspace, monkeypatch):
    from services.push.recipients import workspace_admins

    no_local_operator(monkeypatch)
    ws, elsewhere = seed_workspace(), seed_workspace()
    boss = owner(db_session, ws)
    admin = member(db_session, ws, "admin")
    member(db_session, ws, "editor")
    member(db_session, ws, "viewer")
    member(db_session, ws, "admin", active=False)
    member(db_session, elsewhere, "admin")
    member(db_session, elsewhere, "editor", user_id=admin)  # an admin here, an editor there

    assert workspace_admins(db_session, ws) == sorted([boss, admin])
    assert workspace_admins(db_session, elsewhere) != [] and boss not in workspace_admins(db_session, elsewhere)
    assert admin not in workspace_admins(db_session, elsewhere)


# ── the send ────────────────────────────────────────────────────────────────


class _Session:
    def __init__(self):
        self.commits, self.rollbacks = 0, 0

    def commit(self):
        self.commits += 1

    def rollback(self):
        self.rollbacks += 1


def _delivery(workspace_id: str, people: tuple) -> model_notice.Delivery:
    return model_notice.Delivery(workspace_id=workspace_id, people=people,
                                 notice=model_notice.key_notice("openai", "Team key"))


def test_each_person_is_sent_their_own_and_each_workspace_is_committed(monkeypatch):
    told = dispatched(monkeypatch)
    db = _Session()

    model_notice.send_on(db, (_delivery("ws-a", (1, 2)), _delivery("ws-b", (3,))))

    assert [(ws, said["user_id"]) for ws, said in told.calls] == [("ws-a", 1), ("ws-a", 2), ("ws-b", 3)]
    assert {said["event_type"] for _ws, said in told.calls} == {EVENT}
    assert db.commits == 2 and db.rollbacks == 0


def test_a_workspace_whose_notice_fails_is_logged_and_the_next_is_still_sent(monkeypatch, caplog):
    told = dispatched(monkeypatch)
    real_dispatch = model_notice._dispatch

    async def _fails_for_a(db, delivery):
        if delivery.workspace_id == "ws-a":
            raise RuntimeError("the bell is down")
        await real_dispatch(db, delivery)

    monkeypatch.setattr(model_notice, "_dispatch", _fails_for_a)
    db = _Session()

    with caplog.at_level(logging.ERROR, logger="core.llm.model_notice"):
        model_notice.send_on(db, (_delivery("ws-a", (1,)), _delivery("ws-b", (3,))))

    assert [(ws, said["user_id"]) for ws, said in told.calls] == [("ws-b", 3)]
    assert db.rollbacks == 1 and db.commits == 1
    assert "notice to workspace ws-a was not sent" in caplog.text


def test_from_an_event_loop_the_notice_goes_to_a_thread_of_its_own(monkeypatch):
    submitted, inline = [], []
    monkeypatch.setattr(model_notice, "_pool", lambda: SimpleNamespace(
        submit=lambda fn, *args: submitted.append((fn, args))))
    monkeypatch.setattr(model_notice, "send_on", lambda *args: inline.append(args))

    async def _on_the_loop():
        model_notice._send(_Session(), (_delivery("ws-a", (1,)),))

    asyncio.run(_on_the_loop())

    assert inline == [] and len(submitted) == 1
    assert submitted[0][0] is model_notice._send_on_own_session


def test_with_no_loop_the_notice_is_sent_on_the_writers_session(monkeypatch):
    inline = []
    monkeypatch.setattr(model_notice, "send_on", lambda db, deliveries: inline.append(db))
    db = _Session()

    model_notice._send(db, (_delivery("ws-a", (1,)),))

    assert inline == [db]
