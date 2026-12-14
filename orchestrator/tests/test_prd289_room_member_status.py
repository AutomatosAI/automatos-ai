"""Room roster entries and member views carry agent status and answerability (#1832).

Paused module agents, manually inactive agents, and CLI session agents remain room members in the
roster, but serialize ``status`` and ``canAnswer: false`` so the Rooms UI ``@`` mention picker
omits them instead of letting the user submit a mention that fails with HTTP 422.
"""
from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.models.core import Agent, User
from core.models.rooms import MENTION_AGENT, MENTION_USER
from services.rooms.roster import RosterEntry, entries_of
from services.rooms.views import member_view


class _FakeQuery:
    def __init__(self, rows):
        self._rows = rows

    def filter(self, *_args, **_kwargs):
        return self

    def all(self):
        return list(self._rows)


class _FakeDb:
    def __init__(self, users, agents):
        self._users = users
        self._agents = agents

    def query(self, *columns):
        first = columns[0]
        if first is User.id:
            return _FakeQuery(self._users)
        if first is Agent.id:
            return _FakeQuery(self._agents)
        raise AssertionError(f"Unexpected query columns: {columns!r}")


def test_entries_of_and_member_view_expose_agent_status_and_can_answer() -> None:
    """Roster entries and member views carry agent status and answerability, omitting both for people."""
    now = datetime(2026, 12, 9, 12, 0, tzinfo=timezone.utc)
    users = [SimpleNamespace(id=1, name="Rita", username="rita")]
    agents = [
        SimpleNamespace(id=7, name="Auto", status="active", configuration={}),
        SimpleNamespace(id=8, name="Watchkeeper", status="paused", configuration={}),
        SimpleNamespace(id=9, name="Retired", status="inactive", configuration={}),
        SimpleNamespace(id=10, name="Terminal Bot", status="active", configuration={"runtime": "cli"}),
    ]
    rows = [
        SimpleNamespace(user_id=1, agent_id=None, end_user_record_id=None, role="owner", created_at=now),
        SimpleNamespace(user_id=None, agent_id=7, end_user_record_id=None, role="member", created_at=now),
        SimpleNamespace(user_id=None, agent_id=8, end_user_record_id=None, role="member", created_at=now),
        SimpleNamespace(user_id=None, agent_id=9, end_user_record_id=None, role="member", created_at=now),
        SimpleNamespace(user_id=None, agent_id=10, end_user_record_id=None, role="member", created_at=now),
    ]

    entries = entries_of(_FakeDb(users, agents), rows)
    views = [member_view(entry) for entry in entries]

    assert views[0] == {
        "type": MENTION_USER,
        "id": 1,
        "name": "Rita",
        "role": "owner",
        "addedAt": "2026-12-09T12:00:00+00:00",
    }
    assert "status" not in views[0] and "canAnswer" not in views[0]

    by_id = {v["id"]: v for v in views if v["type"] == MENTION_AGENT}
    assert by_id[7]["status"] == "active" and by_id[7]["canAnswer"] is True
    assert by_id[8]["status"] == "paused" and by_id[8]["canAnswer"] is False
    assert by_id[9]["status"] == "inactive" and by_id[9]["canAnswer"] is False
    assert by_id[10]["status"] == "active" and by_id[10]["canAnswer"] is False


def test_member_view_omits_optional_fields_for_legacy_roster_entry() -> None:
    """Legacy roster entries without status or can_answer omit those optional keys from member_view."""
    entry = RosterEntry(MENTION_AGENT, 7, "Auto", "member", None)
    assert member_view(entry) == {
        "type": MENTION_AGENT,
        "id": 7,
        "name": "Auto",
        "role": "member",
        "addedAt": None,
    }
