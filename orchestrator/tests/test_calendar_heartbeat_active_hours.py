"""The calendar shows a heartbeat inside the hours it really runs in.

A heartbeat's own hours are ``active_hours_start`` / ``active_hours_end``; with
``inherit_active_hours`` the workspace's come first. The feed carries the hours that apply and
their timezone, and agrees with the check the heartbeat service makes at each fire.
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace as NS
from uuid import uuid4

import pytest

from services import heartbeat_service, schedule_util
from services.activity_service import ActivityService
from services.heartbeats.active_hours import ActiveHours

pytest.importorskip("croniter")

NOW = datetime(2026, 12, 14, 21, 30, tzinfo=timezone.utc)  # a Monday
OFFICE = {"active_hours_start": "09:00", "active_hours_end": "17:00", "timezone": "Europe/Lisbon"}
OWN = {"active_hours_start": "06:00", "active_hours_end": "10:00", "timezone": "Asia/Tokyo"}


class _Rows:
    def __init__(self, rows):
        self._rows = rows

    def filter(self, *_):
        return self

    def all(self):
        return self._rows

    def first(self):
        return self._rows[0] if self._rows else None


class _DB:
    """The agents, then the workspace's settings, as ``ActivityService._heartbeat_items`` reads them."""

    def __init__(self, heartbeats, workspace_heartbeat):
        agents = [NS(id=at, name=f"Agent {at}", configuration={"heartbeat": {"enabled": True, **block}})
                  for at, block in enumerate(heartbeats, start=1)]
        self._answers = [agents, [NS(settings={"orchestrator": {"heartbeat": workspace_heartbeat}})]]
        self.queries = 0

    def query(self, *_):
        self.queries += 1
        return _Rows(self._answers[self.queries - 1])


def _items(*heartbeats, workspace=OFFICE, days=7):
    db = _DB(heartbeats, workspace)
    return ActivityService(db, uuid4())._heartbeat_items(NOW, NOW + timedelta(days=days)), db


def _shown(item):
    return item["next_run_at"], item["recurrence"]["active_hours"], item["recurrence"]["timezone"]


def test_a_heartbeat_is_shown_in_its_own_hours_and_zone():
    (item,), db = _items({**OWN, "interval_minutes": 60})
    # 06:00 in Tokyo is 21:00 UTC, so at 21:30 its hours are open.
    assert _shown(item) == ("2026-12-14T22:00:00+00:00", {"start": "06:00", "end": "10:00"}, "Asia/Tokyo")
    assert db.queries == 1  # nothing inherits, so the workspace's settings are not read


def test_heartbeats_that_inherit_are_shown_in_the_workspaces_hours_read_once():
    items, db = _items(*[{**OWN, "interval_minutes": 60, "inherit_active_hours": True}] * 3)
    expected = ("2026-12-15T09:00:00+00:00", {"start": "09:00", "end": "17:00"}, "Europe/Lisbon")
    assert [_shown(item) for item in items] == [expected] * 3
    assert db.queries == 2


@pytest.mark.parametrize("block, workspace, hours, zone", [
    ({}, OFFICE, {"start": "08:00", "end": "20:00"}, "UTC"),
    ({"inherit_active_hours": True}, {}, {"start": "08:00", "end": "20:00"}, "UTC"),
    ({**OWN, "inherit_active_hours": True}, {"active_hours_end": "12:00"}, {"start": "06:00", "end": "12:00"},
     "Asia/Tokyo"),
])
def test_what_nobody_set_falls_back_to_the_heartbeats_own_then_the_defaults(block, workspace, hours, zone):
    (item,), _ = _items({**block, "interval_minutes": 60}, workspace=workspace)
    assert (item["recurrence"]["active_hours"], item["recurrence"]["timezone"]) == (hours, zone)


def test_a_heartbeat_whose_hours_never_meet_its_interval_is_not_listed():
    """A daily heartbeat fires at 09:00 server time, which is outside these hours every day."""
    assert _items({"interval_minutes": 1440, "active_hours_start": "10:00", "active_hours_end": "18:00"})[0] == []


@pytest.mark.parametrize("hours", [("08:00", "20:00"), ("22:00", "06:00"), ("00:00", "23:59")])
@pytest.mark.parametrize("clock", ["00:00", "05:59", "06:00", "06:01", "07:59", "08:00", "20:00", "20:01", "22:00", "23:59"])
def test_the_calendar_and_the_heartbeat_service_agree_on_every_edge(monkeypatch, hours, clock):
    hour, minute = map(int, clock.split(":"))
    at = datetime(2026, 12, 14, hour, minute, tzinfo=timezone.utc)

    class _Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return at.astimezone(tz)

    monkeypatch.setattr(heartbeat_service, "datetime", _Clock)
    block = {"active_hours_start": hours[0], "active_hours_end": hours[1]}
    runs = asyncio.run(heartbeat_service.HeartbeatService()._is_within_active_hours(block))
    window, zone = ActiveHours(None, uuid4()).of(block)

    assert schedule_util._within_active_hours(at, window, zone) is runs
