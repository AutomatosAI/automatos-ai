"""The widget settings tools and the callback block's destinations.

``platform_get_widget_config`` answers the callback block with its destinations
(where the owner is reached) on the owner's own turn, and without them on a
website visitor's turn and on a server key's turn. ``platform_update_widget_config``
keeps the stored destinations when the callback value it is sent names none, so a
read-then-update never erases them; a value that names destinations sets them.
"""
from __future__ import annotations

import asyncio
from contextlib import contextmanager
from types import SimpleNamespace as NS
from typing import Iterator
from uuid import UUID

import pytest

from modules.tools.discovery.handlers_widgets import get_widget_config, update_widget_config

WORKSPACE_ID = UUID("00000000-0000-0000-0000-0000000000cb")
DESTINATIONS = [
    {"platform": "webhook", "webhook_url": "https://hooks.example.com/example-token"},
    {"platform": "slack", "channel_id": "C-EXAMPLE"},
]
CALLBACK = {"enabled": True, "fields": ["name", "phone"], "destinations": DESTINATIONS}
CALLBACK_FORM = {"enabled": True, "fields": ["name", "phone"]}


class _Query:
    def __init__(self, row):
        self._row = row

    def filter(self, *args):
        return self

    def order_by(self, *args):
        return self

    def first(self):
        return self._row


class _Db:
    """A workspace with no Site: its widget is served from the workspace's own settings."""

    def __init__(self, workspace):
        self.workspace = workspace
        self.committed = False

    def query(self, *args):
        from core.models.sites import Site

        return _Query(None if args and args[0] is Site else self.workspace)

    def commit(self):
        self.committed = True

    def rollback(self):
        pass


def _db() -> _Db:
    return _Db(NS(id=WORKSPACE_ID, name="Example", settings={"callback": dict(CALLBACK), "locale": "en"}))


@contextmanager
def _visitors_turn() -> Iterator[None]:
    from core.security.surface import WIDGET, turn_surface

    with turn_surface(WIDGET, ("chat",)):
        yield


@contextmanager
def _server_keys_turn() -> Iterator[None]:
    from core.security.end_user_turn import keys_own_turn

    with keys_own_turn(NS(server_key=True, end_user=None)):
        yield


def _read(db: _Db) -> dict:
    return asyncio.run(get_widget_config(db, WORKSPACE_ID, {}))


def _update(db: _Db, config: dict) -> dict:
    return asyncio.run(update_widget_config(db, WORKSPACE_ID, {"key": "callback", "config": config}))


def test_the_owners_turn_reads_the_callback_destinations():
    reply = _read(_db())
    assert reply["success"] is True
    assert reply["widget_config"]["callback"] == CALLBACK


@pytest.mark.parametrize("turn", [_visitors_turn, _server_keys_turn])
def test_a_visitors_or_a_keys_turn_reads_the_callback_without_destinations(turn):
    with turn():
        reply = _read(_db())
    assert reply["widget_config"]["callback"] == CALLBACK_FORM
    assert "hooks.example.com" not in str(reply) and "C-EXAMPLE" not in str(reply)


def test_an_update_that_names_no_destinations_keeps_the_stored_ones():
    db = _db()
    with _visitors_turn():
        shown = _read(db)["widget_config"]["callback"]
        reply = _update(db, {**shown, "fields": ["name", "phone", "email"]})
    assert reply["success"] is True and "destinations" not in str(reply)
    assert db.workspace.settings["callback"] == {**CALLBACK, "fields": ["name", "phone", "email"]}


def test_the_owners_read_then_update_round_trip_keeps_the_destinations():
    db = _db()
    shown = _read(db)["widget_config"]["callback"]
    reply = _update(db, {**shown, "enabled": False})
    assert reply["success"] is True and reply["previous"] == CALLBACK
    assert db.workspace.settings["callback"] == {**CALLBACK, "enabled": False}


def test_the_owners_update_that_names_destinations_sets_them():
    db = _db()
    reply = _update(db, {**CALLBACK_FORM, "destinations": []})
    assert reply["success"] is True and db.committed is True
    assert db.workspace.settings["callback"] == {**CALLBACK_FORM, "destinations": []}
