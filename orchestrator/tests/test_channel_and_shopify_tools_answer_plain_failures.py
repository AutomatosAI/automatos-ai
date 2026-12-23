"""Auto's channel and Shopify tools answer a plain sentence when a call fails.

The error's own text (a database host, a driver message, what Shopify answered) goes to
the server log; the answer Auto reads, and may repeat to the owner, is a fixed sentence.
A channel manager that cannot be reached is logged, and the list still answers.

Fake sessions only: no database, no channel adapter, no Shopify.
"""
from __future__ import annotations

import asyncio
import logging
import os
import sys
import types
from types import SimpleNamespace

os.environ.setdefault("POSTGRES_USER", "test")
os.environ.setdefault("POSTGRES_PASSWORD", "test")
os.environ.setdefault("POSTGRES_HOST", "127.0.0.1")
os.environ.setdefault("POSTGRES_PORT", "59432")
os.environ.setdefault("POSTGRES_DB", "test")

from fastapi import HTTPException  # noqa: E402

import tests.conftest as _conftest  # noqa: E402

_conftest._restore_real_app_modules()

from modules.tools.discovery import handlers_channels, handlers_shopify  # noqa: E402

WS = "00000000-0000-0000-0000-0000000000aa"
CHANNEL = "11111111-2222-3333-4444-555555555555"
DATABASE_TEXT = "could not connect to server db-internal.example port 5432"


class _FailingDB:
    """A session whose every statement fails with a driver's message."""

    def execute(self, *args, **kwargs):
        raise RuntimeError(DATABASE_TEXT)

    def query(self, *args, **kwargs):
        raise RuntimeError(DATABASE_TEXT)

    def rollback(self) -> None:
        pass


class _ListDB:
    def __init__(self, rows):
        self._rows = rows

    def execute(self, *args, **kwargs):
        return SimpleNamespace(fetchall=lambda: self._rows)


def _row():
    return SimpleNamespace(
        id=CHANNEL, platform="telegram", status="inactive", mode="polling", last_verified=None, last_error=None,
        config={}, metadata={}, default_agent_id=None, message_count=0, last_activity_at=None, created_at=None,
    )


def test_a_channel_list_that_cannot_be_read_answers_a_plain_sentence():
    out = asyncio.run(handlers_channels.list_channels(_FailingDB(), WS, {}))

    assert out == {"success": False, "error": handlers_channels.CHANNELS_NOT_READ}


def test_a_channel_change_that_fails_answers_a_plain_sentence():
    params = {"channel_id": CHANNEL, "config": {}}
    for change in (handlers_channels.configure_channel, handlers_channels.start_channel,
                   handlers_channels.stop_channel):
        out = asyncio.run(change(_FailingDB(), WS, params))
        assert out == {"success": False, "error": handlers_channels.CHANNEL_NOT_CHANGED}, change.__name__


def test_a_channel_connect_that_fails_answers_a_plain_sentence(monkeypatch):
    import api.channels as channels_api

    async def _fails(*args, **kwargs):
        raise RuntimeError(DATABASE_TEXT)

    monkeypatch.setattr(channels_api, "connect_channel_for_workspace", _fails)
    out = asyncio.run(handlers_channels.connect_channel(object(), WS, {"platform": "telegram", "config": {}}))

    assert out == {"success": False, "error": handlers_channels.CHANNEL_NOT_CONNECTED}


def test_a_channel_manager_that_cannot_be_reached_is_logged_and_the_list_still_answers(monkeypatch, caplog):
    manager_module = types.ModuleType("channels.manager")

    def _unreachable():
        raise RuntimeError("manager not started")

    manager_module.get_channel_manager = _unreachable
    monkeypatch.setitem(sys.modules, "channels.manager", manager_module)

    with caplog.at_level(logging.ERROR, logger=handlers_channels.logger.name):
        out = asyncio.run(handlers_channels.list_channels(_ListDB([_row()]), WS, {}))

    assert out["success"] is True and out["channels"][0]["status"] == "inactive"
    assert any("channel manager unavailable" in record.getMessage() for record in caplog.records)


def test_a_catalogue_sync_that_fails_answers_a_plain_sentence(monkeypatch):
    async def _fails(workspace_id, db):
        raise RuntimeError(DATABASE_TEXT)

    monkeypatch.setattr(handlers_shopify, "_product_sync_impl", _fails)
    out = asyncio.run(handlers_shopify.shopify_sync_catalog(object(), WS, {}))

    assert out == {"success": False, "error": handlers_shopify.SYNC_NOT_RUN}


def test_a_catalogue_sync_the_sync_code_refuses_answers_its_own_reason(monkeypatch):
    for status, detail in ((403, "This action is blocked in Automatos: example reason"),
                           (400, "No Composio entity for workspace"), (503, "Composio not configured")):
        async def _refuses(workspace_id, db, status=status, detail=detail):
            raise HTTPException(status_code=status, detail=detail)

        monkeypatch.setattr(handlers_shopify, "_product_sync_impl", _refuses)
        out = asyncio.run(handlers_shopify.shopify_sync_catalog(object(), WS, {}))

        assert out == {"success": False, "error": detail}, status


def test_a_catalogue_sync_refusal_without_a_text_reason_answers_a_plain_sentence(monkeypatch):
    async def _refuses(workspace_id, db):
        raise HTTPException(status_code=500, detail={"code": "example"})

    monkeypatch.setattr(handlers_shopify, "_product_sync_impl", _refuses)
    out = asyncio.run(handlers_shopify.shopify_sync_catalog(object(), WS, {}))

    assert out == {"success": False, "error": handlers_shopify.SYNC_NOT_RUN}


def test_a_sync_status_that_cannot_be_read_answers_a_plain_sentence():
    out = asyncio.run(handlers_shopify.shopify_sync_status(_FailingDB(), WS, {}))

    assert out == {"success": False, "error": handlers_shopify.SYNC_STATUS_NOT_READ}
