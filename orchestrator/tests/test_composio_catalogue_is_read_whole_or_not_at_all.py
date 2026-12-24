"""Composio's lists are read to their end, or the catalogue sync fails and changes nothing.

The sync deletes the stored actions a list no longer names, so a list cut off by a
failed page used to delete real actions and still end ``completed``. Pure: no network
and no database.
"""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import requests

import core.composio.catalog_fetch as catalog_fetch
from core.composio.catalog_fetch import CatalogFetchError
from core.composio.client import ComposioClient
from core.models.composio_cache import ComposioAppCache, ComposioSyncJob
from services.metadata_sync_service import TRIGGERS_NOT_READ, MetadataSyncService


def _page(items, cursor=None, status=200):
    return SimpleNamespace(status_code=status, json=lambda: {"items": items, "next_cursor": cursor})


def _broken_page():
    return SimpleNamespace(status_code=200, json=MagicMock(side_effect=ValueError("not JSON")))


def _action(slug):
    return {"slug": slug, "name": slug, "toolkit": {"slug": "gmail"}}


@pytest.fixture
def answers(monkeypatch):
    """Composio's answers in order: a page, or an exception to raise. Waits are not slept."""
    monkeypatch.setattr(catalog_fetch.time, "sleep", lambda seconds: None)

    def play(*queue):
        get = MagicMock(side_effect=list(queue))
        monkeypatch.setattr("requests.get", get)
        return get

    return play


def _client():
    client = ComposioClient(api_key="test-key-not-a-secret")
    gmail = SimpleNamespace(slug="gmail", name="Gmail", auth_schemes=["OAUTH2"])
    client._composio = SimpleNamespace(
        toolkits=SimpleNamespace(list=lambda **_: SimpleNamespace(items=[gmail], next_cursor=None)))
    return client


def test_every_page_is_read(answers):
    get = answers(_page([_action("GMAIL_SEND_EMAIL")], cursor="2"), _page([_action("GMAIL_FETCH_EMAILS")]))

    actions = _client().get_all_actions_bulk()

    assert [a["name"] for a in actions] == ["GMAIL_SEND_EMAIL", "GMAIL_FETCH_EMAILS"]
    assert [call.kwargs["params"].get("cursor") for call in get.call_args_list] == [None, "2"]


@pytest.mark.parametrize("first_answer", [
    _page([], status=503), _page([], status=429), _broken_page(), requests.ConnectionError("reset"),
])
def test_a_page_that_fails_once_is_asked_for_again(answers, first_answer):
    answers(first_answer, _page([_action("GMAIL_SEND_EMAIL")]))

    assert [a["name"] for a in _client().get_all_actions_bulk()] == ["GMAIL_SEND_EMAIL"]


def test_a_page_that_keeps_failing_raises_and_names_the_page(answers):
    get = answers(_page([_action("GMAIL_SEND_EMAIL")], cursor="2"), *[_page([], status=503)] * 3)

    with pytest.raises(CatalogFetchError, match="page 2.*HTTP 503"):
        _client().get_all_actions_bulk()
    assert get.call_count == 4


def test_a_list_longer_than_the_page_limit_raises(answers):
    answers(_page([_action("GMAIL_SEND_EMAIL")], cursor="2"), _page([_action("GMAIL_FETCH_EMAILS")], cursor="3"))

    with pytest.raises(CatalogFetchError):
        _client().get_all_actions_bulk(max_pages=2)


def test_a_cut_off_list_fails_the_sync_before_anything_is_deleted(answers, monkeypatch):
    client = _client()
    monkeypatch.setattr("services.metadata_sync_service.get_composio_client", lambda: client)
    answers(_page([]), _page([_action("GMAIL_SEND_EMAIL")], cursor="2"), _page([], status=400))
    db = MagicMock()

    result = MetadataSyncService(db).run_full_sync()

    assert (result["status"], result["errors_count"]) == ("failed", 1)
    db.query.assert_not_called()  # no app or action was read, written or deleted
    assert [type(call.args[0]) for call in db.add.call_args_list] == [ComposioSyncJob]


def _app_session(row):
    db = MagicMock()
    db.query.return_value.filter.return_value.first.return_value = row
    return db


def test_an_unread_trigger_list_keeps_the_stored_triggers_and_is_an_error(answers, monkeypatch):
    client = _client()
    monkeypatch.setattr("services.metadata_sync_service.get_composio_client", lambda: client)
    answers(_page([], status=403))
    stored = [{"name": "GMAIL_NEW_MESSAGE"}]
    row = ComposioAppCache(app_name="GMAIL", app_slug="gmail", display_name="Gmail",
                           trigger_count=1, app_metadata={"triggers": stored})

    apps = client.fetch_available_apps()
    synced, errors = MetadataSyncService(_app_session(row))._upsert_apps({"GMAIL": apps[0]})

    assert (synced, errors) == (1, [TRIGGERS_NOT_READ])
    assert (row.trigger_count, row.app_metadata["triggers"]) == (1, stored)


def test_the_apps_route_still_gets_a_list_of_triggers(answers):
    answers(_page([], status=403))

    apps = _client().get_available_apps()

    assert [(a["name"], a["triggers"], a["trigger_count"]) for a in apps] == [("gmail", [], 0)]
