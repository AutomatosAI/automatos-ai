"""A toolkit's sign-in schemes are found wherever it sits in Composio's list.

Only the first page was looked at, so for a toolkit on a later page the schemes read as
unknown: an app that needs no sign-in, or an API key, was set up as if it used OAuth.
Pure: the catalogue read and the SDK are faked.
"""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import core.composio.client as cc


def _toolkit(slug, *schemes):
    return SimpleNamespace(slug=slug, auth_schemes=list(schemes))


def _client(monkeypatch, *, catalogued=(), pages=()):
    monkeypatch.setattr(cc, "catalogued_auth_schemes", lambda app_slug: list(catalogued))
    client = cc.ComposioClient(api_key="test-key-not-a-secret")
    total = sum(len(page) for page in pages)
    answers = [SimpleNamespace(items=page, total_items=total, next_cursor=str(n) if n < len(pages) else None)
               for n, page in enumerate(pages, 1)]
    listing = MagicMock(side_effect=answers)
    client._composio = SimpleNamespace(toolkits=SimpleNamespace(list=listing))
    return client, listing


def test_the_synced_catalogue_answers_without_a_call(monkeypatch):
    client, listing = _client(monkeypatch, catalogued=["NO_AUTH"])

    assert client.is_no_auth_app("composio_search") is True
    listing.assert_not_called()


def test_a_toolkit_on_a_later_page_is_found(monkeypatch):
    client, _ = _client(monkeypatch, pages=[[_toolkit("gmail", "OAUTH2")], [_toolkit("composio_search", "NO_AUTH")]])

    assert client.is_no_auth_app("COMPOSIO_SEARCH") is True


def test_a_toolkit_composio_does_not_list_has_no_known_scheme(monkeypatch):
    client, _ = _client(monkeypatch, pages=[[_toolkit("gmail", "OAUTH2")]])

    assert client._get_auth_schemes("unknown_app") == []
