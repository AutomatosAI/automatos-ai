"""A visitor's chat on a website widget reads documents, never past work: the
``past_work`` scope of platform_search_documents and search_knowledge is refused
there, and nothing is searched. Any other turn keeps the scope.
"""
from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from core.security.surface import WIDGET, turn_surface
from services import past_work

ASKED = {"query": "payment terms for cafes", "scope": "past_work"}
PLAIN = {"query": "payment terms for cafes"}
FOUND = {"success": True, "scope": "past_work", "results": [], "count": 0}


@pytest.fixture
def searched(monkeypatch):
    search = MagicMock(return_value=FOUND)
    monkeypatch.setattr(past_work, "search_past_work", search)
    return search


def _call(params):
    handler = AsyncMock(return_value={"success": True, "handler": "ran"})
    wrapped = past_work.or_past_work(handler)
    return asyncio.run(wrapped(MagicMock(), "ws-1", params)), handler


def test_a_visitors_past_work_search_is_refused_and_searches_nothing(searched):
    with turn_surface(WIDGET, ("chat", "documents:read")):
        got, handler = _call(ASKED)

    assert got == {"success": False, "error": past_work.NOT_FOR_VISITORS}
    assert "a search without a scope reads the documents" in got["error"]
    searched.assert_not_called()
    handler.assert_not_called()


def test_a_visitors_search_without_the_scope_reads_the_documents(searched):
    with turn_surface(WIDGET, ("chat", "documents:read")):
        got, handler = _call(PLAIN)

    assert got == {"success": True, "handler": "ran"}
    handler.assert_awaited_once()
    searched.assert_not_called()


def test_any_other_turn_searches_past_work_as_before(searched):
    with turn_surface("chat"):
        got, handler = _call(ASKED)
    unmarked, _ = _call(ASKED)

    assert got == FOUND and unmarked == FOUND
    assert searched.call_count == 2
    handler.assert_not_called()


def test_search_knowledge_past_work_is_refused_on_a_visitors_turn(searched):
    with turn_surface(WIDGET, ("chat",)):
        got = asyncio.run(past_work.past_work_for_agent(MagicMock(), 1, ASKED))

    assert got == {"success": False, "error": past_work.NOT_FOR_VISITORS}
    searched.assert_not_called()
