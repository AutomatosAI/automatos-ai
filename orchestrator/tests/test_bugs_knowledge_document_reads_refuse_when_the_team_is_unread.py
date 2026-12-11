"""A document read whose agent's team cannot be looked up refuses, never reads every team's documents.

``handlers_documents._resolve_agent_team`` caught every error without a log and answered "no team", and no team
means no team filter, so a failed lookup widened ``platform_search_documents``, ``platform_grep_documents`` and
``platform_read_document`` to every team's documents. It now logs the error and raises ``TeamUnread``; each read
answers its one sentence. Stood in for: the database session (its query raises) and the retrieval service; no
database is read.
"""
from __future__ import annotations

import asyncio
import logging
import uuid

import pytest

from modules.tools.discovery import handlers_documents as documents

AGENT = 268
REFUSED = {"success": False, "error": documents.TEAM_UNREAD}


class _Down:
    """A session whose every query fails, as one does when the database drops the connection."""

    def query(self, *args, **kwargs):
        raise RuntimeError("server closed the connection unexpectedly")


@pytest.fixture
def searched(monkeypatch):
    calls = []

    class _Retrieval:
        async def retrieve(self, **kwargs):
            calls.append(kwargs)
            raise AssertionError("a read whose team is unread must not search")

    monkeypatch.setattr("modules.rag.service.RAGService", _Retrieval)
    return calls


def test_a_team_that_cannot_be_looked_up_is_logged_and_raised(caplog):
    with caplog.at_level(logging.ERROR, logger=documents.logger.name), pytest.raises(documents.TeamUnread):
        documents._resolve_agent_team(_Down(), AGENT)
    assert any(record.exc_info for record in caplog.records)


def test_with_no_agent_no_team_is_looked_up_and_none_scopes_the_read():
    assert documents._resolve_agent_team(_Down(), None) is None


def test_a_search_whose_team_is_unread_answers_the_sentence_and_searches_nothing(searched):
    params = {"query": "Christmas blend margin", "_agent_id": AGENT}
    assert asyncio.run(documents.search_documents(_Down(), uuid.uuid4(), params)) == REFUSED
    assert searched == []


def test_a_grep_whose_team_is_unread_answers_the_sentence():
    params = {"pattern": "margin", "_agent_id": AGENT}
    assert asyncio.run(documents.grep_documents(_Down(), uuid.uuid4(), params)) == REFUSED


class _ClosedSession:
    def close(self) -> None:
        """As a session has."""


def test_the_document_link_filter_keeps_no_linked_document_when_the_team_is_unread(monkeypatch):
    """The answer's document widgets: with the team unread, a document with an id is dropped, one without is kept."""
    import core.database.database as database
    import modules.tools.discovery.handlers_documents as handlers
    from modules.tools.tool_router import ToolRouter

    def _unread(db, agent_id):
        raise handlers.TeamUnread(handlers.TEAM_UNREAD)

    monkeypatch.setattr(database, "SessionLocal", lambda: _ClosedSession())
    monkeypatch.setattr(handlers, "_resolve_agent_team", _unread)

    router = ToolRouter.__new__(ToolRouter)  # the filter reads nothing of the router's own
    shown = {"documents": [{"document_id": 1, "filename": "linked.pdf"}, {"filename": "no-link.pdf"}]}
    out = router._filter_frontend_docs_by_scope(shown, agent_id=5, workspace_id="ws")

    assert out["documents"] == [{"filename": "no-link.pdf"}]
