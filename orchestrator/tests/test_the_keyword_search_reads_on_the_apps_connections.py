"""The keyword half of a document search reads through the app's connection pool, in a
worker thread, and gives the connection back. It opened a new database connection for
every search.

Pure tests: the session is a fake. No database.
"""
from __future__ import annotations

import asyncio
import threading
from types import SimpleNamespace as NS

import pytest

from modules.rag.bm25_leg import bm25_search
from modules.rag.retrieval_filters import RetrievalFilters

WS = "00000000-0000-0000-0000-0000000000c1"
ROW = {"id": 3, "document_id": 12, "chunk_index": 4, "content": "SKU-409 ships on Mondays", "metadata": {"page": 2},
       "parent_content": None, "headers": None, "source_file": "shipping.md", "score": 0.2}


@pytest.fixture
def sessions(monkeypatch):
    """Every session opened, with what it was asked, on which thread, and whether it was closed."""
    opened = []

    class Session:
        fails = False

        def __init__(self):
            self.asked, self.closed = [], False
            opened.append(self)

        def execute(self, statement, params):
            self.asked.append((str(statement), params, threading.get_ident()))
            if self.fails:
                raise RuntimeError("the database is away")
            return NS(mappings=lambda: NS(all=lambda: [ROW]))

        def close(self):
            self.closed = True

    monkeypatch.setattr("core.database.database.SessionLocal", Session)
    return NS(opened=opened, Session=Session)


def _search():
    return asyncio.run(bm25_search("SKU-409", RetrievalFilters(workspace_id=WS), limit=5))


def test_it_reads_the_workspaces_chunks_off_the_loop_and_closes(sessions):
    [found] = _search()

    [session] = sessions.opened
    [(sql, params, thread)] = session.asked
    assert params == {"query": "SKU-409", "workspace_id": WS, "limit": 5}
    assert "d.workspace_id = CAST(:workspace_id AS uuid)" in sql
    assert thread != threading.get_ident()
    assert session.closed
    assert (found["document_id"], found["source_file"], found["similarity"]) == (12, "shipping.md", 1.0)
    assert found["metadata"] == {"page": 2, "chunk_index": 4, "retrieval_leg": "bm25"}


def test_a_failed_read_still_gives_the_connection_back(sessions):
    sessions.Session.fails = True
    with pytest.raises(RuntimeError):
        _search()
    assert sessions.opened[0].closed
