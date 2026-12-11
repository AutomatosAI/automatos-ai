"""The context pages' figures count the caller's own workspace.

Documents per hour and documents by file type count the workspace's documents
(a platform admin's all-workspaces view counts every workspace, as the stats figure
beside them does), and the recent queries are read for the workspace the request
names, not for the shared service object (in the admin view too: the admin's own).
"""
from __future__ import annotations

from datetime import datetime, timedelta
from types import SimpleNamespace as NS
from unittest.mock import MagicMock
from uuid import UUID, uuid4

import pytest
from sqlalchemy import text


def _document(db, ws, file_type):
    db.execute(text("INSERT INTO documents (workspace_id, filename, file_type, status, chunk_count, "
                    "upload_date, processed_date) VALUES (CAST(:ws AS uuid), 'till-report.md', :ft, "
                    "'completed', 3, :at, :at)"),
               {"ws": str(ws), "ft": file_type, "at": datetime.utcnow() - timedelta(minutes=5)})
    db.flush()


def _service():
    from modules.rag.service import RAGService

    return RAGService.__new__(RAGService)  # the figures read nothing the heavy __init__ sets up


@pytest.fixture
def cafes(db_session, seed_workspace):
    db = db_session
    ours, theirs = UUID(seed_workspace()), UUID(seed_workspace())
    our_type, their_type = f"ours-{uuid4().hex[:8]}", f"theirs-{uuid4().hex[:8]}"
    _document(db, ours, our_type)
    _document(db, theirs, their_type)
    return NS(db=db, ours=ours, our_type=our_type, their_type=their_type)


def _performance(cafes, admin_all=False):
    import api.context as context

    ctx = NS(workspace_id=cafes.ours, admin_all_workspaces=admin_all)
    data = context.get_rag_performance_data(time_range="24h", ctx=ctx, rag_service=_service(), db=cafes.db)
    return sum(point["queries"] for point in data)


def test_documents_per_hour_count_only_the_callers_documents(cafes):
    assert _performance(cafes) == 1


def test_documents_per_hour_count_every_workspace_in_the_admin_view(cafes):
    assert _performance(cafes, admin_all=True) >= 2


def _sources(cafes, admin_all=False):
    import api.context as context

    ctx = NS(workspace_id=cafes.ours, admin_all_workspaces=admin_all)
    return context.get_context_sources(ctx=ctx, rag_service=_service(), db=cafes.db)


def test_documents_by_file_type_count_only_the_callers_documents(cafes):
    assert _sources(cafes) == [{"source": cafes.our_type, "count": 1, "chunks": 3}]


def test_documents_by_file_type_count_every_workspace_in_the_admin_view(cafes):
    sources = {row["source"] for row in _sources(cafes, admin_all=True)}
    assert {cafes.our_type, cafes.their_type} <= sources


def _recent_queries(ctx) -> dict:
    """The statement and parameters the recent-queries route reads with."""
    import api.context as context

    captured = {}

    def _execute(stmt, params=None):
        captured.update(sql=str(stmt), params=dict(params or {}))
        result = MagicMock()
        result.fetchall.return_value = []
        return result

    db = MagicMock()
    db.execute.side_effect = _execute
    service = _service()
    service._workspace_id = None  # the shared service object is built with no workspace

    assert context.get_recent_queries(limit=5, ctx=ctx, rag_service=service, db=db) == []
    return captured


def test_recent_queries_are_read_for_the_workspace_the_request_names():
    workspace = uuid4()
    captured = _recent_queries(NS(workspace_id=workspace))
    assert captured["params"] == {"limit": 5, "workspace_id": str(workspace)}


def test_recent_queries_in_the_admin_view_are_still_one_workspaces():
    home = uuid4()
    captured = _recent_queries(NS(workspace_id=home, admin_all_workspaces=True))
    assert captured["params"] == {"limit": 5, "workspace_id": str(home)}
    assert "AND metadata->>'workspace_id' = :workspace_id" in captured["sql"]
