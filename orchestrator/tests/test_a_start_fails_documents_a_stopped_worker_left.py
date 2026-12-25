"""A document a stopped worker left ``processing`` is marked failed when the server starts.

Before, it showed as processing until a person asked for it to be processed again. The start keeps that ask's rule:
one started a moment ago is left alone, and one with no note of when it started is noted now, for the next start.
"""
from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from sqlalchemy import text

from core.boot import reaper, stuck_documents
from modules.rag.ingestion.document_status import STUCK_AFTER

NOW = datetime.now(timezone.utc)
LONG_AGO = NOW - STUCK_AFTER - timedelta(minutes=5)


def _document(db, workspace_id, status, since=None):
    metadata = {"kept_pct": 90} if since is None else {"kept_pct": 90, "processing_since": since.isoformat()}
    return db.execute(text(
        "INSERT INTO documents (filename, file_type, status, workspace_id, doc_metadata) "
        "VALUES ('notes.md', 'markdown', :status, CAST(:ws AS uuid), CAST(:metadata AS json)) RETURNING id"),
        {"status": status, "ws": workspace_id, "metadata": json.dumps(metadata)}).scalar()


def _row(db, document_id):
    return tuple(db.execute(text("SELECT status, doc_metadata FROM documents WHERE id = :id"), {"id": document_id}).one())


@pytest.mark.integration
def test_the_documents_left_processing_are_failed_in_every_workspace(db_session, seed_workspace, monkeypatch):
    told = MagicMock()
    monkeypatch.setattr(stuck_documents, "record_error", told)
    ours, theirs = seed_workspace(), seed_workspace()
    left = [_document(db_session, ours, "processing", LONG_AGO), _document(db_session, theirs, "processing", LONG_AGO)]
    running = _document(db_session, ours, "processing", NOW)
    unnoted = _document(db_session, ours, "processing")
    finished = _document(db_session, ours, "completed", LONG_AGO)

    assert stuck_documents.reap_stuck_documents(db_session, NOW, NOW) >= 2

    assert [_row(db_session, document_id) for document_id in left] == [("failed", {"kept_pct": 90})] * 2
    assert [_row(db_session, d)[0] for d in (running, unnoted, finished)] == ["processing", "processing", "completed"]
    assert "processing_since" in _row(db_session, unnoted)[1]
    assert set(left) <= set(told.call_args.kwargs["extra"]["reaped_ids"])


def test_the_server_start_sweeps_the_documents_with_the_other_surfaces(monkeypatch):
    swept = MagicMock(return_value=2)
    monkeypatch.setattr(reaper, "reap_stuck_documents", swept)
    monkeypatch.setattr(reaper.config, "BOOT_REAPER_ENABLED", True)
    nothing_left = SimpleNamespace(filter=lambda *_: SimpleNamespace(all=lambda: []))
    db = SimpleNamespace(query=lambda _model: nothing_left, commit=lambda: None, rollback=lambda: None)

    asyncio.run(reaper.reap_orphaned_runs(db))

    swept.assert_called_once()
    assert swept.call_args.args[0] is db
