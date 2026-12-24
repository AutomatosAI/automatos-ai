"""A document whose worker was stopped half way is not ``processing`` for ever.

Ingestion notes when it started; a document still ``processing`` long after that is marked failed
when its owner asks for it to be processed again. One being processed now, or claimed for a rebuild a
moment ago, is left alone.
"""
from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from uuid import UUID

import pytest
from sqlalchemy import text

import api.documents as api
from modules.rag.ingestion.document_status import STUCK_AFTER, release_stuck_ingest
from modules.tools.discovery.document_key_writes import claimed

NOW = datetime.now(timezone.utc)
LONG_AGO = NOW - STUCK_AFTER - timedelta(minutes=5)


def _document(db, workspace_id, status, *, since=None, uploaded=NOW):
    metadata = '{"kept_pct": 90}' if since is None else f'{{"kept_pct": 90, "processing_since": "{since.isoformat()}"}}'
    return db.execute(text(
        "INSERT INTO documents (filename, file_type, status, workspace_id, upload_date, doc_metadata) "
        "VALUES ('notes.md', 'markdown', :status, CAST(:ws AS uuid), :uploaded, CAST(:metadata AS json)) RETURNING id"),
        {"status": status, "ws": workspace_id, "uploaded": uploaded.replace(tzinfo=None), "metadata": metadata}).scalar()


def _row(db, document_id):
    return tuple(db.execute(text("SELECT status, doc_metadata FROM documents WHERE id = :id"), {"id": document_id}).one())


@pytest.mark.integration
def test_one_left_by_a_stopped_worker_is_released(db_session, seed_workspace):
    ws = seed_workspace()
    noted = _document(db_session, ws, "processing", since=LONG_AGO)
    assert release_stuck_ingest(db_session, ws, noted) is True
    assert _row(db_session, noted) == ("failed", {"kept_pct": 90})


@pytest.mark.integration
def test_one_with_no_note_of_when_it_started_is_judged_from_the_first_ask(db_session, seed_workspace):
    ws = seed_workspace()
    unnoted = _document(db_session, ws, "processing", uploaded=LONG_AGO)
    assert release_stuck_ingest(db_session, ws, unnoted) is False
    status, metadata = _row(db_session, unnoted)
    assert status == "processing" and metadata["kept_pct"] == 90
    first_asked = metadata["processing_since"]
    assert datetime.fromisoformat(first_asked) >= NOW
    assert release_stuck_ingest(db_session, ws, unnoted) is False
    assert _row(db_session, unnoted)[1]["processing_since"] == first_asked  # asking again does not start the hour anew

    db_session.execute(text("UPDATE documents SET doc_metadata = CAST(:metadata AS json) WHERE id = :id"),
                       {"id": unnoted, "metadata": json.dumps({"processing_since": LONG_AGO.isoformat()})})
    assert release_stuck_ingest(db_session, ws, unnoted) is True
    assert _row(db_session, unnoted) == ("failed", {})


@pytest.mark.integration
def test_an_old_document_claimed_a_moment_ago_is_not_taken_from_its_rebuild(db_session, seed_workspace):
    ws = seed_workspace()
    old = _document(db_session, ws, "completed", uploaded=LONG_AGO)
    assert claimed(db_session, UUID(str(ws)), old) is True
    assert release_stuck_ingest(db_session, ws, old) is False
    assert claimed(db_session, UUID(str(ws)), old) is False and _row(db_session, old)[0] == "processing"


@pytest.mark.integration
def test_a_claim_notes_when_it_was_made_in_place_of_any_older_note(db_session, seed_workspace):
    ws = seed_workspace()
    finished = _document(db_session, ws, "completed", since=LONG_AGO)
    assert claimed(db_session, UUID(str(ws)), finished) is True
    status, metadata = _row(db_session, finished)
    assert status == "processing" and metadata["kept_pct"] == 90
    assert datetime.fromisoformat(metadata["processing_since"]) >= NOW
    assert release_stuck_ingest(db_session, ws, finished) is False


@pytest.mark.integration
def test_a_claim_of_a_document_with_no_status_and_no_notes_takes_it(db_session, seed_workspace):
    ws = seed_workspace()
    bare = _document(db_session, ws, None)
    db_session.execute(text("UPDATE documents SET doc_metadata = NULL WHERE id = :id"), {"id": bare})
    assert claimed(db_session, UUID(str(ws)), bare) is True
    status, metadata = _row(db_session, bare)
    assert status == "processing" and set(metadata) == {"processing_since"}


@pytest.mark.integration
def test_one_being_processed_now_a_finished_one_and_another_workspaces_are_left(db_session, seed_workspace):
    ws, other = seed_workspace(), seed_workspace()
    running = _document(db_session, ws, "processing", since=NOW, uploaded=LONG_AGO)
    finished = _document(db_session, ws, "completed", since=LONG_AGO, uploaded=LONG_AGO)
    theirs = _document(db_session, other, "processing", since=LONG_AGO)
    assert [release_stuck_ingest(db_session, ws, d) for d in (running, finished, theirs)] == [False, False, False]
    assert [_row(db_session, d)[0] for d in (running, finished, theirs)] == ["processing", "completed", "processing"]


class _Session:
    """One document's row, as the reprocess route uses it: the release, then the claim."""

    def __init__(self, stuck):
        self.document = SimpleNamespace(id=5, file_path="/data/notes.md", filename="notes.md", status="processing",
                                        chunk_count=3)
        self.stuck = stuck

    def execute(self, statement, *_args):
        if "processing_since" in str(statement):
            if self.stuck:
                self.document.status = "failed"
            return SimpleNamespace(rowcount=int(self.stuck))
        return SimpleNamespace(rowcount=0 if self.document.status == "processing" else 1)

    def query(self, *_args):
        return self

    filter = query

    def first(self):
        return self.document

    def commit(self):
        pass

    def refresh(self, document):
        document.status, document.chunk_count = "completed", 4


@pytest.mark.parametrize("stuck", [True, False])
def test_reprocess_takes_a_stuck_document_and_refuses_a_running_one(monkeypatch, stuck):
    async def rebuilt(*_args):
        return True

    monkeypatch.setattr(api, "_reprocess_from_source", rebuilt)
    monkeypatch.setattr(api, "get_document_manager", lambda _ws: None)
    ask = api.reprocess_document(5, ctx=SimpleNamespace(workspace_id="ws-1"), db=_Session(stuck))
    if stuck:
        assert asyncio.run(ask)["status"] == "completed"
    else:
        with pytest.raises(api.HTTPException) as refused:
            asyncio.run(ask)
        assert refused.value.status_code == 409
