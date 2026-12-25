"""A document vector is a hit only while its text is still stored, and it carries its document's name.

S3 Vectors holds a vector, a preview of its text and the file name of the day it was stored. After a rebuild
or a delete whose clean-up failed, a search answered from text the document no longer holds.

``still_stored`` runs on real Postgres; the search around it is a fake.
"""
from __future__ import annotations

import asyncio
import threading
from unittest.mock import AsyncMock

import pytest
from sqlalchemy import text

import modules.rag.service as rag_service
from config import config
from modules.rag import stored_hits
from modules.rag.stored_hits import StoredDocument, still_stored
from tests.helpers_prd289_turns import Kept

WS = "00000000-0000-0000-0000-0000000000c1"


def _hit(doc_id, chunk, name="tmpk3x9.md"):
    return {"id": f"doc_{doc_id}_chunk_{chunk}", "content": "a preview", "source_file": name,
            "document_id": str(doc_id), "similarity": 0.8, "metadata": {"chunk_index": chunk}}


@pytest.fixture
def documents(db_session, seed_workspace, monkeypatch):
    """A document with chunks 4 and 5, one with no chunk rows, and another workspace's; their ids."""
    def add(workspace, name, chunks):
        doc_id = db_session.execute(text(
            "INSERT INTO documents (filename, status, workspace_id) "
            "VALUES (:name, 'completed', CAST(:ws AS uuid)) RETURNING id"), {"name": name, "ws": workspace}).scalar()
        for index in chunks:
            db_session.execute(text("INSERT INTO document_chunks (document_id, chunk_index, content) "
                                    "VALUES (:doc, :index, 'the text')"), {"doc": doc_id, "index": index})
        return doc_id

    home, other = seed_workspace(), seed_workspace()
    ids = {"rebuilt": add(home, "prices.md", (4, 5)), "no_rows": add(home, "terms.md", ()),
           "elsewhere": add(other, "theirs.md", (0,))}
    db_session.flush()
    monkeypatch.setattr("core.database.database.SessionLocal", lambda: Kept(db_session))
    return home, ids


@pytest.mark.integration
def test_only_hits_whose_text_is_stored_stay_under_their_documents_names(documents):
    home, ids = documents
    deleted = max(ids.values()) + 1000
    found = [_hit(ids["rebuilt"], 0), _hit(ids["rebuilt"], 5), _hit(deleted, 0), _hit(ids["elsewhere"], 0),
             _hit(ids["no_rows"], 2)]

    kept = still_stored(found, home)

    assert [(hit["document_id"], hit["metadata"]["chunk_index"], hit["source_file"]) for hit in kept] == [
        (str(ids["rebuilt"]), 5, "prices.md"), (str(ids["no_rows"]), 2, "terms.md")]
    assert found[1]["source_file"] == "tmpk3x9.md"


def test_a_hit_that_names_no_document_of_ours_stays(monkeypatch):
    monkeypatch.setattr("core.database.database.SessionLocal", lambda: pytest.fail("nothing to look up"))
    found = [_hit("a-file-id", 0), _hit(2**40, 0), {"content": "names nothing"}]
    assert still_stored(found, WS) == found


def test_when_the_documents_cannot_be_read_the_hits_stand(monkeypatch):
    def fails(*_args):
        raise RuntimeError("the database is away")

    monkeypatch.setattr(stored_hits, "stored_documents", fails)
    found = [_hit(7, 0)]
    assert still_stored(found, WS) == found


# ── the search itself ─────────────────────────────────────────────────────────


class _Store:
    def search(self, **_kwargs):
        return [{"key": f"doc_7_chunk_{index}", "score": 0.9, "content": "a preview", "file_name": "tmpk3x9.md",
                 "external_file_id": "7", "metadata": {"external_file_id": "7", "chunk_index": index}}
                for index in (0, 1)]


@pytest.fixture
def search(monkeypatch):
    """A search that finds chunks 0 and 1 of document 7, which holds only chunk 1; and the reads it made."""
    reads = []

    def stored(workspace_id, candidates):
        reads.append((workspace_id, len(candidates), threading.get_ident()))
        return {7: StoredDocument("prices.md", True, frozenset({1}))}

    monkeypatch.setattr(stored_hits, "stored_documents", stored)
    monkeypatch.setattr(config, "RAG_OWNER_LEG_ENABLED", False, raising=False)
    monkeypatch.setattr(rag_service, "record_substrate_search_nowait", lambda **_kwargs: None)
    rag = rag_service.RAGService.__new__(rag_service.RAGService)
    rag._embedding_manager = AsyncMock()
    rag._embedding_manager.generate_embedding.return_value = [0.1, 0.2]
    rag._get_doc_backend = AsyncMock(return_value=_Store())
    return lambda: asyncio.run(rag._get_candidates("prices", workspace_id=WS)), reads


def test_a_search_of_the_vector_store_is_checked_off_the_event_loop(search, monkeypatch):
    monkeypatch.setattr(config, "S3_VECTORS_ENABLED", True)
    find, reads = search
    assert [(hit["id"], hit["source_file"]) for hit in find()] == [("doc_7_chunk_1", "prices.md")]
    [(workspace_id, hits, thread)] = reads
    assert (workspace_id, hits) == (WS, 2) and thread != threading.get_ident()


def test_the_local_edition_reads_the_chunk_rows_and_checks_nothing(search, monkeypatch):
    monkeypatch.setattr(config, "S3_VECTORS_ENABLED", False)
    find, reads = search
    assert len(find()) == 2 and reads == []
