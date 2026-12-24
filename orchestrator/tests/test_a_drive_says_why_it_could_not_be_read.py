"""The cloud drive routes: a drive that cannot be read says why, and a question put to the synced
files holds up nothing else.

* Listing folders or files answers 502 with the listing's own sentence; any other failure stays a
  500 that says nothing of its cause.
* The vector search runs off the event loop, and no database connection is held while the question
  is embedded and searched.
* The answer is made only from vectors whose text is still stored, under their documents' names.
* The sync reaches a database whose user or password is percent-encoded in its address.
"""
from __future__ import annotations

import asyncio
import threading
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from api import cloud_documents
from modules.rag.services import cloud_sync_service
from modules.rag.services.cloud_listing import CloudListingError
from modules.rag.stored_hits import StoredDocument

WS = "11111111-2222-3333-4444-555555555555"
CTX = SimpleNamespace(workspace_id=WS)
EXPIRED = "The sign-in to GOOGLEDRIVE has expired. Connect it again, then sync."


def _list_folders():
    return cloud_documents.list_folders(connection_id=5, path="/", ctx=CTX, db=None)


def _list_files():
    return cloud_documents.list_files(connection_id=5, path="/", recursive=False, ctx=CTX, db=None)


def _refused(monkeypatch, ask, failure):
    """The status and detail ``ask`` answers when the drive's listing raises ``failure``."""
    class _Service:
        def __init__(self, _db):
            pass

        async def list_folders(self, *_args, **_kwargs):
            raise failure

        list_files = list_folders

    monkeypatch.setattr(cloud_documents, "_get_connection_or_404", lambda *_args: None)
    monkeypatch.setattr(cloud_sync_service, "CloudSyncService", _Service)
    with pytest.raises(HTTPException) as refused:
        asyncio.run(ask())
    return refused.value.status_code, refused.value.detail


@pytest.mark.parametrize("ask", [_list_folders, _list_files])
def test_a_drive_that_cannot_be_read_says_why(monkeypatch, ask):
    assert _refused(monkeypatch, ask, CloudListingError(EXPIRED)) == (502, EXPIRED)


@pytest.mark.parametrize("ask", [_list_folders, _list_files])
def test_any_other_failure_says_nothing_of_its_cause(monkeypatch, ask):
    assert _refused(monkeypatch, ask, RuntimeError("trace at /srv/internal")) == (500, "Internal server error")


def test_a_question_is_searched_off_the_loop_with_no_connection_held(monkeypatch):
    steps, searched = [], {}

    class _Embeddings:
        async def generate_embedding(self, _text):
            steps.append("embed")
            return [0.1, 0.2]

    def search(**asked):
        steps.append("search")
        searched.update(asked, thread=threading.get_ident())
        return [{"file_name": "prices.md", "source": "GOOGLEDRIVE", "content": "4.20 a bag", "score": 0.8}]

    monkeypatch.setattr("modules.search.vector_store.get_vector_store", lambda **_kwargs: SimpleNamespace(search=search))
    monkeypatch.setattr("core.llm.embedding_manager.EmbeddingManager", _Embeddings)
    monkeypatch.setattr(cloud_documents, "release_if_read_only", lambda _db: steps.append("released"))
    body = cloud_documents.RAGQueryRequest(query="What does a bag cost?", top_k=3, min_similarity=0.4)
    answer = asyncio.run(cloud_documents.cloud_rag_query(body=body, ctx=CTX, db=None))

    assert steps == ["released", "embed", "search"]
    assert searched.pop("thread") != threading.get_ident()
    assert searched == {"query_embedding": [0.1, 0.2], "limit": 6, "min_score": 0.4}
    assert [chunk.content for chunk in answer.chunks] == ["4.20 a bag"]


def _found(chunk):
    """A hit on document 7, stored under a temporary file's name. Only its metadata names the document, so the
    route looks no synced file up."""
    return {"key": f"doc_7_chunk_{chunk}", "file_name": "tmpk3x9.md", "source": "GOOGLEDRIVE", "score": 0.8,
            "content": f"text {chunk}", "external_file_id": "", "chunk_index": chunk,
            "metadata": {"external_file_id": "7", "chunk_index": chunk}}


def test_a_question_is_not_answered_from_text_its_document_no_longer_holds(monkeypatch):
    class _Embeddings:
        async def generate_embedding(self, _text):
            return [0.1, 0.2]

    asked = []

    def stored(workspace_id, hits):
        asked.append((workspace_id, len(hits), threading.get_ident()))
        return {7: StoredDocument("prices.md", True, frozenset({1}))}

    store = SimpleNamespace(search=lambda **_asked: [_found(0), _found(1)])
    monkeypatch.setattr("modules.search.vector_store.get_vector_store", lambda **_kwargs: store)
    monkeypatch.setattr("core.llm.embedding_manager.EmbeddingManager", _Embeddings)
    monkeypatch.setattr("modules.rag.stored_hits.stored_documents", stored)
    monkeypatch.setattr(cloud_documents, "release_if_read_only", lambda _db: None)
    body = cloud_documents.RAGQueryRequest(query="What does a bag cost?", top_k=1, min_similarity=0.4)
    answer = asyncio.run(cloud_documents.cloud_rag_query(body=body, ctx=CTX, db=None))

    assert [(chunk.file_name, chunk.chunk_index, chunk.content) for chunk in answer.chunks] == [("prices.md", 1, "text 1")]
    assert [source.file_name for source in answer.sources] == ["prices.md"]
    (workspace_id, hits, thread), = asked
    assert (workspace_id, hits) == (WS, 2) and thread != threading.get_ident()


@pytest.mark.parametrize("address, user, secret", [
    ("postgresql://app%40team:p%40ss%2Fword@db:5433/platform", "app@team", "p@ss/word"),
    ("postgresql://db/platform", None, None),
])
def test_the_sync_reads_the_databases_address_decoded(monkeypatch, address, user, secret):
    from config import config

    monkeypatch.setattr(config, "DATABASE_URL", address)
    monkeypatch.setattr(cloud_sync_service, "DocumentManager", lambda **made: made["db_config"])
    settings = cloud_sync_service._document_manager(WS)
    assert (settings["user"], settings["password"]) == (user, secret)
    assert (settings["host"], settings["database"]) == ("db", "platform")
