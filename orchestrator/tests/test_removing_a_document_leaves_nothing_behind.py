"""Deleting a document deletes its stored source too, local or in object storage, and has the
Knowledge Graph forget it; whichever of the two deletes is used."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace as NS
from uuid import UUID

import pytest

from services import document_removal
from services.document_removal import remove_document

WS = "00000000-0000-0000-0000-0000000000a1"
OWN_KEY = f"workspaces/{WS}/documents/12_notes.md"


@pytest.fixture
def steps(monkeypatch):
    """What each part was asked to do, in order; ``manager_fails`` makes the first one fail."""
    log = NS(done=[], manager_fails=False, store_fails=False)

    def delete_document(document_id):
        if log.manager_fails:
            raise RuntimeError("the database is away")
        log.done.append(("document", document_id))

    def delete_object(Bucket, Key):  # noqa: N803 -- the storage client's own names
        if log.store_fails:
            raise RuntimeError("the store is away")
        log.done.append(("object", Bucket, Key))

    graph = NS(forget_document=lambda ws, document_id: log.done.append(("graph", ws, document_id)))
    monkeypatch.setattr("api.documents.get_document_manager", lambda _ws: NS(delete_document=delete_document))
    monkeypatch.setattr("core.storage.get_s3_client", lambda *_args: NS(delete_object=delete_object))
    monkeypatch.setattr("modules.knowledge.graph_service.get_graph_service", lambda: graph)
    return log


def test_an_object_in_storage_and_the_graphs_facts_go_with_the_document(steps):
    remove_document(NS(id=12, file_path=f"s3://docs/{OWN_KEY}"), WS)
    assert steps.done == [("document", 12), ("object", "docs", OWN_KEY), ("graph", WS, 12)]


def test_an_object_outside_the_workspaces_prefix_is_left(steps):
    remove_document(NS(id=12, file_path="s3://docs/shared/notes.md"), WS)
    assert steps.done == [("document", 12), ("graph", WS, 12)]


def test_a_delete_that_fails_leaves_the_source(steps, tmp_path):
    stored = tmp_path / "notes.md"
    stored.write_text("x")
    steps.manager_fails = True
    with pytest.raises(RuntimeError):
        remove_document(NS(id=12, file_path=str(stored)), WS)
    assert stored.exists() and steps.done == []


def test_a_store_or_a_graph_that_fails_does_not_fail_the_delete(steps, monkeypatch):
    def away():
        raise RuntimeError("the graph is away")

    steps.store_fails = True
    monkeypatch.setattr("modules.knowledge.graph_service.get_graph_service", away)
    remove_document(NS(id=12, file_path=f"s3://docs/{OWN_KEY}"), WS)
    assert steps.done == [("document", 12)]


def test_a_document_without_a_source_has_nothing_to_delete():
    assert document_removal.remove_source(None) is None
    assert document_removal.remove_source("/nowhere/notes.md") is None


class _Session:
    def __init__(self, document):
        self.document, self.deleted, self.fails = document, [], False

    def query(self, *_args, **_kw):
        return self

    filter = query

    def first(self):
        return self.document

    def delete(self, row):
        self.deleted.append(row)

    def flush(self):
        if self.fails:
            raise RuntimeError("the database is away")


def test_the_platforms_own_delete_removes_the_local_file_and_builds_no_vector_store(steps, monkeypatch, tmp_path):
    from modules.search.vector_store.backends import s3_vectors_backend
    from modules.tools.discovery.handlers_documents import delete_document

    def unused(**_kw):
        raise AssertionError("no vector store is configured")

    monkeypatch.setattr("config.config.S3_VECTORS_ENABLED", False)
    monkeypatch.setattr(s3_vectors_backend, "S3VectorsBackend", unused)
    stored = tmp_path / "3f9c.md"
    stored.write_text("x")
    db = _Session(NS(id=12, original_filename="notes.md", filename="notes.md", file_path=str(stored)))
    answer = asyncio.run(delete_document(db, UUID(WS), {"document_id": 12}))
    assert answer["cleanup"] == ["Stored file deleted", "Database record deleted"]
    assert not stored.exists() and db.deleted == [db.document] and steps.done == [("graph", WS, 12)]


def test_the_platforms_own_delete_that_fails_leaves_the_source_and_the_vectors(steps, monkeypatch, tmp_path):
    from modules.tools.discovery import handlers_documents

    cleaned = []
    monkeypatch.setattr("config.config.S3_VECTORS_ENABLED", True)
    monkeypatch.setattr(handlers_documents, "_vectors_note", lambda *args: cleaned.append(args))
    stored = tmp_path / "3f9c.md"
    stored.write_text("x")
    db = _Session(NS(id=12, original_filename="notes.md", filename="notes.md", file_path=str(stored)))
    db.fails = True
    with pytest.raises(RuntimeError):
        asyncio.run(handlers_documents.delete_document(db, UUID(WS), {"document_id": 12}))
    assert stored.exists() and cleaned == [] and steps.done == []
