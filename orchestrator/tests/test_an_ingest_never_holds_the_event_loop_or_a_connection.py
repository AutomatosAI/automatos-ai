"""Taking a document in keeps the event loop free, and holds no connection while a model is asked.

Every stage that parses, or waits on Postgres or object storage, runs in a thread, on a connection
of its own. A document that fails says so on its row, whichever stage it fails at.
"""
from __future__ import annotations

import asyncio
import threading
from dataclasses import replace
from types import SimpleNamespace as NS

import pytest

from config import config
from modules.rag.ingestion import manager as mgr
from modules.rag.ingestion.records import DocumentChunk, DocumentType

TEXT = "The quarterly price list for every shop in the northern region."
ROW = ("ws-1", ["sales"], "prices.md")


class _Db:
    """The database: its open connections, its committed statements, and the threads it was used from."""

    def __init__(self, fail_on=None):
        self.fail_on, self.open, self.committed, self.threads = fail_on, 0, [], set()

    def connect(self, **_kw):
        self.open += 1
        return _Conn(self)

    def statuses(self):
        return [params[0] for sql, params in self.committed if sql.startswith("UPDATE documents SET status")]


class _Conn:
    def __init__(self, db):
        self.db, self.pending, self.row = db, [], None

    def cursor(self):
        return self

    def execute(self, sql, params=None):
        self.db.threads.add(threading.get_ident())
        sql = " ".join(sql.split())
        if self.db.fail_on and self.db.fail_on in sql:
            raise RuntimeError("the database refused")
        if "RETURNING workspace_id, team_access, filename" in sql:
            self.row = ROW
        elif sql.startswith(("SELECT id FROM documents WHERE id", "INSERT INTO documents")):
            self.row = (7,)
        elif "FROM workspaces" in sql:
            self.row = (True, None)
        else:
            self.row = None
        self.pending.append((sql, params))

    def fetchone(self):
        return self.row

    def fetchall(self):
        return []

    def commit(self):
        self.db.committed.extend(self.pending)
        self.pending = []

    def rollback(self):
        self.pending = []

    def close(self):
        self.pending = []
        self.db.open -= 1


class _Vectors:
    def __init__(self):
        self.documents, self.threads = [], set()

    def add_documents(self, documents, embeddings):
        self.threads.add(threading.get_ident())
        self.documents.extend(documents)
        return [d["chunk_index"] for d in documents]

    def delete_keys(self, _keys):
        return 0, 0


def _manager(monkeypatch, db, vectors=None):
    import modules.rag.ingestion.multimodal as multimodal

    manager = mgr.DocumentManager.__new__(mgr.DocumentManager)
    manager.db_config, manager.workspace_id, manager.s3_bucket = {}, None, "docs"
    manager.use_s3_vectors, manager._s3_backend = vectors is not None, vectors
    manager.parsed_on, manager.open_while_embedding, manager.beats, manager.metadata = set(), [], [], []

    def read(_path):
        manager.parsed_on.add(threading.get_ident())
        return TEXT

    def chunk(text, _type, metadata):
        manager.parsed_on.add(threading.get_ident())
        manager.metadata.append(metadata)
        return [DocumentChunk(document_id=0, chunk_index=0, content=text, metadata=metadata)]

    async def embed(texts):
        manager.open_while_embedding.append(db.open)
        return [[0.1]] * len(texts)

    manager.processor = NS(extract_text_from_file=read, chunk_document=chunk,
                           detect_file_type=lambda _path: DocumentType.MARKDOWN)
    manager._generate_embeddings_batch = embed
    manager._emit_ingest_heartbeat = lambda **kw: manager.beats.append(kw["status"])
    monkeypatch.setattr(mgr.psycopg2, "connect", db.connect)
    monkeypatch.setattr(mgr, "_KB_ENTITIES_EXISTS", False)
    monkeypatch.setattr(type(config), "RAG_CONTEXTUAL_ANNOTATIONS_ENABLED", property(lambda _self: False))
    monkeypatch.setattr(multimodal, "FormulaProcessor", lambda: NS(extract_formulas_from_text=lambda _t: []))
    return manager


def _process(manager, filename=None):
    asyncio.run(manager._process_document(7, "/tmp/3f9c2a.md", DocumentType.MARKDOWN, filename=filename))


def test_parsing_the_database_and_the_vector_store_are_reached_from_threads(monkeypatch):
    db, vectors = _Db(), _Vectors()
    manager = _manager(monkeypatch, db, vectors)
    _process(manager)
    assert manager.parsed_on and db.threads and vectors.threads
    assert threading.get_ident() not in manager.parsed_on | db.threads | vectors.threads
    assert db.statuses() == ["completed"] and manager.beats == ["green"]


def test_no_connection_is_open_while_the_text_is_embedded(monkeypatch):
    db = _Db()
    manager = _manager(monkeypatch, db)
    _process(manager)
    assert manager.open_while_embedding == [0] and db.open == 0


def test_chunks_and_vectors_carry_the_documents_name_not_the_local_files(monkeypatch):
    db, vectors = _Db(), _Vectors()
    manager = _manager(monkeypatch, db, vectors)
    _process(manager)
    assert [(d["file_name"], d["source_file"]) for d in vectors.documents] == [("prices.md", "prices.md")]
    assert manager.metadata[0]["source_file"] == "prices.md" and manager.metadata[0]["team_access"] == ["sales"]


@pytest.mark.parametrize("on, embedded", [(True, f"Prices, spring. {TEXT}"), (False, TEXT)])
def test_a_chunks_annotation_is_embedded_and_stored_with_it_only_when_switched_on(monkeypatch, on, embedded):
    from modules.rag.ingestion import contextual_annotator

    async def annotate(chunks, _document):
        return [replace(chunk, content=f"Prices, spring. {chunk.content}") for chunk in chunks]

    db, texts = _Db(), []
    manager = _manager(monkeypatch, db)

    async def embed(asked):
        texts.extend(asked)
        return [[0.1]] * len(asked)

    manager._generate_embeddings_batch = embed
    monkeypatch.setattr(contextual_annotator, "annotate_chunks", annotate)
    monkeypatch.setattr(type(config), "RAG_CONTEXTUAL_ANNOTATIONS_ENABLED", property(lambda _self: on))
    _process(manager)
    (stored,) = [params for sql, params in db.committed if sql.startswith("INSERT INTO document_chunks")]
    assert texts == [embedded] and stored[2] == embedded


def test_a_name_the_caller_gives_is_kept(monkeypatch):
    vectors = _Vectors()
    _process(_manager(monkeypatch, _Db(), vectors), filename="spring.md")
    assert vectors.documents[0]["file_name"] == "spring.md"


def test_a_stage_that_fails_marks_the_document_failed_and_closes_its_connection(monkeypatch):
    db = _Db(fail_on="INSERT INTO document_chunks")
    manager = _manager(monkeypatch, db)
    with pytest.raises(RuntimeError, match="the database refused"):
        _process(manager)
    assert db.statuses() == ["failed"] and manager.beats == ["down"] and db.open == 0


def test_an_ingest_that_is_cancelled_does_not_stay_processing(monkeypatch):
    db = _Db()
    manager = _manager(monkeypatch, db)

    async def never(_texts):
        await asyncio.Event().wait()

    manager._generate_embeddings_batch = never

    async def cut_off():
        task = asyncio.create_task(manager._process_document(7, "/tmp/3f9c2a.md", DocumentType.MARKDOWN))
        await asyncio.wait({task}, timeout=0.5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(cut_off())
    assert db.statuses() == ["failed"]


def test_an_upload_the_object_store_refuses_is_marked_failed(monkeypatch, tmp_path):
    db = _Db()
    manager = _manager(monkeypatch, db)
    manager.workspace_id = "ws-1"
    manager._processed_copy = lambda *_args: None
    manager._insert_document = lambda *_args: 7

    def refuse(*_args):
        raise ConnectionError("the object store is away")

    manager._upload_to_s3 = refuse
    source = tmp_path / "prices.md"
    source.write_text(TEXT)
    with pytest.raises(ConnectionError):
        asyncio.run(manager.upload_document(str(source), filename="prices.md"))
    assert db.statuses() == ["failed"] and db.open == 0


def test_an_upload_is_hashed_and_recorded_off_the_loop(monkeypatch, tmp_path):
    manager = _manager(monkeypatch, _Db())
    seen = {}

    def record(_path, metadata, content_hash, source_type):
        seen.update(thread=threading.get_ident(), name=metadata.filename, hash=content_hash, source=source_type)
        return 12, None

    manager._record_upload = record
    source = tmp_path / "prices.md"
    source.write_text(TEXT)
    assert asyncio.run(manager.upload_document(str(source), source_type="agent_output")) == 12
    assert seen.pop("thread") != threading.get_ident()
    assert seen == {"name": "prices.md", "hash": manager._calculate_file_hash(str(source)), "source": "agent_output"}
