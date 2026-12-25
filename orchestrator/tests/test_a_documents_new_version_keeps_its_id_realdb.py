"""A document's new version is put in its place under the same id, so a citation of it still opens.

* A version that is processed becomes the document: its text, its name, its size, its source. The source
  before it is deleted, and what a person set on the document (its teams, its description) stays.
* One that cannot be stored or processed leaves the document answering from the text it had, and the
  source it would have had is deleted. A document that never had any text says it failed.

The rows are real, on the test's own connection, which the code under test is given as its own: nothing is
committed. The object store and the ingestion are fakes; ``chunk_store`` has its own tests.
"""
from __future__ import annotations

import asyncio
import hashlib
from types import SimpleNamespace

import pytest
from sqlalchemy import text

from modules.rag.ingestion import new_version
from modules.rag.ingestion.manager import DocumentManager
from modules.rag.ingestion.records import DocumentType

pytestmark = pytest.mark.integration

OLD_SOURCE = "s3://docs/workspaces/w/documents/old_prices.md"
OLD_TEXT, NEW_TEXT = "The old price.", "The new price."


class _TheTestsConnection:
    """The test's connection, handed to the code: what it commits stays in the test's transaction."""

    def __init__(self, raw):
        self.raw = raw

    def cursor(self):
        return self.raw.cursor()

    def commit(self):
        pass

    def rollback(self):
        pass

    def close(self):
        pass


@pytest.fixture
def world(db_session, seed_workspace, monkeypatch, tmp_path):
    """One processed document, and a manager whose store and ingestion are fakes."""
    db, workspace_id = db_session, seed_workspace()
    document_id = db.execute(text(
        "INSERT INTO documents (workspace_id, filename, file_type, file_size, file_path, content_hash, status, "
        "chunk_count, description, team_access) VALUES (CAST(:ws AS uuid), 'prices.md', 'md', 3, :source, 'old-hash', "
        "'processing', 1, 'My own words', ARRAY['finance']) RETURNING id"),
        {"ws": workspace_id, "source": OLD_SOURCE}).scalar()
    _hold(db, document_id, OLD_TEXT)
    connection = _TheTestsConnection(db.connection().connection)
    monkeypatch.setattr("psycopg2.connect", lambda **_kw: connection)
    state = SimpleNamespace(db=db, document_id=document_id, workspace_id=workspace_id, audited=[], deleted=[],
                            store_fails=False, ingest_fails=False, path=tmp_path / "3f9c.md")
    state.path.write_text(NEW_TEXT)
    monkeypatch.setattr(new_version, "record_with_cursor", lambda _cursor, *change: state.audited.append(change))
    monkeypatch.setattr("services.document_removal.remove_source", state.deleted.append)

    def upload(_path, number, name):
        if state.store_fails:
            raise ConnectionError("the object store is away")
        return f"workspaces/{workspace_id}/documents/{number}_{name}"

    async def process(number, _path, _type, _key, filename):
        state.ingested_as = filename
        if state.ingest_fails:
            db.execute(text("UPDATE documents SET status = 'failed' WHERE id = :id"), {"id": number})
            raise RuntimeError("the parser gave up")
        _hold(db, number, NEW_TEXT)
        db.execute(text("UPDATE documents SET status = 'completed' WHERE id = :id"), {"id": number})

    manager = DocumentManager.__new__(DocumentManager)
    manager.db_config, manager.s3_bucket, manager.workspace_id = {}, "docs", workspace_id
    manager.processor = SimpleNamespace(detect_file_type=lambda _path: DocumentType.MARKDOWN)
    manager._upload_to_s3, manager._process_document = upload, process
    state.manager = manager
    return state


def _hold(db, document_id, words):
    db.execute(text("DELETE FROM document_chunks WHERE document_id = :id"), {"id": document_id})
    db.execute(text("INSERT INTO document_chunks (document_id, chunk_index, content) VALUES (:id, 0, :words)"),
               {"id": document_id, "words": words})


def _replace(world, filename="prices.md"):
    asyncio.run(world.manager.replace_upload(world.document_id, str(world.path), filename))


def _row(world):
    return world.db.execute(text("SELECT * FROM documents WHERE id = :id"), {"id": world.document_id}).mappings().one()


def _text(world):
    return world.db.execute(text("SELECT content FROM document_chunks WHERE document_id = :id"),
                            {"id": world.document_id}).scalars().all()


def test_the_new_version_becomes_the_document(world):
    _replace(world, filename="prices-2027.md")
    row, digest = _row(world), hashlib.sha256(NEW_TEXT.encode()).hexdigest()
    assert (row["status"], row["filename"], row["file_size"], row["content_hash"]) == (
        "completed", "prices-2027.md", len(NEW_TEXT), digest)
    assert row["file_path"] == (f"s3://docs/workspaces/{world.workspace_id}/documents/"
                                f"{world.document_id}_{digest[:12]}_prices-2027.md")
    assert _text(world) == [NEW_TEXT] and world.ingested_as == "prices-2027.md"
    assert world.deleted == [OLD_SOURCE]


def test_what_a_person_set_on_the_document_stays(world):
    _replace(world)
    assert (_row(world)["description"], _row(world)["team_access"]) == ("My own words", ["finance"])


def test_the_change_is_in_the_audit_log(world):
    _replace(world, filename="prices-2027.md")
    [(table, before, after)] = world.audited
    assert table == "documents" and before["id"] == after["id"] == world.document_id
    assert (before["filename"], after["filename"]) == ("prices.md", "prices-2027.md")


@pytest.mark.parametrize("broken", ["store_fails", "ingest_fails"])
def test_a_version_that_fails_leaves_the_document_as_it_was(world, broken):
    setattr(world, broken, True)
    before = dict(_row(world))
    with pytest.raises((ConnectionError, RuntimeError)):
        _replace(world)
    assert dict(_row(world)) == {**before, "status": "completed"} and _text(world) == [OLD_TEXT]
    assert OLD_SOURCE not in world.deleted and len(world.deleted) == (1 if broken == "ingest_fails" else 0)
    assert world.audited == []


@pytest.mark.parametrize("broken", ["store_fails", "ingest_fails"])
def test_a_document_that_never_had_text_says_it_failed(world, broken):
    setattr(world, broken, True)
    world.db.execute(text("DELETE FROM document_chunks WHERE document_id = :id"), {"id": world.document_id})
    with pytest.raises((ConnectionError, RuntimeError)):
        _replace(world)
    assert _row(world)["status"] == "failed"


def test_a_source_the_document_already_has_is_not_deleted_when_it_fails_again(world):
    _replace(world)
    world.db.execute(text("UPDATE documents SET status = 'processing' WHERE id = :id"), {"id": world.document_id})
    world.deleted.clear()
    world.ingest_fails = True
    with pytest.raises(RuntimeError):
        _replace(world)
    assert world.deleted == [] and _row(world)["status"] == "completed"


def test_the_uploads_that_hold_a_files_bytes(world):
    digest = hashlib.sha256(NEW_TEXT.encode()).hexdigest()

    def add(status, source_type=None):
        return world.db.execute(text(
            "INSERT INTO documents (workspace_id, filename, content_hash, status, source_type) "
            "VALUES (CAST(:ws AS uuid), 'a.md', :hash, :status, :source) RETURNING id"),
            {"ws": world.workspace_id, "hash": digest, "status": status, "source": source_type}).scalar()

    first, second = add("completed"), add("completed")
    add("failed"), add("completed", source_type="agent_output")
    assert asyncio.run(world.manager.holding(str(world.path))) == {first, second}
