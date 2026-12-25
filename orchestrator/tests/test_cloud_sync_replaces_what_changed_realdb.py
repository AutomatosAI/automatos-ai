"""A cloud drive's sync against Postgres: what it fetches, replaces, keeps and records.

* A changed file keeps its document: the new version is put in its place under the same id, so a
  citation in an older chat still opens it, and its teams and pins stay.
* When the workspace already has the new version's bytes, the file moves to the document that has
  them, and the copy the sync made before goes: its row, its stored source and what the Knowledge
  Graph learned from it. The chats that pinned it pin the other.
* A document somebody uploaded, or one another synced file still uses, is never removed.
* An unchanged file is not fetched again.
* A file that fails to process keeps its last good copy, and leaves one failed document at most.
* A file whose document is being processed by something else waits for the next sync.
* A listing that failed records a failed job and touches nothing.

The drive, the download and the ingestion are fakes; the rows are real. Each test runs in a
transaction rolled back at the end (``commit`` releases a savepoint).
"""
from __future__ import annotations

import asyncio
import hashlib
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest
from sqlalchemy import text

import core.cache as cache_mod
from core.models import Document
from core.models.cloud_sync import CloudDocument, CloudSyncConfig
from core.models.composio import ComposioConnection, ComposioEntity
from core.utils.background_tasks import on_the_event_loop
from modules.rag.pinned_context import list_pinned, pin_document
from modules.rag.services import cloud_file_downloader as downloader_mod
from modules.rag.services import cloud_sync_service as sync_mod

pytestmark = pytest.mark.integration

SYNC_MAKER = "cloud_sync_GOOGLEDRIVE"
PROVIDER_DETAIL = "HTTP 401 trace at /srv/internal"


@pytest.fixture
def db(test_engine):
    """A session whose commit releases a savepoint and whose rollback returns to one."""
    from sqlalchemy.orm import Session

    connection = test_engine.connect()
    transaction = connection.begin()
    session = Session(bind=connection, join_transaction_mode="create_savepoint", autoflush=False)
    yield session
    session.close()
    transaction.rollback()
    connection.close()


class _Documents:
    """The ingestion: identical bytes give the document already held; ``unreadable`` bytes
    leave a failed row and raise, as the real one does."""

    def __init__(self, db, workspace_id):
        self.db, self.workspace_id = db, workspace_id
        self.unreadable: set[bytes] = set()
        self.replaced: list[int] = []
        self.removed: list[int] = []
        self.sources_removed: list[str] = []
        self.facts_forgotten: list[int] = []

    async def upload_document(self, *, file_path, filename, tags, description, created_by):
        body = Path(file_path).read_bytes()
        held = self.db.query(Document).filter(
            Document.workspace_id == self.workspace_id, Document.content_hash == _digest(body),
            Document.status == "completed").first()
        if held is not None:
            return held.id
        status = "failed" if body in self.unreadable else "completed"
        document = _document(self.db, self.workspace_id, filename, body, created_by, status)
        if status == "failed":
            raise RuntimeError("the parser gave up")
        return document.id

    async def holding(self, file_path):
        rows = self.db.query(Document.id).filter(
            Document.workspace_id == self.workspace_id, Document.status == "completed",
            Document.content_hash == _digest(Path(file_path).read_bytes()))
        return frozenset(row.id for row in rows)

    async def replace_upload(self, document_id, *, file_path, filename):
        body = Path(file_path).read_bytes()
        document = self.db.get(Document, document_id)
        assert document.status == "processing", "claimed before it is replaced"
        if body in self.unreadable:
            document.status = "completed" if document.chunk_count else "failed"
            self.db.commit()
            raise RuntimeError("the parser gave up")
        document.filename, document.content_hash, document.status = filename, _digest(body), "completed"
        document.chunk_count = 2
        self.db.commit()
        self.replaced.append(document_id)

    def delete_document(self, document_id):
        in_use = self.db.query(CloudDocument).filter(CloudDocument.document_id == document_id).count()
        assert in_use == 0, "the file must point at its new copy before the old one goes"
        self.db.execute(text("DELETE FROM documents WHERE id = :id"), {"id": document_id})
        self.db.commit()
        self.removed.append(document_id)

    def delete_object(self, *, Bucket, Key):  # noqa: N803 -- the storage client's own names
        self.sources_removed.append(f"s3://{Bucket}/{Key}")

    def forget_document(self, workspace_id, document_id):
        assert workspace_id == str(self.workspace_id)
        on_the_event_loop(asyncio.get_running_loop)  # the real one schedules there: raises where no loop is in reach
        self.facts_forgotten.append(document_id)


def _digest(body):
    return hashlib.sha256(body).hexdigest()


def _document(db, workspace_id, filename, body, created_by, status="completed"):
    document = Document(
        workspace_id=workspace_id, filename=filename, content_hash=_digest(body), created_by=created_by,
        status=status, chunk_count=0 if status == "failed" else 2, team_access=[],
    )
    db.add(document)
    db.flush()
    document.file_path = _source(workspace_id, document.id, filename)
    db.commit()
    return document


def _source(workspace_id, document_id, filename):
    return f"s3://docs/workspaces/{workspace_id}/documents/{document_id}_{filename}"


@pytest.fixture
def world(db, monkeypatch, tmp_path):
    """A workspace with a connected drive whose files are ``files``: id to (name, bytes, time of change)."""
    workspace_id = uuid.uuid4()
    db.execute(text("INSERT INTO workspaces (id, name) VALUES (CAST(:id AS uuid), 'test-ws')"), {"id": str(workspace_id)})
    entity = ComposioEntity(workspace_id=workspace_id, composio_entity_id=f"sync-{uuid.uuid4().hex[:8]}")
    db.add(entity)
    db.flush()
    connection = ComposioConnection(entity_id=entity.id, app_name="GOOGLEDRIVE", status="active")
    db.add(connection)
    db.flush()
    config = CloudSyncConfig(connection_id=connection.id, root_folder_path="root-id", sync_enabled=True,
                             default_team_access=[])
    db.add(config)
    db.commit()
    state = SimpleNamespace(
        db=db, workspace_id=workspace_id, connection=connection, config=config, files={}, downloads=[],
        documents=_Documents(db, workspace_id), listing_fails=False)

    async def execute(**_kw):
        if state.listing_fails:
            return {"success": False, "data": None, "error": PROVIDER_DETAIL}
        listed = [{"id": key, "name": name, "modifiedTime": changed} for key, (name, _b, changed) in state.files.items()]
        return {"success": True, "data": {"data": {"files": listed}}, "error": None}

    class _Downloader:
        def __init__(self, _db):
            pass

        async def download_file(self, *, app_name, external_file_id, workspace_id, file_name):
            state.downloads.append(external_file_id)
            path = tmp_path / f"{uuid.uuid4().hex}.md"
            path.write_bytes(state.files[external_file_id][1])
            return str(path)

    monkeypatch.setattr(cache_mod, "get_cache_service", lambda: SimpleNamespace(
        get_cloud_listing=lambda *_a: None, set_cloud_listing=lambda *_a: None))
    monkeypatch.setattr(downloader_mod, "CloudFileDownloader", _Downloader)
    monkeypatch.setattr(sync_mod, "_document_manager", lambda _workspace_id: state.documents)
    monkeypatch.setattr("api.documents.get_document_manager", lambda _workspace_id: state.documents)
    monkeypatch.setattr("core.storage.get_s3_client", lambda *_args: state.documents)
    monkeypatch.setattr("modules.knowledge.graph_service.get_graph_service", lambda: state.documents)
    state.service = sync_mod.CloudSyncService.__new__(sync_mod.CloudSyncService)
    state.service.db, state.service.executor = db, SimpleNamespace(execute=execute)
    return state


def _sync(world):
    return asyncio.run(world.service.sync_folder(world.connection.id, world.workspace_id))


def _held(world):
    """The workspace's documents, id to status."""
    world.db.expire_all()
    rows = world.db.query(Document).filter(Document.workspace_id == world.workspace_id).all()
    return {row.id: row.status for row in rows}


def _tracked(world, file_id):
    world.db.expire_all()
    return world.db.query(CloudDocument).filter(
        CloudDocument.connection_id == world.connection.id, CloudDocument.external_file_id == file_id).one()


def _change(world, file_id, body, day, name="prices.md"):
    """A person changes the file in the drive, and the drive is synced."""
    world.files[file_id] = (name, body, f"2026-03-0{day}T10:00:00Z")
    return _sync(world)


def test_a_changed_file_keeps_its_document(world):
    _change(world, "f1", b"old price", 1)
    document_id = _tracked(world, "f1").document_id

    job = _change(world, "f1", b"new price", 2)
    assert (job.status, job.files_synced) == ("completed", 1)
    assert _tracked(world, "f1").document_id == document_id and world.documents.replaced == [document_id]
    assert _held(world) == {document_id: "completed"} and _hash(world, document_id) == _digest(b"new price")
    assert world.documents.removed == [] and world.documents.facts_forgotten == []


def _hash(world, document_id):
    return world.db.query(Document.content_hash).filter(Document.id == document_id).scalar()


def test_a_file_saved_again_without_a_change_is_not_processed_again(world):
    _change(world, "f1", b"price", 1)
    document_id = _tracked(world, "f1").document_id
    later = _document(world.db, world.workspace_id, "prices.md", b"price", "user_1").id  # the same bytes, uploaded

    assert _change(world, "f1", b"price", 2).files_synced == 1
    assert _tracked(world, "f1").document_id == document_id and set(_held(world)) == {document_id, later}
    assert world.documents.replaced == [] and world.documents.removed == []


def test_a_file_whose_new_bytes_are_an_upload_moves_to_it(world):
    _change(world, "f1", b"old price", 1)
    old = _tracked(world, "f1").document_id
    uploaded = _document(world.db, world.workspace_id, "prices.md", b"new price", "user_1").id

    _change(world, "f1", b"new price", 2)
    assert _tracked(world, "f1").document_id == uploaded and _held(world) == {uploaded: "completed"}
    assert world.documents.removed == [old] and world.documents.replaced == []
    assert world.documents.sources_removed == [_source(world.workspace_id, old, "prices.md")]
    assert world.documents.facts_forgotten == [old]


@pytest.mark.parametrize("copy_is_listed", ["after", "before"])
def test_a_copy_of_a_file_made_before_it_changed_keeps_the_old_text(world, copy_is_listed):
    """Saving a file under another name and then changing it: one sync sees both."""
    _change(world, "f1", b"old price", 1)
    now = {"f1": ("prices.md", b"new price", "2026-03-02T10:00:00Z"),
           "f2": ("prices-old.md", b"old price", "2026-03-02T10:00:00Z")}
    world.files = now if copy_is_listed == "after" else {key: now[key] for key in ("f2", "f1")}
    assert _sync(world).files_synced == 2
    assert _hash(world, _tracked(world, "f1").document_id) == _digest(b"new price")
    assert _hash(world, _tracked(world, "f2").document_id) == _digest(b"old price")


def test_a_document_that_is_being_processed_waits_for_the_next_sync(world):
    _change(world, "f1", b"old price", 1)
    document_id = _tracked(world, "f1").document_id
    world.db.execute(text("UPDATE documents SET status = 'processing' WHERE id = :id"), {"id": document_id})
    world.db.commit()

    assert _change(world, "f1", b"new price", 2).files_errored == 1
    row = _tracked(world, "f1")
    assert (row.document_id, row.sync_status) == (document_id, "error") and "next sync" in row.sync_error
    assert _held(world) == {document_id: "processing"} and world.documents.replaced == []

    world.db.execute(text("UPDATE documents SET status = 'completed' WHERE id = :id"), {"id": document_id})
    world.db.commit()
    assert _sync(world).files_synced == 1 and _hash(world, document_id) == _digest(b"new price")


def _limit(world, document_id, teams):
    """What a person does on the Documents page: limit one document to some teams."""
    world.db.execute(text("UPDATE documents SET team_access = :teams WHERE id = :id"),
                     {"teams": teams, "id": document_id})
    world.db.commit()


def _teams(world, file_id):
    return world.db.query(Document).filter(Document.id == _tracked(world, file_id).document_id).one().team_access


def test_a_changed_file_stays_with_the_teams_a_person_limited_it_to(world):
    world.files["f1"] = ("prices.md", b"old price", "2026-03-01T10:00:00Z")
    _sync(world)
    old = _tracked(world, "f1").document_id
    _limit(world, old, ["finance"])

    world.files["f1"] = ("prices.md", b"new price", "2026-03-02T10:00:00Z")
    _sync(world)
    assert _hash(world, old) == _digest(b"new price") and _teams(world, "f1") == ["finance"]


def test_a_failed_file_stays_with_its_teams_through_every_retry(world):
    world.documents.unreadable.add(b"broken")
    world.files["f1"] = ("notes.md", b"broken", "2026-03-01T10:00:00Z")
    _sync(world)
    _limit(world, _tracked(world, "f1").document_id, ["finance"])
    _sync(world)
    assert _teams(world, "f1") == ["finance"]

    world.files["f1"] = ("notes.md", b"mended", "2026-03-02T10:00:00Z")
    _sync(world)
    assert _tracked(world, "f1").sync_status == "synced" and _teams(world, "f1") == ["finance"]


def test_the_drives_own_teams_come_before_those_of_the_old_copy(world):
    world.files["f1"] = ("prices.md", b"old price", "2026-03-01T10:00:00Z")
    _sync(world)
    _limit(world, _tracked(world, "f1").document_id, ["finance"])
    world.config.default_team_access = ["sales"]
    world.db.commit()

    world.files["f1"] = ("prices.md", b"new price", "2026-03-02T10:00:00Z")
    _sync(world)
    assert _teams(world, "f1") == ["sales"]


@pytest.fixture
def chat(world):
    """A chat of the workspace."""
    user_id = world.db.execute(text("INSERT INTO users (email, username) VALUES (:e, :u) RETURNING id"),
                               {"e": f"{uuid.uuid4()}@t.test", "u": f"sync-{uuid.uuid4().hex[:12]}"}).scalar()
    chat_id = uuid.uuid4()
    world.db.execute(
        text("INSERT INTO chats (id, user_id, workspace_id, title, visibility) "
             "VALUES (CAST(:id AS uuid), :user, CAST(:ws AS uuid), 'pins', 'private')"),
        {"id": str(chat_id), "user": user_id, "ws": str(world.workspace_id)})
    world.db.commit()
    return chat_id


def _pin(world, chat, document_id):
    pinned = pin_document(world.db, chat_id=chat, document_id=document_id, workspace_id=world.workspace_id)
    assert pinned["success"] is True


def _pinned(world, chat):
    return [pin["document_id"] for pin in list_pinned(world.db, chat_id=chat, workspace_id=world.workspace_id)]


def test_a_chat_that_pinned_a_changed_file_still_pins_it(world, chat):
    _change(world, "f1", b"old price", 1)
    document_id = _tracked(world, "f1").document_id
    _pin(world, chat, document_id)

    _change(world, "f1", b"new price", 2)
    assert _tracked(world, "f1").document_id == document_id and _pinned(world, chat) == [document_id]


def test_a_chats_pin_moves_with_the_file_to_the_document_that_has_its_bytes(world, chat):
    _change(world, "f1", b"old price", 1)
    _pin(world, chat, _tracked(world, "f1").document_id)
    uploaded = _document(world.db, world.workspace_id, "prices.md", b"new price", "user_1").id

    _change(world, "f1", b"new price", 2)
    assert _held(world) == {uploaded: "completed"} and _pinned(world, chat) == [uploaded]


def test_a_chat_that_already_pins_the_new_copy_has_it_once(world, chat):
    world.files["f1"] = ("prices.md", b"old price", "2026-03-01T10:00:00Z")
    _sync(world)
    uploaded = _document(world.db, world.workspace_id, "prices.md", b"new price", "user_1").id
    _pin(world, chat, _tracked(world, "f1").document_id)
    _pin(world, chat, uploaded)

    world.files["f1"] = ("prices.md", b"new price", "2026-03-02T10:00:00Z")
    _sync(world)
    assert _tracked(world, "f1").document_id == uploaded  # the same bytes: the document already held
    assert _held(world) == {uploaded: "completed"} and _pinned(world, chat) == [uploaded]


def test_a_failed_file_keeps_its_document_and_its_pin_until_it_works(world, chat):
    world.documents.unreadable.add(b"broken")
    _change(world, "f1", b"broken", 1)
    document_id = _tracked(world, "f1").document_id
    _pin(world, chat, document_id)
    _sync(world)
    assert _held(world) == {document_id: "failed"} and _pinned(world, chat) == [document_id]

    _change(world, "f1", b"mended", 2)
    assert _held(world) == {document_id: "completed"} and _pinned(world, chat) == [document_id]


def test_a_pinned_document_that_stays_keeps_its_pin(world, chat):
    uploaded = _document(world.db, world.workspace_id, "prices.md", b"old price", "user_1").id
    world.files["f1"] = ("prices.md", b"old price", "2026-03-01T10:00:00Z")
    _sync(world)
    _pin(world, chat, uploaded)

    world.files["f1"] = ("prices.md", b"new price", "2026-03-02T10:00:00Z")
    _sync(world)
    assert _tracked(world, "f1").document_id != uploaded and _pinned(world, chat) == [uploaded]


def test_a_document_somebody_uploaded_is_never_removed(world):
    uploaded = _document(world.db, world.workspace_id, "prices.md", b"old price", "user_1").id
    world.files["f1"] = ("prices.md", b"old price", "2026-03-01T10:00:00Z")
    _sync(world)
    assert _tracked(world, "f1").document_id == uploaded  # the same bytes: the document already held

    world.files["f1"] = ("prices.md", b"new price", "2026-03-02T10:00:00Z")
    _sync(world)
    assert uploaded in _held(world) and world.documents.removed == []
    assert world.documents.sources_removed == [] and world.documents.facts_forgotten == []


def test_a_copy_another_synced_file_uses_is_kept(world):
    shared = _document(world.db, world.workspace_id, "a.md", b"same", SYNC_MAKER).id
    world.files.update(f1=("a.md", b"same", "2026-03-01T10:00:00Z"), f2=("b.md", b"same", "2026-03-01T10:00:00Z"))
    _sync(world)
    world.files["f1"] = ("a.md", b"changed", "2026-03-02T10:00:00Z")
    _sync(world)
    assert shared in _held(world) and _tracked(world, "f2").document_id == shared


@pytest.mark.parametrize("changed", ["2026-03-01T10:00:00Z", "2026-03-01T10:00:00.123Z", "2026-03-01T03:00:00-07:00"])
def test_an_unchanged_file_is_not_fetched_again(world, changed):
    world.files["f1"] = ("notes.md", b"text", changed)
    _sync(world)
    job = _sync(world)
    assert world.downloads == ["f1"]
    assert (job.files_synced, job.files_skipped) == (0, 1)


def test_teams_chosen_later_reach_the_files_found_unchanged(world):
    world.files["f1"] = ("notes.md", b"text", "2026-03-01T10:00:00Z")
    _sync(world)
    world.config.default_team_access = ["finance"]
    world.db.commit()
    _sync(world)
    assert world.downloads == ["f1"]
    document = world.db.query(Document).filter(Document.id == _tracked(world, "f1").document_id).one()
    assert document.team_access == ["finance"]


def test_a_version_that_fails_to_process_leaves_the_last_good_copy(world):
    world.files["f1"] = ("notes.md", b"good", "2026-03-01T10:00:00Z")
    _sync(world)
    good = _tracked(world, "f1").document_id

    world.documents.unreadable.add(b"broken")
    world.files["f1"] = ("notes.md", b"broken", "2026-03-02T10:00:00Z")
    assert _sync(world).files_errored == 1
    row = _tracked(world, "f1")
    assert (row.sync_status, row.document_id) == ("error", good)
    assert _held(world) == {good: "completed"}

    world.files["f1"] = ("notes.md", b"mended", "2026-03-03T10:00:00Z")
    _sync(world)
    row = _tracked(world, "f1")
    assert row.sync_status == "synced" and _held(world) == {row.document_id: "completed"}


def test_a_new_file_that_fails_on_every_sync_leaves_one_failed_document(world):
    world.documents.unreadable.add(b"broken")
    world.files["f1"] = ("notes.md", b"broken", "2026-03-01T10:00:00Z")
    _sync(world)
    _sync(world)
    row = _tracked(world, "f1")
    assert row.sync_status == "error" and _held(world) == {row.document_id: "failed"}
    assert world.documents.removed == []


def test_a_failed_listing_is_a_failed_sync_and_touches_nothing(world):
    world.files["f1"] = ("notes.md", b"text", "2026-03-01T10:00:00Z")
    _sync(world)
    before = _held(world)
    synced_at, last_sync_at = world.connection.last_successful_sync, world.config.last_sync_at

    world.listing_fails = True
    job = _sync(world)
    assert job.status == "failed" and "GOOGLEDRIVE" in job.error_message
    assert PROVIDER_DETAIL not in job.error_message
    assert _held(world) == before and _tracked(world, "f1").sync_status == "synced"
    assert (world.connection.last_successful_sync, world.config.last_sync_at) == (synced_at, last_sync_at)
