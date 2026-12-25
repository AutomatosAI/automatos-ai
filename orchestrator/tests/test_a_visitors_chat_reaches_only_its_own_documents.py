"""What the document tools reach and change, on a website visitor's turn and on any turn.

- ``platform_reprocess_document`` and ``platform_delete_document`` reach only the
  documents the same turn's ``platform_list_documents`` reaches (a widget key's team
  lock included); another answers as not found. A reprocess rebuilds the document it
  names, under the same id, as ``POST /api/documents/{id}/reprocess`` does, and makes
  no second document; a source file it cannot read is told in a fixed sentence.
- ``platform_upload_document`` on a visitor's turn replaces only a document of the
  widget's own team, and never one a person keeps to themselves (``is_shared``
  false). A member's turn replaces as before. Its same-bytes check names an existing
  document only when the turn can list it; otherwise the upload goes on as a new one.
- ``platform_delete_document`` removes the document's vectors from its workspace's
  store, and a clean-up step that fails is told in a fixed sentence.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, MagicMock
from uuid import UUID

from modules.tools.discovery.handlers_documents import delete_document, reprocess_document, upload_document

LOCK = "franchise-a"
NOT_FOUND = {"success": False, "error": "Document not found"}
NO_SOURCE = {"success": False, "error": "The document's source file could not be read, so nothing was reprocessed."}
STORED_SOURCE_UNREACHABLE = {"success": False, "error": "S3 file not accessible"}


def _visitors_turn(team=LOCK):
    from core.security.surface import WIDGET, turn_surface

    return turn_surface(WIDGET, ("chat", "documents:read", "documents:write"), team)


def _document(db, workspace_id: UUID, name: str, *, teams=(), shared=True, file_path=None):
    from core.models import Document

    doc = Document(workspace_id=workspace_id, filename=name, original_filename=name, file_type="text", file_size=1,
                   file_path=file_path or f"/uploads/{name}", content_hash=f"hash-of-{name}-{shared}",
                   status="completed", team_access=list(teams), is_shared=shared)
    db.add(doc)
    db.flush()
    return doc


def _source(tmp_path, name: str) -> str:
    path = tmp_path / name
    path.write_text("The text of the document.")
    return str(path)


def _rebuilt_in_place(monkeypatch):
    """The in-place rebuild and the document manager, stood in for; ingestion itself is not run."""
    import api.documents as documents

    rebuild = AsyncMock(return_value=True)
    manager = NS(upload_document=AsyncMock(return_value=999), _process_document=AsyncMock(),
                 clear_chunks=MagicMock(return_value=0))
    monkeypatch.setattr(documents, "_reprocess_from_source", rebuild)
    monkeypatch.setattr(documents, "get_document_manager", lambda workspace_id: manager)
    return rebuild, manager


def test_a_visitors_reprocess_reaches_only_what_its_list_reaches(db_session, seed_workspace, monkeypatch, tmp_path):
    workspace_id = UUID(seed_workspace())
    rebuild, manager = _rebuilt_in_place(monkeypatch)
    margins = _document(db_session, workspace_id, "hq-margins.txt", teams=["hq"],
                        file_path=_source(tmp_path, "hq-margins.txt"))
    menu = _document(db_session, workspace_id, "menu.txt", teams=[LOCK], file_path=_source(tmp_path, "menu.txt"))

    def reprocess(doc) -> dict:
        return asyncio.run(reprocess_document(db_session, workspace_id, {"document_id": doc.id}))

    with _visitors_turn():
        assert reprocess(margins) == NOT_FOUND
        assert reprocess(menu)["success"] is True
    assert [c.args[1] for c in rebuild.await_args_list] == [menu.id]
    assert reprocess(margins)["success"] is True


def test_reprocess_rebuilds_the_same_document_and_makes_no_second_one(db_session, seed_workspace, monkeypatch,
                                                                      tmp_path):
    workspace_id = UUID(seed_workspace())
    rebuild, manager = _rebuilt_in_place(monkeypatch)
    doc = _document(db_session, workspace_id, "menu.txt", file_path=_source(tmp_path, "menu.txt"))

    reply = asyncio.run(reprocess_document(db_session, workspace_id, {"document_id": doc.id}))
    assert reply["success"] is True and reply["document_id"] == doc.id
    rebuild.assert_awaited_once_with(manager, doc.id, doc.file_path, doc.filename)
    manager.upload_document.assert_not_awaited()


def test_a_failed_reprocess_says_a_fixed_sentence(db_session, seed_workspace, monkeypatch, tmp_path):
    workspace_id = UUID(seed_workspace())
    rebuild, _ = _rebuilt_in_place(monkeypatch)
    rebuild.side_effect = RuntimeError("store example-store refused the call")
    doc = _document(db_session, workspace_id, "menu.txt", file_path=_source(tmp_path, "menu.txt"))

    reply = asyncio.run(reprocess_document(db_session, workspace_id, {"document_id": doc.id}))
    assert reply == {"success": False, "error": "Reprocessing failed."}
    assert doc.status == "failed"


def test_a_source_file_that_is_not_there_is_told_in_a_fixed_sentence(db_session, seed_workspace, monkeypatch):
    workspace_id = UUID(seed_workspace())
    rebuild, _ = _rebuilt_in_place(monkeypatch)
    doc = _document(db_session, workspace_id, "menu.txt", file_path="/uploads/example-missing/menu.txt")

    reply = asyncio.run(reprocess_document(db_session, workspace_id, {"document_id": doc.id}))
    assert reply == NO_SOURCE
    rebuild.assert_not_awaited()


def test_a_stored_source_that_cannot_be_read_is_told_in_a_fixed_sentence(db_session, seed_workspace, monkeypatch):
    workspace_id = UUID(seed_workspace())
    rebuild, _ = _rebuilt_in_place(monkeypatch)
    storage = MagicMock()
    storage.head_object.side_effect = RuntimeError("bucket example-bucket refused the call")
    monkeypatch.setattr("core.storage.get_s3_client", lambda: storage)
    doc = _document(db_session, workspace_id, "menu.txt", file_path="s3://example-bucket/docs/menu.txt")

    reply = asyncio.run(reprocess_document(db_session, workspace_id, {"document_id": doc.id}))
    assert reply == STORED_SOURCE_UNREACHABLE
    rebuild.assert_not_awaited()


def _upload(db, workspace_id: UUID, name: str, content: str) -> dict:
    return asyncio.run(upload_document(db, workspace_id, {"filename": name, "content": content}))


def _uploads_land_in(monkeypatch, tmp_path) -> None:
    import api.documents as documents

    monkeypatch.setattr(documents, "UPLOAD_DIR", tmp_path)
    _rebuilt_in_place(monkeypatch)


def test_a_visitors_upload_never_replaces_a_document_a_person_keeps(db_session, seed_workspace, monkeypatch,
                                                                    tmp_path):
    workspace_id = UUID(seed_workspace())
    _uploads_land_in(monkeypatch, tmp_path)
    kept = _document(db_session, workspace_id, "menu.txt", shared=False)
    notes = _document(db_session, workspace_id, "notes.txt", shared=False)

    with _visitors_turn(team=None):
        reply = _upload(db_session, workspace_id, "menu.txt", "Soup of the day.")
    assert "replaced" not in reply and reply["document_id"] != kept.id
    member = _upload(db_session, workspace_id, "notes.txt", "Notes for the morning.")
    assert member["replaced"] is True and member["document_id"] == notes.id


def test_a_locked_visitors_upload_replaces_only_its_teams_document(db_session, seed_workspace, monkeypatch, tmp_path):
    workspace_id = UUID(seed_workspace())
    _uploads_land_in(monkeypatch, tmp_path)
    everyones = _document(db_session, workspace_id, "specials.txt")

    with _visitors_turn():
        first = _upload(db_session, workspace_id, "specials.txt", "Soup.")
        second = _upload(db_session, workspace_id, "specials.txt", "Stew.")
    assert "replaced" not in first and first["document_id"] != everyones.id
    assert second["replaced"] is True and second["document_id"] == first["document_id"]


def test_a_visitors_upload_names_only_a_copy_it_can_list(db_session, seed_workspace, monkeypatch, tmp_path):
    import hashlib

    workspace_id = UUID(seed_workspace())
    _uploads_land_in(monkeypatch, tmp_path)
    text = "The margins for the quarter."
    margins = _document(db_session, workspace_id, "hq-margins.txt", teams=["hq"])
    margins.content_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
    db_session.flush()

    member = _upload(db_session, workspace_id, "member-copy.txt", text)
    assert member["status"] == "duplicate" and member["document_id"] == margins.id
    with _visitors_turn():
        reply = _upload(db_session, workspace_id, "copy.txt", text)
    assert reply["success"] is True and reply["status"] != "duplicate"
    assert reply["document_id"] != margins.id and "hq-margins" not in str(reply)


class _VectorStore:
    built: list = []

    def __init__(self, workspace_id, region=None):
        _VectorStore.built.append(workspace_id)

    def delete_documents(self, document_id):
        return 3


def test_a_delete_removes_the_documents_vectors_from_its_workspaces_store(db_session, seed_workspace, monkeypatch):
    from modules.search.vector_store.backends import s3_vectors_backend

    monkeypatch.setattr("config.config.S3_VECTORS_ENABLED", True)
    monkeypatch.setattr(s3_vectors_backend, "S3VectorsBackend", _VectorStore)
    _VectorStore.built = []
    workspace_id = UUID(seed_workspace())
    doc = _document(db_session, workspace_id, "menu.txt")

    reply = asyncio.run(delete_document(db_session, workspace_id, {"document_id": doc.id}))
    assert _VectorStore.built == [str(workspace_id)]
    assert "Vector embeddings deleted (3 removed)" in reply["cleanup"]


def test_a_failed_clean_up_step_says_a_fixed_sentence(db_session, seed_workspace, monkeypatch):
    from modules.search.vector_store.backends import s3_vectors_backend

    class _Refusing(_VectorStore):
        def delete_documents(self, document_id):
            raise RuntimeError("bucket example-bucket refused the call")

    storage = MagicMock()
    storage.delete_object.side_effect = RuntimeError("bucket example-bucket refused the call")
    monkeypatch.setattr("config.config.S3_VECTORS_ENABLED", True)
    monkeypatch.setattr(s3_vectors_backend, "S3VectorsBackend", _Refusing)
    monkeypatch.setattr("core.storage.get_s3_client", lambda: storage)
    workspace_id = UUID(seed_workspace())
    doc = _document(db_session, workspace_id, "menu.txt", file_path="s3://example-bucket/docs/menu.txt")

    reply = asyncio.run(delete_document(db_session, workspace_id, {"document_id": doc.id}))
    assert reply["cleanup"] == ["S3 cleanup failed", "Vector cleanup failed", "Database record deleted"]


def test_a_visitors_delete_reaches_only_what_its_list_reaches(db_session, seed_workspace, monkeypatch):
    from core.models import Document
    from modules.search.vector_store.backends import s3_vectors_backend

    monkeypatch.setattr(s3_vectors_backend, "S3VectorsBackend", _VectorStore)
    workspace_id = UUID(seed_workspace())
    margins = _document(db_session, workspace_id, "hq-margins.txt", teams=["hq"])

    def delete() -> dict:
        return asyncio.run(delete_document(db_session, workspace_id, {"document_id": margins.id}))

    with _visitors_turn():
        assert delete() == NOT_FOUND
    assert db_session.query(Document).filter(Document.id == margins.id).first() is not None
    assert delete()["success"] is True
    assert db_session.query(Document).filter(Document.id == margins.id).first() is None
