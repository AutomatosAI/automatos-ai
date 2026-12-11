"""platform_upload_document removes its file when the document's row is not kept.

The tool writes the text to ``UPLOAD_DIR`` before it inserts the row. When the insert
failed, the transaction was rolled back and the error's own text was answered, and the
file stayed on disk with no row naming it. Now the file is removed when no row names it,
and the answer is a fixed sentence. A file a row names is left where it is.
"""
from __future__ import annotations

import asyncio
from uuid import UUID

import pytest

WS = UUID("00000000-0000-0000-0000-0000000000b2")
DETAIL = "duplicate key value violates a constraint on example-host"
FAILED = {"success": False, "error": "The document could not be uploaded."}


class _Query:
    def __init__(self, found):
        self.found = found

    def filter(self, *args, **kwargs):
        return self

    def first(self):
        return self.found


class _Db:
    """No duplicate upload; the insert's commit fails. ``kept`` is what the after-rollback read finds."""

    def __init__(self, kept=None):
        self.queries, self.kept, self.added, self.rolled_back = 0, kept, [], False

    def query(self, *args, **kwargs):
        self.queries += 1
        return _Query(None if self.queries == 1 else self.kept)

    def add(self, row):
        self.added.append(row)

    def commit(self):
        raise RuntimeError(DETAIL)

    def rollback(self):
        self.rolled_back = True


@pytest.fixture
def uploads(monkeypatch, tmp_path):
    import api.documents as documents_api

    monkeypatch.setattr(documents_api, "UPLOAD_DIR", tmp_path)
    monkeypatch.setattr("services.document_versions.replaceable_document", lambda *a, **k: None)
    return tmp_path


def _upload(db):
    from modules.tools.discovery.handlers_documents import upload_document

    return asyncio.run(upload_document(db, WS, {"filename": "menu.md", "content": "# Spring menu"}))


def test_an_upload_whose_insert_fails_removes_its_file_and_says_so_plainly(uploads):
    db = _Db()

    answer = _upload(db)

    assert answer == FAILED and db.rolled_back and len(db.added) == 1
    assert list(uploads.iterdir()) == []


def test_a_file_a_document_row_names_is_left(uploads):
    answer = _upload(_Db(kept=(7,)))

    assert answer == FAILED
    assert [path.suffix for path in uploads.iterdir()] == [".md"]
