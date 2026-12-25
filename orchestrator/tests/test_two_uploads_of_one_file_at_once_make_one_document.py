"""The same file sent twice at once (a double click) is stored once.

The upload saves the file in a thread, so other requests are served meanwhile. Whether the workspace
holds the file already is asked after that, with nothing awaited before the document's row is
committed: the second upload finds the first's document, and its own copy of the file is removed.
"""
from __future__ import annotations

import asyncio
import threading
from types import SimpleNamespace as NS
from uuid import uuid4

import api.documents as documents
from services import document_versions

BOTH_SAVED_WITHIN_SECONDS = 10


class _Library:
    """The documents table, as both requests' sessions see it: a row is there once it is committed."""

    def __init__(self):
        self.rows, self.added = [], []

    def query(self, *_args):
        return self

    filter = query

    def first(self):
        return self.rows[0] if self.rows else None

    def add(self, row):
        row.id = 41 + len(self.rows)
        self.added.append(row)

    def commit(self):
        self.rows, self.added = [*self.rows, *self.added], []

    def refresh(self, row):
        row.status = "completed"


class _Upload:
    filename = "prices.md"

    async def read(self):
        return b"The price list for every shop."

    async def seek(self, _position):
        pass


class _Manager:
    async def _process_document(self, *_args):
        await asyncio.sleep(0)


def test_the_second_is_answered_with_the_firsts_document(monkeypatch, tmp_path):
    save, both_saved = documents.stored_upload, threading.Barrier(2, timeout=BOTH_SAVED_WITHIN_SECONDS)

    def saved_together(*args):
        upload = save(*args)
        both_saved.wait()  # neither request goes on before both files are written
        return upload

    monkeypatch.setattr(documents, "UPLOAD_DIR", tmp_path)
    monkeypatch.setattr(documents, "stored_upload", saved_together)
    monkeypatch.setattr(documents, "get_document_manager", lambda _ws: _Manager())
    monkeypatch.setattr(document_versions, "replaceable_document", lambda *_args: None)
    library, ctx = _Library(), NS(workspace_id=uuid4(), user=NS(clerk_user_id="user_2"))

    async def twice():
        return await asyncio.gather(*(
            documents.handle_request(ctx=ctx, file=_Upload(), description=None, tags=None, team_access=None, db=library)
            for _ in range(2)))

    answers = asyncio.run(twice())
    assert sorted(answer.status for answer in answers) == ["completed", "duplicate"]
    assert {answer.document_id for answer in answers} == {41} and len(library.rows) == 1
    assert [str(path) for path in tmp_path.iterdir()] == [library.rows[0].file_path]
