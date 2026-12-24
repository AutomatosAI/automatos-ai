"""Importing a workspace file over rows that are already there.

An import never writes a stored path from the file. On a row the workspace already has, that must not
cost the path it has: the second import of a file, or the first one into a workspace with a skill of the
same name, used to blank it, and the document, template, post or skill could no longer be opened.

A scheduled follow-up is for one person and answers in one chat: both are ids of the install it came from,
so an import gives it the person who imports, and the chat's id here.
"""
from __future__ import annotations

import io
import uuid
from types import SimpleNamespace

import pytest
from sqlalchemy import text

from config import config
from core.models import Skill
from core.models.core import Document
from services.workspace_move import storage
from services.workspace_move.export import write_workspace_file
from services.workspace_move.import_rows import ImportState, _prepare_row
from services.workspace_move.import_schema import ColMeta, TableMeta
from services.workspace_move.importer import import_workspace_file
from services.workspace_move.rules import CATEGORIES
from services.workspace_move.table_map import TABLE_RULES
from tests.helpers_prd273_workspace import seed_user

FIRST_VERSION = {"content_hash": "h1", "replaced_at": "2026-11-01T08:00:00+00:00", "file_path": "/elsewhere/v1.pdf"}
SECOND_VERSION = {"content_hash": "h2", "replaced_at": "2026-11-05T08:00:00+00:00", "file_path": "/uploads/v2.pdf"}


def _workspace(db, name: str, owner: int) -> uuid.UUID:
    ws = uuid.uuid4()
    db.execute(text("INSERT INTO workspaces (id, name, owner_id) VALUES (:id, :n, :o)"),
               {"id": str(ws), "n": name, "o": owner})
    return ws


@pytest.fixture
def moved(db_session, monkeypatch):
    """A file holding one document, template, post and skill, and the workspace it is imported into, which has
    a skill of the same name kept in a folder of its own."""
    monkeypatch.setattr(config, "QDRANT_URL", "")
    monkeypatch.setattr(storage, "configured", lambda: False)
    owner, importer = seed_user(db_session), seed_user(db_session)
    source, target = _workspace(db_session, "Source", owner), _workspace(db_session, "Target", importer)
    db_session.add_all([
        Document(filename="plan.pdf", file_path="/elsewhere/plan.pdf", workspace_id=source,
                 doc_metadata={"versions": [FIRST_VERSION]}),
        Skill(name="quote-cards", skill_type="prompt", workspace_id=source, filesystem_path="/elsewhere/quote-cards"),
        Skill(name="quote-cards", skill_type="prompt", workspace_id=target, filesystem_path="/skills/quote-cards"),
    ])
    db_session.flush()
    db_session.execute(text(
        "INSERT INTO document_templates (id, workspace_id, name, format, template_file_path, data_schema, created_at, "
        "updated_at) VALUES (:id, :ws, 'Brief', 'docx', '/elsewhere/brief.docx', '{}'::jsonb, now(), now())"),
        {"id": str(uuid.uuid4()), "ws": str(source)})
    db_session.execute(text(
        "INSERT INTO blog_posts (id, workspace_id, author_name, title, slug, content, status, file_path, created_at, "
        "updated_at) VALUES (:id, :ws, 'Author', 'Hello', 'hello', 'body', 'draft', '/elsewhere/hello.md', now(), now())"),
        {"id": str(uuid.uuid4()), "ws": str(source)})
    out = io.BytesIO()
    write_workspace_file(db_session, source, out, categories=CATEGORIES, exported_by=f"user:{owner}")

    def bring_in() -> None:
        outcome = import_workspace_file(db_session, target, io.BytesIO(out.getvalue()), importer_user_id=importer,
                                        use_savepoints=True, run_reindex=False)
        assert outcome.all_succeeded, outcome.categories

    return SimpleNamespace(db=db_session, target=str(target), bring_in=bring_in)


def _one(moved, statement: str):
    return moved.db.execute(text(statement), {"ws": moved.target}).one()


def test_a_first_import_leaves_a_skill_of_the_same_name_in_its_folder(moved):
    moved.bring_in()

    (path,) = _one(moved, "SELECT filesystem_path FROM skills WHERE workspace_id = :ws AND name = 'quote-cards'")
    assert path == "/skills/quote-cards"


def test_a_second_import_leaves_every_stored_path_as_it_is(moved):
    moved.bring_in()
    moved.db.execute(text("UPDATE documents SET file_path = '/uploads/plan.pdf', status = 'completed', chunk_count = 12 "
                          "WHERE workspace_id = :ws"), {"ws": moved.target})
    moved.db.execute(text("UPDATE document_templates SET template_file_path = '/uploads/brief.docx' "
                          "WHERE workspace_id = :ws"), {"ws": moved.target})
    moved.db.execute(text("UPDATE blog_posts SET file_path = '/uploads/hello.md' WHERE workspace_id = :ws"),
                     {"ws": moved.target})

    moved.bring_in()

    document = _one(moved, "SELECT file_path, status, chunk_count FROM documents WHERE workspace_id = :ws")
    assert tuple(document) == ("/uploads/plan.pdf", "completed", 12)
    assert _one(moved, "SELECT template_file_path FROM document_templates WHERE workspace_id = :ws")[0] == "/uploads/brief.docx"
    assert _one(moved, "SELECT file_path FROM blog_posts WHERE workspace_id = :ws")[0] == "/uploads/hello.md"


def test_a_second_import_keeps_the_documents_own_earlier_versions(moved):
    moved.bring_in()
    (document,) = moved.db.query(Document).filter(Document.workspace_id == uuid.UUID(moved.target)).all()
    imported = {key: value for key, value in FIRST_VERSION.items() if key != "file_path"}
    assert document.doc_metadata["versions"] == [imported], "a path from the file is never taken over"
    document.doc_metadata = {"versions": [{**imported, "file_path": "/uploads/v1.pdf"}, SECOND_VERSION]}
    moved.db.flush()

    moved.bring_in()

    moved.db.expire_all()
    assert document.doc_metadata["versions"] == [{**imported, "file_path": "/uploads/v1.pdf"}, SECOND_VERSION]


def _column(name: str, data_type: str) -> ColMeta:
    return ColMeta(name=name, data_type=data_type, udt_name=data_type, nullable=True, has_default=False)


def test_a_follow_up_is_for_the_importer_and_answers_in_the_chats_new_place():
    columns = {"id": "integer", "workspace_id": "uuid", "for_user_id": "integer", "origin_chat_id": "uuid"}
    meta = TableMeta(name="agent_scheduled_tasks", columns={n: _column(n, t) for n, t in columns.items()},
                     pk_cols=("id",), fks={}, unique_sets=())
    target, old_chat, new_chat, unknown_chat = (uuid.uuid4() for _ in range(4))
    state = ImportState(target_workspace_id=target, source_workspace_id=uuid.uuid4(), importer_user_id=7)
    state.record_id("chats", old_chat, new_chat)
    row = {"id": 1, "workspace_id": str(uuid.uuid4()), "for_user_id": 4021, "origin_chat_id": str(old_chat)}

    prepared, _, _ = _prepare_row(None, None, row, meta, TABLE_RULES[meta.name], state)
    assert (prepared["for_user_id"], prepared["origin_chat_id"]) == (7, new_chat)

    elsewhere = {**row, "for_user_id": None, "origin_chat_id": str(unknown_chat)}
    prepared, _, _ = _prepare_row(None, None, elsewhere, meta, TABLE_RULES[meta.name], state)
    assert (prepared["for_user_id"], prepared["origin_chat_id"]) == (None, None)
    assert state.dropped_references[-1]["column"] == "origin_chat_id"
