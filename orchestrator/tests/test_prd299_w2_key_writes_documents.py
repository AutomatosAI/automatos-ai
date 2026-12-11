"""PRD-299 US-201 (documents): a server key holding documents:write changes its workspace's documents over MCP.

The documents a key changes are the ones it reads (wave 1, PRD-274's rule in services/document_key_access.py):
those no team limits and no person keeps, in its own workspace. Any other answers as one that does not exist
and is never changed. Through POST /api/v1/mcp:

- platform_upload_document takes the text in the call; the document names the key (``sdk:<key id>``) as its
  uploader and no user; its duplicate check answers only with a document the key reads; a name a document
  the key can't read already holds is refused; the same name as one it reads replaces that one, recorded as
  the key's; a team or an uploader the call sends is left unset;
- platform_reprocess_document rebuilds a document the key reads in place, and not one being processed now,
  even by a call that read it before another claimed it;
- the ingestion either starts is the workspace's own: the launcher runs with no mark;
- a file name longer than the documents table holds is refused before a file or a row is written; a failed
  upload or a delete's failed clean-up answers a key, like every other turn, a fixed sentence;
- platform_create_template and platform_update_template save as the key's, and refuse an image read from the
  workspace's files; another workspace's template is not found; a template a key changes keeps its maker's
  tag and gains one ``changed-by:`` tag naming the key, which no key can write itself;
- a key holding documents:read alone is refused each write.

platform_delete_document asks for confirmation, which a person gives (the approvals builder's flow). Its
handler is tested directly on a server key's turn: the row goes; a team's, a person's and another
workspace's document answer as not found and stay, and the confirmation names none of them.

Stood in for, at the narrowest seams the document tests use (tests/test_f087_same_name_upload_replaces.py,
tests/test_documents_reprocess.py): the upload folder (``api.documents.UPLOAD_DIR``), the ingestion manager
(``api.documents.get_document_manager``), the rebuild from a stored source
(``api.documents._reprocess_from_source``, the one launcher of a reprocess's work) and, for a reprocess, the
check that the source file is there (``handlers_documents._unreadable_source``: the documents here name a
file that was never written). CI has no vector store, object storage or workspace worker.
"""
from __future__ import annotations

import asyncio
import hashlib
import uuid
from types import SimpleNamespace as NS

import pytest
from sqlalchemy import text

from core.security.server_key_scopes import SERVER_KEY_REFUSAL
from tests.helpers_prd299 import call_tool, drop_workspace, make_workspace, mint_server_key, route_client, tool_json, tool_text

WRITER = ("mcp:connect", "documents:write")
READER = ("mcp:connect", "documents:read")
WRITES = ("platform_upload_document", "platform_reprocess_document", "platform_delete_document",
          "platform_create_template", "platform_update_template")
SHARED_TEXT = "Harvest Club pricing: 21 a month."
TEAM_TEXT = "Finance only: the Christmas box margin is 61 percent."
PERSONAL_TEXT = "Priya's notes: the Harbour contract is not renewing."
NEW_TEXT = "Opening hours: 8 to 4, Monday to Saturday."
TABLES = ("tool_execution_logs", "document_templates", "documents", "sdk_api_keys")
HEADING = {"type": "heading", "id": "h1", "level": 1, "content": [{"type": "text", "text": "Quote"}]}
BLOCKS = {"version": 1, "blocks": [HEADING]}
URL_IMAGE = {"type": "image", "id": "i1", "source": "url", "src": "https://example.com/logo.png"}
FILE_IMAGE = {"type": "image", "id": "i2", "source": "upload", "src": "logos/brand.png"}
# Declared as a web address, with a src the renderer would read from storage all the same.
FILE_AS_URL = {"type": "image", "id": "i3", "source": "url", "src": "logos/brand.png"}


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    yield eng
    eng.dispose()


def _hash(content):
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def _document(ws, filename, content, **columns):
    from core.models import Document

    return Document(workspace_id=uuid.UUID(ws), filename=filename, original_filename=filename, file_type="markdown",
                    status="completed", content_hash=_hash(content), file_path=f"/srv/none/{filename}",
                    created_by="owner", **columns)


def _template(ws, name, created_by="owner"):
    from core.models.core import DocumentTemplate

    return DocumentTemplate(workspace_id=uuid.UUID(ws), name=name, format="pdf", category="invoice",
                            data_schema={}, sample_data={}, blocks=BLOCKS, created_by=created_by)


def _seed(new_session, ws, other):
    rows = {
        "shared": _document(ws, "pricing.md", SHARED_TEXT, team_access=[], is_shared=True),
        "team": _document(ws, "margins.md", TEAM_TEXT, team_access=["finance"], is_shared=True),
        "personal": _document(ws, "notes.md", PERSONAL_TEXT, team_access=[], is_shared=False),
        "theirs": _document(other, "faq.md", SHARED_TEXT, team_access=[], is_shared=True),
        "quote": _template(ws, "Quote"),
        "their_quote": _template(other, "Quote"),
    }
    s = new_session()
    try:
        s.add_all(rows.values())
        s.commit()
        return {name: row.id for name, row in rows.items()}
    finally:
        s.close()


class _Ingestion:
    """The ingestion manager stood in for: what it was asked to do, and the turn each step ran on."""

    def __init__(self):
        self.made_on, self.processed, self.cleared = [], [], []

    async def _process_document(self, document_id, path, file_type, *args, **kwargs):
        self.processed.append((document_id, _observed()))

    def clear_chunks(self, document_id):
        self.cleared.append(document_id)


def _observed():
    from core.security.surface import keyed_turn, server_key_turn

    return server_key_turn(), keyed_turn()


@pytest.fixture
def stage(new_session, monkeypatch, tmp_path):
    import api.documents as documents

    ws, other = make_workspace(new_session, "prd299-docs-w"), make_workspace(new_session, "prd299-docs-w-other")
    ids = _seed(new_session, ws, other)
    writer, reader = mint_server_key(new_session, ws, WRITER), mint_server_key(new_session, ws, READER)
    ingestion = _Ingestion()

    def manager(workspace_id):
        ingestion.made_on.append(_observed())
        return ingestion

    monkeypatch.setattr(documents, "UPLOAD_DIR", tmp_path)
    monkeypatch.setattr(documents, "get_document_manager", manager)
    yield NS(ws=ws, other=other, ids=ids, key=writer["key"], principal=f"sdk:{writer['id']}", reader=reader["key"],
             client=route_client(monkeypatch), ingestion=ingestion)
    drop_workspace(new_session, ws, TABLES)
    drop_workspace(new_session, other, TABLES)


def _call(stage, name, arguments, key=None):
    reply = call_tool(stage.client, key or stage.key, name, arguments)
    assert reply["isError"] is False, tool_text(reply)
    return tool_json(reply)


def _refused(stage, name, arguments, key=None):
    reply = call_tool(stage.client, key or stage.key, name, arguments)
    assert reply["isError"] is True, tool_text(reply)
    return tool_text(reply)


DOCUMENT_ROW = text("SELECT id, workspace_id, filename, created_by, created_by_user_id, team_access, is_shared, "
                    "status, chunk_count, file_path, doc_metadata, content_hash FROM documents WHERE id = :id")
TEMPLATE_ROW = text("SELECT id, workspace_id, name, created_by, tags, blocks, template_content, thumbnail_url "
                    "FROM document_templates WHERE id = CAST(:id AS uuid)")


def _row(new_session, query, ident):
    s = new_session()
    try:
        found = s.execute(query, {"id": ident}).mappings().first()
        return dict(found) if found else None
    finally:
        s.close()


def _document_row(new_session, ident):
    return _row(new_session, DOCUMENT_ROW, ident)


COUNTS = {
    ("documents", "filename"): text("SELECT count(*) FROM documents WHERE filename = :said "
                                    "AND workspace_id = CAST(:w AS uuid)"),
    ("document_templates", "name"): text("SELECT count(*) FROM document_templates WHERE name = :said "
                                         "AND workspace_id = CAST(:w AS uuid)"),
}


def _count(new_session, table, column, said, ws):
    """How many rows of ``table`` in workspace ``ws`` hold ``said`` in ``column``."""
    s = new_session()
    try:
        return s.execute(COUNTS[(table, column)], {"said": said, "w": ws}).scalar()
    finally:
        s.close()


# ── upload ──────────────────────────────────────────────────────────────────

def test_a_key_uploads_a_document_recorded_as_its_own_and_left_unlimited(new_session, stage):
    # A team and a maker are no fields of the action: a call that sends them is refused whole.
    said = _refused(stage, "platform_upload_document", {
        "filename": "hours.md", "content": NEW_TEXT, "team_access": ["finance"], "created_by": "owner"})
    assert "team_access" in said and "created_by" in said and stage.ingestion.processed == []
    assert _count(new_session, "documents", "filename", "hours.md", stage.ws) == 0
    answer = _call(stage, "platform_upload_document", {"filename": "hours.md", "content": NEW_TEXT})
    row = _document_row(new_session, answer["document_id"])
    assert str(row["workspace_id"]) == stage.ws and row["filename"] == "hours.md"
    assert (row["created_by"], row["created_by_user_id"]) == (stage.principal, None)
    assert (row["team_access"], row["is_shared"]) == ([], True)
    assert row["content_hash"] == _hash(NEW_TEXT)  # the call's success is the route's answer (_call)


def test_the_ingestion_an_upload_starts_is_the_workspaces_own(new_session, stage):
    answer = _call(stage, "platform_upload_document", {"filename": "hours.md", "content": NEW_TEXT})
    assert stage.ingestion.made_on == [(True, True)]  # the call itself ran on the key's turn
    assert stage.ingestion.processed == [(answer["document_id"], (False, False))]


def test_a_keys_duplicate_is_answered_only_with_a_document_it_reads(new_session, stage):
    shared = _call(stage, "platform_upload_document", {"filename": "again.md", "content": SHARED_TEXT})
    assert (shared["status"], shared["document_id"]) == ("duplicate", stage.ids["shared"])
    kept = _call(stage, "platform_upload_document", {"filename": "copy.md", "content": PERSONAL_TEXT})
    assert kept.get("status") != "duplicate" and kept["document_id"] != stage.ids["personal"]
    assert "notes.md" not in str(kept)
    assert _document_row(new_session, kept["document_id"])["created_by"] == stage.principal


def test_a_name_a_document_the_key_cant_read_holds_is_refused_and_that_document_stays(new_session, stage):
    from services.document_key_access import UPLOAD_CLASH

    before = {name: _document_row(new_session, stage.ids[name]) for name in ("team", "personal")}
    for name in ("margins.md", "notes.md"):
        assert UPLOAD_CLASH in _refused(stage, "platform_upload_document", {"filename": name, "content": NEW_TEXT})
    assert {name: _document_row(new_session, stage.ids[name]) for name in ("team", "personal")} == before
    assert stage.ingestion.processed == []


def test_the_same_name_as_a_document_the_key_reads_replaces_it_as_the_keys(new_session, stage):
    answer = _call(stage, "platform_upload_document", {"filename": "pricing.md", "content": NEW_TEXT})
    assert (answer["replaced"], answer["document_id"], answer["version"]) == (True, stage.ids["shared"], 2)
    row = _document_row(new_session, stage.ids["shared"])
    assert row["content_hash"] == _hash(NEW_TEXT) and row["created_by"] == "owner"
    assert row["doc_metadata"]["versions"][0]["replaced_by"] == stage.principal
    assert stage.ingestion.cleared == [stage.ids["shared"]]
    assert stage.ingestion.processed == [(stage.ids["shared"], (False, False))]


def test_another_workspaces_document_of_the_same_name_is_not_changed(new_session, stage):
    before = _document_row(new_session, stage.ids["theirs"])
    answer = _call(stage, "platform_upload_document", {"filename": "faq.md", "content": NEW_TEXT})
    assert answer["document_id"] != stage.ids["theirs"] and "replaced" not in answer
    assert str(_document_row(new_session, answer["document_id"])["workspace_id"]) == stage.ws
    assert _document_row(new_session, stage.ids["theirs"]) == before


STORE_DETAIL = "insert into documents failed at db-7.internal"


def _documents_in(new_session, ws):
    s = new_session()
    try:
        return s.execute(text("SELECT count(*) FROM documents WHERE workspace_id = CAST(:w AS uuid)"),
                         {"w": ws}).scalar()
    finally:
        s.close()


def test_a_file_name_longer_than_the_table_holds_is_refused_before_anything_is_written(new_session, stage,
                                                                                     tmp_path):
    from modules.tools.discovery.document_key_writes import FILENAME_MAX, FILENAME_TOO_LONG

    name = "n" * (FILENAME_MAX + 42) + ".md"
    said = _refused(stage, "platform_upload_document", {"filename": name, "content": NEW_TEXT})
    assert FILENAME_TOO_LONG in said
    assert list(tmp_path.iterdir()) == [] and _documents_in(new_session, stage.ws) == 3
    assert stage.ingestion.processed == []


def test_a_failed_upload_answers_a_key_and_any_other_turn_a_fixed_sentence(new_session, stage, monkeypatch):
    import services.document_versions as versions
    from modules.tools.discovery.document_key_writes import UPLOAD_FAILED
    from modules.tools.discovery.handlers_documents import upload_document

    def fails(*args, **kwargs):
        raise RuntimeError(STORE_DETAIL)

    monkeypatch.setattr(versions, "replaceable_document", fails)
    said = _refused(stage, "platform_upload_document", {"filename": "hours.md", "content": NEW_TEXT})
    assert UPLOAD_FAILED in said and STORE_DETAIL not in said
    s = new_session()
    try:
        theirs = asyncio.run(upload_document(s, uuid.UUID(stage.ws), {"filename": "hours.md", "content": NEW_TEXT}))
    finally:
        s.close()
    assert theirs == {"success": False, "error": UPLOAD_FAILED}


# ── reprocess ───────────────────────────────────────────────────────────────

def _the_source_is_there(monkeypatch):
    """The check a reprocess makes of its stored source, answered as there: no file is written here."""
    from modules.tools.discovery import handlers_documents

    monkeypatch.setattr(handlers_documents, "_unreadable_source", lambda document: None)


def _stand_in_for_the_rebuild(monkeypatch, new_session):
    """The one launcher of a reprocess's work: records the turn it runs on, and writes what the pipeline
    writes to the row (its status and chunk count). The source file reads as there."""
    import api.documents as documents

    _the_source_is_there(monkeypatch)
    seen = []

    async def rebuild(manager, document_id, file_path, filename):
        seen.append((document_id, file_path, _observed()))
        s = new_session()
        s.execute(text("UPDATE documents SET status = 'completed', chunk_count = 3 WHERE id = :id"),
                  {"id": document_id})
        s.commit()
        s.close()
        return True

    monkeypatch.setattr(documents, "_reprocess_from_source", rebuild)
    return seen


def test_a_key_reprocesses_a_document_it_reads_in_place_as_the_workspaces_own(new_session, stage, monkeypatch):
    seen = _stand_in_for_the_rebuild(monkeypatch, new_session)
    answer = _call(stage, "platform_reprocess_document", {"document_id": stage.ids["shared"]})
    assert seen == [(stage.ids["shared"], "/srv/none/pricing.md", (False, False))]
    assert (answer["document_id"], answer["status"], answer["chunk_count"]) == (stage.ids["shared"], "completed", 3)
    row = _document_row(new_session, stage.ids["shared"])
    assert (row["status"], row["created_by"]) == ("completed", "owner")
    s = new_session()
    try:
        assert s.execute(text("SELECT count(*) FROM documents WHERE workspace_id = CAST(:w AS uuid)"),
                         {"w": stage.ws}).scalar() == 3  # no second document is made
    finally:
        s.close()


def test_a_key_cannot_reprocess_a_document_it_cannot_read(new_session, stage, monkeypatch):
    seen = _stand_in_for_the_rebuild(monkeypatch, new_session)
    for name in ("team", "personal", "theirs"):
        before = _document_row(new_session, stage.ids[name])
        said = _refused(stage, "platform_reprocess_document", {"document_id": stage.ids[name]})
        assert "Document not found" in said and _document_row(new_session, stage.ids[name]) == before
        assert TEAM_TEXT not in said and "notes.md" not in said and "margins.md" not in said
    assert seen == []


def test_a_document_being_processed_is_not_started_again(new_session, stage, monkeypatch):
    from modules.tools.discovery.document_key_writes import BEING_PROCESSED

    seen = _stand_in_for_the_rebuild(monkeypatch, new_session)
    s = new_session()
    s.execute(text("UPDATE documents SET status = 'processing' WHERE id = :id"), {"id": stage.ids["shared"]})
    s.commit()
    s.close()
    said = _refused(stage, "platform_reprocess_document", {"document_id": stage.ids["shared"]})
    assert BEING_PROCESSED.format(id=stage.ids["shared"]) in said and seen == []
    assert _document_row(new_session, stage.ids["shared"])["status"] == "processing"


def test_a_second_reprocess_that_read_the_document_before_the_first_claimed_it_starts_nothing(new_session, stage,
                                                                                           monkeypatch):
    """The claim is one conditional statement: a call whose session still holds the document as it was before
    another call claimed it is refused all the same, and the rebuild runs once."""
    import api.documents as documents
    from core.models import Document
    from core.security.surface import SERVER_KEY, turn_surface
    from modules.tools.discovery.document_key_writes import BEING_PROCESSED
    from modules.tools.discovery.handlers_documents import reprocess_document

    _the_source_is_there(monkeypatch)
    ident = stage.ids["shared"]
    late = new_session()
    late.query(Document).filter(Document.id == ident).one()  # read before the first call claims it
    seen, second = [], []

    async def rebuild(manager, document_id, file_path, filename):
        seen.append(document_id)
        with turn_surface(SERVER_KEY, WRITER, key="sdk:test"):
            second.append(await reprocess_document(late, uuid.UUID(stage.ws), {"document_id": ident}))
        return True

    monkeypatch.setattr(documents, "_reprocess_from_source", rebuild)
    try:
        _call(stage, "platform_reprocess_document", {"document_id": ident})
    finally:
        late.close()
    assert seen == [ident] and second == [{"success": False, "error": BEING_PROCESSED.format(id=ident)}]


# ── delete: the handler on a server key's turn; the route's scope ──────────

DELETE = "platform_delete_document"


def _on_the_keys_turn(new_session, call, *args):
    """``call(session, *args)`` on a server key's turn holding documents:write, on a session of its own."""
    from core.security.surface import SERVER_KEY, turn_surface

    s = new_session()
    try:
        with turn_surface(SERVER_KEY, WRITER, key="sdk:test"):
            return call(s, *args)
    finally:
        s.close()


def _delete(s, ws, ident):
    """The delete, then the commit the MCP route gives a key's write that succeeded (``runner._execute``): the
    handler itself only flushes."""
    from modules.tools.discovery.handlers_documents import delete_document

    answer = asyncio.run(delete_document(s, uuid.UUID(ws), {"document_id": ident}))
    if answer.get("success"):
        s.commit()
    return answer


def _targets(s, ws, ident):
    from modules.tools.execution.subject_targets import resolve_targets

    return resolve_targets(s, ws, {"document_id": ident}, DELETE)


def test_on_a_keys_turn_the_delete_removes_a_document_it_reads(new_session, stage):
    answer = _on_the_keys_turn(new_session, _delete, stage.ws, stage.ids["shared"])
    assert answer["success"] is True and answer["deleted_document"]["id"] == stage.ids["shared"]
    assert _document_row(new_session, stage.ids["shared"]) is None


def test_on_a_keys_turn_the_delete_finds_no_document_it_cannot_read(new_session, stage):
    for name in ("team", "personal", "theirs"):
        answer = _on_the_keys_turn(new_session, _delete, stage.ws, stage.ids[name])
        assert answer == {"success": False, "error": "Document not found"}
        assert _document_row(new_session, stage.ids[name]) is not None


def _cleanup_fails(monkeypatch, new_session, ident):
    """The document's source is in object storage, and the store and the search index each raise."""
    import core.storage
    from modules.search.vector_store.backends import s3_vectors_backend

    def fails(*args, **kwargs):
        raise RuntimeError(STORE_DETAIL)

    monkeypatch.setattr(core.storage, "get_s3_client", fails, raising=False)
    monkeypatch.setattr(s3_vectors_backend, "S3VectorsBackend", fails)
    s = new_session()
    s.execute(text("UPDATE documents SET file_path = 's3://docs/pricing.md' WHERE id = :id"), {"id": ident})
    s.commit()
    s.close()


def test_a_keys_delete_and_any_other_turns_name_no_failure_detail(new_session, stage, monkeypatch):
    from modules.tools.discovery.handlers_documents import S3_CLEANUP_FAILED, VECTOR_CLEANUP_FAILED

    for name in ("shared", "team"):
        _cleanup_fails(monkeypatch, new_session, stage.ids[name])
    answer = _on_the_keys_turn(new_session, _delete, stage.ws, stage.ids["shared"])
    assert answer["cleanup"] == [S3_CLEANUP_FAILED, VECTOR_CLEANUP_FAILED, "Database record deleted"]
    s = new_session()
    try:
        theirs = _delete(s, stage.ws, stage.ids["team"])
    finally:
        s.close()
    assert theirs["cleanup"] == [S3_CLEANUP_FAILED, VECTOR_CLEANUP_FAILED, "Database record deleted"]


def test_the_delete_asks_about_no_document_a_key_cannot_read(new_session, stage):
    from core.security.surface import WIDGET, turn_surface

    found, missing = _on_the_keys_turn(new_session, _targets, stage.ws, stage.ids["shared"])
    assert [t.name for t in found] == ["pricing.md"] and missing == []
    for name in ("team", "personal", "theirs"):
        found, missing = _on_the_keys_turn(new_session, _targets, stage.ws, stage.ids[name])
        assert found == [] and [t.ident for t in missing] == [stage.ids[name]]
    s = new_session()
    try:
        with turn_surface(WIDGET, ("chat",)):  # any other turn names it, as before
            found, _ = _targets(s, stage.ws, stage.ids["personal"])
    finally:
        s.close()
    assert [t.name for t in found] == ["notes.md"]


def test_a_key_without_documents_write_is_refused_every_write(new_session, stage):
    arguments = {"document_id": stage.ids["shared"], "template_id": str(stage.ids["quote"]), "filename": "x.md",
                 "content": NEW_TEXT, "name": "Key Quote", "format": "pdf", "blocks": BLOCKS}
    for name in WRITES:
        assert _refused(stage, name, arguments, key=stage.reader) == SERVER_KEY_REFUSAL, name
        via_run = _refused(stage, "run_action", {"action": name, "params": arguments}, key=stage.reader)
        assert via_run == SERVER_KEY_REFUSAL, name
    assert _document_row(new_session, stage.ids["shared"]) is not None
    assert stage.ingestion.processed == []


# ── templates ───────────────────────────────────────────────────────────────

def _template_row(new_session, ident):
    return _row(new_session, TEMPLATE_ROW, str(ident))


def test_a_key_makes_a_template_recorded_as_its_own(new_session, stage):
    made = {"name": "Key Quote", "format": "pdf", "blocks": {"version": 1, "blocks": [HEADING, URL_IMAGE]},
            "tags": ["sales", "made-by:auto"]}
    # A maker and raw content are no fields of the action: a call that sends them is refused whole.
    said = _refused(stage, "platform_create_template", {**made, "created_by": "owner", "template_content": "<p>x</p>"})
    assert "created_by" in said and "template_content" in said
    assert _count(new_session, "document_templates", "name", "Key Quote", stage.ws) == 0
    answer = _call(stage, "platform_create_template", made)
    row = _template_row(new_session, answer["template_id"])
    assert str(row["workspace_id"]) == stage.ws and row["created_by"] == stage.principal
    assert row["tags"] == ["sales", f"made-by:{stage.principal}"]
    assert (row["template_content"], row["thumbnail_url"]) == (None, None)


def test_a_keys_template_shows_no_image_read_from_the_workspaces_files(new_session, stage):
    from modules.tools.discovery.handlers_template_writes import KEY_READS_NO_FILE

    nested = {"type": "section", "id": "s1", "children": [FILE_IMAGE]}
    for blocks in ([HEADING, FILE_IMAGE], [HEADING, nested], [HEADING, FILE_AS_URL]):
        said = _refused(stage, "platform_create_template", {"name": "Key Letter", "format": "pdf", "blocks": blocks})
        assert KEY_READS_NO_FILE in said
    said = _refused(stage, "platform_update_template", {"template_id": str(stage.ids["quote"]),
                                                        "blocks": [HEADING, FILE_IMAGE]})
    assert KEY_READS_NO_FILE in said and _template_row(new_session, stage.ids["quote"])["blocks"] == BLOCKS
    s = new_session()
    try:
        assert s.execute(text("SELECT count(*) FROM document_templates WHERE name = 'Key Letter' "
                              "AND workspace_id = CAST(:w AS uuid)"), {"w": stage.ws}).scalar() == 0
    finally:
        s.close()


def test_a_key_changes_its_workspaces_template_and_never_another_workspaces(new_session, stage):
    quote = str(stage.ids["quote"])
    # A maker is no field of the action: a call that sends one is refused whole, and the template stays.
    said = _refused(stage, "platform_update_template", {"template_id": quote, "name": "Quote 2027",
                                                        "created_by": "sdk:other"})
    assert "created_by" in said and _template_row(new_session, stage.ids["quote"])["name"] == "Quote"
    changed = _call(stage, "platform_update_template", {"template_id": quote, "name": "Quote 2027"})
    assert changed["name"] == "Quote 2027"
    row = _template_row(new_session, stage.ids["quote"])
    assert (row["name"], row["created_by"]) == ("Quote 2027", "owner")  # the maker stays the template's own
    before = _template_row(new_session, stage.ids["their_quote"])
    said = _refused(stage, "platform_update_template", {"template_id": str(stage.ids["their_quote"]), "name": "Mine"})
    assert "No template" in said and _template_row(new_session, stage.ids["their_quote"]) == before


def test_a_template_a_key_changes_is_marked_changed_by_the_key_once_and_keeps_its_maker(new_session, stage):
    from modules.tools.discovery.handlers_template_writes import update_template

    quote, mark = str(stage.ids["quote"]), f"changed-by:{stage.principal}"
    s = new_session()
    s.execute(text("UPDATE document_templates SET tags = :t WHERE id = CAST(:id AS uuid)"),
              {"t": ["sales", "made-by:brand-designer"], "id": quote})
    s.commit()
    s.close()
    _call(stage, "platform_update_template", {"template_id": quote, "description": "Prices for 2027"})
    assert _template_row(new_session, quote)["tags"] == ["sales", "made-by:brand-designer", mark]
    _call(stage, "platform_update_template", {"template_id": quote, "tags": ["pricing", "changed-by:owner"]})
    assert _template_row(new_session, quote)["tags"] == ["pricing", "made-by:brand-designer", mark]
    s = new_session()
    try:  # any other turn's update changes the tags as before: no mark is added
        asyncio.run(update_template(s, uuid.UUID(stage.ws), {"template_id": quote, "description": "Agent's"}))
    finally:
        s.close()
    assert _template_row(new_session, quote)["tags"] == ["pricing", "made-by:brand-designer", mark]


def test_a_key_cannot_mark_its_new_template_as_changed_by_anyone(new_session, stage):
    made = _call(stage, "platform_create_template", {"name": "Key Price List", "format": "pdf", "blocks": BLOCKS,
                                                     "tags": ["prices", "changed-by:owner"]})
    assert _template_row(new_session, made["template_id"])["tags"] == ["prices", f"made-by:{stage.principal}"]


# ── a widget's turn, as before ──────────────────────────────────────────────

def test_a_widget_turns_upload_is_autos_in_its_team_and_its_ingestion_keeps_the_mark(new_session, stage):
    from core.security.surface import WIDGET, turn_surface
    from modules.tools.discovery.handlers_documents import upload_document

    s = new_session()
    try:
        with turn_surface(WIDGET, ("chat", "documents:write"), team="hr"):
            answer = asyncio.run(upload_document(s, uuid.UUID(stage.ws), {"filename": "specials.md",
                                                                          "content": NEW_TEXT}))
    finally:
        s.close()
    row = _document_row(new_session, answer["document_id"])
    assert (row["created_by"], row["team_access"]) == ("auto", ["hr"])
    assert stage.ingestion.processed == [(answer["document_id"], (False, True))]
