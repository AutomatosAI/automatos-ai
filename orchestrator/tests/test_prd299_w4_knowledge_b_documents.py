"""PRD-299 wave 4 (knowledge, documents): one document with what deleting it removes, and every document rebuilt.

Through POST /api/v1/mcp, with real keys:

- ``platform_list_documents`` with ``document_id`` lists that one document with its ``delete_impact``: the chunks,
  embeddings and uses ``GET /api/documents/{id}/delete-impact`` counts and the megabytes its file frees; a document
  a team limits, one a person keeps and another workspace's answer as none, with no impact; an id that is not a
  whole number is refused;
- ``platform_reprocess_all_documents`` waits for a person on a key's call and starts nothing; its card says how many
  documents will be rebuilt, counting only those the key reads and not being processed now (one a stopped worker
  left processing long ago counts); a key that reads none is refused with the route's own sentence and nobody is
  asked; a key holding documents:read alone is refused.

The handler, entered on a server key's turn as the granted run enters it, starts the rebuild of exactly the documents
the key reads, as the workspace's own. Off a key's turn it rebuilds every document of the workspace that is not being
processed, and an agent with a team its team's and those every team shares. The loop the route and the action share
rebuilds each document it is given, and goes on past one that fails; it claims each first, skipping one another
rebuild holds, putting back the status of one with no source and marking failed one whose rebuild fails.

Stood in for: the rebuild's start (``services.document_reprocess_all.start_reprocessing``) and, for the loop, the
stored sources' read, each document's claim and status write, and ``api.documents._reprocess_from_source`` (as
tests/test_documents_reprocess.py does).
"""
from __future__ import annotations

import asyncio
import json
import uuid
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace as NS
from uuid import UUID

import pytest
from sqlalchemy import text

from core.security.server_key_scopes import SERVER_KEY_REFUSAL
from modules.rag.ingestion.document_status import STUCK_AFTER
from modules.tools.discovery.document_reprocess_all_writes import NONE_TO_REPROCESS
from tests.helpers_prd299 import call_tool, drop_workspace, make_workspace, mint_server_key, route_client, tool_json, tool_text
from tests.helpers_prd299_w2_playbooks import no_redis

WRITER = ("mcp:connect", "documents:write")
READER = ("mcp:connect", "documents:read")
REPROCESS = "platform_reprocess_all_documents"
TABLES = ("approval_grants", "tool_execution_logs", "documents", "agents", "sdk_api_keys")
GRANTS = "SELECT count(*) FROM approval_grants WHERE workspace_id = CAST(:w AS uuid)"
REASON = "SELECT reason FROM approval_grants WHERE workspace_id = CAST(:w AS uuid)"
THREE_MB = 3 * 1024 * 1024


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    yield eng
    eng.dispose()


def _document(ws, filename, team_access=(), shared=True, status="completed"):
    from core.models import Document

    return Document(workspace_id=UUID(ws), filename=filename, original_filename=filename, file_type="markdown",
                    status=status, file_path=f"/srv/none/{filename}", file_size=THREE_MB, created_by="owner",
                    team_access=list(team_access), is_shared=shared, content_hash=uuid.uuid4().hex)


def _seed(new_session, ws, other, lonely):
    rows = {"pricing": _document(ws, "pricing.md"), "hours": _document(ws, "hours.md"),
            "busy": _document(ws, "busy.md", status="processing"),
            "finance": _document(ws, "margins.md", team_access=("finance",)),
            "sales": _document(ws, "pipeline.md", team_access=("sales",)),
            "personal": _document(ws, "notes.md", shared=False),
            "theirs": _document(other, "faq.md"),
            "lonely_team": _document(lonely, "only-team.md", team_access=("finance",))}
    s = new_session()
    try:
        s.add_all(rows.values())
        agent = s.execute(text(
            "INSERT INTO agents (name, agent_type, workspace_id, status, configuration, team) VALUES ('Controller', "
            "'custom', CAST(:w AS uuid), 'active', CAST('{}' AS json), 'finance') RETURNING id"), {"w": ws}).scalar()
        s.commit()
        return {**{name: row.id for name, row in rows.items()}, "agent": agent}
    finally:
        s.close()


@pytest.fixture
def library(new_session, monkeypatch):
    monkeypatch.setattr("modules.tools.execution.tool_grants._notify_approval_pending", lambda grant, ws: None)
    no_redis(monkeypatch)
    started = []

    def start(workspace_id, document_ids):
        from core.security.surface import keyed_turn, server_key_turn

        started.append((workspace_id, list(document_ids), server_key_turn(), keyed_turn()))
        return True

    monkeypatch.setattr("services.document_reprocess_all.start_reprocessing", start)
    ws, other, lonely = (make_workspace(new_session, name) for name in (
        "prd299-w4-docs", "prd299-w4-docs-other", "prd299-w4-docs-lonely"))
    ids = _seed(new_session, ws, other, lonely)
    writer, reader = mint_server_key(new_session, ws, WRITER), mint_server_key(new_session, ws, READER)
    yield NS(ws=ws, lonely=lonely, ids=ids, writer=writer["key"], reader=reader["key"],
             lonely_key=mint_server_key(new_session, lonely, WRITER)["key"], principal=f"sdk:{writer['id']}",
             started=started, client=route_client(monkeypatch), new_session=new_session)
    for workspace in (ws, other, lonely):
        drop_workspace(new_session, workspace, TABLES)


def _one(library, sql, ws=None):
    s = library.new_session()
    try:
        return s.execute(text(sql), {"w": ws or library.ws}).scalar()
    finally:
        s.close()


def _run(library, key, action, params):
    return call_tool(library.client, key, "run_action", {"action": action, "params": params})


def _listed(library, document_id):
    reply = _run(library, library.reader, "platform_list_documents", {"document_id": document_id})
    assert reply["isError"] is False, tool_text(reply)
    return tool_json(reply)


def test_one_document_is_listed_with_what_deleting_it_removes(library):
    answer = _listed(library, library.ids["pricing"])
    assert [doc["id"] for doc in answer["documents"]] == [library.ids["pricing"]]
    assert answer["delete_impact"] == {"vector_chunks": 0, "embeddings": 0, "references": 0, "storage_freed_mb": 3.0}


@pytest.mark.parametrize("which", ["finance", "personal", "theirs"])
def test_a_document_the_key_does_not_read_answers_as_none_with_no_impact(library, which):
    answer = _listed(library, library.ids[which])
    assert (answer["documents"], answer["total"], answer["delete_impact"]) == ([], 0, None)


def test_a_document_id_that_is_not_a_whole_number_is_refused(library):
    from modules.tools.discovery.handlers_documents import list_documents

    s = library.new_session()
    try:
        for said in ("pricing", True, 1.5):
            out = asyncio.run(list_documents(s, UUID(library.ws), {"document_id": said}))
            assert out == {"success": False, "error": "document_id must be a whole number"}, said
    finally:
        s.close()


def test_the_route_and_the_action_count_one_way(library):
    from api.documents import get_delete_impact

    s = library.new_session()
    try:
        said = get_delete_impact(library.ids["pricing"], NS(workspace_id=UUID(library.ws)), s)
    finally:
        s.close()
    assert said == {"vector_chunks": 0, "embeddings": 0, "references": 0, "workflows_affected": [],
                    "storage_freed": "3.00 MB", "dependencies": []}


def test_a_keys_reprocess_all_waits_for_a_person_and_its_card_counts_what_the_key_reads(library):
    reply = _run(library, library.writer, REPROCESS, {})
    assert reply["isError"] is False, tool_text(reply)
    answer = tool_json(reply)
    assert (answer["waiting_on_a_person"], answer["action"]) == (True, REPROCESS)
    assert _one(library, GRANTS) == 1 and library.started == []
    assert " on 2 documents rebuilt from their sources" in _one(library, REASON)


def test_a_key_that_reads_no_document_is_refused_and_nobody_is_asked(library):
    reply = _run(library, library.lonely_key, REPROCESS, {})
    assert (reply["isError"], tool_text(reply)) == (True, NONE_TO_REPROCESS)
    assert _one(library, GRANTS, library.lonely) == 0 and library.started == []


def test_a_key_holding_documents_read_alone_is_refused(library):
    reply = _run(library, library.reader, REPROCESS, {})
    assert (reply["isError"], tool_text(reply)) == (True, SERVER_KEY_REFUSAL)
    assert _one(library, GRANTS) == 0


def _handled(library, params, on_a_keys_turn):
    from contextlib import nullcontext

    from core.security.surface import SERVER_KEY, turn_surface
    from modules.tools.discovery.route_handlers_knowledge_b import HANDLERS

    turn = turn_surface(SERVER_KEY, WRITER, key=library.principal) if on_a_keys_turn else nullcontext()
    s = library.new_session()
    try:
        with turn:
            return asyncio.run(HANDLERS[REPROCESS](s, UUID(library.ws), params))
    finally:
        s.close()


def test_granted_it_rebuilds_exactly_what_the_key_reads_as_the_workspaces_own(library):
    out = _handled(library, {}, on_a_keys_turn=True)
    assert (out["success"], out["status"], out["documents"]) == (True, "started", 2)
    assert library.started == [(library.ws, sorted([library.ids["pricing"], library.ids["hours"]]), False, False)]


def test_off_a_keys_turn_every_document_not_being_processed_is_rebuilt(library):
    out = _handled(library, {}, on_a_keys_turn=False)
    expected = sorted(library.ids[name] for name in ("pricing", "hours", "finance", "sales", "personal"))
    assert out["documents"] == len(expected) and library.started[0][1] == expected


def _busy_since(library, began):
    """Note on the document being processed when that began, as its ingestion does."""
    s = library.new_session()
    try:
        s.execute(text("UPDATE documents SET doc_metadata = CAST(:notes AS json) WHERE id = :i"),
                  {"notes": json.dumps({"processing_since": began.isoformat()}), "i": library.ids["busy"]})
        s.commit()
    finally:
        s.close()


@pytest.mark.parametrize("ago, taken", [(STUCK_AFTER + timedelta(minutes=5), ["busy"]), (timedelta(minutes=5), [])])
def test_one_left_processing_long_ago_is_rebuilt_and_counted_and_one_begun_lately_is_not(library, ago, taken):
    _busy_since(library, datetime.now(timezone.utc) - ago)
    expected = sorted(library.ids[name] for name in ("pricing", "hours", *taken))

    assert _run(library, library.writer, REPROCESS, {})["isError"] is False
    assert f" on {len(expected)} documents rebuilt from their sources" in _one(library, REASON)
    out = _handled(library, {}, on_a_keys_turn=True)
    assert out["documents"] == len(expected) and library.started[0][1] == expected


def test_an_agent_with_a_team_rebuilds_its_teams_and_those_every_team_shares(library):
    _handled(library, {"_agent_id": library.ids["agent"]}, on_a_keys_turn=False)
    expected = sorted(library.ids[name] for name in ("pricing", "hours", "finance", "personal"))
    assert library.started[0][1] == expected


def test_the_shared_loop_rebuilds_each_document_and_goes_on_past_a_failure(monkeypatch):
    import services.document_reprocess_all as loop

    rebuilt = []

    async def rebuild(manager, doc_id, file_path, filename):
        rebuilt.append(doc_id)
        if doc_id == 2:
            raise RuntimeError("the store is away")
        return True

    monkeypatch.setattr(loop, "_sources", lambda ws, ids: [(ident, f"/srv/{ident}.md", f"{ident}.md") for ident in ids])
    monkeypatch.setattr(loop, "_claim", lambda ws, ident: (True, "completed"))
    monkeypatch.setattr(loop, "_set_status", lambda ws, ident, status: None)
    monkeypatch.setattr("api.documents.get_document_manager", lambda ws: object())
    monkeypatch.setattr("api.documents._reprocess_from_source", rebuild)
    asyncio.run(loop.reprocess_documents(str(uuid.uuid4()), [1, 2, 3]))
    assert rebuilt == [1, 2, 3]


def test_the_loop_skips_a_document_another_rebuild_holds_and_puts_back_or_fails_the_rest(monkeypatch):
    import services.document_reprocess_all as loop

    rebuilt, written = [], []
    claims = {1: (True, "completed"), 2: (False, "processing"), 3: (True, "completed"), 4: (True, "failed")}

    async def rebuild(manager, doc_id, file_path, filename):
        rebuilt.append(doc_id)
        if doc_id == 4:
            raise RuntimeError("the store is away")
        return doc_id == 1  # 3 has no source to rebuild from

    monkeypatch.setattr(loop, "_sources", lambda ws, ids: [(ident, f"/srv/{ident}.md", f"{ident}.md") for ident in ids])
    monkeypatch.setattr(loop, "_claim", lambda ws, ident: claims[ident])
    monkeypatch.setattr(loop, "_set_status", lambda ws, ident, status: written.append((ident, status)))
    monkeypatch.setattr("api.documents.get_document_manager", lambda ws: object())
    monkeypatch.setattr("api.documents._reprocess_from_source", rebuild)
    asyncio.run(loop.reprocess_documents(str(uuid.uuid4()), [1, 2, 3, 4]))
    assert rebuilt == [1, 3, 4] and written == [(3, "completed"), (4, loop.FAILED)]


def _status(library, document_id):
    s = library.new_session()
    try:
        return s.execute(text("SELECT status FROM documents WHERE id = :i"), {"i": document_id}).scalar()
    finally:
        s.close()


def test_the_loop_claims_a_document_of_its_workspace_once_and_never_one_being_processed(library):
    import services.document_reprocess_all as loop

    assert loop._claim(library.ws, library.ids["busy"]) == (False, "processing")
    assert loop._claim(library.ws, library.ids["theirs"]) == (False, None)
    assert loop._claim(library.ws, library.ids["pricing"]) == (True, "completed")
    assert _status(library, library.ids["pricing"]) == "processing"
    assert loop._claim(library.ws, library.ids["pricing"]) == (False, "processing")
    loop._set_status(library.ws, library.ids["pricing"], "completed")
    assert _status(library, library.ids["pricing"]) == "completed"


def test_the_loop_takes_a_document_a_stopped_worker_left_processing(library):
    import services.document_reprocess_all as loop

    s = library.new_session()
    s.execute(text("UPDATE documents SET doc_metadata = CAST(:notes AS json) WHERE id = :i"),
              {"notes": '{"processing_since": "2026-01-01T00:00:00+00:00"}', "i": library.ids["busy"]})
    s.commit()
    s.close()
    assert loop._claim(library.ws, library.ids["busy"]) == (True, "failed")
    assert loop._claim(library.ws, library.ids["busy"]) == (False, "processing")


def test_the_loop_reads_each_documents_source_in_its_workspace_by_id_and_never_anothers(library):
    import services.document_reprocess_all as loop

    asked = [library.ids["hours"], library.ids["pricing"], library.ids["theirs"]]
    read = loop._sources(library.ws, asked)
    assert read == sorted((library.ids[name], f"/srv/none/{filename}", filename)
                          for name, filename in (("pricing", "pricing.md"), ("hours", "hours.md")))
