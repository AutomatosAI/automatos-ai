"""PRD-299 US-103 (documents): a server key holding documents:read reads its workspace's documents over MCP.

The rule is PRD-274's (services/document_key_access.py), the one GET /api/documents and POST
/api/documents/search hold a key to: only documents no team limits and no person keeps, in the key's own
workspace. Through POST /api/v1/mcp:

- platform_list_documents lists the shared documents, never one a team limits, one a person keeps or
  another workspace's;
- platform_read_document reads a shared document's text, and answers a limited, a personal or another
  workspace's document as one it cannot read, by id or by name;
- platform_search_documents quotes only a shared document's text;
- platform_grep_documents (PRD-299 wave 3) matches only a shared document's text, and never reads a limited,
  a personal or another workspace's document's passages, even when it is named by id;
- a search's past-work scope (the board's finished tickets) needs tasks:read as well;
- platform_list_templates, platform_get_template_schema and platform_get_brand_kit read the workspace's
  own templates and kit;
- platform_render_preview is not offered: it writes a picture into a ticket session's folder;
- a key without documents:read is listed none of these and is refused each;
- a widget turn keeps its own rule (its key's team lock), as before.

The patterns are tests/test_prd299_w1_key_reads_tasks.py (the route, real keys, real handlers) and
tests/test_afp_w1_document_keys.py (how such documents are seeded). Only the vector search is stood in for,
at RAGService.retrieve, where tests/test_f088_document_search_finds_what_is_stored.py stands in for it; the
step where every candidate of a real search meets (room_documents.keeps_a_rooms_documents) runs as it is.
"""
from __future__ import annotations

import asyncio
import uuid
from types import SimpleNamespace as NS

import pytest
from sqlalchemy import text

from core.security.server_key_scopes import SERVER_KEY_REFUSAL
from services.mcp_server.caller import UNKNOWN_TOOL
from tests.helpers_prd299 import (
    call_tool,
    drop_workspace,
    list_tools,
    make_workspace,
    mint_server_key,
    route_client,
    tool_json,
    tool_text,
)

DOCUMENTS = ("mcp:connect", "documents:read")
BOARD_ONLY = ("mcp:connect", "tasks:read")
SHARED_TEXT = "Harvest Club pricing: 21 a month, opening hours 8 to 4."
TEAM_TEXT = "Finance only: the Christmas box margin is 61 percent, opening hours aside."
PERSONAL_TEXT = "Priya's notes: the Harbour contract is not renewing, opening hours aside."
THEIR_TEXT = "Another workspace's price list, opening hours 9 to 5."
CARD_ANSWER = "Done card answer: the café terms are 30 days."
TEMPLATE_SAMPLE = "Harbour Lights sample client"
TAGLINE = "Roasted on the quay since 2019"
TABLES = ("tool_execution_logs", "board_tasks", "document_templates", "documents", "sdk_api_keys")
OFFERED_HERE = ("platform_get_brand_kit", "platform_get_template_schema", "platform_grep_documents",
                "platform_list_documents", "platform_list_templates", "platform_read_document",
                "platform_search_documents")
NOT_OFFERED_HERE = ("platform_render_preview",)


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    yield eng
    eng.dispose()


def _document(ws, filename, **columns):
    from core.models import Document

    return Document(workspace_id=uuid.UUID(ws), filename=filename, original_filename=filename,
                    status="completed", **columns)


def _seed_documents(new_session, ws, other):
    """A shared, a team-limited and a personal document in ``ws``, one in ``other``, each with one passage."""
    rows = {
        "shared": _document(ws, "pricing.md", team_access=[], is_shared=True),
        "team": _document(ws, "margins.md", team_access=["finance"], is_shared=True),
        "personal": _document(ws, "notes.md", team_access=[], is_shared=False),
        "theirs": _document(other, "their-pricing.md", team_access=[], is_shared=True),
    }
    s = new_session()
    try:
        s.add_all(rows.values())
        s.commit()
        ids = {name: row.id for name, row in rows.items()}
        for name, content in (("shared", SHARED_TEXT), ("team", TEAM_TEXT), ("personal", PERSONAL_TEXT),
                              ("theirs", THEIR_TEXT)):
            s.execute(text("INSERT INTO document_chunks (document_id, chunk_index, content) VALUES (:id, 0, :c)"),
                      {"id": ids[name], "c": content})
        s.commit()
    finally:
        s.close()
    return ids


def _seed_the_rest(new_session, ws):
    """A done card with its answer, a template and a brand kit in ``ws``; the template's id."""
    from core.models.core import DocumentTemplate

    s = new_session()
    try:
        s.execute(text(
            "INSERT INTO board_tasks (workspace_id, title, status, priority, result, workspace_seq, created_by_type, "
            "created_by_id) VALUES (CAST(:w AS uuid), 'Cafe payment terms', 'done', 'medium', :r, 3, 'api_key', "
            "'sdk:test')"), {"w": ws, "r": CARD_ANSWER})
        s.execute(text("UPDATE workspaces SET settings = CAST(:s AS jsonb) WHERE id = CAST(:w AS uuid)"),
                  {"w": ws, "s": '{"brand_kit": {"name": "Harbour Lights", "tagline": "%s"}}' % TAGLINE})
        template = DocumentTemplate(workspace_id=uuid.UUID(ws), name="Quote", format="pdf", category="invoice",
                                    description="The owner's quote", data_schema={},
                                    sample_data={"client": TEMPLATE_SAMPLE}, created_by="owner")
        s.add(template)
        s.commit()
        return str(template.id)
    finally:
        s.close()


def _drop(new_session, ws):
    s = new_session()
    s.execute(text("DELETE FROM document_chunks WHERE document_id IN "
                   "(SELECT id FROM documents WHERE workspace_id = CAST(:w AS uuid))"), {"w": ws})
    s.commit()
    s.close()
    drop_workspace(new_session, ws, TABLES)


@pytest.fixture
def library(new_session, monkeypatch):
    ws, other = make_workspace(new_session, "prd299-documents"), make_workspace(new_session, "prd299-documents-other")
    ids = _seed_documents(new_session, ws, other)
    template = _seed_the_rest(new_session, ws)
    key = mint_server_key(new_session, ws, DOCUMENTS)
    yield NS(ws=ws, other=other, ids=ids, template=template, key=key["key"], client=route_client(monkeypatch))
    _drop(new_session, ws)
    _drop(new_session, other)


def _call(library, name, arguments=None, key=None):
    reply = call_tool(library.client, key or library.key, name, arguments)
    assert reply["isError"] is False, tool_text(reply)
    return tool_json(reply)


def _run(library, name, params=None, key=None):
    return _call(library, "run_action", {"action": name, "params": params or {}}, key=key)


def test_a_key_lists_only_the_shared_documents_of_its_own_workspace(library):
    listed = _call(library, "platform_list_documents")
    assert [row["id"] for row in listed["documents"]] == [library.ids["shared"]] and listed["total"] == 1
    assert _run(library, "platform_list_documents", {"search": "notes"})["documents"] == []
    assert "their-pricing" not in str(listed) and "margins" not in str(listed)


def test_a_key_reads_a_shared_documents_text_and_never_a_limited_or_personal_one(library):
    read = _call(library, "platform_read_document", {"document_id": library.ids["shared"]})
    assert read["content"] == SHARED_TEXT and read["filename"] == "pricing.md"
    assert _run(library, "platform_read_document", {"filename": "pricing.md"})["content"] == SHARED_TEXT
    for name in ("team", "personal", "theirs"):
        refused = call_tool(library.client, library.key, "platform_read_document", {"document_id": library.ids[name]})
        assert refused["isError"] is True and "nothing was read" in tool_text(refused)
        for secret in (TEAM_TEXT, PERSONAL_TEXT, THEIR_TEXT):
            assert secret not in tool_text(refused)
    by_name = call_tool(library.client, library.key, "platform_read_document", {"filename": "notes.md"})
    assert by_name["isError"] is True and PERSONAL_TEXT not in tool_text(by_name)


def _vector_search(monkeypatch, library):
    """The vector store and the embedding stood in for: every passage of both workspaces comes back, and the
    candidates go through the step every real search's candidates meet at, as it is."""
    from modules.rag import service as rag_service
    from modules.rag.room_documents import keeps_a_rooms_documents

    async def as_found(self, candidates, expand_window=1, workspace_id=None):
        return candidates

    met = keeps_a_rooms_documents(as_found)
    passages = [(library.ids[name], f"{name}.md", content) for name, content in
                (("shared", SHARED_TEXT), ("team", TEAM_TEXT), ("personal", PERSONAL_TEXT), ("theirs", THEIR_TEXT))]
    searched = []

    async def retrieve(self, query, max_chunks=8, workspace_id=None, team=None, **kwargs):
        searched.append(workspace_id)
        hits = [{"document_id": doc_id, "source_file": name, "content": content, "chunk_index": 0,
                 "similarity": 0.9} for doc_id, name, content in passages]
        kept = await met(self, hits, 1, workspace_id=workspace_id)
        return NS(chunks=kept, sources_map=[], sources=[hit["source_file"] for hit in kept])

    monkeypatch.setattr(rag_service.RAGService, "__init__", lambda self, *a, **k: None)
    monkeypatch.setattr(rag_service.RAGService, "retrieve", retrieve)
    return searched


def test_a_keys_search_quotes_only_the_shared_documents(library, monkeypatch):
    searched = _vector_search(monkeypatch, library)
    found = _call(library, "platform_search_documents", {"query": "opening hours"})
    assert [row["document_id"] for row in found["results"]] == [library.ids["shared"]]
    assert found["results"][0]["content"] == SHARED_TEXT
    again = _run(library, "platform_search_documents", {"query": "opening hours"})
    assert [row["document_id"] for row in again["results"]] == [library.ids["shared"]]
    for secret in (TEAM_TEXT, PERSONAL_TEXT, THEIR_TEXT):
        assert secret not in str(found) and secret not in str(again)
    assert searched == [library.ws, library.ws]


def test_past_work_is_the_boards_and_needs_tasks_read(new_session, library):
    from services.past_work import PAST_WORK_NEEDS_THE_BOARD

    closed = call_tool(library.client, library.key, "platform_search_documents",
                       {"query": "cafe payment terms", "scope": "past_work"})
    assert closed["isError"] is True and tool_text(closed).startswith(PAST_WORK_NEEDS_THE_BOARD)
    assert CARD_ANSWER not in tool_text(closed)
    both = mint_server_key(new_session, library.ws, DOCUMENTS + ("tasks:read",))["key"]
    opened = _call(library, "platform_search_documents", {"query": "cafe payment terms", "scope": "past_work"},
                   key=both)
    assert [row["excerpt"] for row in opened["results"]] == [CARD_ANSWER]


def test_a_key_reads_the_workspaces_templates_and_brand_kit(library):
    listed = _call(library, "platform_list_templates")
    assert listed["count"] == 1 and listed["templates"][0].startswith("Quote | pdf | invoice")
    schema = _run(library, "platform_get_template_schema", {"template_id": library.template})
    assert schema["name"] == "Quote" and schema["sample_data"] == {"client": TEMPLATE_SAMPLE}
    kit = _call(library, "platform_get_brand_kit")["brand_kit"]
    assert (kit["name"], kit["tagline"]) == ("Harbour Lights", TAGLINE)


def test_a_keys_grep_matches_only_the_shared_documents(library):
    found = _call(library, "platform_grep_documents", {"pattern": "opening hours"})
    assert [(row["document_id"], row["filename"]) for row in found["matches"]] == [(library.ids["shared"], "pricing.md")]
    assert found["count"] == 1 and found["scanned_chunks"] == 1 and SHARED_TEXT in found["matches"][0]["snippet"]
    for name in ("team", "personal", "theirs"):
        named = _run(library, "platform_grep_documents", {"pattern": "opening hours", "document_id": library.ids[name]})
        assert (named["matches"], named["count"], named["scanned_chunks"]) == ([], 0, 0), name
    personal = _run(library, "platform_grep_documents", {"pattern": "Harbour contract"})
    assert personal["matches"] == [] and personal["count"] == 0
    for answer in (found, personal):
        for secret in (TEAM_TEXT, PERSONAL_TEXT, THEIR_TEXT):
            assert secret not in str(answer)


def test_drawing_a_preview_is_not_offered(library):
    listed = {tool["name"] for tool in list_tools(library.client, library.key, list_all=True)}
    assert set(OFFERED_HERE) <= listed and listed.isdisjoint(NOT_OFFERED_HERE)
    for name in NOT_OFFERED_HERE:
        params = {"template_id": library.template, "pattern": "opening hours"}
        by_name = call_tool(library.client, library.key, name, params)
        assert (by_name["isError"], tool_text(by_name)) == (True, UNKNOWN_TOOL), name
        via_run = call_tool(library.client, library.key, "run_action", {"action": name, "params": params})
        assert (via_run["isError"], tool_text(via_run)) == (True, SERVER_KEY_REFUSAL), name
        for secret in (SHARED_TEXT, TEAM_TEXT, PERSONAL_TEXT, THEIR_TEXT):
            assert secret not in tool_text(by_name) and secret not in tool_text(via_run)


def test_a_key_without_documents_read_is_listed_none_and_refused_each(new_session, library):
    board = mint_server_key(new_session, library.ws, BOARD_ONLY)["key"]
    listed = {tool["name"] for tool in list_tools(library.client, board, list_all=True)}
    assert listed.isdisjoint(OFFERED_HERE)
    for name in OFFERED_HERE:
        by_name = call_tool(library.client, board, name, {"document_id": library.ids["shared"], "query": "x"})
        assert (by_name["isError"], tool_text(by_name)) == (True, SERVER_KEY_REFUSAL), name
        via_run = call_tool(library.client, board, "run_action", {"action": name, "params": {}})
        assert (via_run["isError"], tool_text(via_run)) == (True, SERVER_KEY_REFUSAL), name


def test_a_widget_turn_keeps_its_keys_team_lock(new_session, library):
    """Stays as it was: a widget turn's documents are its key's team lock's, never narrowed as a server key's."""
    from core.security.surface import WIDGET, reads_only_the_shared, turn_surface
    from modules.tools.discovery.handlers_documents import list_documents

    s = new_session()
    try:
        with turn_surface(WIDGET, ("chat", "documents:read"), team="hr"):
            listed = asyncio.run(list_documents(s, uuid.UUID(library.ws), {}))
            narrowed = reads_only_the_shared()
    finally:
        s.close()
    ids = {row["id"] for row in listed["documents"]}
    assert library.ids["shared"] in ids and library.ids["team"] not in ids and narrowed is False
