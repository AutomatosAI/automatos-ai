"""PRD-299 US-103 (Deliverables): a server key holding deliverables:read reads its workspace's Deliverables.

No keyed REST route reads Deliverables, so the bar is a member's: GET /api/deliverables and
GET /api/deliverables/{id} (api/deliverables.py) list and read every Deliverable of the workspace, whoever
asks; no row of v_workspace_outputs is limited to a team or kept by a person. Through POST /api/v1/mcp:

- platform_list_deliverables lists the workspace's Deliverables, never another workspace's;
- platform_get_deliverable reads one with its text, never another workspace's, and hands a key no link to
  its file (a key reads the text itself);
- platform_get_task names a card's files only for a key holding deliverables:read as well as tasks:read;
- a key without deliverables:read is listed neither action and is refused both;
- a widget turn reads a Deliverable as before (a widget key is offered neither action).

Both actions of the category are offered, so no action of it answers as one left out.

The patterns are tests/test_prd299_w1_key_reads_tasks.py (the route, real keys, real handlers) and
tests/test_board_dispatch.py (how a card's Deliverable is seeded). Two things are stood in for:

- the workspace worker, which does not exist in CI, at services.deliverable_service.WorkspaceClient, where
  tests/test_prd251_video_deliverable.py stands in for it;
- the v_workspace_outputs view, which is migration-managed, so CI's create_all database has none: every
  connection the module's engine opens makes a TEMP view over the deliverables table (as
  tests/test_prd268w3_calibration_routes.py does), and the route's own sessions are opened on that engine,
  so each read of a call finds it. The view is gone with the engine; no other test sees it.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace as NS
from uuid import UUID

import pytest
from sqlalchemy import create_engine, event, text
from sqlalchemy.orm import sessionmaker

from core.security.server_key_scopes import SERVER_KEY_REFUSAL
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

DELIVERABLES = ("mcp:connect", "deliverables:read")
BOARD_ONLY = ("mcp:connect", "tasks:read")
BOARD_AND_FILES = ("mcp:connect", "tasks:read", "deliverables:read")
PRIVATE = "£42k"
OFFER_TEXT = f"Dear chef, the offer is {PRIVATE} a year."
FILE_PATH = "sessions/7/offer.md"
TABLES = ("tool_execution_logs", "deliverables", "board_tasks", "sdk_api_keys")
OFFERED_HERE = ("platform_get_deliverable", "platform_list_deliverables")
# The columns services/deliverable_service.py reads, from the one source these tests seed.
OUTPUTS_VIEW = """
CREATE OR REPLACE TEMP VIEW v_workspace_outputs AS
SELECT d.id, d.workspace_id, d.source_type, d.source_id, d.agent_id, d.agent_name, d.artifact_type, d.title,
       d.summary, d.storage_type, d.file_path, d.file_name, d.file_type, d.file_size_bytes, d.preview_url,
       d.preview_type, d.extra, d.status, d.deleted_at, d.created_at, d.updated_at
FROM deliverables d
"""


def _outputs_view_on(dbapi_connection, _record):
    """The TEMP view on each new connection, committed (a rollback would take it back)."""
    cursor = dbapi_connection.cursor()
    try:
        cursor.execute(OUTPUTS_VIEW)
    finally:
        cursor.close()
    dbapi_connection.commit()


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    event.listen(eng, "connect", _outputs_view_on)
    yield eng
    eng.dispose()


@pytest.fixture
def route_sessions(engine, monkeypatch):
    """The route's own sessions (the caller's and each call's), opened on the module's engine."""
    monkeypatch.setattr("core.database.database.SessionLocal",
                        sessionmaker(autocommit=False, autoflush=False, bind=engine))


def _seed(new_session, ws, title="Offer letter"):
    """A done card in ``ws`` and the Deliverable its session filed; ``(card id, deliverable id)``."""
    s = new_session()
    try:
        card = s.execute(text(
            "INSERT INTO board_tasks (workspace_id, title, status, priority, workspace_seq, created_by_type, "
            "created_by_id) VALUES (CAST(:w AS uuid), :t, 'done', 'high', 7, 'api_key', 'sdk:test') RETURNING id"),
            {"w": ws, "t": title}).scalar()
        made = s.execute(text(
            "INSERT INTO deliverables (workspace_id, source_type, source_id, artifact_type, title, summary, "
            "storage_type, file_path, file_name) VALUES (CAST(:w AS uuid), 'task', :card, 'document', :t, :summary, "
            "'workspace', :path, 'offer.md') RETURNING id"),
            {"w": ws, "card": str(card), "t": title, "summary": f"Offer at {PRIVATE}", "path": FILE_PATH}).scalar()
        s.commit()
        return card, str(made)
    finally:
        s.close()


@pytest.fixture
def worker(monkeypatch):
    """The workspace worker: each file read, and the workspace it was read for."""
    reads = []

    class _Worker:
        def __init__(self, workspace_id, *args, **kwargs):
            self.workspace_id = workspace_id

        async def read_file(self, path):
            reads.append((self.workspace_id, path))
            return {"success": True, "content": OFFER_TEXT}

    monkeypatch.setattr("services.deliverable_service.WorkspaceClient", _Worker)
    return reads


@pytest.fixture
def outputs(new_session, monkeypatch, worker, route_sessions):
    ws, other = make_workspace(new_session, "prd299-deliverables"), make_workspace(new_session, "prd299-deliv-other")
    card, made = _seed(new_session, ws)
    _, elsewhere = _seed(new_session, other, title="Elsewhere")
    key = mint_server_key(new_session, ws, DELIVERABLES)
    yield NS(ws=ws, card=card, made=made, elsewhere=elsewhere, key=key["key"], reads=worker,
             client=route_client(monkeypatch))
    drop_workspace(new_session, ws, TABLES)
    drop_workspace(new_session, other, TABLES)


def _call(outputs, name, arguments=None, key=None):
    reply = call_tool(outputs.client, key or outputs.key, name, arguments)
    assert reply["isError"] is False, tool_text(reply)
    return tool_json(reply)


def test_a_key_lists_its_workspaces_deliverables_only(outputs):
    listed = _call(outputs, "platform_list_deliverables")
    assert [row["id"] for row in listed["deliverables"]] == [outputs.made] and listed["total"] == 1
    row = listed["deliverables"][0]
    assert (row["title"], row["summary"], row["file_path"]) == ("Offer letter", f"Offer at {PRIVATE}", FILE_PATH)
    assert "preview_url" not in row and "Elsewhere" not in str(listed)
    again = _call(outputs, "run_action", {"action": "platform_list_deliverables", "params": {"search": "offer"}})
    assert [row["id"] for row in again["deliverables"]] == [outputs.made]


def test_a_key_reads_a_deliverables_text_and_no_link(outputs):
    read = _call(outputs, "platform_get_deliverable", {"deliverable_id": outputs.made, "include_content": True})
    shown = read["deliverable"]
    assert shown["content"] == OFFER_TEXT and shown["title"] == "Offer letter"
    assert "preview_url" not in shown and "content_url" not in shown and "/api/" not in str(read)
    assert outputs.reads == [(outputs.ws, FILE_PATH)]
    via_run = _call(outputs, "run_action", {"action": "platform_get_deliverable",
                                            "params": {"deliverable_id": outputs.made}})
    assert via_run["deliverable"]["summary"] == f"Offer at {PRIVATE}" and "content" not in via_run["deliverable"]


def test_a_deliverables_source_is_named_by_kind_and_a_cards_id_only_with_tasks_read(new_session, outputs):
    alone = _call(outputs, "platform_list_deliverables")["deliverables"][0]
    assert alone["source_type"] == "task" and "source_id" not in alone
    read = _call(outputs, "platform_get_deliverable", {"deliverable_id": outputs.made})["deliverable"]
    assert read["source_type"] == "task" and "source_id" not in read
    both = mint_server_key(new_session, outputs.ws, BOARD_AND_FILES)["key"]
    with_board = _call(outputs, "platform_list_deliverables", key=both)["deliverables"][0]
    assert str(with_board["source_id"]) == str(outputs.card)


def test_another_workspaces_deliverable_is_never_read(outputs):
    other = call_tool(outputs.client, outputs.key, "platform_get_deliverable",
                      {"deliverable_id": outputs.elsewhere, "include_content": True})
    assert other["isError"] is True and "Elsewhere" not in tool_text(other) and PRIVATE not in tool_text(other)
    assert outputs.reads == []


def test_a_cards_files_are_named_only_to_a_key_that_reads_deliverables(new_session, outputs):
    from modules.tools.discovery.card_files import FILES_KEY, FILES_NOTE_KEY, KEY_FILES_NOTE

    both = mint_server_key(new_session, outputs.ws, BOARD_AND_FILES)["key"]
    task = _call(outputs, "platform_get_task", {"task_id": "#0007"}, key=both)["task"]
    assert task[FILES_KEY] == [FILE_PATH] and task[FILES_NOTE_KEY] == KEY_FILES_NOTE
    board = mint_server_key(new_session, outputs.ws, BOARD_ONLY)["key"]
    without = _call(outputs, "platform_get_task", {"task_id": "#0007"}, key=board)["task"]
    assert FILES_KEY not in without and FILE_PATH not in str(without)


def test_a_key_without_deliverables_read_is_listed_neither_and_refused_both(new_session, outputs):
    board = mint_server_key(new_session, outputs.ws, BOARD_ONLY)["key"]
    listed = {tool["name"] for tool in list_tools(outputs.client, board, list_all=True)}
    assert listed.isdisjoint(OFFERED_HERE)
    for name in OFFERED_HERE:
        by_name = call_tool(outputs.client, board, name, {"deliverable_id": outputs.made})
        assert (by_name["isError"], tool_text(by_name)) == (True, SERVER_KEY_REFUSAL), name
        via_run = call_tool(outputs.client, board, "run_action",
                            {"action": name, "params": {"deliverable_id": outputs.made}})
        assert (via_run["isError"], tool_text(via_run)) == (True, SERVER_KEY_REFUSAL), name
    assert outputs.reads == []


def test_a_widget_turn_reads_a_deliverable_as_before(new_session, outputs):
    """Stays as it was: the handler on a widget turn keeps the row's link (a widget key is offered neither action)."""
    from core.security.surface import WIDGET, turn_surface
    from modules.tools.discovery.handlers_deliverables import get_deliverable

    s = new_session()
    try:
        with turn_surface(WIDGET, ("chat", "deliverables:read")):
            read = asyncio.run(get_deliverable(s, UUID(outputs.ws), {"deliverable_id": outputs.made}))
    finally:
        s.close()
    assert read["deliverable"]["preview_url"].endswith("offer.md")
