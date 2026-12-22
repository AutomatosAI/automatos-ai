"""PRD-299 wave 4 (knowledge, Deliverables): a server key deletes a Deliverable, adds it to the knowledge base and
takes it back out, and reads the Deliverables page's counts.

Through POST /api/v1/mcp, with real keys:

- each of the three writes waits for a person on a key's call: one approval, nothing changed, and the card names the
  Deliverable by its title and kind (a removal: each knowledge document that will go, by its file name);
- a call the rule refuses is answered in the handler's words and makes no approval: another workspace's Deliverable,
  a deleted one, no id; a key's delete of a blog post or an agent's report; an add of a file the knowledge base does
  not read; a removal of a Deliverable not in the knowledge base, or whose copy a team limits;
- a key without the scope is refused each write;
- ``platform_list_deliverables`` with ``with_counts`` answers the route's counts; a key without agents:read reads
  each agent's id and count and never its name.

The handlers, entered on a server key's turn as the granted run enters them: the delete leaves the Deliverable off
every list; the add files the document once, named as the key's; the removal deletes the copy and leaves the
Deliverable; the rule holds again on the run. Off a key's turn, an agent's call names the Deliverable on its card and
a call about one that is not there is refused before anybody is asked.

Stood in for: the v_workspace_outputs view (migration-managed: a TEMP view over ``deliverables`` on each connection
of the module's engine, as tests/test_prd299_w1_key_reads_deliverables.py makes it), the ingestion manager
(``api.documents.get_document_manager``) and the Deliverable file read (``services.deliverable_file``).
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace as NS
from uuid import UUID

import pytest
from sqlalchemy import create_engine, event, text
from sqlalchemy.orm import sessionmaker

from core.security.server_key_scopes import SERVER_KEY_REFUSAL
from modules.tools.discovery.deliverable_key_writes import (
    ADD,
    DELETE,
    NEEDS_AN_ID,
    NOT_AN_ID,
    NOT_FOUND,
    NOT_IN_KNOWLEDGE,
    NOT_THE_KEYS_KIND,
    REMOVE,
    refusal,
)
from services.owner_knowledge import DELIVERABLE_TAG, NOT_A_DOCUMENT, OWNER_TAG
from tests.helpers_prd299 import call_tool, drop_workspace, make_workspace, mint_server_key, route_client, tool_json, tool_text
from tests.helpers_prd299_w2_playbooks import no_redis

DELETER = ("mcp:connect", "deliverables:write")
FILER = ("mcp:connect", "documents:write")
READER = ("mcp:connect", "deliverables:read")
NAMING_READER = READER + ("agents:read",)
TABLES = ("approval_grants", "tool_execution_logs", "documents", "deliverables", "sdk_api_keys")
GRANTS = "SELECT count(*) FROM approval_grants WHERE workspace_id = CAST(:w AS uuid)"
REASON = "SELECT reason FROM approval_grants WHERE workspace_id = CAST(:w AS uuid)"
LIVE = "SELECT deleted_at IS NULL FROM deliverables WHERE id = CAST(:id AS uuid)"
COPIES = "SELECT count(*) FROM documents WHERE workspace_id = CAST(:w AS uuid)"
FILE_TEXT = b"Invoice 42: 3 Christmas boxes."
OUTPUTS_VIEW = """
CREATE OR REPLACE TEMP VIEW v_workspace_outputs AS
SELECT d.id, d.workspace_id, d.source_type, d.source_id, d.agent_id, d.agent_name, d.artifact_type, d.title,
       d.summary, d.storage_type, d.file_path, d.file_name, d.file_type, d.file_size_bytes, d.preview_url,
       d.preview_type, d.extra, d.status, d.deleted_at, d.created_at, d.updated_at
FROM deliverables d
"""


def _outputs_view_on(dbapi_connection, _record):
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


def _deliverable(s, ws, title, file_name, kind="document", deleted=False):
    return str(s.execute(text(
        "INSERT INTO deliverables (workspace_id, source_type, agent_id, agent_name, artifact_type, title, file_path, "
        "file_name, deleted_at) VALUES (CAST(:w AS uuid), 'document', 7, 'Recruiter', :k, :t, :p, :f, "
        "CASE WHEN :gone THEN NOW() END) RETURNING id"),
        {"w": ws, "k": kind, "t": title, "p": f"outputs/{file_name}", "f": file_name, "gone": deleted}).scalar())


def _copy(s, ws, deliverable_id, filename, team_access=()):
    from core.models import Document

    row = Document(workspace_id=UUID(ws), filename=filename, original_filename=filename, file_type="text",
                   status="completed", file_path=f"/srv/none/{filename}", created_by="owner",
                   tags=[DELIVERABLE_TAG.format(source_id=deliverable_id), OWNER_TAG],
                   team_access=list(team_access), is_shared=True)
    s.add(row)
    s.flush()
    return row.id


def _seed(new_session, ws, other):
    s = new_session()
    ids = {"invoice": _deliverable(s, ws, "Invoice", "invoice.pdf"),
           "logo": _deliverable(s, ws, "Logo", "logo.png", kind="image"),
           "report": _deliverable(s, ws, "Weekly report", "weekly.md", kind="report"),
           "gone": _deliverable(s, ws, "Old quote", "quote.pdf", deleted=True),
           "filed": _deliverable(s, ws, "Price list", "prices.txt"),
           "team_filed": _deliverable(s, ws, "Margins", "margins.txt"),
           "elsewhere": _deliverable(s, other, "Their invoice", "invoice.pdf")}
    ids["filed_copy"] = _copy(s, ws, ids["filed"], "price-list.txt")
    ids["team_copy"] = _copy(s, ws, ids["team_filed"], "margins.txt", team_access=("finance",))
    s.commit()
    s.close()
    return ids


class _Manager:
    """The ingestion manager standing in: a filed document's row, and each document deleted."""

    def __init__(self, new_session, ws):
        self.new_session, self.ws, self.filed, self.deleted = new_session, ws, [], []

    async def upload_document(self, file_path, filename, tags, created_by, description, source_type):
        with open(file_path, "rb") as fh:
            self.filed.append((filename, created_by, fh.read()))
        s = self.new_session()
        try:
            return _copy_as(s, self.ws, filename, tags, created_by)
        finally:
            s.close()

    def delete_document(self, document_id):
        self.deleted.append(document_id)
        s = self.new_session()
        s.execute(text("DELETE FROM documents WHERE id = :id"), {"id": document_id})
        s.commit()
        s.close()


def _copy_as(s, ws, filename, tags, created_by):
    from core.models import Document

    row = Document(workspace_id=UUID(ws), filename=filename, original_filename=filename, file_type="pdf",
                   status="processing", file_path=f"/srv/none/{filename}", created_by=created_by, tags=list(tags),
                   team_access=[], is_shared=True)
    s.add(row)
    s.commit()
    return row.id


@pytest.fixture
def desk(new_session, engine, monkeypatch):
    monkeypatch.setattr("core.database.database.SessionLocal",
                        sessionmaker(autocommit=False, autoflush=False, bind=engine))
    monkeypatch.setattr("modules.tools.execution.tool_grants._notify_approval_pending", lambda grant, ws: None)
    no_redis(monkeypatch)
    ws, other = make_workspace(new_session, "prd299-w4-deliv"), make_workspace(new_session, "prd299-w4-deliv-other")
    ids = _seed(new_session, ws, other)
    manager = _Manager(new_session, ws)
    monkeypatch.setattr("api.documents.get_document_manager", lambda workspace_id: manager)

    async def file_bytes(workspace_id, storage_type, file_path):
        return FILE_TEXT

    monkeypatch.setattr("services.deliverable_file.deliverable_bytes", file_bytes)
    deleter, filer = mint_server_key(new_session, ws, DELETER), mint_server_key(new_session, ws, FILER)
    yield NS(ws=ws, other=other, ids=ids, deleter=deleter["key"], filer=filer["key"],
             principal=f"sdk:{filer['id']}", manager=manager, client=route_client(monkeypatch),
             new_session=new_session)
    drop_workspace(new_session, ws, TABLES)
    drop_workspace(new_session, other, TABLES)


def _one(desk, sql, **binds):
    s = desk.new_session()
    try:
        return s.execute(text(sql), {"w": desk.ws, **binds}).scalar()
    finally:
        s.close()


def _key_for(desk, action):
    return desk.deleter if action == DELETE else desk.filer


def _run(desk, action, params, key=None):
    return call_tool(desk.client, key or _key_for(desk, action), "run_action", {"action": action, "params": params})


def _waits(desk, action, deliverable_id):
    copies = _one(desk, COPIES)
    reply = _run(desk, action, {"deliverable_id": deliverable_id})
    assert reply["isError"] is False, tool_text(reply)
    answer = tool_json(reply)
    assert (answer["waiting_on_a_person"], answer["action"]) == (True, action)
    assert _one(desk, GRANTS) == 1 and _one(desk, COPIES) == copies
    assert _one(desk, LIVE, id=deliverable_id) is True
    return _one(desk, REASON)


def _refused(desk, action, params):
    reply = _run(desk, action, params)
    assert reply["isError"] is True, tool_text(reply)
    assert _one(desk, GRANTS) == 0
    return tool_text(reply)


def _granted(desk, action, params, scopes=FILER):
    from core.security.surface import SERVER_KEY, turn_surface
    from modules.tools.discovery.route_handlers_knowledge_b import HANDLERS

    s = desk.new_session()
    try:
        with turn_surface(SERVER_KEY, scopes, key=desk.principal):
            return asyncio.run(HANDLERS[action](s, UUID(desk.ws), params))
    finally:
        s.close()


def test_a_keys_delete_waits_for_a_person_and_its_card_names_the_deliverable(desk):
    reason = _waits(desk, DELETE, desk.ids["invoice"])
    assert "'Invoice' (Deliverable, document)" in reason


def test_a_keys_add_waits_for_a_person_and_its_card_names_the_file_kind(desk):
    reason = _waits(desk, ADD, desk.ids["invoice"])
    assert "'Invoice' (Deliverable, pdf file, added to knowledge)" in reason
    assert desk.manager.filed == []


def test_a_keys_removal_waits_for_a_person_and_its_card_names_the_copy_that_goes(desk):
    reason = _waits(desk, REMOVE, desk.ids["filed"])
    assert f"'price-list.txt' (knowledge document #{desk.ids['filed_copy']})" in reason
    assert desk.manager.deleted == []


@pytest.mark.parametrize("action", [DELETE, ADD, REMOVE])
@pytest.mark.parametrize("which", ["elsewhere", "gone"])
def test_another_workspaces_or_a_deleted_deliverable_is_not_found_and_nobody_is_asked(desk, action, which):
    assert _refused(desk, action, {"deliverable_id": desk.ids[which]}) == NOT_FOUND


@pytest.mark.parametrize("action", [DELETE, ADD, REMOVE])
def test_a_call_naming_no_deliverable_is_refused_and_nobody_is_asked(desk, action):
    assert _refused(desk, action, {"deliverable_id": None}) == NEEDS_AN_ID


def test_an_id_that_is_not_a_uuid_names_no_deliverable(desk):
    s = desk.new_session()
    try:
        assert refusal(s, desk.ws, DELETE, {"deliverable_id": "invoice"}) == NOT_AN_ID.format(said="invoice")
    finally:
        s.close()


def test_a_key_deletes_no_report_and_no_blog_post_and_nobody_is_asked(desk):
    assert _refused(desk, DELETE, {"deliverable_id": desk.ids["report"]}) == NOT_THE_KEYS_KIND
    assert _one(desk, LIVE, id=desk.ids["report"]) is True


def test_a_file_the_knowledge_base_does_not_read_is_refused_and_nobody_is_asked(desk):
    assert _refused(desk, ADD, {"deliverable_id": desk.ids["logo"]}) == NOT_A_DOCUMENT


def test_a_removal_of_a_deliverable_not_in_knowledge_is_refused_and_nobody_is_asked(desk):
    assert _refused(desk, REMOVE, {"deliverable_id": desk.ids["invoice"]}) == NOT_IN_KNOWLEDGE


def test_a_copy_a_team_limits_answers_the_deliverable_as_not_found_and_stays(desk):
    assert _refused(desk, REMOVE, {"deliverable_id": desk.ids["team_filed"]}) == NOT_FOUND
    assert _granted(desk, REMOVE, {"deliverable_id": desk.ids["team_filed"]}) == {
        "success": False, "error": NOT_FOUND}
    assert desk.manager.deleted == [] and _one(desk, COPIES) == 2


def test_a_key_without_the_scope_is_refused_each_write(desk):
    reader = mint_server_key(desk.new_session, desk.ws, READER)["key"]
    for action in (DELETE, ADD, REMOVE):
        reply = _run(desk, action, {"deliverable_id": desk.ids["filed"]}, key=reader)
        assert (reply["isError"], tool_text(reply)) == (True, SERVER_KEY_REFUSAL), action
    deleter_only = _run(desk, ADD, {"deliverable_id": desk.ids["invoice"]}, key=desk.deleter)
    assert (deleter_only["isError"], tool_text(deleter_only)) == (True, SERVER_KEY_REFUSAL)
    assert _one(desk, GRANTS) == 0


def test_granted_the_delete_takes_the_deliverable_off_every_list(desk):
    out = _granted(desk, DELETE, {"deliverable_id": desk.ids["invoice"]}, scopes=DELETER)
    assert out == {"success": True, "deliverable_id": desk.ids["invoice"]}
    assert _one(desk, LIVE, id=desk.ids["invoice"]) is False
    assert _one(desk, LIVE, id=desk.ids["elsewhere"]) is True


def test_granted_the_rule_holds_again_on_the_run(desk):
    assert _granted(desk, DELETE, {"deliverable_id": desk.ids["report"]}, scopes=DELETER) == {
        "success": False, "error": NOT_THE_KEYS_KIND}
    assert _granted(desk, DELETE, {"deliverable_id": desk.ids["elsewhere"]}, scopes=DELETER) == {
        "success": False, "error": NOT_FOUND}
    assert _one(desk, LIVE, id=desk.ids["report"]) is True and _one(desk, LIVE, id=desk.ids["elsewhere"]) is True


def test_granted_the_add_files_the_document_once_as_the_keys(desk):
    first = _granted(desk, ADD, {"deliverable_id": desk.ids["invoice"]})
    assert first["success"] is True and first["already_added"] is False and first["deliverable_id"] == desk.ids[
        "invoice"]
    assert set(first) == {"success", "deliverable_id", "document_id", "already_added"}
    [(filename, by, data)] = desk.manager.filed
    assert (filename, by, data) == ("invoice.pdf", desk.principal, FILE_TEXT)
    again = _granted(desk, ADD, {"deliverable_id": desk.ids["invoice"]})
    assert (again["already_added"], again["document_id"]) == (True, first["document_id"])
    assert len(desk.manager.filed) == 1


def test_granted_the_removal_deletes_the_copy_and_the_deliverable_stays(desk):
    out = _granted(desk, REMOVE, {"deliverable_id": desk.ids["filed"]})
    assert out == {"success": True, "deliverable_id": desk.ids["filed"], "removed": 1}
    assert desk.manager.deleted == [desk.ids["filed_copy"]]
    assert _one(desk, LIVE, id=desk.ids["filed"]) is True


def test_an_agents_card_names_the_deliverable_and_a_missing_one_is_refused_before_anybody_is_asked(desk):
    from modules.tools.execution.subject_targets import missing_targets_error, named_subject, resolve_targets

    s = desk.new_session()
    try:
        found, missing = resolve_targets(s, UUID(desk.ws), {"deliverable_id": desk.ids["report"]}, DELETE)
        assert missing == [] and named_subject(found) == " on 'Weekly report' (Deliverable, report)"
        found, missing = resolve_targets(s, UUID(desk.ws), {"deliverable_id": desk.ids["elsewhere"]}, DELETE)
        assert found == [] and missing_targets_error(DELETE, missing)["error"] == NOT_FOUND
    finally:
        s.close()


def test_off_a_keys_turn_any_kind_is_deleted_and_the_add_names_its_uploader_as_before(desk, monkeypatch):
    from modules.tools.discovery.document_key_writes import AUTO_UPLOADER
    from modules.tools.discovery.route_handlers_knowledge_b import HANDLERS
    from services.deliverable_service import DeliverableService

    deleted = []
    monkeypatch.setattr(DeliverableService, "soft_delete",
                        lambda self, deliverable_id: deleted.append(deliverable_id) or {"success": True})
    s = desk.new_session()
    try:
        out = asyncio.run(HANDLERS[DELETE](s, UUID(desk.ws), {"deliverable_id": desk.ids["report"]}))
        added = asyncio.run(HANDLERS[ADD](s, UUID(desk.ws), {"deliverable_id": desk.ids["invoice"]}))
    finally:
        s.close()
    assert out == {"success": True} and deleted == [desk.ids["report"]]
    assert added["success"] is True and desk.manager.filed[0][1] == AUTO_UPLOADER


def _listed(desk, key):
    reply = call_tool(desk.client, key, "run_action",
                      {"action": "platform_list_deliverables", "params": {"with_counts": True}})
    assert reply["isError"] is False, tool_text(reply)
    return tool_json(reply)["counts"]


def test_the_counts_are_the_routes_and_name_no_agent_without_agents_read(desk):
    counts = _listed(desk, mint_server_key(desk.new_session, desk.ws, READER)["key"])
    assert counts["total"] == 5
    assert counts["by_type"] == {"document": 3, "image": 1, "report": 1}
    assert counts["by_agent"] == [{"agent_id": 7, "count": 5}]
    named = _listed(desk, mint_server_key(desk.new_session, desk.ws, NAMING_READER)["key"])
    assert named["by_agent"] == [{"agent_id": 7, "agent_name": "Recruiter", "count": 5}]


def test_without_with_counts_the_listing_is_as_it_was(desk):
    key = mint_server_key(desk.new_session, desk.ws, READER)["key"]
    reply = call_tool(desk.client, key, "run_action", {"action": "platform_list_deliverables", "params": {}})
    assert reply["isError"] is False and "counts" not in tool_json(reply)
