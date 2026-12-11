"""PRD-299 wave 4 (knowledge, generate): a document made from a template and filed as a Deliverable.

Through POST /api/v1/mcp, with real keys:

- a key's PDF runs on the call: the answer gives the Deliverable's id, the file's name, format and size and the
  template's id and name, and never a link (``download_url``, ``app_url``, ``share_url``); the Deliverable records
  the key as its maker (``extra.made_by``) and no agent;
- a key's social image waits for a person (it spends render seconds): one approval, nothing made, and the card names
  the document, its format and its template;
- a call the rule refuses makes nothing and nobody is asked: another workspace's template, a social format with no
  template; the rule's other sentences (title, format, data, tags) are read from the rule itself;
- a failure the platform did not word reads to a key as one fixed sentence; one it worded (a template not found)
  reads as it is;
- a key holding documents:read alone is refused.

Off a key's turn the handler answers with the links, attributes the Deliverable to the calling agent and records no
key. The route, the ``generate_document`` agent tool and the action make and register through one function
(``modules.documents.generate_registered.generate_and_register``): the route's Deliverable records the template the
render used, the agent tool's the one it asked for.

Stood in for: the rendering service (``modules.documents.generation_service.DocumentGenerationService``), which
renders through the template engines and the media-render service, neither of which runs in CI.
"""
from __future__ import annotations

import asyncio
import uuid
from types import SimpleNamespace as NS
from uuid import UUID

import pytest
from sqlalchemy import text

from core.security.server_key_scopes import SERVER_KEY_REFUSAL
from modules.tools.discovery.document_generate_key_view import (
    DATA_CHARS,
    DATA_REFUSED,
    DATA_TOO_LARGE,
    FORMAT_REFUSED,
    KEY_NOT_MADE,
    SOCIAL_NEEDS_TEMPLATE,
    TEMPLATE_ID_REFUSED,
    TITLE_REFUSED,
    call_refusal,
)
from tests.helpers_prd299 import call_tool, drop_workspace, make_workspace, mint_server_key, route_client, tool_json, tool_text
from tests.helpers_prd299_w2_playbooks import no_redis

WRITER = ("mcp:connect", "documents:write")
READER = ("mcp:connect", "documents:read")
GENERATE = "platform_generate_document"
TABLES = ("approval_grants", "tool_execution_logs", "deliverables", "document_templates", "sdk_api_keys")
GRANTS = "SELECT count(*) FROM approval_grants WHERE workspace_id = CAST(:w AS uuid)"
REASON = "SELECT reason FROM approval_grants WHERE workspace_id = CAST(:w AS uuid)"
MADE = "SELECT count(*) FROM deliverables WHERE workspace_id = CAST(:w AS uuid)"
EXTRA = "SELECT extra, agent_id, source_type FROM deliverables WHERE id = CAST(:id AS uuid)"
LINKS = ("download_url", "app_url", "share_url")
INVOICE = {"customer": "Harbour Café", "total": "42.00"}


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    yield eng
    eng.dispose()


class _Service:
    """The rendering service standing in: each render asked for, each registration, and a row per Deliverable."""

    renders, registrations, fails_with = [], [], None

    def __init__(self, db, workspace_id):
        self.db, self.workspace_id = db, workspace_id

    async def generate(self, **asked):
        if _Service.fails_with is not None:
            raise _Service.fails_with
        _Service.renders.append(asked)
        return NS(download_url="/api/documents/download/invoice.pdf", filename="invoice.pdf", format=asked["format"],
                  size=4096, template_id="11111111-1111-1111-1111-111111111111", template_name="Invoice",
                  content="# Invoice", unused_keys=[], unpriced_keys=[])

    def register_as_deliverable(self, result, **filed):
        _Service.registrations.append(filed)
        made = self.db.execute(text(
            "INSERT INTO deliverables (workspace_id, source_type, agent_id, agent_name, artifact_type, title, "
            "file_path, file_name) VALUES (CAST(:w AS uuid), :s, :a, :n, 'document', :t, :p, :f) RETURNING id"),
            {"w": str(self.workspace_id), "s": filed["source_type"], "a": filed["agent_id"], "n": filed["agent_name"],
             "t": filed["title"], "p": f"documents/{uuid.uuid4()}.pdf", "f": result.filename}).scalar()
        self.db.commit()
        return {"deliverable_id": str(made)}

    def share_link(self, result):
        return "https://share.example/abc"


def _template(ws, name, fmt):
    from core.models.core import DocumentTemplate

    return DocumentTemplate(id=uuid.uuid4(), workspace_id=UUID(ws), name=name, format=fmt, category="general",
                            data_schema={}, sample_data={}, blocks={"version": 1, "blocks": []}, created_by="owner")


@pytest.fixture
def press(new_session, monkeypatch):
    monkeypatch.setattr("modules.tools.execution.tool_grants._notify_approval_pending", lambda grant, ws: None)
    monkeypatch.setattr("modules.documents.generation_service.DocumentGenerationService", _Service)
    monkeypatch.setattr("modules.documents.generation_service.deliverables_app_url", lambda: "/deliverables")
    monkeypatch.setattr(_Service, "renders", [])
    monkeypatch.setattr(_Service, "registrations", [])
    monkeypatch.setattr(_Service, "fails_with", None)
    no_redis(monkeypatch)
    ws, other = make_workspace(new_session, "prd299-w4-gen"), make_workspace(new_session, "prd299-w4-gen-other")
    rows = {"invoice": _template(ws, "Invoice", "pdf"), "launch": _template(ws, "Launch", "social_image"),
            "theirs": _template(other, "Their invoice", "pdf")}
    s = new_session()
    s.add_all(rows.values())
    s.commit()
    ids = {name: str(row.id) for name, row in rows.items()}
    s.close()
    writer, reader = mint_server_key(new_session, ws, WRITER), mint_server_key(new_session, ws, READER)
    yield NS(ws=ws, ids=ids, writer=writer["key"], reader=reader["key"], principal=f"sdk:{writer['id']}",
             client=route_client(monkeypatch), new_session=new_session)
    drop_workspace(new_session, ws, TABLES)
    drop_workspace(new_session, other, TABLES)


def _one(press, sql, **binds):
    s = press.new_session()
    try:
        return s.execute(text(sql), {"w": press.ws, **binds}).first()
    finally:
        s.close()


def _run(press, params, key=None):
    return call_tool(press.client, key or press.writer, "run_action", {"action": GENERATE, "params": params})


def _call(press, **over):
    return {"title": "Invoice 42", "format": "pdf", "data": INVOICE, "template_id": press.ids["invoice"], **over}


def test_a_keys_pdf_is_made_on_the_call_with_no_links_and_recorded_as_the_keys(press):
    reply = _run(press, _call(press))
    assert reply["isError"] is False, tool_text(reply)
    answer = tool_json(reply)
    assert (answer["filename"], answer["format"], answer["size_kb"], answer["template_name"]) == (
        "invoice.pdf", "pdf", 4, "Invoice")
    assert not set(LINKS) & set(answer)
    extra, agent_id, source_type = _one(press, EXTRA, id=answer["deliverable_id"])
    assert (extra["made_by"], agent_id, source_type) == (press.principal, None, "document")
    [asked] = _Service.renders
    assert "user_id" not in asked and asked["data"] == INVOICE
    assert _one(press, GRANTS)[0] == 0


def test_a_keys_social_image_waits_for_a_person_and_its_card_names_it(press):
    reply = _run(press, _call(press, title="Launch post", format="social_image", template_id=press.ids["launch"]))
    assert reply["isError"] is False, tool_text(reply)
    answer = tool_json(reply)
    assert (answer["waiting_on_a_person"], answer["action"]) == (True, GENERATE)
    assert _one(press, GRANTS)[0] == 1 and _Service.renders == [] and _one(press, MADE)[0] == 0
    assert "'Launch post' (a social_image document, from the template 'Launch')" in _one(press, REASON)[0]


def _refused(press, params):
    reply = _run(press, params)
    assert reply["isError"] is True, tool_text(reply)
    assert _one(press, GRANTS)[0] == 0 and _Service.renders == [] and _one(press, MADE)[0] == 0
    return tool_text(reply)


def test_another_workspaces_template_is_refused_and_nothing_is_made_or_asked(press):
    theirs = press.ids["theirs"]
    assert _refused(press, _call(press, template_id=theirs)) == TEMPLATE_ID_REFUSED.format(said=theirs)


def test_a_social_format_with_no_template_is_refused_and_nothing_is_made_or_asked(press):
    said = _refused(press, _call(press, format="social_video", template_id=None))
    assert said == SOCIAL_NEEDS_TEMPLATE.format(fmt="social_video")


@pytest.mark.parametrize(("over", "said"), [
    ({"title": "   "}, TITLE_REFUSED),
    ({"title": "x" * 256}, TITLE_REFUSED),
    ({"format": "png"}, FORMAT_REFUSED),
    ({"data": "the invoice"}, DATA_REFUSED),
    ({"data": {"notes": "x" * DATA_CHARS}}, DATA_TOO_LARGE),
], ids=["blank-title", "long-title", "unknown-format", "data-not-an-object", "data-too-large"])
def test_the_rule_words_each_field_it_refuses(press, over, said):
    s = press.new_session()
    try:
        assert call_refusal(s, press.ws, _call(press, **over)) == said
        tags = call_refusal(s, press.ws, _call(press, tags=[f"tag-{n}" for n in range(30)]))
        assert tags is not None and tags.endswith("Nothing was made.")
        assert call_refusal(s, press.ws, _call(press)) is None
    finally:
        s.close()


def test_a_failure_the_platform_did_not_word_reads_to_a_key_as_one_sentence(press, monkeypatch):
    monkeypatch.setattr(_Service, "fails_with", RuntimeError("renderer at /srv/render exited 137"))
    reply = _run(press, _call(press))
    assert (reply["isError"], tool_text(reply)) == (True, KEY_NOT_MADE)


def test_a_filed_document_whose_maker_cannot_be_recorded_reads_as_made_and_the_session_is_rolled_back(
        press, monkeypatch, caplog):
    from core.security.surface import SERVER_KEY, turn_surface
    from modules.tools.discovery.handlers_document_generate import MAKER_NOT_RECORDED, generate_document

    def fails(db, workspace_id, deliverable_id):
        db.execute(text("SELECT CAST('not a number' AS integer)"))

    monkeypatch.setattr("modules.tools.discovery.document_generate_key_view.recorded_as_the_keys", fails)
    s = press.new_session()
    try:
        with turn_surface(SERVER_KEY, WRITER, key=press.principal):
            out = asyncio.run(generate_document(s, UUID(press.ws), _call(press)))
        assert s.execute(text("SELECT 1")).scalar() == 1
    finally:
        s.close()
    assert (out["success"], out["note"], out["filename"]) == (True, MAKER_NOT_RECORDED, "invoice.pdf")
    assert out["deliverable_id"] and not set(LINKS) & set(out)
    assert _one(press, MADE)[0] == 1
    extra, _, _ = _one(press, EXTRA, id=out["deliverable_id"])
    assert "made_by" not in (extra or {})
    assert "its maker could not be recorded" in caplog.text


def test_a_failure_the_platform_worded_reads_as_it_is(press, monkeypatch):
    from modules.documents.template_lookup import TemplateNotFound

    monkeypatch.setattr(_Service, "fails_with", TemplateNotFound("No template named 'Invoice' in this workspace."))
    reply = _run(press, _call(press))
    assert (reply["isError"], tool_text(reply)) == (True, "No template named 'Invoice' in this workspace.")


def test_a_key_holding_documents_read_alone_is_refused(press):
    reply = _run(press, _call(press), key=press.reader)
    assert (reply["isError"], tool_text(reply)) == (True, SERVER_KEY_REFUSAL)
    assert _Service.renders == []


def test_off_a_keys_turn_the_answer_has_its_links_and_the_agent_and_no_key(press):
    from modules.tools.discovery.route_handlers_knowledge_b import HANDLERS

    s = press.new_session()
    try:
        out = asyncio.run(HANDLERS[GENERATE](s, UUID(press.ws), {**_call(press), "_agent_id": 12,
                                                                  "_agent_name": "Bookkeeper"}))
    finally:
        s.close()
    assert out["success"] is True
    assert (out["download_url"], out["app_url"], out["share_url"]) == (
        "/api/documents/download/invoice.pdf", "/deliverables", "https://share.example/abc")
    [filed] = _Service.registrations
    assert (filed["agent_id"], filed["agent_name"], filed["source_type"]) == (12, "Bookkeeper", "document")
    extra, _, _ = _one(press, EXTRA, id=out["deliverable_id"])
    assert "made_by" not in (extra or {})


def test_the_shared_function_records_the_template_the_route_or_the_agent_tool_says(monkeypatch):
    from modules.documents import generate_registered

    filed = []

    class _Quiet(_Service):
        def register_as_deliverable(self, result, **kw):
            filed.append(kw["template_id"])
            return {"deliverable_id": "d-1"}

    monkeypatch.setattr("modules.documents.generation_service.DocumentGenerationService", _Quiet)
    monkeypatch.setattr(_Service, "renders", [])
    monkeypatch.setattr(_Service, "fails_with", None)
    asked = UUID(int=7)
    for records in (True, False):
        made = asyncio.run(generate_registered.generate_and_register(
            object(), UUID(int=1), title="T", format="pdf", data={}, template_id=asked,
            records_the_template_used=records))
        assert made.deliverable_id == "d-1"
    assert filed == [UUID("11111111-1111-1111-1111-111111111111"), asked]


def test_the_agent_tool_makes_its_document_through_the_shared_function(monkeypatch):
    from modules.documents import generate_registered
    from modules.tools.execution import generate_document_tool as tool

    calls = []

    async def shared(db, workspace_id, **kw):
        calls.append(kw)
        result = NS(download_url="/d", filename="f.pdf", format="pdf", size=2048, template_id=None,
                    template_name=None, content="", unused_keys=[], unpriced_keys=[])
        return generate_registered.Registered(NS(share_link=lambda r: None), result, {"deliverable_id": "d-2"})

    async def no_ingest(*args, **kwargs):
        return None

    monkeypatch.setattr(generate_registered, "generate_and_register", shared)
    monkeypatch.setattr(tool, "_ingest", no_ingest)
    request = tool.document_request({"title": "Quote", "format": "pdf", "data": {"content": "Hello"}})
    asyncio.run(tool.make_document(object(), request, NS(id=5, name="Sales"), UUID(int=1)))
    [kw] = calls
    assert (kw["made_by"].agent_id, kw["made_by"].agent_name, kw["records_the_template_used"]) == (5, "Sales", False)
