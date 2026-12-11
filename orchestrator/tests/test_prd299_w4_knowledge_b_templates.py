"""PRD-299 wave 4 (knowledge, templates and the brand kit): a server key deletes a template, reads a template's
blocks, and reads the brand kit's style references.

Through POST /api/v1/mcp, with real keys:

- ``platform_delete_template`` waits for a person on a key's call: one approval, the template unchanged, and the card
  names it by its name and format; another workspace's template, a deleted one and no id answer in the handler's
  words and nobody is asked; a key holding documents:read alone is refused it;
- ``platform_get_template_schema`` with ``include_blocks`` answers the template's blocks and ``template_content``,
  never its file path; without it the answer is as it was;
- ``platform_get_brand_kit`` answers ``style_references``: each reference by id, note, stance, content type, size and
  when it was added, never its storage path; a key reads no ``url`` and the profile by its documented names alone.

The delete's handler, entered on a server key's turn as the granted run enters it, takes the template off the
workspace's templates and leaves another workspace's as it was. Off a key's turn, the brand kit's references keep
their ``url`` and the delete's card is refused before anybody is asked for a template that is not there. The stored
profile has the shape ``brand_style.parse_profile`` stores: ``mood`` a list of words, ``avoid`` one sentence.
"""
from __future__ import annotations

import asyncio
import json
import uuid
from types import SimpleNamespace as NS
from uuid import UUID

import pytest
from sqlalchemy import text

from core.security.server_key_scopes import SERVER_KEY_REFUSAL
from modules.tools.discovery.template_key_deletes import NEEDS_AN_ID, NOT_FOUND
from tests.helpers_prd299 import call_tool, drop_workspace, make_workspace, mint_server_key, route_client, tool_json, tool_text
from tests.helpers_prd299_w2_playbooks import no_redis

WRITER = ("mcp:connect", "documents:write")
READER = ("mcp:connect", "documents:read")
DELETE = "platform_delete_template"
TABLES = ("approval_grants", "tool_execution_logs", "document_templates", "sdk_api_keys")
GRANTS = "SELECT count(*) FROM approval_grants WHERE workspace_id = CAST(:w AS uuid)"
REASON = "SELECT reason FROM approval_grants WHERE workspace_id = CAST(:w AS uuid)"
ACTIVE = "SELECT is_active FROM document_templates WHERE id = CAST(:id AS uuid)"
HEADING = {"type": "heading", "id": "h1", "level": 1, "content": [{"type": "text", "text": "Quote"}]}
BLOCKS = {"version": 1, "blocks": [HEADING]}
FILE_PATH = "templates/quote.docx"
STORAGE_PATH = "brand/references/ref-1.png"
PROFILE = {"palette": ["#112233"], "mood": ["calm", "warm"], "composition": "centred", "avoid": "neon light.",
           "read_at": "2026-12-01T09:00:00Z", "reference_ids": ["ref-1"], "model_said": "kept to itself"}
STYLE = {"brand_style": {"references": [{"id": "ref-1", "note": "Warm light", "stance": "like",
                                         "content_type": "image/png", "bytes": 2048, "path": STORAGE_PATH,
                                         "created_at": "2026-11-30T10:00:00Z"}],
                         "profile": PROFILE, "send_liked": False}}
STYLE_PARAGRAPH = ("Brand style (from the brand kit's references): palette #112233; mood: calm, warm; "
                   "composition: centred; avoid: neon light.")


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    yield eng
    eng.dispose()


def _template(ws, name, active=True):
    from core.models.core import DocumentTemplate

    return DocumentTemplate(id=uuid.uuid4(), workspace_id=UUID(ws), name=name, format="pdf", category="invoice",
                            data_schema={}, sample_data={}, blocks=BLOCKS, template_content="<h1>Quote</h1>",
                            template_file_path=FILE_PATH, created_by="owner", is_active=active)


def _seed(new_session, ws, other):
    rows = {"quote": _template(ws, "Quote"), "retired": _template(ws, "Retired", active=False),
            "theirs": _template(other, "Their quote")}
    s = new_session()
    try:
        s.add_all(rows.values())
        s.execute(text("UPDATE workspaces SET settings = CAST(:s AS jsonb) WHERE id = CAST(:w AS uuid)"),
                  {"w": ws, "s": json.dumps(STYLE)})
        s.commit()
        return {name: str(row.id) for name, row in rows.items()}
    finally:
        s.close()


@pytest.fixture
def shelf(new_session, monkeypatch):
    monkeypatch.setattr("modules.tools.execution.tool_grants._notify_approval_pending", lambda grant, ws: None)
    no_redis(monkeypatch)
    ws, other = make_workspace(new_session, "prd299-w4-tpl"), make_workspace(new_session, "prd299-w4-tpl-other")
    ids = _seed(new_session, ws, other)
    writer, reader = mint_server_key(new_session, ws, WRITER), mint_server_key(new_session, ws, READER)
    yield NS(ws=ws, ids=ids, writer=writer["key"], reader=reader["key"], principal=f"sdk:{writer['id']}",
             client=route_client(monkeypatch), new_session=new_session)
    drop_workspace(new_session, ws, TABLES)
    drop_workspace(new_session, other, TABLES)


def _one(shelf, sql, **binds):
    s = shelf.new_session()
    try:
        return s.execute(text(sql), {"w": shelf.ws, **binds}).scalar()
    finally:
        s.close()


def _run(shelf, action, params, key=None):
    return call_tool(shelf.client, key or shelf.writer, "run_action", {"action": action, "params": params})


def _read(shelf, action, params):
    reply = _run(shelf, action, params, key=shelf.reader)
    assert reply["isError"] is False, tool_text(reply)
    return tool_json(reply)


def test_a_keys_delete_waits_for_a_person_and_its_card_names_the_template(shelf):
    reply = _run(shelf, DELETE, {"template_id": shelf.ids["quote"]})
    assert reply["isError"] is False, tool_text(reply)
    answer = tool_json(reply)
    assert (answer["waiting_on_a_person"], answer["action"]) == (True, DELETE)
    assert _one(shelf, GRANTS) == 1 and _one(shelf, ACTIVE, id=shelf.ids["quote"]) is True
    assert "'Quote' (template, pdf)" in _one(shelf, REASON)


@pytest.mark.parametrize(("which", "said"), [("theirs", NOT_FOUND), ("retired", NOT_FOUND), (None, NEEDS_AN_ID)])
def test_a_delete_naming_no_template_of_the_workspace_is_refused_and_nobody_is_asked(shelf, which, said):
    reply = _run(shelf, DELETE, {"template_id": shelf.ids[which] if which else None})
    assert (reply["isError"], tool_text(reply)) == (True, said)
    assert _one(shelf, GRANTS) == 0


def test_a_key_holding_documents_read_alone_is_refused_the_delete(shelf):
    reply = _run(shelf, DELETE, {"template_id": shelf.ids["quote"]}, key=shelf.reader)
    assert (reply["isError"], tool_text(reply)) == (True, SERVER_KEY_REFUSAL)
    assert _one(shelf, GRANTS) == 0


def _granted(shelf, template_id):
    from core.security.surface import SERVER_KEY, turn_surface
    from modules.tools.discovery.route_handlers_knowledge_b import HANDLERS

    s = shelf.new_session()
    try:
        with turn_surface(SERVER_KEY, WRITER, key=shelf.principal):
            return asyncio.run(HANDLERS[DELETE](s, UUID(shelf.ws), {"template_id": template_id}))
    finally:
        s.close()


def test_granted_the_delete_takes_the_template_off_and_never_another_workspaces(shelf):
    out = _granted(shelf, shelf.ids["quote"])
    assert out == {"success": True, "deleted": True, "template_id": shelf.ids["quote"], "name": "Quote"}
    assert _one(shelf, ACTIVE, id=shelf.ids["quote"]) is False
    assert _granted(shelf, shelf.ids["theirs"]) == {"success": False, "error": NOT_FOUND}
    assert _one(shelf, ACTIVE, id=shelf.ids["theirs"]) is True


def test_an_agents_delete_card_is_refused_for_a_template_that_is_not_there(shelf):
    from modules.tools.execution.subject_targets import missing_targets_error, named_subject, resolve_targets

    s = shelf.new_session()
    try:
        found, missing = resolve_targets(s, UUID(shelf.ws), {"template_id": shelf.ids["quote"]}, DELETE)
        assert missing == [] and named_subject(found) == " on 'Quote' (template, pdf)"
        found, missing = resolve_targets(s, UUID(shelf.ws), {"template_id": shelf.ids["retired"]}, DELETE)
        assert found == [] and missing_targets_error(DELETE, missing)["error"] == NOT_FOUND
    finally:
        s.close()


def test_the_schema_with_blocks_gives_the_blocks_and_content_and_never_the_file_path(shelf):
    schema = _read(shelf, "platform_get_template_schema", {"template_id": shelf.ids["quote"], "include_blocks": True})
    assert (schema["blocks"], schema["template_content"]) == (BLOCKS, "<h1>Quote</h1>")
    assert FILE_PATH not in json.dumps(schema)


def test_the_schema_without_blocks_is_as_it_was(shelf):
    schema = _read(shelf, "platform_get_template_schema", {"template_id": shelf.ids["quote"]})
    assert "blocks" not in schema and "template_content" not in schema


def test_another_workspaces_template_has_no_blocks_to_read(shelf):
    reply = _run(shelf, "platform_get_template_schema", {"template_id": shelf.ids["theirs"], "include_blocks": True},
                 key=shelf.reader)
    assert reply["isError"] is True and "Their quote" not in tool_text(reply)


def test_a_key_reads_the_style_references_without_a_url_and_the_profile_by_its_names(shelf):
    style = _read(shelf, "platform_get_brand_kit", {})["style_references"]
    assert style["references"] == [{"id": "ref-1", "note": "Warm light", "stance": "like",
                                    "content_type": "image/png", "bytes": 2048,
                                    "created_at": "2026-11-30T10:00:00Z"}]
    assert style["profile"] == {k: v for k, v in PROFILE.items() if k != "model_said"}
    assert style["send_liked"] is False
    assert STORAGE_PATH not in json.dumps(style)


def test_the_style_profile_reads_as_one_paragraph_of_its_list_of_moods_and_its_sentence_to_avoid():
    from modules.documents.brand_style import style_prompt

    assert style_prompt(STYLE) == STYLE_PARAGRAPH


def test_off_a_keys_turn_the_references_keep_their_url_and_never_their_storage_path(shelf):
    from modules.tools.discovery.handlers_documents import get_brand_kit_tool

    s = shelf.new_session()
    try:
        kit = asyncio.run(get_brand_kit_tool(s, UUID(shelf.ws), {}))
    finally:
        s.close()
    [ref] = kit["style_references"]["references"]
    assert ref["url"] == "/api/documents/brand-kit/references/ref-1/image"
    assert kit["style_references"]["profile"] == PROFILE
    assert kit["style_profile"] == STYLE_PARAGRAPH
    assert STORAGE_PATH not in json.dumps(kit["style_references"])
