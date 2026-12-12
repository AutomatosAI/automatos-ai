"""PRD-300 Wave 2 (US-220): prd300_w2_module_pages_a2ui_20261211 converts a module's stored page versions to A2UI.

* The file: the revision chains onto ``prd300_w2_feed_tried_at_20261211`` and both head pins name it; it adds no
  DDL and deletes no row; every statement it runs is bound.
* Its own copy of the conversion equals the application's: ``from_page_v1`` on PRD-288's pages and on values off
  v1's form, ``module_surface_id`` on several module and page ids, and the constants it writes.
* ``form_of`` sorts a document: the old format is converted, one with ``createSurface`` is already A2UI, anything
  else is left, an old-format document with a key the old format never took too.
* On Postgres, in a transaction rolled back at the end: an old-format row of a module's page becomes exactly the
  converter's output with the page's surface id; an A2UI row, a dashboard's row (even one that says the old format),
  a row of neither form and an old-format row with a key beyond the old format's keep their document byte for byte; every ``default_digest`` and status is unchanged; the
  log line counts them; a second run changes nothing; nothing is deleted. A database with no ``page_documents``
  table is left alone.
"""
from __future__ import annotations

import ast
import importlib.util
import json
import logging
import re
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import pytest
from sqlalchemy import text

from core.models.module_host import PAGE_REPLACED
from services.a2ui_pages import actions, catalogue
from services.a2ui_pages.convert import from_page_v1
from services.module_host.page_format import module_surface_id
from tests import helpers_prd288_w3_pages as v1
from tests import helpers_prd300_w2_module_pages as w2

ORCH = Path(__file__).resolve().parents[1]
REVISION, PARENT = "prd300_w2_module_pages_a2ui_20261211", "prd300_w2_feed_tried_at_20261211"
MIGRATION = ORCH / "alembic" / "versions" / f"{REVISION}.py"
DDL = re.compile(r"\b(CREATE|ALTER|DROP|TRUNCATE|DELETE FROM|INSERT INTO)\b", re.IGNORECASE)
MODULE_ID = "acme.night-shift"
DIGESTS = {"old": "a" * 64, "a2ui": "b" * 64, "dashboard": "c" * 64, "neither": "d" * 64, "text": "e" * 64,
           "more": "9" * 64}
# An old-format document with a key the old format's check never took: rewriting it would lose that key.
ONE_KEY_MORE = {"format": "automatos-page/v1", "components": [], "note": "kept by hand"}


def _module():
    spec = importlib.util.spec_from_file_location(f"{MIGRATION.stem}_{uuid.uuid4().hex[:8]}", MIGRATION)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _assigned() -> Dict[str, Any]:
    found = {}
    for node in ast.parse(MIGRATION.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            try:
                found[node.targets[0].id] = ast.literal_eval(node.value)
            except ValueError:
                continue
    return found


# --------------------------------------------------------------------------- the file


def test_the_revision_chains_onto_the_wave_s_first_and_both_head_pins_name_it():
    assert (_assigned()["revision"], _assigned()["down_revision"]) == (REVISION, PARENT)
    assert f"Revision ID: {REVISION}\nRevises: {PARENT}\n" in MIGRATION.read_text(encoding="utf-8")
    single_head = (ORCH / "tests" / "test_prd209_alembic_single_head.py").read_text(encoding="utf-8")
    assert REVISION in single_head  # PRD-273's prd273_w2_workspace_import_sources chains onto it; PRD-301's is the head now
    chain = (ORCH / "tests" / "test_prd236_w1_routes.py").read_text(encoding="utf-8")
    assert f'(versions / "{REVISION}.py")' in chain and f'down_revision = "{PARENT}"' in chain


def test_it_runs_no_ddl_deletes_nothing_and_binds_every_value():
    module = _module()
    statements = [str(module.SELECT_BATCH), str(module.UPDATE_DOCUMENT)]
    assert not any(DDL.search(statement) for statement in statements)
    assert all("%" not in statement and "{" not in statement for statement in statements)
    assert ":owner_kind" in statements[0] and ":after" in statements[0] and ":limit" in statements[0]
    assert ":document" in statements[1] and ":id" in statements[1] and ":owner_kind" in statements[1]
    assert module.BATCH_SIZE > 0 and module.MODULE_OWNER == "module"


# --------------------------------------------------------------------------- the copy equals the application


def _v1_pages() -> List[Dict[str, Any]]:
    """PRD-288's pages, the old form of every Button, and values off v1's form the copy must carry as they are."""
    return [
        v1.example_page(), v1.every_component(), w2.v1_list_page(), w2.v1_one_page(),
        {"format": "automatos-page/v1", "locked": True, "components": [
            {"id": "root", "component": "Stack", "children": ["to-room", "to-ticket", "odd-open"]},
            {"id": "to-room", "component": "Button", "label": "Room", "open": {"room": {"field": "room"}}},
            {"id": "to-ticket", "component": "Button", "label": "Ticket", "open": {"ticket": {"field": "ticket"}}},
            {"id": "odd-open", "component": "Button", "label": "Odd", "open": {"chat": "x", "room": "y"}}]},
        {"format": "automatos-page/v1", "components": "not a list"},
        {"format": "automatos-page/v1", "components": [7, None, {"id": 3, "children": "x"}]},
        {"format": "automatos-page/v1"},
        {"format": "automatos-page/v1", "locked": False, "components": []},
        {"format": "automatos-page/v1", "locked": False, "components": [
            {"id": "the-new-big-list", "component": "Stack", "children": ["go-to-the-other-page"],
             "shade": {"not-an-id": ["a-b", 1]}},
            {"id": "go-to-the-other-page", "component": "Button", "label": "Go", "open": "other-page-2",
             "unknown": True}]},
    ]


@pytest.mark.parametrize("index", range(len(_v1_pages())))
def test_the_copy_of_the_converter_equals_the_application_s(index):
    document = _v1_pages()[index]
    surface = module_surface_id(MODULE_ID, "new-incident")

    assert _module().from_page_v1(document, surface_id=surface) == from_page_v1(document, surface_id=surface)


@pytest.mark.parametrize("module_id, page_id", [
    ("acme.incidents", "incidents"), ("acme.night-shift", "new-incident"), ("ops2.a-b-c", "x"),
    ("acme.incidents", "incident-2-review"),
])
def test_the_copy_of_the_surface_id_equals_the_application_s(module_id, page_id):
    assert _module().module_surface_id(module_id, page_id) == module_surface_id(module_id, page_id)


def test_the_copy_s_constants_are_the_application_s():
    module = _module()
    assert (module.A2UI_VERSION, module.CATALOG_ID) == (catalogue.A2UI_VERSION, catalogue.CATALOG_ID)
    assert (module.PAGE_EXTENSION, module.LOCKED_KEY) == (catalogue.PAGE_EXTENSION, catalogue.LOCKED_KEY)
    assert (module.RECORD_ACTION, module.OPEN_PAGE, module.OPEN_ROOM, module.OPEN_TICKET) == (
        actions.RECORD_ACTION, actions.OPEN_PAGE, actions.OPEN_ROOM, actions.OPEN_TICKET)


def test_each_document_is_sorted_by_its_form():
    module = _module()
    assert module.form_of(v1.example_page()) == module.CONVERTED
    assert module.form_of(w2.example_page()) == module.ALREADY
    for neither in ({"components": []}, {"format": "automatos-page/v2"}, [], "text", None, 7, ONE_KEY_MORE,
                    {**w2.example_page(), "format": "automatos-page/v1"}):
        assert module.form_of(neither) == module.LEFT, neither


# --------------------------------------------------------------------------- on Postgres


def _insert(db, ws: str, owner_kind: str, owner_id: str, page_id: str, document: Any, digest: str) -> str:
    row_id = str(uuid.uuid4())
    db.execute(text(
        "INSERT INTO page_documents (id, workspace_id, owner_kind, owner_id, page_id, document, default_digest, "
        "status) VALUES (CAST(:id AS uuid), CAST(:ws AS uuid), :kind, :owner, :page, CAST(:document AS jsonb), "
        ":digest, :status)"), {"id": row_id, "ws": ws, "kind": owner_kind, "owner": owner_id, "page": page_id,
                               "document": json.dumps(document), "digest": digest, "status": PAGE_REPLACED})
    return row_id


def _row(db, row_id: str) -> tuple:
    return tuple(db.execute(text(
        "SELECT document::text, default_digest, status, owner_kind, owner_id, page_id FROM page_documents "
        "WHERE id = CAST(:id AS uuid)"), {"id": row_id}).one())


def _upgrade(db) -> None:
    module = _module()
    module.op = SimpleNamespace(get_bind=db.connection)
    module.upgrade()


@pytest.fixture
def rows(db_session, seed_workspace):
    ws = seed_workspace()
    old = w2.v1_one_page()
    made = {
        "old": _insert(db_session, ws, "module", MODULE_ID, "new-incident", old, DIGESTS["old"]),
        "a2ui": _insert(db_session, ws, "module", MODULE_ID, "incidents", w2.example_page(), DIGESTS["a2ui"]),
        "dashboard": _insert(db_session, ws, "dashboard", str(uuid.uuid4()), "main", v1.example_page(),
                             DIGESTS["dashboard"]),
        "neither": _insert(db_session, ws, "module", MODULE_ID, "other", {"components": []}, DIGESTS["neither"]),
        "text": _insert(db_session, ws, "module", MODULE_ID, "words", "only words", DIGESTS["text"]),
        "more": _insert(db_session, ws, "module", MODULE_ID, "more", ONE_KEY_MORE, DIGESTS["more"]),
    }
    db_session.flush()
    return SimpleNamespace(ids=made, old=old, before={name: _row(db_session, row_id) for name, row_id in made.items()})


def test_an_old_row_becomes_the_converter_s_output_and_every_other_row_is_left(db_session, rows, caplog):
    db_session.execute(text("SET LOCAL lock_timeout = '5s'"))
    with caplog.at_level(logging.INFO, logger="alembic.runtime.migration"):
        _upgrade(db_session)

    after = {name: _row(db_session, row_id) for name, row_id in rows.ids.items()}
    expected = from_page_v1(rows.old, surface_id=module_surface_id(MODULE_ID, "new-incident"))
    assert json.loads(after["old"][0]) == expected
    assert after["old"][1:] == rows.before["old"][1:]
    for name in ("a2ui", "dashboard", "neither", "text", "more"):
        assert after[name] == rows.before[name], name
    assert {name: row[1] for name, row in after.items()} == DIGESTS
    assert any("[prd300_w2_module_pages_a2ui]" in message and "converted to A2UI" in message
               and "left as they were" in message for message in caplog.messages)


def test_a_second_run_changes_nothing_and_no_row_goes(db_session, rows):
    _upgrade(db_session)
    once = {name: _row(db_session, row_id) for name, row_id in rows.ids.items()}

    _upgrade(db_session)

    assert {name: _row(db_session, row_id) for name, row_id in rows.ids.items()} == once


def test_rows_beyond_one_batch_are_all_converted(db_session, seed_workspace, monkeypatch):
    ws = seed_workspace()
    made = [_insert(db_session, ws, "module", MODULE_ID, f"page-{n}", w2.v1_list_page(), "f" * 64) for n in range(5)]
    module = _module()
    module.op = SimpleNamespace(get_bind=db_session.connection)
    module.BATCH_SIZE = 2

    module.upgrade()

    for n, row_id in enumerate(made):
        document = json.loads(_row(db_session, row_id)[0])
        assert document == from_page_v1(w2.v1_list_page(), surface_id=module_surface_id(MODULE_ID, f"page-{n}"))


def test_a_database_without_the_table_is_left_alone(caplog):
    module = _module()
    bind = SimpleNamespace(execute=lambda *args: pytest.fail("nothing is read or written"))
    module.op = SimpleNamespace(get_bind=lambda: bind)
    module.sa = SimpleNamespace(inspect=lambda _bind: SimpleNamespace(has_table=lambda name: False))

    with caplog.at_level(logging.INFO, logger="alembic.runtime.migration"):
        module.upgrade()

    assert any("nothing to convert" in message for message in caplog.messages)


def test_the_downgrade_writes_nothing():
    module = _module()
    module.op = SimpleNamespace(get_bind=lambda: pytest.fail("the downgrade reads nothing"),
                                execute=lambda *args: pytest.fail("the downgrade writes nothing"))
    module.downgrade()
