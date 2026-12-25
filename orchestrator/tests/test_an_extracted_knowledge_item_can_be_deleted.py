"""DELETE /api/knowledge/items/{id} removes one extracted item of the caller's workspace, and nothing beside it."""
from __future__ import annotations

from types import SimpleNamespace as NS
from uuid import UUID

import pytest
from sqlalchemy import text

from api import knowledge_multimodal as api

WS = "00000000-0000-0000-0000-0000000000a1"
OTHER = "00000000-0000-0000-0000-0000000000b2"
TABLES = ("kb_formulas", "kb_tables", "kb_images")
# Catalog entries: a document from the library, two items an upload extracted, another workspace's item.
DOCUMENT, OWN_TABLE, SHARED, THEIRS = 1, 2, 3, 4


@pytest.fixture
def items(db_session):
    """Temporary tables, in place of the real ones on this connection only."""
    db_session.execute(text("CREATE TEMPORARY TABLE knowledge_items "
                            "(id int, source_type text, workspace_id uuid) ON COMMIT DROP"))
    db_session.execute(
        text("INSERT INTO knowledge_items VALUES (:id, :source, CAST(:ws AS uuid))"),
        [{"id": DOCUMENT, "source": None, "ws": WS}, {"id": OWN_TABLE, "source": "extraction", "ws": WS},
         {"id": SHARED, "source": "extraction", "ws": WS}, {"id": THEIRS, "source": "extraction", "ws": OTHER}])
    for name in TABLES:
        db_session.execute(text(f"CREATE TEMPORARY TABLE {name} "
                                "(id int, knowledge_item_id int, workspace_id uuid) ON COMMIT DROP"))
    for name, item_id, entry, workspace in [
        ("kb_formulas", 1, DOCUMENT, WS), ("kb_tables", 1, DOCUMENT, WS), ("kb_images", 1, DOCUMENT, WS),
        ("kb_tables", 2, OWN_TABLE, WS), ("kb_tables", 3, SHARED, WS), ("kb_formulas", 3, SHARED, WS),
        ("kb_tables", 4, THEIRS, OTHER),
    ]:
        db_session.execute(text(f"INSERT INTO {name} VALUES (:id, :entry, CAST(:ws AS uuid))"),
                           {"id": item_id, "entry": entry, "ws": workspace})
    return db_session


@pytest.fixture
def recorded(monkeypatch):
    """What the route writes to the workspace's log."""
    rows = []
    monkeypatch.setattr(api, "AuditService", lambda _db: NS(
        add=lambda workspace, _user, action, **fields: rows.append((workspace, action, fields["resource_id"], fields["details"]))))
    return rows


def _left(db):
    """The (table, id) of every row still there."""
    return {(name, row.id) for name in (*TABLES, "knowledge_items")
            for row in db.execute(text(f"SELECT id FROM {name}"))}


def _delete(db, kind, item_id):
    return api.delete_knowledge_item(item_id, type=kind, ctx=NS(workspace_id=UUID(WS)), db=db)


@pytest.mark.integration
@pytest.mark.parametrize("kind, item_id, gone", [
    # Ids repeat across the kinds; the document an item was found in keeps its entry.
    ("formula", 1, {("kb_formulas", 1)}),
    ("table", 1, {("kb_tables", 1)}),
    ("image", 1, {("kb_images", 1)}),
    # The entry only this item had goes with it.
    ("table", 2, {("kb_tables", 2), ("knowledge_items", OWN_TABLE)}),
    # An entry a formula still hangs on stays.
    ("table", 3, {("kb_tables", 3)}),
])
def test_only_the_item_goes(items, recorded, monkeypatch, kind, item_id, gone):
    commits = []
    monkeypatch.setattr(items, "commit", lambda: commits.append(True))
    before = _left(items)
    assert _delete(items, kind, item_id)["deleted_id"] == item_id
    assert before - _left(items) == gone
    assert commits == [True]
    assert recorded == [(UUID(WS), "knowledge_item:deleted", item_id, {"type": kind})]


@pytest.mark.integration
@pytest.mark.parametrize("item_id", [4, 99])
def test_an_item_the_workspace_does_not_have_is_not_found(items, recorded, item_id):
    before = _left(items)
    with pytest.raises(api.HTTPException) as refused:
        _delete(items, "table", item_id)
    assert refused.value.status_code == 404
    assert _left(items) == before and recorded == []


def test_a_kind_that_is_not_extracted_is_refused():
    with pytest.raises(api.HTTPException) as refused:
        _delete(None, "document", 1)
    assert refused.value.status_code == 400
