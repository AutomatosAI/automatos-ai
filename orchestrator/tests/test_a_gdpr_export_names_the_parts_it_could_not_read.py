"""A workspace's data export says when it is not whole.

A part that could not be read used to be left out of an export that looked finished. Now every part
that was not read is named in ``failed`` and ``complete`` is false: one unreadable table costs that
table only, a memory store that is down is named rather than shown as empty, and the memories are read
to the last page. The whole answer is plain JSON, times and ids included.
"""
from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any, List
from uuid import uuid4

import pytest

from config import config
from modules.context.adapters import vector_field
from modules.context.adapters.vector_field import VectorFieldSharedContext
from modules.memory import durable_store
from modules.memory.durable_store import DurableMemoryStore
from services import gdpr_service, workspace_purge

MORE_THAN_THE_OLD_CAP = 10_050


class PagedQdrant:
    """Serves ``count`` points, ``limit`` at a time, and nothing to a read of the rooms' entries."""

    def __init__(self, count: int) -> None:
        self.points = [SimpleNamespace(id=f"p{n}", payload={"content": f"memory {n}", "key": f"k{n}"})
                       for n in range(count)]

    async def scroll(self, *, collection_name, scroll_filter, limit, offset, with_payload, with_vectors):
        if any(condition.key == "room_workspace_id" for condition in scroll_filter.must):
            return [], None
        start = offset or 0
        following = start + limit
        return self.points[start:following], (following if following < len(self.points) else None)


@pytest.fixture
def audited(monkeypatch) -> List[dict]:
    rows: List[dict] = []
    monkeypatch.setattr(gdpr_service, "audit_gdpr",
                        lambda db, ws, action, **details: rows.append({"action": action, **details}))
    return rows


@pytest.fixture
def no_memories(monkeypatch):
    monkeypatch.setattr(gdpr_service, "_export_field_memory", lambda workspace_id: [])
    monkeypatch.setattr(gdpr_service, "_export_durable_memory", lambda workspace_id: [])


@pytest.fixture
def no_tables(monkeypatch):
    monkeypatch.setattr(gdpr_service, "_export_workspace_settings", lambda db, ws: {"name": "Harbour Coffee"})
    monkeypatch.setattr(gdpr_service, "_export_sql_tables", lambda db, ws: ({}, []))


def _down(*_: Any, **__: Any) -> None:
    raise ConnectionError("the store does not answer")


def test_one_unreadable_table_is_named_and_the_ones_after_it_are_still_exported(
        db_session, seed_workspace, monkeypatch, no_memories, audited):
    workspace = seed_workspace(name="Harbour Coffee")
    monkeypatch.setattr(workspace_purge, "_discover_scoped_tables",
                        lambda db: ["agents", "not_a_table", "teams"])

    bundle = gdpr_service.export_workspace(db_session, workspace)

    assert (bundle["complete"], bundle["failed"]) == (False, ["sql.not_a_table"])
    assert set(bundle["sql"]) == {"agents", "teams"}
    assert (audited[0]["complete"], audited[0]["failed"]) == (False, ["sql.not_a_table"])


def test_an_unreadable_list_of_tables_is_named(db_session, seed_workspace, monkeypatch, no_memories, audited):
    workspace = seed_workspace(name="Harbour Coffee")
    monkeypatch.setattr(workspace_purge, "_discover_scoped_tables", _down)

    bundle = gdpr_service.export_workspace(db_session, workspace)

    assert (bundle["complete"], bundle["failed"], bundle["sql"]) == (False, ["sql"], {})


def test_a_whole_export_says_so_and_is_plain_json(db_session, seed_workspace, no_memories, audited):
    from sqlalchemy import text

    workspace = seed_workspace(name="Harbour Coffee")
    db_session.execute(text("INSERT INTO agents (name, agent_type, workspace_id, status, created_at) "
                            "VALUES ('Scout', 'custom', CAST(:ws AS uuid), 'active', now())"), {"ws": workspace})

    bundle = gdpr_service.export_workspace(db_session, workspace)

    assert (bundle["complete"], bundle["failed"]) == (True, [])
    assert json.loads(json.dumps(bundle, allow_nan=False)) == bundle
    (agent,) = bundle["sql"]["agents"]
    assert agent["workspace_id"] == workspace and isinstance(agent["created_at"], str)


@pytest.mark.parametrize("store", ["field_memory", "durable_memory"])
def test_a_memory_store_that_is_down_is_named_not_shown_as_empty(monkeypatch, no_tables, no_memories, audited, store):
    monkeypatch.setattr(gdpr_service, f"_export_{store}", _down)

    bundle = gdpr_service.export_workspace(None, uuid4())

    assert (bundle["complete"], bundle["failed"]) == (False, [store])
    assert bundle["derived"] == {"field_memory": [], "durable_memory": []}


def test_every_durable_memory_is_exported_and_a_failed_read_raises(monkeypatch):
    store = object.__new__(DurableMemoryStore)
    store._enabled, store._collection, store._bootstrap_done = True, "durable_memory", True
    store._client = PagedQdrant(MORE_THAN_THE_OLD_CAP)
    monkeypatch.setattr(durable_store, "DurableMemoryStore", lambda: store)

    memories = gdpr_service._export_durable_memory("ws-1")

    assert len(memories) == MORE_THAN_THE_OLD_CAP
    assert (memories[-1]["id"], memories[-1]["memory"]) == ("p10049", "memory 10049")
    store._client = SimpleNamespace(scroll=_down)
    with pytest.raises(ConnectionError):
        gdpr_service._export_durable_memory("ws-1")


def test_every_field_memory_is_exported(monkeypatch):
    store = object.__new__(VectorFieldSharedContext)
    store._client, store._bootstrap_done = PagedQdrant(MORE_THAN_THE_OLD_CAP), True
    monkeypatch.setattr(config, "QDRANT_URL", "http://qdrant.invalid:6333", raising=False)
    monkeypatch.setattr(vector_field, "VectorFieldSharedContext", lambda: store)

    patterns = gdpr_service._export_field_memory("ws-1")

    assert len(patterns) == MORE_THAN_THE_OLD_CAP and patterns[-1]["key"] == "k10049"


@pytest.mark.parametrize("store", ["field_memory", "durable_memory"])
def test_erasing_a_person_names_the_memory_store_that_failed(monkeypatch, audited, store):
    monkeypatch.setattr(gdpr_service, "_subject_waits", lambda *_: None)
    monkeypatch.setattr(gdpr_service, "_erase_from_audit", lambda *_: {"rows_that_named_them": 0})
    monkeypatch.setattr(gdpr_service, "_erase_field_memory", lambda *_: 0)
    monkeypatch.setattr(gdpr_service, "_erase_durable_memory", lambda *_: 0)
    monkeypatch.setattr(gdpr_service, f"_erase_{store}", _down)

    result = gdpr_service.erase_data_subject(None, workspace_id=uuid4(), subject_id="customer-7", requested_by="user:1")

    assert result["failed"] == [store] and store in {gap["store"] for gap in result["gaps"]}
    assert audited[0]["failed"] == [store]
