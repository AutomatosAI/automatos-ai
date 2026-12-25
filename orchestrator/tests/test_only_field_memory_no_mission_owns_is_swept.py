"""The hourly sweep of Mission memory deletes a field only when no Mission owns it.

* What a workspace import wrote (``workspace:<id>``) is not a Mission's field and stays.
* A field written in the last hour stays, and so does one whose age cannot be read: its Mission may not be
  saved yet.
* An archived Mission's field stays, as it stayed before the Mission was archived, and its workspace is
  still compacted and promoted.
* The collection is read to its end, whatever its size, and before the database. When either cannot be read,
  nothing is deleted.
"""
from __future__ import annotations

import asyncio
import contextlib
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace as NS
from uuid import UUID, uuid4

import pytest

from services import orphan_fields
from tests.helpers_prd289_field import FakeQdrant, StoreDown, adapter

OWNED, ORPHAN = "1b7e4d2c-0000-4000-8000-0000000000f1", "1b7e4d2c-0000-4000-8000-0000000000f2"
IMPORTED = "workspace:8f3e0c1a-0000-4000-8000-000000000001"


class Node(FakeQdrant):
    """The field collection, and the node's list of collections."""

    def __init__(self, fail=()):
        super().__init__(fail)
        self.collections = ["field_memory", "durable_memory"]

    def add(self, field_id, age=timedelta(days=40), **payload):
        written = {"created_at": (datetime.now(timezone.utc) - age).isoformat()} if age is not None else {}
        point = NS(id=str(uuid4()), vector=[], payload={"field_id": field_id, **written, **payload})
        self.points[point.id] = point

    def fields(self):
        return {payload.get("field_id") for payload in self.payloads()}

    async def get_collections(self):
        self._called("get_collections")
        return NS(collections=[NS(name=name) for name in self.collections])

    async def delete_collection(self, name):
        self._called("delete_collection", collection=name)
        self.collections = [kept for kept in self.collections if kept != name]


@pytest.fixture
def sweep(monkeypatch):
    """Sweep a node whose database names ``OWNED`` only."""
    def swept(node, owned=lambda _db: {OWNED}):
        monkeypatch.setattr(orphan_fields, "load_referenced_field_ids", owned)
        asyncio.run(orphan_fields.sweep_orphan_fields(NS(_inner=adapter(node)), None))
        return node.fields()
    return swept


def test_a_field_no_mission_owns_goes_and_an_owned_one_stays(sweep):
    node = Node()
    node.add(OWNED)
    node.add(ORPHAN)
    node.add(ORPHAN)
    assert sweep(node) == {OWNED}


def test_what_an_import_wrote_and_a_rooms_entry_stay(sweep):
    node = Node()
    node.add(IMPORTED)
    node.add(None, room_id="room-1")
    assert sweep(node) == {IMPORTED, None}


def test_a_field_written_in_the_last_hour_stays_with_its_older_points(sweep):
    node = Node()
    node.add(ORPHAN)
    node.add(ORPHAN, age=timedelta(minutes=50))
    assert sweep(node) == {ORPHAN} and len(node.points) == 2


@pytest.mark.parametrize("written", [{}, {"created_at": None}, {"created_at": "last spring"}])
def test_a_field_whose_age_cannot_be_read_stays(sweep, written):
    node = Node()
    node.add(ORPHAN, age=None, **written)
    assert sweep(node) == {ORPHAN}


def test_an_orphan_on_a_later_page_goes(sweep, monkeypatch):
    monkeypatch.setattr(orphan_fields, "PAGE", 2)
    node = Node()
    for _ in range(4):
        node.add(OWNED)
    node.add(ORPHAN)
    assert sweep(node) == {OWNED}
    assert len(node.named("scroll")) == 3


def test_the_database_is_read_after_the_whole_collection(sweep):
    node = Node()
    node.add(ORPHAN)
    calls_before = []

    def owned(_db):
        calls_before.extend(name for name, _ in node.calls)
        return set()

    assert sweep(node, owned) == set()
    assert "scroll" in calls_before and "delete" not in calls_before


def test_a_collection_that_cannot_be_read_to_its_end_loses_nothing(sweep, monkeypatch):
    monkeypatch.setattr(orphan_fields, "PAGE", 1)
    node = Node()
    node.add(ORPHAN)
    node.add(ORPHAN)
    first_page = node.scroll

    async def scroll(**kwargs):
        if kwargs["offset"]:
            raise StoreDown("scroll")
        return await first_page(**kwargs)

    node.scroll = scroll
    with pytest.raises(StoreDown):
        sweep(node)
    assert len(node.points) == 2


def test_a_database_that_cannot_be_read_loses_nothing(sweep):
    def owned(_db):
        raise RuntimeError("database down")

    node = Node()
    node.add(ORPHAN)
    with pytest.raises(RuntimeError, match="database down"):
        sweep(node, owned)
    assert node.fields() == {ORPHAN}


@pytest.mark.parametrize("fail", [(), ("get_collections",), ("delete_collection",)])
def test_the_old_collections_go_and_one_that_fails_does_not_stop_the_sweep(sweep, fail):
    node = Node(fail)
    node.collections = [*node.collections, "field_a", "field_b"]
    node.add(ORPHAN)
    assert sweep(node) == set()
    left = {"field_a", "field_b"} if fail else set()
    assert set(node.collections) == {"field_memory", "durable_memory"} | left


@pytest.fixture
def missions(db_session, seed_workspace):
    """A running Mission and an archived one, each in its own workspace with its own field."""
    from core.models.orchestration import OrchestrationRun
    from services.coordinator_service import CoordinatorService

    def mission(state, state_type, updated_at):
        run = OrchestrationRun(workspace_id=UUID(seed_workspace()), goal="Plan the menu", state=state,
                               state_type=state_type, created_by="user_test", config={"field_id": str(uuid4())},
                               created_at=updated_at, updated_at=updated_at)
        db_session.add(run)
        db_session.flush()
        return NS(id=run.id, workspace=str(run.workspace_id), field=run.config["field_id"])

    running = mission("running", "active", datetime.now(timezone.utc))
    archived = mission("completed", "terminal", datetime(2000, 1, 1, tzinfo=timezone.utc))
    CoordinatorService.archive_old_runs(db_session, days=30)
    db_session.flush()
    assert db_session.query(OrchestrationRun).filter(OrchestrationRun.id == archived.id).count() == 0
    return NS(db=db_session, running=running, archived=archived)


def test_an_archived_missions_field_is_still_owned(missions):
    from services.coordinator_db_steps import load_referenced_field_ids

    assert {missions.running.field, missions.archived.field} <= load_referenced_field_ids(missions.db)


def test_an_archived_missions_workspace_is_still_compacted_and_promoted(missions, monkeypatch):
    from jobs.promote_field_memory import _workspaces_with_field_data
    from services.coordinator_db_steps import load_field_workspace_ids

    @contextlib.contextmanager
    def session():
        yield missions.db

    monkeypatch.setattr("core.database.database.get_db_session", session)
    workspaces = {missions.running.workspace, missions.archived.workspace}
    assert workspaces <= set(load_field_workspace_ids(missions.db))
    assert workspaces <= set(_workspaces_with_field_data())
