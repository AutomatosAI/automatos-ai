"""The admin list sorted by storage or agents puts the largest workspace first, on whichever page it was."""
from __future__ import annotations

import uuid
from datetime import datetime, timedelta

import pytest
from sqlalchemy import text

from api import admin_workspaces
from core.models.core import Agent, Document
from tests import helpers_prd288_w1_modules as h


@pytest.fixture
def db(test_engine):
    session, finish = h.savepoint_session(test_engine)
    yield session
    finish()


@pytest.fixture
def listed(db, monkeypatch):
    """Three workspaces, the oldest the largest; returns ``(ids oldest first, read a page of them)``."""
    monkeypatch.setattr(admin_workspaces, "_assert_admin", lambda ctx: None)
    name = f"sorted {uuid.uuid4().hex[:8]}"
    ids = [h.workspace(db) for _ in range(3)]
    for age, ws in enumerate(ids):
        db.execute(text("UPDATE workspaces SET name = :name, created_at = :at WHERE id = CAST(:id AS uuid)"),
                   {"name": name, "at": datetime(2026, 1, 1) + timedelta(days=age), "id": str(ws)})
    _fill(db, ids[0], documents=2, agents=2)
    _fill(db, ids[1], documents=1, agents=1)
    db.commit()

    def read(sort, order, page):
        answer = admin_workspaces.list_workspaces(
            include_deleted=False, include_paused=True, plan=None, search=name,
            sort=sort, order=order, page=page, limit=1, ctx=None, db=db)
        assert answer["total"] == 3
        return answer["items"][0]

    return [str(ws) for ws in ids], read


def _fill(db, ws, *, documents, agents):
    for number in range(documents):
        db.add(Document(filename=f"{number}.txt", file_size=100, workspace_id=ws))
    for number in range(agents):
        db.add(Agent(name=f"Agent {number}", agent_type="chatbot", description="", status="active", configuration={},
                     workspace_id=ws, created_by="test", owner_type="workspace", owner_id=str(ws)))


@pytest.mark.parametrize("sort, figures", [("storage_bytes", [200, 100, 0]), ("agents_count", [2, 1, 0])])
def test_a_figure_is_sorted_over_every_page(listed, sort, figures):
    ids, read = listed

    down = [read(sort, "desc", page) for page in (1, 2, 3)]
    up = [read(sort, "asc", page) for page in (1, 2, 3)]

    assert [(row["id"], row[sort]) for row in down] == list(zip(ids, figures))
    assert [row["id"] for row in up] == ids[::-1]


def test_the_newest_workspace_still_comes_first_by_default(listed):
    ids, read = listed

    assert [read("created_at", "desc", page)["id"] for page in (1, 2, 3)] == ids[::-1]
