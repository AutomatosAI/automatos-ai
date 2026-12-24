"""PRD-319 US-101: a Mission saved as a Playbook is in the library.

The save makes a row with ``is_public=False``; the list route showed only public rows unless asked, and no page
asks. These tests save a completed Mission through the route and read the list as the pages do, without the filter.
"""
from __future__ import annotations

from types import SimpleNamespace as NS
from uuid import UUID

import pytest

from api.missions import SaveAsRoutineRequest, save_as_routine
from api.workflow_recipes import list_workflow_recipes
from tests.helpers_prd299 import drop_workspace, make_workspace
from tests.helpers_prd299_w2_missions import seed_mission

TABLES = ("workflow_recipes", "board_tasks", "orchestration_runs")
STEPS = (("Draft the offer", "completed", None),)


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    yield eng
    eng.dispose()


@pytest.fixture
def floor(new_session, monkeypatch):
    monkeypatch.setattr("core.auth.principal.resolve_user_pk", lambda db, ctx: None)
    ws, other = make_workspace(new_session, "prd319-us101"), make_workspace(new_session, "prd319-us101-o")
    done = seed_mission(new_session, ws, "completed", steps=STEPS, card_seq=101)
    session = new_session()
    yield NS(ws=ws, other=other, done=done, db=session)
    session.close()
    drop_workspace(new_session, ws, TABLES)
    drop_workspace(new_session, other, TABLES)


def _ctx(workspace_id):
    return NS(workspace_id=UUID(workspace_id), user=NS(id="user_owner"))


def _save(floor):
    return save_as_routine(UUID(floor.done), SaveAsRoutineRequest(name="Hiring a chef"), _ctx(floor.ws), floor.db)


def _listed(floor, workspace_id, **filters):
    answer = list_workflow_recipes(ctx=_ctx(workspace_id), skip=0, limit=100, sort_by="popularity", db=floor.db,
                                   **filters)
    return [item["id"] for item in answer["items"]]


def test_a_saved_mission_is_in_the_list_with_no_filter(floor):
    saved = _save(floor)

    assert _listed(floor, floor.ws) == [saved.playbook_id]


def test_another_workspace_does_not_see_it(floor):
    _save(floor)

    assert _listed(floor, floor.other) == []


def test_asking_for_public_playbooks_still_filters(floor):
    saved = _save(floor)

    assert _listed(floor, floor.ws, is_public=True) == []
    assert _listed(floor, floor.ws, is_public=False) == [saved.playbook_id]
