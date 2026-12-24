"""PRD-319 US-103: a timer that is switched off is not on the Calendar; the same timer switched on is."""
from __future__ import annotations

from uuid import UUID

import pytest

from tests.helpers_prd299 import drop_workspace, make_workspace
from tests.helpers_prd299_w2_playbooks import seed_playbook

DAILY = {"type": "cron", "cron_expression": "0 9 * * *", "timezone": "Europe/London"}


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    yield eng
    eng.dispose()


@pytest.fixture
def ws(new_session):
    workspace = make_workspace(new_session, "prd319-us103")
    yield workspace
    drop_workspace(new_session, workspace, ("workflow_recipes",))


def test_an_off_timer_is_not_in_the_calendar(new_session, ws):
    from services.activity_service import ActivityService

    s = new_session()
    on = seed_playbook(s, ws, "Morning digest", [], schedule_config=DAILY)
    seed_playbook(s, ws, "Weekly posts", [], schedule_config={**DAILY, "enabled": False})
    s.commit()

    items = ActivityService(new_session(), UUID(ws)).get_schedule()["scheduled"]

    assert [i["playbook_id"] for i in items if i["type"] == "recipe"] == [on]
