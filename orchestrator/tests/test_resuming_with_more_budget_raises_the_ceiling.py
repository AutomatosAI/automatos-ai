"""Resume with ``additional_cost`` raises the budget the mission is paused on, by that much.

It was added to ``budget_config.max_cost``, which no pause reads, so the ceiling did not move by it; and a second
raise changed the stored object in place, which the database never saw. An amount that would pause the mission again
at once is refused, saying how much is enough.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace as NS

import pytest
from fastapi import HTTPException

from core.models.orchestration_enums import RunState
from services.mission_budget_raise import RaiseTooSmall, raised_budget, raised_ceiling
from tests.test_f153_a_budget_pause_says_why import _book, _dispatch
from tests.test_f153_a_budget_pause_says_why import mission as _f153_mission

mission = _f153_mission  # a running mission and its card, on the real schema


def _resume(mission, body):
    from api.missions import resume_mission

    async def as_sent():
        return body

    ctx = NS(workspace_id=mission.ws, user=NS(id="user_test"))
    return asyncio.run(resume_mission(mission_id=mission.run.id, request=NS(json=as_sent), ctx=ctx, db=mission.db))


def _paused_on(mission, ceiling, spent):
    mission.run.config = {"cost_ceiling": ceiling}
    _book(mission, spent, 40_000)
    _dispatch(mission)
    assert mission.run.state == RunState.PAUSED.value


def test_the_ceiling_goes_up_by_what_the_owner_gave(mission):
    _paused_on(mission, 2.5, 3.1)
    _resume(mission, {"additional_cost": 5})
    assert mission.run.config["cost_ceiling"] == 7.5          # not 6.2, twice what was spent
    assert mission.run.budget_config == {"max_cost": 5.0}
    _dispatch(mission)
    assert mission.run.state == RunState.RUNNING.value


def test_an_amount_that_would_pause_it_again_is_refused_and_says_what_is_enough(mission):
    _paused_on(mission, 2.5, 3.1)
    with pytest.raises(HTTPException) as refused:
        _resume(mission, {"additional_cost": 0.5})
    assert refused.value.status_code == 400
    assert refused.value.detail == ("This mission has spent $3.10 of its $2.50 budget, so that amount would pause it "
                                    "again. Add at least $1.38.")


def test_a_refused_amount_leaves_the_mission_paused_on_its_budget(mission):
    from services.coordinator_service import CoordinatorService

    _paused_on(mission, 2.5, 3.1)
    with pytest.raises(RaiseTooSmall):
        CoordinatorService().resume_mission(mission.db, mission.run.id, "user_test", added_usd=0.5)
    assert (mission.run.state, mission.run.config["cost_ceiling"]) == (RunState.PAUSED.value, 2.5)


def test_the_amount_it_names_is_enough(mission):
    _paused_on(mission, 2.5, 3.1)
    _resume(mission, {"additional_cost": 1.38})
    _dispatch(mission)
    assert mission.run.config["cost_ceiling"] == 3.88 and mission.run.state == RunState.RUNNING.value


@pytest.mark.parametrize("ceiling, spent, added, after", [
    (0.0, 9.0, 5.0, None), (10.0, 5.0, 0.0, None), (10.0, 5.0, 1.0, 11.0), (10.0, 8.0, 0.0, 16.0)])
def test_the_ceiling_it_resumes_with(ceiling, spent, added, after):
    assert raised_ceiling(ceiling, spent, added) == after


def test_without_an_amount_it_doubles_the_spend_as_before(mission):
    _paused_on(mission, 2.5, 3.1)
    _resume(mission, {})
    assert mission.run.config["cost_ceiling"] == 6.2


def test_a_mission_without_a_ceiling_gets_none(mission):
    from services.coordinator_service import CoordinatorService

    mission.run.config = {}
    CoordinatorService().pause_mission(mission.db, mission.run.id, "user_test")
    _resume(mission, {"additional_cost": 5})
    assert "cost_ceiling" not in mission.run.config


def test_a_second_raise_is_saved_too(mission):
    from services.coordinator_service import CoordinatorService

    for expected in (100, 200):
        CoordinatorService().pause_mission(mission.db, mission.run.id, "user_test")
        _resume(mission, {"additional_tokens": 100})
        mission.db.expire_all()
        assert mission.run.budget_config == {"max_tokens": expected}


@pytest.mark.parametrize("tokens, cost, after", [
    (10, None, {"max_cost": 1.0, "max_tokens": 10}), (None, "2.5", {"max_cost": 3.5})])
def test_the_old_budget_is_left_as_it_was(tokens, cost, after):
    old = {"max_cost": 1.0}
    assert raised_budget(old, tokens, cost) == after and old == {"max_cost": 1.0}
