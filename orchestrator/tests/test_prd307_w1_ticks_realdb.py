"""PRD-307 Wave 1 (§10.3, items 6 and 8): what runs on a timer, with no request to name the workspace.

* Planning and re-planning a Mission on the coordinator's tick stand behind the gate and are booked, as they are when
  a person asks for them.
* Work a limit parked comes back without board dispatch: a timer on the shared scheduler releases it.

On the real database; only the model is stood in for (``helpers_prd307``).
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace as NS

import pytest
from sqlalchemy import text

from core import best_effort
from core.services.ticket_reasons import SPEND_HOLD_KEY
from modules.coordination import planner
from modules.coordination.planner import MissionPlanner, PlanValidationError
from services import scheduler_boot
from services.budgets import releases
from services.budgets.errors import BudgetExceededError
from tests import helpers_prd307 as h


@pytest.fixture(scope="module")
def engine():
    eng = h.database_engine()
    yield eng
    eng.dispose()


@pytest.fixture
def ws(new_session, monkeypatch):
    h.known_price(monkeypatch)
    h.notices_sent(monkeypatch)
    h.start_again()
    made = h.make_workspace(new_session)
    yield made
    h.drop_workspace(new_session, made, ("board_tasks",))


# ── planning on the tick ────────────────────────────────────────────────────

def _decompose(ws):
    return MissionPlanner.decompose(goal="Compare our three suppliers", workspace_id=ws, agents=[])


def _replan(ws):
    return MissionPlanner.replan(goal="Compare our three suppliers", workspace_id=ws, agents=[], completed_outputs=[],
                                 failed_task_title="Prices", failed_task_reason="No answer")


@pytest.fixture
def model(monkeypatch):
    """The planner's model, whose manager names no workspace, as on the tick. It never answers with a plan."""
    provider = h.Provider()
    monkeypatch.setattr(planner, "match_template", lambda *_a, **_k: None)
    monkeypatch.setattr(planner, "create_llm_manager", lambda **_k: h.manager(None, provider))
    return provider


@pytest.mark.parametrize("plan", [_decompose, _replan])
def test_planning_with_no_request_is_refused_at_the_limit_and_the_model_is_not_asked(new_session, ws, model, plan):
    h.at_the_limit(new_session, ws)
    with pytest.raises(BudgetExceededError):
        asyncio.run(plan(ws))
    assert model.calls == 0


@pytest.mark.parametrize("plan", [_decompose, _replan])
def test_planning_with_no_request_is_booked_to_its_workspace(new_session, ws, model, plan):
    h.set_limit(new_session, ws, daily=50)
    with pytest.raises(PlanValidationError):
        asyncio.run(plan(ws))
    assert best_effort.drain(h.SETTLED_SECONDS)
    assert model.calls > 0
    assert h.usage_rows(new_session, ws) == model.calls and h.spent(new_session, ws) == model.calls


# ── what brings parked work back ────────────────────────────────────────────

def test_the_release_timer_is_on_whatever_is_switched_off_and_does_not_ask_for_board_dispatch():
    added = []
    asyncio.run(releases.get_spending_limit_releases().start(
        scheduler=NS(add_job=lambda work, *_a, **kw: added.append((work, kw["id"], kw["seconds"])))))
    assert added == [(releases.release_held_work, releases.JOB_ID, releases.RELEASE_EVERY_SECONDS)]
    switches = {name: switch for switch, name, *_ in scheduler_boot._BEFORE_SCHEDULED_TASKS}
    assert switches["SpendingLimitReleases"] is None


def test_a_tick_puts_a_held_ticket_back_and_starts_a_held_playbook_run(new_session, ws, monkeypatch):
    s = new_session()
    ticket = s.execute(text(
        "INSERT INTO board_tasks (workspace_id, title, status, blocked_reason, runtime_ref) VALUES "
        "(CAST(:ws AS uuid), 'Order beans', 'blocked', 'At the limit', jsonb_build_object(CAST(:key AS text), 'now')) "
        "RETURNING id"), {"ws": str(ws), "key": SPEND_HOLD_KEY}).scalar()
    s.commit()
    s.close()
    held, launched = NS(execution_id="exec-1"), []
    monkeypatch.setattr(releases, "release_playbook_holds", lambda _factory: [held])
    monkeypatch.setattr("services.watch_rerun.launch_execution", launched.append)

    asyncio.run(releases.release_held_work())

    assert h.read(new_session, "SELECT status FROM board_tasks WHERE id = :id", id=ticket) == "assigned"
    assert launched == [held]
