"""A pause, or any other change to a mission, never throws away a step that finished meanwhile.

The mission's row carries a version. A person's change while the steps ran made the coordinator's own write fail, and
the rollback took every finished step of that tick with it: their work was paid for, lost, and done again. Each step's
result is now committed by itself, tried again when somebody else wrote first, and the mission's count comes after it.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
from sqlalchemy.orm.exc import StaleDataError

from core.models.orchestration_enums import RunState
from modules.coordination.step_saves import SAVE_TRIES, count_check_tokens, save_on_run, save_result, save_what_waits
from services import coordinator_service as cs
from services.orchestration_state import ConflictError


class _Db:
    """A session whose first ``refusals`` commits are refused: somebody else wrote first."""

    def __init__(self, refusals=0):
        self.refusals, self.log = refusals, []

    def commit(self):
        if self.refusals:
            self.refusals -= 1
            self.log.append("refused")
            raise StaleDataError("the row has another version")
        self.log.append("commit")

    def rollback(self):
        self.log.append("rollback")


def _record(db, task, result):
    db.log.append(result["result"])


def test_a_refused_result_is_recorded_again():
    db = _Db(refusals=1)
    save_result(_record, db, NS(), {"result": "the draft"})
    assert db.log == ["the draft", "refused", "rollback", "the draft", "commit"]


def test_a_result_that_conflicts_while_it_is_recorded_is_recorded_again():
    db, seen = _Db(), []

    def record(_db, _task, _result):
        seen.append(1)
        if len(seen) == 1:
            raise ConflictError(entity_type="task", entity_id="t")

    save_result(record, db, NS(), {})
    assert len(seen) == 2 and db.log == ["rollback", "commit"]


def test_a_result_that_is_always_refused_is_not_dropped_in_silence():
    db = _Db(refusals=SAVE_TRIES)
    with pytest.raises(StaleDataError):
        save_result(_record, db, NS(), {"result": "x"})
    assert db.log.count("rollback") == SAVE_TRIES


def test_a_missions_count_is_tried_again_and_then_left_out():
    counted = []
    db = _Db(refusals=1)
    save_on_run(db, NS(id="run"), lambda: counted.append(1))
    assert len(counted) == 2 and db.log[-1] == "commit"

    save_on_run(_Db(refusals=SAVE_TRIES), NS(id="run"), lambda: None)      # logged, not raised


def test_a_change_beside_the_result_never_stops_it():
    db = _Db(refusals=1)
    save_what_waits(db)
    assert db.log == ["refused", "rollback"]


def test_what_a_check_used_is_counted_on_the_step_and_the_mission(monkeypatch):
    from modules.coordination import step_saves

    events = []
    monkeypatch.setattr(step_saves, "emit_event", lambda **event: events.append(event["payload"]))
    run, task = NS(id="run", tokens_used=100, token_budget_estimate=100), NS(tokens_used=None)

    count_check_tokens(None, run, task, 20)
    assert (task.tokens_used, run.tokens_used, events) == (20, 120, [])
    count_check_tokens(None, run, task, 40)
    assert events == [{"tokens_used": 160, "token_budget_estimate": 100, "ratio": 1.6}]


def test_the_result_is_committed_before_the_mission_is_written(monkeypatch):
    """Through ``_record_task_result``: a mission row that is always refused costs the step nothing."""
    from modules.coordination.dispatcher import MissionDispatcher

    db, service = _Db(), cs.CoordinatorService()

    def count(_db, _run, _result):
        db.log.append("count")
        raise StaleDataError("the owner paused the mission")

    monkeypatch.setattr("modules.coordination.mission_cancel.cancelled_while_it_ran", lambda *_a: False)
    monkeypatch.setattr(cs, "_park_if_the_step_asked", AsyncMock())
    monkeypatch.setattr(MissionDispatcher, "record_task_completion", staticmethod(_record))
    monkeypatch.setattr(service, "_count_task_tokens", count)
    monkeypatch.setattr(service, "_remember_task_failure", AsyncMock())
    monkeypatch.setattr(service, "_announce_task_result", AsyncMock())

    asyncio.run(service._record_task_result(db, NS(id="run"), NS(id="step"), 7,
                                            {"status": "success", "result": "the draft"}))

    assert db.log[:4] == ["commit", "the draft", "commit", "count"]
    service._announce_task_result.assert_awaited_once()


def test_a_step_that_cannot_be_recorded_costs_the_others_nothing(monkeypatch):
    service = cs.CoordinatorService()
    tasks = [NS(id=uuid4(), run_id="run", title=str(n), task_type="llm_generation") for n in range(2)]
    recorded = []

    async def record(_db, _run, task, _agent_id, result):
        if task is tasks[0]:
            raise StaleDataError("refused three times")
        recorded.append((task.id, result))

    monkeypatch.setattr(service, "_prepare_dispatched", AsyncMock(
        return_value=[{"task": task, "agent_id": 7} for task in tasks]))
    monkeypatch.setattr(service, "_task_io", lambda _step: _done())
    monkeypatch.setattr(service, "_record_task_result", record)
    db = MagicMock()

    asyncio.run(service._execute_dispatched(db, NS(id="run", config={}), [NS(dispatched=True)]))

    assert recorded == [(tasks[1].id, {"status": "success"})]
    db.rollback.assert_called_once()


async def _done():
    return {"status": "success"}


@pytest.mark.parametrize("state", [RunState.PAUSED, RunState.CANCELLED])
def test_a_mission_paused_while_the_tick_worked_on_another_starts_nothing(monkeypatch, state):
    service = cs.CoordinatorService()
    dispatch, reconcile = MagicMock(return_value=[]), AsyncMock()
    monkeypatch.setattr(cs.MissionDispatcher, "dispatch_ready", dispatch)
    monkeypatch.setattr(cs.MissionReconciler, "reconcile", reconcile)
    monkeypatch.setattr(service, "_ensure_mission_field", AsyncMock())

    run = NS(id="run", workspace_id="ws", state=state.value, config={})
    asyncio.run(cs.CoordinatorService._process_run.__wrapped__(service, MagicMock(), run))

    dispatch.assert_not_called()
    reconcile.assert_not_awaited()
