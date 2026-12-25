"""Steps of a mission that run at the same time do not share a database session.

They did: one step's failed tool rolled back what another had written, and two of them using the session at once
broke both. Each agent now gets a session of its own, saved after every tool call and closed when its run ends, and
the coordinator's own session is not touched while the agents work.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest

from services.coordinator_service import CoordinatorService
from services.mission_step_runs import (
    as_a_result, on_its_session, saves_after_each_tool, with_own_session, without_the_row,
)


class _Session:
    def __init__(self, fails=False):
        self.log, self.fails = [], fails

    def commit(self):
        self.log.append("commit")
        if self.fails:
            raise RuntimeError("the database went away")

    def rollback(self):
        self.log.append("rollback")

    def close(self):
        self.log.append("close")


@pytest.fixture
def sessions(monkeypatch):
    """Every session made while the test runs, in order."""
    made = []

    def make():
        made.append(_Session())
        return made[-1]

    monkeypatch.setattr("core.database.database.SessionLocal", make)
    return made


def _prepare(service, db, factory_module):
    task = MagicMock(id=uuid4(), task_type="llm_generation", input_context=None, attachment_ids=None)
    run = MagicMock(id=uuid4(), workspace_id=uuid4(), goal="g", config={"power_mode": "standard"})
    with patch("services.coordinator_service.MissionDispatcher") as dispatcher, \
            patch("services.coordinator_service._get_power_mode_caps", return_value={}), \
            patch("services.cli_ticket_lane.is_cli_agent", return_value=False), \
            patch.dict("sys.modules", {"modules.agents.factory.agent_factory": factory_module}), \
            patch.object(service, "_collect_upstream_digest_rows", return_value=[]):
        dispatcher.build_task_prompt.return_value = "do the step"
        return asyncio.run(service._prepare_task(db, run, task, agent_id=7))


def test_two_prepared_steps_have_a_session_each_and_neither_is_the_coordinators(sessions):
    service, db, given = CoordinatorService(), MagicMock(), []

    def factory(db_session):
        given.append(db_session)
        return MagicMock(activate_agent=AsyncMock(return_value=MagicMock()))

    prepared = [_prepare(service, db, MagicMock(AgentFactory=factory)) for _ in range(2)]

    assert given == sessions and len(sessions) == 2
    assert [step["session"] for step in prepared] == sessions
    assert all(session.log == ["commit"] for session in sessions), "no transaction stays open while the model thinks"


def test_an_agent_that_cannot_start_leaves_no_session_open(sessions):
    factory = MagicMock(activate_agent=AsyncMock(side_effect=RuntimeError("no key")))
    with pytest.raises(RuntimeError):
        _prepare(CoordinatorService(), MagicMock(), MagicMock(AgentFactory=lambda db_session: factory))
    assert [session.log for session in sessions] == [["close"]]


def test_a_steps_session_is_saved_and_closed_however_its_run_ends():
    async def works():
        return "done"

    async def breaks():
        raise RuntimeError("the model failed")

    fine, broken = _Session(), _Session()
    assert asyncio.run(on_its_session(works(), fine)) == "done"
    with pytest.raises(RuntimeError):
        asyncio.run(on_its_session(breaks(), broken))
    assert fine.log == broken.log == ["commit", "close"]


def test_a_last_save_that_fails_does_not_cost_the_step_its_result():
    async def works():
        return "done"

    session = _Session(fails=True)
    assert asyncio.run(on_its_session(works(), session)) == "done"
    assert session.log == ["commit", "rollback", "close"]


def test_what_a_tool_did_is_saved_before_the_model_thinks_on():
    session = _Session()
    runtime = NS(tool_executor=NS(execute_tool=AsyncMock(return_value={"success": True})))
    saves_after_each_tool(runtime, session)

    assert asyncio.run(runtime.tool_executor.execute_tool(tool_name="t")) == {"success": True}
    assert session.log == ["commit"]


def test_a_tool_whose_work_was_not_saved_does_not_say_it_was():
    session = _Session(fails=True)
    runtime = NS(tool_executor=NS(execute_tool=AsyncMock(return_value={"success": True})))
    saves_after_each_tool(runtime, session)

    with pytest.raises(RuntimeError):
        asyncio.run(runtime.tool_executor.execute_tool(tool_name="t"))
    assert session.log == ["commit", "rollback"]


def test_an_agent_that_was_not_activated_has_no_tools_to_save():
    saves_after_each_tool(None, _Session())


def test_the_runs_read_a_copy_of_the_step_not_its_row():
    row = NS(id="step", run_id="run", title="Draft", task_type="synthesis", output="secret")
    step = without_the_row({"task": row, "agent_id": 7})
    assert step["task"] is not row
    assert vars(step["task"]) == {"id": "step", "run_id": "run", "title": "Draft", "task_type": "synthesis"}


def test_a_run_that_was_cancelled_is_an_error_result():
    assert as_a_result("t", {"status": "success"}) == {"status": "success"}
    assert as_a_result("t", asyncio.CancelledError()) == {
        "status": "error", "error": "CancelledError", "error_code": None}


def test_a_new_session_comes_back_with_what_was_prepared_on_it(sessions):
    async def prepare(session):
        return {"on": session}

    made = asyncio.run(with_own_session(prepare))
    assert made == {"session": sessions[0], "on": sessions[0]}
