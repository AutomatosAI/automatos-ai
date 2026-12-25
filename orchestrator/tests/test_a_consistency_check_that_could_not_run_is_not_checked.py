"""A Mission's last check that could not run is recorded as not checked, never as passed.

The check reads the steps' outputs against each other. When its model failed on every try it was recorded as passed,
and later agents read "passed" in the Mission's memory. The Mission still completes.
"""
from __future__ import annotations

import asyncio
import logging

import pytest

from config import Config
from core.models.orchestration import OrchestrationEvent
from core.models.orchestration_enums import EventType, RunState, TaskState
from core.services import mission_memory_service
from tests.test_f247_a_mission_out_of_credit_pauses_and_resumes import mission  # noqa: F401 -- a fixture
from tests.test_prd307_w1_checks_wait_realdb import _finished, judge  # noqa: F401 -- a fixture


@pytest.fixture
def completes(mission, judge, monkeypatch):  # noqa: F811
    """Completes the Mission, both its steps verified, with the checking model raising ``stop``."""
    import services.coordinator_service as coordinator

    async def nothing(*_args, **_kwargs):
        return None

    monkeypatch.setattr(coordinator, "_dispatch_mission_event", nothing)
    monkeypatch.setattr(coordinator, "_store_mission_memory_safe", nothing)
    monkeypatch.setattr(mission_memory_service, "get_unified_memory_service", lambda: None)
    monkeypatch.setattr(Config, "COORDINATOR_CONSISTENCY_CHECK", True)

    def _go(stop):
        judge.stop = stop
        _finished(mission, TaskState.VERIFIED, TaskState.VERIFIED)
        mission.run.state = RunState.VERIFYING.value
        mission.db.flush()
        asyncio.run(coordinator.CoordinatorService()._complete_verified_run(mission.db, mission.run))
        mission.db.flush()
        mission.db.refresh(mission.run)   # what was saved, not what this session still holds
        return mission

    return _go


def _event(done):
    return done.db.query(OrchestrationEvent).filter(
        OrchestrationEvent.run_id == done.run.id,
        OrchestrationEvent.event_type == EventType.CONSISTENCY_CHECKED.value).one().payload


def _remembered(done):
    return mission_memory_service.MissionMemoryService(db=done.db)._build_narrative(done.run, "completed", None)


def test_a_check_that_could_not_run_says_so_everywhere_and_the_mission_completes(completes, caplog):
    with caplog.at_level(logging.INFO, logger="services.coordinator_service"):
        done = completes(RuntimeError("upstream connect error"))

    assert done.run.state == RunState.COMPLETED.value
    kept = done.run.output_summary["consistency"]
    assert (kept["passed"], kept["score"], kept["issues"]) == (None, None, [])
    assert kept["reasoning"].startswith("Not checked:")
    event = _event(done)
    assert event["passed"] is None and event["reasoning"] == kept["reasoning"]
    assert "consistency=not checked" in caplog.text
    remembered = _remembered(done)
    assert "Consistency: not checked" in remembered and "passed=" not in remembered


def test_a_check_that_ran_keeps_its_verdict(completes, caplog):
    with caplog.at_level(logging.INFO, logger="services.coordinator_service"):
        done = completes(None)

    assert done.run.state == RunState.COMPLETED.value
    assert done.run.output_summary["consistency"]["passed"] is True and _event(done)["passed"] is True
    assert "consistency=pass" in caplog.text
    assert "Consistency: passed=True score=1.0" in _remembered(done)
