"""A heartbeat run that fails on an exception stores one fixed sentence for its check, never the exception's text.

Members read a run's stored checks through the heartbeat routes (``services.heartbeat_history``), so an agent's
tick and the orchestrator's store ``error``, ``exec_error`` and ``llm_error`` with the sentence for their kind
(``services.heartbeat_outcome.FAILED_CHECK_SAYS``); the exception itself goes to the server log only. An agent
run that answers a failure keeps the sentence the factory worded for the owner.

PURE: the real ticks, with the session, the factory and the store, notify and report steps as stand-ins.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace as NS

import pytest

from services import heartbeat_service
from services.heartbeat_outcome import MODEL_UNREACHED, RUN_FAILED, TICK_STOPPED
from services.heartbeat_service import HeartbeatService

WS = "11111111-1111-4111-8111-111111111111"
RAW = "connection to 10.0.0.9:5432 refused for user automatos"
FOR_THE_OWNER = "This workspace is out of credit, so the run did not start."  # as the factory words a failure
AGENT = NS(configuration={}, name="Baker")


class _Session:
    """The tick's session: finds the agent, or fails on its first query."""

    def __init__(self, fails: bool) -> None:
        self.fails = fails

    def query(self, _model):
        if self.fails:
            raise RuntimeError(RAW)
        return NS(get=lambda _agent_id: AGENT)

    def close(self) -> None:
        return None


def _factory(outcome):
    class _Factory:
        def __init__(self, db_session=None) -> None:
            self.db = db_session

        async def execute_with_prompt(self, **_kwargs):
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

    return _Factory


async def _nothing(*_args, **_kwargs):
    return None


async def _within_hours(*_args, **_kwargs):
    return True


def _service(monkeypatch, stored):
    async def store(result):
        stored.append(result)
        return 1

    service = HeartbeatService()
    service._trial_skip = lambda _ws: None
    service._is_within_active_hours = _within_hours
    service._store_heartbeat_result = store
    service._dispatch_heartbeat_notification = _nothing
    service._auto_create_report = _nothing
    service._auto_create_orchestrator_report = _nothing
    monkeypatch.setattr(heartbeat_service, "agent_pause_refusal", lambda _db, _agent: None)
    monkeypatch.setattr("core.services.auto_cadence.build_cadence_block", lambda _config: "")
    return service


def _agent_tick(monkeypatch, *, session_fails=False, outcome=None):
    stored = []
    service = _service(monkeypatch, stored)
    monkeypatch.setattr("core.database.database.SessionLocal", lambda: _Session(session_fails))
    monkeypatch.setattr("modules.agents.factory.agent_factory.AgentFactory", _factory(outcome))
    result = asyncio.run(service._agent_tick(7, WS, {"force_run": True}))
    assert stored == [result]
    return result


def test_an_agents_run_that_raised_stores_the_run_failed_sentence_as_a_failed_run(monkeypatch):
    result = _agent_tick(monkeypatch, outcome=RuntimeError(RAW))
    assert result["status"] == "error"  # a factory that raised is a failed run too, never a success
    assert result["findings"] == [{"check": "exec_error", "detail": RUN_FAILED}]
    assert RAW not in repr(result)


def test_an_agents_run_that_answers_a_failure_keeps_the_factorys_sentence(monkeypatch):
    result = _agent_tick(monkeypatch, outcome={"status": "error", "error": FOR_THE_OWNER})
    assert result["status"] == "error"
    assert result["findings"] == [{"check": "exec_error", "detail": FOR_THE_OWNER}]


def test_an_agent_its_module_paused_answers_that_it_was_skipped_and_why(monkeypatch):
    why = "This agent is paused: its module is off."
    stored = []
    service = _service(monkeypatch, stored)
    monkeypatch.setattr(heartbeat_service, "agent_pause_refusal", lambda _db, _agent: why)
    monkeypatch.setattr("core.database.database.SessionLocal", lambda: _Session(False))
    result = asyncio.run(service._agent_tick(7, WS, {"force_run": True}))
    assert result["status"] == "skipped" and result["findings"] == [{"check": "paused", "detail": why}]
    assert stored == [] and service._running_ticks == {}


def test_an_agents_tick_that_stops_on_an_error_stores_the_stopped_sentence(monkeypatch):
    result = _agent_tick(monkeypatch, session_fails=True)
    assert result["status"] == "error"
    assert result["findings"] == [{"check": "error", "detail": TICK_STOPPED}]
    assert RAW not in repr(result)


@pytest.mark.parametrize("shallow_fails", [False, True])
def test_the_orchestrators_failed_checks_store_their_sentences(monkeypatch, shallow_fails):
    stored = []
    service = _service(monkeypatch, stored)
    monkeypatch.setattr("consumers.chatbot.personality.load_orchestrator_settings", lambda _ws: {})

    async def model_unreached(*_args, **_kwargs):
        raise RuntimeError(RAW)

    service._orchestrator_tick_llm = model_unreached
    service._orchestrator_tick_shallow = model_unreached if shallow_fails else _nothing
    result = asyncio.run(service._orchestrator_tick(WS, {"force_run": True}))
    expected = [{"check": "llm_error", "detail": MODEL_UNREACHED}]
    if shallow_fails:
        expected.append({"check": "error", "detail": TICK_STOPPED})
    assert result["findings"] == expected and result["status"] == ("error" if shallow_fails else "success")
    assert stored == [result] and RAW not in repr(result)


def test_a_failed_runs_error_message_names_its_exec_error():
    from datetime import datetime

    from services.heartbeat_history import run_entry

    row = NS(id=1, status="error", findings=[{"check": "exec_error", "detail": RUN_FAILED}], actions_taken=[],
             tokens_used=0, cost=0, created_at=datetime(2026, 12, 11, 9, 0))
    assert run_entry(row)["error_message"] == RUN_FAILED


def test_a_runs_times_say_they_are_utc():
    from datetime import datetime

    from services.heartbeat_history import run_entry

    row = NS(id=1, status="success", findings=[], actions_taken=[], tokens_used=0, cost=0,
             created_at=datetime(2026, 12, 11, 9, 0))
    run = run_entry(row)
    assert {run["created_at"], run["started_at"], run["completed_at"]} == {"2026-12-11T09:00:00+00:00"}
    row.created_at = None
    assert run_entry(row)["created_at"] is None
