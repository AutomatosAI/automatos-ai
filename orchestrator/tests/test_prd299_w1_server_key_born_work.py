"""PRD-299 wave 1: work a server key's turn starts keeps the key's mark when it runs later.

A mission's tasks and a playbook's steps run later, outside the turn that started
them (the coordinator tick, the playbook engine's task). Unmarked, they would run
with the owner's full standing: an admin, autonomous, Auto's hierarchy bypass, the
owner's approval policy. Work a server key's turn starts is stamped with the key's
origin (core.security.surface.stamp_origin) and runs under the server key's mark and
scopes again (origin_surface), retries and reruns too (origin_of). Wherever
widget-born work is held back (a Claude Code session, the workspace's memory), so is
work a server key started (key_born).

The patterns are tests/test_f155_widget_born_work_carries_its_origin.py and
tests/test_f155_widget_born_work_remembers_as_a_widget_turn.py.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

SCOPES = ("mcp:connect", "missions:read", "playbooks:read")
KEY_ORIGIN = {"origin_surface": "server_key", "origin_scopes": sorted(SCOPES)}
KEY_TURN = (True, True, frozenset(SCOPES))
NO_TURN = (False, False, frozenset())


def _server_key():
    from core.security.surface import SERVER_KEY, turn_surface

    return turn_surface(SERVER_KEY, SCOPES)


def _observed_turn():
    from core.security.surface import keyed_turn, server_key_scopes, server_key_turn

    return server_key_turn(), keyed_turn(), server_key_scopes()


def test_a_server_key_born_missions_task_runs_under_the_keys_mark():
    from services.coordinator_service import CoordinatorService

    seen = []

    async def _execute(**kwargs):
        seen.append(_observed_turn())
        return {"status": "success"}

    factory = NS(execute_with_prompt=_execute)
    task = NS(id=uuid4())
    service = CoordinatorService()
    asyncio.run(service._run_agent_io(factory, 7, "do it", task, [], origin=KEY_ORIGIN))
    asyncio.run(service._run_agent_io(factory, 7, "do it", task, [], origin={}))
    assert seen == [KEY_TURN, NO_TURN]


def test_a_server_key_born_missions_task_never_runs_on_a_claude_code_session():
    from services.coordinator_service import WIDGET_SESSION_REFUSAL, CoordinatorService

    service = CoordinatorService()
    service._run_cli_ticket = AsyncMock(return_value={"status": "success"})
    prepared = {"cli_agent": True, "task": NS(id=uuid4()), "prompt": "p", "agent_id": 7, "workspace_id": uuid4(),
                "run_id": uuid4(), "mode_caps": {}}
    assert asyncio.run(service._task_io({**prepared, "origin": KEY_ORIGIN})) == {
        "status": "error", "error": WIDGET_SESSION_REFUSAL}
    service._run_cli_ticket.assert_not_awaited()
    assert asyncio.run(service._task_io({**prepared, "origin": {}})) == {"status": "success"}


def test_a_server_key_turns_playbook_run_records_its_origin(monkeypatch):
    from modules.tools.discovery import handlers_playbooks as playbooks

    added = []
    db = MagicMock()
    db.add.side_effect = added.append
    db.query.return_value.filter.return_value.filter.return_value.first.return_value = NS(id=79, name="Key reply")
    monkeypatch.setattr("services.concurrency_guard.check_concurrency", AsyncMock(return_value=NS(allowed=True)))
    monkeypatch.setattr("modules.tools.discovery.handlers_watches.auto_create_watch", lambda *a, **k: None)
    monkeypatch.setattr("services.playbook_engine.get_playbook_engine", lambda: NS(launch=MagicMock()))

    with _server_key():
        asyncio.run(playbooks.execute_playbook(db, uuid4(), {"playbook_id": 79}))
    asyncio.run(playbooks.execute_playbook(db, uuid4(), {"playbook_id": 79}))
    assert [row.execution_metadata for row in added] == [KEY_ORIGIN, None]


def _run_steps(monkeypatch, execution_metadata):
    from tests.helpers_playbook_run import done, run_playbook

    steps, after = [], []
    run_playbook(monkeypatch, outcomes=[done("Listed."), done("Sent.")], step_seconds=1, exec_config={},
                 execution_metadata=execution_metadata, on_step=lambda _kwargs: steps.append(_observed_turn()),
                 after_run=lambda: after.append(_observed_turn()))
    return steps, after


def test_a_server_key_born_playbook_runs_its_steps_under_the_keys_mark(monkeypatch):
    assert _run_steps(monkeypatch, {"execution_type": "recipe_direct", **KEY_ORIGIN}) == (
        [KEY_TURN, KEY_TURN], [NO_TURN])  # and the mark ends with the run
    assert _run_steps(monkeypatch, {}) == ([NO_TURN, NO_TURN], [NO_TURN])


def test_a_server_key_born_playbook_step_never_runs_on_a_claude_code_session(monkeypatch):
    from api import recipe_executor as rex
    from services import cli_ticket_lane as lane

    ticket = AsyncMock(return_value={"status": "success"})
    monkeypatch.setattr(lane, "is_cli_agent", lambda db, agent_id: True)
    monkeypatch.setattr(lane, "run_cli_ticket_and_wait", ticket)
    with _server_key():
        refused = asyncio.run(rex._execute_step(MagicMock(), NS(id=7), "Draft the reply.", uuid4(), max_iterations=1))
    assert (refused["status"], refused["error"]) == ("error", rex.WIDGET_SESSION_REFUSAL)
    ticket.assert_not_awaited()


def test_a_rerun_of_a_server_key_born_playbook_run_keeps_the_keys_origin():
    from core.security.surface import key_born
    from services.watch_rerun import create_rerun_execution

    recipe = NS(id=79, steps=[{}, {}])

    def rerun(metadata):
        original = NS(execution_id="exec-120", workspace_id=uuid4(), input_data={"ask": "hi"}, attempt_count=1,
                      execution_metadata=metadata)
        return create_rerun_execution(MagicMock(), recipe, original).execution_metadata

    keyed = rerun({"execution_type": "recipe_direct", **KEY_ORIGIN})
    assert {key: keyed.get(key) for key in KEY_ORIGIN} == KEY_ORIGIN
    assert not key_born(rerun({"execution_type": "recipe_direct"}))


def test_a_server_key_born_missions_summary_is_not_remembered(monkeypatch):
    """A server key's own turn stores no memory (PRD-274); neither does the work it starts."""
    from services import coordinator_service

    stored = []

    class _Memory:
        def __init__(self, db):
            pass

        async def store_mission_summary(self, **kwargs):
            stored.append(kwargs)

    monkeypatch.setattr("core.services.mission_memory_service.MissionMemoryService", _Memory)

    def summarise(config):
        db = MagicMock()
        db.get.return_value = NS(config=config)
        asyncio.run(coordinator_service._store_mission_memory_safe(db, uuid4(), outcome="completed"))

    summarise(KEY_ORIGIN)
    assert stored == []
    summarise({})
    assert len(stored) == 1
