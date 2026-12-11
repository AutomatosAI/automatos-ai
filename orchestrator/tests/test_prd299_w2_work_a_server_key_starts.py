"""PRD-299 wave 2: work a server key's turn starts that runs later is the workspace's own.

A ticket's run, a Playbook's run and a Mission's tasks run later, outside the turn that started
them. Wave 1 ran that work under the key's mark and scopes again. The owner's decision for wave 2
(PRD-299 section 5.4, "Later work") is the rule the key's REST routes already follow (PRD-274): the
work runs as the workspace's own agents, it is recorded as started by the key, and what the key gave
it is never read as the owner's words. So:

- a server key's turn stamps no origin on the work it starts (core.security.surface.stamp_origin),
  and a config that claims a server key's origin runs under no mark (origin_surface, origin_of);
- a task the turn starts for later work is started with no mark (as_the_workspaces_own), while a
  task the turn starts for its own call keeps the key's mark;
- the turn names its key (server_key_principal), so the handlers that start work record it;
- a widget turn's later work keeps its mark, as before
  (tests/test_f155_widget_born_work_carries_its_origin.py);
- what runs on the key's own turn is still held as a visitor's is: a Playbook's step run there is
  never handed to a Claude Code session.

How each category records the key is in that category's own test file.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

SCOPES = ("mcp:connect", "missions:write", "playbooks:execute")
KEY = "sdk:00000000-0000-4000-8000-000000000299"
CLAIMED_ORIGIN = {"origin_surface": "server_key", "origin_scopes": sorted(SCOPES)}
KEY_TURN = (True, True, frozenset(SCOPES))
NO_TURN = (False, False, frozenset())


def _server_key():
    from core.security.surface import SERVER_KEY, turn_surface

    return turn_surface(SERVER_KEY, SCOPES, key=KEY)


def _observed_turn():
    from core.security.surface import keyed_turn, server_key_scopes, server_key_turn

    return server_key_turn(), keyed_turn(), server_key_scopes()


def test_the_turn_names_its_key_and_no_other_turn_does():
    from core.security.surface import SERVER_KEY, WIDGET, server_key_principal, turn_surface

    assert server_key_principal() is None
    with _server_key():
        assert server_key_principal() == KEY
    with turn_surface(SERVER_KEY, SCOPES):
        assert server_key_principal() is None  # a turn entered without its key names none
    with turn_surface(WIDGET, ("chat",), key=KEY):
        assert server_key_principal() is None  # a widget's turn is never a server key's
    assert server_key_principal() is None


def test_a_config_that_claims_a_server_keys_origin_runs_under_no_mark():
    from core.security.surface import origin_of, origin_surface, widget_born

    assert origin_of(CLAIMED_ORIGIN) == {} and not widget_born(CLAIMED_ORIGIN)
    with origin_surface(CLAIMED_ORIGIN):
        assert _observed_turn() == NO_TURN


def test_a_task_started_for_later_work_carries_no_mark_and_the_turns_own_task_keeps_it():
    from core.security.surface import as_the_workspaces_own

    async def _observe():
        return _observed_turn()

    async def _turn():
        with _server_key():
            own = asyncio.create_task(_observe())
            with as_the_workspaces_own():
                inside = _observed_turn()
                later = asyncio.create_task(_observe())
            after = _observed_turn()
        return await own, inside, await later, after

    assert asyncio.run(_turn()) == (KEY_TURN, NO_TURN, NO_TURN, KEY_TURN)


def test_a_widget_turns_later_work_keeps_its_mark():
    from core.security.surface import WIDGET, as_the_workspaces_own, turn_surface, widget_turn

    async def _observe():
        return widget_turn()

    async def _turn():
        with turn_surface(WIDGET, ("chat",)):
            with as_the_workspaces_own():
                return widget_turn(), await asyncio.create_task(_observe())

    assert asyncio.run(_turn()) == (True, True)


def test_outside_any_turn_the_block_runs_as_it_is():
    from core.security.surface import as_the_workspaces_own

    with as_the_workspaces_own():
        assert _observed_turn() == NO_TURN


def test_a_missions_task_runs_under_no_mark_whatever_its_config_claims():
    from services.coordinator_service import CoordinatorService

    seen = []

    async def _execute(**kwargs):
        seen.append(_observed_turn())
        return {"status": "success"}

    factory = NS(execute_with_prompt=_execute)
    task = NS(id=uuid4())
    service = CoordinatorService()
    asyncio.run(service._run_agent_io(factory, 7, "do it", task, [], origin=CLAIMED_ORIGIN))
    asyncio.run(service._run_agent_io(factory, 7, "do it", task, [], origin={}))
    assert seen == [NO_TURN, NO_TURN]


def test_a_missions_task_for_a_session_agent_is_filed_whatever_its_config_claims():
    from services.coordinator_service import CoordinatorService

    service = CoordinatorService()
    service._run_cli_ticket = AsyncMock(return_value={"status": "success"})
    prepared = {"cli_agent": True, "task": NS(id=uuid4()), "prompt": "p", "agent_id": 7, "workspace_id": uuid4(),
                "run_id": uuid4(), "mode_caps": {}}
    assert asyncio.run(service._task_io({**prepared, "origin": CLAIMED_ORIGIN})) == {"status": "success"}
    service._run_cli_ticket.assert_awaited_once()


def _run_steps(monkeypatch, execution_metadata):
    from tests.helpers_playbook_run import done, run_playbook

    steps, after = [], []
    run_playbook(monkeypatch, outcomes=[done("Listed."), done("Sent.")], step_seconds=1, exec_config={},
                 execution_metadata=execution_metadata, on_step=lambda _kwargs: steps.append(_observed_turn()),
                 after_run=lambda: after.append(_observed_turn()))
    return steps, after


def test_a_playbook_run_runs_its_steps_under_no_mark_whatever_its_metadata_claims(monkeypatch):
    assert _run_steps(monkeypatch, {"execution_type": "recipe_direct", **CLAIMED_ORIGIN}) == (
        [NO_TURN, NO_TURN], [NO_TURN])
    assert _run_steps(monkeypatch, {}) == ([NO_TURN, NO_TURN], [NO_TURN])


def test_a_rerun_carries_no_origin_a_server_key_claimed():
    from core.security.surface import ORIGIN_SCOPES, ORIGIN_SURFACE
    from services.watch_rerun import create_rerun_execution

    recipe = NS(id=79, steps=[{}, {}])
    original = NS(execution_id="exec-120", workspace_id=uuid4(), input_data={"ask": "hi"}, attempt_count=1,
                  execution_metadata={"execution_type": "recipe_direct", **CLAIMED_ORIGIN})
    rerun = create_rerun_execution(MagicMock(), recipe, original).execution_metadata
    assert ORIGIN_SURFACE not in rerun and ORIGIN_SCOPES not in rerun


def test_a_playbook_step_on_the_keys_own_turn_never_runs_on_a_claude_code_session(monkeypatch):
    """What runs on the key's own turn is held as a visitor's is; only later work is the workspace's."""
    from api import recipe_executor as rex
    from services import cli_ticket_lane as lane

    ticket = AsyncMock(return_value={"status": "success"})
    monkeypatch.setattr(lane, "is_cli_agent", lambda db, agent_id: True)
    monkeypatch.setattr(lane, "run_cli_ticket_and_wait", ticket)
    with _server_key():
        refused = asyncio.run(rex._execute_step(MagicMock(), NS(id=7), "Draft the reply.", uuid4(), max_iterations=1))
    assert (refused["status"], refused["error"]) == ("error", rex.WIDGET_SESSION_REFUSAL)
    ticket.assert_not_awaited()


def test_a_mission_with_a_claimed_origin_is_remembered_as_any_other(monkeypatch):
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

    summarise(CLAIMED_ORIGIN)
    summarise({})
    assert len(stored) == 2
