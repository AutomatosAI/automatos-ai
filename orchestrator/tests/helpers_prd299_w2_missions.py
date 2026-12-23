"""PRD-299 Wave 2 (Missions): shared helpers for the tests of what a server key holding missions:write does.

A test file using these defines a module-scoped ``engine`` fixture (conftest's ``new_session`` binds to it),
as tests/test_prd299_w1_key_reads_missions.py does, and calls the route with tests/helpers_prd299.py.

- ``seed_mission``: a Mission of the test's own, in a given state, with its steps and its card;
- ``mission_row``, ``events_of``, ``missions_in``, ``steps_of``, ``step_contexts``: what the database
  holds once a call is done;
- ``stand_in_for_the_coordinator``: CI has no model provider and no notification channel, so the
  planner (first plan and replan), the semantic match signals, the day's spend guard and the
  coordinator's notifications and chat narration are stood in for, at the seams the Mission tests
  stand in at (tests/test_f155_a_widget_born_mission_is_planned_as_the_widgets.py); every call to
  the planner is recorded with the turn it ran on;
- ``set_workspace_settings``: the owner's approval policy and autonomy dial, as Settings stores them.
"""
from __future__ import annotations

import json
from types import SimpleNamespace as NS
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
from unittest.mock import AsyncMock
from uuid import UUID

from sqlalchemy import text

WRITES = ("mcp:connect", "missions:write")
READS = ("mcp:connect", "missions:read")
OWNER = "user_owner"
# What the route's calls and the seeds leave in a test's workspace, children first. A Mission's steps and
# events go with it (ON DELETE CASCADE).
TABLES = ("tool_execution_logs", "watches", "board_tasks", "orchestration_runs", "sdk_api_keys")
PLANNED = (("t1", "Draft the offer", ()), ("t2", "Agree the salary", ("t1",)))
PLAN_TOKENS = 1_000
Step = Tuple[str, str, Optional[Dict[str, Any]]]


def principal_of(key: Dict[str, Any]) -> str:
    """The principal a key's turn records (``sdk:<id>``)."""
    return f"sdk:{key['id']}"


def observed_turn() -> Tuple[bool, bool]:
    """Whether the code running now is on a server key's turn, and on any key's turn."""
    from core.security.surface import keyed_turn, server_key_turn

    return server_key_turn(), keyed_turn()


def seed_mission(new_session: Any, ws: str, state: str, *, steps: Sequence[Step] = (),
                 config: Optional[Dict[str, Any]] = None, card_seq: int = 101, **columns: Any) -> str:
    """A committed Mission of ``ws`` in ``state``, its steps (title, state, input_context) and its card; its id.
    The card's number is set past the ones the workspace's counter gives out (``card_seq``), so a card the
    coordinator numbers in the same workspace never takes it."""
    from core.models.orchestration import OrchestrationRun, OrchestrationTask

    s = new_session()
    run = OrchestrationRun(workspace_id=UUID(ws), goal=f"Hire the new head chef {card_seq}", state=state,
                           created_by=OWNER, config=dict(config or {}),
                           plan={"tasks": [{"temp_id": f"t{n}", "title": title, "sequence_number": n}
                                           for n, (title, _, _) in enumerate(steps, start=1)]}, **columns)
    s.add(run)
    s.flush()
    s.add_all([OrchestrationTask(run_id=run.id, sequence_number=n, title=title, state=step_state,
                                 input_context=dict(context or {}))
               for n, (title, step_state, context) in enumerate(steps, start=1)])
    s.execute(text(
        "INSERT INTO board_tasks (workspace_id, title, status, priority, source_type, orchestration_run_id, "
        "workspace_seq, created_by_type, created_by_id) VALUES (CAST(:w AS uuid), :t, 'in_progress', 'medium', "
        "'orchestration', CAST(:r AS uuid), :n, 'user', :o)"),
        {"w": ws, "t": run.goal, "r": str(run.id), "n": card_seq, "o": OWNER})
    run_id = str(run.id)
    s.commit()
    s.close()
    return run_id


def mission_row(new_session: Any, run_id: str) -> Any:
    """The Mission as the database holds it now: id, state, created_by, config, plan, goal."""
    s = new_session()
    try:
        row = s.execute(text("SELECT id, state, created_by, config, plan, goal FROM orchestration_runs "
                             "WHERE id = CAST(:r AS uuid)"), {"r": str(run_id)}).mappings().first()
        return NS(**dict(row)) if row else None
    finally:
        s.close()


def missions_in(new_session: Any, ws: str) -> List[Any]:
    """Every Mission of ``ws``, oldest first."""
    s = new_session()
    try:
        ids = s.execute(text("SELECT id FROM orchestration_runs WHERE workspace_id = CAST(:w AS uuid) "
                             "ORDER BY created_at"), {"w": ws}).scalars().all()
    finally:
        s.close()
    return [mission_row(new_session, str(run_id)) for run_id in ids]


def steps_of(new_session: Any, run_id: str) -> List[Tuple[str, str]]:
    """Each step of the Mission (title, state), in order."""
    s = new_session()
    try:
        rows = s.execute(text("SELECT title, state FROM orchestration_tasks WHERE run_id = CAST(:r AS uuid) "
                              "ORDER BY sequence_number"), {"r": str(run_id)}).all()
        return [(title, state) for title, state in rows]
    finally:
        s.close()


def step_ids(new_session: Any, run_id: str) -> List[str]:
    """Each step's id, in order."""
    s = new_session()
    try:
        return [str(step_id) for step_id in s.execute(text(
            "SELECT id FROM orchestration_tasks WHERE run_id = CAST(:r AS uuid) ORDER BY sequence_number"),
            {"r": str(run_id)}).scalars().all()]
    finally:
        s.close()


def step_contexts(new_session: Any, run_id: str) -> List[Dict[str, Any]]:
    """Each step's input_context, in order."""
    s = new_session()
    try:
        return [dict(context or {}) for context in s.execute(text(
            "SELECT input_context FROM orchestration_tasks WHERE run_id = CAST(:r AS uuid) ORDER BY sequence_number"),
            {"r": str(run_id)}).scalars().all()]
    finally:
        s.close()


def events_of(new_session: Any, run_id: str) -> List[Tuple[str, str, Optional[str]]]:
    """Each event of the Mission (event_type, actor_type, actor_id). One call's events share their time, so
    read them as a set."""
    s = new_session()
    try:
        rows = s.execute(text("SELECT event_type, actor_type, actor_id FROM orchestration_events "
                              "WHERE run_id = CAST(:r AS uuid)"), {"r": str(run_id)}).all()
        return [(event_type, actor_type, actor_id) for event_type, actor_type, actor_id in rows]
    finally:
        s.close()


def set_workspace_settings(new_session: Any, ws: str, settings: Dict[str, Any]) -> None:
    """The owner's workspace settings (``approval_policy``, ``autonomy``), as Settings stores them."""
    s = new_session()
    s.execute(text("UPDATE workspaces SET settings = CAST(:s AS jsonb) WHERE id = CAST(:w AS uuid)"),
              {"s": json.dumps(settings), "w": ws})
    s.commit()
    s.close()


def planned(titles: Iterable[Tuple[str, str, Sequence[str]]] = PLANNED) -> Any:
    """A plan, as the planner answers one: each (temp_id, title, upstream temp_ids)."""
    from core.models.orchestration_enums import TaskType
    from modules.coordination.planner import DecompositionResult, PlannedDependency, PlannedTask

    tasks = [PlannedTask(temp_id=temp_id, title=title, description=f"{title}.", agent_role="writer",
                         sequence_number=n, task_type=TaskType.LLM_GENERATION.value, verification_criteria=[],
                         required_tools=[], dependencies=list(upstream))
             for n, (temp_id, title, upstream) in enumerate(titles, start=1)]
    edges = [PlannedDependency(from_task_temp_id=up, to_task_temp_id=task.temp_id)
             for task in tasks for up in task.dependencies]
    return DecompositionResult(tasks=tasks, dependencies=edges, token_estimate=PLAN_TOKENS)


def stand_in_for_the_coordinator(monkeypatch: Any) -> List[Dict[str, Any]]:
    """Stand in where CI has no provider or channel (see the module); the planner's calls, each with the
    turn it ran on (``turn``) and what it was given."""
    import services.coordinator_service as coordinator
    from modules.coordination.agent_matcher import AgentMatcher
    from modules.coordination.planner import MissionPlanner

    seen: List[Dict[str, Any]] = []

    async def _decompose(**kwargs: Any) -> Any:
        seen.append({"turn": observed_turn(), "call": "decompose", **kwargs})
        return planned()

    async def _replan(**kwargs: Any) -> Any:
        seen.append({"turn": observed_turn(), "call": "replan", **kwargs})
        return planned((("r1", "Agree the salary again", ()),))

    monkeypatch.setattr(MissionPlanner, "decompose", _decompose)
    monkeypatch.setattr(MissionPlanner, "replan", _replan)
    monkeypatch.setattr(AgentMatcher, "compute_signals_for_tasks", AsyncMock(return_value={}))
    monkeypatch.setattr("services.daily_spend_guard.refuse_new_work", lambda *a, **k: None)
    monkeypatch.setattr(coordinator, "_dispatch_mission_event", AsyncMock())
    monkeypatch.setattr(coordinator, "_narrate_run_terminal", lambda *a, **k: None)
    return seen


__all__ = ["OWNER", "PLANNED", "PLAN_TOKENS", "READS", "TABLES", "WRITES", "events_of", "mission_row",
           "missions_in", "observed_turn", "planned", "principal_of", "seed_mission", "set_workspace_settings",
           "stand_in_for_the_coordinator", "step_contexts", "step_ids", "steps_of"]
