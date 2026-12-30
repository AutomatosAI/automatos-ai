"""Start a run. The version of the file and the agent of each agent step are fixed here, and do not change during the run."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Mapping, Optional
from uuid import UUID

from sqlalchemy.orm import Session

from config import config
from core.models.core import Agent
from core.models.orchestration import OrchestrationRun
from core.models.orchestration_enums import ActorType, EventType, RunState
from core.models.workflow_definitions import WorkflowDefinition, WorkflowRun, WorkflowVersion
from core.workspaces.audit import AuditService
from services.orchestration_board_bridge import create_mission_board_task
from services.orchestration_state import emit_event, transition_run
from services.pdlc.approvals import get_approval_policy
from services.workflow_engine import confirm, repeat, store, words
from services.workflow_engine.agents import ACTIVE, cannot_take_a_step
from services.workflow_engine.checks import checks_here
from services.workflow_engine.checks.composio_actions import validate_step_account_policy
from services.workflow_engine.format import BadWorkflow, parse
from services.workflow_engine.format.errors import WrongType
from services.workflow_engine.format.kinds import TIME, as_time, fit
from services.workflow_engine.format.spec import AT_ONCE, Body
from services.workflow_engine.format.values import fill
from services.workflow_engine.marks import ACTOR, KEY, resource
from services.workflow_engine.origin import module_is_off


NOT_YET = ("Version {version} changes something outside, or takes the place of one that does, so a second person has to say that it may "
           "run first. They do that on the workflow's page.")
REPLACED = "Version {version} was replaced by version {latest}, which may run. Start that one."


class CannotStart(ValueError):
    """The run was not made. The message says why, for the person who tried."""


@dataclass(frozen=True)
class Starter:
    """The person who starts it, by ``users.id``, and as a Mission names who made it."""

    person: int
    created_by: str


@dataclass(frozen=True)
class Because:
    """What started it, when no person did. ``key`` is the same for the same thing, which then starts one run and not two."""

    start_id: UUID
    key: Optional[str]
    why: Mapping[str, Any]


def start(
    db: Session, workspace_id: UUID, definition_id: UUID, facts: Mapping[str, Any], by: Starter, *,
    version: Optional[int] = None, because: Optional[Because] = None,
) -> WorkflowRun:
    """Make the run and the Mission that carries it. The caller commits, and the engine moves it from there."""
    found = store.definition(db, workspace_id, definition_id)
    if found.archived_at is not None:
        raise CannotStart(f"{found.title} is archived. Restore it to run it.")
    if (why := module_is_off(db, found)) is not None:
        raise CannotStart(why)
    checks = checks_here(db, workspace_id)
    saved = _version(db, found, version)
    try:
        body = parse(saved.source, checks).body  # by today's rules, because nothing is under way yet
    except BadWorkflow as problem:
        raise CannotStart(f"This workflow has to be saved again first, because what a file needs has changed since. {problem}") from problem
    if confirm.waits(saved, body, checks):
        raise CannotStart(NOT_YET.format(version=saved.version))
    for step in repeat.iter_all_steps(body):
        if err := validate_step_account_policy(db, workspace_id, step, definition_id=found.id):
            raise CannotStart(err)
    given = _facts(body, facts)
    agents = _agents(db, workspace_id, body)
    policy_info = get_approval_policy(db, workspace_id)
    initial_policy = policy_info["policy"]
    policy_snapshot = {
        "policy": initial_policy,
        "is_default": bool(policy_info["is_default"]),
        "org_lock": policy_info["org_lock"],
    }
    run = WorkflowRun(workspace_id=workspace_id, definition_id=found.id, version=saved.version, title=found.title,
                      about=_about(body, given), facts=given, agents=agents, started_by=by.person,
                      started_at=datetime.now(timezone.utc),
                      record={"approval_policy": initial_policy, "approval_policy_snapshot": policy_snapshot},
                      **({"start_id": because.start_id, "start_key": because.key, "because": dict(because.why)} if because else {}))
    db.add(run)
    db.flush()
    run.mission_id = _mission(db, run, saved, _agents_at_once(body), by).id
    AuditService(db).add(workspace_id, by.person, "workflow_run:started", **resource(run),
                         details={"version": saved.version, "digest": saved.digest, "facts": given, **({"by_itself": dict(because.why)} if because else {})})
    db.flush()
    return run


def _about(body: Body, given: Mapping[str, Any]) -> str:
    """What this run is called. It is read by people, so a time in it is written as they write one."""
    said = {name: words.moment(as_time(value)) if body["facts"][name] == TIME else value for name, value in given.items()}
    return str(fill(body["about"], said))


def _version(db: Session, found: WorkflowDefinition, number: Optional[int]) -> WorkflowVersion:
    """The one asked for, or else the latest that may run. When none may, the latest, and ``start`` says what it waits for."""
    latest = store.may_run(db, found)
    if number and latest is not None and number < latest.version:  # it may ask for less than the one that took its place
        raise CannotStart(REPLACED.format(version=number, latest=latest.version))
    return store.version(db, found, number) if number else latest or store.version(db, found)


def _facts(body: Body, given: Mapping[str, Any]) -> Dict[str, Any]:
    wanted = body["facts"]
    if missing := [name for name in wanted if given.get(name) in (None, "")]:
        raise CannotStart(f"This is missing: {', '.join(missing)}.")
    if unknown := [name for name in given if name not in wanted]:
        raise CannotStart(f"This workflow has no {unknown[0]}.")
    try:
        return {name: fit(given[name], kind, name) for name, kind in wanted.items()}
    except WrongType as problem:
        raise CannotStart(f"{problem}.") from problem


def _agents(db: Session, workspace_id: UUID, body: Body) -> Dict[str, int]:
    """The agent of each agent step (including ``repeat.body``). A name has to mean exactly one active agent here."""
    named = {step["id"]: step["agent"] for step in repeat.iter_all_steps(body) if "agent" in step}
    if not named:
        return {}
    here: Dict[str, List[Agent]] = {}
    for agent in db.query(Agent).filter(Agent.workspace_id == workspace_id, Agent.status == ACTIVE):
        here.setdefault(agent.name.strip().lower(), []).append(agent)
    seen_missing: Dict[str, str] = {}
    for name in named.values():
        key = name.strip().lower()
        if not here.get(key) and key not in seen_missing:
            seen_missing[key] = name
    missing = list(seen_missing.values())
    if len(missing) == 1:
        raise CannotStart(f"There is no active agent called {missing[0]} here.")
    if len(missing) > 1:
        raise CannotStart(f"There are no active agents called {', '.join(missing)} here.")
    return {step: _the_one(name, here.get(name.strip().lower(), [])) for step, name in named.items()}


def _the_one(name: str, found: List[Agent]) -> int:
    if not found:
        raise CannotStart(f"There is no active agent called {name} here.")
    if len(found) > 1:
        raise CannotStart(f"{len(found)} active agents are called {name}. Rename one of them.")
    if why := cannot_take_a_step(found[0], name):
        raise CannotStart(f"{why}. Use an agent that runs here.")
    return int(found[0].id)


def _agents_at_once(body: Body) -> int:
    """How many agents this workflow could have at work together. A step for each thing in a list has several."""
    return sum(step.get("at_once", AT_ONCE) if "for_each" in step else 1 for step in repeat.iter_all_steps(body) if "agent" in step)


def _mission(db: Session, run: WorkflowRun, version: WorkflowVersion, agents: int, by: Starter) -> OrchestrationRun:
    """The Mission underneath. It has no steps yet: each agent step is added when its turn comes."""
    mission = OrchestrationRun(
        workspace_id=run.workspace_id, goal=f"{run.title}: {run.about}", created_by=by.created_by,
        # No model checks an agent step or the end of the run, and nothing is saved from it as a document.
        config={KEY: {"run": str(run.id), "definition": str(run.definition_id), "version": version.version},
                "skip_verification": True, "output_ingest": "skipped_workflow"},
        state=RunState.PENDING.value, state_type="initial", max_retries=config.COORDINATOR_MAX_TASK_RETRIES,
        max_concurrent=max(1, min(agents, config.WORKFLOW_AGENTS_AT_ONCE)))
    db.add(mission)
    db.flush()
    emit_event(db=db, run_id=mission.id, event_type=EventType.RUN_CREATED,
               actor_type=ActorType.SYSTEM if run.because else ActorType.HUMAN, actor_id=by.created_by,
               payload={"goal": mission.goal[:500], KEY: str(run.id)})
    card = create_mission_board_task(db, mission)
    if card is not None:
        card.title, card.sla_deadline = f"Workflow: {mission.goal[:200]}", None
        card.planning_data = {**(card.planning_data or {}), KEY: str(run.id)}
    for state in (RunState.PLANNING, RunState.RUNNING):
        transition_run(db, mission, state, ActorType.COORDINATOR, ACTOR, reason="The plan is the workflow's file")
    return mission
