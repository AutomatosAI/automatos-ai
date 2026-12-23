"""Testing a draft of a workspace's own prompt against the words in use (PRD-307 §4.3): start, estimate, read.

The rules are the stored prompts' (``core.services.prompt_test_runs``): one draft against the live version over every
case, one run of a prompt at a time, started in the background. What differs is where it runs and who pays:

* **The model** is the one the agent runs on: its own, else the workspace's default. An agent that works as a session
  on its owner's machine cannot be asked here, so the workspace's default answers for it and the estimate says so.
* **An expectation** is judged on the workspace's default model.
* **The workspace pays**, as for its agents' own calls, inside its spending limits: its plan or its key is used, and a
  limit that stops a call fails that case with the limit's own words.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Optional, Sequence
from uuid import UUID

from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Query, Session

from core.cli_runtime import is_cli_agent
from core.jobs.queue import enqueue
from core.llm.call_map import Route
from core.models.core import Agent
from core.models.system_prompts import RUN_ACTIVE_STATES, RUN_QUEUED, VERSION_LIVE, PromptRunEstimate
from core.models.workspace_prompts import (
    ONE_ACTIVE_RUN_INDEX, WorkspacePromptTestCase, WorkspacePromptTestRun, WorkspacePromptVersion, of_target,
)
from core.services.prompt_test_route import JUDGE_SERVICE, CallArgs, is_usable, where_it_goes
from core.services.prompt_test_runs import (
    ALREADY_RUNNING, MODEL_NOT_USABLE, RUN_NOT_FOUND, RUNS_LISTED, cases_refusal, clash_refusal, cost_per_case,
    estimate_of, version_refusal,
)
from core.services.prompt_versions import CONFLICT, NOT_FOUND, UNPROCESSABLE, PromptChangeRefused
from services.workspace_default_model import agent_runs_on, workspace_default_route
from services.workspace_prompts.cases import cases_of
from services.workspace_prompts.targets import Target
from services.workspace_prompts.versions import (
    Prompt, begun, close_stopped_runs, find_version, found, held, newest,
)

RUN_KIND = "workspace_prompt_test.run"
AGENT_SERVICE = "orchestrator"  # the service an agent's own calls are made as
STEP_HAS_NO_AGENT = "This step has no agent in this workspace, so it cannot be tested. Give it one first."
ASKED_HERE = "The agent works as a session on its owner's machine, so the test asks {model} here instead."


@dataclass(frozen=True)
class Speaker:
    """The agent whose call a test makes, and where that call goes."""

    agent_id: int
    answer: CallArgs
    judge: CallArgs
    asked_here: bool  # it works as a session elsewhere: the workspace's default answers for it


@dataclass(frozen=True)
class ReadyRun:
    """What a run would be: checked, before anything is written."""

    draft: WorkspacePromptVersion
    live: WorkspacePromptVersion
    cases: Sequence[WorkspacePromptTestCase]
    speaker: Speaker
    route: Route


def speaker_of(db: Session, target: Target) -> Optional[Speaker]:
    """The agent the target's words are sent by, and its model now; None for a step with no agent of the workspace."""
    agent_id = target.agent_id if target.step is None else target.steps[target.place].get("agent_id")
    agent = (db.query(Agent).filter(Agent.id == agent_id, Agent.workspace_id == target.workspace_id).first()
             if agent_id else None)
    if agent is None:
        return None
    default, elsewhere = workspace_default_route(db, target.workspace_id), is_cli_agent(agent.configuration)
    provider, model = default if elsewhere else agent_runs_on(agent.model_config, default)
    return Speaker(agent.id, CallArgs(AGENT_SERVICE, provider or None, model or None),
                   CallArgs(JUDGE_SERVICE, default[0] or None, default[1] or None), elsewhere)


def _refused(status: int, message: str) -> PromptChangeRefused:
    return PromptChangeRefused(status, message)


def _checked(db: Session, target: Target, draft: Any, live: Any) -> ReadyRun:
    """The run of ``draft`` beside ``live``; refused (422) when it has no cases, no agent or no model."""
    cases, speaker = cases_of(db, target).all(), speaker_of(db, target)
    refusal = cases_refusal(len(cases)) or (STEP_HAS_NO_AGENT if speaker is None else None)
    if refusal is not None:
        raise _refused(UNPROCESSABLE, refusal)
    route = where_it_goes(speaker.answer)
    if not is_usable(route):
        raise _refused(UNPROCESSABLE, MODEL_NOT_USABLE)
    return ReadyRun(draft=draft, live=live, cases=cases, speaker=speaker, route=route)


def _ready(db: Session, target: Target, version_id: UUID) -> ReadyRun:
    draft, live = find_version(db, target, version_id), newest(db, target, VERSION_LIVE)
    refusal = version_refusal(draft, live)
    if refusal is not None:
        raise _refused(UNPROCESSABLE, refusal)
    return _checked(db, target, draft, live)


def runs_of(db: Session, target: Target) -> Query:
    """The target's runs, newest first."""
    return (db.query(WorkspacePromptTestRun)
            .filter(*of_target(WorkspacePromptTestRun, target.workspace_id, target.kind, target.target_id))
            .order_by(WorkspacePromptTestRun.started_at.desc()))


def _start(db: Session, target: Target, ready: ReadyRun, user_id: Optional[int]) -> WorkspacePromptTestRun:
    """The run and its job, in one transaction. The caller holds the target's row."""
    if runs_of(db, target).filter(WorkspacePromptTestRun.state.in_(RUN_ACTIVE_STATES)).first() is not None:
        raise _refused(CONFLICT, ALREADY_RUNNING)
    draft_id = ready.draft.id
    run = WorkspacePromptTestRun(
        **target.key, draft_version_id=draft_id, live_version_id=ready.live.id, started_by=user_id, state=RUN_QUEUED,
        route_service=ready.speaker.answer.service, route_provider=ready.route.provider, route_model=ready.route.model)
    db.add(run)
    try:
        db.flush()
    except IntegrityError as clash:
        db.rollback()
        refusal = clash_refusal(db, clash, draft_id, ONE_ACTIVE_RUN_INDEX, WorkspacePromptVersion)
        if refusal is None:
            raise
        raise refusal from clash
    enqueue(db, RUN_KIND, {"run_id": str(run.id), "workspace_id": str(target.workspace_id)},
            workspace_id=target.workspace_id, key=str(run.id))
    return run


def start_run(db: Session, prompt: Prompt, version_id: UUID, user_id: Optional[int]) -> WorkspacePromptTestRun:
    """A queued run of the draft against the words in use; it runs in the background."""
    close_stopped_runs(db, found(db, prompt))
    target = held(db, prompt)
    begun(db, target)
    run = _start(db, target, _ready(db, target, version_id), user_id)
    db.commit()
    db.refresh(run)
    return run


def start_check(db: Session, prompt: Prompt) -> WorkspacePromptTestRun:
    """A queued run of the words in use alone (both arms name them): what the weekly sweep starts. Flushed, not
    committed, so the caller's own rows go with it."""
    target = held(db, prompt)
    live = begun(db, target)
    return _start(db, target, _checked(db, target, live, live), None)


def estimate_run(db: Session, prompt: Prompt, version_id: UUID) -> PromptRunEstimate:
    """What starting a run would do and, from stored usage only, what it would cost."""
    target = found(db, prompt)
    ready = _ready(db, target, version_id)
    mine = of_target(WorkspacePromptTestRun, target.workspace_id, target.kind, target.target_id)
    estimate = estimate_of(ready.cases, ready.speaker.answer, ready.route, ready.speaker.judge,
                           cost_per_case(db, WorkspacePromptTestRun, ready.route, *mine))
    if not ready.speaker.asked_here:
        return estimate
    return estimate.model_copy(update={"basis": f"{ASKED_HERE.format(model=ready.route.model)} {estimate.basis}"})


def list_runs(db: Session, prompt: Prompt) -> List[WorkspacePromptTestRun]:
    """The prompt's runs, newest first, at most ``RUNS_LISTED``."""
    target = found(db, prompt)
    close_stopped_runs(db, target)
    return runs_of(db, target).limit(RUNS_LISTED).all()


def get_run(db: Session, prompt: Prompt, run_id: UUID) -> WorkspacePromptTestRun:
    """Run ``run_id`` of the prompt, with its results; 404 when it is not one of its runs."""
    target = found(db, prompt)
    close_stopped_runs(db, target)
    run = runs_of(db, target).filter(WorkspacePromptTestRun.id == run_id).first()
    if run is None:
        raise _refused(NOT_FOUND, RUN_NOT_FOUND)
    return run


__all__ = [
    "RUN_KIND", "Speaker", "estimate_run", "get_run", "list_runs", "runs_of", "speaker_of", "start_check", "start_run",
]
