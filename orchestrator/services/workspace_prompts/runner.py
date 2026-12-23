"""Running the test of a workspace's own prompt: the job ``workspace_prompt_test.run`` (PRD-307 §4.3).

The stored prompts' runner does the work (``core.services.prompt_test_runner``): it claims the run, asks each case of
both versions, checks the answers and ends the run with its cost. This gives it what is the workspace's: the run's
table, how a case becomes a call (``render``) and a model manager booked to the workspace as its own spending
(``workspace_prompt_test``, services/credits/classification.py), so its limits and its plan count the calls.
"""
from __future__ import annotations

import functools
import logging
from typing import Any, Optional
from uuid import UUID

from sqlalchemy.orm import Session

from core.jobs.queue import enqueue
from core.jobs.registry import job_handler
from core.llm import create_llm_manager
from core.models.system_prompts import RUN_FAILED
from core.models.workspace_prompts import WorkspacePromptTestRun, WorkspacePromptVersion
from core.services.prompt_test_route import CallArgs
from core.services.prompt_test_runner import (
    MAX_CASES_PER_RUN, RUN_SLOTS, Render, RunPlan, case_values, end_run, plan_refusal, run_test, seconds_left_of,
    write_route,
)
from core.services.prompt_versions import PromptChangeRefused
from services.workspace_prompts.cases import cases_of, earlier_output_keys
from services.workspace_prompts.render import StepCall, render_persona, render_step
from services.workspace_prompts.speaker import STEP_HAS_NO_AGENT, Speaker, speaker_of
from services.workspace_prompts.targets import Target
from services.workspace_prompts.versions import Prompt, found

logger = logging.getLogger(__name__)

RUN_KIND = "workspace_prompt_test.run"
PURPOSE = "workspace_prompt_test"


def queue_run(db: Session, run: WorkspacePromptTestRun) -> None:
    """The run's job, in the caller's transaction (it exists only if that commits)."""
    enqueue(db, RUN_KIND, {"run_id": str(run.id), "workspace_id": str(run.workspace_id)},
            workspace_id=run.workspace_id, key=str(run.id))


def _model(agent_id: int, args: CallArgs, workspace_id: str) -> Any:
    """The model manager of one call: the workspace's own spending, booked to the agent whose words are tested."""
    return create_llm_manager(service_name=args.service, provider=args.provider, model=args.model,
                              workspace_id=workspace_id, agent_id=agent_id, request_type="workspace_prompt_test")


def _render_of(target: Target, speaker: Speaker) -> Render:
    workspace_id = str(target.workspace_id)
    if target.step is None:
        return functools.partial(render_persona, speaker.agent_id, workspace_id)
    call = StepCall(agent_id=speaker.agent_id, playbook_id=target.playbook_id, playbook_name=target.playbook_name,
                    steps=target.steps, place=target.place, output_keys=earlier_output_keys(target))
    return functools.partial(render_step, call, workspace_id)


def _target_of(db: Session, run: Any) -> Optional[Target]:
    try:
        return found(db, Prompt(run.workspace_id, run.target_kind, run.target_id))
    except PromptChangeRefused:  # its step was taken out of the Playbook since
        return None


def plan_of(db: Session, run_id: UUID, workspace_id: str) -> Optional[RunPlan]:
    """The claimed run's plan, its route written on it; None (the run failed, said why) when it cannot run."""
    run = db.get(WorkspacePromptTestRun, run_id, populate_existing=True)
    if run is None:  # its draft was deleted meanwhile, and the run with it
        return None
    target = _target_of(db, run)
    speaker = speaker_of(db, target) if target is not None else None
    if target is None or speaker is None:
        end_run(db, run_id, RUN_FAILED, STEP_HAS_NO_AGENT, WorkspacePromptTestRun)
        return None
    draft = db.get(WorkspacePromptVersion, run.draft_version_id)
    live = db.get(WorkspacePromptVersion, run.live_version_id) if run.live_version_id else None
    cases = tuple(case_values(case) for case in cases_of(db, target).limit(MAX_CASES_PER_RUN).all())
    left = seconds_left_of(run)
    why = plan_refusal(draft, live, cases, left)
    if why is not None:
        end_run(db, run_id, RUN_FAILED, why, WorkspacePromptTestRun)
        return None
    write_route(db, WorkspacePromptTestRun, run_id, speaker.answer)
    return RunPlan(
        run_id=run_id, slug=f"{target.kind}:{target.target_id}", workspace_id=workspace_id, draft_text=draft.content,
        live_text=live.content, cases=cases, answer=speaker.answer, judge=speaker.judge, seconds_left=left,
        one_version=draft.id == live.id, render=_render_of(target, speaker),
        model=functools.partial(_model, speaker.agent_id), purpose=PURPOSE, runs=WorkspacePromptTestRun)


@job_handler(RUN_KIND, max_attempts=1, concurrency=RUN_SLOTS, workspace_concurrency=1)
async def run_workspace_test_job(job: Any) -> None:
    """One run, by its payload ``{run_id, workspace_id}``. A payload naming no run does nothing."""
    payload = job.payload if isinstance(job.payload, dict) else {}
    run_id, workspace_id = payload.get("run_id"), payload.get("workspace_id")
    if not run_id or not workspace_id:
        logger.warning("[prompt-test] job %s names no run: %s", getattr(job, "id", None), sorted(payload))
        return
    await run_test(UUID(str(run_id)), str(workspace_id), WorkspacePromptTestRun, plan_of)


__all__ = ["PURPOSE", "RUN_KIND", "plan_of", "queue_run", "run_workspace_test_job"]
