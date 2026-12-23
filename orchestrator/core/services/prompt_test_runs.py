"""Starting, estimating and reading a stored prompt's test runs (PRD-294 §4.5, US-203).

* **Start** tests one exact draft against the live version, over every case of the prompt. It is refused
  (422, one sentence) when the prompt has no live version, the version is the live one or is not a draft,
  the prompt has no cases or more than ``MAX_CASES_PER_RUN``, or the call site's model is not set or not
  allowed; and (409) while another run of the prompt is queued or running: one at a time per prompt, held
  by the database (``RUN_ONE_ACTIVE_INDEX``). The prompt is locked first, then the run made ready, so the live
  version it is compared with is the one live when it is written. A draft deleted meanwhile answers 404. A started run is ``queued`` and its job is queued in the same
  transaction (``prompt_test_runner.queue_run``); the request returns at once.
* **Estimate** (D13) says what a start would do, before it starts: the cases, the model calls (each case
  answered with both versions; each expectation judged for both, at most) and the two models. The cost is
  estimated only from stored usage: the average cost per case of this prompt's latest finished runs
  (``ESTIMATE_RUNS``) on the same provider and model, each run's cost being the sum of its ``llm_usage``
  rows, times the cases now. With no such run there is no dollar figure, and ``basis`` says so.
* **Read** answers a prompt's runs, newest first (``RUNS_LISTED``), and one run with its results. Reading
  or starting first closes the prompt's runs that stopped (``prompt_run_reads.close_stopped_runs``).

Runs are install-wide, like the prompts; a run's model calls are booked in the workspace the operator
started it from (else the install's default workspace, ``audit_workspace``), as overhead (D15).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Optional, Sequence
from uuid import UUID

from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from core.auth.session_audit import audit_workspace
from core.llm.call_map import Route
from core.models.system_prompts import (
    RUN_ACTIVE_STATES,
    RUN_DONE,
    RUN_ONE_ACTIVE_INDEX,
    RUN_QUEUED,
    VERSION_DRAFT,
    PromptRunEstimate,
    PromptRunRoute,
    SystemPromptTestCase,
    SystemPromptTestRun,
    SystemPromptVersion,
)
from core.services.prompt_cases import list_cases
from core.services.prompt_run_reads import close_stopped_runs
from core.services.prompt_test_route import CallArgs, call_args, is_usable, judge_args, where_it_goes
from core.services.prompt_test_runner import MAX_CASES_PER_RUN, queue_run
from core.services.prompt_versions import (
    CONFLICT,
    NOT_FOUND,
    UNPROCESSABLE,
    VERSION_NOT_FOUND,
    PromptChangeRefused,
    find_prompt,
    find_version,
    live_version,
)
from services import admin_audit

RUNS_LISTED = 20
ESTIMATE_RUNS = 5

NO_LIVE_VERSION = "This prompt has no live version to compare a draft with. Make a version live first."
IS_THE_LIVE_VERSION = "This version is the live one. Test a draft against it instead."
ONLY_A_DRAFT_IS_TESTED = "Only a draft can be tested against the live version."
NO_CASES = "This prompt has no test cases. Add one before testing it."
TOO_MANY_CASES = "A run takes at most {cap} test cases and this prompt has {count}. Delete some before testing it."
MODEL_NOT_USABLE = "The model this prompt runs on is not set, or this install does not allow it, so it cannot be tested."
NO_WORKSPACE = "There is no workspace to book this run's cost in."
ALREADY_RUNNING = "This prompt is already being tested. Wait for that run to finish."
RUN_NOT_FOUND = "Test run not found."


@dataclass(frozen=True)
class ReadyRun:
    """What a run of one draft would be: checked, before anything is written."""

    draft: SystemPromptVersion
    live: SystemPromptVersion
    cases: Sequence[SystemPromptTestCase]
    answer: CallArgs
    route: Route
    workspace_id: str


def _refused(status: int, message: str) -> PromptChangeRefused:
    return PromptChangeRefused(status, message)


def version_refusal(draft: Any, live: Any) -> Optional[str]:
    """Why ``draft`` cannot be tested against ``live`` (None: nothing is live), or None."""
    if live is None:
        return NO_LIVE_VERSION
    if draft.id == live.id:
        return IS_THE_LIVE_VERSION
    return ONLY_A_DRAFT_IS_TESTED if draft.status != VERSION_DRAFT else None


def cases_refusal(count: int) -> Optional[str]:
    """Why a run of ``count`` cases cannot start, or None."""
    if count == 0:
        return NO_CASES
    return TOO_MANY_CASES.format(cap=MAX_CASES_PER_RUN, count=count) if count > MAX_CASES_PER_RUN else None


def ready_run(db: Session, prompt_id: UUID, version_id: UUID, workspace_id: Any) -> ReadyRun:
    """The run of ``version_id`` a start would make; refused (422, one sentence) when it cannot run."""
    prompt = find_prompt(db, prompt_id)
    draft, live = find_version(db, prompt_id, version_id), live_version(db, prompt_id)
    cases = list_cases(db, prompt_id)
    refusal = version_refusal(draft, live) or cases_refusal(len(cases))
    if refusal is not None:
        raise _refused(UNPROCESSABLE, refusal)
    workspace = audit_workspace(workspace_id)
    if workspace is None:
        raise _refused(UNPROCESSABLE, NO_WORKSPACE)
    answer = call_args(prompt.slug, db, workspace)
    route = where_it_goes(answer)
    if not is_usable(route):
        raise _refused(UNPROCESSABLE, MODEL_NOT_USABLE)
    return ReadyRun(draft=draft, live=live, cases=cases, answer=answer, route=route, workspace_id=workspace)


def _active_run(db: Session, prompt_id: UUID) -> Optional[SystemPromptTestRun]:
    return (db.query(SystemPromptTestRun)
            .filter(SystemPromptTestRun.prompt_id == prompt_id, SystemPromptTestRun.state.in_(RUN_ACTIVE_STATES))
            .first())


def clash_refusal(db: Session, clash: IntegrityError, version_id: UUID, one_active: str = RUN_ONE_ACTIVE_INDEX,
                  versions: Any = SystemPromptVersion) -> Optional[PromptChangeRefused]:
    """What a refused insert of a run means, after its rollback: another run holds the one-active-run index
    (409), or the draft is gone (404); None for any other clash, which the caller raises as it is."""
    diag = getattr(getattr(clash, "orig", None), "diag", None)
    if getattr(diag, "constraint_name", None) == one_active or one_active in str(clash.orig):
        return _refused(CONFLICT, ALREADY_RUNNING)
    if db.get(versions, version_id) is None:
        return _refused(NOT_FOUND, VERSION_NOT_FOUND)
    return None


def start_run(db: Session, prompt_id: UUID, version_id: UUID,
              who: admin_audit.AdminRequest) -> SystemPromptTestRun:
    """A queued run of the draft against the live version, its job queued with it; it runs in the background.

    The prompt is locked before the run is made ready, so a Make live or a delete of the draft (which take the
    same lock) cannot slip between reading the live version and writing the run."""
    close_stopped_runs(db, prompt_id)
    find_prompt(db, prompt_id, lock=True)  # two starts of one prompt take turns; Make live and delete wait
    ready = ready_run(db, prompt_id, version_id, who.workspace_id)
    if _active_run(db, prompt_id) is not None:
        raise _refused(CONFLICT, ALREADY_RUNNING)
    run = SystemPromptTestRun(
        prompt_id=prompt_id, draft_version_id=ready.draft.id, live_version_id=ready.live.id,
        route_service=ready.answer.service, route_provider=ready.route.provider, route_model=ready.route.model,
        started_by=who.user_id, state=RUN_QUEUED,
    )
    db.add(run)
    try:
        db.flush()
    except IntegrityError as clash:
        db.rollback()
        refusal = clash_refusal(db, clash, version_id)
        if refusal is None:
            raise
        raise refusal from clash
    queue_run(db, run.id, ready.workspace_id)
    db.commit()
    db.refresh(run)
    return run


def cost_per_case(db: Session, runs: Any, route: Route, *of_prompt: Any) -> List[float]:
    """The cost per case of a prompt's latest finished runs on ``route``'s provider and model: the rows of ``runs``
    that ``of_prompt`` picks."""
    found = (db.query(runs)
             .filter(*of_prompt, runs.state == RUN_DONE, runs.cases_run > 0, runs.route_provider == route.provider,
                     runs.route_model == route.model)
             .order_by(runs.started_at.desc()).limit(ESTIMATE_RUNS).all())
    return [float(run.total_cost or 0.0) / run.cases_run for run in found]


def _basis(per_case: Sequence[float], cases: int, calls: int, model: Optional[str]) -> str:
    if not per_case:
        return (f"No earlier finished test run of this prompt on {model} to estimate from, so no cost is given. "
                f"The run makes up to {calls} model calls.")
    average = sum(per_case) / len(per_case)
    return (f"The average cost per case of this prompt's last {len(per_case)} finished test runs on {model} "
            f"(${average:.4f}), times {cases} cases. Each run's cost is the sum of its usage rows.")


def estimate_run(db: Session, prompt_id: UUID, version_id: UUID, workspace_id: Any) -> PromptRunEstimate:
    """What starting a run of the draft would do and, from stored usage only, what it would cost."""
    ready = ready_run(db, prompt_id, version_id, workspace_id)
    per_case = cost_per_case(db, SystemPromptTestRun, ready.route, SystemPromptTestRun.prompt_id == prompt_id)
    return estimate_of(ready.cases, ready.answer, ready.route, judge_args(), per_case)


def estimate_of(cases: Sequence[Any], answer: CallArgs, route: Route, judge: CallArgs,
                per_case: Sequence[float]) -> PromptRunEstimate:
    """The estimate of a run of ``cases`` asked on ``answer`` (which reaches ``route``) and judged on ``judge``."""
    count = len(cases)
    answer_calls, judge_calls = 2 * count, 2 * sum(1 for case in cases if case.expectation)
    judge_route = where_it_goes(judge)
    return PromptRunEstimate(
        cases=count, answer_calls=answer_calls, judge_calls=judge_calls, model_calls=answer_calls + judge_calls,
        route=PromptRunRoute(service=answer.service, provider=route.provider, model=route.model),
        judge_route=PromptRunRoute(service=judge.service, provider=judge_route.provider, model=judge_route.model),
        estimated_cost=round(sum(per_case) / len(per_case) * count, 6) if per_case else None,
        runs_used=len(per_case), basis=_basis(per_case, count, answer_calls + judge_calls, route.model),
    )


def list_runs(db: Session, prompt_id: UUID) -> List[SystemPromptTestRun]:
    """The prompt's runs, newest first, at most ``RUNS_LISTED``."""
    close_stopped_runs(db, prompt_id)
    find_prompt(db, prompt_id)
    return (db.query(SystemPromptTestRun).filter(SystemPromptTestRun.prompt_id == prompt_id)
            .order_by(SystemPromptTestRun.started_at.desc()).limit(RUNS_LISTED).all())


def get_run(db: Session, prompt_id: UUID, run_id: UUID) -> SystemPromptTestRun:
    """Run ``run_id`` of the prompt, with its results; 404 when it is not one of its runs."""
    close_stopped_runs(db, prompt_id)
    run = (db.query(SystemPromptTestRun)
           .filter(SystemPromptTestRun.id == run_id, SystemPromptTestRun.prompt_id == prompt_id).first())
    if run is None:
        raise _refused(NOT_FOUND, RUN_NOT_FOUND)
    return run


__all__ = [
    "ALREADY_RUNNING", "ESTIMATE_RUNS", "IS_THE_LIVE_VERSION", "MODEL_NOT_USABLE", "NO_CASES", "NO_LIVE_VERSION",
    "ONLY_A_DRAFT_IS_TESTED", "RUNS_LISTED", "RUN_NOT_FOUND", "TOO_MANY_CASES", "cases_refusal", "clash_refusal",
    "cost_per_case", "estimate_of", "estimate_run", "get_run", "list_runs", "ready_run", "start_run", "version_refusal",
]
