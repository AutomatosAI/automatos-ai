"""The runner of a stored prompt's Test (PRD-294 §4.5, US-203): a job on the durable queue (``core.jobs``).

Starting a run (``core.services.prompt_test_runs.start_run``) writes a ``queued`` run row and queues one job
of ``RUN_KIND`` in the same transaction (key: the run's id), so the job exists only if the run does. A job
worker then runs ``run_test``:

1. **Claim.** The run moves ``queued`` → ``running`` in one UPDATE that matches only a queued run, so a run
   is run once. The draft's and the live version's texts and the prompt's cases are read, and the model the
   call site asks now (``prompt_test_route``) is written on the run.
2. **Cases.** Each case, in order, is run twice at once: with the draft's text and with the live version's,
   each built into the call its call site makes by ``prompt_renderers.render_case`` and sent through
   ``create_llm_manager`` with the call site's service name, provider and model. A tool call in an answer is
   shown, never run. Every call (the answers and the judge's) runs inside one usage scope: ``request_type``
   ``prompt_test`` (overhead, D15) and ``execution_id`` ``prompt_test:<run id>``, in the workspace the operator
   started the run from. The run's results and totals are written after each case, so a reader sees progress.
   A run whose draft is its live version (a system re-test, §4.6) answers and judges each case once and records
   that one answer for both sides, so the stored result keeps its shape and the model is not asked twice.
3. **Checks.** ``prompt_test_checks``: text checks, then the expectation, judged on the install's default model.
4. **End.** ``done``, or ``failed`` with one sentence: the run passed its time limit, or broke. Either way the
   run's cost is the sum of its ``llm_usage`` rows, read once the usage writes handed to the write threads
   have landed (at most ``USAGE_SETTLE_SECONDS``), and ``finished_at`` is set.

A case whose call fails (or does not answer within ``CALL_TIMEOUT_SECONDS``, or cannot be built) fails that
case for that version with one plain sentence, and the run goes on. A plan that breaks after the claim ends the
run ``failed`` (``RUN_BROKE``), so it never stays ``running``. Once the run's row is gone or no longer running
(``record_progress`` matches no row), the cases stop and no further model call is made. A run has ``RUN_TIME_LIMIT`` from when it
was started; one a restart stopped is closed by ``prompt_run_reads.close_stopped_runs``. The job is tried
once (``max_attempts=1``): a run that spends money is never run again on its own. ``run_test`` never raises.

**A workspace's own prompts** (PRD-307 §4.3, ``services.workspace_prompts.runner``) are run by the same code: their
plan names the table their run is in (``runs``), how a case becomes a call (``render``) and who pays (``model``, ``purpose``).
"""
from __future__ import annotations

import asyncio
import functools
import logging
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Awaitable, Callable, Dict, List, Mapping, Optional, Sequence, Tuple
from uuid import UUID

from sqlalchemy import update
from sqlalchemy.orm import Session

from core.jobs.queue import enqueue
from core.jobs.registry import job_handler
from core.llm import create_llm_manager
from core.llm.usage_context import usage_scope
from core.models.system_prompts import (
    RUN_DONE,
    RUN_FAILED,
    RUN_QUEUED,
    RUN_RUNNING,
    SystemPrompt,
    SystemPromptTestCase,
    SystemPromptTestRun,
    SystemPromptVersion,
)
from core.services.prompt_cases import list_cases
from core.services.prompt_renderers import render_case
from core.services.prompt_renderers.call import RenderedCall
from core.services.prompt_run_reads import RUN_TIME_LIMIT, execution_id, run_cost
from core.services.prompt_test_checks import answer_text, check_answer, tool_calls_of
from core.services.prompt_test_route import CallArgs, call_args, judge_args, where_it_goes

logger = logging.getLogger(__name__)

RUN_KIND = "prompt_test.run"
PROMPT_TEST_PURPOSE = "prompt_test"  # services/credits/classification.py: overhead (D15)
RUN_SLOTS = 2  # runs at once, per worker and per workspace
MAX_CASES_PER_RUN = 25  # a prompt with more cases is refused a run: each case is up to four model calls
CALL_TIMEOUT_SECONDS = 120
USAGE_SETTLE_SECONDS = 2.0
_NO_SYNC = {"synchronize_session": False}

NOT_BUILT = "This case could not be built into its call. The server log has the details."
CALL_FAILED = "The model call for this case failed. The server log has the details."
CALL_TIMED_OUT = f"The model did not answer within {CALL_TIMEOUT_SECONDS} seconds."
RUN_TOO_LONG = (f"The run passed its time limit of {int(RUN_TIME_LIMIT.total_seconds() // 60)} minutes "
                "and was stopped.")
RUN_BROKE = "The run failed. The server log has the details."
VERSION_GONE = "The draft, or the live version it is compared with, no longer exists."
NO_CASES_LEFT = "The prompt has no test cases any more."

Render = Callable[[str, Mapping[str, str]], Awaitable[RenderedCall]]  # (a version's text, a case's input) → the call
ModelOf = Callable[[CallArgs, str], Any]  # (where the call goes, the workspace) → its model manager


class CaseRefused(Exception):
    """A case that cannot become a call, or a call that was stopped, in words for the person who reads the run."""


@dataclass(frozen=True)
class RunPlan:
    """What a claimed run runs: plain values, never a session's rows."""

    run_id: UUID
    slug: str
    workspace_id: str
    draft_text: str
    live_text: str
    cases: Tuple[Mapping[str, Any], ...]
    answer: CallArgs
    judge: CallArgs
    seconds_left: float
    one_version: bool = False  # the draft is the live version: each case is answered once
    render: Optional[Render] = None  # None: the stored prompt's own renderer, by ``slug``
    model: Optional[ModelOf] = None  # None: the model as a stored prompt's test, the install's overhead (D15)
    purpose: str = PROMPT_TEST_PURPOSE  # what the run's model calls are booked as (services/credits/classification)
    runs: Any = SystemPromptTestRun  # the table the run is in


PlanOf = Callable[[Session, UUID, str], Optional[RunPlan]]


def queue_run(db: Session, run_id: UUID, workspace_id: Any) -> None:
    """The run's job, in the caller's transaction (it exists only if that commits)."""
    payload = {"run_id": str(run_id), "workspace_id": str(workspace_id)}
    enqueue(db, RUN_KIND, payload, workspace_id=workspace_id, key=str(run_id))


def _open_session() -> Session:
    from core.database.database import SessionLocal

    return SessionLocal()


def case_values(case: SystemPromptTestCase) -> Mapping[str, Any]:
    """A case as the runner reads it, off its row."""
    return {"case_id": str(case.id), "name": case.name, "input": dict(case.input or {}),
            "must_contain": list(case.must_contain or []), "must_not_contain": list(case.must_not_contain or []),
            "expectation": case.expectation}


def end_run(db: Session, run_id: UUID, state: str, why: Optional[str], runs: Any = SystemPromptTestRun,
            **values: Any) -> bool:
    """A running run ends ``state``; False when it is no longer running (it was closed meanwhile). Commits."""
    ended = db.execute(
        update(runs).where(runs.id == run_id, runs.state == RUN_RUNNING)
        .values(state=state, error=why, finished_at=datetime.utcnow(), **values), execution_options=_NO_SYNC,
    ).rowcount
    db.commit()
    return bool(ended)


def _cases_of(db: Session, prompt_id: UUID) -> Tuple[Mapping[str, Any], ...]:
    """The prompt's cases, oldest first, at most ``MAX_CASES_PER_RUN`` (a start over it is refused)."""
    return tuple(case_values(row) for row in list_cases(db, prompt_id)[:MAX_CASES_PER_RUN])


def plan_refusal(draft: Any, live: Any, cases: Sequence[Any], seconds_left: float) -> Optional[str]:
    """Why a claimed run cannot run any more, or None: a version or every case is gone, or its time has passed."""
    if draft is None or live is None:
        return VERSION_GONE
    if not cases:
        return NO_CASES_LEFT
    return RUN_TOO_LONG if seconds_left <= 0 else None


def _plan(db: Session, run_id: UUID, workspace_id: str) -> Optional[RunPlan]:
    """The claimed run's plan, its route written on it; None (the run failed, said why) when it cannot run."""
    run = db.get(SystemPromptTestRun, run_id, populate_existing=True)
    if run is None:  # its draft was deleted meanwhile, and the run with it
        return None
    slug = db.get(SystemPrompt, run.prompt_id).slug
    draft = db.get(SystemPromptVersion, run.draft_version_id)
    live = db.get(SystemPromptVersion, run.live_version_id) if run.live_version_id else None
    cases = _cases_of(db, run.prompt_id)
    seconds_left = seconds_left_of(run)
    why = plan_refusal(draft, live, cases, seconds_left)
    if why is not None:
        end_run(db, run_id, RUN_FAILED, why)
        return None
    answer = call_args(slug, db, workspace_id)
    write_route(db, SystemPromptTestRun, run_id, answer)
    return RunPlan(run_id=run_id, slug=slug, workspace_id=workspace_id, draft_text=draft.content,
                   live_text=live.content, cases=cases, answer=answer, judge=judge_args(), seconds_left=seconds_left,
                   one_version=draft.id == live.id)


def seconds_left_of(run: Any) -> float:
    """What is left of the run's time, its wait in the queue included."""
    return (run.started_at + RUN_TIME_LIMIT - datetime.utcnow()).total_seconds()


def write_route(db: Session, runs: Any, run_id: UUID, answer: CallArgs) -> None:
    """The model a run's answers are asked of now, written on the run. Commits."""
    route = where_it_goes(answer)
    db.execute(update(runs).where(runs.id == run_id)
               .values(route_service=answer.service, route_provider=route.provider, route_model=route.model),
               execution_options=_NO_SYNC)
    db.commit()


def _planned(db: Session, run_id: UUID, workspace_id: str, runs: Any, plan_of: PlanOf) -> Optional[RunPlan]:
    """The claimed run's plan; a plan that breaks (a call site's model read, its route) ends the run ``failed``
    with ``RUN_BROKE`` and answers None, so the run never stays ``running`` and blocks the prompt's next start."""
    try:
        return plan_of(db, run_id, workspace_id)
    except Exception:
        logger.exception("[prompt-test] run %s: its plan could not be made", run_id)
        db.rollback()
        end_run(db, run_id, RUN_FAILED, RUN_BROKE, runs)
        return None


def claim_run(run_id: UUID, workspace_id: str, runs: Any = SystemPromptTestRun,
              plan_of: Optional[PlanOf] = None) -> Optional[RunPlan]:
    """Move a queued run to running and read its plan; None when it is not queued any more or cannot run."""
    db = _open_session()
    try:
        claimed = db.execute(
            update(runs).where(runs.id == run_id, runs.state == RUN_QUEUED).values(state=RUN_RUNNING),
            execution_options=_NO_SYNC,
        ).rowcount
        db.commit()
        return _planned(db, run_id, workspace_id, runs, plan_of or _plan) if claimed else None
    finally:
        db.close()


def totals(results: Sequence[Mapping[str, Any]]) -> Dict[str, int]:
    """The run's totals, counted in cases."""
    def count(arm: str, passed: bool) -> int:
        return sum(1 for r in results if r.get(arm) is not None and bool(r[arm]["passed"]) is passed)

    return {"cases_run": len(results), "answers_changed": sum(1 for r in results if r["changed"]),
            "draft_passed": count("draft", True), "draft_failed": count("draft", False),
            "live_passed": count("live", True), "live_failed": count("live", False)}


def record_progress(run_id: UUID, results: Sequence[Mapping[str, Any]], runs: Any = SystemPromptTestRun) -> bool:
    """The results so far and their totals, on a run that is still running; False when there is no such run
    any more (it was closed, or its draft deleted and the run with it): the runner then stops."""
    db = _open_session()
    try:
        statement = (update(runs).where(runs.id == run_id, runs.state == RUN_RUNNING)
                     .values(results=list(results), **totals(results)))
        recorded = db.execute(statement, execution_options=_NO_SYNC).rowcount
        db.commit()
        return bool(recorded)
    finally:
        db.close()


def finish_run(run_id: UUID, state: str, why: Optional[str], runs: Any = SystemPromptTestRun) -> None:
    """End the run ``state`` with its cost, once its usage rows have landed."""
    from core.best_effort import drain

    drain(USAGE_SETTLE_SECONDS)
    db = _open_session()
    try:
        end_run(db, run_id, state, why, runs, total_cost=run_cost(db, run_id))
    finally:
        db.close()


def _stored_prompts_model(args: CallArgs, workspace_id: str) -> Any:
    """Where the call site's call goes, booked as a prompt test."""
    return create_llm_manager(service_name=args.service, provider=args.provider, model=args.model,
                              workspace_id=workspace_id, request_type=PROMPT_TEST_PURPOSE)


async def _ask(plan: RunPlan, args: CallArgs, messages: Sequence[Mapping[str, Any]],
               tools: Sequence[Mapping[str, Any]]) -> Any:
    """One model call of the run."""
    llm = (plan.model or _stored_prompts_model)(args, plan.workspace_id)
    return await llm.generate_response([dict(m) for m in messages], tools=[dict(t) for t in tools] or None)


async def _judge(plan: RunPlan, messages: List[Dict[str, str]]) -> str:
    response = await asyncio.wait_for(_ask(plan, plan.judge, messages, ()), CALL_TIMEOUT_SECONDS)
    return str(getattr(response, "content", None) or "")


def _failed(why: str) -> Dict[str, Any]:
    return {"answer": "", "tool_calls": [], "passed": False, "error": why, "checks": []}


async def _built(plan: RunPlan, case: Mapping[str, Any], text: str) -> RenderedCall:
    if plan.render is not None:
        return await plan.render(text, case["input"])
    return await render_case(plan.slug, text, case["input"], workspace_id=plan.workspace_id)


def _why_the_call_failed(exc: Exception) -> str:
    """A stop of the workspace's own (its spending limit, its credits) in its own words; else one fixed sentence."""
    from services.budgets.errors import is_spending_stop
    from services.credits.routing import CreditsExhaustedError

    return str(exc) if is_spending_stop(exc) or isinstance(exc, CreditsExhaustedError) else CALL_FAILED


async def _answer(plan: RunPlan, case: Mapping[str, Any], text: str) -> Dict[str, Any]:
    """One version's answer to the case and its checks; a call that fails fails the case for this version."""
    try:
        rendered = await _built(plan, case, text)
    except CaseRefused as refused:
        return _failed(str(refused))
    except Exception:
        logger.exception("[prompt-test] run %s: case %s could not be built", plan.run_id, case["case_id"])
        return _failed(NOT_BUILT)
    try:
        response = await asyncio.wait_for(_ask(plan, plan.answer, rendered.messages, rendered.tools),
                                          CALL_TIMEOUT_SECONDS)
    except asyncio.TimeoutError:
        return _failed(CALL_TIMED_OUT)
    except Exception as exc:
        logger.exception("[prompt-test] run %s: the model call of case %s failed", plan.run_id, case["case_id"])
        return _failed(_why_the_call_failed(exc))
    answer = answer_text(response)
    checks = await check_answer(case, answer, functools.partial(_judge, plan))
    cut = str(getattr(response, "finish_reason", None) or "").strip().lower() == "length"
    result: Dict[str, Any] = {
        "answer": answer, "tool_calls": tool_calls_of(response), "passed": all(c["passed"] for c in checks),
        "error": None, "checks": checks,
    }
    if cut:
        result["cut"] = True
    return result


async def _both_answers(plan: RunPlan, case: Mapping[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """The draft's answer and the live version's; one answer for both when the draft is the live version."""
    if plan.one_version:
        answer = await _answer(plan, case, plan.draft_text)
        return answer, dict(answer)
    draft, live = await asyncio.gather(_answer(plan, case, plan.draft_text), _answer(plan, case, plan.live_text))
    return draft, live


async def run_case(plan: RunPlan, case: Mapping[str, Any]) -> Dict[str, Any]:
    """The case with the draft and with the live version, at once, and whether the answer changed."""
    draft, live = await _both_answers(plan, case)
    return {"case_id": case["case_id"], "name": case["name"], "input": dict(case["input"]),
            "draft": draft, "live": live, "changed": draft["answer"].strip() != live["answer"].strip()}


async def _run_cases(plan: RunPlan) -> None:
    """Each case in turn, its result recorded; stops, making no further model call, once the run is gone or
    no longer running."""
    results: Tuple[Dict[str, Any], ...] = ()
    for case in plan.cases:
        results = (*results, await run_case(plan, case))
        if not await asyncio.to_thread(record_progress, plan.run_id, results, plan.runs):
            logger.info("[prompt-test] run %s is gone or no longer running: its cases stop", plan.run_id)
            return


async def run_test(run_id: UUID, workspace_id: str, runs: Any = SystemPromptTestRun,
                   plan_of: Optional[PlanOf] = None) -> None:
    """Claim the run, run its cases within its time limit and end it, with its cost. Never raises."""
    try:
        plan = await asyncio.to_thread(claim_run, run_id, workspace_id, runs, plan_of)
    except Exception:
        logger.exception("[prompt-test] run %s could not be claimed", run_id)
        return
    if plan is None:
        return
    state, why = RUN_DONE, None
    try:
        with usage_scope(request_type=plan.purpose, execution_id=execution_id(run_id),
                         workspace_id=workspace_id, inherit=False):
            await asyncio.wait_for(_run_cases(plan), timeout=plan.seconds_left)
    except asyncio.TimeoutError:
        state, why = RUN_FAILED, RUN_TOO_LONG
    except Exception:
        logger.exception("[prompt-test] run %s broke", run_id)
        state, why = RUN_FAILED, RUN_BROKE
    try:
        await asyncio.to_thread(finish_run, run_id, state, why, runs)
    except Exception:
        logger.exception("[prompt-test] run %s could not be ended", run_id)


@job_handler(RUN_KIND, max_attempts=1, concurrency=RUN_SLOTS, workspace_concurrency=RUN_SLOTS)
async def run_test_job(job: Any) -> None:
    """One run, by its payload ``{run_id, workspace_id}``. A payload naming no run does nothing."""
    payload = job.payload if isinstance(job.payload, dict) else {}
    run_id, workspace_id = payload.get("run_id"), payload.get("workspace_id")
    if not run_id or not workspace_id:
        logger.warning("[prompt-test] job %s names no run: %s", getattr(job, "id", None), sorted(payload))
        return
    await run_test(UUID(str(run_id)), str(workspace_id))


__all__ = [
    "CALL_FAILED", "CALL_TIMED_OUT", "CALL_TIMEOUT_SECONDS", "CaseRefused", "MAX_CASES_PER_RUN", "NOT_BUILT",
    "PROMPT_TEST_PURPOSE", "RUN_BROKE", "RUN_KIND", "RUN_TOO_LONG", "Render", "RunPlan", "case_values", "claim_run",
    "end_run", "finish_run", "plan_refusal", "queue_run", "record_progress", "run_case", "run_test", "run_test_job",
    "seconds_left_of", "totals", "write_route",
]
