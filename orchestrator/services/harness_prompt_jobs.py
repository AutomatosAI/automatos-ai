"""PRD-294 §4.7 (US-304 to US-306): HARNESS's work on stored prompts, on the durable job queue (``core.jobs``).

The HARNESS run of the install's default workspace queues one ``harness_prompt.tick`` after PRESCRIBE
(:func:`queue_tick`); nothing here runs on the event loop or inside a request. Every step runs only while the
kind is on (D12: the default workspace, ``propose`` mode, HARNESS_SELF_MANAGEMENT_ENABLED), read again by each
job.

* ``harness_prompt.tick`` (key: the HARNESS run): this week's re-runs of the prompt changes HARNESS made
  (``harness_prompt_watch.queue_watch_runs``, US-306), then one ``harness_prompt.draft`` per stored prompt with
  evidence (``harness_prompt_evidence.prompts_to_draft``, US-304).
* ``harness_prompt.draft`` (key: run and slug): reads the evidence again (a card opened or a run started since
  the tick: nothing is drafted), makes HARNESS's one model call (``harness_prompt_draft.write_draft``), saves
  the draft through the prompt store (its §4.3 check: a refused draft raises no card) and tests it against the
  live version, a run started by the system (``prompt_route_check.start_system_run``, as a re-test is). The
  call is made once: a job that fails is logged and not tried again (``max_attempts`` 1).
* ``harness_prompt.propose`` (key: test run and look): looks at the draft's test ``VERDICT_POLL_SECONDS``
  after it started, again while it is queued or running, at most ``VERDICT_POLLS`` times. A test that finished
  raises the card (``harness_prompt_change.propose``) with the evidence, the test's result and the diff
  (``harness_prompt_card.card_evidence``); one that failed or never finished raises none (logged, with why).
"""
from __future__ import annotations

import asyncio
import functools
import inspect
import logging
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Mapping, Optional
from uuid import UUID

from core.jobs.queue import enqueue, enqueue_now
from core.jobs.registry import job_handler
from services.prompt_route_jobs import VERDICT_POLL_SECONDS, VERDICT_POLLS

logger = logging.getLogger(__name__)

TICK_KIND = "harness_prompt.tick"
DRAFT_KIND = "harness_prompt.draft"
PROPOSE_KIND = "harness_prompt.propose"
DRAFT_ATTEMPTS = 1  # one model call per draft job: a failure is logged, never re-run
DRAFT_NOTE = "Written by HARNESS from test run {run_id}"
RATIONALE = ("Version {live} of {name} failed {failed} of {cases} cases on {route}. HARNESS wrote version {draft} "
             "from those cases and tested it against version {live}: {test_outcome}.")
RATIONALE_UNJUDGED = ("Of {cases} cases on {route}, version {live} of {name} failed {failed} and {unjudged} could not "
                      "be judged. HARNESS wrote version {draft} from those cases and tested it against version {live}: "
                      "{test_outcome}.")


def _later(seconds: int) -> datetime:
    return datetime.now(timezone.utc) + timedelta(seconds=seconds)


def queue_tick(workspace_id: Any, run_id: int, window: str) -> bool:
    """After a HARNESS run's PRESCRIBE: one tick, queued on a session of its own, for the install's default
    workspace only; never raises. False when none was queued (logged when it could not be)."""
    from services.harness_prompt_change import is_default_workspace

    if not is_default_workspace(workspace_id):
        return False
    try:
        enqueue_now(TICK_KIND, {"run_id": run_id, "window": window}, workspace_id=str(workspace_id), key=str(run_id))
    except Exception:
        logger.exception("[HARNESS] The stored-prompt step of run %s could not be queued", run_id)
        return False
    return True


# ------------------------------------------------------------------ the tick


def _draft_payload(evidence: Any, run_id: int, window: str, seq: int) -> Dict[str, Any]:
    return {"run_id": run_id, "window": window, "seq": seq, "slug": evidence.slug,
            "prompt_id": str(evidence.prompt_id), "live_version_id": str(evidence.live_version_id),
            "evidence_run_id": str(evidence.run_id)}


def run_tick(db: Any, workspace_id: str, payload: Mapping[str, Any]) -> Dict[str, int]:
    """This week's re-runs of HARNESS's prompt changes, then a draft job per prompt with evidence; commits."""
    from config import config
    from services.harness_prompt_change import prompt_kind_on
    from services.harness_prompt_evidence import prompts_to_draft
    from services.harness_prompt_watch import queue_watch_runs

    if not prompt_kind_on(db, workspace_id):
        logger.info("[HARNESS] No stored-prompt work in %s (D12)", workspace_id)
        return {"watch_runs": 0, "drafts": 0}
    run_id, window = int(payload["run_id"]), str(payload.get("window") or "")
    watched = queue_watch_runs(db, workspace_id, window, config.HARNESS_POST_CHANGE_MAX_WEEKS)
    found = prompts_to_draft(db, workspace_id)
    for seq, evidence in enumerate(found, 1):
        enqueue(db, DRAFT_KIND, _draft_payload(evidence, run_id, window, seq), workspace_id=workspace_id,
                key=f"{run_id}:{evidence.slug}")
    db.commit()
    logger.info("[HARNESS] Run %s: %d weekly prompt re-run(s) started, %d draft(s) queued", run_id, watched, len(found))
    return {"watch_runs": watched, "drafts": len(found)}


@job_handler(TICK_KIND, concurrency=1, workspace_concurrency=1)
async def run_tick_job(job: Any) -> None:
    """One tick, off the event loop."""
    from core.jobs.worker import on_own_session

    payload = job.payload if isinstance(job.payload, dict) else {}
    if payload.get("run_id") is None or not job.workspace_id:
        logger.warning("[HARNESS] Stored-prompt tick %s names no run", getattr(job, "id", None))
        return
    await asyncio.to_thread(on_own_session, run_tick, str(job.workspace_id), payload)


# ------------------------------------------------------------------ the draft


@dataclass(frozen=True)
class Asked:
    """What the draft's call is made from: the evidence, read again, and the call's five values."""

    evidence: Any
    values: Mapping[str, str]


def evidence_again(db: Any, workspace_id: str, payload: Mapping[str, Any]) -> Optional[Asked]:
    """The prompt's evidence now, when it is still the run the tick saw, about the version still live, and
    HARNESS may still act on it."""
    from core.models.system_prompts import VERSION_LIVE, SystemPrompt, SystemPromptVersion
    from core.services.prompt_contracts import get_contract
    from services.harness_prompt_change import prompt_kind_on
    from services.harness_prompt_draft import case_values
    from services.harness_prompt_evidence import evidence_now

    prompt = db.get(SystemPrompt, UUID(str(payload["prompt_id"])))
    live = db.get(SystemPromptVersion, UUID(str(payload["live_version_id"])))
    if not prompt_kind_on(db, workspace_id) or prompt is None or live is None or live.status != VERSION_LIVE:
        return None
    evidence = evidence_now(db, workspace_id, prompt, live)
    if evidence is None or str(evidence.run_id) != str(payload.get("evidence_run_id")):
        return None
    values = case_values(evidence.name, evidence.used_by, evidence.live_text,
                         tuple(get_contract(evidence.slug).placeholders), evidence.failing)
    return Asked(evidence, values)


def _propose_payload(payload: Mapping[str, Any], evidence: Any, draft: Any, run_id: UUID, poll: int,
                     note: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    out = {"run_id": payload["run_id"], "window": payload.get("window"), "seq": payload["seq"],
           "slug": evidence.slug, "prompt_id": str(evidence.prompt_id), "test_run_id": str(run_id),
           "draft_version": draft.version_number, "live_version": evidence.live_version,
           "name": evidence.name, "evidence": evidence.summary(), "poll": poll}
    if note is not None:
        out["note"] = dict(note)
    return out


def _queue_first_look(db: Any, run: Any, *, payload: Mapping[str, Any], evidence: Any, draft: Any,
                      workspace_id: str, note: Optional[Mapping[str, Any]] = None) -> None:
    """The draft test's first look, in the transaction that starts the test."""
    enqueue(db, PROPOSE_KIND, _propose_payload(payload, evidence, draft, run.id, 1, note=note),
            workspace_id=workspace_id, key=f"{run.id}:1", run_at=_later(VERDICT_POLL_SECONDS))


def save_and_test(db: Any, workspace_id: str, payload: Mapping[str, Any], evidence: Any, text: str) -> Optional[UUID]:
    """Save the draft through the prompt store and start its test against the live version; the test run's id,
    or None when HARNESS may no longer act on the prompt, the store refused the draft or no test could start
    (logged: no card). The model call before this can take minutes, so the evidence and the switch (D12) are
    read once more first: a draft is not saved, and no test is paid for, after HARNESS was switched off, a
    card was raised, a run started or another version went live meanwhile."""
    from core.services import prompt_versions
    from core.services.prompt_route_check import SystemRun, route_now, start_system_run
    from services.harness_prompt_draft import resolve_note_for_evidence
    from services.harness_prompt_evidence import HARNESS_AUTHOR

    if evidence_again(db, workspace_id, payload) is None:
        logger.info("[HARNESS] %s: HARNESS may no longer act on it since its draft was written; the draft is "
                    "not saved", evidence.slug)
        return None
    resolved_note = resolve_note_for_evidence(getattr(text, "note", None), evidence.failing)
    change_note = resolved_note.change_note(evidence.run_id) if resolved_note else DRAFT_NOTE.format(run_id=evidence.run_id)
    aim = resolved_note.aim_dict() if resolved_note else None
    try:
        draft = prompt_versions.save_draft(db, evidence.prompt_id, str(text), change_note, HARNESS_AUTHOR, aim=aim)
    except prompt_versions.PromptChangeRefused as refusal:
        logger.warning("[HARNESS] The draft of %s was not saved (%s); no card", evidence.slug, refusal.message)
        return None
    route = route_now(db, evidence.slug, workspace_id)
    if route is None:
        logger.warning("[HARNESS] Draft v%s of %s: its model is not set or not allowed, so it was not tested; "
                       "no card", draft.version_number, evidence.slug)
        return None
    wanted = SystemRun(prompt_id=evidence.prompt_id, slug=evidence.slug, draft_version_id=draft.id,
                       live_version_id=evidence.live_version_id, route=route)
    first_look = functools.partial(_queue_first_look, payload=payload, evidence=evidence, draft=draft,
                                   workspace_id=workspace_id,
                                   note=resolved_note.card_dict() if resolved_note else None)
    run = start_system_run(db, wanted, workspace_id, first_look)
    if run is None:
        logger.warning("[HARNESS] Draft v%s of %s: its test could not start; no card", draft.version_number,
                       evidence.slug)
        return None
    return run.id


async def draft_one(workspace_id: str, payload: Mapping[str, Any]) -> Optional[UUID]:
    """Read the evidence again, write the draft (the one model call), save it and start its test; the test
    run's id, or None (logged) when no card will follow."""
    from core.jobs.worker import on_own_session
    from services.harness_prompt_draft import write_draft

    asked = await asyncio.to_thread(on_own_session, evidence_again, workspace_id, payload)
    if asked is None:
        logger.info("[HARNESS] %s: its evidence changed since the tick, or HARNESS may not act on it now; "
                    "nothing drafted", payload.get("slug"))
        return None
    key = f"{payload['run_id']}:{asked.evidence.slug}"
    try:
        if "failing" in inspect.signature(write_draft).parameters:
            text = await write_draft(asked.values, workspace_id, key, failing=asked.evidence.failing)
        else:
            text = await write_draft(asked.values, workspace_id, key)
    except Exception:
        logger.exception("[HARNESS] The draft of %s could not be written; no card", asked.evidence.slug)
        return None
    if text is None:
        return None
    return await asyncio.to_thread(on_own_session, save_and_test, workspace_id, payload, asked.evidence, text)


@job_handler(DRAFT_KIND, max_attempts=DRAFT_ATTEMPTS, concurrency=1, workspace_concurrency=1)
async def run_draft_job(job: Any) -> None:
    """One draft, by its payload; a payload naming no prompt, or a job with no workspace, does nothing."""
    payload = job.payload if isinstance(job.payload, dict) else {}
    needed = ("run_id", "seq", "prompt_id", "live_version_id", "evidence_run_id")
    if any(payload.get(key) is None for key in needed) or not job.workspace_id:
        logger.warning("[HARNESS] Draft job %s names no prompt", getattr(job, "id", None))
        return
    await draft_one(str(job.workspace_id), payload)


# ------------------------------------------------------------------ the card


def _look_again(db: Any, payload: Mapping[str, Any], workspace_id: str) -> None:
    poll = int(payload.get("poll") or 1)
    if poll >= VERDICT_POLLS:
        logger.warning("[HARNESS] The test of draft v%s of %s has not finished after %d looks; no card",
                       payload.get("draft_version"), payload.get("slug"), poll)
        return
    enqueue(db, PROPOSE_KIND, {**payload, "poll": poll + 1}, workspace_id=workspace_id,
            key=f"{payload['test_run_id']}:{poll + 1}", run_at=_later(VERDICT_POLL_SECONDS))
    db.commit()


def rationale_of(payload: Mapping[str, Any], run: Any) -> str:
    """The card's "Why": the evidence's failures, then the draft's counted test outcome."""
    from core.services.prompt_answers import arm_counts, one_line

    evidence = payload.get("evidence") if isinstance(payload.get("evidence"), Mapping) else {}
    ev_unjudged = int(evidence.get("unjudged") or 0)
    raw_failed = evidence.get("failed")
    failed_count = sum(1 for item in raw_failed if isinstance(item, Mapping)) if isinstance(raw_failed, (list, tuple)) else 0
    raw_results = getattr(run, "results", None)
    if isinstance(raw_results, (list, tuple)) and len(raw_results) > 0:
        d_cnt, l_cnt = arm_counts(raw_results, "draft"), arm_counts(raw_results, "live")
        d_pass, d_unjudged, l_pass, l_unjudged = d_cnt.passed, d_cnt.unjudged, l_cnt.passed, l_cnt.unjudged
    else:
        d_pass, d_unjudged = int(run.draft_passed or 0), 0
        l_pass, l_unjudged = int(run.live_passed or 0), 0
    draft_part = f"it passed {d_pass}" + (f" ({d_unjudged} could not be judged)" if d_unjudged else "")
    live_part = f"version {payload.get('live_version')} passed {l_pass}" + (
        f" ({l_unjudged} could not be judged)" if l_unjudged else "")
    template = RATIONALE_UNJUDGED if ev_unjudged > 0 else RATIONALE
    return template.format(
        live=payload.get("live_version"), name=one_line(payload.get("name") or payload.get("slug")),
        failed=failed_count, cases=evidence.get("cases_run"), unjudged=ev_unjudged,
        route=one_line(evidence.get("route")), draft=payload.get("draft_version"),
        test_outcome=f"{draft_part} and {live_part}",
    )


def _raise_card(db: Any, workspace_id: str, payload: Mapping[str, Any], run: Any) -> Any:
    """The card of a finished test, with the evidence, the test's result and the diff."""
    from core.models.system_prompts import SystemPromptVersion
    from core.services.prompt_history import line_diff
    from services.harness_prompt_card import card_evidence
    from services.harness_prompt_change import propose

    live, draft = db.get(SystemPromptVersion, run.live_version_id), db.get(SystemPromptVersion, run.draft_version_id)
    if live is None or draft is None:
        logger.warning("[HARNESS] A version tested for %s is gone; no card", payload.get("slug"))
        return None
    raw_note = payload.get("note")
    note = raw_note if (isinstance(raw_note, Mapping) and (draft.change_note or draft.aim)) else None
    evidence = card_evidence(payload["evidence"], run, line_diff(live.content, draft.content), draft.version_number,
                             note=note)
    return propose(db, workspace_id, int(payload["run_id"]), int(payload["seq"]), slug=str(payload["slug"]),
                   draft_version=draft.version_number, live_version=int(payload["live_version"]),
                   rationale=rationale_of(payload, run), diagnosis={"window": payload.get("window")},
                   evidence=evidence)


def settle_draft_test(db: Any, workspace_id: str, payload: Mapping[str, Any]) -> Any:
    """The card for a finished draft test (``harness_grants.Raised``), or None. A test still queued or running
    is looked at again; on the last look a run a restart stopped is closed first. A test that failed, or never
    finished, raises no card (logged with why)."""
    from core.models.system_prompts import RUN_ACTIVE_STATES, RUN_DONE, SystemPromptTestRun
    from core.services.prompt_run_reads import close_stopped_runs

    if int(payload.get("poll") or 1) >= VERDICT_POLLS:
        close_stopped_runs(db, UUID(str(payload["prompt_id"])))
    run = db.get(SystemPromptTestRun, UUID(str(payload["test_run_id"])))
    if run is None:
        logger.warning("[HARNESS] The test of draft v%s of %s is gone; no card", payload.get("draft_version"),
                       payload.get("slug"))
        return None
    if run.state in RUN_ACTIVE_STATES:
        _look_again(db, payload, workspace_id)
        return None
    if run.state != RUN_DONE:
        logger.warning("[HARNESS] The test of draft v%s of %s ended %s (%s); no card", payload.get("draft_version"),
                       payload.get("slug"), run.state, run.error)
        return None
    return _raise_card(db, workspace_id, payload, run)


@job_handler(PROPOSE_KIND, concurrency=1, workspace_concurrency=1)
async def run_propose_job(job: Any) -> None:
    """One look at a draft's test, by its payload; a payload naming no test, or a job with no workspace, does
    nothing."""
    from core.jobs.worker import on_own_session

    payload = job.payload if isinstance(job.payload, dict) else {}
    needed = ("run_id", "seq", "slug", "prompt_id", "test_run_id", "live_version", "evidence")
    if any(payload.get(key) is None for key in needed) or not job.workspace_id:
        logger.warning("[HARNESS] Propose job %s names no draft test", getattr(job, "id", None))
        return
    await asyncio.to_thread(on_own_session, settle_draft_test, str(job.workspace_id), payload)


__all__ = ["DRAFT_KIND", "PROPOSE_KIND", "TICK_KIND", "Asked", "draft_one", "evidence_again", "queue_tick",
           "rationale_of", "run_draft_job", "run_propose_job", "run_tick", "run_tick_job", "save_and_test",
           "settle_draft_test"]
