"""Has the model a stored prompt runs on moved since its cases last ran? (PRD-294 §4.6, US-301 and US-302.)

**The check.** For each stored prompt with at least one test case and a live version, the route a run of its
cases would take now (``prompt_test_route``: the call site's service name, and the provider and model
``call_map.manager_route`` reaches with them) is compared with the route of the latest finished run in which
the live version answered (as the draft tested, or as the live version it was compared with). The route is the
service, the provider and the model; any of the three differing is a change. A prompt with no finished run on
its live version has nothing to compare and is never "changed". A prompt whose model is now not set, or not
allowed, is logged and skipped: no run could be made on it.

**The re-test.** A changed route starts a run of the prompt's cases on its live version (as both arms: the runner
answers each case once, with the live text, and records it for both) on the route it takes now, started by the
system (``started_by`` NULL), its job queued in the same transaction. One run of a prompt is queued or running at a
time (the runs table's partial unique index): a prompt with a run in progress is skipped this time, and the next
check catches the change. No prompt's text changes here, ever.

**A re-test that broke.** A run that ends ``failed`` (the model could not answer, the time ran out) leaves the
latest finished run on the old route, so the route still reads as moved. The check does not start that re-test
again on every save and every boot: once a re-test of the live version on the route it takes now has ended
``failed``, the next one waits ``RETRY_BROKEN_AFTER`` (:func:`broke_lately`).

**A system-started run.** :func:`start_system_run` is the one way the system starts a run, with no person behind
it: the re-test here, HARNESS's test of its own draft and its weekly watch of a change it made (PRD-294 §4.7,
``services.harness_prompt_jobs`` and ``services.harness_prompt_watch``). ``prompt_test_runs.start_run`` stays the
path of a signed-in person.

Reading only, apart from the run a re-test writes; every function takes the caller's session and runs off the
event loop.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Callable, List, Optional, Tuple
from uuid import UUID

from sqlalchemy import exists, or_
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from core.models.system_prompts import (
    RUN_DONE,
    RUN_FAILED,
    RUN_QUEUED,
    RUN_RUNNING,
    VERSION_LIVE,
    SystemPrompt,
    SystemPromptTestCase,
    SystemPromptTestRun,
    SystemPromptVersion,
)
from core.services.prompt_contracts import CONTRACTS

logger = logging.getLogger(__name__)

NOT_SET_LABEL = "not set"
# How long the check waits before it starts again a re-test that ended ``failed`` on the same route.
RETRY_BROKEN_AFTER = timedelta(hours=24)
OnStarted = Callable[[Session, SystemPromptTestRun], None]


@dataclass(frozen=True)
class RouteKey:
    """Where a prompt's calls go: the call site's service name, the provider and the model."""

    service: str
    provider: Optional[str]
    model: Optional[str]

    def label(self) -> str:
        """The model as a person reads it: ``model (provider)``."""
        if not self.model:
            return NOT_SET_LABEL
        return f"{self.model} ({self.provider})" if self.provider else self.model

    def as_dict(self) -> dict:
        return {"service": self.service, "provider": self.provider, "model": self.model}


def route_key(service: Optional[str], provider: Optional[str], model: Optional[str]) -> RouteKey:
    """A route with each part trimmed and an empty part read as none, so a stored "" equals a read None."""
    def part(value: Optional[str]) -> Optional[str]:
        text = (value or "").strip()
        return text or None

    return RouteKey(service=part(service) or "", provider=part(provider), model=part(model))


def route_changed(now: RouteKey, last: Optional[RouteKey]) -> bool:
    """True when the prompt ran before on ``last`` and ``now`` differs from it in service, provider or model.
    With no run yet there is nothing to compare: never changed."""
    return last is not None and now != last


@dataclass(frozen=True)
class RouteChange:
    """A prompt whose route moved: its live version, the route its last finished run used and the route now,
    that run and how many cases the live version failed in it."""

    prompt_id: UUID
    slug: str
    display_name: str
    live_version_id: UUID
    old: RouteKey
    new: RouteKey
    old_run_id: UUID
    old_failed: int


def run_route(run: SystemPromptTestRun) -> RouteKey:
    """The route a run recorded."""
    return route_key(run.route_service, run.route_provider, run.route_model)


def failed_on(run: SystemPromptTestRun, version_id: UUID) -> int:
    """The cases ``version_id`` failed in ``run``: its draft arm when it was the version tested, else its live arm."""
    if run.draft_version_id == version_id:
        return int(run.draft_failed or 0)
    return int(run.live_failed or 0)


def prompts_with_cases(db: Session) -> List[Tuple[SystemPrompt, SystemPromptVersion]]:
    """Every stored prompt that has a contract, a live version and at least one test case not deleted."""
    has_a_case = exists().where(SystemPromptTestCase.prompt_id == SystemPrompt.id,
                                SystemPromptTestCase.deleted_at.is_(None))
    rows = (db.query(SystemPrompt, SystemPromptVersion)
            .join(SystemPromptVersion, SystemPromptVersion.prompt_id == SystemPrompt.id)
            .filter(SystemPromptVersion.status == VERSION_LIVE, has_a_case)
            .order_by(SystemPrompt.slug).all())
    return [(prompt, live) for prompt, live in rows if prompt.slug in CONTRACTS]


def latest_finished_run(db: Session, prompt_id: UUID, version_id: UUID) -> Optional[SystemPromptTestRun]:
    """The latest finished (``done``) run of the prompt in which ``version_id`` answered, as draft or as live."""
    return (db.query(SystemPromptTestRun)
            .filter(SystemPromptTestRun.prompt_id == prompt_id, SystemPromptTestRun.state == RUN_DONE,
                    or_(SystemPromptTestRun.draft_version_id == version_id,
                        SystemPromptTestRun.live_version_id == version_id))
            .order_by(SystemPromptTestRun.started_at.desc()).first())


def route_now(db: Session, slug: str, workspace_id: str) -> Optional[RouteKey]:
    """The route a run of ``slug``'s cases would take now, read as a run reads it, with no model call; None when
    its model is not set or this install does not allow it."""
    from core.services.prompt_test_route import call_args, is_usable, where_it_goes

    args = call_args(slug, db, workspace_id)
    route = where_it_goes(args)
    return route_key(args.service, route.provider, route.model) if is_usable(route) else None


def _is(column: Any, value: Optional[str]) -> Any:
    """``column`` equals ``value``, where no value is NULL."""
    return column.is_(None) if value is None else column == value


def broke_lately(db: Session, prompt_id: UUID, version_id: UUID, route: RouteKey,
                 at: Optional[datetime] = None) -> bool:
    """A system re-test of ``version_id`` on ``route`` ended ``failed`` within ``RETRY_BROKEN_AFTER``: the check
    leaves it until then, so a model that cannot answer is not called again on every save, restamp and boot."""
    since = (at or datetime.utcnow()) - RETRY_BROKEN_AFTER  # the runs table keeps naive UTC, as its default does
    return db.query(SystemPromptTestRun.id).filter(
        SystemPromptTestRun.prompt_id == prompt_id, SystemPromptTestRun.state == RUN_FAILED,
        SystemPromptTestRun.started_by.is_(None),
        SystemPromptTestRun.draft_version_id == version_id, SystemPromptTestRun.live_version_id == version_id,
        SystemPromptTestRun.route_service == route.service, _is(SystemPromptTestRun.route_provider, route.provider),
        _is(SystemPromptTestRun.route_model, route.model),
        SystemPromptTestRun.started_at >= since).first() is not None


def change_of(db: Session, prompt: SystemPrompt, live: SystemPromptVersion, workspace_id: str) -> Optional[RouteChange]:
    """The prompt's route change, or None: no finished run on its live version, a model it cannot run on now,
    the same route, or a re-test on the new route that broke a short while ago (:func:`broke_lately`)."""
    last = latest_finished_run(db, prompt.id, live.id)
    if last is None:
        return None
    now = route_now(db, prompt.slug, workspace_id)
    if now is None:
        logger.warning("[prompt-route] %s: its model is not set or not allowed now; no re-test", prompt.slug)
        return None
    old = run_route(last)
    if not route_changed(now, old):
        return None
    if broke_lately(db, prompt.id, live.id, now):
        logger.info("[prompt-route] %s: its re-test on %s broke lately; the next one waits", prompt.slug, now.label())
        return None
    return RouteChange(prompt_id=prompt.id, slug=prompt.slug, display_name=prompt.display_name,
                       live_version_id=live.id, old=old, new=now, old_run_id=last.id,
                       old_failed=failed_on(last, live.id))


def _guarded_change(db: Session, prompt: SystemPrompt, live: SystemPromptVersion,
                    workspace_id: str) -> Optional[RouteChange]:
    """``change_of``; a prompt whose route cannot be read is logged and skipped, so it never hides the others."""
    try:
        return change_of(db, prompt, live, workspace_id)
    except Exception:
        logger.exception("[prompt-route] %s: its route could not be compared", prompt.slug)
        return None


def route_changes(db: Session, workspace_id: str) -> Tuple[RouteChange, ...]:
    """Every stored prompt with cases whose route moved since the latest finished run on its live version."""
    found = (_guarded_change(db, prompt, live, workspace_id) for prompt, live in prompts_with_cases(db))
    return tuple(change for change in found if change is not None)


def has_active_run(db: Session, prompt_id: UUID) -> bool:
    """A run of the prompt is queued or running."""
    return db.query(SystemPromptTestRun.id).filter(
        SystemPromptTestRun.prompt_id == prompt_id,
        SystemPromptTestRun.state.in_((RUN_QUEUED, RUN_RUNNING))).first() is not None


@dataclass(frozen=True)
class SystemRun:
    """A run the system starts: the prompt, the version tested (the draft arm), the version it is compared with
    (the live arm; the same version for a re-test) and the route it runs on."""

    prompt_id: UUID
    slug: str
    draft_version_id: UUID
    live_version_id: UUID
    route: RouteKey


def start_system_run(db: Session, wanted: SystemRun, workspace_id: str,
                     on_started: OnStarted) -> Optional[SystemPromptTestRun]:
    """A queued run started by the system (``started_by`` NULL), its job and ``on_started``'s writes in the same
    transaction, so they exist only if the run does. None, and nothing written, while another run of the prompt is
    queued or running (logged). Commits."""
    from core.services.prompt_run_reads import close_stopped_runs
    from core.services.prompt_test_runner import queue_run

    close_stopped_runs(db, wanted.prompt_id)
    if has_active_run(db, wanted.prompt_id):
        logger.info("[prompt-run] %s: a run is in progress; no system run now", wanted.slug)
        return None
    run = SystemPromptTestRun(
        prompt_id=wanted.prompt_id, draft_version_id=wanted.draft_version_id, live_version_id=wanted.live_version_id,
        route_service=wanted.route.service, route_provider=wanted.route.provider, route_model=wanted.route.model,
        started_by=None, state=RUN_QUEUED,
    )
    db.add(run)
    try:
        db.flush()
    except IntegrityError:
        db.rollback()
        logger.info("[prompt-run] %s: another run started meanwhile; no system run now", wanted.slug)
        return None
    queue_run(db, run.id, workspace_id)
    on_started(db, run)
    db.commit()
    return run


def start_retest(db: Session, change: RouteChange, workspace_id: str,
                 on_started: OnStarted) -> Optional[SystemPromptTestRun]:
    """A queued run of the prompt's cases on its live version, on the route it takes now, started by the system
    (:func:`start_system_run`). None, and nothing written, while another run of the prompt is queued or running:
    the next check catches the change."""
    wanted = SystemRun(prompt_id=change.prompt_id, slug=change.slug, draft_version_id=change.live_version_id,
                       live_version_id=change.live_version_id, route=change.new)
    run = start_system_run(db, wanted, workspace_id, on_started)
    if run is not None:
        logger.info("[prompt-route] %s: route moved from %s to %s; re-test %s queued",
                    change.slug, change.old.label(), change.new.label(), run.id)
    return run


__all__ = [
    "NOT_SET_LABEL", "RETRY_BROKEN_AFTER", "RouteChange", "RouteKey", "broke_lately", "change_of", "failed_on",
    "has_active_run", "latest_finished_run",
    "prompts_with_cases", "route_changed", "route_changes", "route_key", "route_now", "run_route", "start_retest",
    "SystemRun", "start_system_run",
]
