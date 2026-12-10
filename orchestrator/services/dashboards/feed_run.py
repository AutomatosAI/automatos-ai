"""PRD-300 §5.7 (US-111, US-112): one run of one tool feed, for the timer and for a trial. Stores nothing.

``run_tool_feed`` runs, in this order:

1. ``feeds.allowed.feed_problem`` (Composio on, the app connected, the action a read, off the deny list, in the
   action cache, its parameters fitting its cached input schema): a problem is the outcome, with its state and
   sentence, and nothing is called;
2. the Composio executor as the platform (``PLATFORM_AGENT_ID``, ``skip_validation=True``, the app's name), with
   the parameters' time words resolved now (``shapes.times.resolved_params``), inside
   ``asyncio.wait_for(..., config.DASHBOARD_FEED_TIMEOUT_SECONDS)``;
3. the answer taken out of the executor's result (``output_of``, as ``services/socials_results.py`` reads it);
4. ``rows_of``, ``looks_cut_off`` and ``apply_shape``: ``partial`` when the answer looks cut off, else ``ok``.

The outcome is a status (``ok``, ``partial``, ``failed``, ``not_connected``, ``unavailable``), the shaped data or
nothing, a sentence for a person or nothing, how long the run took, and on request the outline of the raw answer
(``outline_of``: its structure, never a value). **The provider's own error text never reaches a person or a
model:** it is logged on the server, and the outcome carries core's own sentence. A ``ShapeRefused`` sentence is
core's own and is kept. No exception leaves ``run_tool_feed``: anything unexpected is logged and is a failed run.

Database work runs through ``db_work`` (``await db_work(fn, *args)`` runs ``fn(db, *args)`` off the event loop),
so the caller chooses the session. The executor runs each call on a session of its own (``OwnSessionExecutor``)
unless the caller gives another: a test gives a fake one.
"""
from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Awaitable, Callable, Dict, Mapping, Optional

from sqlalchemy.orm import Session

from config import config
from modules.socials.recipes.toolkit import PLATFORM_AGENT_ID, error_of, output_of
from services.dashboards.feed_rows import utc_now
from services.dashboards.feeds.allowed import feed_problem
from services.dashboards.feeds.connected import app_labels, label_of
from services.dashboards.feeds.definition import Feed
from services.dashboards.feeds.problem import STATUS_FAILED, FeedProblem
from services.dashboards.shapes.apply import apply_shape, rows_of
from services.dashboards.shapes.cutoff import looks_cut_off
from services.dashboards.shapes.errors import ShapeRefused
from services.dashboards.shapes.outline import outline_of
from services.dashboards.shapes.times import resolved_params

logger = logging.getLogger(__name__)

STATUS_OK, STATUS_PARTIAL = "ok", "partial"
MILLISECONDS = 1000
SUCCESS_KEY, DATA_KEY, SUCCESSFUL_KEY, ERROR_KEY = "success", "data", "successful", "error"

NO_ANSWER = "{label} did not answer this time. The feed tries again at its next interval."
TIMED_OUT = ("{label} took longer than {seconds} seconds to answer, so this run was stopped. The feed tries again "
             "at its next interval.")
RUN_FAILED = "The feed could not be run this time. It tries again at its next interval."

DbWork = Callable[..., Awaitable[Any]]


@dataclass(frozen=True)
class FeedOutcome:
    """What one run of a feed gave: its state, the shaped data or nothing, a sentence for a person or nothing,
    how long it took, and (on request) the outline of the raw answer."""

    status: str
    data: Optional[Dict[str, Any]]
    error: Optional[str]
    took_ms: int
    outline: Any = None


@dataclass(frozen=True)
class ToolCall:
    """What a run needs from the database before it calls out: why it may not run (or None), and the app's name
    as a person reads it."""

    problem: Optional[FeedProblem]
    label: str


class OwnSessionExecutor:
    """The Composio executor on a session of its own for each call, closed when the call ends, so no request's
    or tick's session is held across a call to a third party."""

    async def execute(self, action: str, params: Dict[str, Any], agent_id: int, workspace_id: Any,
                      app_name: Optional[str] = None, skip_validation: bool = False) -> Dict[str, Any]:
        """``ComposioToolExecutor.execute`` on a new session."""
        from core.composio.tool_executor import ComposioToolExecutor
        from core.database.database import SessionLocal

        db = SessionLocal()
        try:
            return await ComposioToolExecutor(db).execute(action, params, agent_id, workspace_id,
                                                          app_name=app_name, skip_validation=skip_validation)
        finally:
            db.close()


def default_executor() -> Any:
    """The executor a run uses when its caller gives none (the one seam a test replaces)."""
    return OwnSessionExecutor()


def took_since(started: float) -> int:
    """Whole milliseconds since ``started`` (``time.monotonic``)."""
    return int((time.monotonic() - started) * MILLISECONDS)


def tool_call_of(db: Session, workspace_id: Any, feed: Feed) -> ToolCall:
    """Why the tool feed may not run in the workspace now (or None), and its app's name for a sentence."""
    app = feed.source["app"]
    return ToolCall(problem=feed_problem(db, workspace_id, feed), label=label_of(app_labels(db, (app,)), app))


def refusal_of(result: Any) -> Optional[str]:
    """The provider's own reason when the executor's result is a failure (for the server log only), else None."""
    if not isinstance(result, Mapping):
        return "the executor answered something that is not a result"
    data = result.get(DATA_KEY) if isinstance(result.get(DATA_KEY), Mapping) else {}
    if not result.get(SUCCESS_KEY) or data.get(SUCCESSFUL_KEY) is False:
        return error_of({ERROR_KEY: result.get(ERROR_KEY) or data.get(ERROR_KEY)})
    return None


def shaped_outcome(feed: Feed, answer: Any, params: Mapping[str, Any], now: datetime, started: float,
                   with_outline: bool) -> FeedOutcome:
    """The shape applied to the answer: ``partial`` when it looks cut off, ``ok`` otherwise, ``failed`` with the
    shape's own sentence when the answer does not fit."""
    outline = outline_of(answer) if with_outline else None
    try:
        rows = rows_of(feed.shape, answer)
        data = apply_shape(feed.shape, answer, now=now)
    except ShapeRefused as refused:
        return FeedOutcome(STATUS_FAILED, None, refused.message, took_since(started), outline)
    status = STATUS_PARTIAL if looks_cut_off(answer, rows, params) else STATUS_OK
    return FeedOutcome(status, data, None, took_since(started), outline)


async def _called(feed: Feed, workspace_id: Any, label: str, executor: Any, now: datetime, started: float,
                  with_outline: bool) -> FeedOutcome:
    """Call the action as the platform, within the timeout, and shape what it answers."""
    app, action = feed.source["app"], feed.source["action"]
    params = resolved_params(feed.source.get("params") or {}, now)
    seconds = int(config.DASHBOARD_FEED_TIMEOUT_SECONDS)
    try:
        result = await asyncio.wait_for(
            executor.execute(action, params, agent_id=PLATFORM_AGENT_ID, workspace_id=workspace_id,
                             app_name=app, skip_validation=True),
            timeout=seconds)
    except asyncio.TimeoutError:
        logger.warning("[dashboards] %s %s for the feed %s took over %ds", app, action, feed.key, seconds)
        return FeedOutcome(STATUS_FAILED, None, TIMED_OUT.format(label=label, seconds=seconds), took_since(started))
    refusal = refusal_of(result)
    if refusal is not None:
        logger.warning("[dashboards] %s %s for the feed %s failed: %s", app, action, feed.key, refusal)
        return FeedOutcome(STATUS_FAILED, None, NO_ANSWER.format(label=label), took_since(started))
    return shaped_outcome(feed, output_of(result), params, now, started, with_outline)


async def run_tool_feed(feed: Feed, workspace_id: Any, *, db_work: DbWork, executor: Optional[Any] = None,
                        now: Optional[datetime] = None, with_outline: bool = False) -> FeedOutcome:
    """Run a tool feed once in ``workspace_id`` and store nothing (module docstring). Never raises."""
    started = time.monotonic()
    try:
        call = await db_work(tool_call_of, workspace_id, feed)
        if call.problem is not None:
            return FeedOutcome(call.problem.status, None, call.problem.message, took_since(started))
        return await _called(feed, workspace_id, call.label, executor or default_executor(), now or utc_now(),
                             started, with_outline)
    except Exception:  # anything unexpected is a failed run, logged; the provider's text never reaches a person
        logger.exception("[dashboards] the feed %s of workspace %s could not be run", feed.key, workspace_id)
        return FeedOutcome(STATUS_FAILED, None, RUN_FAILED, took_since(started))


__all__ = [
    "DbWork", "FeedOutcome", "NO_ANSWER", "OwnSessionExecutor", "RUN_FAILED", "STATUS_OK", "STATUS_PARTIAL",
    "TIMED_OUT", "ToolCall", "default_executor", "refusal_of", "run_tool_feed", "shaped_outcome", "tool_call_of",
]
