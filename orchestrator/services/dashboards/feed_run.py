"""PRD-300 §5.7 (US-111, US-112): one run of one tool feed, for the timer and for a trial. Stores nothing.

``run_tool_feed`` runs, in this order:

1. ``feeds.allowed.feed_problem`` (Composio on, the app connected, the action a read, off the deny list, in the
   action cache, its parameters fitting its cached input schema): a problem is the outcome, with its state and
   sentence, and nothing is called;
2. the Composio executor as the platform (``PLATFORM_AGENT_ID``, ``skip_validation=True``, the app's name), with
   the parameters' time words resolved now (``shapes.times.resolved_params``), inside
   ``asyncio.wait_for(..., config.DASHBOARD_FEED_TIMEOUT_SECONDS)``;
3. the answer taken out of the executor's result (``output_of``, as ``services/socials_results.py`` reads it);
4. off the event loop (``asyncio.to_thread``, ``shaped_in_bounds``): an answer larger than
   ``config.DASHBOARD_FEED_MAX_ANSWER_BYTES`` as JSON is a failed run with ``TOO_LARGE``, never shaped; else
   ``rows_of`` and ``shaped_answer``, then ``partial_said.run_partial``: ``partial`` when the answer looks cut off,
   when a figure may cover only the first page, or when the shape left rows out (rows not counted, rows dated in
   the future), with a sentence for each reason but the first, which the tile says itself; else ``ok``;
5. ``feeds.unread_said.fields_said``: a field the shape names that no row has and the action's schema does not name
   is a failed run with the closest names; any other field nothing was read from is the outcome's ``note``.

The outcome is a status (``ok``, ``partial``, ``failed``, ``not_connected``, ``unavailable``), the shaped data or
nothing, a sentence for a person or nothing, how long the run took, and on request the outline of the raw answer
(``outline_of``: its structure, never a value). That outline shows only the keys core knows from outside the
answer: the property names of the action's cached output schema (``output_schema``, ``schema_names``) and the
names the executor wraps an answer in (``ENVELOPE_KEYS``). When the stored schema names nothing, no key is shown
and the outcome says so (``keys_hidden``). **The provider's own error text never reaches a person or a
model:** it is logged on the server, and the outcome carries core's own sentence. A ``ShapeRefused`` sentence is
core's own and is kept. No exception leaves ``run_tool_feed``: anything unexpected is logged and is a failed run.

Database work runs through ``db_work`` (``await db_work(fn, *args)`` runs ``fn(db, *args)`` off the event loop),
so the caller chooses the session. The executor runs each call on a session of its own (``OwnSessionExecutor``)
unless the caller gives another: a test gives a fake one. It is the Composio executor with one difference
(``feed_executor_type``): it remembers no entity of the answer, so nothing of a feed's answer is kept outside its
shaped data.
"""
from __future__ import annotations

import asyncio
import functools
import json
import logging
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Awaitable, Callable, Dict, FrozenSet, Mapping, Optional

from sqlalchemy.orm import Session

from config import config
from modules.socials.recipes.toolkit import PLATFORM_AGENT_ID, error_of, output_of
from services.dashboards.feed_rows import utc_now
from services.dashboards.feeds.allowed import feed_problem
from services.dashboards.feeds.connected import app_labels, cached_action, label_of
from services.dashboards.feeds.definition import Feed
from services.dashboards.feeds.schema_outline import declared_outline
from services.dashboards.feeds.problem import STATUS_FAILED, FeedProblem
from services.dashboards.feeds.unread_said import declared_note, fields_said, lists_said
from services.dashboards.partial_said import run_partial
from services.dashboards.shapes.apply import rows_of, shaped_answer
from services.dashboards.shapes.check import ROWS
from services.dashboards.shapes.errors import ShapeRefused
from services.dashboards.shapes.outline import outline_of, schema_names
from services.dashboards.shapes.times import resolved_params

logger = logging.getLogger(__name__)

STATUS_OK, STATUS_PARTIAL = "ok", "partial"
MILLISECONDS = 1000
SUCCESS_KEY, DATA_KEY, SUCCESSFUL_KEY, ERROR_KEY = "success", "data", "successful", "error"
# The names an answer can still be wrapped in after ``output_of`` (Composio's envelope, as the client keeps it).
ENVELOPE_KEYS = frozenset({DATA_KEY, SUCCESSFUL_KEY, ERROR_KEY})

NO_ANSWER = "{label} did not answer this time. The feed tries again at its next interval."
TIMED_OUT = ("{label} took longer than {seconds} seconds to answer, so this run was stopped. The feed tries again "
             "at its next interval.")
RUN_FAILED = "The feed could not be run this time. It tries again at its next interval."
TOO_LARGE = ("{label} answered more than {megabytes:g} MB, more than a feed shapes. Ask it for less, with a filter or a "
             "limit in the feed's parameters.")
BYTES_PER_MEGABYTE = 1024 * 1024

DbWork = Callable[..., Awaitable[Any]]


@dataclass(frozen=True)
class FeedOutcome:
    """What one run of a feed gave: its state, the shaped data or nothing, a sentence for a person or nothing (for
    ``partial``, why the figures may not be the whole; ``partial_said``), how long it took, and (on request) the outline of the raw answer. ``note`` is for a person who tries the feed: a
    field the shape names that nothing was read from. ``declared_note`` is the one for a server key or an agent: what
    the source's own description says of those fields, whatever came back (``feeds.unread_said``). ``retry_after``
    is how many seconds a live (datasource) feed's source asked to be left alone (its 429 ``Retry-After``, set by
    the telemetry runner): the next run waits at least that long (``feed_claims.next_after``). A tool feed's run
    leaves it None: the executor does not pass the provider's headers on, so a rate-limited tool feed backs off by
    its interval like any failure."""

    status: str
    data: Optional[Dict[str, Any]]
    error: Optional[str]
    took_ms: int
    outline: Any = None
    keys_hidden: bool = False
    note: Optional[str] = None
    declared_note: Optional[str] = None
    retry_after: Optional[int] = None
    # The source said its figures may no longer be shown (a cluster datasource's namespace taken away): storing
    # this failed run clears the feed's last figures too, where any other failure keeps them.
    clears_data: bool = False
    # With ``outline``: the outline the source declares for its answer, the same whatever came back (an action's
    # output schema, ``feeds.schema_outline``; a module type's fields; core's own declared outlines). A server key or
    # an agent is given this one (``maker_answers.told_outline``). None when the source declares none.
    declared_outline: Any = None


@dataclass(frozen=True)
class ToolCall:
    """What a run needs from the database before it calls out: why it may not run (or None), the app's name as a
    person reads it, the keys an outline of its answer may show (``known``: empty when the action's stored output
    schema names nothing), and that schema."""

    problem: Optional[FeedProblem]
    label: str
    known: FrozenSet[str] = frozenset()
    output_schema: Optional[Mapping[str, Any]] = None


@functools.lru_cache(maxsize=1)
def feed_executor_type() -> type:
    """``ComposioToolExecutor`` for a feed: the same ``execute`` (the gate, the deny list, the connection), except
    that it keeps nothing of an answer. The executor's own ``_extract_and_store_entities`` copies names, addresses
    and ids from a successful answer into the workspace's short-lived tool context; a feed's answer is never kept
    (§5.6), so this one remembers nothing. Made on first use, as the executor is imported only when a run calls."""
    from core.composio.tool_executor import ComposioToolExecutor

    class FeedToolExecutor(ComposioToolExecutor):
        """The Composio executor of a dashboard feed: remembers no entity of an answer."""

        def _extract_and_store_entities(self, *args: Any, **kwargs: Any) -> None:
            """A feed's answer is never kept outside its shaped data (PRD-300 §5.6): nothing is stored."""
            return None

    return FeedToolExecutor


class OwnSessionExecutor:
    """The feed's Composio executor (``feed_executor_type``) on a session of its own for each call, closed when
    the call ends, so no request's or tick's session is held across a call to a third party."""

    async def execute(self, action: str, params: Dict[str, Any], agent_id: int, workspace_id: Any,
                      app_name: Optional[str] = None, skip_validation: bool = False) -> Dict[str, Any]:
        """``ComposioToolExecutor.execute`` on a new session, keeping nothing of the answer."""
        from core.database.database import SessionLocal

        db = SessionLocal()
        try:
            return await feed_executor_type()(db).execute(action, params, agent_id, workspace_id,
                                                          app_name=app_name, skip_validation=skip_validation)
        finally:
            db.close()


def default_executor() -> Any:
    """The executor a run uses when its caller gives none (the one seam a test replaces)."""
    return OwnSessionExecutor()


def took_since(started: float) -> int:
    """Whole milliseconds since ``started`` (``time.monotonic``)."""
    return int((time.monotonic() - started) * MILLISECONDS)


def known_keys(output_schema: Any) -> FrozenSet[str]:
    """The keys an outline of the action's answer may show: the property names of its cached output schema and the
    envelope's names; none at all when the schema names nothing."""
    named = schema_names(output_schema)
    return named | ENVELOPE_KEYS if named else frozenset()


def tool_call_of(db: Session, workspace_id: Any, feed: Feed) -> ToolCall:
    """Why the tool feed may not run in the workspace now (or None), its app's name for a sentence, the keys an
    outline of its answer may show, and the action's output schema."""
    app, action = feed.source["app"], feed.source["action"]
    row = cached_action(db, app, action)
    schema = row.output_schema if row is not None else None
    return ToolCall(problem=feed_problem(db, workspace_id, feed), label=label_of(app_labels(db, (app,)), app),
                    known=known_keys(schema), output_schema=schema)


def refusal_of(result: Any) -> Optional[str]:
    """The provider's own reason when the executor's result is a failure (for the server log only), else None."""
    if not isinstance(result, Mapping):
        return "the executor answered something that is not a result"
    data = result.get(DATA_KEY) if isinstance(result.get(DATA_KEY), Mapping) else {}
    if not result.get(SUCCESS_KEY) or data.get(SUCCESSFUL_KEY) is False:
        return error_of({ERROR_KEY: result.get(ERROR_KEY) or data.get(ERROR_KEY)})
    return None


def shaped_outcome(feed: Feed, answer: Any, params: Mapping[str, Any], now: datetime, started: float,
                   known: Optional[FrozenSet[str]], output_schema: Any = None) -> FeedOutcome:
    """The shape applied to the answer: ``partial`` (with its sentence, step 4) or ``ok``, ``failed`` with a
    sentence when the answer does not fit or a field of the shape does not exist (step 5). With ``known`` (None: no
    outline is asked for), the outline of the answer showing only those keys."""
    outline = outline_of(answer, known) if known is not None else None
    declared = declared_outline(output_schema) if known is not None else None
    hidden = known is not None and not known

    def failed(sentence: str) -> FeedOutcome:
        return FeedOutcome(STATUS_FAILED, None, sentence, took_since(started), outline, hidden,
                           declared_outline=declared)

    try:
        rows = rows_of(feed.shape, answer)
    except ShapeRefused as refused:
        return failed(refused.message + lists_said(output_schema, feed.shape.get(ROWS)))
    try:
        shaped = shaped_answer(feed.shape, answer, now=now)
    except ShapeRefused as refused:
        return failed(refused.message)
    said = fields_said(feed.shape, answer, output_schema)
    if said.refused is not None:
        return failed(said.refused)
    partial, sentence = run_partial(feed.shape, answer, rows, params, shaped)
    return FeedOutcome(STATUS_PARTIAL if partial else STATUS_OK, shaped.data, sentence, took_since(started), outline,
                       hidden, said.note, declared_note(feed.shape, output_schema), declared_outline=declared)


def answer_bytes(answer: Any) -> int:
    """The size of an app's answer as compact JSON, in bytes (a value JSON cannot hold is counted as its text)."""
    return len(json.dumps(answer, separators=(",", ":"), default=str).encode("utf-8"))


def shaped_in_bounds(feed: Feed, answer: Any, params: Mapping[str, Any], now: datetime, started: float,
                     known: Optional[FrozenSet[str]], output_schema: Any, label: str) -> FeedOutcome:
    """``shaped_outcome``, unless the answer is larger than ``config.DASHBOARD_FEED_MAX_ANSWER_BYTES``: then a failed
    run with ``TOO_LARGE``. Synchronous and CPU-bound, so a run calls it off the event loop."""
    cap = int(config.DASHBOARD_FEED_MAX_ANSWER_BYTES)
    if answer_bytes(answer) > cap:
        logger.warning("[dashboards] the answer for the feed %s is over %d bytes and was not shaped", feed.key, cap)
        return FeedOutcome(STATUS_FAILED, None, TOO_LARGE.format(label=label, megabytes=cap / BYTES_PER_MEGABYTE),
                           took_since(started))
    return shaped_outcome(feed, answer, params, now, started, known, output_schema)


@dataclass(frozen=True)
class Called:
    """What an app's action answered (``answer``), or the sentence for a person when it did not (``failed``)."""

    answer: Any = None
    failed: Optional[str] = None


async def call_action(app: str, action: str, params: Mapping[str, Any], workspace_id: Any, label: str,
                      executor: Any, about: str) -> Called:
    """Call an app's action as the platform within the feed timeout: its answer, or a sentence when it timed out or
    failed (the provider's own words go to the server log only, naming ``about``). The one way dashboards call an
    app."""
    seconds = int(config.DASHBOARD_FEED_TIMEOUT_SECONDS)
    try:
        result = await asyncio.wait_for(
            executor.execute(action, dict(params), agent_id=PLATFORM_AGENT_ID, workspace_id=workspace_id,
                             app_name=app, skip_validation=True),
            timeout=seconds)
    except asyncio.TimeoutError:
        logger.warning("[dashboards] %s %s for %s took over %ds", app, action, about, seconds)
        return Called(failed=TIMED_OUT.format(label=label, seconds=seconds))
    refusal = refusal_of(result)
    if refusal is not None:
        logger.warning("[dashboards] %s %s for %s failed: %s", app, action, about, refusal)
        return Called(failed=NO_ANSWER.format(label=label))
    return Called(answer=output_of(result))


async def _called(feed: Feed, workspace_id: Any, call: ToolCall, executor: Any, now: datetime, started: float,
                  with_outline: bool) -> FeedOutcome:
    """Call the action as the platform, within the timeout, and shape what it answers."""
    params = resolved_params(feed.source.get("params") or {}, now)
    called = await call_action(feed.source["app"], feed.source["action"], params, workspace_id, call.label, executor,
                               f"the feed {feed.key}")
    if called.failed is not None:
        return FeedOutcome(STATUS_FAILED, None, called.failed, took_since(started))
    return await asyncio.to_thread(shaped_in_bounds, feed, called.answer, params, now, started,
                                   call.known if with_outline else None, call.output_schema, call.label)


async def run_tool_feed(feed: Feed, workspace_id: Any, *, db_work: DbWork, executor: Optional[Any] = None,
                        now: Optional[datetime] = None, with_outline: bool = False) -> FeedOutcome:
    """Run a tool feed once in ``workspace_id`` and store nothing (module docstring). Never raises."""
    started = time.monotonic()
    try:
        call = await db_work(tool_call_of, workspace_id, feed)
        if call.problem is not None:
            return FeedOutcome(call.problem.status, None, call.problem.message, took_since(started))
        return await _called(feed, workspace_id, call, executor or default_executor(), now or utc_now(), started,
                             with_outline)
    except Exception:  # anything unexpected is a failed run, logged; the provider's text never reaches a person
        logger.exception("[dashboards] the feed %s of workspace %s could not be run", feed.key, workspace_id)
        return FeedOutcome(STATUS_FAILED, None, RUN_FAILED, took_since(started))


__all__ = [
    "Called", "DbWork", "ENVELOPE_KEYS", "FeedOutcome", "NO_ANSWER", "OwnSessionExecutor", "RUN_FAILED", "STATUS_OK",
    "STATUS_PARTIAL", "TIMED_OUT", "TOO_LARGE", "ToolCall", "answer_bytes", "default_executor", "feed_executor_type",
    "known_keys", "refusal_of", "call_action", "run_tool_feed", "shaped_in_bounds", "shaped_outcome", "tool_call_of",
]
