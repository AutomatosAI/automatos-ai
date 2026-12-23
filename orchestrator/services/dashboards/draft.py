"""PRD-300 §5.13 (US-202): a draft, a dashboard's document checked and read with its feeds' data, never stored.

``draft_dashboard`` serves ``POST /api/dashboards/draft``; ``check_draft`` is also what Auto's draft tool runs
(it runs no feed). A manager's act.

1. ``check_draft``: a manager only (403); with ``dashboard_id``, a dashboard of the caller's workspace that the
   caller may change (404 otherwise, as everywhere), whose surface id the draft takes; without it, the fixed
   ``DRAFT_SURFACE_ID``. Then the checks a save runs (``checks.checked_document``: the page, the feeds' structure,
   whether the workspace may have each feed), not the note and not the workspace's limit of tool feeds: a draft
   is not stored. 422 with the check's sentence.
2. Each feed is read once, up to ``config.DASHBOARD_FEEDS_AT_ONCE_PER_WORKSPACE`` of them at once (a draft is one
   workspace's work, as a tick's share of one workspace is), started in the document's order so the hour's trials
   go to the first feeds, and the states are kept in that order. The pieces of database work run one at a time
   (``one_at_a_time``): the request's session is one session, never used by two threads at once. A tool feed
   goes through the trial path: it counts as a trial (``trial.tries_refused``, ``trial.record_trial``: the "feed
   tried" audit row, committed before the app is called) and runs through ``feed_run.run_tool_feed``; past
   the hour's trials (``config.DASHBOARD_FEED_TRIES_PER_HOUR``, and for a server key or an agent its share) its state
   is ``unavailable`` with the refusal's sentence, and the draft still answers. An automatos or a module feed is
   read now as the caller (``view_reads``).

The answer is ``{"document", "messages"}``: the checked document, and one message, the document with the data
model ``{"feeds": states}`` (states as ``feed_states`` writes them; a feed's ``thresholds`` in its state, as a saved
dashboard's). The only rows written are the trials' audit
rows. The data is for the person's screen, never given to a model.
"""
from __future__ import annotations

import asyncio
import logging
from datetime import datetime
from typing import Any, Awaitable, Dict, List, Optional, Sequence, Tuple

from sqlalchemy.orm import Session

from config import config
from core.auth.dependencies import RequestContext
from services.a2ui_pages.document import DASHBOARD_SURFACE_PREFIX, dashboard_surface_id, with_data_model
from services.dashboards.access import check_manager, dashboard_key, managed_dashboard
from services.dashboards.checks import CheckedVersion, checked_document
from services.dashboards.feed_rows import utc_now
from services.dashboards.feed_run import STATUS_OK, STATUS_PARTIAL, DbWork, FeedOutcome, run_tool_feed
from services.dashboards.feed_states import (
    data_model_of, datasource_sources, outcome_state, read_source, state_of, tool_sources,
)
from services.dashboards.feeds.definition import KIND_AUTOMATOS, KIND_DATASOURCE, KIND_TOOL, Feed
from services.dashboards.feeds.describe import describe
from services.dashboards.feeds.problem import STATUS_UNAVAILABLE
from services.dashboards.makers import maker_of
from services.dashboards.shown import shown_digests
from services.dashboards.telemetry.runner import run_datasource_feed
from services.dashboards.trial import note_for, record_trial, tries_refused
from services.dashboards.view_reads import automatos_outcome, module_outcome
from services.module_host.module_pages import PageCaller
from services.page_documents import store

logger = logging.getLogger(__name__)

DRAFT_SURFACE_ID = DASHBOARD_SURFACE_PREFIX + "draft"
GOOD_STATUSES = (STATUS_OK, STATUS_PARTIAL)
NOTE_KEY = "note"
# One feed of a draft: its state, and what the run said of the fields its shape names.
StateAndNote = Tuple[Dict[str, Any], Optional[str]]


def check_draft(db: Session, caller: PageCaller, document: Any, dashboard_id: Optional[Any] = None) -> CheckedVersion:
    """Step 1 of the module docstring: the draft's document checked as a save checks it, but for the note and
    the limit. 403, 404 or 422 with a sentence. Writes nothing."""
    from services.dashboards.telemetry.agent_datasources import calling_agent_id_of

    check_manager(caller)
    surface_id, kept = DRAFT_SURFACE_ID, frozenset()
    if dashboard_id is not None:
        dashboard = managed_dashboard(db, caller, dashboard_id)
        surface_id, kept = dashboard_surface_id(dashboard.id), shown_digests(db, caller.workspace_id, dashboard.id)
    return checked_document(db, caller.workspace_id, document, surface_id, agent_id=calling_agent_id_of(caller),
                            maker=maker_of(caller) is not None, kept=kept)


def draft_base_version(db: Session, caller: PageCaller, dashboard_id: Any) -> Optional[str]:
    """The version shown now of the dashboard a draft changes, which saving the draft names as the one it was made
    from (``base_version``), so a version saved meanwhile is never overwritten; None when none is shown."""
    shown = store.live_rows(db, dashboard_key(caller.workspace_id, dashboard_id)).shown
    return str(shown.id) if shown is not None else None


def admit_draft_feed(db: Session, caller: PageCaller, feed: Feed) -> Optional[str]:
    """Count one tool feed of a draft as a trial: None with its audit row added, or the sentence that refuses the
    caller one more trial this hour (``trial.tries_refused``; nothing written). Does not commit."""
    refused = tries_refused(db, caller)
    if refused is None:
        record_trial(db, caller, feed)
    return refused


def draft_sources(db: Session, workspace_id: Any, checked: CheckedVersion) -> Dict[str, Dict[str, Any]]:
    """Each tool or datasource feed's ``source`` for a state, by key."""
    return {**tool_sources(db, checked.feeds), **datasource_sources(db, workspace_id, checked.feeds)}


def tool_draft_state(feed: Feed, source: Dict[str, Any], outcome: FeedOutcome, now: datetime) -> Dict[str, Any]:
    """A tool or datasource feed's state from its one run in a draft: tried now, fetched now when it worked, with
    the feed's thresholds as a saved dashboard's state has them, so a draft and a card draw the same Warn and
    Critical lines as the saved page."""
    fetched = now if outcome.status in GOOD_STATUSES else None
    return state_of(outcome.status, source, said=describe(feed), data=outcome.data, error=outcome.error,
                    fetched_at=fetched, every=feed.every, took_ms=outcome.took_ms, tried_at=now,
                    thresholds=feed.thresholds)


async def _tool_state(feed: Feed, caller: PageCaller, source: Dict[str, Any], db_work: DbWork,
                      executor: Optional[Any], now: datetime) -> StateAndNote:
    """One tool or datasource feed of a draft: counted as a trial and run, or ``unavailable`` past the hour's trials."""
    refused = await db_work(admit_draft_feed, caller, feed)
    if refused is not None:
        return state_of(STATUS_UNAVAILABLE, source, said=describe(feed), error=refused, every=feed.every,
                        thresholds=feed.thresholds), None
    if feed.kind == KIND_DATASOURCE:
        outcome = await run_datasource_feed(feed, caller.workspace_id, db_work=db_work, now=now)
    else:
        outcome = await run_tool_feed(feed, caller.workspace_id, db_work=db_work, executor=executor, now=now)
    return tool_draft_state(feed, source, outcome, now), note_for(caller, outcome)


async def _read_state(feed: Feed, caller: PageCaller, ctx: Optional[RequestContext], db_work: DbWork,
                      now: datetime) -> StateAndNote:
    """One automatos or module feed of a draft, read now as the caller."""
    if feed.kind == KIND_AUTOMATOS:
        outcome = await db_work(automatos_outcome, ctx, caller, feed, now)
    else:
        outcome = await db_work(module_outcome, caller, feed, now, ctx is None)
    return outcome_state(outcome, feed, read_source(feed), now), note_for(caller, outcome)


async def _until_done(running: "asyncio.Future[Any]", name: str) -> None:
    """Wait for a piece of database work whose caller was cancelled to end, however often the wait is cancelled
    too: cancelling the caller does not stop the thread that runs it. Its own error is logged, not raised."""
    while not running.done():
        try:
            await asyncio.wait({running})
        except asyncio.CancelledError:
            continue  # the caller re-raises its cancellation once the work has ended
    if not running.cancelled() and running.exception() is not None:
        logger.error("[dashboards] the draft's database work %s failed after the draft was stopped", name,
                     exc_info=running.exception())


def one_at_a_time(db_work: DbWork) -> DbWork:
    """``db_work`` that runs one piece at a time, in the order asked (``asyncio.Lock`` is first come, first
    served): a draft's feeds run at once, but the request's one session is never used by two threads. A piece
    runs as its own task behind ``asyncio.shield``: when the draft is cancelled, the lock is held until the
    piece's thread has ended, and then the cancellation goes on."""
    lock = asyncio.Lock()

    async def work(fn: Any, *args: Any) -> Any:
        async with lock:
            running = asyncio.ensure_future(db_work(fn, *args))
            try:
                return await asyncio.shield(running)
            except asyncio.CancelledError:
                await _until_done(running, getattr(fn, "__name__", repr(fn)))
                raise

    return work


async def in_order(runs: Sequence[Awaitable[Any]]) -> List[Any]:
    """Each run's answer, in the order given. When one raises (or the draft is cancelled), the others still
    running are cancelled and waited for, so none outlives the call, and the error goes on to the caller."""
    tasks = [asyncio.ensure_future(run) for run in runs]
    try:
        return list(await asyncio.gather(*tasks))
    except BaseException:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise


async def _feed_state(feed: Feed, caller: PageCaller, ctx: Optional[RequestContext],
                      sources: Dict[str, Dict[str, Any]], db_work: DbWork, executor: Optional[Any], now: datetime,
                      bound: asyncio.Semaphore) -> Dict[str, Any]:
    """One feed of a draft, within ``bound``: its state, with the note for a server key or an agent."""
    async with bound:
        if feed.kind in (KIND_TOOL, KIND_DATASOURCE):
            state, note = await _tool_state(feed, caller, sources[feed.key], db_work, executor, now)
        else:
            state, note = await _read_state(feed, caller, ctx, db_work, now)
    return {**state, NOTE_KEY: note} if note and ctx is None else state


async def draft_states(caller: PageCaller, document: Any, dashboard_id: Optional[Any], *, db_work: DbWork,
                       ctx: Optional[RequestContext], executor: Optional[Any] = None,
                       now: Optional[datetime] = None) -> Tuple[CheckedVersion, Dict[str, Dict[str, Any]]]:
    """The draft checked, and each of its feeds' states (module docstring). ``ctx`` is None for a server key and an
    agent, who are nobody to run one of core's reads as: that feed is then not run, and each state also has
    ``trial.note_for`` them when there is one (a person's screen draws the states, and takes none). Raises
    ``PageProblem``."""
    moment = now or utc_now()
    work = one_at_a_time(db_work)
    checked = await work(check_draft, caller, document, dashboard_id)
    sources = await work(draft_sources, caller.workspace_id, checked)
    bound = asyncio.Semaphore(max(1, int(config.DASHBOARD_FEEDS_AT_ONCE_PER_WORKSPACE)))
    states = await in_order([_feed_state(feed, caller, ctx, sources, work, executor, moment, bound)
                             for feed in checked.feeds])
    return checked, {feed.key: state for feed, state in zip(checked.feeds, states)}


async def draft_dashboard(caller: PageCaller, document: Any, dashboard_id: Optional[Any], *, db_work: DbWork,
                          ctx: RequestContext, executor: Optional[Any] = None,
                          now: Optional[datetime] = None) -> Dict[str, Any]:
    """The draft checked and read once with its feeds' data (module docstring). ``db_work`` runs each piece of
    database work off the event loop and commits it. Raises ``PageProblem`` (403, 404 or 422); never 429."""
    checked, states = await draft_states(caller, document, dashboard_id, db_work=db_work, ctx=ctx, executor=executor,
                                         now=now)
    return {"document": checked.document, "messages": [with_data_model(checked.document, data_model_of(states))]}


__all__ = [
    "DRAFT_SURFACE_ID", "admit_draft_feed", "check_draft", "draft_base_version", "draft_dashboard", "draft_states",
    "in_order", "one_at_a_time", "tool_draft_state",
]
