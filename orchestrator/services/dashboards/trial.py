"""PRD-300 §5.9, §5.10 (US-112): one feed definition run once, storing nothing. A manager's act.

``try_feed`` serves ``POST /api/dashboards/feeds/try`` and Auto's trial tool alike; ``dashboard_sources`` serves
``GET /api/dashboards/sources`` and Auto's sources tool (a manager's: what a feed can read, ``feeds.sources``).
Since 23 Dec 2026 a datasource's outline, read now from the datasource, is a trial too (``admit_outline_read``):
it counts against the hour's trials and writes the "feed tried" audit row, and a server key needs
``dashboards:write`` for it (``OUTLINE_NEEDS_WRITE``).

1. ``admit_trial`` (on the database, through ``db_work``): a manager only (403); a trial left this hour
   (``tries_refused``: 429 with its sentence; "The hour's trials" below); the
   definition checked as a save checks it (``checked_feed``, then ``feed_problem``, then for a server key or an
   agent its shape's list positions, ``checks.check_makers_positions``: 422 with the sentence); then
   the audit row "feed tried", naming the source (the app and the action, the read, or the module and the type),
   never a parameter's value or the answer. The caller's ``db_work`` commits it before anything runs.
2. The run, in the caller's workspace and no other: a tool feed through ``feed_run.run_tool_feed``; a module feed
   and an automatos feed read now as the caller (``view_reads``). **With no request context** (Auto's tool has
   none), an automatos feed is not run: the answer is its read's declared outline, with no data.

**The hour's trials** (``tries_refused``, counted from the "feed tried" audit rows, under the workspace's trial lock,
``locks.hold_workspace``, held until the audit row is committed, so two trials at once never both pass the last
place). Every trial counts: this one, each tool or datasource feed of a draft, a parameter's choices read, a
datasource's outline read and a chat tile, from people, server keys and agents alike. A workspace makes at most
``config.DASHBOARD_FEED_TRIES_PER_HOUR``. Since 23 Dec 2026, within that hour one server key or one agent makes at
most ``config.DASHBOARD_FEED_TRIES_PER_MAKER_PER_HOUR`` (its rows: its kind as the actor, its id in the details), and
server keys and agents together never take the last ``config.DASHBOARD_FEED_TRIES_KEPT_FOR_PEOPLE``: those are kept
for people. A person is held to the workspace's hour alone. Each refusal is its own sentence.

The answer is ``{"status", "data", "outline", "error", "took_ms", "keys_hidden", "note"}``: the shaped data for a person,
and apart from it the outline of the raw answer (``outline_of``: its structure, never a value, showing only the keys
core knows from outside the answer), so a caller that may show only structure (Auto) takes ``outline`` and leaves
``data``. ``keys_hidden`` is true when a tool action's stored output schema names nothing, so no key is shown.
``note`` says which field of the shape nothing was read from (``feeds.unread_said``), or is nothing; a server key and
an agent get the one written from the source's own description alone (``note_for``). The
route answers the same outline as Auto's tool: one behaviour. Problems raise ``PageProblem`` with a status and a sentence.
"""
from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Dict, Optional

from sqlalchemy.orm import Session

from config import config
from core.auth.dependencies import RequestContext
from services.dashboards.access import check_manager
from services.dashboards.audit import FEED_TRIED, acts_since, audit_workspace, maker_acts_since
from services.dashboards.checks import check_makers_positions
from services.dashboards.feed_rows import utc_now
from services.dashboards.feed_run import DbWork, FeedOutcome, run_tool_feed
from services.dashboards.feeds.allowed import feed_problem
from services.dashboards.feeds.definition import (
    KIND_AUTOMATOS, KIND_DATASOURCE, KIND_MODULE, KIND_TOOL, Feed, check_new_alerts, checked_feed,
)
from services.dashboards.feeds.errors import FeedRefused
from services.dashboards.feeds.sources import list_sources
from services.dashboards.locks import TRIALS_LOCK_NAMESPACE, hold_workspace
from services.dashboards.maker_answers import told_by_a_maker, told_outline
from services.dashboards.makers import MAKER_AGENT, Maker, maker_of
from services.dashboards.telemetry.runner import run_datasource_feed
from services.dashboards.view_reads import automatos_outcome, module_outcome, not_run_outcome
from services.module_host.module_pages import UNFIT, PageCaller, PageProblem

TRIAL_KEY = "trial"
TRIES_WINDOW_SECONDS = 3600
TOO_MANY_REQUESTS = 429
SOURCE_NAMES = {
    KIND_TOOL: ("app", "action"),
    KIND_AUTOMATOS: ("read",),
    KIND_MODULE: ("module", "type"),
    KIND_DATASOURCE: ("connection_id", "engine"),
}

OUTLINE_READ = "outline"
DATASOURCE_ID_MAX = 64  # a datasource's id is a UUID; any written form of one fits
NOT_A_DATASOURCE_ID = "The datasource is named by its id, as the sources listing gives it in datasources."
OUTLINE_NEEDS_WRITE = ("A datasource's outline is read only with the dashboards:write scope: reading it asks the "
                       "datasource now and counts as a trial. Use a key that holds dashboards:write.")
TOO_MANY_TRIES = ("This workspace has tried {limit} feeds in the last hour, the most an hour allows. Try again "
                  "later, or save the dashboard and let its feeds run.")
MAKERS_SHARE_USED = ("Server keys and agents have tried {limit} feeds in this workspace in the last hour, the most "
                     "they may together: the rest of the hour's trials are kept for people. Try again later, or save "
                     "the dashboard and let its feeds run.")
ONE_MAKERS_TRIES = ("This {what} has tried {limit} feeds in the last hour, the most one may. Try again later, or save "
                    "the dashboard and let its feeds run.")
WHAT_A_MAKER_IS = {MAKER_AGENT: "agent"}
A_KEY = "server key"


def dashboard_sources(db: Session, caller: PageCaller, app: Optional[str] = None,
                      datasource: Optional[str] = None) -> Dict[str, Any]:
    """What a dashboard can read, for a manager (403 otherwise): ``feeds.sources.list_sources`` for the caller's
    workspace and role; with ``app``, its read-only actions; with ``datasource``, its D7 metadata outline."""
    from services.dashboards.telemetry.agent_datasources import calling_agent_id_of

    check_manager(caller)
    try:
        return list_sources(
            db,
            caller.workspace_id,
            caller.role,
            app,
            datasource=datasource,
            agent_id=calling_agent_id_of(caller),
        )
    except FeedRefused as refused:
        raise PageProblem(UNFIT, refused.message) from None


def tried_details(feed: Feed) -> Dict[str, Any]:
    """What the audit row of a trial names: the source's kind and its names, never a parameter or an answer."""
    return {"kind": feed.kind, **{name: feed.source[name] for name in SOURCE_NAMES[feed.kind]}}


def makers_share() -> int:
    """How many of the workspace's trials of the hour server keys and agents may take together."""
    kept = int(config.DASHBOARD_FEED_TRIES_KEPT_FOR_PEOPLE)
    return max(int(config.DASHBOARD_FEED_TRIES_PER_HOUR) - kept, 0)


def too_many_tries() -> str:
    """The sentence for a workspace past its trials of the hour, with the limit in it."""
    return TOO_MANY_TRIES.format(limit=int(config.DASHBOARD_FEED_TRIES_PER_HOUR))


def _makers_refusal(db: Session, workspace_id: Any, maker: Maker) -> Optional[str]:
    """Why a server key or an agent may not try one more feed this hour (their share together, then its own), or
    None when it may."""
    together = makers_share()
    if maker_acts_since(db, workspace_id, FEED_TRIED, TRIES_WINDOW_SECONDS) >= together:
        return MAKERS_SHARE_USED.format(limit=together)
    own = int(config.DASHBOARD_FEED_TRIES_PER_MAKER_PER_HOUR)
    if maker_acts_since(db, workspace_id, FEED_TRIED, TRIES_WINDOW_SECONDS, maker) >= own:
        return ONE_MAKERS_TRIES.format(what=WHAT_A_MAKER_IS.get(maker.kind, A_KEY), limit=own)
    return None


def tries_refused(db: Session, caller: PageCaller) -> Optional[str]:
    """The sentence that refuses ``caller`` one more trial this hour, or None when it may try one (module docstring,
    "The hour's trials"). Under the workspace's trial lock, held until the caller's transaction ends, so two trials
    at once never both take the last place of the workspace's hour, the makers' share or one maker's own."""
    hold_workspace(db, TRIALS_LOCK_NAMESPACE, caller.workspace_id)
    limit = int(config.DASHBOARD_FEED_TRIES_PER_HOUR)
    if acts_since(db, caller.workspace_id, FEED_TRIED, TRIES_WINDOW_SECONDS) >= limit:
        return too_many_tries()
    maker = maker_of(caller)
    return None if maker is None else _makers_refusal(db, caller.workspace_id, maker)


def record_trial(db: Session, caller: PageCaller, feed: Feed) -> None:
    """The trial's audit row "feed tried", naming the source and nothing it read. Does not commit."""
    audit_workspace(db, caller, FEED_TRIED, tried_details(feed))
    db.flush()


def admit_trial(db: Session, caller: PageCaller, definition: Any) -> Feed:
    """The checks before a trial runs, then its audit row (module docstring, step 1). Does not commit."""
    check_manager(caller)
    refused = tries_refused(db, caller)
    if refused is not None:
        raise PageProblem(TOO_MANY_REQUESTS, refused)
    try:
        feed = checked_feed(TRIAL_KEY, definition)
        check_new_alerts((feed,))
    except FeedRefused as refused:
        raise PageProblem(UNFIT, refused.message) from None
    from services.dashboards.telemetry.agent_datasources import calling_agent_id_of

    problem = feed_problem(db, caller.workspace_id, feed, agent_id=calling_agent_id_of(caller),
                           own_apps_only=maker_of(caller) is not None)
    if problem is not None:
        raise PageProblem(UNFIT, problem.message)
    if maker_of(caller) is not None:
        check_makers_positions((feed,))
    record_trial(db, caller, feed)
    return feed


def datasource_id_of(value: Any) -> str:
    """``value`` as a datasource's id, in its one written form; ``PageProblem`` (422) with ``NOT_A_DATASOURCE_ID``
    for anything longer than ``DATASOURCE_ID_MAX`` or not an id, before anything is counted or asked."""
    text = value.strip() if isinstance(value, str) else ""
    if not text or len(text) > DATASOURCE_ID_MAX:
        raise PageProblem(UNFIT, NOT_A_DATASOURCE_ID)
    try:
        return str(uuid.UUID(text))
    except ValueError:
        raise PageProblem(UNFIT, NOT_A_DATASOURCE_ID) from None


def admit_outline_read(db: Session, caller: PageCaller, datasource_id: str) -> None:
    """A datasource's outline read now is a trial (``GET /api/dashboards/sources?datasource=`` and Auto's sources
    tool): a manager only (403), within the hour's trials (429), then the audit row "feed tried" naming the
    datasource and that its outline was read. Does not commit."""
    check_manager(caller)
    connection_id = datasource_id_of(datasource_id)
    refused = tries_refused(db, caller)
    if refused is not None:
        raise PageProblem(TOO_MANY_REQUESTS, refused)
    audit_workspace(db, caller, FEED_TRIED,
                    {"kind": KIND_DATASOURCE, "connection_id": connection_id, "read": OUTLINE_READ})
    db.flush()


def outline_read_admitted(db: Session, caller: PageCaller, datasource_id: str) -> None:
    """``admit_outline_read``, committed before the datasource is asked (so the trial lock is not held across the
    call, and the outline read's own rollback keeps the audit row); rolled back, and raised again, when refused."""
    try:
        admit_outline_read(db, caller, datasource_id)
    except Exception:
        db.rollback()
        raise
    db.commit()


def note_for(caller: PageCaller, outcome: FeedOutcome) -> Optional[str]:
    """What ``caller`` is told of the fields the shape names: a server key or an agent, only what the source's own
    description says, since what was or was not in the answer can tell how long a list is."""
    return outcome.note if maker_of(caller) is None else outcome.declared_note


def answer_of(caller: PageCaller, outcome: FeedOutcome) -> Dict[str, Any]:
    """A trial's answer: ``{"status", "data", "outline", "error", "took_ms", "keys_hidden", "note"}``; for a server
    key or an agent, as ``maker_answers`` tells it (no ``partial``, no ``took_ms``, the declared outline)."""
    answer = {"status": outcome.status, "data": outcome.data, "outline": outcome.outline, "error": outcome.error,
              "took_ms": outcome.took_ms, "keys_hidden": outcome.keys_hidden, "note": note_for(caller, outcome)}
    if maker_of(caller) is None:
        return answer
    return told_by_a_maker({**answer, "outline": told_outline(outcome.outline, outcome.declared_outline)})


async def _outcome(feed: Feed, caller: PageCaller, db_work: DbWork, ctx: Optional[RequestContext],
                   executor: Optional[Any], now: datetime) -> FeedOutcome:
    """The admitted feed run once, as the caller, in the caller's workspace."""
    if feed.kind == KIND_TOOL:
        return await run_tool_feed(feed, caller.workspace_id, db_work=db_work, executor=executor, now=now,
                                   with_outline=True)
    if feed.kind == KIND_DATASOURCE:
        return await run_datasource_feed(feed, caller.workspace_id, db_work=db_work, now=now, with_outline=True)
    if feed.kind == KIND_MODULE:
        return await db_work(module_outcome, caller, feed, now, True)
    if ctx is None:
        return not_run_outcome(feed, 0, with_outline=True)
    return await db_work(automatos_outcome, ctx, caller, feed, now, True)


async def try_feed(caller: PageCaller, definition: Any, *, db_work: DbWork, ctx: Optional[RequestContext] = None,
                   executor: Optional[Any] = None, now: Optional[datetime] = None) -> Dict[str, Any]:
    """Run one feed definition once for ``caller`` and store nothing (module docstring).

    ``db_work``: ``await db_work(fn, *args)`` runs ``fn(db, *args)`` off the event loop on the caller's session
    and commits after it (rolling back when it raises), so the audit row is kept before the run. ``ctx``: the
    request context, or None (Auto's tool): an automatos feed is then not run. ``executor``: the Composio executor
    (``feed_run.default_executor()`` when None). Raises ``PageProblem`` (403, 422 or 429)."""
    feed = await db_work(admit_trial, caller, definition)
    outcome = await _outcome(feed, caller, db_work, ctx, executor, now or utc_now())
    return answer_of(caller, outcome)


__all__ = [
    "DATASOURCE_ID_MAX", "MAKERS_SHARE_USED", "NOT_A_DATASOURCE_ID", "ONE_MAKERS_TRIES", "OUTLINE_NEEDS_WRITE", "TOO_MANY_TRIES", "TRIAL_KEY",
    "admit_outline_read", "admit_trial", "answer_of", "dashboard_sources", "datasource_id_of", "makers_share", "note_for",
    "outline_read_admitted", "record_trial", "too_many_tries", "tried_details", "tries_refused", "try_feed",
]
