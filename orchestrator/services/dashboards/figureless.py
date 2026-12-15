"""PRD-300 D7 and §5.4 (the owner's decision of 15 Dec 2026): a dashboard read by a server key or an agent.

A key and an agent build dashboards; neither sees a figure. What they read in place of a person's ``messages`` is
``feeds``: one entry for every feed the document declares, saying how it went and what it holds, never a value:

    {"status", "error", "fetched_at", "tried_at", "every", "source", "describe", "data_outline", "note"?}

* ``data_outline`` is ``outline_of`` the shaped data with ``feed_data_keys``: keys core knows, types and lengths;
* ``note`` says that one of core's own reads was not run: it runs as the person who opens the dashboard, and a key and
  an agent are nobody to run it as. A stored feed's state comes from its row, as a person's read has it;
* whether an alert fires says something about a figure, so it is not in the entry.

``read_without_figures`` is the dashboard's read and ``draft_without_figures`` a draft's: the same checks and the same
trials as a person's (``draft.draft_dashboard``), answered this way. Nothing here writes beyond a draft's trials.
"""
from __future__ import annotations

from typing import Any, Dict, Mapping, Optional

from sqlalchemy.orm import Session

from services.a2ui_pages.document import feeds_of
from services.dashboards.access import opened_dashboard
from services.dashboards.answers import dashboard_answer
from services.dashboards.draft import draft_states
from services.dashboards.feed_run import STATUS_OK, DbWork
from services.dashboards.feed_states import feed_states, refreshed_at
from services.dashboards.feeds.definition import KIND_AUTOMATOS
from services.dashboards.shapes.outline import outline_of
from services.dashboards.shown import feeds_by_key
from services.dashboards.telemetry.shaped import feed_data_keys, source_kind_of
from services.module_host.module_pages import PageCaller

SAID_KEYS = ("status", "error", "fetched_at", "tried_at", "every", "source", "describe")
BRIEF_KEYS = ("status", "error", "fetched_at")
NOT_RUN = "Core's own read is not run here: it runs as the person who opens the dashboard."
FEEDS_KEY = "feeds"


def feed_said(state: Mapping[str, Any], definition: Any) -> Dict[str, Any]:
    """One feed's state with no value in it (module docstring); a new dict."""
    data = state.get("data")
    shape = definition.get("shape") if isinstance(definition, Mapping) else None
    kind = source_kind_of(definition)
    outline = outline_of(data, feed_data_keys(kind, shape)) if data is not None else None
    said = {**{key: state.get(key) for key in SAID_KEYS}, "data_outline": outline}
    not_run = kind == KIND_AUTOMATOS and data is None and state.get("status") == STATUS_OK
    return {**said, "note": NOT_RUN} if not_run else said


def feeds_said(states: Mapping[str, Mapping[str, Any]], document: Any) -> Dict[str, Dict[str, Any]]:
    """Every feed of ``document`` by key, said with no value."""
    definitions = feeds_of(document or {})
    return {key: feed_said(state, definitions.get(key)) for key, state in states.items()}


def trial_said(answer: Mapping[str, Any], definition: Any) -> Dict[str, Any]:
    """A trial's answer (``trial.try_feed``) with the shaped data's outline in place of the data; a new dict."""
    data = answer.get("data")
    shape = definition.get("shape") if isinstance(definition, Mapping) else None
    outline = outline_of(data, feed_data_keys(source_kind_of(definition), shape)) if data is not None else None
    return {**{key: value for key, value in answer.items() if key != "data"}, "data_outline": outline}


def brief_feeds(feeds: Mapping[str, Mapping[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """The entries cut to how each feed went, for an answer that must stay short; an empty value is left out."""
    return {key: {name: said[name] for name in BRIEF_KEYS if said.get(name) is not None} for key, said in feeds.items()}


def read_without_figures(db: Session, caller: PageCaller, dashboard_id: Any) -> Dict[str, Any]:
    """The dashboard as a person's read answers it, with ``feeds`` in place of ``messages``; 404 as the read."""
    dashboard = opened_dashboard(db, caller, dashboard_id)
    answer = dashboard_answer(db, caller, dashboard)
    document = answer["document"]
    states = feed_states(db, None, caller, dashboard, feeds_by_key(document)) if document is not None else {}
    return {**answer, FEEDS_KEY: feeds_said(states, document), "refreshed_at": refreshed_at(states)}


async def draft_without_figures(caller: PageCaller, document: Any, dashboard_id: Optional[Any], *,
                                db_work: DbWork, executor: Optional[Any] = None) -> Dict[str, Any]:
    """``{"document", "feeds"}``: the draft checked and its feeds tried as a person's draft is, with no value."""
    checked, states = await draft_states(caller, document, dashboard_id, db_work=db_work, ctx=None, executor=executor)
    return {"document": checked.document, FEEDS_KEY: feeds_said(states, checked.document)}


__all__ = ["NOT_RUN", "brief_feeds", "draft_without_figures", "feed_said", "feeds_said", "read_without_figures",
           "trial_said"]
