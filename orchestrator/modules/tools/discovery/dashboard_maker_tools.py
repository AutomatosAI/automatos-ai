"""PRD-300 §5.9 (the owner's decision of 15 Dec 2026): three dashboard tools as a server key or an agent uses them.

A person's turn hands a draft to their screen and they save it there. A server key and an agent on the workspace's own
work have no screen, so for them (the server's ``MAKER_PARAM``, ``dashboard_standing``):

* ``checked`` (``platform_draft_dashboard``) is a check: the document checked as a save checks it and each feed tried
  once, storing nothing but the trials' audit rows. It answers how each feed went and its outline
  (``figureless.draft_without_figures``), and that nothing was saved;
* ``tried`` (``platform_try_dashboard_feed``) takes the counts out of a trial's outlines: a list's length is a figure;
* ``changed`` (``platform_change_dashboard``) saves the small change as a new version (``dashboard_change.saved_change``);
* ``read_one`` (``platform_read_dashboard`` with an id) adds how each feed of the shown version is doing, so a key or an
  agent can tell a dashboard that works from one whose feed fails. Never a figure (D7).
"""
from __future__ import annotations

from typing import Any, Dict, Mapping

from sqlalchemy.orm import Session

from modules.tools.discovery.dashboard_change import saved_change
from modules.tools.discovery.dashboard_reads import dashboard_answer
from modules.tools.discovery.dashboard_standing import MAKER_PARAM
from services.dashboards.figureless import (
    FEEDS_KEY, brief_feeds, data_keys_said, draft_without_figures, read_without_figures, without_counts,
)
from services.dashboards.records import checked_described_as, checked_title
from services.module_host.module_pages import PageCaller

CHECKED = ("The document passes the checks a save makes. Nothing is saved: call platform_save_dashboard with it when "
           "every feed reads. feeds says how each one went and the outline of what it holds, never a figure.")
CHANGE_SHOWN = "The new version is saved and shown now."
CHANGE_WAITS = ("The new version is saved and waits for a workspace owner or admin to approve it. Until then everyone "
                "sees the dashboard as it was.")
ABOUT_FEEDS = "How each feed of the version shown now is doing, never a figure: the people who open it see those."
OUTLINES = ("answer_outline is the names and types of what came back, never a value or how many there are. data_outline "
            "names the keys this shape writes, for a tile to bind to.")
CHECKED_FEED_KEYS = ("status", "error", "data_outline", "note")


def by_a_maker(params: Mapping[str, Any]) -> bool:
    """Whether the server says this call is a server key's or an agent's (``dashboard_standing``)."""
    return isinstance(params.get(MAKER_PARAM), Mapping)


def read_one(db: Session, caller: PageCaller, dashboard_id: Any, offset: int) -> Dict[str, Any]:
    """One dashboard with its document and how its feeds are doing, fitted as the read tool's answers are."""
    read = read_without_figures(db, caller, dashboard_id)
    return dashboard_answer(read, offset, said={FEEDS_KEY: brief_feeds(read[FEEDS_KEY]), "about_feeds": ABOUT_FEEDS})


async def checked(caller: PageCaller, params: Mapping[str, Any], dashboard_id: Any, work: Any) -> Dict[str, Any]:
    """The draft tool's answer for a key or an agent: a check with each feed tried (module docstring). ``work`` runs
    each piece of database work off the event loop and commits it."""
    checked_title(params.get("title"))
    checked_described_as(params.get("described_as"))
    draft = await draft_without_figures(caller, params.get("document"), dashboard_id, db_work=work)
    feeds = {key: {name: said[name] for name in CHECKED_FEED_KEYS if said.get(name) is not None}
             for key, said in draft[FEEDS_KEY].items()}
    return {"success": True, "message": CHECKED, FEEDS_KEY: feeds}


def tried(told: Mapping[str, Any], answer: Mapping[str, Any], feed: Any) -> Dict[str, Any]:
    """A trial as ``handlers_dashboards.outlined`` tells it, for a key or an agent: the raw answer's outline without
    its counts, and the keys the shape writes in place of the shaped data's outline; a new dict."""
    return {**told, "answer_outline": without_counts(told.get("answer_outline")),
            "data_outline": data_keys_said(answer.get("data"), feed)}


def changed(db: Session, caller: PageCaller, params: Mapping[str, Any]) -> Dict[str, Any]:
    """The change tool's answer for a key or an agent: the change saved as a new version. Does not commit."""
    done = saved_change(db, caller, params)
    waits = done["saved"].get("waiting") is not None
    return {"success": True, "message": " ".join([done["said"], CHANGE_WAITS if waits else CHANGE_SHOWN]),
            "changed": done["changed"], "dashboard": done["saved"]["dashboard"], "waiting": waits}


__all__ = ["ABOUT_FEEDS", "CHANGE_SHOWN", "CHANGE_WAITS", "CHECKED", "by_a_maker", "changed", "checked", "read_one",
           "tried"]
