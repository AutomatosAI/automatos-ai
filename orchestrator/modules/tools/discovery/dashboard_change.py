"""PRD-300 (13 Dec 2026): ``platform_change_dashboard``, a small change to a dashboard without writing the page again.

On the VPS, on a small model, the owner said "change the chart to a line chart". To change one word Auto wrote the
whole document again (about 1,850 output tokens) into ``platform_draft_dashboard``; the text was not valid JSON, the
draft was refused, the same retry was skipped as a repeat, and nothing reached the page. The owner chose a change
tool: Auto names the dashboard, the tile and the change in flat parameters, the server makes it, and the result
reaches the page as a draft, exactly as a draft does.

``changed_draft`` (synchronous, run off the event loop by the handler) for a call made for a person:

1. a workspace owner or admin only (``check_manager``: the draft's own rule), and a dashboard named;
2. the changes read from the parameters (``services.dashboards.change.change_of``), refused before anything is read
   when there are none or they are of the wrong form;
3. the saved read (``read_dashboard``): the dashboard must be one of the caller's workspace that they may open, as
   ``platform_read_dashboard`` requires;
4. the document it starts from, in this order: the latest draft handed over earlier in this turn for that dashboard
   (by this tool or the draft tool), then the change the page sent with the turn when it is for that dashboard
   (``dashboard_held_read.held_of``), then the saved version. A dashboard with no version shown and nothing waiting
   is refused: there is nothing to change yet;
5. the tile found and the change made (``find_tile``, ``apply_change``), then the draft's checks (``check_draft``);
6. the draft handed over on ``frontend_data`` as ``_drafted`` does (title, described_as, document, dashboard_id): the
   page and the chat card take it as they take a draft. The title and the sentence are the turn's earlier draft's,
   else the dashboard's own.

Auto reads one short answer: what changed, in words, and that it waits on the screen unsaved; never the document.
Nothing is stored and no feed runs here.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Mapping, Optional

from sqlalchemy.orm import Session

from modules.tools.discovery.dashboard_held_read import TURN_DRAFTS_PARAM, held_of
from services.dashboards.access import as_uuid, check_manager
from services.dashboards.change import TILE, apply_change, change_of, find_tile
from services.dashboards.draft import check_draft
from services.dashboards.reading import read_dashboard
from services.dashboards.turn_drafts import DRAFT_KEY, drafted_for
from services.module_host.module_pages import UNFIT, PageCaller, PageProblem

RECORD_KEY, DOCUMENT_KEY, TITLE_KEY, SAID_KEY = "dashboard", "document", "title", "described_as"
NO_DASHBOARD_NAMED = "Name the dashboard to change in dashboard_id, as platform_read_dashboard lists it."
NOTHING_TO_CHANGE = ("This dashboard has no version shown yet and nothing waiting on the screen, so there is no tile "
                     "to change: hand over a whole draft with platform_draft_dashboard.")
CHANGED = "Changed {tile}: {said}."
WAITS_UNSAVED = ("The change is on the person's screen now, unsaved, drawn with its feeds' figures. Nothing is saved: "
                 "they save it there, or tell you what else to change.")


@dataclass(frozen=True)
class Base:
    """The document a change starts from, and the title and sentence its draft goes with."""

    document: Mapping[str, Any] = field(repr=False)
    title: Optional[str]
    described_as: Optional[str]


def _id_of(params: Mapping[str, Any]) -> Optional[str]:
    value = params.get("dashboard_id")
    if isinstance(value, str):
        return value.strip() or None
    return None if value is None else str(value)


def base_of(read: Mapping[str, Any], params: Mapping[str, Any], dashboard_id: Any) -> Base:
    """Step 4 of the module docstring: the turn's latest draft, the page's waiting change, or the saved version;
    ``PageProblem`` (422) when there is none."""
    record = read.get(RECORD_KEY) if isinstance(read.get(RECORD_KEY), Mapping) else {}
    drafted = drafted_for(params.get(TURN_DRAFTS_PARAM), dashboard_id)
    waiting = held_of(params, dashboard_id)
    document = waiting.document if waiting is not None else read.get(DOCUMENT_KEY)
    if not isinstance(document, Mapping):
        raise PageProblem(UNFIT, NOTHING_TO_CHANGE)
    title = drafted.title if drafted is not None and drafted.title else record.get(TITLE_KEY)
    said = drafted.described_as if drafted is not None and drafted.described_as else record.get(SAID_KEY)
    return Base(document=document, title=title, described_as=said)


def changed_draft(db: Session, caller: PageCaller, params: Mapping[str, Any]) -> Dict[str, Any]:
    """The change made and handed over as a draft (module docstring). 403, 404 or 422 as ``PageProblem``; writes
    nothing."""
    check_manager(caller)
    dashboard_id = _id_of(params)
    if dashboard_id is None:
        raise PageProblem(UNFIT, NO_DASHBOARD_NAMED)
    change = change_of(params)
    base = base_of(read_dashboard(db, caller, dashboard_id), params, dashboard_id)
    applied = apply_change(base.document, find_tile(base.document, params.get(TILE)), change)
    checked = check_draft(db, caller, applied.document, dashboard_id)
    draft = {"title": base.title, "described_as": base.described_as, "document": checked.document,
             "dashboard_id": str(as_uuid(dashboard_id))}
    message = " ".join([CHANGED.format(tile=applied.tile, said="; ".join(applied.said)), WAITS_UNSAVED])
    return {"success": True, "message": message, "changed": list(applied.said), "frontend_data": {DRAFT_KEY: draft}}


__all__ = ["Base", "CHANGED", "NOTHING_TO_CHANGE", "NO_DASHBOARD_NAMED", "WAITS_UNSAVED", "base_of", "changed_draft"]
