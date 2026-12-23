"""PRD-300 §5.4 (US-108): a dashboard's versions are saved, and where the edition asks, approved or refused.

A version is a row of ``page_documents`` under the dashboard's key (``access.dashboard_key``), through
``services.page_documents.store`` unchanged; ``default_digest`` holds the document's own digest, since a
dashboard has no default.

* **Save** (``save_dashboard_version``, going back to an older version in ``restore.restore_version``, both
  through ``save_on``, and the first version in ``records.make_dashboard``): ``checks`` in their order, then the
  store: shown at once (the one shown before is replaced), or, where
  ``editions.current().page_changes_need_approval``, waiting (an older waiting version is withdrawn; there the
  save needs a person).
* **Approve or refuse** (``decide_dashboard_version``) the version that waits, as a module's page has it: 404 where
  changes need no approval; another manager than its author approves (for one a server key or an agent saved, since
  23 Dec 2026, a manager other than the people answerable for it: ``makers.ACCOUNTABLE``); any manager refuses; a
  version with no recorded author is refused or saved again, never approved. Approved, it is checked again, feeds
  and limit included, then shown, and the dashboard shown to the whole workspace when the version asked for that
  (``widening``, 23 Dec 2026). Only a person decides.

A version becomes shown in exactly two places: ``store_version`` when it does not wait, and ``_approve``. Both
bring the dashboard's stored feed rows in line with the shown version's tool feeds (``feed_rows.follow_shown``),
so a version that waits never has rows and its feeds never run. Each function raises ``PageProblem`` with a
status and a sentence, never commits, and adds its audit row to the same transaction.
"""
from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Tuple

from sqlalchemy.orm import Session

from core.models.dashboards import AUDIENCES, Dashboard
from core.models.module_host import PAGE_REFUSED, PAGE_REPLACED, PAGE_SHOWN, PAGE_WAITING, PAGE_WITHDRAWN, PageDocument
from services.a2ui_pages.document import digest_of
from services.dashboards.access import (
    as_uuid, check_author_known, dashboard_to_change, key_of, needs_approval, touch,
)
from services.dashboards.answers import dashboard_answer
from services.dashboards.audit import (
    VERSION_APPROVED, VERSION_REFUSED, VERSION_SAVED, VERSION_WAITING, audit, versions_named,
)
from services.dashboards.authors import makers_for, widens_on_approval
from services.dashboards.base_version import check_base
from services.dashboards.checks import CheckedVersion, checked_version
from services.dashboards.feed_rows import follow_shown
from services.dashboards.makers import UNKNOWN_PERSON, maker_of, may_approve_its_version
from services.page_documents import store
from services.module_host.module_pages import CONFLICT, FORBIDDEN, NOT_FOUND, PageCaller, PageProblem

RACED = "Someone changed this dashboard at the same moment. Look at it again, then save your change again."
NO_APPROVAL = "Dashboard changes do not need approval on this install."
NOT_THE_WAITING = "That version of the dashboard is not the one that waits for approval."
NO_PERSON = "Approving a dashboard's version needs a person who is signed in."
OWN_VERSION = "You saved this version, so another workspace owner or admin must approve or refuse it."
NO_KNOWN_AUTHOR = ("Nobody is recorded as the person who saved this version, so it can't be approved. Refuse it, "
                   "then save the change again.")
NOBODY_ANSWERABLE = ("Nobody is recorded as the person who asked for this version, so it can't be approved. Refuse "
                     "it, then save the change again.")
ASKED_FOR_IT = "You asked for this version, so another workspace owner or admin must approve or refuse it."


def store_version(db: Session, caller: PageCaller, dashboard: Dashboard, checked: CheckedVersion,
                  note: Optional[str], base_version: Any = None) -> Tuple[PageDocument, ...]:
    """Store a checked version: shown at once (the shown one replaced), or waiting where changes need approval
    (an older waiting one withdrawn). Answers the rows it touched, the new one last. 409 on a race, and when the
    change was made from ``base_version`` and someone saved since (``base_version.check_base``)."""
    waits = needs_approval()
    try:
        rows = store.locked_live_rows(db, key_of(dashboard))
        check_base(db, caller, dashboard, rows, base_version)
        earlier = rows.waiting if waits else rows.shown
        retired = () if earlier is None else (
            store.retire(db, earlier, PAGE_WITHDRAWN if waits else PAGE_REPLACED, decided_by=caller.user_id),)
        row = store.add_row(db, key_of(dashboard), document=checked.document,
                            default_digest=digest_of(checked.document), status=PAGE_WAITING if waits else PAGE_SHOWN,
                            note=note or None, created_by=caller.user_id)
    except store.PageRaced:
        raise PageProblem(CONFLICT, RACED) from None
    if not waits:
        follow_shown(db, dashboard.workspace_id, dashboard.id, checked.feeds)
    return retired + (row,)


def save_on(db: Session, caller: PageCaller, dashboard: Dashboard, document: Any, note: Optional[str] = None,
            details: Optional[Mapping[str, Any]] = None, base_version: Any = None) -> Dict[str, Any]:
    """Save a new version of a dashboard whose row the caller holds locked (``access.dashboard_to_change``):
    checked, then shown at once or waiting, with its audit row (``details`` added to it). Only a version shown
    at once marks the dashboard changed (``touch``): one that waits changes nothing anyone but a manager sees,
    so its record keeps who changed it last and when until it is approved (``_approve`` touches then). Answers
    the dashboard as ``reading.read_dashboard`` does. ``base_version``, the shown version the change was made from,
    refuses it when someone saved since (``base_version.check_base``)."""
    check_author_known(caller)
    from services.dashboards.telemetry.agent_datasources import calling_agent_id_of

    checked = checked_version(
        db,
        caller.workspace_id,
        dashboard.id,
        document,
        note,
        agent_id=calling_agent_id_of(caller),
        maker=maker_of(caller) is not None,
    )
    rows = store_version(db, caller, dashboard, checked, note, base_version)
    waits = rows[-1].status == PAGE_WAITING
    if not waits:
        touch(dashboard, caller)
    action = VERSION_WAITING if waits else VERSION_SAVED
    audit(db, caller, dashboard, action, {**versions_named(rows), **dict(details or {})})
    return dashboard_answer(db, caller, dashboard)


def save_dashboard_version(db: Session, caller: PageCaller, dashboard_id: Any, document: Any,
                           note: Optional[str] = None, base_version: Any = None) -> Dict[str, Any]:
    """Save a new version of the dashboard, a manager's act: checked, then shown at once or waiting. Answers
    the dashboard as ``reading.read_dashboard`` does; 409 when ``base_version`` is no longer the newest."""
    return save_on(db, caller, dashboard_to_change(db, caller, dashboard_id), document, note,
                   base_version=base_version)


def _waiting_to_decide(db: Session, caller: PageCaller, dashboard: Dashboard, version_id: Any,
                       approve: bool) -> store.LiveRows:
    """The dashboard's live rows, locked, when ``version_id`` is the one that waits and this caller may decide
    it; 404, 403 or 409 with a sentence otherwise."""
    rows = store.locked_live_rows(db, key_of(dashboard))
    waiting = rows.waiting
    if waiting is None or waiting.id != as_uuid(version_id):
        raise PageProblem(NOT_FOUND, NOT_THE_WAITING)
    if caller.user_id is None:
        raise PageProblem(FORBIDDEN, NO_PERSON)
    if approve and waiting.created_by is None:
        _check_a_makers_version(db, caller, dashboard, waiting)
    if approve and waiting.created_by == caller.user_id:
        raise PageProblem(FORBIDDEN, OWN_VERSION)
    return rows


def _check_a_makers_version(db: Session, caller: PageCaller, dashboard: Dashboard, waiting: PageDocument) -> None:
    """409 when a version no person saved names no key or agent, or nobody answerable for it (or someone unknown);
    403 when the caller is answerable for it."""
    makers = makers_for(db, dashboard, None)
    if makers.of_version(waiting.id) is None:
        raise PageProblem(CONFLICT, NO_KNOWN_AUTHOR)
    answerable = makers.answerable_for(waiting.id)
    if not answerable or UNKNOWN_PERSON in answerable:
        raise PageProblem(CONFLICT, NOBODY_ANSWERABLE)
    if not may_approve_its_version(answerable, caller.user_id):
        raise PageProblem(FORBIDDEN, ASKED_FOR_IT)


def _approve(db: Session, caller: PageCaller, dashboard: Dashboard, rows: store.LiveRows) -> Tuple[PageDocument, ...]:
    """Show the waiting version, checked again (its feeds and the limit too), and replace the shown one; its tool
    feeds' rows follow it."""
    checked = checked_version(db, caller.workspace_id, dashboard.id, rows.waiting.document)
    try:
        replaced = () if rows.shown is None else (
            store.retire(db, rows.shown, PAGE_REPLACED, decided_by=caller.user_id),)
        shown = store.promote(db, key_of(dashboard), rows.waiting, decided_by=caller.user_id)
    except store.PageRaced:
        raise PageProblem(CONFLICT, RACED) from None
    follow_shown(db, dashboard.workspace_id, dashboard.id, checked.feeds)
    widened = widens_on_approval(db, dashboard, shown.id)
    if widened in AUDIENCES:  # 23 Dec 2026: the version asked to show the dashboard to the whole workspace
        dashboard.audience = widened
    touch(dashboard, caller)
    return replaced + (shown,)


def decide_dashboard_version(db: Session, caller: PageCaller, dashboard_id: Any, version_id: Any,
                             approve: bool) -> Dict[str, Any]:
    """Approve or refuse the version that waits, where changes need approval (404 elsewhere). Approved, by
    another manager than its author, it is shown; refused, by any manager, it is dropped. Answers the
    dashboard as ``reading.read_dashboard`` does."""
    if not needs_approval():
        raise PageProblem(NOT_FOUND, NO_APPROVAL)
    dashboard = dashboard_to_change(db, caller, dashboard_id)
    rows = _waiting_to_decide(db, caller, dashboard, version_id, approve)
    if approve:
        touched = _approve(db, caller, dashboard, rows)
    else:
        touched = (store.retire(db, rows.waiting, PAGE_REFUSED, decided_by=caller.user_id),)
    seen_by = {"audience": dashboard.audience} if approve else {}
    audit(db, caller, dashboard, VERSION_APPROVED if approve else VERSION_REFUSED,
          {**versions_named(touched), **seen_by})
    return dashboard_answer(db, caller, dashboard)


__all__ = [
    "ASKED_FOR_IT", "NOBODY_ANSWERABLE", "NOT_THE_WAITING", "NO_APPROVAL", "NO_KNOWN_AUTHOR", "NO_PERSON",
    "OWN_VERSION", "RACED",
    "decide_dashboard_version", "save_dashboard_version", "save_on", "store_version",
]
