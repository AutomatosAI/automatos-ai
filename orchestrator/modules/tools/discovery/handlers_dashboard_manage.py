"""The dashboard tools for what the routes do beside making and reading one (PRD-300, 15 Dec 2026).

The owner's decision of 15 Dec 2026: a person through Auto, a server key and an agent on the workspace's own work can
do to a dashboard what its page does. These five sit beside the tools in ``handlers_dashboards`` and follow the same
rules: the dashboards service judges the caller the server names (``driving_caller``), a refusal is ``{"success":
False, "error": sentence}``, nothing is done while dashboards are switched off, and each write commits once.

* ``platform_update_dashboard`` ``{dashboard_id, title?, audience?}``;
* ``platform_read_dashboard_history`` ``{dashboard_id, version?, against?, offset?}``: every version, newest first; one
  version with its document; or what changed against the version shown before (``previous``) or the one that waits
  (``waiting``);
* ``platform_restore_dashboard_version`` ``{dashboard_id, version, note?}``: an older version saved again as a new one;
* ``platform_refresh_dashboard`` ``{dashboard_id}``: its stored feeds run at the next tick, once a minute;
* ``platform_delete_dashboard`` ``{dashboard_id}``: the dashboard, its versions and its stored values. The confirmation
  gate asks a person first when a server key or an agent asks for it.

Approving a version that waits is not here: that is a person's, on the dashboard's page.
"""
from __future__ import annotations

from types import MappingProxyType
from typing import Any, Callable, Dict, Mapping, Optional
from uuid import UUID

from sqlalchemy.orm import Session

from modules.tools.discovery.dashboard_reads import listed_answer, version_answer
from modules.tools.discovery.fitted_answers import BAD_OFFSET, offset_of
from modules.tools.discovery.handlers_dashboards import (
    SAVED_SHOWN, SAVED_WAITING, answered_off_loop, base_version_of, driving_caller, id_of, kept, note_of, refusal,
    switched_off,
)
from services.dashboards.history import compare_dashboard, dashboard_history
from services.dashboards.live import refresh_dashboard
from services.dashboards.records import change_dashboard, delete_dashboard
from services.dashboards.restore import read_version, restore_version
from services.module_host.module_pages import PageCaller

Act = Callable[[Session, PageCaller, Mapping[str, Any]], Dict[str, Any]]

NOT_UPDATED = "The dashboard could not be changed just now, so nothing was changed. Try again in a moment."
NOT_RESTORED = "The version could not be brought back just now, so nothing was changed. Try again in a moment."
NOT_REFRESHED = "The dashboard could not be refreshed just now. Try again in a moment."
NOT_DELETED = "The dashboard could not be deleted just now, so nothing was deleted. Try again in a moment."
NO_HISTORY = "The dashboard's history could not be read just now. Try again in a moment."
ONE_AT_A_TIME = "Give version or against, not both: one version with its document, or what changed."
UPDATED = "The dashboard's title and audience are as dashboard says now."
REFRESHED = ("Its feeds run within {seconds} seconds. Read the dashboard after that to see how each one went.")
NO_STORED_FEEDS = "None of its feeds is stored: each is read when a person opens the dashboard, so there is none to run."
DELETED = "The dashboard, its {versions} and its feeds' stored values are deleted."
READ_HISTORY_ON = "Call platform_read_dashboard_history again with this dashboard_id and offset {next_offset} for more."
READ_CHANGES_ON = ("Call platform_read_dashboard_history again with this dashboard_id, the same against and offset "
                   "{next_offset} for more.")


def _text(params: Mapping[str, Any], name: str) -> Optional[str]:
    """A text parameter without its outer spaces, or None when it is left out or empty."""
    value = params.get(name)
    return value.strip() or None if isinstance(value, str) else value


def _updated(db: Session, caller: PageCaller, params: Mapping[str, Any]) -> Dict[str, Any]:
    answer = change_dashboard(db, caller, id_of(params), params.get("title"), params.get("audience"))
    return {"success": True, "dashboard": answer["dashboard"], "message": UPDATED}


def _restored(db: Session, caller: PageCaller, params: Mapping[str, Any]) -> Dict[str, Any]:
    answer = restore_version(db, caller, id_of(params), _text(params, "version"), note_of(params),
                             base_version_of(params))
    waits = answer.get("waiting") is not None
    return {"success": True, "dashboard": answer["dashboard"], "waiting": waits,
            "message": SAVED_WAITING if waits else SAVED_SHOWN}


def _refreshed(db: Session, caller: PageCaller, params: Mapping[str, Any]) -> Dict[str, Any]:
    asked = refresh_dashboard(db, caller, id_of(params))
    said = REFRESHED.format(seconds=asked["next_tick_seconds"]) if asked["feeds"] else NO_STORED_FEEDS
    return {"success": True, **asked, "message": said}


def _deleted(db: Session, caller: PageCaller, params: Mapping[str, Any]) -> Dict[str, Any]:
    gone = delete_dashboard(db, caller, id_of(params))
    versions = "1 version" if gone["versions"] == 1 else f"{gone['versions']} versions"
    return {"success": True, **gone, "message": DELETED.format(versions=versions)}


def _compared(db: Session, caller: PageCaller, dashboard_id: Any, against: str, offset: int) -> Dict[str, Any]:
    """What changed between two versions, each named by its id and status; their documents are read one at a time."""
    pair = compare_dashboard(db, caller, dashboard_id, against)
    sides = {side: {key: pair[side][key] for key in ("version", "status", "created_at")} for side in ("left", "right")}
    return listed_answer("changes", pair["changes"], offset, READ_CHANGES_ON, **sides)


def _history(db: Session, workspace_id: UUID, params: Mapping[str, Any]) -> Dict[str, Any]:
    """The history read, synchronously: the versions, one of them, or what changed (module docstring)."""
    offset = offset_of(params)
    if offset is None:
        return refusal(BAD_OFFSET)
    version, against = _text(params, "version"), _text(params, "against")
    if version is not None and against is not None:
        return refusal(ONE_AT_A_TIME)
    caller, dashboard_id = driving_caller(db, workspace_id, params), id_of(params)
    if version is not None:
        return version_answer(read_version(db, caller, dashboard_id, version), offset)
    if against is not None:
        return _compared(db, caller, dashboard_id, against, offset)
    return listed_answer("versions", dashboard_history(db, caller, dashboard_id)["versions"], offset, READ_HISTORY_ON)


def _write(act: Act, failed: str) -> Callable[..., Any]:
    """The handler of one write: ``act`` made as the caller the server names, committed once, off the event loop."""
    def work(db: Session, workspace_id: UUID, params: Mapping[str, Any]) -> Dict[str, Any]:
        return kept(db, lambda: act(db, driving_caller(db, workspace_id, params), params))

    async def handler(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
        return switched_off() or await answered_off_loop(work, failed, db, workspace_id, params)

    return handler


async def read_dashboard_history_tool(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """platform_read_dashboard_history: a dashboard's versions, one of them, or what changed between two."""
    return switched_off() or await answered_off_loop(_history, NO_HISTORY, db, workspace_id, params)


HANDLERS: Mapping[str, Callable[..., Any]] = MappingProxyType({
    "platform_update_dashboard": _write(_updated, NOT_UPDATED),
    "platform_read_dashboard_history": read_dashboard_history_tool,
    "platform_restore_dashboard_version": _write(_restored, NOT_RESTORED),
    "platform_refresh_dashboard": _write(_refreshed, NOT_REFRESHED),
    "platform_delete_dashboard": _write(_deleted, NOT_DELETED),
})

__all__ = ["DELETED", "HANDLERS", "NO_STORED_FEEDS", "ONE_AT_A_TIME", "REFRESHED", "UPDATED",
           "read_dashboard_history_tool"]
