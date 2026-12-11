"""PRD-299 US-301 (reports): what a server key holding ``agent_reports:read`` reads of its agents' reports.

``platform_browse_reports`` lists the workspace's reports with each one's model, tokens, cost and calls, and
rolls them up by model and by trigger; ``platform_get_latest_report`` reads one agent's latest report whole:
its file path on the volume, its metrics, its text, and the text files of the tickets it came from. What a
run cost, in money, tokens, calls or the model that ran it, is the analytics category's, so on a server key's
turn:

- **No figures.** A row gives ``ROW_FIELDS`` alone (no cost, tokens, calls or model); the totals give the
  reports' duration alone; there is no roll-up by model, and the roll-up by trigger counts reports. The
  latest report's metrics are read through ``METRIC_FIELDS``, an allowlist. A report's summary and text are
  read without their figures (``report_key_text``). A filter by ``model`` is refused (``NO_MODEL_FILTER``).
- **An agent is named only to a key that also holds ``agents:read``.** Otherwise a row and a report give the
  agent's id, never ``agent_name``, and a report's title, summary and text call its agent ``agent #<id>``.
  A filter or lookup by ``agent_name`` is refused (``NAME_NEEDS_AGENTS``): it would tell names apart.
- **The linked tickets' files only with ``deliverables:read``.** Those files are the tickets' Deliverables, so
  they are not even read for a key without that scope (``reads_linked_files``); for one with it, each file is
  given without its path. The report's own file path is never given.
- **A stored failure's text reads as one fixed sentence**: the workspace worker's answer when the report's
  text could not be read (``CONTENT_UNREAD``), and a failed listing (``REPORTS_UNREAD``). A failed run's
  summary reads as ``FAILED_TEXT`` (``summary_failed``): the platform builds a failed ticket's summary from
  its stored error, and a heartbeat's from the first check that is not ``error``, which can be a failed
  ``llm_error`` or ``exec_error``.

Only the key's own workspace's reports are read (the handlers' queries hold it). Every other turn reads as
before.
"""
from __future__ import annotations

import functools
from typing import Any, Awaitable, Callable, Dict, Mapping, Optional

from sqlalchemy.orm import Session

from core.auth.scopes import AGENTS_READ, DELIVERABLES_READ
from modules.tools.discovery.report_key_text import FAILED_TEXT, agent_unnamed, summary_without_cost, without_figures

Handler = Callable[[Session, Any, Dict[str, Any]], Awaitable[Dict[str, Any]]]

ROW_FIELDS = ("id", "agent_id", "report_type", "status", "title", "summary", "created_at", "trigger", "duration_ms")
REPORT_FIELDS = ("id", "agent_id", "report_type", "title", "summary", "status", "created_at")
# What a key reads of a report's metrics: what ran, how long, and what it was for; never a figure of cost.
METRIC_FIELDS = ("trigger", "duration_ms", "started_at", "completed_at", "findings_count", "actions_count",
                 "task_id", "task_status", "steps_count", "recipe_id", "recipe_name", "recipe_execution_id")
FILE_FIELDS = ("deliverable_id", "title", "ticket_id", "content", "content_truncated", "note", "content_error")
FILES, FILES_NOTE, FILES_ERROR = "files", "files_note", "files_error"
AGENT_NAME = "agent_name"
NO_MODEL_FILTER = ("A key does not filter reports by model: which model a report used is the analytics "
                   "category's. Leave model out.")
NAME_NEEDS_AGENTS = ("A key that does not hold agents:read names an agent by its agent_id, not its name. "
                     "Use agent_id.")
REPORTS_UNREAD = "The reports could not be read just now. Try again later."
CONTENT_UNREAD = "The report's text could not be read."
# A report whose run failed (services.task_report, services.heartbeat_report, services.playbook_report and
# the orchestrator's heartbeat in services.heartbeat_service all file a failed run as critical).
FAILED_STATUS = "critical"
# A heartbeat's report is filed as warning only for a tick that ended in error.
HEARTBEAT_TRIGGER, HEARTBEAT_FAILED_STATUS = "heartbeat", "warning"
# How the heartbeat service words a failed check, the words a heartbeat's summary can be built from.
FAILED_SUMMARY_STARTS = ("LLM unavailable:", "Agent execution failed:")


def _server_key_turn() -> bool:
    from core.security.surface import server_key_turn

    return server_key_turn()


def _reads(scope: str) -> bool:
    from core.security.surface import key_reads

    return key_reads(scope)


def reads_linked_files() -> bool:
    """Whether a turn reads the text files of a report's tickets: every turn but a server key's that does not
    hold ``deliverables:read``."""
    return not _server_key_turn() or _reads(DELIVERABLES_READ)


def filter_refusal(params: Mapping[str, Any]) -> Optional[str]:
    """Why a key's call is refused for what it filters or looks up by; None when it may go on."""
    if params.get("model"):
        return NO_MODEL_FILTER
    if params.get(AGENT_NAME) and not _reads(AGENTS_READ):
        return NAME_NEEDS_AGENTS
    return None


def _trigger(record: Mapping[str, Any]) -> Any:
    """What filed the report: a row's ``trigger``, or the report's metrics' one."""
    metrics = record.get("metrics") if isinstance(record.get("metrics"), Mapping) else {}
    return record.get("trigger") or metrics.get("trigger")


def summary_failed(record: Mapping[str, Any]) -> bool:
    """Whether a report's summary can be a failed run's stored words: the report says its run failed, it is
    a heartbeat's filed for a tick that ended in error, or it opens as the heartbeat words a failed check."""
    if record.get("status") == FAILED_STATUS:
        return True
    if str(record.get("summary") or "").startswith(FAILED_SUMMARY_STARTS):
        return True
    return _trigger(record) == HEARTBEAT_TRIGGER and record.get("status") == HEARTBEAT_FAILED_STATUS


def _words_seen(record: Mapping[str, Any], field: str) -> Any:
    """A report's title or summary as a key reads it: a failed run's summary as ``FAILED_TEXT``, its agent
    unnamed without agents:read, no cost."""
    value = record.get(field)
    if not isinstance(value, str):
        return value
    if field == "summary" and summary_failed(record):
        return FAILED_TEXT
    if not _reads(AGENTS_READ):
        value = agent_unnamed(value, record.get(AGENT_NAME), record.get("agent_id"))
    return summary_without_cost(value) if field == "summary" else value


def _picked(record: Mapping[str, Any], fields: tuple) -> Dict[str, Any]:
    """``fields`` of ``record`` (title and summary as a key reads them), and its agent's name with
    agents:read."""
    picked = {field: _words_seen(record, field) if field in ("title", "summary") else record.get(field)
              for field in fields}
    return {**picked, AGENT_NAME: record.get(AGENT_NAME)} if _reads(AGENTS_READ) else picked


def browse_as_a_key_reads(answer: Mapping[str, Any]) -> Dict[str, Any]:
    """``platform_browse_reports``' answer as a server key reads it (see the module), in a new dict."""
    if not answer.get("success"):
        return {"success": False, "error": REPORTS_UNREAD}
    items = [_picked(item, ROW_FIELDS) for item in answer.get("items") or [] if isinstance(item, Mapping)]
    by_trigger = answer.get("by_trigger") if isinstance(answer.get("by_trigger"), Mapping) else {}
    totals = answer.get("totals") if isinstance(answer.get("totals"), Mapping) else {}
    return {"success": True, "period": answer.get("period"), "count": len(items),
            "totals": {"duration_ms": totals.get("duration_ms")},
            "by_trigger": {trigger: {"reports": (rolled or {}).get("reports")} for trigger, rolled in by_trigger.items()},
            "items": items}


def _file_seen(entry: Any) -> Any:
    return {field: entry[field] for field in FILE_FIELDS if field in entry} if isinstance(entry, Mapping) else entry


def _content_seen(report: Mapping[str, Any]) -> Dict[str, Any]:
    """The report's text without its figures, its agent unnamed without agents:read; or why there is none."""
    if "content_error" in report:
        return {"content": None, "content_error": CONTENT_UNREAD}
    content = report.get("content")
    if not isinstance(content, str):
        return {"content": None}
    seen = without_figures(content)
    if not _reads(AGENTS_READ):
        seen = agent_unnamed(seen, report.get(AGENT_NAME), report.get("agent_id"))
    return {"content": seen}


def report_as_a_key_reads(report: Mapping[str, Any]) -> Dict[str, Any]:
    """One report from ``platform_get_latest_report`` as a server key reads it (see the module)."""
    metrics = report.get("metrics") if isinstance(report.get("metrics"), Mapping) else {}
    seen = {**_picked(report, REPORT_FIELDS), **_content_seen(report),
            "metrics": {field: metrics[field] for field in METRIC_FIELDS if field in metrics}}
    files = report.get(FILES)
    if isinstance(files, list):
        seen = {**seen, FILES_NOTE: report.get(FILES_NOTE), FILES: [_file_seen(entry) for entry in files]}
    return {**seen, FILES_ERROR: report[FILES_ERROR]} if FILES_ERROR in report else seen


def latest_as_a_key_reads(answer: Mapping[str, Any]) -> Dict[str, Any]:
    """``platform_get_latest_report``' answer as a server key reads it, in a new dict."""
    report = answer.get("report")
    if not answer.get("success") or not isinstance(report, Mapping):
        return dict(answer)
    return {**answer, "report": report_as_a_key_reads(report)}


def _read_as_a_key(shape: Callable[[Mapping[str, Any]], Dict[str, Any]]) -> Callable[[Handler], Handler]:
    """A decorator: on a server key's turn the call's filters checked first (``filter_refusal``), then the
    handler's answer as ``shape`` gives it; every other turn passes through."""
    def decorate(handler: Handler) -> Handler:
        @functools.wraps(handler)
        async def wrapped(db: Session, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
            given: Dict[str, Any] = params or {}
            if not _server_key_turn():
                return await handler(db, workspace_id, given)
            refusal = filter_refusal(given)
            if refusal:
                return {"success": False, "error": refusal}
            return shape(await handler(db, workspace_id, given))
        return wrapped
    return decorate


browses_as_a_key_reads = _read_as_a_key(browse_as_a_key_reads)
reads_the_latest_as_a_key = _read_as_a_key(latest_as_a_key_reads)


__all__ = ["CONTENT_UNREAD", "FILE_FIELDS", "METRIC_FIELDS", "NAME_NEEDS_AGENTS", "NO_MODEL_FILTER",
           "REPORTS_UNREAD", "REPORT_FIELDS", "ROW_FIELDS", "browse_as_a_key_reads", "browses_as_a_key_reads",
           "filter_refusal", "latest_as_a_key_reads", "reads_linked_files", "reads_the_latest_as_a_key",
           "report_as_a_key_reads", "summary_failed"]
