"""PRD-313 US-105: what an agent's tool did is in the audit log, whatever the policy dial says.

A call to a tool that writes, or to a connected app, leaves two rows with one ``call_id``:

* **started**, written at the gate every lane passes (``UnifiedToolExecutor._policy_gate_check``). Where the
  policy plane judges the call, its verdict row (``policy:<decision>``) is that row; at ``off``, ``tool:started``.
* **finished** (``tool:finished``): how it ended and how long it took.

One without the other means nobody knows how the call ended. Neither holds an argument, an answer or an
error's text. Recording never stops a call (D7): a row that cannot be written is logged and counted by
``AuditService.log``.
"""
from __future__ import annotations

import asyncio
import functools
import logging
import re
import time
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Dict, Mapping, Optional
from uuid import uuid4

from sqlalchemy.orm import Session

from core.workspaces.audit import AuditService
from core.workspaces.audit_actor import acting

logger = logging.getLogger(__name__)

STARTED, FINISHED, RESOURCE = "tool:started", "tool:finished", "tool"
SUCCEEDED, FAILED, REFUSED, ASKED, CANCELLED = "succeeded", "failed", "refused", "waits_for_a_person", "cancelled"
READ = "read"
# Tools with no permission level of their own that only read. The classifier calls them writes, to be safe.
READS = frozenset({
    "semantic_search", "search_knowledge", "search_codebase", "search_multimodal", "search_tables", "search_images",
    "search_formulas", "query_database", "smart_query_database", "read_file", "list_directory",
    "widget_open_callback_form",
})
UNKNOWN_NAME = "<unknown>"
_NAME = re.compile(r"[A-Za-z0-9_.:-]{1,100}")
# Where a call that a person approved carries the approval's id.
_APPROVALS = ("approved_via_grant_id", "_resumed_from_grant")

Execute = Callable[..., Awaitable[Dict[str, Any]]]


@dataclass
class Call:
    """One tool call while it runs. ``started`` is its first row's fields, once that row is written."""

    call_id: str = field(default_factory=lambda: uuid4().hex)
    began: float = field(default_factory=time.monotonic)
    connected: bool = False
    started: Optional[Dict[str, Any]] = None


_CALL: ContextVar[Optional[Call]] = ContextVar("prd313_tool_call", default=None)


def to_a_connected_app() -> None:
    """The call being made is to a connected app, so it is recorded even when it only reads."""
    call = _CALL.get()
    if call is not None:
        call.connected = True


def current_call_id() -> Optional[str]:
    call = _CALL.get()
    return call.call_id if call is not None else None


def _worth_a_row(call: Call, tool_name: str, risk: Optional[str], is_composio: bool) -> bool:
    return call.connected or is_composio or (risk != READ and tool_name not in READS)


def _approval(caller_context: Any) -> Optional[Any]:
    context = caller_context if isinstance(caller_context, Mapping) else {}
    return next((context[key] for key in _APPROVALS if context.get(key) is not None), None)


def _write(db: Any, action: str, fields: Mapping[str, Any], more: Mapping[str, Any]) -> None:
    with Session(bind=db.get_bind()) as looks_up:  # connects only if the caller must be looked up
        who = acting(looks_up)
    AuditService(db).log(
        fields["workspace_id"], who.user_id, action, actor_type=who.actor_type, ip_address=who.ip_address,
        user_agent=who.user_agent, resource_type=RESOURCE, resource_name=fields["tool"],
        details={**who.details, **fields["details"], **more})


def note_start(
    db: Any, tool_name: str, *, workspace_id: Any, risk: Optional[str], is_composio: bool = False, trace: str = "",
    mode: Optional[str] = None, caller_context: Any = None, written: bool = False,
) -> None:
    """The call has reached the gate. ``written`` when the policy plane's verdict row says so already. Never raises."""
    call = _CALL.get()
    if call is None or call.started is not None or workspace_id is None:
        return
    if not _worth_a_row(call, tool_name, risk, is_composio):
        return
    named = tool_name if isinstance(tool_name, str) and _NAME.fullmatch(tool_name) else UNKNOWN_NAME
    details = {"call_id": call.call_id, "trace_id": trace, "risk": risk, "mode": mode}
    approval = _approval(caller_context)
    if approval is not None:
        details["approval_id"] = approval
    call.started = {"workspace_id": workspace_id, "tool": named, "details": details}
    if not written:
        _safely(db, STARTED, call.started, {})


def _safely(db: Any, action: str, fields: Mapping[str, Any], more: Mapping[str, Any]) -> None:
    try:
        _write(db, action, fields, more)
    except Exception:
        logger.exception("Audit %s for %s was not written", action, fields["tool"])


def outcome_of(result: Any) -> str:
    """How a call ended, out of the answer the model is given."""
    said = result if isinstance(result, Mapping) else {}
    if said.get("success", said.get("successful")):
        return SUCCEEDED
    if said.get("requires_approval") or said.get("requires_confirmation") or said.get("grant_id") is not None:
        return ASKED
    if said.get("permission_denied"):
        return REFUSED
    return FAILED


def _finish(db: Any, call: Call, outcome: str) -> None:
    if call.started is not None:
        _safely(db, FINISHED, call.started,
                {"outcome": outcome, "duration_ms": int((time.monotonic() - call.began) * 1000)})


def records_what_it_did(execute: Execute) -> Execute:
    """Wrap ``execute_tool``: a call that started leaves a row that says how it ended."""

    @functools.wraps(execute)
    async def wrapped(self: Any, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        call, outcome = Call(), FAILED
        token = _CALL.set(call)
        try:
            result = await execute(self, *args, **kwargs)
            outcome = outcome_of(result)
            return result
        except asyncio.CancelledError:
            outcome = CANCELLED
            raise
        finally:
            _CALL.reset(token)
            _finish(getattr(self, "db", None), call, outcome)
    return wrapped


__all__ = ["FINISHED", "STARTED", "current_call_id", "note_start", "outcome_of", "records_what_it_did",
           "to_a_connected_app"]
