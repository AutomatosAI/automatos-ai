"""PRD-313 US-105: what an agent's tool did is in the audit log, whatever the policy dial says.

A call to a tool that writes, or to a connected app, leaves two rows with one ``call_id``:

* **started**, written at the gate every lane passes (``UnifiedToolExecutor._policy_gate_check``). Where the
  policy plane judges the call, its verdict row (``policy:<decision>``) is that row; at ``off``, ``tool:started``.
* **finished** (``tool:finished``): how it ended and how long it took.

One without the other means nobody knows how the call ended. Neither holds an argument, an answer or an
error's text. Recording never stops a call (D7): a row that cannot be written is logged and counted by
``AuditService.log``. Rows are written on a thread, so a slow database holds up this call and no other.

The scheduled checks call platform actions with no ``execute_tool`` around them: ``records_a_direct_call``
is for those.
"""
from __future__ import annotations

import asyncio
import functools
import logging
import re
import time
from contextlib import nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Dict, Mapping, Optional, Union
from uuid import uuid4

from sqlalchemy.engine import Connection
from sqlalchemy.orm import Session

from core.workspaces.audit import AuditService
from core.workspaces.audit_actor import acting, acting_for, trace_name
from modules.tools.execution.acting_agent import driving_person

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
    writing: Optional["asyncio.Future[None]"] = None  # the first row, on its thread
    over: bool = False


_CALL: ContextVar[Optional[Call]] = ContextVar("prd313_tool_call", default=None)


def to_a_connected_app() -> None:
    """The call being made is to a connected app, so it is recorded even when it only reads."""
    call = _current()
    if call is not None:
        call.connected = True


def _current() -> Optional[Call]:
    """The call this code runs in. A task that a call left behind is not in it any more."""
    call = _CALL.get()
    return call if call is not None and not call.over else None


def current_call_id() -> Optional[str]:
    call = _current()
    return call.call_id if call is not None else None


def _worth_a_row(call: Call, tool_name: str, risk: Optional[str], is_composio: bool) -> bool:
    return call.connected or is_composio or (risk != READ and tool_name not in READS)


def _approval(caller_context: Any) -> Union[int, str, None]:
    context = caller_context if isinstance(caller_context, Mapping) else {}
    given = next((context[key] for key in _APPROVALS if context.get(key) is not None), None)
    return given if isinstance(given, int) else trace_name(given)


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
    call = _current()
    if call is None or call.started is not None or workspace_id is None:
        return
    if not _worth_a_row(call, tool_name, risk, is_composio):
        return
    named = tool_name if isinstance(tool_name, str) and _NAME.fullmatch(tool_name) else UNKNOWN_NAME
    details = {"call_id": call.call_id, "trace_id": trace_name(trace), "risk": risk, "mode": mode}
    approval = _approval(caller_context)
    if approval is not None:
        details["approval_id"] = approval
    call.started = {"workspace_id": workspace_id, "tool": named, "details": details}
    if not written:
        call.writing = _off_the_loop(db, STARTED, call.started)


def _safely(db: Any, action: str, fields: Mapping[str, Any], more: Mapping[str, Any]) -> None:
    try:
        _write(db, action, fields, more)
    except Exception:
        logger.exception("Audit %s for %s was not written", action, fields["tool"])


def _shares_one_connection(db: Any) -> bool:
    """A session on one connection, not an engine: a thread would use that connection while the call does."""
    return isinstance(getattr(db, "bind", None), Connection)


def _off_the_loop(db: Any, action: str, fields: Mapping[str, Any]) -> Optional["asyncio.Future[None]"]:
    """Write on a thread when an event loop runs here, and at once when none does."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        _safely(db, action, fields, {})
        return None
    if _shares_one_connection(db):
        _safely(db, action, fields, {})
        return None
    return asyncio.ensure_future(asyncio.to_thread(_safely, db, action, fields, {}))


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


async def _finish(db: Any, call: Call, outcome: str) -> None:
    if call.started is None:
        return
    more = {"outcome": outcome, "duration_ms": int((time.monotonic() - call.began) * 1000)}
    if call.writing is not None:
        await call.writing
    if _shares_one_connection(db):
        _safely(db, FINISHED, call.started, more)
        return
    await asyncio.to_thread(_safely, db, FINISHED, call.started, more)


async def _recorded(db: Any, run: Callable[[], Awaitable[Dict[str, Any]]]) -> Dict[str, Any]:
    call, outcome = Call(), FAILED
    token = _CALL.set(call)
    try:
        result = await run()
        outcome = outcome_of(result)
        return result
    except asyncio.CancelledError:
        outcome = CANCELLED
        raise
    finally:
        _CALL.reset(token)
        call.over = True
        await asyncio.shield(_finish(db, call, outcome))  # a call cancelled twice still leaves its row


def records_what_it_did(execute: Execute) -> Execute:
    """Wrap ``execute_tool``: a call that started leaves a row that says how it ended."""

    @functools.wraps(execute)
    async def wrapped(self: Any, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        return await _recorded(getattr(self, "db", None), functools.partial(execute, self, *args, **kwargs))
    return wrapped


def _permission_level(action_name: str) -> Optional[str]:
    from modules.tools.discovery.action_registry import get_action_registry, normalize_permission_level

    return normalize_permission_level(getattr(get_action_registry().get(action_name), "permission_level", None))


def records_a_direct_call(execute: Execute) -> Execute:
    """Wrap ``PlatformActionExecutor.execute``. Called inside a tool call it adds nothing: that call has its
    rows. Called by a scheduled check itself, it leaves them here, with the agent the check is run as."""

    @functools.wraps(execute)
    async def wrapped(
        self: Any, action_name: str, params: Any, caller_context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        run = functools.partial(execute, self, action_name, params, caller_context)
        if _current() is not None:
            return await run()
        db = getattr(self, "db", None)

        async def started() -> Dict[str, Any]:
            note_start(db, action_name, workspace_id=getattr(self, "workspace_id", None),
                       risk=_permission_level(action_name), caller_context=caller_context)
            return await run()

        agent_id = caller_context.get("agent_id") if isinstance(caller_context, Mapping) else None
        with acting_for(agent_id, driving_person(caller_context), None) if agent_id else nullcontext():
            return await _recorded(db, started)
    return wrapped


__all__ = ["FINISHED", "STARTED", "current_call_id", "note_start", "outcome_of",
           "records_a_direct_call", "records_what_it_did", "to_a_connected_app"]
