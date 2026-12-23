"""PRD-245 W1 — the MCP wire a ticket session talks to us over (decision D1).

Claude Code (and Codex) speak the Model Context Protocol: JSON-RPC 2.0 over a
single HTTP endpoint. This module is that protocol and nothing else — auth,
scope and execution live in ``api/session_tools.py`` and
``services/session_tools.py`` — so the wire is unit-testable without a client.

**Why hand-written rather than the SDK.** The official ``mcp`` package requires
``uvicorn>=0.31.1`` (and a new httpx major); this backend pins
``uvicorn==0.24.0`` and boots on it. Taking the SDK would mean upgrading the ASGI
server under a mature app for four JSON shapes — and this repo has already lost a
day to a starlette/fastapi pin interaction (``starlette-coldboot-include-router``).
The protocol a tools-only server must answer is small and stable; we implement it
and test it. Recorded as the PRD's named fallback, not an oversight.

What a client needs answered, in the order Claude Code 2.1.267 sends it:

* ``server/discover`` — the v2 runtime's capability PROBE, sent before anything
  else. Method-not-found over HTTP 200 is the correct answer: it classifies us
  as a legacy server and the real handshake follows;
* ``initialize`` — version + capabilities + who we are;
* ``notifications/initialized`` (and any other notification) — no reply at all;
* ``tools/list`` — the fixed list (``services/session_tools.py``);
* ``tools/call`` — run one, and report a FAILURE AS A RESULT (``isError``), not
  as a JSON-RPC error: a tool that refused is something the model must read and
  act on, while a JSON-RPC error is a broken request;
* ``ping`` — liveness;
* anything else — method not found, which a client tolerates for a capability we
  never advertised.

PRD-299: the wire serves **a caller**, not only a ticket session. A ``Caller`` says which tools it
is offered, how a name it was not offered is answered, how its arguments are scoped and what its
``call`` receives. A ``SessionContext`` is wrapped as one (``SessionCaller``) exactly as before;
``POST /api/v1/mcp`` passes a server key's caller (``services/mcp_server/``).
"""
from __future__ import annotations

import inspect
import json
import logging
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Dict, List, Optional, Protocol, Tuple, Union, runtime_checkable

from services import session_tool_groups, session_tools
from services.session_tools import SessionContext, SessionToolRefused

logger = logging.getLogger(__name__)

SERVER_NAME = "automatos"
SERVER_TITLE = "Automatos"
# The dated protocol revisions we answer. A client asking for one of these gets
# it echoed; anything else gets our newest, which is what the spec asks of a
# server that cannot speak the requested version.
#
# These are exactly the pre-2026 revisions Claude Code 2.1.267 accepts back:
# echoing anything outside its list — ``2026-07-28`` above all, which its own
# capability PROBE names — fails the handshake with "Server's protocol version
# is not supported". 2.1.267 asks for 2025-11-25.
SUPPORTED_PROTOCOL_VERSIONS: Tuple[str, ...] = (
    "2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05", "2024-10-07",
)
LATEST_PROTOCOL_VERSION = SUPPORTED_PROTOCOL_VERSIONS[0]
# The v2-runtime capability probe a 2.1.267 client sends BEFORE ``initialize``.
# Answering it with method-not-found (HTTP 200, JSON-RPC -32601) is what makes
# the client classify us as a legacy server and carry on with the handshake;
# hanging, closing or a 4xx here loses the connection before it starts.
DISCOVERY_PROBE_METHOD = "server/discover"

# The most messages one request body may carry. Real clients send one message, or
# a small handful during discovery.
MAX_BATCH_MESSAGES = 20

# JSON-RPC 2.0
PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603

MAX_RESULT_CHARS = session_tools.MAX_TOOL_RESULT_CHARS

# Asked before each tool call: a refusal reason, or None. It may be a coroutine
# function: F330 counts the call on a worker thread, off the event loop.
OnCall = Callable[[str], Union[Optional[str], Awaitable[Optional[str]]]]

SESSION_INSTRUCTIONS = (
    "Automatos, the manager that gave you this ticket. These tools reach the board, "
    "your reports, the workspace's knowledge and the owner's database (read-only). "
    "Scope is fixed to your own ticket."
)


@runtime_checkable
class Caller(Protocol):
    """Who is on the wire: what it is offered, and how its calls are scoped (PRD-299)."""

    instructions: str
    refusals: Tuple[type, ...]  # exceptions whose message is the refusal the caller reads

    @property
    def context(self) -> Any:
        """What ``call`` receives as its third argument."""

    def label(self) -> str:
        """Who the caller is, for the backend log."""

    def tool_definitions(self) -> List[Dict[str, Any]]:
        """The tools/list answer's tools, in their fixed order."""

    def offered_tool(self, name: str) -> Optional[Any]:
        """The tool ``name`` names, if this caller is offered it; it carries ``.name``."""

    def not_offered_text(self, name: str) -> str:
        """The answer to a call of a tool this caller was not offered."""

    def resolve_parameters(self, tool: Any, arguments: Any) -> Any:
        """The call's arguments, scoped to this caller."""


@dataclass(frozen=True)
class SessionCaller:
    """A ticket session (PRD-245) as a ``Caller``: its agent's tool groups, scoped to its ticket."""

    ctx: SessionContext
    instructions: str = SESSION_INSTRUCTIONS
    refusals: Tuple[type, ...] = (SessionToolRefused,)

    @property
    def context(self) -> SessionContext:
        return self.ctx

    def label(self) -> str:
        return f"ticket #{self.ctx.task_id}"

    def tool_definitions(self) -> List[Dict[str, Any]]:
        return session_tool_groups.offered_definitions(self.ctx)

    def offered_tool(self, name: str) -> Optional[Any]:
        return session_tool_groups.offered_tool(self.ctx, name)   # #942: only this agent's groups' tools

    def not_offered_text(self, name: str) -> str:
        return session_tool_groups.not_offered_text(self.ctx, name)

    def resolve_parameters(self, tool: Any, arguments: Any) -> Any:
        return session_tools.resolve_parameters(tool, arguments, self.ctx)


def _as_caller(ctx: Union[SessionContext, Caller]) -> Caller:
    """A caller is served as it is. Anything else is a ticket session's context, wrapped as it was
    read before: the session route hands over what it resolved, which is nothing at all for a
    message that calls no tool (tests/test_f131_a_failed_step_never_reports_complete.py)."""
    return ctx if isinstance(ctx, Caller) else SessionCaller(ctx)


def _error(rpc_id: Any, code: int, message: str, data: Any = None) -> Dict[str, Any]:
    err: Dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        err["data"] = data
    return {"jsonrpc": "2.0", "id": rpc_id, "error": err}


def _result(rpc_id: Any, result: Dict[str, Any]) -> Dict[str, Any]:
    return {"jsonrpc": "2.0", "id": rpc_id, "result": result}


def _text_content(text: str, *, is_error: bool = False) -> Dict[str, Any]:
    body = text if len(text) <= MAX_RESULT_CHARS else text[:MAX_RESULT_CHARS] + "\n…(truncated)"
    return {"content": [{"type": "text", "text": body}], "isError": bool(is_error)}


def written_text(result: Dict[str, Any]) -> str:
    """The text ``render_result`` writes for a successful ``result``, before its bound is applied: what
    a caller measures to know its answer is written whole (``services/mcp_server/answer_fit.py``)."""
    from modules.tools.formatting.tickets_by_number import by_number_only

    # 7 Oct: a session reads each ticket by its board number only
    payload = by_number_only({k: v for k, v in result.items() if k not in ("success", "tool")})
    body = payload.get("result", payload) if isinstance(payload, dict) else payload
    return json.dumps(body, indent=2, default=str) if not isinstance(body, str) else body


def render_result(result: Dict[str, Any]) -> Dict[str, Any]:
    """One executor result as MCP tool output. A refusal or failure is content
    with ``isError``, so the model reads WHY and can choose differently."""
    if result.get("success"):
        return _text_content(written_text(result))
    message = _safe_error(result.get("error"))
    hint = result.get("hint") or result.get("detail")
    return _text_content(f"{message}\n{hint}" if hint else message, is_error=True)


# An executor that catches everything sets ``error`` to ``str(exc)``, so a driver
# fault or a SQL error would arrive as the tool's own explanation — read by a
# model whose prompt an injected page may be steering, and repeated into a report
# the operator reads. A refusal we wrote is for the model; an exception is not.
_INTERNAL_ERROR_SIGNS = (
    "Traceback", "psycopg", "sqlalchemy", "SQL:", "sqlstate", "asyncpg",
    "/orchestrator/", "/site-packages/", "Error at 0x", "object at 0x",
)
GENERIC_TOOL_FAILURE = (
    "that did not work on the server side. It is not something you can fix from here — "
    "say so in your result and carry on with what you can do."
)


# A refusal we wrote is short; a longer text is taken for an exception's. The executor's own refusals are
# the exception to that: one names every parameter its action takes, which is long for a large action.
LONGEST_REFUSAL_CHARS = 600


def _the_executors_own(message: str) -> bool:
    """Whether ``message`` is one of the executor's own refusals of a call (a parameter the action does
    not take, a required one left out, an unknown action), read from how it starts."""
    from modules.tools.execution.refused_calls import executor_reason

    return executor_reason(message) is not None


def _safe_error(raw: Any) -> str:
    """The failure text a session may read. Anything that looks like an internal
    fault becomes one fixed sentence; the detail is already in the backend log.
    The executor's own refusal of a call is read whole, whatever its length: it
    tells the caller how to send the call again."""
    message = str(raw or "").strip()
    if not message:
        return "the tool did not succeed and gave no reason"
    low = message.lower()
    too_long = len(message) > LONGEST_REFUSAL_CHARS and not _the_executors_own(message)
    if too_long or any(sign.lower() in low for sign in _INTERNAL_ERROR_SIGNS):
        logger.warning("[session-tools] internal failure withheld from a session: %s", message[:400])
        return GENERIC_TOOL_FAILURE
    return message


def protocol_version(requested: Any) -> str:
    asked = str(requested or "").strip()
    return asked if asked in SUPPORTED_PROTOCOL_VERSIONS else LATEST_PROTOCOL_VERSION


def initialize_result(requested: Any, *, server_version: str,
                      instructions: str = SESSION_INSTRUCTIONS) -> Dict[str, Any]:
    return {
        "protocolVersion": protocol_version(requested),
        "capabilities": {"tools": {"listChanged": False}},
        "serverInfo": {"name": SERVER_NAME, "title": SERVER_TITLE, "version": server_version},
        "instructions": instructions,
    }


def tools_list_result(ctx: Union[SessionContext, Caller]) -> Dict[str, Any]:
    """#942: this caller's tools, in the fixed order (a session: core, then its agent's groups)."""
    return {"tools": _as_caller(ctx).tool_definitions()}


async def handle_message(
    message: Any,
    ctx: Union[SessionContext, Caller],
    *,
    server_version: str,
    call: Callable[[Any, Any, Any], Awaitable[Dict[str, Any]]],
    on_call: Optional[OnCall] = None,
) -> Optional[Dict[str, Any]]:
    """One JSON-RPC message → the reply, or ``None`` for a notification.

    ``call`` runs a tool with ALREADY-SCOPED parameters (injected, so the wire
    is testable without the executor); the scope — and the refusal when a call
    asks for something a session may not have — is applied HERE, so no caller
    can pass round it. ``on_call`` is asked before each tool call and returns a
    REFUSAL REASON when the ticket has spent its allowance, else ``None``.
    """
    if not isinstance(message, dict):
        return _error(None, INVALID_REQUEST, "a JSON-RPC message must be an object")
    caller = _as_caller(ctx)
    rpc_id = message.get("id")
    method = str(message.get("method") or "")
    params = message.get("params") if isinstance(message.get("params"), dict) else {}
    is_notification = "id" not in message

    if method.startswith("notifications/"):
        return None
    if is_notification:
        return None

    if method == "initialize":
        return _result(rpc_id, initialize_result(params.get("protocolVersion"), server_version=server_version,
                                                 instructions=caller.instructions))
    if method == "ping":
        return _result(rpc_id, {})
    if method == "tools/list":
        return _result(rpc_id, tools_list_result(caller))
    if method == "tools/call":
        return await _handle_tools_call(rpc_id, params, caller, call=call, on_call=on_call)
    if method in ("prompts/list", "resources/list", "resources/templates/list"):
        # Capabilities we never advertised. A client that asks anyway (its
        # discovery step lists prompts and resources alongside tools) gets an
        # empty list rather than an error: cheaper than being reported broken.
        return _result(rpc_id, {"prompts": []} if method == "prompts/list" else {"resources": []})
    # Everything else — including the ``server/discover`` probe, which MUST get
    # this and not a 4xx — is method-not-found over HTTP 200.
    return _error(rpc_id, METHOD_NOT_FOUND, f"unknown method {method!r}")


async def _handle_tools_call(
    rpc_id: Any,
    params: Dict[str, Any],
    caller: Caller,
    *,
    call: Callable[[Any, Any, Any], Awaitable[Dict[str, Any]]],
    on_call: Optional[OnCall],
) -> Dict[str, Any]:
    name = str(params.get("name") or "")
    tool = caller.offered_tool(name)
    # The call is charged BEFORE the name is judged. Charging only known names
    # left the allowance trivially avoidable: an unknown name cost nothing, so a
    # session could call the endpoint without limit and never be refused.
    if on_call is not None:
        refusal = on_call(tool.name if tool is not None else name)
        if inspect.isawaitable(refusal):
            refusal = await refusal
        if refusal:
            return _result(rpc_id, _text_content(refusal, is_error=True))
    if tool is None:
        return _result(rpc_id, _text_content(caller.not_offered_text(name), is_error=True))
    try:
        scoped = caller.resolve_parameters(tool, params.get("arguments"))
        result = await call(tool, scoped, caller.context)
    except caller.refusals as refused:
        return _result(rpc_id, _text_content(str(refused), is_error=True))
    except Exception:  # noqa: BLE001 — a broken tool is output, never a dead session
        logger.error("[session-tools] %s failed for %s", tool.name, caller.label(), exc_info=True)
        return _result(rpc_id, _text_content(
            f"{tool.name} could not run — the operator can see why in the backend log.", is_error=True))
    return _result(rpc_id, render_result(result))


async def handle_payload(
    payload: Any,
    ctx: Union[SessionContext, Caller],
    *,
    server_version: str,
    call: Callable[[Any, Any, Any], Awaitable[Dict[str, Any]]],
    on_call: Optional[OnCall] = None,
) -> Optional[Any]:
    """A whole request body: one message, or a batch. ``None`` = nothing to
    answer (every message was a notification), which the route sends as 202."""
    if isinstance(payload, list):
        if not payload:
            return _error(None, INVALID_REQUEST, "an empty batch is not a request")
        if len(payload) > MAX_BATCH_MESSAGES:
            # One body may be megabytes, and every tools/call in it runs a real
            # tool and a commit. A client sends a handful of messages at a time;
            # anything beyond that is a way to turn one request into thousands.
            return _error(
                None, INVALID_REQUEST,
                f"a batch may carry at most {MAX_BATCH_MESSAGES} messages; this one has {len(payload)}",
            )
        replies: List[Dict[str, Any]] = []
        for message in payload:
            reply = await handle_message(message, ctx, server_version=server_version, call=call, on_call=on_call)
            if reply is not None:
                replies.append(reply)
        return replies or None
    return await handle_message(payload, ctx, server_version=server_version, call=call, on_call=on_call)
