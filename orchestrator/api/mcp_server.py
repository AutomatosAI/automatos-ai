"""PRD-299 US-101: POST /api/v1/mcp — Automatos over MCP, for a product's server key.

Streamable HTTP, POST only: one JSON-RPC message (or a batch) in, one JSON answer out, 202 for
notifications alone. No session id and no event stream: a client's GET for a stream is answered 405,
which the transport allows a server that has none. It answers ``initialize``, notifications,
``tools/list``, ``tools/call`` and ``ping`` through the wire the ticket sessions use
(``services/session_tools_rpc.py``), with the server key as its caller (``services/mcp_server/``).
``initialize`` echoes a protocol version the wire supports, else its newest, which the
``MCP-Protocol-Version`` header names.

- **Off by default.** ``MCP_SERVER_ENABLED`` off: 404, before anything else is read. Not edition-gated.
- **Who may call (§5.2).** Only a server key holding ``mcp:connect``
  (``core.auth.server_key_gate.server_key_only``), under its per-key limits as on every keyed route.
  Each tools/call after a request's first is charged to the key's requests a minute again, so a batch
  cannot multiply the limit.
- **What it is listed.** A short list by default; ``?tools=all`` lists every action the key may call in
  its place (``services/mcp_server/catalogue.py``).
- **How much it reads.** The body is counted as it arrives, after the key has passed: past
  ``MAX_BODY_BYTES`` it is 413, whether its length was declared or it was sent chunked.
"""
from __future__ import annotations

import itertools
import json
import logging
from typing import Any, Callable, Optional

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from config import config
from core.auth.dependencies import RequestContext
from core.auth.scopes import MCP_CONNECT
from core.auth.server_key_gate import KEY_SCOPE_MARKER_ATTR, server_key_only
from core.security.body_limit import PAYLOAD_TOO_LARGE, TOO_LARGE
from services import session_tools_rpc
from services.mcp_server import CLIENT_HEADER, LIST_ALL, key_caller, parse_client_kind, run_tool

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1", tags=["mcp"])

SERVER_VERSION = "1.0"
LIST_QUERY = "tools"
NOT_FOUND = "Not Found"
INVALID_JSON = "invalid JSON"
MAX_BODY_BYTES = 1024 * 1024  # a megabyte: far more than one message, or a batch of the wire's twenty, carries
_KEY_GATE = server_key_only(MCP_CONNECT)


async def _key_on_the_route(request: Request) -> RequestContext:
    """404 while the route is off; then only a server key holding mcp:connect."""
    if not config.MCP_SERVER_ENABLED:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=NOT_FOUND)
    return await _KEY_GATE(request)


setattr(_key_on_the_route, KEY_SCOPE_MARKER_ATTR, MCP_CONNECT)


def _charge_each_call_after_the_first(ctx: RequestContext) -> Callable[[str], Any]:
    """``on_call`` for the wire: the gate charged the request once; each further tools/call in it is
    charged to the key's requests a minute, off the loop. Over the limit, the call is refused in the
    limiter's own words."""
    from services.key_limits import enforce_on_own_session

    calls = itertools.count()

    async def charge(_name: str) -> Optional[str]:
        if next(calls) == 0:
            return None
        try:
            await run_in_threadpool(enforce_on_own_session, ctx)
        except HTTPException as over:
            return str(over.detail)
        return None

    return charge


# Only POST is defined on purpose, as on the session route (api/session_tools.py): a GET for a
# server-initiated stream and the shutdown DELETE are answered 405.
@router.post("/mcp")
async def mcp_server(request: Request, ctx: RequestContext = Depends(_key_on_the_route)) -> Response:
    """The MCP endpoint for a server key. JSON-RPC in, JSON-RPC out; 202 for notifications alone."""
    try:
        payload = json.loads(await _body(request))
    except (ValueError, RecursionError):  # malformed, or nested past reading: a protocol error, not a 500
        logger.info("[mcp-server] %s sent a body that is not JSON", ctx.user.id)
        return _json({"jsonrpc": "2.0", "id": None,
                      "error": {"code": session_tools_rpc.PARSE_ERROR, "message": INVALID_JSON}})
    list_all = request.query_params.get(LIST_QUERY) == LIST_ALL
    client_kind = parse_client_kind(request.headers.get(CLIENT_HEADER))
    caller = await run_in_threadpool(key_caller, ctx, list_all, client_kind)
    reply = await session_tools_rpc.handle_payload(
        payload, caller, server_version=SERVER_VERSION, call=run_tool,
        on_call=_charge_each_call_after_the_first(ctx),
    )
    if reply is None:
        return Response(status_code=status.HTTP_202_ACCEPTED)
    return _json(reply)


async def _body(request: Request) -> bytes:
    """The request's body, counted as it arrives: past ``MAX_BODY_BYTES`` it is 413 and read no further.
    The app-wide limit (main.py) reads a declared length only, and a body sent chunked declares none."""
    received = bytearray()
    async for chunk in request.stream():
        received.extend(chunk)
        if len(received) > MAX_BODY_BYTES:
            raise HTTPException(status_code=PAYLOAD_TOO_LARGE, detail=TOO_LARGE)
    return bytes(received)


def _json(body: Any) -> Response:
    # No session id: this server is stateless, so a client has nothing to echo.
    return JSONResponse(content=body, headers={"MCP-Protocol-Version": session_tools_rpc.LATEST_PROTOCOL_VERSION})
