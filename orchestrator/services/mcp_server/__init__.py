"""PRD-299 — Automatos over MCP: what POST /api/v1/mcp offers a server key, and how its calls run.

The wire is ``services/session_tools_rpc.py``, shared with the ticket sessions' route; this package is
the server key's side of it:

- ``catalogue``: the tools a key is listed, from the offered actions its scopes open
  (``core.security.server_key_scopes``), in a fixed order, each with its registry hints;
- ``caller``: the key as the wire's ``Caller``: which names it may call, and its arguments' shape;
- ``runner``: the one place a server key's turn is entered. Every call runs through the tool
  executor's ``platform_execute`` dispatcher on that turn, so the executor's gate judges it.
"""
from __future__ import annotations

from services.mcp_server.caller import CLIENT_HEADER, KeyCaller, KeyCallRefused, key_caller, parse_client_kind
from services.mcp_server.catalogue import FIND_ACTION, LIST_ALL, RUN_ACTION, tools_for
from services.mcp_server.runner import run_tool

__all__ = ["CLIENT_HEADER", "FIND_ACTION", "LIST_ALL", "RUN_ACTION", "KeyCallRefused", "KeyCaller", "key_caller",
           "parse_client_kind", "run_tool", "tools_for"]
