"""PRD-299 Wave 3: shared helpers for the tests of what a server key does that reaches outside the install or
spends (the web, a business site scan, the code graph's writes), through POST /api/v1/mcp.

- ``quiet``: no notice goes out for an approval a test raises, the write limit finds no Redis (CI has none), and
  deciding a key's card keeps no memory and no audit row (each its own store, not the code under test);
- ``run``: one ``run_action`` call as a key; ``waits`` and ``refused`` read its answer;
- ``scalar``: one value from the database;
- ``grant``: the approval row; ``grant_it``: a person's yes, through the approval route's own function;
- ``on_a_keys_turn``: a handler entered on a server key's turn, as the granted run enters it.
"""
from __future__ import annotations

import asyncio
from contextlib import contextmanager
from types import SimpleNamespace as NS
from typing import Any, Dict, Iterable, Iterator, Optional
from unittest.mock import AsyncMock
from uuid import UUID

from sqlalchemy import text

from tests.helpers_prd299 import call_tool, tool_json, tool_text

GRANTS = "SELECT count(*) FROM approval_grants WHERE workspace_id = CAST(:w AS uuid)"
A_KEY = "sdk:00000000-0000-4000-8000-000000000301"
OWNER_ID = 7


def quiet(monkeypatch: Any) -> None:
    """Stand in for the approval's notice, Redis, the memory of a click and the approval route's audit row."""
    import api.approval_grants as ag

    monkeypatch.setattr("modules.tools.execution.tool_grants._notify_approval_pending", lambda grant, ws: None)
    monkeypatch.setattr("core.security.rate_limiter._get_redis", lambda: None)
    monkeypatch.setattr("services.click_memory.remember_the_click", AsyncMock(return_value=None))
    monkeypatch.setattr(ag, "_audit", lambda *a, **k: None)


def scalar(new_session: Any, sql: str, **params: Any) -> Any:
    """One value ``sql`` reads."""
    s = new_session()
    try:
        return s.execute(text(sql), params).scalar()
    finally:
        s.close()


def grants(new_session: Any, ws: str) -> int:
    """How many approval rows the workspace holds."""
    return scalar(new_session, GRANTS, w=ws)


def run(client: Any, key: str, action: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """One ``run_action`` call as ``key``: the tools/call result."""
    return call_tool(client, key, "run_action", {"action": action, "params": params or {}})


def waits(reply: Dict[str, Any], action: str) -> int:
    """The approval a call that waits for a person names."""
    assert reply["isError"] is False, tool_text(reply)
    answer = tool_json(reply)
    assert (answer["waiting_on_a_person"], answer["status"], answer["action"]) == (True, "pending", action)
    return answer["approval_id"]


def refused(reply: Dict[str, Any]) -> str:
    """The sentence a refused call reads."""
    assert reply["isError"] is True, tool_text(reply)
    return tool_text(reply)


def grant(new_session: Any, grant_id: int) -> Any:
    """The approval row ``grant_id``."""
    from core.models.approval_grants import ApprovalGrant

    s = new_session()
    try:
        return s.get(ApprovalGrant, grant_id)
    finally:
        s.close()


def grant_it(new_session: Any, ws: str, grant_id: int) -> Any:
    """A person's yes to ``grant_id``, through the approval route's own function (the call then runs)."""
    import api.approval_grants as ag

    ctx = NS(workspace_id=UUID(ws), user=NS(id=OWNER_ID, clerk_user_id=None, email="owner@shop.test"))
    s = new_session()
    try:
        return asyncio.run(ag.grant_approval(grant_id, ctx=ctx, db=s))
    finally:
        s.close()


@contextmanager
def on_a_keys_turn(scopes: Iterable[str], key: str = A_KEY) -> Iterator[None]:
    """The block runs on a server key's turn, as the granted run enters it."""
    from core.security.surface import SERVER_KEY, turn_surface

    with turn_surface(SERVER_KEY, tuple(scopes), key=key):
        yield


__all__ = ["A_KEY", "grant", "grant_it", "grants", "on_a_keys_turn", "quiet", "refused", "run", "scalar", "waits"]
