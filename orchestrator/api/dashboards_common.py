"""What every ``/api/dashboards`` route shares (PRD-300 §5.4, §5.10, US-106).

* ``dashboards_enabled``: the router's first dependency. Every route answers 404 while ``DASHBOARDS_ENABLED`` is
  off, before anything else is read (``api/rooms_common.rooms_enabled``'s pattern).
* ``READS``, ``MANAGER_READS`` and ``WRITES``: the gates of the routes a server key may call too (the owner's decision
  of 15 Dec 2026): a member whose role holds the workspace permission, or a server key holding ``dashboards:read``
  (the reads) or ``dashboards:write`` (what makes, changes and tries).
* ``refuse_server_key``: on the routes that stay a person's (a delete, deciding a version that waits, and the
  telemetry routes beside these): 403 with a sentence, before the workspace permission is asked.
* ``MEMBER`` and ``MANAGE``: the workspace permissions the routes are served with (``require_workspace_permission``).
* ``caller_of``: the caller as the dashboard services take them (``PageCaller``: workspace, ``users.id``, role; for a
  server key, ``makers.MakerCaller``, named as its key).
* ``key_holds``: whether a server key's own row lists a scope, for a route a key reaches with one scope whose
  part needs another (a datasource's outline on ``GET /sources``, which needs ``dashboards:write``).
* ``answered`` and ``committed``: a read's answer, and a change committed once; a ``PageProblem`` is the answer's
  status with its sentence (and its headers, when it carries some), and a change is rolled back then
  (``api/module_pages.py``'s pattern).
* ``committing_work``: for a route that awaits a third party (``async def``): each piece of its database work runs
  off the event loop on the request's session and is committed after it (rolled back when it raises), so no
  transaction is held open across the call.
"""
from __future__ import annotations

import asyncio
import uuid
from typing import Any, Awaitable, Callable, Dict

from fastapi import Depends, HTTPException, Request, status
from sqlalchemy.orm import Session

from config import config
from core.auth.bearer_registry import bearer_token
from core.auth.dependencies import RequestContext
from core.auth.hybrid import get_request_context_hybrid
from core.auth.principal import resolve_user_pk
from core.auth.scopes import DASHBOARDS_READ, DASHBOARDS_WRITE
from core.auth.server_key_gate import SERVER_KEY_PREFIX, is_server_key, require_workspace_permission_or_server_key
from services.dashboards.makers import MAKER_KEY, Maker, maker_caller
from services.module_host.module_pages import PageCaller, PageProblem
from services.module_host.visible import caller_role

MEMBER = "members:read"
MANAGE = "workspace:manage"
NOT_FOUND = "Not found"
SERVER_KEY_REFUSED = "A server key can't do this. A person in the workspace can, on the Dashboards page."
DELETE_OVER_MCP = ("A server key can't delete a dashboard on this route. Ask for it with platform_delete_dashboard, over "
                   "MCP or the command line tool: a person in the workspace approves it first.")
READS = require_workspace_permission_or_server_key(MEMBER, DASHBOARDS_READ)
MANAGER_READS = require_workspace_permission_or_server_key(MANAGE, DASHBOARDS_READ)
WRITES = require_workspace_permission_or_server_key(MANAGE, DASHBOARDS_WRITE)


def dashboards_enabled() -> None:
    """404 while dashboards are switched off."""
    if not config.DASHBOARDS_ENABLED:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=NOT_FOUND)


def refuse_server_key(ctx: RequestContext = Depends(get_request_context_hybrid)) -> RequestContext:
    """403 with a sentence for a request made with a server key, before the workspace permission is asked."""
    if is_server_key(ctx):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=SERVER_KEY_REFUSED)
    return ctx


def refuse_key_credential(sentence: str) -> Callable[[Request], None]:
    """A dependency answering 403 with ``sentence`` to a request that carries a server key, read from the credential
    itself: signing in would answer a key "not signed in" first, and it would not learn where its way is."""

    def refuse(request: Request) -> None:
        if (bearer_token(request) or "").startswith(SERVER_KEY_PREFIX):
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=sentence)

    return refuse


NO_KEY = Depends(refuse_server_key)
NO_KEY_DECIDES = Depends(refuse_key_credential(SERVER_KEY_REFUSED))
NO_KEY_DELETES = Depends(refuse_key_credential(DELETE_OVER_MCP))


def caller_of(db: Session, ctx: RequestContext) -> PageCaller:
    """The caller as the dashboard services take them: workspace, ``users.id`` and workspace role; a server key is
    itself, with no person, answerable through the person who made it."""
    if is_server_key(ctx):
        from modules.tools.execution.key_asks import key_name
        from services.dashboards.answerable import minter_of

        key = str(ctx.user.id)
        return maker_caller(ctx.workspace_id, Maker(MAKER_KEY, key, key_name(db, ctx.workspace_id, key),
                                                    accountable=(minter_of(db, ctx.workspace_id, key),)))
    return PageCaller(workspace_id=ctx.workspace_id, user_id=resolve_user_pk(db, ctx), role=caller_role(db, ctx))


def key_holds(db: Session, ctx: RequestContext, scope: str) -> bool:
    """Whether the server key ``ctx`` was made with lists ``scope`` (its row in the caller's workspace); False for a
    key not found, and for any caller that is not a server key."""
    from core.models.sdk_api_keys import SdkApiKey

    if not is_server_key(ctx) or not ctx.api_key_id:
        return False
    permissions = (
        db.query(SdkApiKey.permissions)
        .filter(SdkApiKey.id == uuid.UUID(str(ctx.api_key_id)), SdkApiKey.workspace_id == ctx.workspace_id)
        .scalar()
    )
    return scope in (permissions or ())


def _http_problem(problem: PageProblem) -> HTTPException:
    """A ``PageProblem`` as the answer: its status, its sentence, and its headers when it carries some (a refused
    refresh's ``Retry-After``)."""
    return HTTPException(status_code=problem.status, detail=problem.message,
                         headers=getattr(problem, "headers", None))


def answered(ask: Callable[[], Dict[str, Any]]) -> Dict[str, Any]:
    """A read's answer; a ``PageProblem`` is its status and sentence."""
    try:
        return ask()
    except PageProblem as problem:
        raise _http_problem(problem) from None


def _committed_call(db: Session, work: Callable[..., Any], *args: Any) -> Any:
    """``work(db, *args)``, then a commit; a rollback, and the error raised again, when it fails."""
    try:
        answer = work(db, *args)
    except Exception:
        db.rollback()
        raise
    db.commit()
    return answer


def committing_work(db: Session) -> Callable[..., Awaitable[Any]]:
    """``await work(fn, *args)``: ``fn(db, *args)`` off the event loop on the request's session, committed after."""

    async def work(fn: Callable[..., Any], *args: Any) -> Any:
        return await asyncio.to_thread(_committed_call, db, fn, *args)

    return work


def committed(db: Session, change: Callable[[], Dict[str, Any]]) -> Dict[str, Any]:
    """A change, committed once; a ``PageProblem`` rolls it back and is its status and sentence."""
    try:
        answer = change()
    except PageProblem as problem:
        db.rollback()
        raise _http_problem(problem) from None
    db.commit()
    return answer


__all__ = [
    "DELETE_OVER_MCP", "MANAGE", "MANAGER_READS", "MEMBER", "NO_KEY", "NO_KEY_DECIDES", "NO_KEY_DELETES", "READS",
    "SERVER_KEY_REFUSED", "WRITES", "answered", "caller_of", "committed", "committing_work",
    "dashboards_enabled", "key_holds", "refuse_key_credential", "refuse_server_key",
]
