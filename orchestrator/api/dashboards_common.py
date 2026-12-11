"""What every ``/api/dashboards`` route shares (PRD-300 §5.4, §5.10, US-106).

* ``dashboards_enabled``: the router's first dependency. Every route answers 404 while ``DASHBOARDS_ENABLED`` is
  off, before anything else is read (``api/rooms_common.rooms_enabled``'s pattern).
* ``refuse_server_key``: the second, on every route: a dashboard is made and read by a person (403 with a
  sentence), before the workspace permission is asked.
* ``MEMBER`` and ``MANAGE``: the workspace permissions the routes are served with (``require_workspace_permission``).
* ``caller_of``: the caller as the dashboard services take them (``PageCaller``: workspace, ``users.id``, role).
* ``answered`` and ``committed``: a read's answer, and a change committed once; a ``PageProblem`` is the answer's
  status with its sentence (and its headers, when it carries some), and a change is rolled back then
  (``api/module_pages.py``'s pattern).
* ``committing_work``: for a route that awaits a third party (``async def``): each piece of its database work runs
  off the event loop on the request's session and is committed after it (rolled back when it raises), so no
  transaction is held open across the call.
"""
from __future__ import annotations

import asyncio
from typing import Any, Awaitable, Callable, Dict

from fastapi import Depends, HTTPException, status
from sqlalchemy.orm import Session

from config import config
from core.auth.dependencies import RequestContext
from core.auth.hybrid import get_request_context_hybrid
from core.auth.principal import resolve_user_pk
from services.module_host.module_pages import PageCaller, PageProblem
from services.module_host.visible import SERVER_KEY_LANE, caller_role

MEMBER = "members:read"
MANAGE = "workspace:manage"
NOT_FOUND = "Not found"
SERVER_KEY_REFUSED = "A server key can't read or change a dashboard. A person in the workspace can."


def dashboards_enabled() -> None:
    """404 while dashboards are switched off."""
    if not config.DASHBOARDS_ENABLED:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=NOT_FOUND)


def refuse_server_key(ctx: RequestContext = Depends(get_request_context_hybrid)) -> RequestContext:
    """403 with a sentence for a request made with a server key, before the workspace permission is asked."""
    if getattr(ctx, "auth_type", None) == SERVER_KEY_LANE:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=SERVER_KEY_REFUSED)
    return ctx


NO_KEY = Depends(refuse_server_key)


def caller_of(db: Session, ctx: RequestContext) -> PageCaller:
    """The caller as the dashboard services take them: workspace, ``users.id`` and workspace role."""
    return PageCaller(workspace_id=ctx.workspace_id, user_id=resolve_user_pk(db, ctx), role=caller_role(db, ctx))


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
    "MANAGE", "MEMBER", "NO_KEY", "SERVER_KEY_REFUSED", "answered", "caller_of", "committed", "committing_work",
    "dashboards_enabled", "refuse_server_key",
]
