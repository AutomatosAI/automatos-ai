"""PRD-313 US-106: the audit row of a route whose work is not in our own database.

An email that was sent, a command run in the workspace's files, a card changed at the payment provider: no
row of ours changes with them, so there is nothing for ``audit_capture`` to see. The route says what it does:

    @router.post("/{email_id}/reply")
    @records("email:replied", "email", id="email_id")
    async def reply_to_email(email_id: str, ...): ...

The row is written once the route has answered, in a transaction of its own, by whoever the request is
(``audit_actor``). A refused call leaves none. ``attempts=True`` is for work that may have happened although
the answer is a failure: a command that ended badly has still run, so it leaves a row that says ``failed``. An erasure that waits for
a legal hold leaves one that says ``held``.

``id``, ``name`` and ``details`` name what the route was called with (``"body.plan"`` is the body's plan).
Name only what may be read in a log for years: never a text somebody wrote, an address or a secret.
"""
from __future__ import annotations

import asyncio
import functools
import inspect
import logging
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, TypeVar

from fastapi import HTTPException
from sqlalchemy.engine import Connection

from core.workspaces.audit import AuditService
from core.workspaces.audit_actor import request_workspace

logger = logging.getLogger(__name__)
Route = TypeVar("Route", bound=Callable[..., Any])
FAILED, HELD = "failed", "held"


def records(
    action: str, kind: str, *, id: Optional[str] = None, name: Optional[str] = None,
    details: Sequence[str] = (), attempts: bool = False, workspace: str = "ctx.workspace_id",
) -> Callable[[Route], Route]:
    """Put it under the route's own decorator. ``kind`` is the kind of thing the row is about, and ``workspace``
    where the route was told whose log it is, when that is not the caller's own."""

    def fields(called_with: Mapping[str, Any], outcome: Optional[str]) -> Dict[str, Any]:
        said = {path.rpartition(".")[2]: _at(called_with, path) for path in details}
        return {
            "resource_type": kind, "resource_id": _at(called_with, id), "resource_name": _at(called_with, name),
            "details": {**{k: v for k, v in said.items() if v is not None}, **({"outcome": outcome} if outcome else {})},
        }

    def wrap(route: Route) -> Route:
        told = inspect.signature(route).bind_partial

        def row(called_with: Mapping[str, Any], outcome: Optional[str]) -> Optional[Callable[[], None]]:
            if outcome == FAILED and not attempts:
                return None
            whose = _at(called_with, workspace) or request_workspace()
            return functools.partial(_write, called_with.get("db"), whose, action, fields(called_with, outcome))

        @functools.wraps(route)
        def recorded(*args: Any, **kwargs: Any) -> Any:
            called_with = told(*args, **kwargs).arguments
            try:
                answer = route(*args, **kwargs)
            except Exception as error:
                _now(row(called_with, FAILED) if _may_have_happened(error) else None)
                raise
            _now(row(called_with, _outcome(answer)))
            return answer

        @functools.wraps(route)
        async def recorded_async(*args: Any, **kwargs: Any) -> Any:
            called_with = told(*args, **kwargs).arguments
            db = called_with.get("db")
            try:
                answer = await route(*args, **kwargs)
            except Exception as error:
                await _off_the_loop(db, row(called_with, FAILED) if _may_have_happened(error) else None)
                raise
            await _off_the_loop(db, row(called_with, _outcome(answer)))
            return answer

        chosen: Any = recorded_async if inspect.iscoroutinefunction(route) else recorded
        chosen.records = action  # what tests/test_prd313_w1_coverage.py reads
        return chosen

    return wrap


def _at(called_with: Mapping[str, Any], path: Optional[str]) -> Any:
    """``body.plan`` out of what the route was called with; None when it is not there."""
    first, *rest = path.split(".") if path else [""]
    value = called_with.get(first)
    for part in rest:
        value = value.get(part) if isinstance(value, Mapping) else getattr(value, part, None)
    return value


def _outcome(answer: Any) -> Optional[str]:
    """None when it did what was asked. Several routes answer 200 with ``success: false``."""
    if isinstance(answer, Mapping) and answer.get("held") is True:
        return HELD
    said = answer.get("success") if isinstance(answer, Mapping) else getattr(answer, "success", None)
    return None if said is not False and getattr(answer, "status_code", 200) < 400 else FAILED


def _may_have_happened(error: Exception) -> bool:
    """A 4xx refused the call before it did anything."""
    return not (isinstance(error, HTTPException) and error.status_code < 500)


def _write(db: Any, workspace_id: Any, action: str, fields: Mapping[str, Any]) -> None:
    """Never raises: the work is done and its answer is on its way. ``AuditService.log`` counts a lost row."""
    from core.database.database import SessionLocal

    try:
        if db is not None:
            AuditService(db).log(workspace_id, None, action, **fields)
            return
        with SessionLocal() as own:
            AuditService(own).log(workspace_id, None, action, **fields)
    except Exception:
        logger.exception("[audit] %s was not recorded", action)


def _now(row: Optional[Callable[[], None]]) -> None:
    if row is not None:
        row()


async def _off_the_loop(db: Any, row: Optional[Callable[[], None]]) -> None:
    """On a thread, unless the session is on one connection that the thread would share."""
    if row is None:
        return
    if isinstance(getattr(db, "bind", None), Connection):
        row()
    else:
        await asyncio.to_thread(row)


__all__ = ["records"]
