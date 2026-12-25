"""The steps a mission runs side by side, each on a database session of its own.

The coordinator prepares the steps one after another on its own session and then runs their agents at the same time.
A database session belongs to one piece of work at a time: with one session shared by all of them, one step's
rollback undid what another step had written, and two steps using it at once broke each other. So an agent gets a
session of its own, which its tools write through: saved after each tool call, so that no step holds a row another
one waits for while its model thinks, and closed when the agent's run ends.

The coordinator's own session is left alone until every step is back, so no transaction stays open meanwhile.
"""
from __future__ import annotations

import asyncio
import functools
import logging
from types import SimpleNamespace
from typing import Any, Awaitable, Callable, Dict, Optional

from sqlalchemy.orm import Session

logger = logging.getLogger(__name__)

STEP_FACTS = ("id", "run_id", "title", "task_type")


async def with_own_session(prepare: Callable[[Session], Awaitable[Dict[str, Any]]]) -> Dict[str, Any]:
    """``await prepare(session)`` on a new session: ``{"session": ..., **what it gave}``. The session is closed here
    when that fails, and left without an open transaction when it works, for a model call can take minutes."""
    from core.database.database import SessionLocal, end_open_transaction

    session = await asyncio.to_thread(SessionLocal)
    try:
        prepared = await prepare(session)
        await asyncio.to_thread(end_open_transaction, session)
    except BaseException:
        await asyncio.to_thread(session.close)
        raise
    return {"session": session, **prepared}


def saves_after_each_tool(runtime: Any, session: Session) -> None:
    """Make an activated agent's tool executor commit ``session`` after every call. A call whose work cannot be saved
    fails, so the agent is not told it was done. ``runtime`` is None for an agent that could not be activated."""
    tool_executor = getattr(runtime, "tool_executor", None)
    if tool_executor is None:
        return
    call = tool_executor.execute_tool

    @functools.wraps(call)
    async def wrapped(*args: Any, **kwargs: Any) -> Any:
        answer = await call(*args, **kwargs)
        try:
            await asyncio.to_thread(session.commit)
        except Exception:
            await asyncio.to_thread(session.rollback)
            raise
        return answer

    tool_executor.execute_tool = wrapped


async def on_its_session(work: Awaitable[Any], session: Optional[Session]) -> Any:
    """``work``'s result. What its tools wrote on ``session`` is saved, and the session closed, however it ends."""
    try:
        return await work
    finally:
        if session is not None:
            await asyncio.to_thread(save_and_close, session)


def save_and_close(session: Session) -> None:
    try:
        session.commit()
    except Exception:  # noqa: BLE001 -- logged; the step's own result is still recorded
        logger.exception("What a mission step's tools wrote last could not be saved")
        session.rollback()
    finally:
        session.close()


def without_the_row(prepared: Dict[str, Any]) -> Dict[str, Any]:
    """A prepared step whose ``task`` is a plain copy of what its run reads. Reading the row itself while the steps
    run would go back to the coordinator's session, from several steps at once."""
    task = prepared["task"]
    facts = {name: getattr(task, name, None) for name in STEP_FACTS}
    raw_ctx = getattr(task, "input_context", None)
    if isinstance(raw_ctx, dict):
        facts["input_context"] = dict(raw_ctx)
    return {**prepared, "task": SimpleNamespace(**facts)}


def as_a_result(task_id: Any, outcome: Any) -> Dict[str, Any]:
    """A step's result: what its run gave, or the error that ended it."""
    if not isinstance(outcome, BaseException):
        return outcome
    logger.error("Task %s agent I/O failed: %s", task_id, outcome, exc_info=outcome)
    return {"status": "error", "error": str(outcome) or type(outcome).__name__,
            "error_code": getattr(outcome, "error_code", None)}


__all__ = ["as_a_result", "on_its_session", "save_and_close", "saves_after_each_tool", "with_own_session",
           "without_the_row"]
