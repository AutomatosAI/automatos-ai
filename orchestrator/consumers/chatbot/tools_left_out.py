"""A chat reply written without its tools says so, with both numbers (PRD-285 §5.5, B10).

On a window under 128,000 the context guard leaves the tools out when they do not fit beside the
conversation, and keeps the outcome on ``ContextGuard.last_fit`` (``core.llm.request_fit``). A chat
turn carries on without them, and its reply ends with ``request_fit.tools_left_out_notice``: how many
tokens the tool definitions take and how many the model reads. The line goes through the answer's
additions (``StreamingChatService._answer_additions``), so it is streamed as reply text, saved with
the reply and shown by the web app and the phone app as they show any reply, with no client change.

The turn's records live in a ContextVar that the turn's guard starts (:func:`starts_the_turns_fit`)
and the reply's additions read. Each guarded call adds its record (:func:`note_the_fit`). The list is
the turn's own: the recovery guard inside the tool loop, which runs in a task of its own (a copy of
the turn's context), adds to the same list.

A request that does not fit even without its tools stops the turn before any model call: the
guard's ``RequestDoesNotFit`` becomes a ``TurnFailed`` carrying its sentence as it is, so the turn's
error frame and saved note say exactly that.
"""
from __future__ import annotations

import contextvars
import functools
from typing import Any, Awaitable, Callable, List, Optional, Tuple

from consumers.chatbot.turn_errors import CODE_TURN_FAILED, TurnError, TurnFailed
from core.llm.request_fit import FitRecord, RequestDoesNotFit, tools_left_out_notice

# The fit records of this turn's guarded calls (None: no turn, or a turn whose guard has not run).
_TURN_FITS: contextvars.ContextVar[Optional[List[FitRecord]]] = contextvars.ContextVar(
    "prd285_turn_fits", default=None)

Additions = Callable[..., List[str]]
GuardContext = Callable[..., Awaitable[Any]]


def note_the_fit(record: Optional[FitRecord]) -> None:
    """Add a guarded call's record to this turn's (a no-op outside a turn, or with no record)."""
    fits = _TURN_FITS.get()
    if fits is not None and record is not None:
        fits.append(record)


async def guard_the_retry(messages: List[Any], tools: Any, agent_runtime: Any, *, workspace_id: Any,
                          db: Any) -> Tuple[List[Any], bool, Any]:
    """The guard of a tool-loop call that failed, before its one retry: sized as the turn's first call
    is (its model, its server, the turn's session), its record noted for the reply.

    It used to pass the tools where the model's name goes and no session, so every retry was sized
    as an unknown model (the 128K default) whatever the model read."""
    from core.context_guard import ContextGuard

    guard = ContextGuard()
    llm_manager = agent_runtime.llm_manager
    guarded = await guard.check_and_compact(
        messages=messages, model_name=getattr(getattr(llm_manager, "config", None), "model", None) or "",
        llm_manager=llm_manager, workspace_id=str(workspace_id) if workspace_id else None,
        agent_id=getattr(agent_runtime, "agent_id", None), db_session=db, tools=tools,
    )
    note_the_fit(guard.last_fit)
    return guarded


def tools_left_out_this_turn() -> Optional[FitRecord]:
    """The first record of this turn whose tools were left out; None when none were."""
    return next((record for record in (_TURN_FITS.get() or []) if record.tools_left_out), None)


def starts_the_turns_fit(guard_context: GuardContext) -> GuardContext:
    """Wrap ``StreamingChatService._guard_context``: a new list of records for the turn, and a request
    that cannot fit told by its own sentence (never wrapped in "could not finish this reply")."""

    @functools.wraps(guard_context)
    async def wrapped(*args: Any, **kwargs: Any) -> Any:
        _TURN_FITS.set([])
        try:
            return await guard_context(*args, **kwargs)
        except RequestDoesNotFit as refused:
            raise TurnFailed(TurnError(CODE_TURN_FAILED, str(refused))) from refused

    return wrapped


def says_the_tools_left_out(answer_additions: Additions) -> Additions:
    """Wrap ``_answer_additions``: a reply written without its tools ends with the notice."""

    @functools.wraps(answer_additions)
    def wrapped(f187_verdict: Any, final_round: Any) -> List[str]:
        additions = answer_additions(f187_verdict, final_round)
        record = tools_left_out_this_turn()
        return [*additions, f"\n\n{tools_left_out_notice(record)}"] if record else additions

    return wrapped


__all__ = ["guard_the_retry", "note_the_fit", "says_the_tools_left_out", "starts_the_turns_fit",
           "tools_left_out_this_turn"]
