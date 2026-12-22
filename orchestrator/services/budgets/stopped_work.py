"""Does work a spending limit stopped part-way come back by itself, or does a person decide? (PRD-307 §10.3, item 8)

Stopped work starts again from its beginning. It comes back by itself only when that repeats nothing. A person
decides when:

* the stopped run made a call that changed something, by the rule Playbooks already use
  (``services.playbook_owner_ask.changes_something``), or one whose outcome is not known;
* what it called was not recorded, so nobody can tell;
* a limit has stopped the same work before: it costs more than the limit leaves, and would be started and stopped
  again in every period.

``noting_calls`` surrounds an agent's run and ``noted`` wraps its tool calls, so the run's answer can carry them.
"""
from __future__ import annotations

import functools
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Awaitable, Callable, Dict, Iterator, List, Mapping, Optional, Sequence

CALLS_KEY = "calls_made"
# On the ticket (runtime_ref), the step (output_metadata) or the run (execution_metadata): how often a limit stopped it.
LIMIT_STOPS_KEY = "limit_stops"
STOPS_BEFORE_A_PERSON_DECIDES = 2
CALLS_NAMED = 10
RUN_AGAIN = "Run it again"

CANNOT_TELL = "What it had already done was not recorded, so running it again may repeat work."
ALREADY_DID = "It had already made these changes, and running it again makes them again: {calls}."
STOPPED_BEFORE = "A spending limit has stopped it before, so it may need more than the limit leaves for it."

# A call whose tool raised: it may or may not have done its work.
OUTCOME_UNKNOWN = "outcome_unknown"
# Tools that run the action they are given; the memory tool's own commands read or write.
_RUNS_AN_ACTION = frozenset({"platform_execute", "composio_execute"})
_MEMORY = "memory"

_calls: ContextVar[Optional[List[Dict[str, Any]]]] = ContextVar("budget_calls_made", default=None)


@contextmanager
def noting_calls() -> Iterator[List[Dict[str, Any]]]:
    """The tool calls of one agent run. A run inside another adds its calls to that one's when it ends."""
    outer, calls = _calls.get(), []
    token = _calls.set(calls)
    try:
        yield calls
    finally:
        _calls.reset(token)
        if outer is not None:
            outer.extend(calls)


def noted(call: Callable[..., Awaitable[Any]]) -> Callable[..., Awaitable[Any]]:
    """Wrap an agent's tool callback: each call it makes is on the run's list, with whether it worked."""
    @functools.wraps(call)
    async def wrapped(name: str, args: Any, *rest: Any) -> Any:
        result: Any = None
        try:
            result = await call(name, args, *rest)
            return result
        finally:
            calls = _calls.get()
            if calls is not None:
                calls.append({"action": _action(name, args), "success": _worked(result)})
    return wrapped


def _action(name: str, args: Any) -> str:
    given = args if isinstance(args, Mapping) else {}
    if name in _RUNS_AN_ACTION:
        return str(given.get("action") or name)
    if name == _MEMORY:
        return f"{_MEMORY}_{given.get('command') or 'call'}"
    return name


def _worked(result: Any) -> Optional[bool]:
    """True or False as the call answered; None when that is not known."""
    if not isinstance(result, Mapping) or result.get(OUTCOME_UNKNOWN):
        return None
    success = result.get("success")
    return success if isinstance(success, bool) else None


def why_a_person_decides(calls: Any, stops_before: int) -> Optional[str]:
    """What to tell the person who decides whether the stopped work runs again; None when it comes back by itself."""
    if not isinstance(calls, Sequence) or isinstance(calls, str):
        return CANNOT_TELL
    changed = _changes(calls)
    if changed:
        return ALREADY_DID.format(calls="; ".join(changed))
    return STOPPED_BEFORE if stopped_too_often(stops_before) else None


def stopped_too_often(stops_before: int) -> bool:
    """Whether this stop, after ``stops_before`` others of the same work, is one a person must see."""
    return stops_before + 1 >= STOPS_BEFORE_A_PERSON_DECIDES


def _changes(calls: Sequence[Any]) -> List[str]:
    from services.playbook_owner_ask import changes_something

    names = [str(call.get("action") or "") for call in calls
             if isinstance(call, Mapping) and call.get("success") is not False]
    return list(dict.fromkeys(name for name in names if changes_something(name)))[:CALLS_NAMED]


def stops_of(record: Any) -> int:
    """How often a limit has stopped the work whose record (a JSON column) this is."""
    stops = record.get(LIMIT_STOPS_KEY) if isinstance(record, Mapping) else None
    return stops if isinstance(stops, int) else 0


def one_more_stop(record: Any) -> Dict[str, Any]:
    """The record with this stop counted (rebuilt)."""
    return {**(record or {}), LIMIT_STOPS_KEY: stops_of(record) + 1}
