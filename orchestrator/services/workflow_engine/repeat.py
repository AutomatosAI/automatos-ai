"""Bounded ``repeat`` loop container (PRD-324 US-103).

Inner attempt records live under ``<repeat_id>@<attempt>:<inner_id>``, separate from
``for_each``'s ``.`` separator so crash/resume, ``again.py`` re-reads, and ``for_each``
inside ``repeat.body`` never collide.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable, Dict, Iterator, List, Mapping, Optional, Tuple

from services.workflow_engine.format import kinds, rules
from services.workflow_engine.format.graph import Graph
from services.workflow_engine.format.spec import Step
from services.workflow_engine.format.values import look_up

if TYPE_CHECKING:
    from services.workflow_engine.moving import Moving

COPY = "."
ATTEMPT = "@"
INNER_SEP = ":"
MIN_ATTEMPTS = 1
MAX_ATTEMPTS = 10
MAX_BODY_STEPS = 15
ON_EXHAUSTED_FAIL = "fail"
ON_EXHAUSTED_CONTINUE = "continue"
ON_EXHAUSTED = (ON_EXHAUSTED_FAIL, ON_EXHAUSTED_CONTINUE)
LOOP_CONTEXT = ("attempt", "max_attempts", "previous_error")
BUILTIN_GIVES: Mapping[str, Any] = {
    "attempts": kinds.NUMBER,
    "succeeded": kinds.YES_NO,
    "last_error": kinds.TEXT,
}

Go = Callable[["Moving", Step], None]


def attempt_key(repeat_id: str, attempt: int, inner_id: str) -> str:
    return f"{repeat_id}{ATTEMPT}{attempt}{INNER_SEP}{inner_id}"


def parse_attempt_key(step_id: str) -> Optional[Tuple[str, int, str]]:
    """Parse ``<repeat_id>@<attempt>:<inner_id>`` (ignoring any trailing ``.copy``)."""
    base = step_id.partition(COPY)[0]
    if ATTEMPT not in base:
        return None
    rep_id, _, rest = base.partition(ATTEMPT)
    att_s, sep, inner_id = rest.partition(INNER_SEP)
    if not sep or not rep_id or not inner_id or not att_s.isdigit():
        return None
    return rep_id, int(att_s), inner_id


def outer_id(step_id: str) -> str:
    """Unwrap both ``for_each`` (``.``) and ``repeat`` (``@``) keys to the outer DAG step ID."""
    base = step_id.partition(COPY)[0]
    parsed = parse_attempt_key(base)
    return parsed[0] if parsed is not None else base


def agent_key(step_id: str) -> str:
    """Key under which ``run.agents`` pins an agent step (inner step ID for ``repeat``)."""
    base = step_id.partition(COPY)[0]
    parsed = parse_attempt_key(base)
    return parsed[2] if parsed is not None else base


def inner_step_def(outer: Step, inner_id: str) -> Optional[Step]:
    for one in outer.get("repeat", {}).get("body", ()):
        if one.get("id") == inner_id:
            return one
    return None


def iter_all_steps(body: Mapping[str, Any]) -> Iterator[Step]:
    """Yield every outer step and every step inside ``repeat.body``."""
    for step in body.get("steps", ()):
        yield step
        if "repeat" in step:
            yield from step["repeat"].get("body", ())


def body_graph(step: Step) -> Graph:
    return Graph({"steps": step["repeat"]["body"]})


def attempt_entries(run: Any, repeat_id: str) -> List[str]:
    from services.workflow_engine import journal

    prefix = f"{repeat_id}{ATTEMPT}"
    return [key for key in journal.steps(run) if key.startswith(prefix)]


def go(moving: Moving, step: Step, run_one: Go) -> None:
    """Advance one bounded ``repeat`` step, resuming cleanly at the next unfinished inner step."""
    from services.workflow_engine import journal

    rep = step["repeat"]
    rep_id = step["id"]
    max_attempts = int(rep["max_attempts"])
    entry = moving.entry(rep_id)
    attempt = int(entry.get("attempt", 0))
    if attempt == 0:
        attempt = 1
        moving.write(
            rep_id,
            state=journal.WORKING,
            began=entry.get("began") or moving.now.isoformat(),
            attempt=1,
            max_attempts=max_attempts,
            previous_error="",
            attempts=[],
        )
    while attempt <= max_attempts:
        outcome = _run_attempt(moving, step, attempt, run_one)
        if outcome is None:
            return
        succeeded, err = outcome
        if succeeded:
            _finish_success(moving, step, attempt)
            return
        _record_attempt(moving, rep_id, attempt, "failed", err)
        if attempt >= max_attempts:
            _finish_exhausted(moving, step, attempt, err)
            return
        attempt += 1
        moving.write(rep_id, attempt=attempt, previous_error=err, why=f"Attempt {attempt} / {max_attempts}")


def _run_attempt(moving: Moving, outer: Step, attempt: int, run_one: Go) -> Optional[Tuple[bool, str]]:
    """Run inner DAG for ``attempt``. Returns None while still waiting/working, else ``(succeeded, error)``."""
    from services.workflow_engine import journal

    rep = outer["repeat"]
    rep_id = outer["id"]
    graph = body_graph(outer)
    for inner_id in graph.order:
        key = attempt_key(rep_id, attempt, inner_id)
        inner = moving.step(key)
        run_one(moving, inner)
        st = moving.state(key)
        if st == journal.FAILED:
            return False, str(moving.entry(key).get("why") or f"{inner['title']} failed")
        if st not in journal.OVER:
            _propagate_wait(moving, rep_id, attempt, int(rep["max_attempts"]), inner, key)
            return None
    if "until" not in rep:
        return True, ""
    facts = moving.facts(attempt_key(rep_id, attempt, graph.order[0]))
    if rules.holds(rep["until"], lambda path: look_up(path, facts)):
        return True, ""
    seen = "; ".join(rules.seen(rep["until"], lambda path: look_up(path, facts)))
    return False, seen or "until condition was not met"


def _propagate_wait(moving: Moving, rep_id: str, attempt: int, max_attempts: int, inner: Step, key: str) -> None:
    from services.workflow_engine import journal

    entry = moving.entry(key)
    label = f"Attempt {attempt} / {max_attempts}"
    if entry.get("state") == journal.WAITING:
        why = f"{label}: {inner['title']} — {entry.get('why') or 'waiting'}"
        moving.waits(rep_id, why, stuck=bool(entry.get("stuck")), since=entry.get("since"))
    else:
        moving.write(rep_id, state=journal.WORKING, why=f"{label}: {inner['title']}", stuck=None, since=None)


def _record_attempt(moving: Moving, rep_id: str, attempt: int, state: str, error: str) -> None:
    history = list(moving.entry(rep_id).get("attempts") or [])
    history = [h for h in history if h.get("attempt") != attempt]
    history.append({"attempt": attempt, "state": state, "error": error})
    moving.write(rep_id, attempts=history)


def _export_values(moving: Moving, outer: Step, attempt: int, *, succeeded: bool) -> Dict[str, Any]:
    exports = outer["repeat"].get("export") or {}
    if not exports:
        return {}
    facts = moving.facts(attempt_key(outer["id"], attempt, outer["repeat"]["body"][0]["id"]))
    out: Dict[str, Any] = {}
    for name, spec in exports.items():
        if succeeded:
            path = spec["from"] if isinstance(spec, Mapping) else spec
            out[name] = look_up(path, facts)
        else:
            out[name] = spec["default"]
    return out


def _finish_success(moving: Moving, outer: Step, attempt: int) -> None:
    _record_attempt(moving, outer["id"], attempt, "done", "")
    gave: Dict[str, Any] = {"attempts": attempt, "succeeded": True, "last_error": ""}
    gave.update(_export_values(moving, outer, attempt, succeeded=True))
    if outer.get("may_fail"):
        gave.update({"failed": False, "error": ""})
    moving.done(outer["id"], gave)


def _finish_exhausted(moving: Moving, outer: Step, attempt: int, err: str) -> None:
    max_attempts = int(outer["repeat"]["max_attempts"])
    on_exhausted = outer["repeat"].get("on_exhausted", ON_EXHAUSTED_FAIL)
    if on_exhausted == ON_EXHAUSTED_CONTINUE or outer.get("may_fail"):
        gave: Dict[str, Any] = {"attempts": attempt, "succeeded": False, "last_error": err}
        gave.update(_export_values(moving, outer, attempt, succeeded=False))
        if outer.get("may_fail"):
            gave.update({"failed": True, "error": err})
        moving.done(outer["id"], gave)
        return
    from services.workflow_engine.moving import StepFailed

    unit = "attempt" if max_attempts == 1 else "attempts"
    raise StepFailed(f"Stopped after {max_attempts} {unit}: {err}")


__all__ = [
    "ATTEMPT",
    "BUILTIN_GIVES",
    "INNER_SEP",
    "LOOP_CONTEXT",
    "MAX_ATTEMPTS",
    "MAX_BODY_STEPS",
    "MIN_ATTEMPTS",
    "ON_EXHAUSTED",
    "ON_EXHAUSTED_CONTINUE",
    "ON_EXHAUSTED_FAIL",
    "agent_key",
    "attempt_entries",
    "attempt_key",
    "body_graph",
    "go",
    "inner_step_def",
    "iter_all_steps",
    "outer_id",
    "parse_attempt_key",
]
