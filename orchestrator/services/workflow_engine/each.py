"""PRD-320 US-401: a step that is done once for each thing in a list, some at a time.

Each copy is a step of its own in the run's record, under ``<step>.<number>``, which no step in a file can be called. It goes
through the same code as any other check or agent step, so it is tried again, paused and recorded like one. The list is read once,
when the step begins. One that fails does not hold up the others: the step says at its end which of them did."""
from __future__ import annotations

from typing import Any, Callable, Dict, List

from services.workflow_engine import journal, words
from services.workflow_engine.format.spec import AT_ONCE, MAX_ITEMS, Step
from services.workflow_engine.format.values import in_text
from services.workflow_engine.moving import Moving, StepFailed

Go = Callable[[Moving, Step], None]
SHOWN = 10  # of those that failed, in a sentence


def go(moving: Moving, step: Step, how: Go) -> None:
    """``how`` does the work of one copy."""
    if "items" not in moving.entry(step["id"]):
        _begin(moving, step)
    copies = moving.copies(step["id"])
    under_way = sum(moving.state(one) in (journal.WAITING, journal.WORKING) for one in copies)
    for one in copies:
        state = moving.state(one)
        if state in journal.OVER or state is None and under_way >= step.get("at_once", AT_ONCE):
            continue
        under_way += state is None
        copy = moving.step(one)
        try:
            how(moving, copy)
        except StepFailed as problem:
            moving.fails(one, str(problem))
        under_way -= moving.state(one) in journal.OVER
    if all(moving.state(one) in journal.OVER for one in copies):
        _end(moving, step, copies)
    else:
        _say_how_far(moving, step, copies)


def _begin(moving: Moving, step: Step) -> None:
    items = moving.filled(step["for_each"], step["id"])
    if len(items) > MAX_ITEMS:
        raise StepFailed(f"There are {len(items)} to go through, and one step takes at most {MAX_ITEMS}")
    moving.write(step["id"], state=journal.WORKING, began=moving.now.isoformat(), items=items)


def _say_how_far(moving: Moving, step: Step, copies: List[str]) -> None:
    """A copy that waits, to be asked again or for its agent, makes the whole step one that waits."""
    entries = [moving.entry(one) for one in copies]
    said = f"{sum(entry.get('state') in journal.OVER for entry in entries)} of {len(copies)} finished"
    waits = [entry for entry in entries if entry.get("state") == journal.WAITING]
    if waits:
        moving.waits(step["id"], f"{said}. {waits[0]['why']}", since=min(entry["since"] for entry in waits), stuck=any(entry.get("stuck") for entry in waits))
    else:
        moving.write(step["id"], state=journal.WORKING, why=said, since=None, stuck=None)


def _end(moving: Moving, step: Step, copies: List[str]) -> None:
    items = moving.entry(step["id"])["items"]
    wrong = [number for number, one in enumerate(copies) if moving.state(one) != journal.DONE]
    answers: List[Dict[str, Any]] = [{"item": items[number], **moving.entry(one)["gave"]}
                                     for number, one in enumerate(copies) if number not in wrong]
    why = _which(moving, copies, items, wrong) if wrong else ""
    if wrong and not step.get("may_fail"):
        moving.fails(step["id"], why)
        return
    moving.done(step["id"], together(answers, len(wrong), why))


def together(answers: List[Dict[str, Any]], wrong: int = 0, why: str = "") -> Dict[str, Any]:
    """What the step gives."""
    return {"answers": answers, "done": len(answers), "not-done": wrong, "failed": bool(wrong), "error": why}


def _which(moving: Moving, copies: List[str], items: List[Any], wrong: List[int]) -> str:
    said = [f"{in_text(items[number])} ({moving.entry(copies[number]).get('why')})" for number in wrong[:SHOWN]]
    more = [f"{len(wrong) - SHOWN} more"] if len(wrong) > SHOWN else []
    return f"{len(wrong)} of {len(items)} failed: {words.listed([*said, *more])}"
