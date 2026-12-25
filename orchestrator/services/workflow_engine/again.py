"""Just before a change, what the run read earlier is read again where the way to the change turned on it (US-305): the time that a
window opens and closes, and each answer that a rule looked at.

What a rule decided stays decided. When it would decide otherwise now, the change is not made and the step says so, because the
approvals on the way were asked for the other case. What a rule looked at before a change that this run has already made is left
alone, because that change may be what moved it. A window is always read again."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, Iterator, List, Mapping, Optional, Set

from services.workflow_engine import journal, reads, words
from services.workflow_engine.format import kinds, rules
from services.workflow_engine.format.meaning import references
from services.workflow_engine.format.spec import Step
from services.workflow_engine.format.values import fill, look_up
from services.workflow_engine.moving import Moving

KEY = "again"


@dataclass(frozen=True)
class Now:
    """How things stand. ``late`` ends the step. ``wait`` holds it up, until ``opens`` if that is known."""

    late: Optional[str] = None
    wait: Optional[str] = None
    opens: Optional[datetime] = None


def look(moving: Moving, step: Step, windows: List[str], seconds: float) -> Now:
    """How things stand for this change, by readings that are no older than this. ``windows``: the waits that it rests on."""
    found = {one: reads.fresh(moving, _source(moving, one), seconds) for one in _sources(moving, step, windows)}
    failed = [f"{_title(moving, one)} could not be read again. {it.error}" for one, it in found.items()
              if it is not None and not it.answered and not it.says_nothing]
    if failed:
        return Now(late=failed[0])
    unread = [one for one, it in found.items() if it is None or it.says_nothing]
    if unread:
        why = words.listed([_title(moving, one) for one in unread])
        broken = [it.error for it in found.values() if it is not None and it.says_nothing]
        return Now(wait=f"Reading {why} again" + (f". {broken[0]}" if broken else ""))
    return _judge(moving, step, windows, {one: it.gave for one, it in found.items() if it})


def by_the_last(moving: Moving, step: Step, windows: List[str]) -> Now:
    """The same by whatever was answered last, with nothing asked and nothing waited for."""
    found = {one: reads.last(moving, one, KEY) for one in _sources(moving, step, windows)}
    return _judge(moving, step, windows, {one: it.gave for one, it in found.items() if it and it.answered})


def kept(moving: Moving, step: Step, windows: List[str]) -> Iterator[Mapping[str, Any]]:
    """What was read again, for the record of a change that is made on it."""
    for one in _sources(moving, step, windows):
        reading = reads.last(moving, one, KEY)
        if reading is not None and reading.answered:
            yield {"read": one, "check": moving.step(one)["check"], "gave": dict(reading.gave), "at": reading.at.isoformat()}


# --- what to read ------------------------------------------------------------------------------------------------------------

def _sources(moving: Moving, step: Step, windows: List[str]) -> List[str]:
    """The checks that can be asked again and whose answer a window behind the change, or a rule on the way to it, uses."""
    graph = moving.graph
    before = graph.before(step["id"])
    ruled = {rule["fact"].split(".")[0] for one in (*before, step["id"]) if "when" in moving.step(one) and "rule" in moving.entry(one)
             for _, rule in rules.comparisons(moving.step(one)["when"])}
    wanted = {name.split(".")[0] for one in windows for _, name in references(moving.step(one)["wait"])} | (
        ruled - _seen_before_a_change(moving, before))
    return [one for one in graph.order if one in wanted and one in graph.steps and _can_be_asked(moving, moving.step(one))]


def _seen_before_a_change(moving: Moving, before: Set[str]) -> Set[str]:
    made = [one for one in before if moving.changes(moving.step(one)) and moving.state(one) == journal.DONE]
    return {other for one in made for other in moving.graph.before(one)}


def _can_be_asked(moving: Moving, step: Step) -> bool:
    if "check" not in step or step.get("may_fail"):
        return False
    check = moving.checks[step["check"]]
    return check.looks or check.gone


def _source(moving: Moving, one: str) -> reads.Source:
    step = moving.step(one)
    return reads.Source(one, KEY, moving.checks[step["check"]], moving.filled(step.get("with", {})))


# --- what it says ----------------------------------------------------------------------------------------------------------------

def _judge(moving: Moving, step: Step, windows: List[str], gave: Mapping[str, Mapping[str, Any]]) -> Now:
    before, known = moving.graph.before(step["id"]), moving.facts()
    for one in windows:
        now = _window(moving, one, {**known, **gave})
        if now is not None:
            return now
    seen = _seen_before_a_change(moving, before)
    facts: Dict[str, Any] = {**known, **{one: value for one, value in gave.items() if one not in seen}}
    for one in (*[other for other in moving.graph.order if other in before], step["id"]):
        changed = _another_way(moving, one, facts)
        if changed is not None:
            return Now(late=changed)
    return Now()


def _window(moving: Moving, one: str, facts: Mapping[str, Any]) -> Optional[Now]:
    wait, title = moving.step(one)["wait"], _title(moving, one)
    if "no_later_than" in wait:
        last = kinds.as_time(fill(wait["no_later_than"], facts))
        if moving.now > last:
            return Now(late=f"It is too late. {title} ended at {words.moment(last)}")
        moving.looks.append(last)  # what waits to be signed is taken back when it closes, and not at the next look after that
    if "until" in wait:
        opens = kinds.as_time(fill(wait["until"], facts))
        if moving.now < opens:
            return Now(wait=f"{title} was moved. Waiting until {words.moment(opens)}", opens=opens)
    return None


def _another_way(moving: Moving, one: str, facts: Mapping[str, Any]) -> Optional[str]:
    entry, step = moving.entry(one), moving.step(one)
    if "when" not in step or "rule" not in entry:
        return None
    if rules.holds(step["when"], lambda path: look_up(path, facts)) == (entry.get("state") != journal.OFF):
        return None
    now = "; ".join(rules.seen(step["when"], lambda path: look_up(path, facts)))
    return f"Things changed since {_title(moving, one)} was decided. Then {'; '.join(entry['rule'])}. Now {now}. Start a new run"


def _title(moving: Moving, one: str) -> str:
    return moving.step(one)["title"]
