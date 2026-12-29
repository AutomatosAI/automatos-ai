"""Just before a change, what the run read earlier is read again where the way to the change turned on it (US-305): the time that a
window opens and closes, and each answer that a rule looked at.

What a rule decided stays decided. When it would decide otherwise now, the change is not made and the step says so, because the
approvals on the way were asked for the other case. What a rule looked at before a change that this run has already made is left
alone, because that change may be what moved it. A window is always read again."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, Iterator, List, Mapping, Optional, Set

from services.workflow_engine import each, journal, reads, repeat, words
from services.workflow_engine.calls import ANSWERED, FAILED, NO_ANSWER
from services.workflow_engine.format import kinds, rules
from services.workflow_engine.format.meaning import references
from services.workflow_engine.format.spec import Step
from services.workflow_engine.format.values import fill, in_text, look_up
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
    found = {one: _fresh(moving, one, seconds) for one in _sources(moving, step, windows)}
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
    found = {one: _last(moving, one) for one in _sources(moving, step, windows)}
    return _judge(moving, step, windows, {one: it.gave for one, it in found.items() if it and it.answered})


def kept(moving: Moving, step: Step, windows: List[str]) -> Iterator[Mapping[str, Any]]:
    """What was read again, for the record of a change that is made on it."""
    for one in _sources(moving, step, windows):
        reading = _last(moving, one)
        if reading is not None and reading.answered:
            yield {"read": one, "check": moving.step(one)["check"], "gave": dict(reading.gave), "at": reading.at.isoformat()}


# --- what to read ------------------------------------------------------------------------------------------------------------

def _inner_ruled_steps(moving: Moving, step: Step) -> List[str]:
    """Attempt keys of ``step`` and its preceding inner steps in ``repeat.body`` that have ``when`` rules."""
    parsed = repeat.parse_attempt_key(step["id"])
    if parsed is None:
        return []
    rep_id, attempt, inner_id = parsed
    ig = repeat.body_graph(moving.graph.steps[rep_id])
    keys = [repeat.attempt_key(rep_id, attempt, other) for other in ig.order if other in ig.before(inner_id) or other == inner_id]
    return [key for key in keys if "when" in moving.step(key) and "rule" in moving.entry(key)]


def _sources(moving: Moving, step: Step, windows: List[str]) -> List[str]:
    """The checks that can be asked again and whose answer a window behind the change, or a rule on the way to it, uses."""
    graph = moving.graph
    outer = repeat.outer_id(step["id"])
    before = graph.before(outer)
    ruled_steps = [*(one for one in (*before, outer) if "when" in moving.step(one) and "rule" in moving.entry(one)),
                   *_inner_ruled_steps(moving, step)]
    ruled = {rule["fact"].split(".")[0] for one in ruled_steps for _, rule in rules.comparisons(moving.step(one)["when"])}
    wanted = {name.split(".")[0] for one in windows for _, name in references(moving.step(one)["wait"])} | (
        ruled - _seen_before_a_change(moving, before))
    return [one for one in graph.order if one in wanted and one in graph.steps and _can_be_asked(moving, moving.step(one))]


def _seen_before_a_change(moving: Moving, before: Set[str]) -> Set[str]:
    made = [one for one in before if moving.changes(moving.step(one)) and moving.state(one) == journal.DONE]
    return {other for one in made for other in moving.graph.before(one)}


def _can_be_asked(moving: Moving, step: Step) -> bool:
    if "check" not in step or step.get("may_fail") or ("for_each" in step and "items" not in moving.entry(step["id"])):
        return False
    check = moving.checks[step["check"]]
    return check.looks or check.gone


def _source(moving: Moving, one: str) -> reads.Source:
    step = moving.step(one)
    return reads.Source(one, KEY, moving.checks[step["check"]], moving.filled(step.get("with", {}), one))


# --- a check that was made once for each thing in a list is read again for each of them --------------------------------------

def _fresh(moving: Moving, one: str, seconds: float) -> Optional[reads.Reading]:
    if "for_each" not in moving.step(one):
        return reads.fresh(moving, _source(moving, one), seconds)
    found = reads.fresh_list(moving, [_source(moving, copy) for copy in moving.copies(one)], seconds)
    return None if found is None else _together(moving, one, found)


def _last(moving: Moving, one: str) -> Optional[reads.Reading]:
    if "for_each" not in moving.step(one):
        return reads.last(moving, one, KEY)
    found = [reads.last(moving, copy, KEY) for copy in moving.copies(one)]
    return _together(moving, one, [it for it in found if it is not None]) if all(found) else None


def _together(moving: Moving, one: str, found: List[reads.Reading]) -> reads.Reading:
    """One reading for the whole list. A refusal of one of them is a refusal, and one that gave no answer leaves nothing known."""
    items = moving.entry(one)["items"]
    wrong = [f"{in_text(item)}: {it.error}" for item, it in zip(items, found) if not it.answered and not it.says_nothing]
    silent = [f"{in_text(item)}: {it.error}" for item, it in zip(items, found) if it.says_nothing]
    how = FAILED if wrong else NO_ANSWER if silent else ANSWERED
    gave = each.together([{"item": item, **it.gave} for item, it in zip(items, found)])
    return reads.Reading(min((it.at for it in found), default=moving.now), how, gave, (wrong or silent or [""])[0], max((it.back for it in found), default=moving.now))


# --- what it says ----------------------------------------------------------------------------------------------------------------

def _judge(moving: Moving, step: Step, windows: List[str], gave: Mapping[str, Mapping[str, Any]]) -> Now:
    outer = repeat.outer_id(step["id"])
    before, known = moving.graph.before(outer), moving.facts(step["id"])
    for one in windows:
        now = _window(moving, one, {**known, **gave})
        if now is not None:
            return now
    seen = _seen_before_a_change(moving, before)
    facts: Dict[str, Any] = {**known, **{one: value for one, value in gave.items() if one not in seen}}
    to_check = [*[other for other in moving.graph.order if other in before], outer, *_inner_ruled_steps(moving, step)]
    for one in to_check:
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
