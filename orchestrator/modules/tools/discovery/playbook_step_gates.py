"""PRD-298 US-112: Auto's step tools set, show and keep a step's review gate.

``platform_add_playbook_step`` and ``platform_update_playbook_step`` take
``review_gate`` (``{"send_back_to": <order>, "max_loops": <1-5>}``; ``null`` on
update removes it), checked by the same rules as a save through the API
(``core.playbook_review_gate.review_gate_problem``). A step added or deleted
moves the steps after it, so each gate is re-pointed at the step it named; a
step a gate sends work back to is not deleted until that gate changes.
``platform_get_playbook`` shows each step's order (what ``send_back_to`` names)
and its gate.

``order`` on ``platform_update_playbook_step`` moves the step to a new 0-based
place in the order the steps run (``steps_with_moved``, through
``steps_with_edit``); the steps after it are renumbered as an add or delete
renumbers them, and every gate follows its step.

The handlers in ``handlers_playbooks`` call these; each returns new lists and
dicts and never edits the stored steps in place.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

from core.playbook_review_gate import (  # the run's own order rules, so a move matches a run
    REVIEW_GATE_KEY,
    SEND_BACK_TO,
    _run_sequence,
    _target_place,
    gates_following_their_steps,
    gates_sending_back_to,
    review_gate_problem,
    run_orders,
)

logger = logging.getLogger(__name__)

Steps = List[Any]

ORDER_IS_A_PLACE = ("order is the step's new 0-based place in the order the steps run (0 puts it first): "
                    "a whole number from 0. Nothing changed.")
RUN_ORDER_UNKNOWN = ("The steps could not be put in the order a run takes them (every step must be an object, and "
                     "every order a whole number), so the step was not moved. Nothing changed.")
ORDER_NOT_A_PLACE = ("order is the new step's 0-based place in the step list: a whole number from 0 (first) to "
                     "{end} (last). No step was added.")
NEW_GATE_NAMES_NO_STEP = ("review_gate: send_back_to {target} names no step that runs before the new step, by the "
                          "orders platform_get_playbook shows. No step was added.")


def _writes_orders(steps: Steps) -> bool:
    """Whether an add or delete writes every step's ``order`` as its place: when a
    stored step carries one (saved from Studio or the API) and the stored list is
    already in run order. A step Auto adds has no order, and a run sorts a missing
    order as 0, so it would otherwise run first. A Playbook Auto built (no orders)
    and a list the run reorders keep their orders as they are."""
    if not all(isinstance(step, dict) for step in steps) or not any("order" in step for step in steps):
        return False
    try:
        return sorted(range(len(steps)), key=lambda i: steps[i].get("order", 0)) == list(range(len(steps)))
    except TypeError:
        return False


def _numbered(steps: Steps, with_orders: bool = False) -> Steps:
    """``steps`` with each step's ``step_number`` (and, ``with_orders``, its
    ``order``) its place from 1 (new dicts)."""
    return [{**step, "step_number": n + 1, **({"order": n + 1} if with_orders else {})}
            if isinstance(step, dict) else step for n, step in enumerate(steps)]


def _new_gate_pointed(before: Steps, after: Steps, at: int) -> Steps:
    """``after`` with the added step's gate (at ``at``) re-pointed: its send_back_to
    names a step by the order the caller saw before the add, among the steps put
    before it; that step's order after the add. Left as given when it names none."""
    gate = after[at].get(REVIEW_GATE_KEY) if isinstance(after[at], dict) else None
    target = gate.get(SEND_BACK_TO) if isinstance(gate, dict) else None
    if not isinstance(target, int) or isinstance(target, bool) or not all(isinstance(s, dict) for s in after):
        return after
    seen, now = shown_orders(before), shown_orders(after)
    place = next((p for p in range(min(at, len(before))) if seen[p] == target), None)
    if place is None:
        return after
    pointed = list(after)
    pointed[at] = {**after[at], REVIEW_GATE_KEY: {**gate, SEND_BACK_TO: now[place]}}
    return pointed


def _new_gate_names_nothing(before: Steps, step: Dict[str, Any], at: int) -> Optional[str]:
    """Why an add is refused though its gate would save: ``send_back_to`` names no
    step put before the new one, by the orders the caller saw before the add. The
    add renumbers the steps, and that order could then belong to a step the caller
    never named (orders 1 and 3, a gate naming 2). Read after
    ``review_gate_problem``, so the gate is an object naming a whole number."""
    gate = step.get(REVIEW_GATE_KEY)
    if not isinstance(gate, dict) or gate.get(SEND_BACK_TO) in shown_orders(before)[:at]:
        return None
    return NEW_GATE_NAMES_NO_STEP.format(target=gate.get(SEND_BACK_TO))


def gate_given(params: Dict[str, Any]) -> Dict[str, Any]:
    """``{review_gate: ...}`` for a new step when the call gave one; else {}."""
    gate = params.get(REVIEW_GATE_KEY)
    return {REVIEW_GATE_KEY: gate} if gate is not None else {}


def place_to_add(order: Any, steps: Steps) -> Tuple[int, Optional[str]]:
    """(where a new step goes: ``order``, or the end when none was given; or why
    ``order`` names no place). A place is a whole number from 0 to the number of
    steps; a negative number, one past the end, a bool or text is refused."""
    if order is None:
        return len(steps), None
    if not _is_place(order) or order > len(steps):
        return len(steps), ORDER_NOT_A_PLACE.format(end=len(steps))
    return order, None


def steps_with_added(steps: Steps, step: Dict[str, Any], position: int) -> Tuple[Steps, Optional[str]]:
    """(the steps with ``step`` put at ``position`` as ``list.insert`` would, the
    later steps renumbered and every gate still on its step; or the refusal)."""
    placed = list(steps)
    placed.insert(position, step)
    at = next(n for n, each in enumerate(placed) if each is step)
    renumbered = _numbered(placed, with_orders=_writes_orders(steps))
    added = _new_gate_pointed(steps, gates_following_their_steps(steps, renumbered, lambda n: n if n < at else n + 1), at)
    problem = review_gate_problem(added)
    if problem:
        return list(steps), f"{problem} No step was added."
    unseen = _new_gate_names_nothing(steps, step, at)
    return (list(steps), unseen) if unseen else (added, None)


def steps_without(steps: Steps, index: int) -> Tuple[Steps, Optional[str]]:
    """(the steps without the one at ``index``, renumbered, every gate still on its
    step; or the refusal when a gate sends work back to that step)."""
    sending = gates_sending_back_to(steps, index)
    if sending:
        which = ", ".join(str(order) for order in sending)
        return list(steps), (f"The review gate on step {which} sends work back to this step, so it was not "
                             "removed. Change that gate's send_back_to, or remove the gate (review_gate: null), first.")
    kept = _numbered([step for n, step in enumerate(steps) if n != index], with_orders=_writes_orders(steps))
    moved = gates_following_their_steps(steps, kept, lambda n: None if n == index else (n if n < index else n - 1))
    problem = review_gate_problem(moved)
    return (list(steps), f"{problem} Nothing was removed.") if problem else (moved, None)


def step_with_gate(step: Dict[str, Any], params: Dict[str, Any]) -> Tuple[Dict[str, Any], Optional[str]]:
    """(the step with the call's ``review_gate`` set, or removed on null; what
    changed, or None when the call named no gate or nothing changed)."""
    if REVIEW_GATE_KEY not in params:
        return step, None
    gate = params[REVIEW_GATE_KEY]
    if gate is None:
        if step.get(REVIEW_GATE_KEY) is None:
            return step, None
        return {k: v for k, v in step.items() if k != REVIEW_GATE_KEY}, "review_gate removed"
    return {**step, REVIEW_GATE_KEY: gate}, "review_gate set"


def steps_problem(steps: Steps) -> Optional[str]:
    """Why an edit's steps carry a gate that could not work, or None."""
    problem = review_gate_problem(steps)
    return f"{problem} Nothing changed." if problem else None


def shown_orders(steps: Steps) -> List[Any]:
    """Each step's order as a run gives it, for a read: what ``send_back_to`` names.
    Steps a run could not sort (not all objects, orders of mixed kinds) show
    their place from 1."""
    try:
        return run_orders(steps)
    except (TypeError, AttributeError):
        logger.warning("[PRD-298] steps could not be put in run order; showing their places", exc_info=True)
        return [n + 1 for n in range(len(steps))]


def _is_whole(value: Any) -> bool:
    """Whether ``value`` is a whole number (a bool is not one)."""
    return isinstance(value, int) and not isinstance(value, bool)


def _is_place(place: Any) -> bool:
    """Whether ``place`` can be a 0-based place: a whole number from 0."""
    return _is_whole(place) and place >= 0


def _run_places(steps: Steps) -> Optional[List[int]]:
    """The places in ``steps`` in the order a run takes them (the stored order for a
    Playbook stored in run order); None when a run could not sort them."""
    try:
        return [place for place, _order in _run_sequence(steps)]
    except (TypeError, AttributeError):
        logger.warning("[playbooks] steps could not be put in run order; the step was not moved", exc_info=True)
        return None


def _named_place(steps: Steps, place: int, moving: int, sequence: List[int]) -> Optional[int]:
    """Where in ``steps`` the step the gate at ``place`` sends work back to is, as a
    run finds it. The moving step's gate may have been set in the same call, naming
    a step by the order the caller saw before the move: when no step with that
    order runs before it, it names the first other step with that order. None when
    it names no step, or is not a whole number (``True`` would match order 1)."""
    target = steps[place][REVIEW_GATE_KEY].get(SEND_BACK_TO)
    if not _is_whole(target):
        return None
    found = _target_place(steps, place, target)
    if found is not None or place != moving:
        return found
    orders = run_orders(steps)
    return next((i for i in sequence if i != place and orders[i] == target), None)


def _moving_gate_names_nothing(steps: Steps, moving: int, sequence: List[int]) -> Optional[str]:
    """Why a move is refused before it is tried: the moving step's gate names no
    other step by the orders the caller saw (no step, the step itself, or not a
    whole number). The move renumbers the steps, and that order could then belong
    to a step the caller never named. The reason is the one the same edit gets
    without a move."""
    if not isinstance(steps[moving].get(REVIEW_GATE_KEY), dict):
        return None
    return None if _named_place(steps, moving, moving, sequence) is not None else steps_problem(steps)


def _gate_left_behind(steps: Steps, moving: int, sequence: List[int], new_place: Dict[int, int]) -> Optional[str]:
    """Why a move is refused: a gate that would then run before the step it sends
    work back to. Steps are named by the orders the caller saw before the move."""
    orders = run_orders(steps)
    for place, step in enumerate(steps):
        if not isinstance(step.get(REVIEW_GATE_KEY), dict):
            continue
        target = _named_place(steps, place, moving, sequence)
        if target is not None and new_place[target] > new_place[place]:
            return (f"The review gate on step {orders[place]} sends work back to step {orders[target]}, which "
                    "would then run after it, so the step was not moved. Pick another place, or change that "
                    "gate's send_back_to (or remove the gate: review_gate null) first. Nothing changed.")
    return None


def _moved_gate_pointed(before: Steps, after: Steps, moving: int, sequence: List[int],
                        new_place: Dict[int, int]) -> Steps:
    """``after`` with the moved step's gate re-pointed when the step it names ran
    after it before the move (a gate set in the same call, see ``_named_place``);
    ``gates_following_their_steps`` already re-pointed every other gate."""
    gate = before[moving].get(REVIEW_GATE_KEY)
    if not isinstance(gate, dict) or _target_place(before, moving, gate.get(SEND_BACK_TO)) is not None:
        return after
    target = _named_place(before, moving, moving, sequence)
    if target is None:
        return after
    at, pointed = new_place[moving], list(after)
    pointed[at] = {**after[at], REVIEW_GATE_KEY: {**gate, SEND_BACK_TO: run_orders(after)[new_place[target]]}}
    return pointed


def steps_with_moved(steps: Steps, index: int, place: Any) -> Tuple[Steps, Optional[int], Optional[str]]:
    """(the steps with the one at ``index`` moved to ``place``, its index after the
    move; or the refusal). The index is None, and the steps come back as they
    were, when the step already runs at ``place``.

    ``place`` is the step's new 0-based place in the order a run takes the steps,
    read as ``list.insert`` reads it: 0 puts it first, a place past the end puts it
    last. The steps are taken in run order (for a Playbook stored in run order,
    the stored order), the step is taken out and put back at ``place``, and the
    list is stored in that order. So a Playbook whose stored steps were not in run
    order (two steps with one order, say) comes out of a move stored in run order.
    When any step carried an ``order``, every step's ``order`` is written as its
    place from 1; when none did (a Playbook Auto built), none is. Every step's
    ``step_number`` is its place from 1. Every gate stays on its step and keeps
    naming the step it named; a move that would run a gate before that step is
    refused, and so is one whose own gate names no other step by the orders seen
    before the move. New lists and dicts: ``steps`` is never edited.
    """
    if not _is_place(place):
        return list(steps), None, ORDER_IS_A_PLACE
    sequence = _run_places(steps)
    if sequence is None:
        return list(steps), None, RUN_ORDER_UNKNOWN
    others = [i for i in sequence if i != index]
    placed = others[:place] + [index] + others[place:]
    if placed == sequence:
        return list(steps), None, None
    new_place = {i: n for n, i in enumerate(placed)}
    problem = (_moving_gate_names_nothing(steps, index, sequence)
               or _gate_left_behind(steps, index, sequence, new_place))
    if problem:
        return list(steps), None, problem
    moved = _numbered([steps[i] for i in placed], with_orders=any("order" in step for step in steps))
    followed = gates_following_their_steps(steps, moved, new_place.get)
    return _moved_gate_pointed(steps, followed, index, sequence, new_place), new_place[index], None


def steps_with_edit(steps: Steps, index: int, step: Dict[str, Any], place: Any,
                    changes: List[str]) -> Tuple[Steps, int, List[str], Optional[str]]:
    """What ``platform_update_playbook_step`` stores: (the steps with ``step``, the
    edited step, at ``index`` and moved to ``place`` when the call gave an order,
    the step's index after, every change made; or why nothing is written).
    ``changes`` are the call's other edits. An order the step already runs at
    moves nothing; when it is the call's only change, that is said plainly. A
    call that changes nothing at all gets no refusal and no changes, for the
    caller's own message. ``steps`` is never edited."""
    edited = [step if n == index else each for n, each in enumerate(steps)]
    if place is None:
        return edited, index, list(changes), steps_problem(edited) if changes else None
    moved, at, refusal = steps_with_moved(edited, index, place)
    if refusal:
        return list(steps), index, [], refusal
    if at is None and not changes:
        return list(steps), index, [], (f"Step {index} already runs where order {place} puts it (a 0-based place "
                                        "in the order the steps run), so nothing changed.")
    if at is None:
        return edited, index, list(changes), steps_problem(edited)
    said = [*changes, f"moved to step_index {at} (it now runs {at + 1} of {len(moved)})"]
    return moved, at, said, steps_problem(moved)


def gate_shown(step: Dict[str, Any]) -> Dict[str, Any]:
    """``{review_gate: ...}`` for a read of a step that has one; else {}."""
    gate = step.get(REVIEW_GATE_KEY)
    return {REVIEW_GATE_KEY: gate} if gate is not None else {}
