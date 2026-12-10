"""PRD-298 US-112: Auto's step tools set, show and keep a step's review gate.

``platform_add_playbook_step`` and ``platform_update_playbook_step`` take
``review_gate`` (``{"send_back_to": <order>, "max_loops": <1-5>}``; ``null`` on
update removes it), checked by the same rules as a save through the API
(``core.playbook_review_gate.review_gate_problem``). A step added or deleted
moves the steps after it, so each gate is re-pointed at the step it named; a
step a gate sends work back to is not deleted until that gate changes.
``platform_get_playbook`` shows each step's order (what ``send_back_to`` names)
and its gate.

The handlers in ``handlers_playbooks`` call these; each returns new lists and
dicts and never edits the stored steps in place.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

from core.playbook_review_gate import (
    REVIEW_GATE_KEY,
    gates_following_their_steps,
    gates_sending_back_to,
    review_gate_problem,
    run_orders,
)

logger = logging.getLogger(__name__)

Steps = List[Any]


def _numbered(steps: Steps) -> Steps:
    """``steps`` with each step's ``step_number`` its place from 1 (new dicts)."""
    return [{**step, "step_number": n + 1} if isinstance(step, dict) else step for n, step in enumerate(steps)]


def gate_given(params: Dict[str, Any]) -> Dict[str, Any]:
    """``{review_gate: ...}`` for a new step when the call gave one; else {}."""
    gate = params.get(REVIEW_GATE_KEY)
    return {REVIEW_GATE_KEY: gate} if gate is not None else {}


def steps_with_added(steps: Steps, step: Dict[str, Any], position: int) -> Tuple[Steps, Optional[str]]:
    """(the steps with ``step`` put at ``position`` as ``list.insert`` would, the
    later steps renumbered and every gate still on its step; or the refusal)."""
    placed = list(steps)
    placed.insert(position, step)
    at = next(n for n, each in enumerate(placed) if each is step)
    added = gates_following_their_steps(steps, _numbered(placed), lambda n: n if n < at else n + 1)
    problem = review_gate_problem(added)
    return (list(steps), f"{problem} No step was added.") if problem else (added, None)


def steps_without(steps: Steps, index: int) -> Tuple[Steps, Optional[str]]:
    """(the steps without the one at ``index``, renumbered, every gate still on its
    step; or the refusal when a gate sends work back to that step)."""
    sending = gates_sending_back_to(steps, index)
    if sending:
        which = ", ".join(str(order) for order in sending)
        return list(steps), (f"The review gate on step {which} sends work back to this step, so it was not "
                             "removed. Change that gate's send_back_to, or remove the gate (review_gate: null), first.")
    kept = _numbered([step for n, step in enumerate(steps) if n != index])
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


def gate_shown(step: Dict[str, Any]) -> Dict[str, Any]:
    """``{review_gate: ...}`` for a read of a step that has one; else {}."""
    gate = step.get(REVIEW_GATE_KEY)
    return {REVIEW_GATE_KEY: gate} if gate is not None else {}
