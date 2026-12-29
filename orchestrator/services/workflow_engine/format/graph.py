"""What comes before what, what may be skipped, and which changes have an approval on every way to them.

A step runs once every step in its ``after`` has ended. It is skipped when its own rule does not hold, or when it has an
``after`` and every one of those was skipped."""
from __future__ import annotations

from graphlib import CycleError, TopologicalSorter
from typing import Collection, Dict, List, Mapping, Set

from services.workflow_engine.format.errors import Fault
from services.workflow_engine.format.spec import Body, Catalogue, Step, Steps


def by_id(body: Body) -> Steps:
    return {step["id"]: step for step in body["steps"]}


def in_order(body: Body) -> List[Step]:
    """The steps, each one after all that it waits for. A ``Fault`` when they go round in a circle."""
    steps = by_id(body)
    try:
        order = TopologicalSorter({one: step.get("after", []) for one, step in steps.items()}).static_order()
        return [steps[one] for one in order]
    except CycleError as loop:
        names: List[str] = loop.args[1]
        number = next(n for n, step in enumerate(body["steps"]) if step["id"] in names)
        raise Fault(f"the steps go round in a circle: {', '.join(reversed(names))}", ("steps", number, "after")) from loop


class Graph:
    """The order of the steps of one body, which has already passed ``in_order``."""

    def __init__(self, body: Body) -> None:
        self.steps = by_id(body)
        self.order = [step["id"] for step in in_order(body)]
        self._before: Dict[str, Set[str]] = {}
        self._skipped: Dict[str, bool] = {}
        for one in self.order:
            after = self.steps[one].get("after", [])
            self._before[one] = set(after).union(*[self._before[other] for other in after])
            self._skipped[one] = "when" in self.steps[one] or bool(after) and all(self._skipped[other] for other in after)

    def before(self, one: str) -> Set[str]:
        """Every step that comes before ``one``."""
        return self._before[one]

    def may_be_skipped(self, one: str) -> bool:
        return self._skipped[one]

    def skipped_with(self, one: str, other: str) -> bool:
        """Whether ``one`` is always skipped when ``other`` is."""
        return one in self._follows(other)

    def _follows(self, other: str) -> Set[str]:
        gone = {other}
        for one in self.order:
            after = self.steps[one].get("after", [])
            if after and all(before in gone for before in after):
                gone.add(one)
        return gone

    def surely_ran(self, one: str, other: str) -> bool:
        """Whether ``other``, a step before ``one``, has run whenever ``one`` runs."""
        return not self.may_be_skipped(other) or self.skipped_with(one, other)

    def resting_on(self, one: str, kind: str, ran: Collection[str], made: Collection[str]) -> List[str]:
        """The steps of ``kind`` that ``one`` rests on, of those that ``ran``. One that was followed by a change that was ``made``,
        and then by another of its kind, has done its work."""
        before = self.before(one)
        found = [other for other in self.order if other in before and kind in self.steps[other] and other in ran]
        return [other for other in found if not any(
            other in self.before(change) and change in self.before(later) for change in made if change in before for later in found)]

    def approved(self) -> Mapping[str, bool]:
        """For each step, whether every way to it goes through an approval."""
        found: Dict[str, bool] = {}
        for one in self.order:
            after = self.steps[one].get("after", [])
            ok = [other for other in after if "approval" in self.steps[other] or found[other]]
            # One that has surely run is enough. If any of them may have been skipped, whichever did run must do.
            found[one] = any(self.surely_ran(one, other) for other in ok) or bool(after) and len(ok) == len(after)
        return found


def signed(step: Step, catalogue: Catalogue) -> bool:
    """Whether people sign the change itself, so that it needs no approval before it."""
    return "check" in step and catalogue[step["check"]].signed


def sandbox_writes(step: Step) -> bool:
    """Whether an agent step declares a write-enabled coding sandbox (pushes to an external branch)."""
    sbx = step.get("sandbox")
    return "agent" in step and isinstance(sbx, Mapping) and sbx.get("write") is True


def changes(step: Step, catalogue: Catalogue) -> bool:
    """Whether this step changes something outside the workspace."""
    if "repeat" in step:
        return any(changes(inner, catalogue) for inner in step["repeat"].get("body", ()))
    return bool(step.get("changes")) or sandbox_writes(step) or ("check" in step and catalogue[step["check"]].changes)
