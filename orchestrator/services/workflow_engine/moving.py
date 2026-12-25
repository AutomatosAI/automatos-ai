"""One run while its row is locked: what it knows, and the few ways a step can change. The modules for each kind of step
work on this."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from functools import cached_property
from typing import Any, List, Mapping, Optional
from uuid import UUID

from sqlalchemy.orm import Session

from config import config
from core.models.approval_grants import ApprovalGrant
from core.models.orchestration import OrchestrationRun
from core.models.workflow_definitions import WorkflowRun
from services.workflow_engine import cards, journal
from services.workflow_engine.checks import Call, Check, checks_to_read
from services.workflow_engine.format.graph import Graph, changes
from services.workflow_engine.format.spec import ITEM, Body, Step
from services.workflow_engine.format.values import fill, in_text
from services.workflow_engine.people import Members, members_of


# How long after its time limit a call still counts as being made. After that, whoever made it is taken for dead.
LATE = timedelta(seconds=30)
ASK_AFTER_A_PART = 20
# Between a step and the number of its copy. No name in a file has it.
COPY = "."
OF_THE_WHOLE = ("for_each", "at_once", "may_fail", "when", "after")


class StepFailed(RuntimeError):
    """The step cannot go on. The message is shown to people."""


class Refused(RuntimeError):
    """Somebody said no, which ends the run."""


@dataclass(frozen=True)
class Claim:
    """An outside call that this process, and no other, may make now."""

    run_id: UUID
    check: Check
    token: str
    call: Call
    # Only find out whether an earlier try made the change. It makes none.
    only_ask: bool = False
    # Withdraw it first, because the run does not want it any more.
    take_back: bool = False
    # A person looked, and said that the change did not happen. That stands unless the other system says that it did.
    said_not: bool = False
    # It reads something again for the step (``reads``), under this name.
    read: Optional[str] = None
    # What a ticket has to name before it can approve anything, each by what it is called.
    must_name: Optional[Mapping[str, Any]] = None


@dataclass
class Moving:
    db: Session
    run: WorkflowRun
    mission: OrchestrationRun
    body: Body
    now: datetime
    claims: List[Claim] = field(default_factory=list)
    # Cards whose people have to be told, once this is saved.
    tell: List[ApprovalGrant] = field(default_factory=list)
    # Of those, cards whose stand-in alone has to be told.
    stand_ins: List[ApprovalGrant] = field(default_factory=list)
    # Work that was asked of people and is not wanted any more. One of them may be doing it now.
    called_off: List[ApprovalGrant] = field(default_factory=list)
    looks: List[datetime] = field(default_factory=list)
    # It ended in this look.
    ended: bool = False

    @cached_property
    def graph(self) -> Graph:
        return Graph(self.body)

    @cached_property
    def checks(self) -> Mapping[str, Check]:
        """What the workspace can call now. A check that is gone says so."""
        return checks_to_read(self.db, self.run.workspace_id)

    @cached_property
    def members(self) -> Members:
        """Everyone in the workspace today."""
        return members_of(self.db, self.run.workspace_id)

    def step(self, step_id: str) -> Step:
        """A step of the file, or one copy of a step that is done for each thing in a list (``each``)."""
        name, _, number = step_id.partition(COPY)
        found = self.graph.steps[name]
        if not number:
            return found
        copy = {word: value for word, value in found.items() if word not in OF_THE_WHOLE}
        return {**copy, "id": step_id, "title": f"{found['title']}: {in_text(self._item(step_id))}"}

    def copies(self, step_id: str) -> List[str]:
        return [f"{step_id}{COPY}{number}" for number in range(len(self.entry(step_id).get("items", ())))]

    def all_steps(self) -> List[str]:
        """Each step, and after it each copy that has begun."""
        return [each for one in self.graph.order for each in (one, *(copy for copy in self.copies(one) if copy in journal.steps(self.run)))]

    def _item(self, step_id: str) -> Any:
        name, _, number = step_id.partition(COPY)
        return self.entry(name)["items"][int(number)]

    def entry(self, step_id: str) -> journal.Entry:
        return journal.entry(self.run, step_id)

    def changes(self, step: Step) -> bool:
        """Whether it changes something outside this workspace."""
        return changes(step, self.checks)

    def state(self, step_id: str) -> Optional[str]:
        return self.entry(step_id).get("state")

    def write(self, step_id: str, **changes: Any) -> None:
        journal.write(self.run, step_id, **changes)

    def unsettled(self) -> Optional[datetime]:
        """When to look next at a change that was sent and that nobody knows the end of. A run that has ended still finds out."""
        open_ones = [entry for one, entry in journal.steps(self.run).items()
                     if one in self.graph.steps and entry.get("unsettled") and entry.get("state") not in journal.OVER]
        return min((journal.moment((entry.get("call") or {}).get("until") or entry.get("again_at")) or self.now for entry in open_ones),
                   default=None)

    def facts(self) -> Mapping[str, Any]:
        """What the run knows by now: its facts, and what each step gave."""
        gave = {one: entry["gave"] for one, entry in journal.steps(self.run).items() if "gave" in entry and COPY not in one}
        return {**self.run.facts, "about": self.run.about, **gave}

    def filled(self, value: Any, for_step: str = "") -> Any:
        """``for_step``: whose value it is. A copy of a step knows the thing that it is for."""
        return fill(value, {**self.facts(), ITEM: self._item(for_step)} if COPY in for_step else self.facts())

    def patience(self, since: Optional[str]) -> float:
        """How long to leave something that waits before it is asked about again: the longer it has waited, the longer."""
        waited = (self.now - (journal.moment(since) or self.now)).total_seconds() / ASK_AFTER_A_PART
        return min(max(waited, config.WORKFLOW_ASK_AGAIN_SECONDS), config.WORKFLOW_LOOK_AGAIN_SECONDS)

    def cards(self, step_id: str) -> List[ApprovalGrant]:
        return cards.cards_of(self.db, self.run, [step_id])

    def ask(self, step: Step, sort: str, sources: List[str], **details: Any) -> ApprovalGrant:
        card = cards.open_card(self.db, self.run, step, sort, sources, now=self.now, **details)
        self.tell.append(card)
        return card

    def waits(self, step_id: str, why: str, *, look: Optional[datetime] = None, stuck: bool = False, since: Optional[str] = None) -> None:
        """The step waits. ``stuck``: nobody can end the wait as things are. ``since``: when it began, for one that is asked again and again."""
        entry = self.entry(step_id)
        same = entry.get("state") == journal.WAITING and entry.get("why") == why
        self.write(step_id, state=journal.WAITING, why=why, stuck=stuck or None,
                   since=since or (entry.get("since") if same else self.now.isoformat()))
        if look is not None:
            self.looks.append(look)

    def done(self, step_id: str, gave: Mapping[str, Any], **changes: Any) -> None:
        self.write(step_id, state=journal.DONE, gave=dict(gave), ended=self.now.isoformat(), why=None, stuck=None, since=None,
                   error=None, **changes)

    def fails(self, step_id: str, why: str) -> None:
        """The step failed. With ``may_fail`` the run goes on, and later steps can test ``failed``."""
        if self.step(step_id).get("may_fail"):
            self.done(step_id, {"failed": True, "error": why})
        else:
            self.write(step_id, state=journal.FAILED, why=why, ended=self.now.isoformat(), stuck=None, since=None)
