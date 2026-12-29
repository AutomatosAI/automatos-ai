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
from services.workflow_engine import cards, journal, repeat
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
ATTEMPT = repeat.ATTEMPT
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
        """A step of the file, one copy of a ``for_each`` step, or one inner attempt step of a ``repeat``."""
        base, _, number = step_id.partition(COPY)
        parsed = repeat.parse_attempt_key(base)
        if parsed is not None:
            rep_id, _, inner_id = parsed
            outer = self.graph.steps[rep_id]
            found = repeat.inner_step_def(outer, inner_id)
            if found is None:
                raise KeyError(f"no inner step {inner_id!r} in repeat {rep_id!r}")
            if not number:
                return {**found, "id": step_id}
            copy = {word: value for word, value in found.items() if word not in OF_THE_WHOLE}
            return {**copy, "id": step_id, "title": f"{found['title']}: {in_text(self._item(step_id))}"}
        found = self.graph.steps[base]
        if not number:
            return found
        copy = {word: value for word, value in found.items() if word not in OF_THE_WHOLE}
        return {**copy, "id": step_id, "title": f"{found['title']}: {in_text(self._item(step_id))}"}

    def copies(self, step_id: str) -> List[str]:
        return [f"{step_id}{COPY}{number}" for number in range(len(self.entry(step_id).get("items", ())))]

    def all_steps(self) -> List[str]:
        """Each outer step, plus any ``for_each`` copies and ``repeat`` attempt steps that have begun."""
        out: List[str] = []
        recorded = journal.steps(self.run)
        for one in self.graph.order:
            out.append(one)
            out.extend(copy for copy in self.copies(one) if copy in recorded)
            if "repeat" in self.graph.steps[one]:
                out.extend(repeat.attempt_entries(self.run, one))
        return out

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
                     if (one in self.graph.steps or repeat.parse_attempt_key(one) is not None)
                     and entry.get("unsettled") and entry.get("state") not in journal.OVER]
        return min((journal.moment((entry.get("call") or {}).get("until") or entry.get("again_at")) or self.now for entry in open_ones),
                   default=None)

    def facts(self, for_step: str = "") -> Mapping[str, Any]:
        """What the run knows by now: outer facts/outputs, and for a ``repeat`` inner step, its attempt-scoped context."""
        recorded = journal.steps(self.run)
        gave = {one: entry["gave"] for one, entry in recorded.items()
                if "gave" in entry and COPY not in one and ATTEMPT not in one}
        out: dict[str, Any] = {**self.run.facts, "about": self.run.about, **gave}
        parsed = repeat.parse_attempt_key(for_step) if for_step else None
        if parsed is not None:
            rep_id, attempt, _ = parsed
            rep_entry = self.entry(rep_id)
            prefix = f"{rep_id}{ATTEMPT}{attempt}{repeat.INNER_SEP}"
            out["attempt"] = attempt
            out["max_attempts"] = int(self.graph.steps[rep_id]["repeat"]["max_attempts"])
            out["previous_error"] = str(rep_entry.get("previous_error") or "")
            for key, entry in recorded.items():
                if key.startswith(prefix) and COPY not in key and "gave" in entry:
                    out[key[len(prefix):]] = entry["gave"]
        return out

    def filled(self, value: Any, for_step: str = "") -> Any:
        """``for_step``: whose value it is. A copy knows its item; a repeat inner step sees its attempt context."""
        base = self.facts(for_step)
        return fill(value, {**base, ITEM: self._item(for_step)} if COPY in for_step else base)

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
        ts = self.now.isoformat()
        self.write(step_id, state=journal.DONE, gave=dict(gave), ended=ts, completed_at=ts, why=None, stuck=None, since=None,
                   error=None, **changes)

    def fails(self, step_id: str, why: str) -> None:
        """The step failed. With ``may_fail`` the run goes on, and later steps can test ``failed``."""
        if self.step(step_id).get("may_fail"):
            self.done(step_id, {"failed": True, "error": why})
        else:
            ts = self.now.isoformat()
            self.write(step_id, state=journal.FAILED, why=why, ended=ts, completed_at=ts, stuck=None, since=None)
