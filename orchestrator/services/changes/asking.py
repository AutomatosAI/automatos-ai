"""PRD-316 §4 step 1: asking for a change on a ticket.

The asker names a template and its values. They cannot write the change: the Executor does, inside the customer's
limits. Values that are plainly outside what the Executor said it allows are refused here at once, so an agent
hears it in the same turn; the Executor checks every one of them again.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Mapping, Optional

from sqlalchemy.orm import Session

from core.models.change_proposals import ChangeExecutor, ChangeProposal
from core.models.core import BoardTask
from services.changes import states
from services.changes.approvals import subject_of
from services.changes.behind import behind_ticket, behind_work
from services.changes.canonical import CanonicalError, canonical_text
from services.changes.documents import DocumentError, require_params, require_paths, require_text, require_window
from services.changes.executors import executor_for
from services.changes.hello import template_named
from services.changes.records import CONFLICT, NOT_FOUND, UNPROCESSABLE, ChangeProblem, audit, move, open_changes
from services.ticket_numbers import ticket_number

OPTION = "A"
MAX_OPEN_ON_A_TICKET = 10
MAX_OPEN_HERE = 50
NO_SUCH_TICKET = "There is no such ticket in this workspace."
NO_SUCH_TEMPLATE = "The Executor has no template called {name}. It has: {names}."
WRONG_VALUES = "The template {name} takes exactly these values: {names}."
OUT_OF_LIMITS = "{name} must be {limits}."
WRONG_RESOURCE = "The template {name} covers only: {names}."
TOO_MANY = "{count} changes are already open {where}. Sign or decline those before asking for more."


@dataclass(frozen=True)
class Ask:
    """A change somebody wants."""

    task_id: int
    template: str
    params: Mapping[str, Any]
    resource: str
    paths: List[str]
    pass_if: str
    window_seconds: int
    blast_radius: str
    option: str = OPTION
    executor_id: Optional[str] = None


@dataclass(frozen=True)
class Asker:
    """Who asked: a person, or an agent, the person in its conversation and the work it was on."""

    user_pk: Optional[int] = None
    agent_id: Optional[int] = None
    work: Mapping[str, Any] = field(default_factory=dict)

    @property
    def name(self) -> str:
        """As the document and the history name them."""
        if self.agent_id is not None:
            return f"agent:{self.agent_id}"
        return subject_of(self.user_pk) if self.user_pk is not None else "user:unknown"


def _limits_of(spec: Mapping[str, Any]) -> str:
    if spec["type"] == "int":
        return f"a whole number from {spec['min']} to {spec['max']}"
    if spec["type"] == "enum":
        return "one of " + ", ".join(spec.get("values") or [])
    return f"text of at most {spec.get('max_length')} characters, in the form {spec.get('pattern')}"


def _fits(spec: Mapping[str, Any], value: Any) -> bool:
    """Whether the value is inside the limits the Executor told us. It matches a text's pattern itself."""
    if spec["type"] == "int":
        return type(value) is int and spec["min"] <= value <= spec["max"]
    if spec["type"] == "enum":
        return value in (spec.get("values") or [])
    return isinstance(value, str) and len(value) <= (spec.get("max_length") or len(value))


def _check_limits(ask: Ask, executor: ChangeExecutor) -> None:
    """Refuse what the Executor has already said it would refuse."""
    template = template_named(executor.hello, ask.template)
    if template is None:
        names = ", ".join(t["name"] for t in executor.hello.get("templates", [])) or "none"
        raise ChangeProblem(UNPROCESSABLE, NO_SUCH_TEMPLATE.format(name=ask.template, names=names))
    if ask.resource not in template["resources"]:
        raise ChangeProblem(UNPROCESSABLE, WRONG_RESOURCE.format(name=ask.template, names=", ".join(template["resources"])))
    specs = {spec["name"]: spec for spec in template["params"]}
    if set(specs) != set(ask.params):
        raise ChangeProblem(UNPROCESSABLE, WRONG_VALUES.format(name=ask.template, names=", ".join(sorted(specs)) or "none"))
    outside = next((name for name, spec in specs.items() if not _fits(spec, ask.params[name])), None)
    if outside is not None:
        raise ChangeProblem(UNPROCESSABLE, OUT_OF_LIMITS.format(name=outside, limits=_limits_of(specs[outside])))


def _asked(db: Session, ask: Ask, asker: Asker, task: BoardTask) -> Dict[str, Any]:
    """What the Executor is told, and what its document is held to."""
    try:
        asked = {
            "ticket": ticket_number(db, task) or f"ticket {task.id}", "option": require_text(ask.option, "option"),
            "proposed_by": asker.name, "template": require_text(ask.template, "template"),
            "params": require_params(dict(ask.params)), "resource": require_text(ask.resource, "resource"),
            "paths": require_paths(list(ask.paths)), "pass_if": require_text(ask.pass_if, "pass_if"),
            "window_seconds": require_window(ask.window_seconds),
            "blast_radius": require_text(ask.blast_radius, "blast_radius"),
        }
        canonical_text(asked)
        return asked
    except (DocumentError, CanonicalError) as exc:
        raise ChangeProblem(UNPROCESSABLE, str(exc)) from exc


def _check_room(db: Session, workspace_id: Any, on_the_ticket: int, now: datetime) -> None:
    """Refuse one more once this many wait for people: each raises a card and a notice."""
    if on_the_ticket >= MAX_OPEN_ON_A_TICKET:
        raise ChangeProblem(CONFLICT, TOO_MANY.format(count=on_the_ticket, where="on this ticket"))
    here = (db.query(ChangeProposal.id)
            .filter(ChangeProposal.workspace_id == workspace_id, ChangeProposal.state.in_(states.STILL_OPEN)).count())
    if here >= MAX_OPEN_HERE and len(open_changes(db, workspace_id, now=now)) >= MAX_OPEN_HERE:
        raise ChangeProblem(CONFLICT, TOO_MANY.format(count=here, where="in this workspace"))


def _person_behind(db: Session, asker: Asker, task: BoardTask) -> Optional[int]:
    """Who may not approve it alone at medium or high risk: whoever asked. For an agent with nobody in the
    conversation, that is who asked for the work it is on, else for the ticket the change is on."""
    if asker.user_pk is not None or asker.agent_id is None:
        return asker.user_pk
    behind = behind_work(db, task.workspace_id, asker.work)
    return behind if behind is not None else behind_ticket(db, task)


def ask_for_change(db: Session, workspace_id: Any, ask: Ask, asker: Asker, *, now: datetime) -> ChangeProposal:
    """File the ask, or answer the open one in which the same person asks for exactly the same. The caller commits."""
    task = db.query(BoardTask).filter(BoardTask.id == ask.task_id, BoardTask.workspace_id == workspace_id).first()
    if task is None:
        raise ChangeProblem(NOT_FOUND, NO_SUCH_TICKET)
    executor = executor_for(db, workspace_id, ask.executor_id, now=now)
    asked = _asked(db, ask, asker, task)
    _check_limits(ask, executor)
    person = _person_behind(db, asker, task)
    already = open_changes(db, workspace_id, now=now, task_id=task.id)
    same = next((change for change in already if (change.executor_id, change.asked, change.asked_by_user)
                 == (executor.executor_id, asked, person)), None)
    if same is not None:
        return same
    _check_room(db, workspace_id, len(already), now)
    change = ChangeProposal(workspace_id=workspace_id, task_id=task.id, executor_id=executor.executor_id, asked=asked,
                            asked_by_user=person, asked_by_agent=asker.agent_id, history=[], signatures=[])
    move(change, states.REQUESTED, by=asker.name, now=now)
    db.add(change)
    db.flush()
    audit(db, change, "change:asked", user_id=asker.user_pk, actor_type="agent" if asker.agent_id is not None else "user",
          asked=asked)
    return change
