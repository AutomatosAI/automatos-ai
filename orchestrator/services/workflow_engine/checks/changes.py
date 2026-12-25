"""PRD-320 US-306: ask the customer's Executor for a change that people sign, and wait until it is made and checked (PRD-316).

The signature is the approval: it is given to the exact change, on its own card, and nothing here stands in for it. The change hangs
on the run's own ticket. It is asked for in the name of whoever started the run and never of an approver, since whoever asks for a
change of medium or high risk may not sign it. Only a change that is exactly the one the step asks for counts, because anyone who may
ask for changes can file another one on that ticket."""
from __future__ import annotations

import asyncio
import re
from typing import Any, Dict, List, Mapping, NoReturn, Optional

from sqlalchemy.orm import Session

from core.database.database import get_db_session
from core.models.change_proposals import ChangeProposal
from core.models.core import BoardTask
from core.models.workflow_definitions import WorkflowRun
from services.changes import states
from services.changes.asking import Ask, Asker, ask_for_change
from services.changes.executors import active_executors, executor_named, is_quiet
from services.changes.hello import template_named
from services.changes.records import ChangeProblem, change_in, utc_now
from services.changes.signing import decline
from services.ticket_numbers import ticket_number
from services.workflow_engine import people
from services.workflow_engine.checks.base import Answer, Call, CannotTell, Check, CheckFailed, NotMade, NotYet
from services.workflow_engine.format.spec import CheckSpec
from services.workflow_engine.marks import ACTOR

PERMISSION = "missions:create"
WHOLE_NUMBER = re.compile(r"-?\d{1,18}")
NO_TICKET = "The run's own ticket is not there any more, and the change belongs on it"
_WAITS = {
    states.REQUESTED: "Waiting for the Executor {executor} to write out the change",
    states.DRAFTED: "Waiting for people to sign the change on ticket {ticket}",
    states.SIGNED: "The change is signed. Waiting for the Executor {executor} to make it",
    states.APPLYING: "The Executor {executor} is making the change",
    states.APPLIED: "The change is made, and its check is running",
    states.HELD: "The change is made, and the Executor {executor} holds it",
    states.ROLLING_BACK: "The change did not pass its check, and is being put back",
}
_NOT_MADE = {
    states.REFUSED: "The Executor refused the change", states.ROLLED_BACK: "The change was made, and put back again",
    # What the change itself says of these is a whole sentence already.
    states.DECLINED: "", states.EXPIRED: "",
}
_NOT_BEGUN = (states.REQUESTED, states.DRAFTED, states.SIGNED)
BLOCKED = "The change did not pass its check, and could not be put back"


async def ask(call: Call) -> Answer:
    return await asyncio.to_thread(_ask, call)


async def withdraw(call: Call) -> None:
    await asyncio.to_thread(_withdraw, call)


async def how_it_went(call: Call) -> Optional[Answer]:
    return await asyncio.to_thread(_look, call)


def _ask(call: Call) -> Answer:
    with get_db_session() as db:
        ticket = _ticket(db, call, lock=True)  # two of these calls for one step ask for one change
        change = _latest(db, call, ticket)
        if change is None or change.state in states.ENDED:
            change = _asked(db, call, ticket)
        said = _how_it_waits(db, change, ticket)
    raise NotYet(said)


def _withdraw(call: Call) -> None:
    """Take the change back while the Executor has not collected it. After that only the Executor knows what becomes of it."""
    with get_db_session() as db:
        found = _latest(db, call, _ticket(db, call))
        if found is None:
            return
        now = utc_now()
        change = change_in(db, call.workspace_id, found.id, now=now, lock=True)
        if change.state in _NOT_BEGUN and change.collected_at is None:
            decline(db, call.workspace_id, change.id, by=ACTOR, user_pk=None, now=now)


def _look(call: Call) -> Optional[Answer]:
    with get_db_session() as db:
        ticket = _ticket(db, call)
        found = _latest(db, call, ticket)
        if found is None:
            return None
        change = change_in(db, call.workspace_id, found.id, now=utc_now())
        state, detail, collected = change.state, change.outcome_detail or change.outcome_code or "", change.collected_at is not None
        said = _how_it_waits(db, change, ticket) if state in _WAITS else ""
        made = {"change": str(change.id), "signed-by": ", ".join(str(one.get("name") or "someone with no name") for one in change.signatures)}
    if state == states.VERIFIED:
        return made
    if state in _WAITS:
        raise NotYet(said)
    _ended(state, detail, collected)


def _ended(state: str, detail: str, collected: bool) -> NoReturn:
    """An approval that the Executor had collected before it ran out, or was taken back, may have been used."""
    if state == states.ROLLBACK_BLOCKED:
        raise CannotTell(_with(BLOCKED, detail))
    if collected and state in (states.EXPIRED, states.DECLINED):
        raise CannotTell(_with(_NOT_MADE[state], detail))
    raise NotMade(_with(_NOT_MADE[state], detail))


def _with(said: str, detail: str) -> str:
    return ". ".join(part for part in (said, detail.rstrip(".")) if part)


def _ticket(db: Session, call: Call, *, lock: bool = False) -> BoardTask:
    query = db.query(BoardTask).join(WorkflowRun, WorkflowRun.mission_id == BoardTask.orchestration_run_id).filter(
        WorkflowRun.id == call.run_id, WorkflowRun.workspace_id == call.workspace_id, BoardTask.workspace_id == call.workspace_id,
        BoardTask.source_type == "orchestration")
    found = (query.with_for_update(of=BoardTask) if lock else query).first()
    if found is None:
        raise CheckFailed(NO_TICKET)
    return found


def _latest(db: Session, call: Call, ticket: BoardTask) -> Optional[ChangeProposal]:
    """The change that this step asked for last. Its option on the ticket is the step's name, whoever started the run asked for it,
    and it is the step's own change in every part."""
    found = db.query(ChangeProposal).filter(
        ChangeProposal.workspace_id == call.workspace_id, ChangeProposal.task_id == ticket.id,
        ChangeProposal.asked["option"].astext == call.step, ChangeProposal.asked_by_user == _starter(db, call)).order_by(ChangeProposal.created_at.desc())
    return next((one for one in found if _is_it(one, call.inputs)), None)


def _is_it(change: ChangeProposal, given: Mapping[str, Any]) -> bool:
    asked, same = change.asked, ("template", "resource", "pass_if")
    return (change.executor_id == given["executor"] and all(asked[one] == given[one] for one in same)
            and asked["paths"] == list(given["paths"]) and asked["blast_radius"] == given["could_break"]
            and asked["window_seconds"] == _whole(given["window_seconds"])
            and _same_values(asked["params"], {one["name"]: str(one["value"]) for one in given["values"]}))


def _same_values(asked: Mapping[str, Any], given: Mapping[str, str]) -> bool:
    """``_params`` sends 007 as the number 7 where the Executor takes a number."""
    return asked.keys() == given.keys() and all(
        str(value) == given[name] or type(value) is int and WHOLE_NUMBER.fullmatch(given[name]) is not None and int(given[name]) == value
        for name, value in asked.items())


def _starter(db: Session, call: Call) -> Optional[int]:
    return db.query(WorkflowRun.started_by).filter(WorkflowRun.id == call.run_id).scalar()


def _asked(db: Session, call: Call, ticket: BoardTask) -> ChangeProposal:
    given, starter = call.inputs, _starter(db, call)
    if starter is None or not people.People(people.members_of(db, call.workspace_id), {}).may(starter, PERMISSION):
        raise CheckFailed(f"{people.name_of(db, starter)} started this run, and may not ask for a change")
    wanted = Ask(
        task_id=ticket.id, template=given["template"], params=_params(db, call), resource=given["resource"], paths=list(given["paths"]),
        pass_if=given["pass_if"], window_seconds=_whole(given["window_seconds"]), blast_radius=given["could_break"], option=call.step,
        executor_id=given["executor"])
    try:
        return ask_for_change(db, call.workspace_id, wanted, Asker(user_pk=starter), now=utc_now())
    except ChangeProblem as problem:
        raise CheckFailed(problem.message.rstrip(".")) from problem


def _params(db: Session, call: Call) -> Dict[str, Any]:
    """The values, each of the type that the Executor says it is. A file writes them all as text."""
    given: List[Mapping[str, Any]] = call.inputs["values"]
    found = next((one for one in active_executors(db, call.workspace_id, now=utc_now()) if one.executor_id == call.inputs["executor"]), None)
    template = template_named(found.hello if found is not None else None, call.inputs["template"]) or {"params": []}
    numbers = {one["name"] for one in template["params"] if one["type"] == "int"}
    return {one["name"]: int(one["value"]) if one["name"] in numbers and WHOLE_NUMBER.fullmatch(str(one["value"])) else one["value"] for one in given}


def _whole(number: float) -> Any:
    return int(number) if float(number).is_integer() else number


def _how_it_waits(db: Session, change: ChangeProposal, ticket: BoardTask) -> str:
    said = _WAITS[change.state].format(executor=change.executor_id, ticket=ticket_number(db, ticket) or ticket.id)
    executor = executor_named(db, change.workspace_id, change.executor_id) if change.state in (states.REQUESTED, states.SIGNED) else None
    if executor is not None and is_quiet(executor, utc_now()):
        said += f". It was last heard from at {executor.last_seen_at:%H:%M on %d %B} UTC"
    return said


SIGNED = Check(
    spec=CheckSpec(takes={
        "executor": "text", "template": "text", "values": {"list_of": {"name": "text", "value": "text"}}, "resource": "text",
        "paths": {"list_of": "text"}, "pass_if": "text", "window_seconds": "number", "could_break": "text"}, gives={"change": "text", "signed-by": "text"},
        changes=True, signed=True),
    title="Make a signed change", says="Have the Executor {executor} make the change {template} to {resource}, once people have signed it",
    do=ask, already=how_it_went, permission=PERMISSION, take_back=withdraw)
