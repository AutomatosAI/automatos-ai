"""PRD-320 US-402 and US-403: start the runs whose time has come, or whose ticket has come into its column.

The clock looks here on each tick. What has been dealt with is kept on the row, and saved together with the runs that it started. So a
server that was down starts the last time it missed, once, and says that it is late; a ticket that came in meanwhile starts its run too. A
ticket that comes and goes again between two looks is not seen."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Mapping, Optional, Sequence
from uuid import UUID

from sqlalchemy.orm import Session

from config import config
from core.jobs.schedules import ON_TIME_SECONDS
from core.models.core import BoardTask
from core.models.workflow_definitions import OPEN_STATES, WorkflowDefinition, WorkflowRun, WorkflowStart
from services.changes.behind import behind_ticket
from services.ticket_numbers import ticket_number
from services.workflow_engine import by_itself, people, webhook_profiles
from services.workflow_engine.format import starting, times
from services.workflow_engine.format.errors import MissingFact
from services.workflow_engine.format.values import fill
from services.workflow_engine.start import Because, CannotStart, Starter, start

logger = logging.getLogger(__name__)

AN_HOUR = timedelta(hours=1)
LOST_SHOWN = 20
LOOK_EVERY = timedelta(seconds=60)  # so that a version saved since counts from the next minute
TICKETS_EVERY = timedelta(seconds=15)
AFTER_A_FAULT = timedelta(minutes=5)
NOT_AGAIN = "It is not tried again by itself. Move the ticket out of the column and back, or start the workflow by hand. This line stays for 7 days, also after a start by hand."
BROKE = "Something is wrong here that is not in the workflow, so it could not start. It is tried again every few minutes. The server's log says more."
TOO_MANY = "It started {many} runs in the last hour, which is the most that one workflow may start by itself. It goes on when there is room."


@dataclass
class _Look:
    """One look at one start that is on."""

    db: Session
    row: WorkflowStart
    found: WorkflowDefinition
    starts: by_itself.Starts
    now: datetime
    problems: List[str] = field(default_factory=list)
    # Tickets whose run could not start in this look. Each is told, also when it says what another one said.
    lost: List[Dict[str, Any]] = field(default_factory=list)
    started: List[UUID] = field(default_factory=list)


def to_look_at(db: Session) -> List[UUID]:
    rows = db.query(WorkflowStart.id).filter(WorkflowStart.turned_off_at.is_(None), WorkflowStart.look_again_at <= datetime.now(timezone.utc))
    return [row.id for row in rows.order_by(WorkflowStart.look_again_at)]


def look(db: Session, start_id: UUID, now: Optional[datetime] = None) -> List[UUID]:
    """The runs that it started."""
    row = db.query(WorkflowStart).filter(WorkflowStart.id == start_id, WorkflowStart.turned_off_at.is_(None)).with_for_update(skip_locked=True).first()
    if row is None:
        return []
    found = db.get(WorkflowDefinition, row.definition_id)
    one = _Look(db, row, found, by_itself.starts_of(db, found)[1], now or datetime.now(timezone.utc))
    if (why := stops(db, row, one.starts)) is not None:
        one.problems.append(why)
        row.looked_at, row.look_again_at = one.now, one.now + LOOK_EVERY  # what it missed while it could not start is not made up for
        if one.starts["by"] == starting.TICKET:
            row.seen = {**by_itself.seen(db, row.workspace_id, one.starts["column"]), by_itself.LOST: row.seen.get(by_itself.LOST, [])}
    elif row.sort == starting.SCHEDULE:
        _by_time(one)
    else:
        _by_ticket(one)
    if row.problem == BROKE:  # this look went through
        row.problem = row.problem_at = None
    say(db, row, found, one.problems, one.started, one.now, lost=[lost["why"] for lost in one.lost])
    db.commit()
    return one.started


def stops(db: Session, row: WorkflowStart, starts: by_itself.Starts) -> Optional[str]:
    """Why it starts nothing at all now. Once that is over, the page no longer says so."""
    why = by_itself.what_stops_it(db, row, starts)
    if why is None and row.stopped:
        row.problem = row.problem_at = None
    row.stopped = why is not None
    return why


def could_not(db: Session, start_id: UUID) -> None:
    """The look itself broke. Say so, and leave it alone for a while."""
    row = db.query(WorkflowStart).filter(WorkflowStart.id == start_id, WorkflowStart.turned_off_at.is_(None)).with_for_update().first()
    if row is None:
        return
    now = datetime.now(timezone.utc)
    row.look_again_at = now + AFTER_A_FAULT
    say(db, row, db.get(WorkflowDefinition, row.definition_id), [BROKE], [], now)
    db.commit()


def _by_time(one: _Look) -> None:
    at, zone = one.starts["at"], one.starts["zone"]
    slot = times.latest(at, zone, one.row.looked_at, one.now)
    if slot is not None and room(one.db, one.row, one.now, one.problems):
        late = (one.now - slot.at).total_seconds() > ON_TIME_SECONDS
        why = _start(one, {"schedule": {"time": slot.at.isoformat()}}, f"schedule:{slot.local}", {"planned": slot.at.isoformat(), "late": late})
        one.problems.extend([why] if why else [])
    one.row.looked_at = one.now
    one.row.look_again_at = min(times.following(at, zone, one.now).at, one.now + LOOK_EVERY)


def _by_ticket(one: _Look) -> None:
    here, before = by_itself.seen(one.db, one.row.workspace_id, one.starts["column"]), one.row.seen
    # A version that watches another column starts with what is in that one, as turning it on does.
    came_in = sorted(set(here["tickets"]) - set(before["tickets"])) if before.get("column") == here["column"] else []
    left, started = [], []
    for ticket_id in came_in:
        if not room(one.db, one.row, one.now, one.problems):
            left.append(ticket_id)
        elif not _under_way(one, ticket_id):
            ticket = one.db.get(BoardTask, ticket_id)
            knows = {"id": ticket_number(one.db, ticket) or str(ticket_id), "title": ticket.title}
            why = _start(one, {"ticket": knows}, None, {
                "ticket": ticket_id, "number": knows["id"], "column": one.starts["column"], "raised_by": behind_ticket(one.db, ticket)})
            if why is None:
                started.append(ticket_id)
            else:
                one.lost.append({"ticket": ticket_id, "at": one.now.isoformat(), "why": f"Ticket {knows['id']}: {why} {NOT_AGAIN}"})
    again = {*started, *(lost["ticket"] for lost in one.lost)}
    lost = [*(lost for lost in by_itself.still_lost(one.row, one.now) if lost["ticket"] not in again), *one.lost][-LOST_SHOWN:]
    now_seen = {**here, "tickets": [ticket for ticket in here["tickets"] if ticket not in left], by_itself.LOST: lost}
    if now_seen != before:
        one.row.seen = now_seen
    one.row.looked_at, one.row.look_again_at = one.now, one.now + TICKETS_EVERY


def _under_way(one: _Look, ticket_id: int) -> bool:
    """A run that this same ticket started is still open, so its coming back starts no second one beside it."""
    return one.db.query(WorkflowRun.id).filter(
        WorkflowRun.definition_id == one.found.id, WorkflowRun.state.in_(OPEN_STATES), WorkflowRun.because.contains({"ticket": ticket_id})).first() is not None


def _start(one: _Look, knows: Mapping[str, Any], key: Optional[str], why: Dict[str, Any]) -> Optional[str]:
    """Why it could not be started, or None."""
    if key is not None and with_key(one.db, one.found.id, key) is not None:
        return None
    try:
        one.started.append(begin(one.db, one.row, one.starts, knows, key, why).id)
    except CannotStart as problem:
        return str(problem)
    return None


def begin(
    db: Session,
    row: WorkflowStart,
    starts: by_itself.Starts,
    knows: Mapping[str, Any],
    key: Optional[str],
    why: Dict[str, Any],
    *,
    facts_schema: Optional[Mapping[str, Any]] = None,
    redact_fields: Sequence[str] = (),
) -> WorkflowRun:
    """Start one run in the name of whoever turned it on. Everything that is wrong is a ``CannotStart``."""
    try:
        facts = fill(starts.get("with", {}), knows)
    except MissingFact as problem:
        raise CannotStart(f"What came in is short of something: {problem}.") from problem
    if facts_schema:
        facts = webhook_profiles.scrub_json_facts(facts, facts_schema, redact_fields)
    return start(db, row.workspace_id, row.definition_id, facts, Starter(int(row.turned_on_by), str(row.turned_on_by)),
                 because=Because(row.id, key, {"by": row.sort, **why}))


def with_key(db: Session, definition_id: UUID, key: str) -> Optional[WorkflowRun]:
    return db.query(WorkflowRun).filter(WorkflowRun.definition_id == definition_id, WorkflowRun.start_key == key).first()


def room(db: Session, row: WorkflowStart, now: datetime, problems: List[str]) -> bool:
    """A loop, such as a workflow whose last step moves its ticket back, ends here."""
    db.flush()
    many = db.query(WorkflowRun.id).filter(WorkflowRun.start_id == row.id, WorkflowRun.started_at > now - AN_HOUR).count()
    if many < config.WORKFLOW_STARTS_PER_HOUR:
        return True
    if (said := TOO_MANY.format(many=many)) not in problems:
        problems.append(said)
    return False


def say(
    db: Session, row: WorkflowStart, found: WorkflowDefinition, problems: List[str], started: List[UUID], now: datetime, *, lost: Sequence[str] = (),
) -> None:
    """Keep why nothing started, and tell somebody once for each new reason, and of each ticket that was ``lost``."""
    said = " ".join(problems)
    told = [*lost, *([said] if said and said != row.problem else [])]
    if said:
        row.problem, row.problem_at = said, now
    elif started:
        row.problem = row.problem_at = None
    if told:
        _tell(db, row, found, " ".join(told))


def _tell(db: Session, row: WorkflowStart, found: WorkflowDefinition, said: str) -> None:
    members = people.members_of(db, row.workspace_id)
    told = [row.turned_on_by] if row.turned_on_by in members.roles else [
        one for one in members.roles if people.People(members, {}).may(one, by_itself.MANAGE)]
    people.put_in_the_bell(db, row.workspace_id, told, event="workflow_not_started", link=("workflow", found.id),
                           title=f"{found.title} did not start by itself", message=said)
