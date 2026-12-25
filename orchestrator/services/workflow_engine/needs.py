"""PRD-320 US-104: what a person's workflows need from them, for Needs you.

Each open card is one row, for the people who may answer it and for nobody else. A wait that nobody can end is a row for every
owner and admin, who can change the people or stop the run. Without a person there are no rows: a server key answers no card."""
from __future__ import annotations

from typing import Any, Dict, Iterator, List, NamedTuple, Optional
from uuid import UUID

from sqlalchemy.orm import Session

from core.models.approval_grants import SUBJECT_WORKFLOW_STEP, ApprovalGrant, GrantStatus
from core.models.workflow_definitions import OPEN_STATES, WorkflowRun
from services.push.recipients import roles_by_person
from services.workflow_engine import answers, cards
from services.workflow_engine.format.spec import ROLES
from services.workflow_engine.people import People

SOURCE = "workflow"
WHY_STUCK = "workflow_stuck"
OPENS_MISSION = "mission"

Row = Dict[str, Any]


class Needs(NamedTuple):
    asks: List[Row]
    stuck: List[Row]


NOTHING = Needs([], [])


def of_person(db: Session, workspace_id: UUID, person: Optional[int]) -> Needs:
    """What waits for ``person``, newest first."""
    if person is None:
        return NOTHING
    runs = {run.id: run for run in db.query(WorkflowRun).filter(
        WorkflowRun.workspace_id == workspace_id, WorkflowRun.state.in_(OPEN_STATES), WorkflowRun.waiting_since.isnot(None))}
    if not runs:
        return NOTHING
    roles = roles_by_person(db, workspace_id, None)
    asks = [_ask(runs[UUID(card.details["run"])], card) for card in _open_cards(db, workspace_id)
            if UUID(card.details["run"]) in runs and _is_theirs(db, runs[UUID(card.details["run"])], card, roles, person)]
    admin = People(roles, {}).fits(person, f"role:{ROLES[1]}")
    return Needs(asks, [row for run in runs.values() for row in _stuck(run)] if admin else [])


def _open_cards(db: Session, workspace_id: UUID) -> List[ApprovalGrant]:
    return db.query(ApprovalGrant).filter(
        ApprovalGrant.workspace_id == workspace_id, ApprovalGrant.subject_type == SUBJECT_WORKFLOW_STEP,
        ApprovalGrant.status == GrantStatus.PENDING.value).order_by(ApprovalGrant.id.desc()).all()


def _is_theirs(db: Session, run: WorkflowRun, card: ApprovalGrant, roles: Any, person: int) -> bool:
    people = cards.people_for(roles, card)
    return (cards.refusal(people, card, person, ()) is None
            and cards.refusal(people, card, person, answers.said_yes(db, run, card)) is None)


def _ask(run: WorkflowRun, card: ApprovalGrant) -> Row:
    return {**_row(run, card.question_md, card.requested_at), "id": str(card.id)}


def _stuck(run: WorkflowRun) -> Iterator[Row]:
    for wait in run.waits:
        if wait.get("stuck"):
            yield {**_row(run, f"{wait['title']}: {run.about}", run.waiting_since), "id": f"{run.id}:{wait['step']}", "why": WHY_STUCK}


def _row(run: WorkflowRun, title: Optional[str], at: Any) -> Row:
    """A row opens the run. The Mission's id is there for a client that does not know workflows yet."""
    return {"source": SOURCE, "run_id": str(run.id), "title": title, "ticket_id": None, "number": None, "agent_name": None,
            "at": at.isoformat() if at is not None else None, "opens": OPENS_MISSION, "mission_id": str(run.mission_id),
            "mission_number": None, "mission_title": f"{run.title}: {run.about}"}
