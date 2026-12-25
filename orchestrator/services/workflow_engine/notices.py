"""Tell people about a run: each person who may answer a card when it opens, once more after a day, and whoever started the
run when it ends. Sent after the run is saved, so nobody is told of something that did not happen."""
from __future__ import annotations

import logging
from datetime import timedelta
from typing import TYPE_CHECKING, Any, Callable, Iterator, Tuple
from uuid import UUID

from sqlalchemy.orm import Session

from config import config
from core.models.approval_grants import ApprovalGrant
from core.models.workflow_definitions import FAILED, FINISHED, WorkflowRun
from core.services.notification_dispatcher import NotificationDispatcher
from services.push.recipients import roles_by_person
from services.workflow_engine import answers, cards, journal
from services.workflow_engine.moving import Moving

if TYPE_CHECKING:
    from services.workflow_engine.move import Moved

logger = logging.getLogger(__name__)

LINK = "workflow_run"
ENDED = {FINISHED: "mission_completed", FAILED: "mission_failed"}
TITLES = {cards.APPROVAL: "Your approval is needed", cards.WORK: "A step is yours to do", cards.ASK: "Did this happen?"}


def remind(moving: Moving) -> None:
    """Tell again, once, about a card that has been open for a day."""
    wait = timedelta(seconds=config.WORKFLOW_REMIND_AFTER_SECONDS)
    waiting = [one for one in moving.graph.order if moving.state(one) == journal.WAITING]
    for card in cards.cards_of(moving.db, moving.run, waiting):
        if not cards.is_open(card) or card.details.get("reminded"):
            continue
        due = journal.moment(card.details["opened"]) + wait
        if moving.now < due:
            moving.looks.append(due)
        else:
            card.details = {**card.details, "reminded": moving.now.isoformat()}
            moving.tell.append(card)


async def send(open_session: Callable[[], Session], moved: "Moved") -> None:
    if not moved.tell and moved.ended is None:
        return
    db = open_session()
    try:
        for workspace_id, person, notice in [*_of_cards(db, moved), *_of_the_end(db, moved)]:
            await NotificationDispatcher(db, workspace_id).dispatch(user_id=person, link_type=LINK, **notice)
        db.commit()
    except Exception:  # noqa: BLE001 -- the run is saved, and Needs you shows the card; the notice is what is lost
        logger.exception("[workflows] people could not be told about a run")
        db.rollback()
    finally:
        db.close()


Notice = Tuple[UUID, int, dict]


def _of_cards(db: Session, moved: "Moved") -> Iterator[Notice]:
    for card in db.query(ApprovalGrant).filter(ApprovalGrant.id.in_(moved.tell)) if moved.tell else ():
        run = db.get(WorkflowRun, UUID(card.details["run"]))
        people = cards.people_for(roles_by_person(db, card.workspace_id, None), card)
        for person in cards.who_may(people, card, answers.said_yes(db, run, card)):
            yield card.workspace_id, person, {
                "event_type": "approval_pending", "title": TITLES[card.details["sort"]], "message": card.question_md,
                "link_id": str(run.id), "status": "action_required"}


def _of_the_end(db: Session, moved: "Moved") -> Iterator[Notice]:
    run: Any = db.get(WorkflowRun, moved.ended) if moved.ended is not None else None
    if run is not None and run.state in ENDED and run.started_by is not None:
        yield run.workspace_id, run.started_by, {
            "event_type": ENDED[run.state], "title": f"{run.title}: {run.about}", "message": run.outcome, "link_id": str(run.id),
            "status": "ok" if run.state == FINISHED else "error"}
