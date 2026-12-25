"""Tell people about a run: each person who may answer a card when it opens, and once more after a day; a stand-in when they are
named; whoever was asked to do something that is not wanted any more; and whoever started the run when it ends, unless they
stopped it. Sent after the run is saved, so nobody is told of something that did not happen."""
from __future__ import annotations

import logging
from datetime import timedelta
from typing import TYPE_CHECKING, Any, Callable, Iterator, List, Optional, Tuple
from uuid import UUID

from sqlalchemy.orm import Session

from config import config
from core.models.approval_grants import ApprovalGrant
from core.models.workflow_definitions import FAILED, FINISHED, STOPPED, WorkflowRun
from core.services.notification_dispatcher import NotificationDispatcher
from core.services.notification_once import one_notice_each
from services.workflow_engine import answers, cards, ends, journal
from services.workflow_engine.moving import Moving
from services.workflow_engine.people import members_of

if TYPE_CHECKING:
    from services.workflow_engine.move import Moved

logger = logging.getLogger(__name__)

LINK = "workflow_run"
# The event that a person's notification settings know, and how the notice is marked.
ENDED = {FINISHED: ("mission_complete", "ok"), FAILED: ("mission_failed", "error"), STOPPED: ("mission_failed", "warning")}
TITLES = {cards.APPROVAL: "Your approval is needed", cards.WORK: "A step is yours to do", cards.ASK: "Did this happen?"}
CALLED_OFF = "Not needed any more. Do not start it. If you already did, tell whoever started the run"


def remind(moving: Moving) -> None:
    """Tell a stand-in that they were named, and everyone again, once, about a card that has been open for a day."""
    wait = timedelta(seconds=config.WORKFLOW_REMIND_AFTER_SECONDS)
    waiting = [one for one in moving.graph.order if moving.state(one) == journal.WAITING]
    for card in cards.cards_of(moving.db, moving.run, waiting):
        if not cards.is_open(card):
            continue
        named = card.details.get("stand_in")
        if named and not named.get("told"):
            card.details = {**card.details, "stand_in": {**named, "told": True}}
            moving.stand_ins.append(card)
        if card.details.get("reminded"):
            continue
        due = journal.moment(card.details["opened"]) + wait
        if moving.now < due:
            moving.looks.append(due)
        else:
            card.details = {**card.details, "reminded": moving.now.isoformat()}
            moving.tell.append(card)


async def send(open_session: Callable[[], Session], moved: "Moved") -> None:
    if not (moved.tell or moved.stand_ins or moved.called_off or moved.ended):
        return
    ended_target: Optional[Tuple[UUID, UUID]] = None
    db = open_session()
    try:
        if moved.ended is not None:
            ended_run = db.get(WorkflowRun, moved.ended)
            if ended_run is not None:
                ended_target = (ended_run.workspace_id, ended_run.id)
        for about in [*_of_cards(db, moved), *_of_the_end(db, moved)]:
            with one_notice_each():  # a channel that the whole workspace shares hears of one card once, not once a person
                for workspace_id, person, notice in about:
                    await NotificationDispatcher(db, workspace_id).dispatch(user_id=person, link_type=LINK, **notice)
        db.commit()
    except Exception:  # noqa: BLE001 -- the run is saved, and Needs you shows the card; the notice is what is lost
        logger.exception("[workflows] people could not be told about a run")
        db.rollback()
    finally:
        db.close()
    if ended_target is not None:
        await ends.cleanup_run_sandboxes(*ended_target)


Notice = Tuple[UUID, int, dict]


def _of_cards(db: Session, moved: "Moved") -> Iterator[List[Notice]]:
    """One list for each card: everyone who is told about it."""
    ids = {*moved.tell, *moved.stand_ins, *moved.called_off}
    for card in db.query(ApprovalGrant).filter(ApprovalGrant.id.in_(ids)).order_by(ApprovalGrant.id) if ids else ():
        run = db.get(WorkflowRun, UUID(card.details["run"]))
        people = cards.people_for(members_of(db, card.workspace_id), card)
        may = cards.who_may(people, card, answers.said_yes(db, run, card))
        if card.id not in {*moved.tell, *moved.called_off}:
            may = [person for person in may if person == card.details["stand_in"]["person"]]
        # A phone shows a fixed line for the event and not the title, so what is off never goes out as something that waits.
        event, title, status = (("mission_failed", CALLED_OFF, "warning") if card.id in moved.called_off
                                else ("approval_pending", TITLES[card.details["sort"]], "action_required"))
        yield [(card.workspace_id, person, {"event_type": event, "title": title, "message": card.question_md,
                                            "link_id": str(run.id), "status": status}) for person in may]


def _of_the_end(db: Session, moved: "Moved") -> Iterator[List[Notice]]:
    run: Any = db.get(WorkflowRun, moved.ended) if moved.ended is not None else None
    if run is None or run.started_by is None or moved.by == run.started_by:
        return
    event, status = ENDED[run.state]
    yield [(run.workspace_id, run.started_by, {"event_type": event, "title": f"{run.title}: {run.about}", "message": run.outcome,
                                               "link_id": str(run.id), "status": status})]
