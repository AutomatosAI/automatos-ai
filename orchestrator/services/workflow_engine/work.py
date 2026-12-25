"""A step that a person does. They get a card, do it, and say so, with the answers the step asks for.

When the step changes something outside, what it rests on can lapse while somebody is doing it. Then nobody but they can say
whether it was done, so they are asked, and only a no lets the run ask for what is missing."""
from __future__ import annotations

from typing import Optional

from core.models.approval_grants import ApprovalGrant, GrantStatus
from services.workflow_engine import approvals, cards, changed, people, words
from services.workflow_engine.checks import SPECS
from services.workflow_engine.format.graph import changes
from services.workflow_engine.format.spec import ROLES, Step
from services.workflow_engine.moving import Moving

NOBODY = ". Nobody here can"


def go(moving: Moving, step: Step) -> None:
    card = next(reversed(moving.cards(step["id"])), None)
    if card is not None and card.status == GrantStatus.DENIED.value:
        who = people.name_of(moving.db, people.person_in(card.revoked_by))
        moving.fails(step["id"], f"{who} could not do it: {card.details.get('reason') or 'no reason given'}")
    elif card is not None and card.status == GrantStatus.GRANTED.value and card.details["answer"] != cards.DID_NOT:
        _did(moving, step, card)
    elif cards.is_open(card):
        _still_open(moving, step, card)
    elif not changes(step, SPECS) or approvals.cleared(moving, step):
        _wait_for(moving, step, _ask(moving, step))


def _ask(moving: Moving, step: Step) -> ApprovalGrant:
    if changes(step, SPECS):
        moving.write(step["id"], rests_on=approvals.rests_on(moving, step))
    moving.write(step["id"], began=moving.entry(step["id"]).get("began") or moving.now.isoformat())
    return moving.ask(step, cards.WORK, step["people"], does=moving.filled(step["does"]), gives=step.get("gives", {}),
                      changes=step.get("changes", False))


def _still_open(moving: Moving, step: Step, card: ApprovalGrant) -> None:
    gone = approvals.lapsed(moving, step) if changes(step, SPECS) and card.details["sort"] == cards.WORK else None
    _wait_for(moving, step, card if gone is None else _was_it_done(moving, step, card, gone))


def _was_it_done(moving: Moving, step: Step, card: ApprovalGrant, gone: str) -> ApprovalGrant:
    cards.close(card, gone)
    asked = list(dict.fromkeys([*step["people"], f"role:{ROLES[1]}"]))
    return moving.ask(step, cards.ASK, asked, says=card.details["does"], gone=gone, gives=step.get("gives", {}))


def _wait_for(moving: Moving, step: Step, card: ApprovalGrant) -> None:
    stuck = not cards.who_may(cards.people_for(moving.roles, card), card, ())
    who, gone = words.some(card.details["from"]), card.details.get("gone")
    why = f"{gone}. Waiting for {who} to say whether it was done" if gone else f"Waiting for {who} to do it"
    moving.waits(step["id"], f"{why}{NOBODY if stuck else ''}", stuck=stuck)


def _did(moving: Moving, step: Step, card: ApprovalGrant) -> None:
    by: Optional[int] = people.person_in(card.granted_by)
    if changes(step, SPECS):
        changed.made(moving, step, by=by, gave=card.details.get("gave", {}), said_by_a_person=True)
        moving.looks.append(moving.now)  # an approval that was asked for again meanwhile has nothing left to hold up
    moving.done(step["id"], {**card.details.get("gave", {}), "by": people.name_of(moving.db, by)}, said_by=by)
