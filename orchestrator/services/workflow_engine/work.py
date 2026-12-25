"""A step that a person does. They get a card, do it, and say so, with the answers the step asks for."""
from __future__ import annotations

from core.models.approval_grants import GrantStatus
from services.workflow_engine import approvals, cards, people, words
from services.workflow_engine.format.graph import changes
from services.workflow_engine.checks import SPECS
from services.workflow_engine.format.spec import Step
from services.workflow_engine.moving import Moving

HELD = "what it rests on has to be approved again"


def go(moving: Moving, step: Step) -> None:
    card = next(reversed(moving.cards(step["id"])), None)
    if card is not None and card.status == GrantStatus.GRANTED.value:
        by = people.person_in(card.granted_by)
        moving.done(step["id"], {**card.details.get("gave", {}), "by": people.name_of(moving.db, by)}, said_by=by)
    elif card is not None and card.status == GrantStatus.DENIED.value:
        who = people.name_of(moving.db, people.person_in(card.revoked_by))
        moving.fails(step["id"], f"{who} could not do it: {card.details.get('reason') or 'no reason given'}")
    elif changes(step, SPECS) and not approvals.cleared(moving, step):
        if card is not None:
            cards.close(card, HELD)
    else:
        _ask(moving, step, card if cards.is_open(card) else None)


def _ask(moving: Moving, step: Step, card: object) -> None:
    if card is None:
        card = moving.ask(step, cards.WORK, step["people"], does=moving.filled(step["does"]), gives=step.get("gives", {}),
                          changes=step.get("changes", False))
    nobody = not cards.who_may(cards.people_for(moving.roles, card), card, ())
    moving.waits(step["id"], f"Waiting for {words.some(step['people'])} to do it", stuck=nobody)
