"""Whether people have said yes, and still do.

An approval step has one card for each yes that it needs. It is counted when the cards are answered, and again just before
each change that rests on it (rule 5): a yes that was taken back or has run out, or whose giver may not give it any more, is
asked for again on a new card."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Mapping, Optional, Set, Tuple

from core.models.approval_grants import ApprovalGrant, GrantStatus
from core.services.approval_grants import is_authorising
from modules.policy.roles import workspace_has_permission
from services.workflow_engine import cards, journal, people, words
from services.workflow_engine.checks import CATALOGUE, SPECS
from services.workflow_engine.format import kinds
from services.workflow_engine.format.graph import changes
from services.workflow_engine.format.meaning import references
from services.workflow_engine.format.spec import REF, ROLES, Step
from services.workflow_engine.format.values import in_text, seconds
from services.workflow_engine.moving import Moving, Refused, StepFailed

VALID_FOR = "7d"
TOO_FEW = ". There are too few people here who may give it"


@dataclass(frozen=True)
class Slot:
    """One yes that is needed."""

    part: str
    number: int
    sources: Tuple[str, ...]
    asker_may: bool
    needs: Optional[str] = None


def go(moving: Moving, step: Step) -> None:
    """Count the answers, and let the run go on once every yes is there."""
    entry = moving.entry(step["id"])
    if entry.get("gave") and not _still_to_come(moving, step["id"]):
        # It was given, and all that rests on it is over. A yes that is gone since then has nothing left to hold up.
        for card in moving.cards(step["id"]):
            cards.close(card, "Nothing rests on it any more")
        moving.done(step["id"], entry["gave"])
        return
    missing = _missing(moving, step)
    if missing:
        _wait_for(moving, step, missing)
    else:
        _done(moving, step)


def _still_to_come(moving: Moving, approval: str) -> bool:
    """Whether a change that rests on this approval has still to be made."""
    return any(moving.state(one) not in journal.OVER for one in _resting_on(moving, approval))


def _done(moving: Moving, step: Step) -> None:
    entry = moving.entry(step["id"])
    # A later count changes who approved. When it was first approved stays, because steps may have used it.
    moving.done(step["id"], entry.get("gave") or {"at": moving.now.isoformat()}, approvals=[
        {"card": card.id, "by": cards.answered_by(card), "at": card.granted_at.isoformat(), "from": card.details["from"]}
        for card in _counted(moving, step)])


def _wait_for(moving: Moving, step: Step, missing: List[ApprovalGrant]) -> None:
    said_yes = _said_yes(moving, step)
    stuck = not _enough([cards.who_may(cards.people_for(moving.roles, card), card, said_yes) for card in missing])
    asked = [card.details["from"] for card in missing]
    each = list(dict.fromkeys(words.some(one, asked.count(one)) for one in asked))
    moving.waits(step["id"], f"Waiting for a yes from {words.listed(each)}{TOO_FEW if stuck else ''}", stuck=stuck)


def _enough(who_may: List[List[int]]) -> bool:
    """Whether each card can have a person of its own, when these may answer each."""
    given: Dict[int, int] = {}

    def give(card: int, asked: Set[int]) -> bool:
        for person in who_may[card]:
            if person not in asked:
                asked.add(person)
                if person not in given or give(given[person], asked):
                    given[person] = card
                    return True
        return False
    return all(give(card, set()) for card in range(len(who_may)))


# --- counting ---------------------------------------------------------------------------------------------------------

def _latest(moving: Moving, step: Step) -> Dict[Tuple[str, int], ApprovalGrant]:
    return {(card.details["part"], card.details["number"]): card for card in moving.cards(step["id"])}


def _slots(step: Step, latest: Mapping[Tuple[str, int], ApprovalGrant]) -> Iterator[Slot]:
    for part, source in enumerate(step["approval"]):
        for number in range(source.get("count", 1)):
            yield Slot(str(part), number, tuple(source["from"]), bool(source.get("requester_may_approve")))
    for (part, number), card in latest.items():
        if part == cards.PERMISSION:
            yield Slot(part, number, tuple(card.details["from"]), bool(card.details.get("asker_may")), card.details["needs"])


def _missing(moving: Moving, step: Step) -> List[ApprovalGrant]:
    """The open cards of this step, after opening one for each yes that is not there. Raises ``Refused`` at a no."""
    latest = _latest(moving, step)
    said_yes: Set[int] = set()
    missing = []
    for slot in _slots(step, latest):
        card = latest.get((slot.part, slot.number))
        if card is not None and card.status == GrantStatus.DENIED.value:
            who = people.name_of(moving.db, people.person_in(card.revoked_by))
            raise Refused(f"{who} said no: {card.details['reason']}" if card.details.get("reason") else f"{who} said no")
        by = _counts(moving, card, said_yes)
        if by is not None:
            said_yes.add(by)
        else:
            missing.append(card if cards.is_open(card) else _open(moving, step, slot))
    return missing


def _counts(moving: Moving, card: Optional[ApprovalGrant], said_yes: Set[int]) -> Optional[int]:
    """Who said this yes, if it still counts."""
    by = cards.answered_by(card) if card is not None else None
    if by is None or not is_authorising(card, now=moving.now):
        return None
    return by if cards.refusal(cards.people_for(moving.roles, card), card, by, said_yes) is None else None


def _counted(moving: Moving, step: Step) -> List[ApprovalGrant]:
    said_yes: Set[int] = set()
    found = []
    for card in _latest(moving, step).values():
        by = _counts(moving, card, said_yes)
        if by is not None:
            said_yes.add(by)
            found.append(card)
    return found


def _said_yes(moving: Moving, step: Step) -> Set[int]:
    return {by for by in map(cards.answered_by, _counted(moving, step)) if by is not None}


def _open(moving: Moving, step: Step, slot: Slot) -> ApprovalGrant:
    return moving.ask(
        step, cards.APPROVAL, list(slot.sources), part=slot.part, number=slot.number, asker_may=slot.asker_may, needs=slot.needs,
        covers=covers(moving, step["id"]), valid_for=seconds(step.get("valid_for", VALID_FOR)))


# --- what a yes is for ------------------------------------------------------------------------------------------------

def covers(moving: Moving, approval: str) -> List[Dict[str, Any]]:
    """Every outside change that rests on this approval, with its exact inputs. Code writes this list, so no text from a
    ticket or an agent can pass for part of it."""
    return [what(moving, moving.step(one)) for one in _resting_on(moving, approval)]


def _resting_on(moving: Moving, approval: str) -> List[str]:
    graph = moving.graph
    return [one for one in graph.order
            if approval in graph.before(one) and changes(graph.steps[one], SPECS) and "undoes" not in graph.steps[one]]


def what(moving: Moving, step: Step) -> Dict[str, Any]:
    """One change, in words and in its inputs. What a person does is given in the file's own words. What the file fills in is only
    named there and stands beside it as an input, because it may be the words of an agent or of a pull request."""
    if "check" not in step:
        used = dict.fromkeys(path for _, path in references(step["does"]))
        does = REF.sub(lambda found: f"[{words.path_in_words(found.group(1))}]", step["does"])
        return {"step": step["id"], "says": step["title"], "does": does, "inputs": {path: moving.filled(f"${{{path}}}") for path in used}}
    inputs = moving.filled(step.get("with", {}))
    says = CATALOGUE[step["check"]].in_words({name: in_text(value) for name, value in inputs.items()})
    return {"step": step["id"], "says": says, "inputs": inputs}


# --- just before a change ---------------------------------------------------------------------------------------------

def cleared(moving: Moving, step: Step) -> bool:
    """Whether this change may be made now (rule 5). If not, the step waits for what is missing. A step that puts another
    back is never held up."""
    if "undoes" in step:
        return True
    _windows_open(moving, step["id"])
    resting = _behind(moving, step["id"], "approval")
    if not resting and not step.get("without_approval"):  # its check only looked when the file was saved, and changes things now
        raise StepFailed("This changes something outside, and nobody has to approve it. Add an approval before it")
    for one in resting:
        approval = moving.step(one)
        missing = _missing(moving, approval)
        if missing:
            _wait_for(moving, approval, missing)
            moving.waits(step["id"], f"Waiting for {approval['title']} again")
            return False
        _same_as_approved(moving, approval, step)
    return not resting or _somebody_may(moving, resting[-1], step)


def _same_as_approved(moving: Moving, approval: Step, step: Step) -> None:
    """By its inputs. The words around them are ours, and a later release may say the same thing in another way."""
    now = _which(what(moving, step))
    for card in _counted(moving, approval):
        if now not in map(_which, card.details["covers"]):
            raise StepFailed("What it would do is not what was approved")


def _which(change: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    return change["step"], change["inputs"]


def rests_on(moving: Moving, step: Step) -> List[Dict[str, Any]]:
    """Each yes that this change is made on, for the record. It is written once, before the change, and stays as it is."""
    if "undoes" in step:
        return []
    return [{"approval": one, "card": card.id, "by": cards.answered_by(card), "at": card.granted_at.isoformat()}
            for one in _behind(moving, step["id"], "approval") for card in _counted(moving, moving.step(one))]


def lapsed(moving: Moving, step: Step) -> Optional[str]:
    """Why this change may not be made any more, or None. Unlike ``cleared``, it asks nobody for anything."""
    try:
        _windows_open(moving, step["id"])
    except StepFailed as late:
        return str(late)
    for one in _behind(moving, step["id"], "approval"):
        approval = moving.step(one)
        if not _stands(moving, approval):
            return f"{approval['title']} does not hold any more"
    return None


def _stands(moving: Moving, step: Step) -> bool:
    latest, said_yes = _latest(moving, step), set()
    for slot in _slots(step, latest):
        by = _counts(moving, latest.get((slot.part, slot.number)), said_yes)
        if by is None:
            return False
        said_yes.add(by)
    return True


def _windows_open(moving: Moving, step_id: str) -> None:
    for one in _behind(moving, step_id, "wait"):
        last = moving.step(one)["wait"].get("no_later_than")
        if last is not None and moving.now > kinds.as_time(moving.filled(last)):
            raise StepFailed(f"It is too late. {moving.step(one)['title']} ended at {words.moment(kinds.as_time(moving.filled(last)))}")


def _behind(moving: Moving, step_id: str, kind: str) -> List[str]:
    """The steps of ``kind`` that this one rests on. One that was followed by a change, and then by another of its kind, has
    done its work."""
    graph = moving.graph
    before = graph.before(step_id)
    found = [one for one in graph.order if one in before and kind in graph.steps[one] and moving.state(one) != journal.OFF]
    made = [one for one in before if changes(graph.steps[one], SPECS) and moving.state(one) == journal.DONE]
    return [one for one in found if not any(
        one in graph.before(change) and change in graph.before(later) for change in made for later in found)]


# --- whose permission it is (rule 7) ----------------------------------------------------------------------------------

def acts_for(moving: Moving, step: Step) -> Optional[int]:
    """The person whose permission this change is made with."""
    check = CATALOGUE[step["check"]]
    if check.permission is None:
        return None
    if "undoes" in step:
        return moving.entry(step["undoes"]).get("acts_for")
    may = people.People(moving.roles, {})
    resting = _behind(moving, step["id"], "approval")
    if not resting:
        if moving.run.started_by is None or not may.may(moving.run.started_by, check.permission):
            raise StepFailed(f"{people.name_of(moving.db, moving.run.started_by)} started this run, and may not do this")
        return moving.run.started_by
    said_yes = [by for one in resting for by in sorted(_said_yes(moving, moving.step(one)))]
    return next((by for by in said_yes if may.may(by, check.permission)), None)


def _somebody_may(moving: Moving, last: str, step: Step) -> bool:
    """Someone who said yes may make this change themselves. If nobody may, one more yes is asked for."""
    if "check" not in step or acts_for(moving, step) is not None:
        return True
    approval, permission = moving.step(last), str(CATALOGUE[step["check"]].permission)
    role = next(one for one in reversed(ROLES) if workspace_has_permission(one, permission))
    asker_may = any(one.get("requester_may_approve") for one in approval["approval"])
    card = _open(moving, approval, Slot(cards.PERMISSION, 0, (f"role:{role}",), asker_may, permission))
    _wait_for(moving, approval, [card])
    moving.waits(step["id"], f"Nobody who said yes may do this themselves. Waiting for a yes from {words.some(card.details['from'])}")
    return False
