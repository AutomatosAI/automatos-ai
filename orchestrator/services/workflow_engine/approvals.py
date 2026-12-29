"""Whether people have said yes, and still do.

An approval step has one card for each yes that it needs. It is counted when the cards are answered, and again just before
each change that rests on it (rule 5): a yes that was taken back or has run out, or whose giver may not give it any more, is
asked for again on a new card."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Set, Tuple, Union

from config import config
from core.models.approval_grants import ApprovalGrant, GrantStatus
from core.services.approval_grants import is_authorising
from modules.policy.roles import workspace_has_permission
from services.workflow_engine import again, by_ticket, cards, journal, people, repeat, standing, words
from services.workflow_engine.approval_independence import (
    APPROVAL_MODE_HITL,
    APPROVAL_MODE_INDEPENDENT,
    classify_step_sensitivity,
    is_org_locked,
    pdlc_risk_sensitivity,
    resolve_slot_independence,
    stricter_sensitivity,
)
from services.workflow_engine.format.asks import asks, rules_of, tickets_of
from services.workflow_engine.format.graph import signed
from services.workflow_engine.format.meaning import references
from services.workflow_engine.format.spec import REF, ROLES, Step
from services.workflow_engine.format.values import in_text, seconds
from services.workflow_engine.moving import Moving, Refused, StepFailed

VALID_FOR = "7d"
Other = Union[by_ticket.Said, standing.Stands]
TOO_FEW = ". There are too few people here who may give it"


@dataclass(frozen=True)
class Slot:
    """One yes that is needed."""

    part: str
    number: int
    sources: Tuple[str, ...]
    asker_may: bool
    needs: Optional[str] = None
    approval_mode: str = APPROVAL_MODE_INDEPENDENT
    org_lock_enforced: bool = False
    step_sensitivity: str = "standard"
    policy_at_time: Optional[str] = None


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
    short = [one for one in _others(moving, step) if one.why is not None]
    if missing or short:
        _wait_for(moving, step, missing, short)
    else:
        _done(moving, step)


def _blocked_standing_givers(moving: Moving, step: Step) -> Set[int]:
    """Under an active org lock, a standing rule turned on by a run asker cannot satisfy the step alone."""
    snap = cards.policy_snapshot_for_run(moving.db, moving.run)
    sensitivity = stricter_sensitivity(
        classify_step_sensitivity(moving.body, step, moving.checks, filled_inputs=_filled_inputs_for(moving)),
        pdlc_risk_sensitivity(moving.run.record),
    )
    if not is_org_locked(sensitivity, snap["org_lock"]):
        return set()
    return set(cards.askers_of(moving.db, moving.run))


def _others(moving: Moving, step: Step, seconds: Optional[float] = None) -> List[Other]:
    """What says yes in place of a person: each ticket, read again if its last reading is older than ``seconds``, and each rule."""
    covered = covers(moving, step["id"])
    blocked = _blocked_standing_givers(moving, step)
    return [*by_ticket.said(moving, step, covered, seconds=seconds), *standing.said(moving, step, covered, blocked_givers=blocked)]


def _still_to_come(moving: Moving, approval: str) -> bool:
    """Whether a change that rests on this approval has still to be made."""
    return any(moving.state(one) not in journal.OVER for one in _resting_on(moving, approval))


def _approval_record(card: ApprovalGrant) -> Dict[str, Any]:
    record: Dict[str, Any] = {
        "card": card.id,
        "by": cards.answered_by(card),
        "at": card.granted_at.isoformat(),
        "from": card.details["from"],
        "approval_mode": card.details.get("approval_mode") or (
            APPROVAL_MODE_HITL if card.details.get("asker_may") else APPROVAL_MODE_INDEPENDENT
        ),
        "self_approved": bool(card.details.get("self_approved")),
        "policy_at_time": card.details.get("policy_at_time"),
        "org_lock_enforced": bool(card.details.get("org_lock_enforced")),
    }
    if card.details.get("step_sensitivity"):
        record["step_sensitivity"] = card.details["step_sensitivity"]
    return record


def _done(moving: Moving, step: Step) -> None:
    entry = moving.entry(step["id"])
    # A later count changes who approved. When it was first approved stays, because steps may have used it.
    moving.done(step["id"], entry.get("gave") or {"at": moving.now.isoformat()}, approvals=[
        _approval_record(card) for card in _counted(moving, step)])


def _wait_for(moving: Moving, step: Step, missing: Sequence[ApprovalGrant], short: Sequence[Other] = ()) -> None:
    said_yes = _said_yes(moving, step) | standing.givers(moving, [step["id"]])
    stuck = not _enough([cards.who_may(cards.people_for(moving.members, card), card, said_yes) for card in missing])
    asked = [card.details["from"] for card in missing]
    each = list(dict.fromkeys(words.some(one, asked.count(one)) for one in asked))
    why = [f"Waiting for a yes from {words.listed(each)}{TOO_FEW if stuck else ''}"] if missing else []
    moving.waits(step["id"], ". ".join([*why, *(one.waiting for one in short)]), stuck=stuck or any(one.stuck for one in short))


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


def _filled_inputs_for(moving: Moving):
    def _resolve(target: Mapping[str, Any]) -> Mapping[str, Any]:
        raw = target.get("with")
        if not isinstance(raw, Mapping):
            return {}
        resolved: Dict[str, Any] = {}
        for key, val in raw.items():
            try:
                resolved[key] = moving.filled(val)
            except (LookupError, TypeError, ValueError):
                resolved[key] = val
        return resolved

    return _resolve


def _slots(moving: Moving, step: Step, latest: Mapping[Tuple[str, int], ApprovalGrant]) -> Iterator[Slot]:
    snap = cards.policy_snapshot_for_run(moving.db, moving.run)
    resolver = _filled_inputs_for(moving)
    risk_tier = pdlc_risk_sensitivity(moving.run.record)
    for ask in asks(step["approval"]):
        decision = resolve_slot_independence(
            moving.body,
            step,
            explicit_asker_may=ask.asker_may if ask.explicit else None,
            workspace_policy=snap["policy"],
            has_explicit_policy=not snap["is_default"],
            checks=moving.checks,
            org_lock=snap["org_lock"],
            filled_inputs=resolver,
            extra_sensitivity=risk_tier,
        )
        for number in range(ask.count):
            yield Slot(
                ask.part,
                number,
                ask.who,
                decision.asker_may,
                approval_mode=decision.approval_mode,
                org_lock_enforced=decision.org_lock_enforced,
                step_sensitivity=decision.step_sensitivity,
                policy_at_time=decision.policy_at_time,
            )
    for (part, number), card in latest.items():
        if part == cards.PERMISSION:
            base = str(card.details.get("step_sensitivity") or classify_step_sensitivity(
                moving.body, step, moving.checks, filled_inputs=resolver,
            ))
            sensitivity = stricter_sensitivity(base, risk_tier)
            locked = is_org_locked(sensitivity, snap["org_lock"])
            asker_may = False if locked else bool(card.details.get("asker_may"))
            yield Slot(
                part,
                number,
                tuple(card.details["from"]),
                asker_may,
                card.details["needs"],
                approval_mode=APPROVAL_MODE_HITL if asker_may else APPROVAL_MODE_INDEPENDENT,
                org_lock_enforced=bool(card.details.get("org_lock_enforced")) or locked,
                step_sensitivity=sensitivity,
                policy_at_time=card.details.get("policy_at_time") or snap["policy"],
            )


def _missing(moving: Moving, step: Step) -> List[ApprovalGrant]:
    """The open cards of this step, after opening one for each yes that is not there. Raises ``Refused`` at a no."""
    latest = _latest(moving, step)
    said_yes = standing.givers(moving, [step["id"]])
    missing = []
    for slot in _slots(moving, step, latest):
        card = latest.get((slot.part, slot.number))
        if card is not None and card.status == GrantStatus.DENIED.value:
            who = people.name_of(moving.db, people.person_in(card.revoked_by))
            raise Refused(f"{who} said no: {card.details['reason']}" if card.details.get("reason") else f"{who} said no")
        by = _counts(moving, card, said_yes, asker_may=slot.asker_may)
        if by is not None:
            said_yes.add(by)
        elif cards.is_open(card):
            if card.details.get("asker_may") and not slot.asker_may:
                cards.close(card, "Organisation approval policy tightened")
                missing.append(_open(moving, step, slot))
            else:
                missing.append(card)
        else:
            missing.append(_open(moving, step, slot))
    return missing


def _counts(
    moving: Moving, card: Optional[ApprovalGrant], said_yes: Set[int], *, asker_may: Optional[bool] = None,
) -> Optional[int]:
    """Who said this yes, if it still counts."""
    by = cards.answered_by(card) if card is not None else None
    if by is None or not is_authorising(card, now=moving.now):
        return None
    if asker_may is False and by in (card.details.get("askers") or ()):
        return None
    return by if cards.refusal(cards.people_for(moving.members, card), card, by, said_yes) is None else None


def _counted(moving: Moving, step: Step) -> List[ApprovalGrant]:
    latest = _latest(moving, step)
    said_yes = standing.givers(moving, [step["id"]])
    found = []
    for slot in _slots(moving, step, latest):
        card = latest.get((slot.part, slot.number))
        by = _counts(moving, card, said_yes, asker_may=slot.asker_may)
        if by is not None and card is not None:
            said_yes.add(by)
            found.append(card)
    return found


def _said_yes(moving: Moving, step: Step) -> Set[int]:
    return {by for by in map(cards.answered_by, _counted(moving, step)) if by is not None}


def _open(moving: Moving, step: Step, slot: Slot) -> ApprovalGrant:
    return moving.ask(
        step, cards.APPROVAL, list(slot.sources), part=slot.part, number=slot.number, asker_may=slot.asker_may, needs=slot.needs,
        covers=covers(moving, step["id"]), valid_for=seconds(step.get("valid_for", VALID_FOR)),
        rules=rules_of(step["approval"]), approval_mode=slot.approval_mode, org_lock_enforced=slot.org_lock_enforced,
        step_sensitivity=slot.step_sensitivity,
        **({"policy_at_time": slot.policy_at_time} if slot.policy_at_time else {}))


# --- what a yes is for ------------------------------------------------------------------------------------------------

def covers(moving: Moving, approval: str) -> List[Dict[str, Any]]:
    """Every outside change that rests on this approval, with its exact inputs. Code writes this list, so no text from a
    ticket or an agent can pass for part of it."""
    return [what(moving, moving.step(one)) for one in _resting_on(moving, approval)]


def _resting_on(moving: Moving, approval: str) -> List[str]:
    graph = moving.graph
    return [one for one in graph.order
            if approval in graph.before(one) and moving.changes(graph.steps[one]) and "undoes" not in graph.steps[one]]


def _repeat_outer_refs(moving: Moving, step: Step) -> Dict[str, Any]:
    outer_refs: Dict[str, Any] = {}
    inner_ids = {one["id"] for one in step["repeat"]["body"]}
    for inner in step["repeat"]["body"]:
        if not moving.changes(inner):
            continue
        vals = (inner.get("with") or {}).values() if "check" in inner else (inner.get("does", ""), inner.get("sandbox") or {})
        for val in vals:
            for _, path in references(val):
                root = path.split(".")[0]
                if root not in inner_ids and root not in repeat.LOOP_CONTEXT:
                    outer_refs[path] = moving.filled(f"${{{path}}}")
    return outer_refs


def what(moving: Moving, step: Step) -> Dict[str, Any]:
    """One change, in words and in its inputs. What a person does is given in the file's own words. What the file fills in is only
    named there and stands beside it as an input, because it may be the words of an agent or of a pull request."""
    if "repeat" in step:
        return {"step": step["id"], "says": step["title"], "inputs": _repeat_outer_refs(moving, step)}
    if "check" not in step:
        used = dict.fromkeys(
            path
            for _, path in (*references(step["does"]), *references(step.get("sandbox") or {}))
        )
        does = REF.sub(lambda found: f"[{words.path_in_words(found.group(1))}]", step["does"])
        inputs = {path: moving.filled(f"${{{path}}}", step["id"]) for path in used}
        if isinstance(step.get("sandbox"), Mapping):
            sbx = step["sandbox"]
            inputs["sandbox.app"] = moving.filled(sbx["app"], step["id"])
            if sbx.get("branch"):
                inputs["sandbox.branch"] = moving.filled(sbx["branch"], step["id"])
        return {"step": step["id"], "says": step["title"], "does": does, "inputs": inputs}
    inputs = moving.filled(step.get("with", {}), step["id"])
    says = moving.checks[step["check"]].in_words({name: in_text(value) for name, value in inputs.items()})
    return {"step": step["id"], "says": says, "inputs": inputs}


# --- just before a change ---------------------------------------------------------------------------------------------

def cleared(moving: Moving, step: Step) -> bool:
    """Whether this change may be made now (rule 5). If not, the step waits for what is missing. A step that puts another
    back is never held up."""
    if "undoes" in step:
        return True
    now = again.look(moving, step, _behind(moving, step["id"], "wait"), config.WORKFLOW_FRESH_SECONDS)
    if now.late:
        raise StepFailed(now.late)
    resting = _behind(moving, step["id"], "approval")
    if now.wait:
        if now.opens is None:  # it is being read: the tickets too, or by turns each would be too old for the other
            _others_say_yes(moving, step, resting)
        moving.waits(step["id"], now.wait, look=now.opens)
        return False
    if not resting and not step.get("without_approval") and not signed(step, moving.checks):  # its check only looked when the file was saved, and changes things now
        raise StepFailed("This changes something outside, and nobody has to approve it. Add an approval before it")
    for one in resting:
        approval = moving.step(one)
        missing = _missing(moving, approval)
        if missing:
            _wait_for(moving, approval, missing)
            moving.waits(step["id"], f"Waiting for {approval['title']} again")
            return False
        _same_as_approved(moving, approval, step)
    return _others_say_yes(moving, step, resting) and (not resting or _somebody_may(moving, resting[-1], step))


def _others_say_yes(moving: Moving, step: Step, resting: List[str]) -> bool:
    """Whether each rule that this change rests on says yes now, and each ticket did a moment ago. All tickets are read at once."""
    found = [(moving.step(one), said) for one in resting for said in _others(moving, moving.step(one), config.WORKFLOW_FRESH_SECONDS)]
    short = [(approval, said) for approval, said in found if said.why is not None and not said.pending]
    for approval, _ in short:
        _wait_for(moving, approval, (), [said for other, said in short if other is approval])
    if short:
        moving.waits(step["id"], f"Waiting for {short[0][0]['title']} again")
    elif any(said.pending for _, said in found):
        moving.waits(step["id"], f"Reading again what {words.listed([approval['title'] for approval, said in found if said.pending])} rests on")
    return not short and not any(said.pending for _, said in found)


def _same_as_approved(moving: Moving, approval: Step, step: Step) -> None:
    """By its inputs. The words around them are ours, and a later release may say the same thing in another way."""
    parsed = repeat.parse_attempt_key(step["id"])
    target = moving.step(parsed[0]) if parsed is not None else step
    now = _which(what(moving, target))
    for card in _counted(moving, approval):
        if now not in map(_which, card.details["covers"]):
            raise StepFailed("What it would do is not what was approved")


def _which(change: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    return change["step"], change["inputs"]


def rests_on(moving: Moving, step: Step) -> List[Dict[str, Any]]:
    """Each yes that this change is made on, and all that was read again for it. It is written once, before the change,
    and stays as it is."""
    if "undoes" in step:
        return []
    resting = _behind(moving, step["id"], "approval")
    return [*({"approval": one, "card": card.id, "by": cards.answered_by(card), "at": card.granted_at.isoformat()}
              for one in resting for card in _counted(moving, moving.step(one))),
            *(other for one in resting for kept in (by_ticket.kept, standing.kept) for other in kept(moving, moving.step(one))),
            *again.kept(moving, step, _behind(moving, step["id"], "wait"))]


def lapsed(moving: Moving, step: Step) -> Optional[str]:
    """Why this change may not be made any more, or None. Unlike ``cleared``, it asks nobody for anything."""
    seconds, windows = config.WORKFLOW_LOOK_AGAIN_SECONDS, _behind(moving, step["id"], "wait")
    now = again.look(moving, step, windows, seconds)
    if now.late is None:  # a system that does not answer now changes nothing about what it said last
        now = again.by_the_last(moving, step, windows)
    if now.late or now.wait:
        return now.late or now.wait
    for one in _behind(moving, step["id"], "approval"):
        approval = moving.step(one)
        by_ticket.said(moving, approval, covers(moving, one), seconds=seconds)
        gone = [said.why for said in by_ticket.last_said(moving, approval) if said.why and said.reading and not said.reading.says_nothing]
        gone += [said.why for said in standing.said(moving, approval, covers(moving, one), blocked_givers=_blocked_standing_givers(moving, approval)) if said.why]
        if gone or not _stands(moving, approval):
            return ". ".join([f"{approval['title']} does not hold any more", *gone])
    return None


def _stands(moving: Moving, step: Step) -> bool:
    latest, said_yes = _latest(moving, step), standing.givers(moving, [step["id"]])
    for slot in _slots(moving, step, latest):
        card = latest.get((slot.part, slot.number))
        by = _counts(moving, card, said_yes, asker_may=slot.asker_may)
        if card is None or by is None:
            return False
        if card.expires_at is not None:
            moving.looks.append(card.expires_at)
        said_yes.add(by)
    return True


def _behind(moving: Moving, step_id: str, kind: str) -> List[str]:
    graph = moving.graph
    outer = repeat.outer_id(step_id)
    ran = [one for one in graph.order if moving.state(one) != journal.OFF]
    return graph.resting_on(outer, kind, ran, [one for one in ran if moving.changes(graph.steps[one]) and moving.state(one) == journal.DONE])


# --- whose permission it is (rule 7) ----------------------------------------------------------------------------------

def acts_for(moving: Moving, step: Step) -> Optional[int]:
    """The person whose permission this change is made with."""
    check = moving.checks[step["check"]]
    if check.permission is None:
        return None
    if "undoes" in step:
        return moving.entry(step["undoes"]).get("acts_for")
    starter, resting = moving.run.started_by, _behind(moving, step["id"], "approval")
    if not resting:
        if _first_who_may(moving, [starter], check.permission) is None:
            raise StepFailed(f"{people.name_of(moving.db, starter)} started this run, and may not do this")
        return starter
    said_yes: List[Optional[int]] = [by for one in resting for by in sorted(_said_yes(moving, moving.step(one)))]
    for one in resting:
        allowed_givers = standing.givers(moving, [one]) - _blocked_standing_givers(moving, moving.step(one))
        said_yes.extend(sorted(allowed_givers))  # a rule is the yes of whoever turned it on (unless org-locked as asker)
    if not any(said_yes) and any(tickets_of(moving.step(one)["approval"]) for one in resting):  # a ticket is nobody here
        said_yes = [starter]
    return _first_who_may(moving, said_yes, check.permission)


def _first_who_may(moving: Moving, some: Sequence[Optional[int]], permission: str) -> Optional[int]:
    may = people.People(moving.members, {})
    return next((one for one in some if one is not None and may.may(one, permission)), None)


def _somebody_may(moving: Moving, last: str, step: Step) -> bool:
    """Someone who said yes may make this change themselves. If nobody may, one more yes is asked for."""
    if "check" not in step or acts_for(moving, step) is not None:
        return True
    approval, permission = moving.step(last), str(moving.checks[step["check"]].permission)
    role = next(one for one in reversed(ROLES) if workspace_has_permission(one, permission))
    snap = cards.policy_snapshot_for_run(moving.db, moving.run)
    resolver = _filled_inputs_for(moving)
    risk_tier = pdlc_risk_sensitivity(moving.run.record)
    approval_tier = classify_step_sensitivity(moving.body, approval, moving.checks, filled_inputs=resolver)
    step_tier = classify_step_sensitivity(None, step, moving.checks, filled_inputs=resolver)
    combined_tier = stricter_sensitivity(stricter_sensitivity(approval_tier, step_tier), risk_tier)
    decisions = [
        resolve_slot_independence(
            moving.body,
            approval,
            explicit_asker_may=ask.asker_may if ask.explicit else None,
            workspace_policy=snap["policy"],
            has_explicit_policy=not snap["is_default"],
            checks=moving.checks,
            org_lock=snap["org_lock"],
            filled_inputs=resolver,
            extra_sensitivity=risk_tier,
        )
        for ask in asks(approval["approval"])
    ]
    locked = is_org_locked(combined_tier, snap["org_lock"]) or any(d.org_lock_enforced for d in decisions)
    asker_may = (not locked) and bool(decisions) and all(d.asker_may for d in decisions)
    card = _open(moving, approval, Slot(
        cards.PERMISSION, 0, (f"role:{role}",), asker_may, permission,
        approval_mode=APPROVAL_MODE_HITL if asker_may else APPROVAL_MODE_INDEPENDENT,
        org_lock_enforced=locked,
        step_sensitivity=combined_tier,
        policy_at_time=snap["policy"],
    ))
    _wait_for(moving, approval, [card])
    moving.waits(step["id"], f"Nobody who said yes may do this themselves. Waiting for a yes from {words.some(card.details['from'])}")
    return False
