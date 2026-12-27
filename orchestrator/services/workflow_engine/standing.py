"""PRD-320 US-304: a standing rule is an admin's yes, given ahead, to one kind of change until a day.

The rule says what it covers, and a workflow only names it. It covers one check, and only the values that it lists. Nothing is on
until an admin turns it on. It is read each time it is needed, so turning it off stops every run that has not made its change yet.
It stands for a check and never for a person: what somebody does by hand still needs somebody's yes."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Collection, Dict, Iterator, List, Mapping, Optional, Set
from uuid import UUID

from sqlalchemy import and_, not_
from sqlalchemy.orm import Session

from core.models.workflow_definitions import WorkflowStandingRule
from core.workspaces.audit import AuditService
from services.workflow_engine import people, words
from services.workflow_engine.checks import Check, checks_here
from services.workflow_engine.format import kinds, rules
from services.workflow_engine.format.asks import STANDING_RULE, rules_of
from services.workflow_engine.format.spec import NAME, Step
from services.workflow_engine.format.values import in_text
from services.workflow_engine.moving import Moving

PERMISSION = "workspace:manage"
LONGEST = timedelta(days=366)
MAX_VALUES = 50
NOT_ON = "It is not on"
GIVER_MAY_NOT = "Whoever turned it on may not make this change themselves any more"
ASKER_LOCKED = "Whoever turned it on asked for this run, and organisation policy requires an independent approver"
COVERS_NOTHING = "No change rests on it, so there is nothing that it could cover"
OVER_SHOWN = 50  # rules that are off, on the screen


class CannotTurnOn(ValueError):
    """The rule was not turned on. The message says why."""


class NoRule(LookupError):
    """There is no such rule here, or it is off."""


# --- turning one on and off ------------------------------------------------------------------------------------------------------

def turn_on(
    db: Session, workspace_id: UUID, *, name: str, check: str, only_for: Mapping[str, List[Any]], reason: str, ends_at: datetime, by: int,
) -> WorkflowStandingRule:
    """``only_for``: for each input that matters, the values that it covers. An input that is left out may be anything."""
    now, here = datetime.now(timezone.utc), checks_here(db, workspace_id).get(check)
    if not NAME.fullmatch(name):
        raise CannotTurnOn("The name is small letters, numbers and dashes, and starts with a letter.")
    if here is None or not here.changes or here.signed:
        raise CannotTurnOn(f"{check} is not a check that changes something and that a rule can say yes to.")
    if not now < ends_at <= now + LONGEST:
        raise CannotTurnOn("A rule ends on a day to come, and within a year.")
    if not people.People(people.members_of(db, workspace_id), {}).may(by, str(here.permission)):
        raise CannotTurnOn("Only someone who may make this change themselves can say yes to it ahead.")
    _make_way(db, workspace_id, name, now)
    made = WorkflowStandingRule(workspace_id=workspace_id, name=name, check_name=check, only_for=_scope(here, only_for), reason=reason.strip(),
                                ends_at=ends_at, turned_on_by=by, turned_on_at=now)
    db.add(made)
    db.flush()
    _audit(db, made, "workflow_rule:turned_on", by)
    return made


def _make_way(db: Session, workspace_id: UUID, name: str, now: datetime) -> None:
    """A rule that has ended leaves its name. One that is on keeps it."""
    before = _on(db, workspace_id, name, lock=True)
    if before is None:
        return
    if before.ends_at > now:
        raise CannotTurnOn(f"A rule called {name} is on already. Turn it off first, or choose another name.")
    before.turned_off_at = before.ends_at
    db.flush()


def _scope(check: Check, only_for: Mapping[str, List[Any]]) -> Dict[str, List[Any]]:
    if not only_for:
        raise CannotTurnOn("Say what it covers: at least one input, and its values.")
    for name, values in only_for.items():
        if name not in check.takes:
            raise CannotTurnOn(f"{check.title} takes no {name}. It takes {', '.join(check.takes)}.")
        if not 1 <= len(values) <= MAX_VALUES:
            raise CannotTurnOn(f"{name} needs 1 to {MAX_VALUES} values.")
        for value in values:
            kinds.fit(value, check.takes[name], name)
    return {name: list(values) for name, values in only_for.items()}


def turn_off(db: Session, workspace_id: UUID, rule_id: UUID, *, by: int) -> WorkflowStandingRule:
    found = db.query(WorkflowStandingRule).filter(
        WorkflowStandingRule.id == rule_id, WorkflowStandingRule.workspace_id == workspace_id,
        WorkflowStandingRule.turned_off_at.is_(None)).with_for_update().first()
    if found is None:
        raise NoRule("There is no such rule here, or it is off already.")
    found.turned_off_at, found.turned_off_by = datetime.now(timezone.utc), by
    db.flush()
    _audit(db, found, "workflow_rule:turned_off", by)
    return found


def _audit(db: Session, rule: WorkflowStandingRule, action: str, by: int) -> None:
    AuditService(db).add(rule.workspace_id, by, action, resource_type="workflow_standing_rule", resource_id=str(rule.id), resource_name=rule.name,
                         details={"check": rule.check_name, "only_for": rule.only_for, "reason": rule.reason, "ends_at": rule.ends_at.isoformat(),
                                  "turned_on_by": rule.turned_on_by})


def _on(db: Session, workspace_id: UUID, name: str, *, lock: bool = False) -> Optional[WorkflowStandingRule]:
    query = db.query(WorkflowStandingRule).filter(WorkflowStandingRule.workspace_id == workspace_id, WorkflowStandingRule.name == name,
                                                  WorkflowStandingRule.turned_off_at.is_(None)).populate_existing()
    return (query.with_for_update() if lock else query).first()


# --- for a run ----------------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Stands:
    """A rule that an approval names. ``why``: what it is short of, and None when it says yes."""

    name: str
    rule: Optional[WorkflowStandingRule]
    why: Optional[str]
    pending = False
    stuck = True

    @property
    def says(self) -> str:
        return f"The standing rule {self.name}"

    @property
    def waiting(self) -> str:
        return f"Waiting for the standing rule {self.name}. {self.why}"


def said(
    moving: Moving, step: Step, covers: List[Dict[str, Any]], *, blocked_givers: Collection[int] = (),
) -> List[Stands]:
    """Every rule that this approval names, as it is now."""
    found = []
    for name in rules_of(step["approval"]):
        rule = _on(moving.db, moving.run.workspace_id, name)
        why = NOT_ON if rule is None or rule.ends_at <= moving.now else _short_of(
            moving, rule, covers, blocked_givers=blocked_givers,
        )
        found.append(Stands(name, rule, why))
    return found


def _short_of(
    moving: Moving, rule: WorkflowStandingRule, covers: List[Dict[str, Any]], *, blocked_givers: Collection[int] = (),
) -> Optional[str]:
    if not covers:
        return COVERS_NOTHING
    outside = [change["says"] for change in covers if not _covers(moving, rule, change)]
    if outside:
        return f"It does not cover this: {words.listed(outside)}"
    if rule.turned_on_by in blocked_givers:
        return ASKER_LOCKED
    return None if _giver_still_may(moving.members, moving.checks[rule.check_name], rule) else GIVER_MAY_NOT


def _giver_still_may(members: people.Members, check: Check, rule: WorkflowStandingRule) -> bool:
    here, giver = people.People(members, {}), rule.turned_on_by
    return giver is not None and here.may(giver, PERMISSION) and here.may(giver, str(check.permission))


def _covers(moving: Moving, rule: WorkflowStandingRule, change: Mapping[str, Any]) -> bool:
    if moving.step(change["step"]).get("check") != rule.check_name:
        return False
    return all(name in change["inputs"] and rules.COMPARE["in"](change["inputs"][name], values) for name, values in rule.only_for.items())


def givers(moving: Moving, steps: List[str]) -> Set[int]:
    """Whose yes the rules of these approvals are. None of them is a second person beside their own rule."""
    return turned_on_by(moving.db, moving.run.workspace_id, [name for one in steps for name in rules_of(moving.step(one)["approval"])])


def turned_on_by(db: Session, workspace_id: UUID, names: Collection[str]) -> Set[int]:
    rules_on = (_on(db, workspace_id, name) for name in names)
    return {rule.turned_on_by for rule in rules_on if rule is not None and rule.turned_on_by is not None}


def kept(moving: Moving, step: Step) -> Iterator[Mapping[str, Any]]:
    """Each rule as it stood, for the record of a change that is made on it."""
    for name in rules_of(step["approval"]):
        rule = _on(moving.db, moving.run.workspace_id, name)
        if rule is not None:
            yield {"approval": step["id"], STANDING_RULE: name, "rule": str(rule.id), "by": rule.turned_on_by, "only_for": rule.only_for,
                   "ends_at": rule.ends_at.isoformat(), "at": moving.now.isoformat()}


# --- for the screen --------------------------------------------------------------------------------------------------------------------

def listed(db: Session, workspace_id: UUID) -> List[Dict[str, Any]]:
    """Every rule that is on, because only a rule on this list can be turned off, and the latest of those that were."""
    now, rule = datetime.now(timezone.utc), WorkflowStandingRule
    every, on = db.query(rule).filter(rule.workspace_id == workspace_id).order_by(rule.turned_on_at.desc()), and_(rule.turned_off_at.is_(None), rule.ends_at > now)
    found = [*every.filter(on), *every.filter(not_(on)).limit(OVER_SHOWN)]
    here, members = checks_here(db, workspace_id), people.members_of(db, workspace_id)
    names = people.names(db, {one for rule in found for one in (rule.turned_on_by, rule.turned_off_by) if one is not None})
    return [{
        "id": str(rule.id), "name": rule.name, "check": rule.check_name, "covers": _in_words(here.get(rule.check_name), rule), "reason": rule.reason,
        "ends_at": rule.ends_at, "turned_on_at": rule.turned_on_at, "turned_on_by": names.get(rule.turned_on_by, "someone who has left"),
        "on": rule.turned_off_at is None and rule.ends_at > now, "counts_for_nothing": _why_nothing(here.get(rule.check_name), members, rule), "turned_off_at": rule.turned_off_at,
        "turned_off_by": names.get(rule.turned_off_by) if rule.turned_off_by is not None else None,
    } for rule in found]


def _why_nothing(check: Optional[Check], members: people.Members, rule: WorkflowStandingRule) -> Optional[str]:
    """Why a rule that is on says yes to nothing now, whatever it covers."""
    if check is None or check.gone:
        return f"{rule.check_name} is not here any more"
    return None if _giver_still_may(members, check, rule) else GIVER_MAY_NOT


def _in_words(check: Optional[Check], rule: WorkflowStandingRule) -> str:
    """What it says yes to: the inputs that it limits, and those that it does not."""
    if check is None:
        return f"{rule.check_name}, which is not here any more"
    limits = [f"{words.plain(name)} is {words.listed([in_text(one) for one in rule.only_for[name]], 'or')}" for name in check.takes if name in rule.only_for]
    free = [words.plain(name) for name in check.takes if name not in rule.only_for]
    return f"{check.title}, if {words.listed(limits)}" + (f". It does not look at {words.listed(free, 'or')}" if free else "")


def may_manage(db: Session, workspace_id: UUID, person: Optional[int]) -> bool:
    return person is not None and people.People(people.members_of(db, workspace_id), {}).may(person, PERMISSION)


def can_be_covered(db: Session, workspace_id: UUID) -> List[Dict[str, Any]]:
    """The checks that a rule can say yes to, with what each takes."""
    from services.workflow_engine.picture.say import kind_in_words

    return [{"name": name, "title": check.title, "takes": [
        {"name": one, "label": words.plain(one), "kind": kind, "says": kind_in_words(kind)} for one, kind in check.takes.items()]}
        for name, check in checks_here(db, workspace_id).items() if check.changes and not check.signed]
