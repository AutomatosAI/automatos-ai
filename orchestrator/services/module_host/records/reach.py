"""How a caller reaches a module's records, and how a record is shown to them (PRD-288 §11.3; PRD-290 US-104).

The records routes (``api/module_records.py``) and an agent's record tools
(``modules/tools/discovery/handlers_module_records.py``) resolve a request the same way, here, so the two can never
drift: the module as this caller reaches it (``target_for``, ``write_target``), the type (``type_of``), the checks
before a read and a change (``readable``, ``changeable``, ``runnable_action``), the record (``record_of``) and the
record as this caller may see it (``shown_record``; ``shown_records`` and ``shown_one`` add the names a ``maker``
value points at). Who may is ``access.py``; this module only asks it.

Each refusal raises ``RecordsProblem`` with the status and the sentence the route answers with: the route turns it
into its HTTP answer, the tool into its refusal. Nothing here commits.
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from sqlalchemy.orm import Session

from core.models.module_host import ModulePackage, ModuleRecord
from services.module_host.ids import is_module_id
from services.module_host.packages import package_of
from services.module_host.records.access import (
    CONFLICT, NOT_FOUND, PACKAGE_GONE, UNKNOWN_MODULE, Caller, Decision, may_change, may_reach, may_read_type,
    sees_sensitive,
)
from services.module_host.records.declared import EMPTY, Action, Declared, RecordType, declared_for
from services.module_host.records.maker_names import with_names
from services.module_host.records.room_names import with_rooms
from services.module_host.records.store import get_record, served
from services.module_host.states import ModuleState, state_of

UNKNOWN_TYPE = "The module {module} has no record type named {type}."
UNKNOWN_ACTION = "The module {module} has no action named {action} for {type} records."
UNKNOWN_RECORD = "There is no {type} record with that id in this workspace."


class RecordsProblem(Exception):
    """A refusal on the way to a module's records: the status a route answers with, and one sentence."""

    status: int
    message: str

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


@dataclass(frozen=True)
class Target:
    """The module a request is about, as this caller reaches it: its state (None once the install holds no
    readable package), its package, its declared types and actions, and the caller."""

    module_id: str
    workspace_id: Any
    state: Optional[ModuleState]
    package: Optional[ModulePackage]
    declared: Declared
    caller: Caller


def enforce(decision: Decision) -> None:
    """Raise the refusal a decision carries; nothing when it allows."""
    if not decision.allowed:
        raise RecordsProblem(decision.status, decision.message or "")


def as_uuid(value: Any) -> Optional[uuid.UUID]:
    """``value`` as a UUID, or None when it is not one (the record is then not found)."""
    try:
        return uuid.UUID(str(value))
    except (TypeError, ValueError):
        return None


def holds_records(db: Session, workspace_id: Any, module_id: str) -> bool:
    """Whether the workspace still holds any record of the module."""
    return (db.query(ModuleRecord.id)
            .filter(ModuleRecord.workspace_id == workspace_id, ModuleRecord.module_id == module_id)
            .first()) is not None


def target_for(db: Session, workspace_id: Any, caller: Caller, module_id: str) -> Target:
    """The module as ``caller`` reaches it in ``workspace_id``; 404 or 403 with the sentence otherwise."""
    if not is_module_id(module_id):
        raise RecordsProblem(NOT_FOUND, UNKNOWN_MODULE)
    package = package_of(db, module_id)
    state = state_of(db, workspace_id, package) if package is not None else None
    has_records = state is None and holds_records(db, workspace_id, module_id)
    enforce(may_reach(caller, module_id, state, has_records))
    declared = declared_for(package) if state is not None else EMPTY
    return Target(module_id=module_id, workspace_id=workspace_id, state=state, package=package,
                  declared=declared, caller=caller)


def write_target(db: Session, workspace_id: Any, caller: Caller, module_id: str) -> Target:
    """The module as ``caller`` reaches it to write; 409 when the install no longer holds its package (only a
    manager reaches it then), before any type is looked up."""
    target = target_for(db, workspace_id, caller, module_id)
    if target.state is None:
        raise RecordsProblem(CONFLICT, PACKAGE_GONE.format(module=module_id))
    return target


def type_of(target: Target, name: str) -> RecordType:
    """The type the module declares by ``name``; 404 otherwise."""
    record_type = target.declared.type(name)
    if record_type is None:
        raise RecordsProblem(NOT_FOUND, UNKNOWN_TYPE.format(module=target.module_id, type=name))
    return record_type


def readable(db: Session, workspace_id: Any, caller: Caller, module_id: str,
             name: str) -> Tuple[Target, RecordType]:
    """The module and the type, once the caller may read it."""
    target = target_for(db, workspace_id, caller, module_id)
    record_type = type_of(target, name)
    enforce(may_read_type(target.caller, module_id, record_type.read_key, record_type.label))
    return target, record_type


def changeable(db: Session, workspace_id: Any, caller: Caller, module_id: str,
               name: str) -> Tuple[Target, RecordType]:
    """The module and the type, once the caller may change its records now."""
    target = write_target(db, workspace_id, caller, module_id)
    record_type = type_of(target, name)
    enforce(may_change(target.caller, module_id, target.state, record_type.change_key, record_type.label))
    return target, record_type


def action_key(target: Target, action: Action) -> str:
    """The key an action needs: its own, or its type's change key when it names none (§11.1)."""
    record_type = target.declared.type(action.type)
    return action.key or (record_type.change_key if record_type is not None else "")


def runnable_action(target: Target, record_type: RecordType, name: str) -> Action:
    """The declared action ``name`` of the type, once the caller may run it now; 404 when the type has none."""
    declared_action = target.declared.action(name)
    if declared_action is None or declared_action.type != record_type.name:
        raise RecordsProblem(NOT_FOUND, UNKNOWN_ACTION.format(module=target.module_id, action=name,
                                                              type=record_type.label))
    enforce(may_change(target.caller, target.module_id, target.state, action_key(target, declared_action),
                       record_type.label))
    return declared_action


def record_of(db: Session, target: Target, record_type: RecordType, record_id: Any, *,
              lock: bool = False) -> ModuleRecord:
    """The record of the type in the caller's workspace; 404 otherwise. ``lock`` reads it ``FOR UPDATE`` (a
    change to it), held to the caller's commit."""
    found_id = as_uuid(record_id)
    record = (get_record(db, target.workspace_id, target.module_id, record_type, found_id, lock=lock)
              if found_id is not None else None)
    if record is None:
        raise RecordsProblem(NOT_FOUND, UNKNOWN_RECORD.format(type=record_type.label))
    return record


def shown_record(target: Target, record_type: RecordType, record: ModuleRecord) -> Dict[str, Any]:
    """The record as this caller may see it: a sensitive value only for those D36 names, and no value at all
    (every field named in ``withheld``) for a caller who may write the type and not read it."""
    caller, module_id = target.caller, target.module_id
    if not may_read_type(caller, module_id, record_type.read_key, record_type.label).allowed:
        hidden = served(record, record_type, with_sensitive=False)
        return {**hidden, "data": {}, "withheld": [field.name for field in record_type.fields]}
    sensitive = sees_sensitive(caller, module_id, record_type.change_key)
    return served(record, record_type, with_sensitive=sensitive)


def shown_records(db: Session, target: Target, record_type: RecordType,
                  records: Sequence[ModuleRecord], *,
                  viewer_user_id: Optional[int] = None) -> List[Dict[str, Any]]:
    """Each record as ``shown_record`` shows it, each ``maker`` value with its resolved names (PRD-290 US-204),
    and each ``room`` value resolved for ``viewer_user_id`` (PRD-297 US-103)."""
    answers = [shown_record(target, record_type, record) for record in records]
    named = with_names(db, target.workspace_id, record_type, answers)
    return with_rooms(db, target.workspace_id, record_type, named, viewer_user_id=viewer_user_id)


def shown_one(db: Session, target: Target, record_type: RecordType, record: ModuleRecord, *,
              viewer_user_id: Optional[int] = None) -> Dict[str, Any]:
    """One record as ``shown_records`` shows it."""
    return shown_records(db, target, record_type, (record,), viewer_user_id=viewer_user_id)[0]


__all__ = [
    "UNKNOWN_ACTION", "UNKNOWN_RECORD", "UNKNOWN_TYPE", "RecordsProblem", "Target", "action_key", "as_uuid",
    "changeable", "enforce", "holds_records", "readable", "record_of", "runnable_action", "shown_one",
    "shown_record", "shown_records",
    "target_for", "type_of", "write_target",
]
