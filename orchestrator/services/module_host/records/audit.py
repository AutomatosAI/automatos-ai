"""PRD-288 §11.3 (D36) — who writes a record, and the audit row each write leaves.

Every write adds one ``audit_logs`` row to the SAME transaction as the write, so a write whose row cannot be
written does not happen. ``AuditService.log`` is not used: it commits on its own and swallows a failure.

* ``actor_type`` is ``user`` for a person and ``module`` for the module's own key (the key's id is in
  ``details.key_id``); a sweep of the daily job is ``system``. A write an agent makes through its record tools
  for the person who asked (PRD-290 US-104) is that person's (``user``), and ``details.agent_id`` and
  ``details.agent_name`` name the agent.
* ``resource_type`` is ``module_record``; ``resource_id`` the record's id (the module's id on a row that
  counts many records); ``resource_name`` ``<module id>/<type>``.
* ``details`` holds the module's id, the type, what was done and the NAMES of the fields changed. Never a field's
  value: a sensitive field's value is never in an audit row (D36), and no other value is either. One exception:
  the row of a create carries the value a ``maker`` field was filled with (``details.maker``, PRD-290 US-204),
  which holds only who made the record (ids), as the row's own actor columns already do.

Column lengths (``core/workspaces/audit.py``): ``action`` 100, ``resource_type`` 50, ``resource_id`` and
``resource_name`` 255, ``actor_type`` 20. A module id is at most 64 characters and a type's name 32, so every
value here fits.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence

from core.workspaces.audit import AuditLog

MODULE_RECORD_RESOURCE = "module_record"
ACTOR_PERSON = "user"
ACTOR_MODULE = "module"
ACTOR_SYSTEM = "system"
ACTION_PREFIX = "module_record:"
DONE_CREATED = "created"
DONE_CHANGED = "changed"
DONE_DELETED = "deleted"
DONE_ACTION = "action_run"
DONE_REMOVED_BY_AGE = "removed_by_age"
DONE_DELETED_ALL = "deleted_all"
DONE_EXPORTED = "exported"
ONE_WRITER = "A record is written by a person or by the module's key: exactly one of user_id and key_id is set."


@dataclass(frozen=True)
class Writer:
    """Who is writing: a person (user_id) or the module by its key (key_id). Exactly one is set. ``agent_id`` and
    ``agent_name`` name the agent that wrote for the person, through its record tools (PRD-290 US-104). ``room_id``
    is the room the record was made in when created during a room turn (PRD-297 US-103)."""

    workspace_id: Any
    user_id: Optional[int] = None
    key_id: Optional[str] = None
    agent_id: Optional[int] = None
    agent_name: Optional[str] = None
    room_id: Optional[str] = None

    def __post_init__(self) -> None:
        if (self.user_id is None) == (self.key_id is None):
            raise ValueError(ONE_WRITER)

    @property
    def actor_type(self) -> str:
        """``module`` for the module's key, ``user`` for a person."""
        return ACTOR_MODULE if self.key_id is not None else ACTOR_PERSON


def action_name(done: str) -> str:
    """The audit row's ``action`` for ``done``: ``module_record:<done>``."""
    return f"{ACTION_PREFIX}{done}"


def record_row(writer: Writer, done: str, module_id: str, type_name: str, record_id: Any,
               fields: Sequence[str], action: Optional[str] = None,
               maker: Optional[Mapping[str, Any]] = None) -> AuditLog:
    """The audit row of one write to one record: who, the module, the type, what was done and the names of the
    fields it changed (sorted), never a field's value. ``action`` names the declared action that ran, if one did;
    ``maker`` is the value a create wrote in the type's ``maker`` field, as stored (ids only, PRD-290 US-204)."""
    details: dict = {"module": module_id, "type": type_name, "done": done, "fields": sorted(fields)}
    if action is not None:
        details["action"] = action
    if maker is not None:
        details["maker"] = dict(maker)
    return _row(writer.workspace_id, writer, action_name(done), str(record_id), f"{module_id}/{type_name}", details)


def summary_row(workspace_id: Any, done: str, module_id: str, details: Mapping[str, Any],
                writer: Optional[Writer] = None) -> AuditLog:
    """One audit row that counts many records of a module in a workspace (a sweep, a delete of everything, an
    export): ``details`` holds only names and counts. With no ``writer`` the actor is the system (the daily job)."""
    full = {"module": module_id, "done": done, **dict(details)}
    return _row(workspace_id, writer, action_name(done), module_id, module_id, full)


def _who_else(writer: Optional[Writer]) -> Mapping[str, Any]:
    """What the row's details add about the writer: the module's key, or the agent that wrote for the person."""
    if writer is None:
        return {}
    if writer.key_id is not None:
        return {"key_id": writer.key_id}
    if writer.agent_id is None:
        return {}
    return {"agent_id": writer.agent_id, "agent_name": writer.agent_name}


def _row(workspace_id: Any, writer: Optional[Writer], action: str, resource_id: str, name: str,
         details: Mapping[str, Any]) -> AuditLog:
    full = {**dict(details), **_who_else(writer)}
    return AuditLog(workspace_id=workspace_id, user_id=writer.user_id if writer is not None else None,
                    actor_type=writer.actor_type if writer is not None else ACTOR_SYSTEM, action=action,
                    resource_type=MODULE_RECORD_RESOURCE, resource_id=resource_id, resource_name=name, details=full)


__all__ = [
    "ACTOR_MODULE", "ACTOR_PERSON", "ACTOR_SYSTEM", "DONE_ACTION", "DONE_CHANGED", "DONE_CREATED", "DONE_DELETED",
    "DONE_DELETED_ALL", "DONE_EXPORTED", "DONE_REMOVED_BY_AGE", "MODULE_RECORD_RESOURCE", "Writer", "action_name",
    "record_row", "summary_row",
]
