"""Who may read, change, export and delete a module's records (PRD-288 §11.3 "Who may"; D35, D36, D39, D44).

Small pure rules over the module's state, the caller and the type or action; each answers ``ALLOWED`` or a
``Decision`` carrying the status and the sentence the route answers with. Nothing here reads the database:
the route resolves the caller (``Caller``) and the module's state, then asks.

* **A member** reaches a module's records when the module is present, allowed and on in the workspace
  (read-only counts), and reads a type when their role holds the type's read key
  (``modules.policy.roles.module_key_held``, D16).
* **A workspace manager** (a role holding ``<module id>:manage``: owner or admin) also reaches them in every
  other state: switched off, not present, not allowed, and after the package was removed, as long as the
  workspace still holds records of the module. The records are the workspace's (D35).
* **A change** (make, change, delete, run an action) needs the module on and not read-only (409 with the
  state's own reason otherwise), then the type's change key, or the action's key.
* **The module's own key** (a server key carrying this module's id) reads with ``records:read`` and changes
  with ``records:write``; its gate (``core/auth/module_key_gate.py``) has already refused it unless its
  module is on, and its writes while read-only. It never exports and never deletes the module's data.
* **Any other server key** is refused, whatever its scopes.
* **A sensitive value** goes to a caller whose role holds the type's change key and to the module's own key
  (D36); a manager's export carries it too (the export holds it, not these rules).
* **A caller not served a sensitive value** cannot learn it by filtering, counting or sorting on its
  field either (``may_filter``, 403 naming the field), asked on the names the store's parser resolved and
  failing closed on a name that resolves to no declared field.
* **Deleting a module's data** (D39) is the workspace owner's alone.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import FrozenSet, Iterable, Optional

from core.auth.scopes import RECORDS_WRITE
from modules.policy.roles import MODULE_KEY_MANAGE, MODULE_KEY_SEPARATOR, WorkspaceRole, module_key_held
from services.module_host.records.declared import RecordType
from services.module_host.states import NOT_ALLOWED, NOT_PRESENT, ON, READ_ONLY, ModuleState

FORBIDDEN, NOT_FOUND, CONFLICT = 403, 404, 409

UNKNOWN_MODULE = "This install does not know that module."
NOT_ON_HERE = "The module {module} is not on in this workspace."
NO_ROLE = "You are not a member of this workspace, so you can't see the records of {module}."
PLAIN_KEY = "This server key belongs to no module, so it can't reach the records of {module}."
OTHER_MODULES_KEY = "This key belongs to another module, so it can't reach the records of {module}."
CANT_READ = "Your role can't read {label} records in {module}."
CANT_CHANGE = "Your role can't change {label} records in {module}."
KEY_CANT_WRITE = "This key can read the records of {module}, and not change them."
STATE_STOPS = "The records of {module} can't be changed now. {reason}"
PACKAGE_GONE = "This install no longer holds {module}, so its records can't be changed."
EXPORT_MANAGERS_ONLY = "Only a workspace owner or admin can export the records of {module}."
KEY_NEVER_EXPORTS = "A module's key can't export its records: a workspace owner or admin exports them."
DELETE_OWNER_ONLY = "Only the workspace's owner can delete the records of {module}."
KEY_NEVER_DELETES = "A server key can't delete a module's records: the workspace's owner does."
HIDDEN_FIELD = "You cannot filter or sort on {label}: its value is hidden from you."
SORT_BY_CREATED = "created_at"  # the default order (§11.3): not a declared field, and never sensitive


@dataclass(frozen=True)
class Decision:
    """Yes (``allowed``), or the status and the sentence a refusal answers with."""

    allowed: bool
    status: int = 0
    message: Optional[str] = None


ALLOWED = Decision(True)


def refused(status: int, message: str) -> Decision:
    """A refusal with ``status`` and its sentence."""
    return Decision(False, status, message)


@dataclass(frozen=True)
class Caller:
    """Who asks: a person by their workspace role (None when they have none), or a server key by the module
    its record carries (None for a key of no module) and the scopes it holds."""

    role: Optional[str] = None
    is_key: bool = False
    key_module: Optional[str] = None
    key_scopes: FrozenSet[str] = frozenset()


def key_of(module_id: str, name: str) -> str:
    """A module's permission key in full, ``<module id>:<name>`` (§4.4)."""
    return f"{module_id}{MODULE_KEY_SEPARATOR}{name}"


def is_own_key(caller: Caller, module_id: str) -> bool:
    """The caller is the module's own key."""
    return caller.is_key and caller.key_module == module_id


def is_manager(caller: Caller, module_id: str) -> bool:
    """A person whose role holds the module's ``manage`` key: an owner or an admin (D16, D35)."""
    return not caller.is_key and module_key_held(caller.role, key_of(module_id, MODULE_KEY_MANAGE))


def is_on_here(state: Optional[ModuleState]) -> bool:
    """Present, allowed and on in the workspace; read-only counts."""
    return state is not None and state.present.value and state.allowed.value and state.on.value


def write_block(state: Optional[ModuleState], module_id: str) -> Optional[str]:
    """Why nothing of the module may be written now, in the state's own words; None while it may."""
    if state is None:
        return PACKAGE_GONE.format(module=module_id)
    if state.state == ON:
        return None
    reasons = {READ_ONLY: state.read_only_reason, NOT_ALLOWED: state.allowed.reason,
               NOT_PRESENT: state.present.reason}
    reason = reasons.get(state.state, state.on.reason) or ""
    return STATE_STOPS.format(module=module_id, reason=reason).strip()


def _key_reach(caller: Caller, module_id: str, state: Optional[ModuleState]) -> Decision:
    """A server key reaches only its own module's records: a key of no module, or of another, is refused."""
    if caller.key_module is None:
        return refused(FORBIDDEN, PLAIN_KEY.format(module=module_id))
    if caller.key_module != module_id:
        return refused(FORBIDDEN, OTHER_MODULES_KEY.format(module=module_id))
    return ALLOWED if state is not None else refused(NOT_FOUND, UNKNOWN_MODULE)


def may_reach(caller: Caller, module_id: str, state: Optional[ModuleState], has_records: bool) -> Decision:
    """Whether the caller reaches the module's records at all. ``state`` is None when the install holds no
    readable package; ``has_records`` says whether the workspace still holds records of the module."""
    if caller.is_key:
        return _key_reach(caller, module_id, state)
    if caller.role is None:
        return refused(FORBIDDEN, NO_ROLE.format(module=module_id))
    if is_manager(caller, module_id):
        return ALLOWED if state is not None or has_records else refused(NOT_FOUND, UNKNOWN_MODULE)
    if state is None:
        return refused(NOT_FOUND, UNKNOWN_MODULE)
    return ALLOWED if is_on_here(state) else refused(NOT_FOUND, NOT_ON_HERE.format(module=module_id))


def holds(caller: Caller, module_id: str, key_name: str) -> bool:
    """A person whose role holds the module's key ``key_name``; a key holds none (D16)."""
    return not caller.is_key and module_key_held(caller.role, key_of(module_id, key_name))


def may_read_type(caller: Caller, module_id: str, read_key: str, label: str) -> Decision:
    """Reading a type, once the module is reached: the module's own key, a manager, or a role holding the
    type's read key."""
    if is_own_key(caller, module_id) or is_manager(caller, module_id) or holds(caller, module_id, read_key):
        return ALLOWED
    return refused(FORBIDDEN, CANT_READ.format(label=label, module=module_id))


def holds_change(caller: Caller, module_id: str, key_name: str) -> bool:
    """The caller's role holds ``key_name`` (a type's change key or an action's key), or the caller is the
    module's own key holding ``records:write``. The module's state is not asked."""
    if caller.is_key:
        return is_own_key(caller, module_id) and RECORDS_WRITE in caller.key_scopes
    return holds(caller, module_id, key_name)


def may_change(caller: Caller, module_id: str, state: Optional[ModuleState], key_name: str, label: str) -> Decision:
    """A change to a record of a type (``key_name``: its change key, or the action's key): the module on and
    not read-only (409 with the reason), then the key (403)."""
    blocked = write_block(state, module_id)
    if blocked is not None:
        return refused(CONFLICT, blocked)
    if holds_change(caller, module_id, key_name):
        return ALLOWED
    if caller.is_key:
        return refused(FORBIDDEN, KEY_CANT_WRITE.format(module=module_id))
    return refused(FORBIDDEN, CANT_CHANGE.format(label=label, module=module_id))


def sees_sensitive(caller: Caller, module_id: str, change_key: str) -> bool:
    """Whether a type's sensitive values are served to this caller (D36): its own key, or a role holding the
    type's change key."""
    return is_own_key(caller, module_id) or holds(caller, module_id, change_key)


def _hidden_name(record_type: RecordType, name: str) -> Optional[str]:
    """What to name in the refusal when ``name`` is not a declared field of the type that is not sensitive:
    the field's label, or the name itself when it resolves to no field. None when the field may be used."""
    field = record_type.field(name)
    if field is None:
        return name
    return (field.label or field.name) if field.sensitive else None


def may_filter(record_type: RecordType, where_names: Iterable[str], sort: Optional[str], sees: bool) -> Decision:
    """Filtering and sorting a type's records, asked on what the store's parser resolved: the keys of the
    parsed ``where`` map (``where_names``) and the parsed sort (``sort``). A caller who is not served the type's
    sensitive values (``sees`` false) may name only declared fields that are not sensitive (and sort by
    ``created_at``), so a filter, a count or an order never tells them a value they are not shown (D36). It
    fails closed: a name that resolves to no declared field is refused too. A caller who sees them is not asked."""
    if sees:
        return ALLOWED
    names = (*where_names, *((sort,) if sort and sort != SORT_BY_CREATED else ()))
    for name in names:
        hidden = _hidden_name(record_type, name)
        if hidden is not None:
            return refused(FORBIDDEN, HIDDEN_FIELD.format(label=hidden))
    return ALLOWED


def may_export(caller: Caller, module_id: str) -> Decision:
    """Exporting the module's records: a manager, in any state; never a key."""
    if caller.is_key:
        return refused(FORBIDDEN, KEY_NEVER_EXPORTS)
    if is_manager(caller, module_id):
        return ALLOWED
    return refused(FORBIDDEN, EXPORT_MANAGERS_ONLY.format(module=module_id))


def may_delete_all(caller: Caller, module_id: str) -> Decision:
    """Deleting every record of the module here (D39): the workspace's owner alone, in any state; never a
    key. The fresh sign-in check and the export rule are the route's and the store's."""
    if caller.is_key:
        return refused(FORBIDDEN, KEY_NEVER_DELETES)
    if caller.role == WorkspaceRole.OWNER.value:
        return ALLOWED
    return refused(FORBIDDEN, DELETE_OWNER_ONLY.format(module=module_id))


__all__ = [
    "ALLOWED", "CANT_CHANGE", "CANT_READ", "CONFLICT", "DELETE_OWNER_ONLY", "EXPORT_MANAGERS_ONLY", "FORBIDDEN",
    "HIDDEN_FIELD", "KEY_CANT_WRITE", "KEY_NEVER_DELETES", "KEY_NEVER_EXPORTS", "NOT_FOUND", "NOT_ON_HERE", "NO_ROLE",
    "OTHER_MODULES_KEY", "PACKAGE_GONE", "PLAIN_KEY", "SORT_BY_CREATED", "STATE_STOPS", "UNKNOWN_MODULE", "Caller", "Decision",
    "holds", "holds_change", "is_manager", "is_on_here", "is_own_key", "key_of", "may_change", "may_delete_all",
    "may_export", "may_filter", "may_reach", "may_read_type", "refused", "sees_sensitive", "write_block",
]
