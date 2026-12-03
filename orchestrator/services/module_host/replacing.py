"""PRD-290 US-103 (second box) — a workspace manager replaces a copy with its module's newer default.

``replace_with_default(db, actor, module_id, kind, key)``, in one transaction: it locks the module's package row
``FOR SHARE`` and reads it again (``packages.locked_package``, the lock order every switch keeps), so the stored
document cannot change under it; refuses unless the module is allowed and on in the actor's workspace (a module
switched off, or no longer allowed, changes none of its copies); reads what the package brings
(``brings_store.stored_brought``: a stored document that no longer reads refuses); takes the module's source-row
lock (``bring_guards.hold_module_sources``, as switching on does); replaces the copy
(``module_defaults.replace_default``), and writes an audit row
naming the copy, the two versions, the fields that changed and what the installer's cascade added for it (its
apps, plugins and skills). All of it commits together; a refusal rolls back and changes nothing.

Every read and write is scoped to the actor's workspace (the module's source rows are the module's, not a
workspace's). Called from inside a running event loop it raises ``RuntimeError`` before it locks or writes
(``bring_guards.require_no_running_loop``).
"""
from __future__ import annotations

from sqlalchemy.orm import Session

from core.models.module_host import ModulePackage
from services.marketplace_bundles.module_items import SourceRefused
from services.module_host.bring_guards import hold_module_sources, require_no_running_loop
from services.module_host.brings_store import stored_brought
from services.module_host.errors import ManifestRefused
from services.module_host.module_defaults import REPLACING, DefaultRefused, NewerDefault, replace_default
from services.module_host.packages import Actor, audit_row, locked_package
from services.module_host.states import ModuleState, state_of

DEFAULT_REPLACED = "module:default_replaced"
GONE = "This install no longer holds {module}."
UNREADABLE = "The stored manifest of {module} no longer reads, so nothing of it can be replaced."
NOT_ALLOWED = "{module} can't be used in this workspace, so none of its copies can be replaced. {reason}"
CANNOT_READ = "What {module} brings no longer reads here, so nothing of it can be replaced. {reason}"
NOT_ON = ("{module} is off in this workspace, so none of its copies can be replaced. Switch it on, then replace "
          "the copy.")


def replace_with_default(db: Session, actor: Actor, module_id: str, kind: str, key: str) -> NewerDefault:
    """Replace the actor's workspace's copy of the module's ``kind`` ``key`` with its newer default (module
    docstring); what was replaced. ``DefaultRefused`` with one sentence when it can't be; nothing changed then."""
    require_no_running_loop(REPLACING)
    package = locked_package(db, module_id, share=True)
    if package is None:
        db.rollback()
        raise DefaultRefused(GONE.format(module=module_id))
    try:
        state = _state_or_refused(db, actor, package)
        brought = stored_brought(db, package, state.manifest)
        hold_module_sources(db, module_id)
        replaced = replace_default(db, actor.workspace_id, actor.user_id, module_id, brought, kind, key)
    except (DefaultRefused, SourceRefused) as refused:
        db.rollback()
        raise DefaultRefused(refused.message) from None
    except ManifestRefused as unreadable:
        db.rollback()
        raise DefaultRefused(CANNOT_READ.format(module=module_id, reason=unreadable.message)) from None
    details = {"kind": kind, "key": key, "copy_id": replaced.copy.id, "from_version": replaced.copy_version,
               "to_version": replaced.new_version, "fields": [change.field for change in replaced.fields],
               "added": [dict(item) for item in replaced.added]}
    db.add(audit_row(actor, DEFAULT_REPLACED, module_id, details, name=state.manifest.name))
    db.commit()
    return replaced


def _state_or_refused(db: Session, actor: Actor, package: ModulePackage) -> ModuleState:
    """The module's state in the actor's workspace, while it is allowed and on; ``DefaultRefused`` otherwise."""
    module_id = package.module_id
    state = state_of(db, actor.workspace_id, package)
    if state is None:
        raise DefaultRefused(UNREADABLE.format(module=module_id))
    if not state.allowed.value:
        raise DefaultRefused(NOT_ALLOWED.format(module=module_id, reason=state.allowed.reason or ""))
    if not state.on.value:
        raise DefaultRefused(NOT_ON.format(module=module_id))
    return state


__all__ = ["CANNOT_READ", "DEFAULT_REPLACED", "NOT_ALLOWED", "NOT_ON", "replace_with_default"]
