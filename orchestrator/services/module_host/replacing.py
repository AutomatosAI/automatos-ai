"""PRD-290 US-103 (second box) — a workspace manager replaces a copy with its module's newer default.

``replace_with_default(db, actor, module_id, kind, key)``, in one transaction: it locks the module's package row
``FOR SHARE`` and reads it again (``packages.locked_package``, the lock order every switch keeps), so the stored
document cannot change under it; reads what the package brings (``brings_store.stored_brought``); replaces the
copy (``module_defaults.replace_default``), and writes an audit row naming the copy, the two versions and the
fields that changed. All of it commits together; a refusal rolls back and changes nothing.

Every read and write is scoped to the actor's workspace (the module's source rows are the module's, not a
workspace's).
"""
from __future__ import annotations

from sqlalchemy.orm import Session

from services.marketplace_bundles.module_items import SourceRefused
from services.module_host.brings_store import stored_brought
from services.module_host.errors import ManifestRefused
from services.module_host.module_defaults import DefaultRefused, NewerDefault, replace_default
from services.module_host.packages import Actor, audit_row, locked_package, manifest_of

DEFAULT_REPLACED = "module:default_replaced"
GONE = "This install no longer holds {module}."
UNREADABLE = "The stored manifest of {module} no longer reads, so nothing of it can be replaced."


def replace_with_default(db: Session, actor: Actor, module_id: str, kind: str, key: str) -> NewerDefault:
    """Replace the actor's workspace's copy of the module's ``kind`` ``key`` with its newer default (module
    docstring); what was replaced. ``DefaultRefused`` with one sentence when it can't be; nothing changed then."""
    package = locked_package(db, module_id, share=True)
    if package is None:
        db.rollback()
        raise DefaultRefused(GONE.format(module=module_id))
    try:
        manifest = manifest_of(package)
        replaced = replace_default(db, actor.workspace_id, actor.user_id, module_id,
                                   stored_brought(db, package, manifest), kind, key)
    except ManifestRefused:
        db.rollback()
        raise DefaultRefused(UNREADABLE.format(module=module_id)) from None
    except (DefaultRefused, SourceRefused) as refused:
        db.rollback()
        raise DefaultRefused(refused.message) from None
    details = {"kind": kind, "key": key, "copy_id": replaced.copy.id, "from_version": replaced.copy_version,
               "to_version": replaced.new_version, "fields": [change.field for change in replaced.fields]}
    db.add(audit_row(actor, DEFAULT_REPLACED, module_id, details, name=manifest.name))
    db.commit()
    return replaced


__all__ = ["DEFAULT_REPLACED", "replace_with_default"]
