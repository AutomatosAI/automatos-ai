"""A module's key (PRD-288 §4.4, §9.3, D17; US-104).

When a workspace manager switches a module on, core mints one server key for that module in that
workspace (``add_module_key``):

* a server key (``ak_srv_``), named for its module, whose permissions are exactly the scopes the
  module's manifest lists and whose ``module_id`` is the module's id;
* its secret, prefix and hash come from ``ApiKeyService``'s own ``new_key_material``, as every key's do;
* it is only **added** to the caller's transaction, never committed here. ``ApiKeyService.create_api_key``
  commits on its own, so a key made through it could outlive a switch that failed after it. Here the
  key, the workspace's row and the audit row commit together (``switching.py``), or none of them does:
  no active key for a module that is off, and no module on without the key its manifest asks for.

A manifest that lists no scopes gets no key. Switching a module off revokes every active key of that
module in that workspace (``revoke_module_keys``), in the same transaction as the switch. Removing a
module's package revokes every active key of that module in every workspace (``revoke_keys_everywhere``),
in the same transaction as the removal.

``module_tag`` is the tag a board ticket filed by a module's key carries (``module:<id>``). Only the
host gives tags of that form, and ``module-install`` (``INSTALL_TAG``, an install request's ticket):
``is_host_tag`` names them, so a module's key can't send one of its own.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Collection, Dict, List, Optional
from uuid import uuid4

from sqlalchemy import or_
from sqlalchemy.orm import Session

from core.models.sdk_api_keys import SdkApiKey
from core.services.api_key_service import new_key_material
from services.module_host.manifest import Manifest

MODULE_KEY_TYPE = "server"
MODULE_KEY_NAME = "Module {module_id}"
MODULE_TAG_PREFIX = "module:"
MODULE_TAG = MODULE_TAG_PREFIX + "{module_id}"
INSTALL_TAG = "module-install"


@dataclass(frozen=True)
class MintedKey:
    """A module key just minted: its id, its display prefix and its secret, shown once."""

    id: str
    prefix: str
    secret: str

    def as_answer(self) -> Dict[str, str]:
        """``{id, prefix, secret}``, as switching a module on answers it (§9.3)."""
        return {"id": self.id, "prefix": self.prefix, "secret": self.secret}


def module_tag(module_id: str) -> str:
    """The tag ``module:<id>`` that marks what a module did."""
    return MODULE_TAG.format(module_id=module_id)


def is_host_tag(tag: Any) -> bool:
    """A tag only the module host gives: ``module:<id>`` or ``module-install``."""
    return isinstance(tag, str) and (tag.startswith(MODULE_TAG_PREFIX) or tag == INSTALL_TAG)


def without_host_tags(tags: Any) -> Any:
    """``tags`` as a request sent them, less every tag only the module host gives (``is_host_tag``): a list
    or tuple as a new list without them, one such tag sent alone as no tags, anything else as it is. Every
    writer of a ticket's tags from a request or a tool call reads them through here; the host's own writers
    set theirs directly."""
    if isinstance(tags, (list, tuple)):
        return [tag for tag in tags if not is_host_tag(tag)]
    return [] if is_host_tag(tags) else tags


def add_module_key(db: Session, workspace_id: Any, manifest: Manifest, *,
                   created_at: Optional[datetime] = None) -> Optional[MintedKey]:
    """Add the module's key to ``db``'s transaction (the caller commits); None when it lists no scopes."""
    if not manifest.scopes:
        return None
    material = new_key_material(MODULE_KEY_TYPE)
    key_id = uuid4()
    fields: Dict[str, Any] = {
        "id": key_id,
        "workspace_id": workspace_id,
        "name": MODULE_KEY_NAME.format(module_id=manifest.id),
        "key_prefix": material.key_prefix,
        "key_hash": material.key_hash,
        "key_type": MODULE_KEY_TYPE,
        "permissions": list(manifest.scopes),
        "module_id": manifest.id,
    }
    if created_at is not None:
        fields["created_at"] = created_at
    db.add(SdkApiKey(**fields))
    return MintedKey(id=str(key_id), prefix=material.key_prefix, secret=material.raw_key)


def active_module_keys(db: Session, workspace_id: Any, module_id: str, *,
                       now: Optional[datetime] = None) -> List[SdkApiKey]:
    """Every active, non-expired key of ``module_id`` in ``workspace_id``, newest first."""
    cutoff = now or datetime.now(timezone.utc)
    return (db.query(SdkApiKey)
            .filter(
                SdkApiKey.workspace_id == workspace_id,
                SdkApiKey.module_id == module_id,
                SdkApiKey.is_active.is_(True),
                or_(SdkApiKey.expires_at.is_(None), SdkApiKey.expires_at > cutoff),
            )
            .order_by(SdkApiKey.created_at.desc(), SdkApiKey.id.desc())
            .all())


def revoke_keys_by_ids(db: Session, workspace_id: Any, module_id: str, key_ids: Collection[Any]) -> int:
    """Revoke the listed active keys of ``module_id`` in ``workspace_id`` in ``db``'s transaction; how many."""
    ids = list(key_ids)
    if not ids:
        return 0
    return (db.query(SdkApiKey)
            .filter(
                SdkApiKey.workspace_id == workspace_id,
                SdkApiKey.module_id == module_id,
                SdkApiKey.is_active.is_(True),
                SdkApiKey.id.in_(ids),
            )
            .update({SdkApiKey.is_active: False}, synchronize_session=False))


def revoke_module_keys(db: Session, workspace_id: Any, module_id: str) -> int:
    """Revoke every active key of ``module_id`` in ``workspace_id`` in ``db``'s transaction; how many."""
    return (db.query(SdkApiKey)
            .filter(SdkApiKey.workspace_id == workspace_id, SdkApiKey.module_id == module_id,
                    SdkApiKey.is_active.is_(True))
            .update({SdkApiKey.is_active: False}, synchronize_session=False))


def revoke_keys_everywhere(db: Session, module_id: str) -> int:
    """Revoke every active key of ``module_id`` in every workspace, in ``db``'s transaction; how many.
    Only package removal calls it, from the system admin's route."""
    return (db.query(SdkApiKey)
            .filter(SdkApiKey.module_id == module_id, SdkApiKey.is_active.is_(True))
            .update({SdkApiKey.is_active: False}, synchronize_session=False))


__all__ = [
    "INSTALL_TAG", "MODULE_KEY_NAME", "MODULE_KEY_TYPE", "MODULE_TAG_PREFIX", "MintedKey", "active_module_keys",
    "add_module_key", "is_host_tag", "module_tag", "revoke_keys_by_ids", "revoke_keys_everywhere", "revoke_module_keys",
    "without_host_tags",
]
