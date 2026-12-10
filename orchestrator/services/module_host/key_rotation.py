"""Zero-downtime standalone rotation for a module's service key (Core Issue #1840).

A workspace manager can rotate an enabled module's service key without switching the module off:

* **Rotate** (``rotate_key``), in one transaction under the host's lock order (the package row ``FOR SHARE``,
  then the workspace's ``WorkspaceModule`` row ``FOR UPDATE``):
  - refused unless the module is allowed, present, switched on, not read-only, and declares scopes for a
    service key;
  - mints a new server key (``ak_srv_``) with the manifest's current scopes, strictly newer than the
    existing active key so ordering is deterministic even within one transaction;
  - keeps the immediately preceding active key valid (overlap window) so running module services keep
    authenticating while operators update their secret store; any older stale active key beyond that single
    overlap key is revoked so at most two keys are active at once;
  - writes a ``module:key_rotated`` audit row (never recording the secret) and commits everything together.
* **Revoke previous** (``revoke_previous_keys``), under the same lock order:
  - revokes every active key of the module in the workspace except the newest active key;
  - refused when the module is not switched on or has no previous key to revoke;
  - writes a ``module:previous_key_revoked`` audit row and commits together.

Switching the module off or removing its package continues to revoke every active key (current and previous).
Every read and write is scoped to the actor's workspace.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Optional, Tuple

from sqlalchemy.orm import Session

from core.models.module_host import ModulePackage
from core.models.sdk_api_keys import SdkApiKey
from services.module_host.module_keys import MintedKey, active_module_keys, add_module_key, revoke_keys_except
from services.module_host.packages import Actor, audit_row, locked_package
from services.module_host.states import ModuleState, state_of
from services.module_host.switching import GONE, PackageGone, SwitchRefused, locked_choice

KEY_ROTATED = "module:key_rotated"
PREVIOUS_KEY_REVOKED = "module:previous_key_revoked"

UNREADABLE = "The stored manifest of {module} no longer reads, so its key can't be rotated."
CANNOT_ROTATE = "{module}'s key can't be rotated right now. {reason}"
READ_ONLY_ROTATE = "{module} is read-only in this workspace, so its key can't be rotated. {reason}"
NOT_ON = "{module} is not switched on in this workspace, so its key can't be rotated."
NO_SERVICE_KEY = "{module} does not use a service key, so there is no key to rotate."
REVOKE_NOT_ON = "{module} is not switched on in this workspace."
NO_PREVIOUS_KEY = "{module} has no previous key to revoke in this workspace."


class KeyRotationRefused(SwitchRefused):
    """A key rotation or previous-key revocation the host refuses; nothing was changed."""


@dataclass(frozen=True)
class RotatedKey:
    """The module's state after rotation, the newly minted key (secret shown once), and overlap metadata."""

    state: ModuleState
    key: MintedKey
    previous_key_id: Optional[str]
    previous_key_prefix: Optional[str]
    stale_keys_revoked: int


@dataclass(frozen=True)
class RevokedPreviousKeys:
    """The module's state after revoking previous overlap key(s), and how many were revoked."""

    state: ModuleState
    revoked_count: int
    revoked_key_ids: Tuple[str, ...]


def rotate_key(db: Session, actor: Actor, package: ModulePackage) -> RotatedKey:
    """Mint a new service key for an ``on`` module while keeping the previous active key valid for overlap."""
    workspace_id, module_id = actor.workspace_id, package.module_id
    current = _locked_package_or_gone(db, module_id)
    locked_choice(db, workspace_id, module_id, create=False)
    state = state_of(db, workspace_id, current)
    refusal = _rotate_refusal(module_id, state)
    if refusal is not None:
        db.rollback()
        raise KeyRotationRefused(refusal)
    existing = active_module_keys(db, workspace_id, module_id)
    previous = existing[0] if existing else None
    stale_revoked = (revoke_keys_except(db, workspace_id, module_id, {previous.id})
                     if previous is not None and len(existing) > 1 else 0)
    minted = add_module_key(db, workspace_id, state.manifest, created_at=_next_created_at(previous))
    if minted is None:
        db.rollback()
        raise KeyRotationRefused(NO_SERVICE_KEY.format(module=module_id))
    details = {
        "version": current.version,
        "scopes": list(state.manifest.scopes),
        "key_id": minted.id,
        "key_prefix": minted.prefix,
        "previous_key_id": str(previous.id) if previous else None,
        "previous_key_prefix": previous.key_prefix if previous else None,
        "stale_keys_revoked": stale_revoked,
    }
    db.add(audit_row(actor, KEY_ROTATED, module_id, details, name=state.manifest.name))
    db.commit()
    return RotatedKey(
        state=_fresh_state(db, workspace_id, current),
        key=minted,
        previous_key_id=str(previous.id) if previous else None,
        previous_key_prefix=previous.key_prefix if previous else None,
        stale_keys_revoked=stale_revoked,
    )


def revoke_previous_keys(db: Session, actor: Actor, package: ModulePackage) -> RevokedPreviousKeys:
    """Revoke every active key of ``package`` in the actor's workspace except the newest active key."""
    workspace_id, module_id = actor.workspace_id, package.module_id
    current = _locked_package_or_gone(db, module_id)
    locked_choice(db, workspace_id, module_id, create=False)
    state = state_of(db, workspace_id, current)
    if state is None:
        db.rollback()
        raise KeyRotationRefused(UNREADABLE.format(module=module_id))
    if not state.on.value:
        db.rollback()
        raise KeyRotationRefused(REVOKE_NOT_ON.format(module=module_id))
    existing = active_module_keys(db, workspace_id, module_id)
    if len(existing) <= 1:
        db.rollback()
        raise KeyRotationRefused(NO_PREVIOUS_KEY.format(module=module_id))
    newest, older = existing[0], existing[1:]
    revoked = revoke_keys_except(db, workspace_id, module_id, {newest.id})
    revoked_ids = tuple(str(key.id) for key in older)
    details = {
        "version": current.version,
        "kept_key_id": str(newest.id),
        "kept_key_prefix": newest.key_prefix,
        "revoked_key_ids": list(revoked_ids),
        "revoked_key_prefixes": [key.key_prefix for key in older],
        "keys_revoked": revoked,
    }
    db.add(audit_row(actor, PREVIOUS_KEY_REVOKED, module_id, details, name=state.manifest.name))
    db.commit()
    return RevokedPreviousKeys(
        state=_fresh_state(db, workspace_id, current),
        revoked_count=revoked,
        revoked_key_ids=revoked_ids,
    )


def _locked_package_or_gone(db: Session, module_id: str) -> ModulePackage:
    current = locked_package(db, module_id, share=True)
    if current is None:
        db.rollback()
        raise PackageGone(GONE.format(module=module_id))
    return current


def _rotate_refusal(module_id: str, state: Optional[ModuleState]) -> Optional[str]:
    if state is None:
        return UNREADABLE.format(module=module_id)
    if not state.allowed.value:
        return CANNOT_ROTATE.format(module=module_id, reason=state.allowed.reason)
    if not state.present.value:
        return CANNOT_ROTATE.format(module=module_id, reason=state.present.reason)
    if state.read_only:
        return READ_ONLY_ROTATE.format(module=module_id, reason=state.read_only_reason)
    if not state.on.value:
        return NOT_ON.format(module=module_id)
    if not state.manifest.scopes:
        return NO_SERVICE_KEY.format(module=module_id)
    return None


def _next_created_at(previous: Optional[SdkApiKey]) -> datetime:
    """A UTC timestamp strictly greater than ``previous.created_at``, even inside one transaction."""
    now = datetime.now(timezone.utc)
    if previous is None or previous.created_at is None:
        return now
    prev_at = previous.created_at
    if prev_at.tzinfo is None:
        prev_at = prev_at.replace(tzinfo=timezone.utc)
    return max(now, prev_at + timedelta(microseconds=1))


def _fresh_state(db: Session, workspace_id: Any, package: ModulePackage) -> ModuleState:
    db.expire_all()
    state = state_of(db, workspace_id, db.get(ModulePackage, package.module_id) or package)
    if state is None:
        raise KeyRotationRefused(UNREADABLE.format(module=package.module_id))
    return state


__all__ = [
    "CANNOT_ROTATE", "KEY_ROTATED", "NO_PREVIOUS_KEY", "NO_SERVICE_KEY", "NOT_ON", "PREVIOUS_KEY_REVOKED",
    "READ_ONLY_ROTATE", "REVOKE_NOT_ON", "UNREADABLE", "KeyRotationRefused", "RevokedPreviousKeys", "RotatedKey",
    "revoke_previous_keys", "rotate_key",
]
