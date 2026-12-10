"""Zero-downtime standalone rotation for a module's service key (Core Issue #1840).

A workspace manager can rotate an enabled module's service key without switching the module off:

* **Rotate** (``rotate_key``), in one transaction under the host's lock order (the package row ``FOR SHARE``,
  then the workspace's ``WorkspaceModule`` row ``FOR UPDATE``):
  - refused unless the module is allowed, present, switched on, not read-only, and declares scopes for a
    service key;
  - mints a new server key (``ak_srv_``) with the manifest's current scopes, strictly newer than the
    existing active keys so ordering is deterministic even within one transaction;
  - keeps the live key (``existing[-1]``, the oldest non-expired active key) valid for a bounded overlap
    window (``OVERLAP_TTL``, 24 hours, tightened on first rotation and never extended on subsequent ones)
    and replaces any pending newer key(s) so an operator who loses the one-time secret can rotate again
    with zero downtime for running services;
  - writes a ``module:key_rotated`` audit row (never recording the secret) and commits everything together.
* **Revoke previous** (``revoke_previous_keys``), under the same lock order:
  - revokes every active key of the module in the workspace except the newest active key;
  - when ``expected_previous_key_id`` is supplied and does not match the current previous key, refuses with
    a conflict so a stale page cannot revoke a different key;
  - refused when the module is not switched on or has no previous key to revoke;
  - writes a ``module:previous_key_revoked`` audit row and commits together.

Switching the module off or removing its package continues to revoke every active key (current and previous).
Every read and write is scoped to the actor's workspace.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Optional, Tuple
from uuid import UUID

from sqlalchemy.orm import Session

from core.models.module_host import ModulePackage
from core.models.sdk_api_keys import SdkApiKey
from services.module_host.module_keys import MintedKey, active_module_keys, add_module_key, revoke_keys_by_ids
from services.module_host.packages import Actor, audit_row, locked_package
from services.module_host.states import ModuleState, state_of
from services.module_host.switching import GONE, PackageGone, SwitchRefused, locked_choice

KEY_ROTATED = "module:key_rotated"
PREVIOUS_KEY_REVOKED = "module:previous_key_revoked"
OVERLAP_TTL = timedelta(hours=24)

UNREADABLE = "The stored manifest of {module} no longer reads, so its key can't be rotated."
CANNOT_ROTATE = "{module}'s key can't be rotated right now. {reason}"
READ_ONLY_ROTATE = "{module} is read-only in this workspace, so its key can't be rotated. {reason}"
NOT_ON = "{module} is not switched on in this workspace, so its key can't be rotated."
NO_SERVICE_KEY = "{module} does not use a service key, so there is no key to rotate."
REVOKE_NOT_ON = "{module} is not switched on in this workspace."
NO_PREVIOUS_KEY = "{module} has no previous key to revoke in this workspace."
STALE_PREVIOUS_KEY = (
    "The previous key for {module} has changed since this page loaded. "
    "Refresh and check which key is active before revoking."
)


class KeyRotationRefused(SwitchRefused):
    """A key rotation or previous-key revocation the host refuses; nothing was changed."""


@dataclass(frozen=True)
class RotatedKey:
    """The module's state after rotation, the newly minted key (secret shown once), and overlap metadata."""

    state: ModuleState
    key: MintedKey
    previous_key_id: Optional[str]
    previous_key_prefix: Optional[str]
    previous_key_expires_at: Optional[datetime]
    stale_keys_revoked: int


@dataclass(frozen=True)
class RevokedPreviousKeys:
    """The module's state after revoking previous overlap key(s), and how many were revoked."""

    state: ModuleState
    revoked_count: int
    revoked_key_ids: Tuple[str, ...]


def rotate_key(db: Session, actor: Actor, package: ModulePackage) -> RotatedKey:
    """Mint a new service key for an ``on`` module while keeping the live key valid for a bounded overlap."""
    workspace_id, module_id = actor.workspace_id, package.module_id
    current = _locked_package_or_gone(db, module_id)
    locked_choice(db, workspace_id, module_id, create=False)
    state = state_of(db, workspace_id, current)
    refusal = _rotate_refusal(module_id, state)
    if refusal is not None:
        db.rollback()
        raise KeyRotationRefused(refusal)
    now = datetime.now(timezone.utc)
    existing = active_module_keys(db, workspace_id, module_id, now=now)
    previous = existing[-1] if existing else None
    pending = existing[:-1]
    stale_revoked = (revoke_keys_by_ids(db, workspace_id, module_id, [key.id for key in pending])
                     if pending else 0)
    previous_expires_at = _tighten_overlap_expiry(previous, now) if previous is not None else None
    minted = add_module_key(db, workspace_id, state.manifest,
                            created_at=_next_created_at(existing[0] if existing else None, now))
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
        "previous_key_expires_at": previous_expires_at.isoformat() if previous_expires_at else None,
        "stale_keys_revoked": stale_revoked,
    }
    db.add(audit_row(actor, KEY_ROTATED, module_id, details, name=state.manifest.name))
    db.commit()
    return RotatedKey(
        state=_fresh_state(db, workspace_id, current),
        key=minted,
        previous_key_id=str(previous.id) if previous else None,
        previous_key_prefix=previous.key_prefix if previous else None,
        previous_key_expires_at=previous_expires_at,
        stale_keys_revoked=stale_revoked,
    )


def revoke_previous_keys(db: Session, actor: Actor, package: ModulePackage, *,
                         expected_previous_key_id: Optional[UUID | str] = None) -> RevokedPreviousKeys:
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
    if expected_previous_key_id is not None and str(older[0].id) != str(expected_previous_key_id):
        db.rollback()
        raise KeyRotationRefused(STALE_PREVIOUS_KEY.format(module=module_id))
    revoked = revoke_keys_by_ids(db, workspace_id, module_id, [key.id for key in older])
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


def _as_utc(value: datetime) -> datetime:
    return value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)


def _tighten_overlap_expiry(previous: SdkApiKey, now: datetime) -> datetime:
    """Bound ``previous.expires_at`` to at most ``now + OVERLAP_TTL`` without extending an earlier expiry."""
    deadline = now + OVERLAP_TTL
    if previous.expires_at is None or _as_utc(previous.expires_at) > deadline:
        previous.expires_at = deadline
    return _as_utc(previous.expires_at)


def _next_created_at(latest: Optional[SdkApiKey], now: datetime) -> datetime:
    """A UTC timestamp strictly greater than ``latest.created_at``, even inside one transaction."""
    if latest is None or latest.created_at is None:
        return now
    return max(now, _as_utc(latest.created_at) + timedelta(microseconds=1))


def _fresh_state(db: Session, workspace_id: Any, package: ModulePackage) -> ModuleState:
    db.expire_all()
    state = state_of(db, workspace_id, db.get(ModulePackage, package.module_id) or package)
    if state is None:
        raise KeyRotationRefused(UNREADABLE.format(module=package.module_id))
    return state


__all__ = [
    "CANNOT_ROTATE", "KEY_ROTATED", "NO_PREVIOUS_KEY", "NO_SERVICE_KEY", "NOT_ON", "OVERLAP_TTL",
    "PREVIOUS_KEY_REVOKED", "READ_ONLY_ROTATE", "REVOKE_NOT_ON", "STALE_PREVIOUS_KEY", "UNREADABLE",
    "KeyRotationRefused", "RevokedPreviousKeys", "RotatedKey", "revoke_previous_keys", "rotate_key",
]
