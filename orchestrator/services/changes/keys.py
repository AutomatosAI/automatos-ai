"""PRD-316 §4.2, §11.5: a person's own approval keys.

Adding one proves two things at once: that they hold the private half, and that the passkey confirms who is using
it. The browser signs a short statement naming the workspace, the person, the key and the time, so core has nothing
to remember between asking and receiving. Core holding a key gives it no power: the Executor counts only the keys in
its own configuration, which someone on the customer's side adds.
"""
from __future__ import annotations

import base64
import binascii
import hashlib
from dataclasses import dataclass
from datetime import datetime
from typing import Any, List, Mapping

from sqlalchemy.orm import Session

from core.models.change_proposals import KEY_NAME_MAX, ApproverKey
from core.workspaces.audit import AuditService
from services.changes.approvals import subject_of
from services.changes.canonical import CanonicalError, domain_bytes
from services.changes.passkeys import NOT_THE_PERSON, WRONG_SITE, PasskeyError, key_id, load_public_key, read_signature, signature_problem
from services.changes.records import CONFLICT, NOT_FOUND, UNPROCESSABLE, ChangeProblem, as_uuid
from services.changes.signing import forget_key

SCHEMA = "automatos.approver-key.v1"
STATEMENT_LIVES_SECONDS = 300
MAX_KEYS = 10
MAX_CREDENTIAL_ID_BYTES = 1_023  # the most WebAuthn allows
TOO_OLD = "That took too long, or this device's clock is wrong. Start again."
NOT_PROVED = "The new passkey could not be confirmed, so it was not added. Try again."
TOO_MANY = f"You already have {MAX_KEYS} approval keys here. Remove one you no longer use first."
WAS_REMOVED = "This key was removed and can't be added again. Make a new one."
SOMEONE_ELSES = "This key is already registered here to another person."
NO_SUCH_KEY = "You have no such approval key in this workspace."


@dataclass(frozen=True)
class NewKey:
    """A passkey a person has just made."""

    name: str
    public_key: str
    credential_id: str
    issued_at: int
    parts: Mapping[str, Any]


def statement_challenge(workspace_id: Any, user_pk: int, new: NewKey) -> bytes:
    """What the new passkey was asked to sign (§11.5)."""
    statement = {"schema": SCHEMA, "workspace": str(workspace_id), "subject": subject_of(user_pk),
                 "public_key": new.public_key, "name": new.name, "issued_at": new.issued_at}
    return hashlib.sha256(domain_bytes(SCHEMA, statement)).digest()


def _check_credential_id(text: str) -> None:
    try:
        raw = base64.b64decode(text + "=" * (-len(text) % 4), altchars=b"-_", validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ChangeProblem(UNPROCESSABLE, "credential_id is not valid base64url") from exc
    if not 1 <= len(raw) <= MAX_CREDENTIAL_ID_BYTES:
        raise ChangeProblem(UNPROCESSABLE, "credential_id has the wrong length")


def _proved(workspace_id: Any, user_pk: int, new: NewKey, site: str) -> bool:
    """Check the proof, and answer whether this passkey may be copied between its owner's devices."""
    try:
        load_public_key(new.public_key)
        signature = read_signature(new.parts)
        problem = signature_problem(signature, public_key=new.public_key, site=site,
                                    challenge=statement_challenge(workspace_id, user_pk, new))
    except (PasskeyError, CanonicalError) as exc:
        raise ChangeProblem(UNPROCESSABLE, str(exc)) from exc
    if problem is not None:
        raise ChangeProblem(UNPROCESSABLE, problem if problem in (WRONG_SITE, NOT_THE_PERSON) else NOT_PROVED)
    return signature.synced


def keys_of(db: Session, workspace_id: Any, user_pk: int) -> List[ApproverKey]:
    """The person's working keys here, oldest first."""
    return (db.query(ApproverKey)
            .filter(ApproverKey.workspace_id == workspace_id, ApproverKey.user_id == user_pk,
                    ApproverKey.removed_at.is_(None))
            .order_by(ApproverKey.created_at).all())


def add_key(db: Session, workspace_id: Any, user_pk: int, new: NewKey, *, site: str, now: datetime) -> ApproverKey:
    """Register the person's own new passkey. The caller commits."""
    if abs(int(now.timestamp()) - new.issued_at) > STATEMENT_LIVES_SECONDS:
        raise ChangeProblem(UNPROCESSABLE, TOO_OLD)
    if not new.name.strip() or len(new.name) > KEY_NAME_MAX:
        raise ChangeProblem(UNPROCESSABLE, f"Give the key a name of at most {KEY_NAME_MAX} characters.")
    _check_credential_id(new.credential_id)
    synced = _proved(workspace_id, user_pk, new, site)
    keyid = key_id(new.public_key)
    held = (db.query(ApproverKey)
            .filter(ApproverKey.workspace_id == workspace_id, ApproverKey.keyid == keyid).first())
    if held is not None:
        if held.user_id != user_pk:
            raise ChangeProblem(CONFLICT, SOMEONE_ELSES)
        if held.removed_at is not None:
            raise ChangeProblem(CONFLICT, WAS_REMOVED)
        return held
    if len(keys_of(db, workspace_id, user_pk)) >= MAX_KEYS:
        raise ChangeProblem(CONFLICT, TOO_MANY)
    key = ApproverKey(workspace_id=workspace_id, user_id=user_pk, keyid=keyid, credential_id=new.credential_id,
                      public_key=new.public_key, name=new.name.strip(), synced=synced, created_at=now)
    db.add(key)
    db.flush()
    _audit(db, key, "approver_key:added")
    return key


def remove_key(db: Session, workspace_id: Any, user_pk: int, key_row_id: Any, *, now: datetime) -> ApproverKey:
    """Stop one of the person's keys working in core, and with it every signature it made that still waits. The key is
    marked first: a signature being made with it now either finished before this, and is dropped, or finds no key."""
    wanted = as_uuid(key_row_id)
    key = next((k for k in keys_of(db, workspace_id, user_pk) if k.id == wanted), None)
    if key is None:
        raise ChangeProblem(NOT_FOUND, NO_SUCH_KEY)
    key.removed_at = now
    db.flush()
    forget_key(db, workspace_id, key.keyid, user_pk=user_pk, now=now)
    _audit(db, key, "approver_key:removed")
    return key


def _audit(db: Session, key: ApproverKey, action: str) -> None:
    AuditService(db).add(str(key.workspace_id), key.user_id, action, resource_type="approver_key",
                         resource_id=str(key.id), resource_name=key.name, details={"keyid": key.keyid, "synced": key.synced})
