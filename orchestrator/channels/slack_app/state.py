"""The OAuth ``state`` of an "Add to Slack" (PRD-314 §4.2).

Random, single-use, good for ten minutes and bound to the workspace and the person who pressed the button.
It is stored the way ``core/credentials/drivers/oauth2_pkce.py`` stores its own (an encrypted
``system_settings`` row keyed by the state's hash, so any worker can answer the callback), in a category of
its own: that store is tied to a credential id, and a state of one flow must never pass in the other.

A state that is asked for by another person or workspace is refused and left alone, so nobody can use up
somebody else's. The one that matches is deleted before the code is exchanged; of two callbacks at once,
one finds the row and the other is refused.
"""
from __future__ import annotations

import hashlib
import logging
import secrets
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Optional

from sqlalchemy.orm import Session

from core.credentials.encryption import get_encryption_service
from core.models.system_settings import SystemSetting

logger = logging.getLogger(__name__)

STATE_CATEGORY = "slack_oauth_state"
STATE_KEY_PREFIX = "slack_oauth:"
STATE_TTL_SECONDS = 600
_KEPT_AFTER_EXPIRY = timedelta(hours=1)
STATE_REFUSED = "This Slack sign-in has expired or was already used. Press Add to Slack to start again."


class SlackStateError(ValueError):
    """The state is unknown, used, expired, or belongs to another person or workspace. One message for all."""

    def __init__(self) -> None:
        super().__init__(STATE_REFUSED)


def _key_of(state: str) -> str:
    return STATE_KEY_PREFIX + hashlib.sha256(state.encode("utf-8")).hexdigest()


def _prune(db: Session) -> None:
    """Removes the states nobody came back with."""
    cutoff = datetime.now(timezone.utc) - timedelta(seconds=STATE_TTL_SECONDS) - _KEPT_AFTER_EXPIRY
    db.query(SystemSetting).filter(
        SystemSetting.category == STATE_CATEGORY, SystemSetting.created_at < cutoff,
    ).delete(synchronize_session=False)


def issue_state(db: Session, workspace_id: Any, person: str) -> str:
    """A new state for ``person`` in ``workspace_id``, saved and committed."""
    state = secrets.token_urlsafe(32)
    bound = {"workspace_id": str(workspace_id), "person": person, "issued_at": time.time()}
    _prune(db)
    db.add(SystemSetting(
        category=STATE_CATEGORY, key=_key_of(state), value=get_encryption_service().encrypt_dict(bound),
        value_type="string", is_sensitive=True,
    ))
    db.commit()
    return state


def _bound_to(row: SystemSetting) -> Optional[Dict[str, Any]]:
    try:
        return get_encryption_service().decrypt_dict(row.value)
    except Exception:  # noqa: BLE001 — logged; a state that cannot be read is refused
        logger.exception("[slack-app] a stored OAuth state could not be read")
        return None


def consume_state(db: Session, state: str, workspace_id: Any, person: str) -> None:
    """Uses up ``state`` for this person in this workspace, or raises ``SlackStateError``. Commits."""
    row = db.query(SystemSetting).filter(
        SystemSetting.category == STATE_CATEGORY, SystemSetting.key == _key_of(state),
    ).first()
    bound = _bound_to(row) if row is not None else None
    if bound is None or bound.get("workspace_id") != str(workspace_id) or bound.get("person") != person:
        raise SlackStateError()
    taken = db.query(SystemSetting).filter(SystemSetting.id == row.id).delete(synchronize_session=False)
    db.commit()
    if taken != 1 or time.time() - float(bound.get("issued_at") or 0) > STATE_TTL_SECONDS:
        raise SlackStateError()


__all__ = ["STATE_CATEGORY", "STATE_REFUSED", "STATE_TTL_SECONDS", "SlackStateError", "consume_state", "issue_state"]
