"""PRD-300 §5.4 (23 Dec 2026): the people answerable for what a server key or an agent saves, as ``users.id``.

Where the edition asks for approval, a version a key or an agent saved waits for a manager other than the people
behind it (``makers.ACCOUNTABLE``). This module turns the names a row keeps into those people:

* ``person_named``: a ``users.id``, an email or a Clerk user ID, as the rows name a person, to their ``users.id``;
* ``minter_of``: a server key (``sdk:<id>``) to the person who made it (``sdk_api_keys.minted_by_user_id``);
* ``answerable``: a set of such names (a key's among them) to the sorted ``users.id`` texts.

Whoever cannot be named (an empty name, a person with no row, a key made before its maker was kept, a key of
another workspace) is ``UNKNOWN_PERSON``, which no approval accepts. Nothing here writes.
"""
from __future__ import annotations

from typing import Any, Iterable, Optional, Tuple
from uuid import UUID

from sqlalchemy.orm import Session

from core.auth.clerk_person import clerk_person_row
from services.dashboards.makers import UNKNOWN_PERSON

KEY_PREFIX = "sdk:"  # modules.tools.execution.key_asks.PRINCIPAL_PREFIX


def person_named(db: Session, name: Any) -> str:
    """The ``users.id`` (as text) of the person ``name`` names: a bare number, an email or a Clerk user ID; unknown
    when nobody is found."""
    from core.models.core import User

    text = str(name or "").strip()
    if not text or text == UNKNOWN_PERSON:
        return UNKNOWN_PERSON
    if text.isdigit():
        return text
    if "@" in text:
        row = db.query(User.id).filter(User.email == text).order_by(User.id).first()
    else:
        row = clerk_person_row(db, text)
    return str(row[0]) if row else UNKNOWN_PERSON


def _key_id(principal: Any) -> Optional[UUID]:
    """The key id ``sdk:<id>`` names, or None."""
    text = str(principal or "")
    if not text.startswith(KEY_PREFIX):
        return None
    try:
        return UUID(text[len(KEY_PREFIX):])
    except ValueError:
        return None


def minter_of(db: Session, workspace_id: Any, principal: Any) -> str:
    """The ``users.id`` (as text) of the person who made the workspace's key ``principal``; unknown for a key not
    found here, or one nobody is recorded as making."""
    from core.models.sdk_api_keys import SdkApiKey

    key_id = _key_id(principal)
    if key_id is None or workspace_id is None:
        return UNKNOWN_PERSON
    row = (db.query(SdkApiKey.minted_by_user_id)
           .filter(SdkApiKey.id == key_id, SdkApiKey.workspace_id == UUID(str(workspace_id))).first())
    return str(row[0]) if row and row[0] is not None else UNKNOWN_PERSON


def answerable(db: Session, workspace_id: Any, names: Iterable[Any]) -> Tuple[str, ...]:
    """The people ``names`` stand for, sorted: a key by the person who made it, anyone else by ``person_named``."""
    people = {minter_of(db, workspace_id, name) if str(name or "").startswith(KEY_PREFIX) else person_named(db, name)
              for name in names}
    return tuple(sorted(people))


__all__ = ["answerable", "minter_of", "person_named"]
