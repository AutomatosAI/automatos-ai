"""PRD-313 §4.6: each audit row is signed as it is written, and a changed one is caught.

The writer calls ``sign`` on every row. The signature is an HMAC-SHA256 of the row's hash (``audit_canonical``)
with a key from the environment, ``AUDIT_SIGNING_KEY``, which is never in the database. A row holds the name of
the key that signed it, so a key can be replaced: the one before it goes into ``AUDIT_SIGNING_KEYS_PREVIOUS``,
which checks and never signs. With no key a row gets its digests and no signature.

``check`` says what is wrong with a row read back. An erasure leaves a signed ``mark`` on each part it empties, so
that a true one can be told from a part that somebody emptied. So an erasure in signed rows needs a key: with none,
it is refused, and can be run again once a key is set, any key.
"""
from __future__ import annotations

import hashlib
import hmac
import logging
import secrets
import uuid
from functools import lru_cache
from typing import Any, Dict, Mapping, NamedTuple, Optional

from core.workspaces.audit_canonical import ACTOR, CONTENT, canonical, part_digest, row_hash

logger = logging.getLogger(__name__)

MIN_KEY_LENGTH = 32
MARK_VERSION = "automatos-audit-erased-1"
ACTOR_PART, CONTENT_PART = "actor", "content"
PARTS = {ACTOR_PART: ACTOR, CONTENT_PART: CONTENT}
# What ``check`` answers.
INTACT, NOT_SIGNED, ALTERED, KEY_UNKNOWN = "intact", "not_signed", "altered", "key_unknown"


class Key(NamedTuple):
    name: str
    secret: bytes


class NoKey(RuntimeError):
    """A signed row may not lose a part without a signed mark: it would read as altered for good."""


@lru_cache(maxsize=32)
def _key(secret: str) -> Key:
    """Its name is made from it, so two installs or two workers never give one name to two keys."""
    given = secret.encode("utf-8", "surrogateescape")  # the bytes of the environment, whatever they are
    return Key(hashlib.sha256(b"automatos-audit-key:" + given).hexdigest()[:16], given)


@lru_cache(maxsize=32)  # so that each is said once, and not for every row
def _signs(secret: str) -> Optional[Key]:
    if not secret:
        logger.warning("[audit] AUDIT_SIGNING_KEY is not set, so audit rows are not signed")
        return None
    if len(secret) < MIN_KEY_LENGTH:
        logger.error("[audit] AUDIT_SIGNING_KEY is shorter than %d characters, so audit rows are not signed", MIN_KEY_LENGTH)
        return None
    return _key(secret)


def signing_key() -> Optional[Key]:
    """The key new rows are signed with, or None. One too short to be safe is not used."""
    from config import config

    return _signs(config.AUDIT_SIGNING_KEY)


def known_keys() -> Dict[str, Key]:
    """Every key a signature may have been made with, by name."""
    from config import config

    now = signing_key()
    before = (secret.strip() for secret in config.AUDIT_SIGNING_KEYS_PREVIOUS.split(","))
    return {key.name: key for key in (*([now] if now else []), *(_key(secret) for secret in before if secret))}


def signature(key: Key, said: str) -> str:
    return hmac.new(key.secret, said.encode("utf-8"), hashlib.sha256).hexdigest()


def is_signed_by(keys: Mapping[str, Key], name: Optional[str], said: str, given: Optional[str]) -> bool:
    key = keys.get(name or "")
    return key is not None and hmac.compare_digest(signature(key, said).encode(), (given or "").encode())


def sign(row: Any) -> None:
    """Give an ``AuditLog`` that is about to be inserted its event id, digests and signature. Its values must be
    the ones the database will keep."""
    row.event_id = row.event_id or uuid.uuid4()
    row.actor_salt, row.content_salt = secrets.token_hex(32), secrets.token_hex(32)
    said = values(row)
    row.actor_digest = part_digest(said, ACTOR, row.actor_salt)
    row.content_digest = part_digest(said, CONTENT, row.content_salt)
    key = signing_key()
    row.key_id = key.name if key else None
    row.signature = signature(key, row_hash(values(row))) if key else None


def values(row: Any) -> Dict[str, Any]:
    """An ``AuditLog`` as the mapping that the functions here read."""
    return {column.name: getattr(row, column.name) for column in type(row).__table__.columns}


def mark(row: Mapping[str, Any], part: str) -> Optional[str]:
    """What an erasure leaves on a part it empties. None for a row that has no digests or, with no key, no
    signature."""
    if row["event_id"] is None:
        return None
    key = signing_key()
    if key is None and row["signature"] is not None:
        raise NoKey("rows of the audit log are signed, so an erasure in them needs AUDIT_SIGNING_KEY to be set")
    return f"{key.name}:{signature(key, _erased(row, part))}" if key else None


def _erased(row: Mapping[str, Any], part: str) -> str:
    """Which part of which row. The digest that stays ties the mark to what the part held."""
    return canonical([MARK_VERSION, part, row["id"], row["event_id"], row[f"{part}_digest"]])


def check(row: Mapping[str, Any], keys: Mapping[str, Key]) -> str:
    """What the row's own values say about it. Whether it is one of the rows there should be is the seals' work."""
    if row["event_id"] is None or row["actor_digest"] is None or row["content_digest"] is None:
        return NOT_SIGNED if row["signature"] is None else ALTERED
    parts = {_part(row, part, keys) for part in PARTS}
    if ALTERED in parts:
        return ALTERED
    if row["signature"] is None:
        return NOT_SIGNED if KEY_UNKNOWN not in parts else KEY_UNKNOWN
    if row["key_id"] not in keys or KEY_UNKNOWN in parts:
        return KEY_UNKNOWN
    return INTACT if is_signed_by(keys, row["key_id"], row_hash(row), row["signature"]) else ALTERED


def _part(row: Mapping[str, Any], part: str, keys: Mapping[str, Key]) -> str:
    """Whether the part is what its digest says, or was emptied by an erasure that signed for it."""
    salt = row[f"{part}_salt"]
    if not row[f"{part}_erased"]:
        holds = salt is not None and part_digest(row, PARTS[part], salt) == row[f"{part}_digest"]
        return INTACT if holds else ALTERED
    if salt is not None or any(row[name] not in (None, {}) for name in PARTS[part]):
        return ALTERED
    if row[f"{part}_mark"] is None:  # an install with no key can sign neither the row nor the mark
        return INTACT if row["signature"] is None else ALTERED
    name, _, given = row[f"{part}_mark"].partition(":")
    if name not in keys:
        return KEY_UNKNOWN
    return INTACT if is_signed_by(keys, name, _erased(row, part), given) else ALTERED


__all__ = [
    "ACTOR_PART", "ALTERED", "CONTENT_PART", "INTACT", "KEY_UNKNOWN", "MIN_KEY_LENGTH", "NOT_SIGNED", "Key", "NoKey",
    "check", "is_signed_by", "known_keys", "mark", "sign", "signature", "signing_key", "values",
]
