"""The install's own stored provider keys: where they are kept, and the one read of them.

A system admin sets the install's provider keys in System Settings (``PUT /api/keys/platform``), and
they are kept in the install's own workspace (``install_workspace_id``): the operator workspace where
the install names one (``PLATFORM_KEY_WORKSPACE_ID``), else the default workspace
(``DEFAULT_WORKSPACE_ID``, the local edition's one workspace).

The install's lane reads only the install's own rows: a credential of an install-key name
(``CREDENTIAL_NAME_FORMS``) in the install's own workspace, or one that belongs to no workspace. A
credential of the same name in any other workspace belongs to that workspace, and nothing here reads,
counts or reports it as the install's. Every reader of the install's stored keys goes through this
module: the key resolver's stored tier (``core.llm.key_resolver``), the settings tiers
(``core.llm.manager.get_credential_data``), the access answer (``services.provider_access``) and the
status route (``GET /api/keys/platform-status``).

Two kinds of read:

* ``install_credential_data`` decrypts one credential: the row is picked on the same conditions the
  presence read uses (active, unexpired, in the install's workspace or with no workspace), the install's
  row first, and decrypted by its id through ``CredentialStore.get_decrypted_credential``. Its answers, a
  credential found or none,
  are cached in this process for ``CACHE_SECONDS``, so a model call does not read the database each
  time. ``forget`` clears the cache: the routes that save and remove an install key call it, so this
  process sees the change at once, and another process within ``CACHE_SECONDS``. A read that fails is
  logged and answers "no key" for that name; it is never cached.
* ``providers_with_install_key`` answers presence only: one query that selects the ``name`` column.
  Nothing is decrypted or cached.
"""
from __future__ import annotations

import logging
import threading
import uuid
from datetime import datetime, timezone
from typing import Any, Callable, Dict, Hashable, Iterable, List, Optional, Tuple

from cachetools import TTLCache
from sqlalchemy import and_, func, or_
from sqlalchemy.orm import Session

from config import config
from core.models.credentials import Credential

logger = logging.getLogger(__name__)

# The names the install's stored key for a provider is kept under, in the order they are read.
CREDENTIAL_NAME_FORMS: Tuple[str, ...] = (
    "development_{slug}_api",
    "development_{slug}",
    "{slug}_api",
    "{slug}",
)
# The name System Settings saves the install's key under (``PUT /api/keys/platform``).
SAVED_NAME_FORM = "{slug}_api"
CACHE_SECONDS = 60
CACHE_ENTRIES = 512
# The name the credential store's access record gives this reader.
READER_NAME = "install_keys"
NO_INSTALL_WORKSPACE = (
    "This install has no workspace of its own to keep its keys in. "
    "Set PLATFORM_KEY_WORKSPACE_ID to the workspace that keeps them."
)

_cache: TTLCache = TTLCache(maxsize=CACHE_ENTRIES, ttl=CACHE_SECONDS)
_cache_lock = threading.Lock()
# How many times the cache has been forgotten (``forget``), under ``_cache_lock``: a read caches its answer
# only if this has not moved since it began.
_generation: List[int] = [0]

RowFinder = Callable[[Session, Any], Optional[Credential]]


# ---------------------------------------------------------------------------
# Where the install's keys are kept
# ---------------------------------------------------------------------------


def install_workspace_id() -> Optional[uuid.UUID]:
    """The install's own workspace: the operator workspace where the install names one
    (``PLATFORM_KEY_WORKSPACE_ID``, as ``services.provider_access.operator_workspace_id`` reads it),
    else, on an install one person runs for themself, the default workspace (``DEFAULT_WORKSPACE_ID``, the
    local edition's one workspace). Where several people share the install (``multi_person``) the default
    workspace is one of theirs, so only a workspace the operator names keeps the install's keys.

    None when no workspace is named, or the one named is not a UUID (logged). Then only a row with no
    workspace is the install's, and the routes that save and remove a key refuse."""
    from core import editions
    from services.provider_access import operator_workspace_id

    if (config.PLATFORM_KEY_WORKSPACE_ID or "").strip():
        return operator_workspace_id()
    if editions.current().multi_person:
        return None
    raw = (config.DEFAULT_WORKSPACE_ID or "").strip()
    if not raw:
        return None
    try:
        return uuid.UUID(raw)
    except ValueError:
        logger.warning("DEFAULT_WORKSPACE_ID is not a UUID; the install's keys have no workspace to be kept in")
        return None


def is_install_workspace(workspace_id: Any) -> bool:
    """Whether ``workspace_id`` is the install's own workspace; never when the install has none."""
    own = install_workspace_id()
    return own is not None and str(workspace_id).lower() == str(own)


def install_key_names(provider: str) -> Tuple[str, ...]:
    """The names the install's stored key for ``provider`` is read under, in order."""
    return tuple(form.format(slug=provider) for form in CREDENTIAL_NAME_FORMS)


def saved_credential_name(provider: str) -> str:
    """The name System Settings saves the install's key for ``provider`` under."""
    return SAVED_NAME_FORM.format(slug=provider)


def _install_rows(workspace_id: Optional[uuid.UUID]) -> Any:
    """The install's own rows: in the install's workspace, or with no workspace."""
    if workspace_id is None:
        return Credential.workspace_id.is_(None)
    return or_(Credential.workspace_id == workspace_id, Credential.workspace_id.is_(None))


def install_key_rows(db: Session, provider: str, workspace_id: Optional[uuid.UUID]) -> List[Credential]:
    """Every active credential of the install's own (in ``workspace_id`` or with no workspace) under any of
    ``install_key_names(provider)``, expired or not, oldest first: all the lane could read for ``provider``,
    which a removal removes."""
    return (db.query(Credential)
            .filter(Credential.name.in_(install_key_names(provider)), Credential.is_active.is_(True),
                    _install_rows(workspace_id))
            .order_by(Credential.id)
            .all())


def _rows_elsewhere(workspace_id: Optional[uuid.UUID]) -> Any:
    """Rows of some workspace other than the install's."""
    if workspace_id is None:
        return Credential.workspace_id.isnot(None)
    return and_(Credential.workspace_id.isnot(None), Credential.workspace_id != workspace_id)


def _now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)  # the column is naive UTC


def _unexpired() -> Any:
    return or_(Credential.expires_at.is_(None), Credential.expires_at > _now())


# ---------------------------------------------------------------------------
# The install's lane: decrypted, cached
# ---------------------------------------------------------------------------


def install_key(provider: str) -> Optional[Tuple[str, str]]:
    """The install's stored key for ``provider`` and the name it is kept under: the first of
    ``install_key_names`` whose credential carries an ``api_key`` or ``api_token``. None when none does."""
    for name in install_key_names(provider):
        data = install_credential_data(name)
        key = data.get("api_key") or data.get("api_token")
        if key:
            return name, key
    return None


def install_credential_data(name: str) -> Dict[str, Any]:
    """The install's credential ``name``, decrypted, or {} when the install has no active, unexpired one of
    that name. The row is picked on the presence read's conditions (active, unexpired, the install's own),
    the install's workspace before a row with no workspace, then the oldest; it is decrypted by its id.
    Cached for ``CACHE_SECONDS``; a read that fails is logged, answers {} and is not cached."""
    workspace_id = install_workspace_id()

    def by_name(db: Session, _store: Any) -> Optional[Credential]:
        return (db.query(Credential)
                .filter(Credential.name == name, Credential.is_active.is_(True), _unexpired(),
                        _install_rows(workspace_id))
                .order_by(Credential.workspace_id.is_(None), Credential.id)
                .first())

    return _cached(("name", str(workspace_id), name), name, by_name)


def install_credential_data_of_type(type_name: str, environment: str) -> Dict[str, Any]:
    """The first of the install's active, unexpired credentials of type ``type_name`` in ``environment``
    (one in the install's workspace before one with no workspace, then by name), decrypted, or {}.
    Cached as ``install_credential_data`` is."""
    workspace_id = install_workspace_id()

    def by_type(db: Session, store: Any) -> Optional[Credential]:
        credential_type = store.get_credential_type_by_name(type_name)
        if credential_type is None:
            return None
        return (db.query(Credential)
                .filter(Credential.credential_type_id == credential_type.id, Credential.environment == environment,
                        Credential.is_active.is_(True), _unexpired(), _install_rows(workspace_id))
                .order_by(Credential.workspace_id.is_(None), Credential.name)
                .first())

    return _cached(("type", str(workspace_id), type_name, environment), type_name, by_type)


def _cached(cache_key: Hashable, label: str, find_row: RowFinder) -> Dict[str, Any]:
    """The cached answer for ``cache_key``, else ``_read``'s; {} and nothing cached when it fails.

    A read's answer is cached only when nothing was forgotten (``forget``) while it ran, so a read that
    began before a save or a removal never stores its answer over it: this process sees the change at once.
    Another process sees it when its own cached answer lapses, within ``CACHE_SECONDS``."""
    with _cache_lock:
        found = _cache.get(cache_key)
        began = _generation[0]
    if found is not None:
        return dict(found)
    try:
        data = _read(find_row)
    except Exception:
        logger.exception("The install's credential '%s' could not be read; no key from it this time", label)
        return {}
    with _cache_lock:
        if _generation[0] == began:
            _cache[cache_key] = dict(data)
    return dict(data)


def _read(find_row: RowFinder) -> Dict[str, Any]:
    """The row ``find_row`` finds, decrypted by the credential store, in a session of its own; {} for none
    or an expired one."""
    from core.credentials.service import CredentialStore
    from core.database.database import SessionLocal

    db = SessionLocal()
    try:
        store = CredentialStore(db)
        row = find_row(db, store)
        if row is None or (row.expires_at is not None and row.expires_at <= _now()):
            return {}
        return store.get_decrypted_credential(row.id, service_name=READER_NAME)
    finally:
        db.close()


def forget() -> None:
    """Clear this process's cache of the install's credentials, and start a new generation so no read
    begun before now caches its answer. The routes that save and remove an install key call it, so the
    next read in this process sees the change; other processes see it within ``CACHE_SECONDS``."""
    with _cache_lock:
        _generation[0] += 1
        _cache.clear()


# ---------------------------------------------------------------------------
# Presence: one query, nothing decrypted
# ---------------------------------------------------------------------------


def _slug_by_name(slugs: Iterable[str]) -> Dict[str, str]:
    return {form.format(slug=slug): slug for slug in slugs for form in CREDENTIAL_NAME_FORMS}


def providers_with_install_key(db: Session, slugs: Iterable[str]) -> List[str]:
    """Those of ``slugs`` with an active, unexpired credential of the install's own under one of its
    install-key names, sorted. One query that selects the ``name`` column; nothing is decrypted or
    cached. Raises when the store cannot be read."""
    slug_by_name = _slug_by_name(slugs)
    if not slug_by_name:
        return []
    rows = (
        db.query(Credential.name)
        .filter(Credential.name.in_(sorted(slug_by_name)), Credential.is_active.is_(True), _unexpired(),
                _install_rows(install_workspace_id()))
        .distinct()
        .all()
    )
    return sorted({slug_by_name[row.name] for row in rows})


def keys_kept_elsewhere(db: Session, slugs: Iterable[str]) -> Dict[str, int]:
    """For each of ``slugs`` the install holds no stored key for, but some other workspace holds an active
    credential under one of its install-key names: how many such credentials. Names and counts only."""
    wanted = list(slugs)
    slug_by_name = _slug_by_name(wanted)
    if not slug_by_name:
        return {}
    rows = (
        db.query(Credential.name, func.count(Credential.id))
        .filter(Credential.name.in_(sorted(slug_by_name)), Credential.is_active.is_(True),
                _rows_elsewhere(install_workspace_id()))
        .group_by(Credential.name)
        .all()
    )
    inside = set(providers_with_install_key(db, wanted))
    counts: Dict[str, int] = {}
    for name, count in rows:
        slug = slug_by_name[name]
        if slug not in inside:
            counts = {**counts, slug: counts.get(slug, 0) + int(count)}
    return counts


def warn_of_keys_kept_elsewhere() -> None:
    """At start, on the boot leader: one warning for each provider whose install-key credential sits only
    in a workspace other than the install's. The warning names the provider and the count, never a value or
    a workspace, and says a system admin saves the key again in System Settings. A failed check is logged."""
    from core.database.database import SessionLocal
    from core.llm import providers as registry

    slugs = [slug for slug in registry.platform_key_slugs() if registry.get_spec(slug).kind != registry.KIND_OWN]
    try:
        db = SessionLocal()
        try:
            elsewhere = keys_kept_elsewhere(db, slugs)
        finally:
            db.close()
    except Exception:
        logger.exception("Could not check whether the install's stored keys are in its own workspace")
        return
    for slug, count in sorted(elsewhere.items()):
        logger.warning(
            "The install has no stored %s key of its own: %d credential(s) of its name are in another "
            "workspace, and the install reads only its own workspace's. A system admin saves the key again "
            "in Settings → Models.", registry.get_spec(slug).label, count)


__all__ = [
    "CACHE_SECONDS", "CREDENTIAL_NAME_FORMS", "NO_INSTALL_WORKSPACE", "SAVED_NAME_FORM", "forget",
    "install_credential_data", "install_credential_data_of_type", "install_key", "install_key_names", "install_key_rows",
    "install_workspace_id", "is_install_workspace", "keys_kept_elsewhere", "providers_with_install_key", "saved_credential_name",
    "warn_of_keys_kept_elsewhere",
]
