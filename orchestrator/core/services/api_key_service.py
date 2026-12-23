"""
API Key Management Service.

Handles creation, validation, revocation, and listing of SDK API keys.
A new key is stored as a PBKDF2-HMAC-SHA256 hash; the plaintext key is
returned exactly once at creation time and never persisted.

CodeQL py/weak-sensitive-data-hashing: a plain SHA-256 of a password-class
secret is too fast to brute-force at scale. A key's own plaintext is never
stored, so an existing SHA-256 hash cannot be rehashed into PBKDF2 — only the
plaintext key owner could do that, by rotating it. ``validate_api_key``
therefore checks the new hash first, then the legacy SHA-256 hash, so a key
created before this change keeps working; ``create_api_key`` only ever
writes the new one.
"""

from __future__ import annotations

import hashlib
import secrets
from dataclasses import dataclass
from datetime import datetime, timezone
from fnmatch import fnmatch
from typing import Any, Optional
from uuid import UUID, uuid4

from sqlalchemy.orm import Session

from core.models.sdk_api_keys import SdkApiKey

# Fixed, purpose-bound salt: the same key always gives the same hash (it is looked
# up by it), and a stored hash is slow to test guesses against. A key is
# high-entropy (secrets.token_hex(32)); the cost (tens of ms) is paid once per
# validated request.
_FINGERPRINT_SALT = b"automatos/sdk-api-key/v1"
_FINGERPRINT_ITERATIONS = 100_000
PUBLIC_KEY_TYPE = "public"
SERVER_KEY_TYPE = "server"
PUBLIC_KEY_PREFIX = "ak_pub_"
SERVER_KEY_PREFIX = "ak_srv_"
PREFIX_SECRET_CHARS = 4  # the display prefix shows this many characters of the secret
# PRD-287 US-408: only a server key's chat turns read a model allow-list.
KEY_TAKES_NO_MODEL_LIST = "Only a server key has a model allow-list; this key is a {key_type} key."
# PRD-288 D17: a module's key is revoked by switching its module off, never on its own.
MODULE_KEY_REVOKE_REFUSED = ("This key belongs to the module {module}. Switch the module off in Settings › Modules "
                             "to revoke it.")
# PRD-288 D17, PRD-287 US-408: a module's key keeps the list its module gave it.
MODULE_KEY_LIST_REFUSED = "This key belongs to the module {module}, which sets its list of models."


def _hash_key(raw_key: str) -> str:
    """The key's PBKDF2-HMAC-SHA256 hash, hex: the form every new key is stored as."""
    digest = hashlib.pbkdf2_hmac("sha256", raw_key.encode(), _FINGERPRINT_SALT, _FINGERPRINT_ITERATIONS)
    return digest.hex()


def _legacy_hash_key(identity_text: str) -> str:
    """The plain SHA-256 hash: how a key created before the PBKDF2 switch is
    stored. Checked only by ``validate_api_key``, never written by
    ``create_api_key``.

    Not itself a weak password/secret hash: it recomputes a NON-SECRET lookup
    label to find an already-issued key's row, the same role a database index
    plays, not to protect the key's value (the slow PBKDF2 hash in
    ``_hash_key`` is what a brute-force attempt is actually priced against)."""
    return hashlib.sha256(identity_text.encode()).hexdigest()


def key_identity_digest(identity_text: str) -> str:
    """A fast, non-reversible label for ``identity_text``, for callers (the
    widget rate limiter) that need a stable per-key Redis bucket name — not a
    stored credential — and so must not pay PBKDF2's iteration cost on every
    request. Plain SHA-256 is the right tool here: nothing is verified
    against it. Same digest as ``_legacy_hash_key``; named for what it is
    used for."""
    return _legacy_hash_key(identity_text)


@dataclass(frozen=True)
class KeyMaterial:
    """A new key: its plaintext (shown once, never stored), its display prefix and its stored hash."""

    raw_key: str
    key_prefix: str
    key_hash: str


def new_key_material(key_type: str) -> KeyMaterial:
    """A new key of ``key_type``: ``ak_pub_`` for a public key, ``ak_srv_`` for any other. ``create_api_key`` and a
    module's key (``services/module_host/module_keys.py``) both make their secret, prefix and hash here."""
    prefix = PUBLIC_KEY_PREFIX if key_type == PUBLIC_KEY_TYPE else SERVER_KEY_PREFIX
    raw_key = f"{prefix}{secrets.token_hex(32)}"
    return KeyMaterial(raw_key=raw_key, key_prefix=raw_key[: len(prefix) + PREFIX_SECRET_CHARS],
                       key_hash=_hash_key(raw_key))


class KeyTakesNoModelList(Exception):
    """A model allow-list was asked of a key that is not a server key: only a server key's chat turns read one
    (``api/chat_server_key.py``), so a list on any other key would claim a limit nothing applies (PRD-287 US-408)."""

    def __init__(self, key_type: str) -> None:
        self.message = KEY_TAKES_NO_MODEL_LIST.format(key_type=key_type)
        super().__init__(self.message)


class ModuleKeyRevokeRefused(Exception):
    """A module's key asked to be revoked on its own: it is revoked by switching its module off (PRD-288 D17)."""

    def __init__(self, module_id: str) -> None:
        self.module_id = module_id
        self.message = MODULE_KEY_REVOKE_REFUSED.format(module=module_id)
        super().__init__(self.message)


class ModuleKeyListRefused(Exception):
    """A module's key asked to take another model allow-list: its module sets it (PRD-288 D17, PRD-287 US-408)."""

    def __init__(self, module_id: str) -> None:
        self.module_id = module_id
        self.message = MODULE_KEY_LIST_REFUSED.format(module=module_id)
        super().__init__(self.message)


def _workspace_open(db: Session, workspace_id: Any) -> bool:
    """The key's workspace is not closed (soft-deleted): a closed workspace's keys stop working at once,
    however long its purge waits (an admin's delete, or a product's close and its grace, PRD-274 W5c)."""
    from sqlalchemy import text

    row = db.execute(text("SELECT deleted_at IS NULL FROM workspaces WHERE id = CAST(:id AS uuid)"),
                     {"id": str(workspace_id)}).first()
    return bool(row and row[0])


def _host_only(value: str) -> str:
    """Reduce an origin or allow-list pattern to its host[:port] form.

    Request origins arrive as bare hosts (``_extract_origin`` returns
    ``parsed.hostname``) while allow-list entries are commonly stored with a
    scheme (``https://*.myshopify.com``) and sometimes a trailing slash. A
    scheme-prefixed pattern can never ``fnmatch`` a bare host, so we strip the
    scheme and trailing slash from both sides before comparing.
    """
    if "://" in value:
        value = value.split("://", 1)[1]
    return value.rstrip("/")


class ApiKeyService:
    """Manages SDK API keys, hashed with PBKDF2-HMAC-SHA256 (legacy SHA-256 keys still validate)."""

    # ------------------------------------------------------------------
    # Create
    # ------------------------------------------------------------------
    @staticmethod
    def create_api_key(
        db: Session,
        workspace_id: UUID,
        name: str,
        key_type: str = "public",
        permissions: Optional[list[str]] = None,
        allowed_domains: Optional[list[str]] = None,
        rate_limit_requests: Optional[int] = None,
        rate_limit_tokens: Optional[int] = None,
        default_agent_id: Optional[int] = None,
        team: Optional[str] = None,
        expires_at: Optional[datetime] = None,
        model_allow_list: Optional[list[dict[str, str]]] = None,
        minted_by_user_id: Optional[int] = None,
    ) -> dict[str, Any]:
        """Create a new API key for a workspace; ``minted_by_user_id`` is the person who made it.

        Returns a dict that includes the full plaintext ``key`` — this is
        the **only** time the caller will ever see it.

        No IP allow-list is written: nothing enforces one yet, and a key that
        claimed to work only from listed addresses would work from anywhere.
        """
        material = new_key_material(key_type)
        raw_key, key_prefix = material.raw_key, material.key_prefix  # e.g. "ak_pub_a1b2"

        record = SdkApiKey(
            id=uuid4(),
            workspace_id=workspace_id,
            name=name,
            key_prefix=key_prefix,
            key_hash=material.key_hash,
            key_type=key_type,
            permissions=permissions,
            allowed_domains=allowed_domains,
            rate_limit_requests=rate_limit_requests,
            rate_limit_tokens=rate_limit_tokens,
            default_agent_id=default_agent_id,
            team=team,
            expires_at=expires_at,
            model_allow_list=model_allow_list or None,
            minted_by_user_id=minted_by_user_id,
        )

        db.add(record)
        db.commit()
        db.refresh(record)

        return {
            "id": str(record.id),
            "key": raw_key,
            "key_prefix": key_prefix,
            "name": record.name,
            "key_type": record.key_type,
            "permissions": record.permissions,
            "default_agent_id": record.default_agent_id,
            "team": record.team,
            "model_allow_list": record.model_allow_list,
            "created_at": record.created_at.isoformat() if record.created_at else None,
        }

    # ------------------------------------------------------------------
    # Validate
    # ------------------------------------------------------------------
    @staticmethod
    def validate_api_key(db: Session, key: str) -> Optional[SdkApiKey]:
        """Validate a raw API key and return the matching record.

        Returns ``None`` when the key is unknown, revoked, or expired.
        On success the ``last_used_at`` timestamp is bumped.
        """
        # Checks both forms: a key created before the PBKDF2 switch is still
        # stored under its SHA-256 hash and must keep validating.
        candidate_hashes = (_hash_key(key), _legacy_hash_key(key))

        record: Optional[SdkApiKey] = (
            db.query(SdkApiKey)
            .filter(SdkApiKey.key_hash.in_(candidate_hashes))
            .first()
        )

        if record is None:
            return None

        if not record.is_active or not _workspace_open(db, record.workspace_id):
            return None

        now = datetime.now(timezone.utc)
        if record.expires_at is not None and record.expires_at < now:
            return None

        if record.key_hash != candidate_hashes[0]:
            # Lazy migration: this row still carries the legacy SHA-256 hash.
            # Upgrade it to PBKDF2 now that the plaintext key is in hand — the
            # same no-mass-reset approach a password-hash algorithm change
            # uses. Over time, fewer keys need the legacy check at all.
            record.key_hash = candidate_hashes[0]

        record.last_used_at = now
        db.commit()

        return record

    # ------------------------------------------------------------------
    # Revoke
    # ------------------------------------------------------------------
    @staticmethod
    def revoke_api_key(
        db: Session,
        key_id: UUID,
        workspace_id: UUID,
    ) -> bool:
        """Revoke an API key by setting ``is_active`` to False.

        The key must belong to the given *workspace_id* (workspace-scoped
        security).  Returns ``True`` on success, ``False`` if the key was
        not found or does not belong to the workspace. A module's key is
        refused (``ModuleKeyRevokeRefused``): switching its module off revokes
        it, so a module is never left on without its key (PRD-288 D17).
        """
        record: Optional[SdkApiKey] = (
            db.query(SdkApiKey)
            .filter(
                SdkApiKey.id == key_id,
                SdkApiKey.workspace_id == workspace_id,
            )
            .first()
        )

        if record is None:
            return False
        if record.module_id:
            raise ModuleKeyRevokeRefused(record.module_id)

        record.is_active = False
        db.commit()

        return True

    # ------------------------------------------------------------------
    # List
    # ------------------------------------------------------------------
    @staticmethod
    def list_api_keys(
        db: Session,
        workspace_id: UUID,
    ) -> list[dict[str, Any]]:
        """Return all API keys for a workspace.

        Keys are returned with only the ``key_prefix`` (first 8 chars)
        for display — the full key is never stored or returned here.
        ``module_id`` names the module a key belongs to (PRD-288), or is None.
        """
        records = (
            db.query(SdkApiKey)
            .filter(SdkApiKey.workspace_id == workspace_id)
            .order_by(SdkApiKey.created_at.desc())
            .all()
        )

        return [_listed(r) for r in records]

    # ------------------------------------------------------------------
    # Model allow-list (PRD-287 US-408)
    # ------------------------------------------------------------------
    @staticmethod
    def set_model_allow_list(
        db: Session,
        key_id: UUID,
        workspace_id: UUID,
        model_allow_list: Optional[list[dict[str, str]]],
    ) -> Optional[dict[str, Any]]:
        """Replace an active server key's model allow-list; an empty list or None clears it, as on create.

        Only a key of *workspace_id* that is still active is found: another workspace's key, a revoked key and
        an unknown id all answer None, and nothing changes. A key that is not a server key raises
        ``KeyTakesNoModelList``, and a key a module owns raises ``ModuleKeyListRefused``, as its revoke is
        refused. Nothing else on the key is written. Returns the key as the list shows it.
        """
        record: Optional[SdkApiKey] = (
            db.query(SdkApiKey)
            .filter(
                SdkApiKey.id == key_id,
                SdkApiKey.workspace_id == workspace_id,
                SdkApiKey.is_active.is_(True),
            )
            .first()
        )
        if record is None:
            return None
        if record.module_id:
            raise ModuleKeyListRefused(record.module_id)
        if record.key_type != SERVER_KEY_TYPE:
            raise KeyTakesNoModelList(record.key_type)

        record.model_allow_list = [dict(entry) for entry in model_allow_list] if model_allow_list else None
        db.commit()
        db.refresh(record)
        return _listed(record)

    # ------------------------------------------------------------------
    # Domain check
    # ------------------------------------------------------------------
    @staticmethod
    def check_domain(api_key: SdkApiKey, origin: str) -> bool:
        """Check whether *origin* is allowed by the key's domain list.

        An empty or ``None`` ``allowed_domains`` list means **all**
        origins are permitted.  Wildcard patterns (e.g. ``*.example.com``)
        are supported via :func:`fnmatch`.
        """
        if not api_key.allowed_domains:
            return True

        candidate = _host_only(origin)
        for pattern in api_key.allowed_domains:
            if fnmatch(candidate, _host_only(pattern)):
                return True

        return False

    @staticmethod
    def origin_allowed_by_any_key(db: Session, origin: str) -> bool:
        """True when *origin* matches the ``allowed_domains`` of ANY active
        public key (widget CORS preflight fallback, PRD-TUTOR-LIVE S0).

        A preflight carries no Authorization header, so the CORS middleware
        cannot resolve which key the actual request will present — it can
        only ask whether the origin is explicitly allowlisted by *some*
        active public key, via the same :meth:`check_domain` matcher the
        request-time check uses. Keys with an EMPTY ``allowed_domains`` (the
        "any origin" opt-in honoured by :meth:`check_domain`) are
        deliberately excluded here: counting them would reflect CORS headers
        for every origin on earth the moment one unrestricted key exists.
        A green preflight grants nothing by itself — ``widget_auth`` still
        enforces the presented key's own allowlist on the request proper.
        """
        keys = (
            db.query(SdkApiKey)
            .filter(
                SdkApiKey.is_active.is_(True),
                SdkApiKey.key_type == "public",
                SdkApiKey.allowed_domains.isnot(None),
            )
            .all()
        )
        return any(
            key.allowed_domains and ApiKeyService.check_domain(key, origin)
            for key in keys
        )

    # ------------------------------------------------------------------
    # Permission check
    # ------------------------------------------------------------------
    @staticmethod
    def check_permissions(api_key: SdkApiKey, permission: str) -> bool:
        """Check whether *api_key* grants the requested *permission*.

        PRD-195 S1 (P2-14 / F042): delegates to the one authority —
        ``modules.policy.roles.has_permission``. **Empty or ``None``
        permissions grant NOTHING** (least privilege); an explicit ``"*"``
        element is honoured as a deliberate full grant. The legacy
        "empty = unrestricted" god-key semantic is deleted — all three key
        checkers (service, widget, board) now share this rule.
        """
        from modules.policy.roles import has_permission

        return has_permission(api_key.permissions, permission)


def _listed(r: SdkApiKey) -> dict[str, Any]:
    """One key as the list shows it: masked, never the key itself. ``module_id`` names the module a key belongs
    to (PRD-288), or is None; ``model_allow_list`` is the models its requests may name (PRD-287 US-408)."""
    return {
        "id": str(r.id),
        "name": r.name,
        "key_prefix": f"{r.key_prefix}...",
        "key_type": r.key_type,
        "permissions": r.permissions,
        "default_agent_id": r.default_agent_id,
        "team": getattr(r, "team", None),
        "is_active": r.is_active,
        "module_id": r.module_id,
        "model_allow_list": r.model_allow_list,
        "created_at": r.created_at.isoformat() if r.created_at else None,
        "expires_at": r.expires_at.isoformat() if r.expires_at else None,
        "last_used_at": r.last_used_at.isoformat() if r.last_used_at else None,
    }
