"""PRD-293 Wave 2 (US-111, D14): reranking reads one switch, and its key from the install key store.

The switch is ``embeddings.rerank_enabled``, read through the settings resolver and on when no row holds a
value (``core/llm/rerank_manager.reranking_on``). The key is the install's Cohere key in the install key
store (``core/llm/install_credentials``), where ``PUT /api/keys/platform`` saves it. This revision brings the
rows to that so that no install stops reranking, or loses its key, on the day it merges.

1. **The switch.** The release before this one reranked unless a ``rag.rerank_enabled`` row said otherwise,
   whatever ``embeddings.rerank_enabled`` held.

   * A ``rag.rerank_enabled`` row that holds a value is the choice the install ran on: it is carried to
     ``embeddings.rerank_enabled`` (off is marked as set here, on is the default), and the ``rag`` rows
     are deleted.
   * Otherwise an ``embeddings.rerank_enabled`` row whose ``default_value`` is not ``true`` yet is put to
     ``true``, its default from now on, and marked as set by nobody. A row whose default is already
     ``true`` was settled by this revision or written by a later seed, and is left as it is.

2. **The key.** ``backend_api_keys.cohere_api_key`` holds the key as plain text; the install key store
   keeps it encrypted with the credential store's key (``core/credentials/encryption``) as
   ``{"api_key": ...}``, named ``cohere_api``, in the install's own workspace, as the save route does.

   * A row that holds no key is deleted.
   * A row that holds one is moved when every condition holds: the credential store's key is set
     (``CREDENTIAL_ENCRYPTION_KEY``) or its key file exists (this revision never makes a key, which would
     encrypt the value with a key the app may not hold); the install has its own workspace
     (``install_workspace_id``) and that workspace exists; a credential type exists for it (``cohere_api``,
     else ``generic_api``); and the install key store holds no Cohere key yet. The credential, its audit
     row and the deletion of the old row run in one savepoint: a failed step undoes the move.
   * Otherwise the row stays, and the reranker reads it after the install key store
     (``rerank_manager.rerank_key``). The log names the reason, never the value.

3. **Proactive Auto's platform mode** (``proactive.mode``) is read through the settings resolver from this
   release, where a stored value nobody set gives way to ``PROACTIVE_MODE_DEFAULT`` when the environment
   sets it. The release before applied any stored value, so a row that holds one and no ``set_at`` is
   marked as set here (``set_at`` takes its ``updated_at``, or now): the mode an install runs in does not
   change on the day this merges.

Every statement uses bound parameters. A database ``create_all`` built holds none of these rows, and a
second run finds nothing left to change.

The downgrade does nothing: the moved key stays in the install key store and the ``rag`` rows are not put
back.

Revision ID: prd293_w2_rerank_key_20261205
Revises: prd293_w2_limit_keys_20261205
Create Date: 2026-12-05
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, List, NamedTuple, Optional, Tuple

import sqlalchemy as sa
from alembic import op

revision = "prd293_w2_rerank_key_20261205"
down_revision = "prd293_w2_limit_keys_20261205"
branch_labels = None
depends_on = None

logger = logging.getLogger("alembic.runtime.migration")

TABLE = "system_settings"
STORE_TABLES = ("credentials", "credential_types", "credential_audit_logs", "workspaces")
SWITCH_CATEGORY = "embeddings"
OLD_SWITCH_CATEGORY = "rag"
SWITCH_KEY = "rerank_enabled"
ON, OFF = "true", "false"
KEY_CATEGORY = "backend_api_keys"
KEY_NAME = "cohere_api_key"
PROVIDER = "cohere"
GENERIC_CREDENTIAL_TYPE = "generic_api"
CREDENTIAL_ENVIRONMENT = "development"
CREDENTIAL_DESCRIPTION = f"The install's API key for {PROVIDER}"
NOT_TESTED = "not_tested"
AUDIT_ACTION = "created"
AUDIT_SOURCE = "prd293_w2_rerank_key"
KEY_FILE_NAME = ".credential_key"

SELECT_ROWS = "SELECT id, value FROM system_settings WHERE category = :category AND key = :key ORDER BY id"
DELETE_ROWS = "DELETE FROM system_settings WHERE category = :category AND key = :key"
DELETE_ROW = "DELETE FROM system_settings WHERE id = :id"
CARRY_SWITCH = (
    "UPDATE system_settings SET value = :value, default_value = :on, set_by = NULL, "
    "set_at = CASE WHEN CAST(:set_here AS boolean) THEN NOW() ELSE NULL END "
    "WHERE category = :category AND key = :key"
)
INSERT_SWITCH = (
    "INSERT INTO system_settings (category, key, value, default_value, value_type, is_sensitive, is_required, "
    "set_at) VALUES (:category, :key, :value, :on, 'boolean', false, false, NOW())"
)
SETTLE_SWITCH = (
    "UPDATE system_settings SET value = :on, default_value = :on, set_at = NULL, set_by = NULL "
    "WHERE category = :category AND key = :key AND default_value IS DISTINCT FROM :on"
)
WORKSPACE_EXISTS = "SELECT 1 FROM workspaces WHERE id = CAST(:workspace_id AS uuid)"
CREDENTIAL_TYPE = "SELECT id FROM credential_types WHERE name = :name"
STORE_HOLDS_A_KEY = (
    "SELECT 1 FROM credentials WHERE name IN :names AND is_active "
    "AND (workspace_id = CAST(:workspace_id AS uuid) OR workspace_id IS NULL) LIMIT 1"
)
INSERT_CREDENTIAL = (
    "INSERT INTO credentials (name, credential_type_id, workspace_id, encrypted_data, environment, description, "
    "is_active, test_status, created_at, updated_at) VALUES (:name, :type_id, CAST(:workspace_id AS uuid), "
    ":encrypted_data, :environment, :description, true, :test_status, NOW() AT TIME ZONE 'UTC', "
    "NOW() AT TIME ZONE 'UTC') RETURNING id"
)
MARK_MODE_SET = (
    "UPDATE system_settings SET set_at = COALESCE(updated_at, NOW()) "
    "WHERE category = :category AND key = :key AND set_at IS NULL AND COALESCE(TRIM(value), '') <> ''"
)
MODE_CATEGORY, MODE_KEY = "proactive", "mode"
INSERT_AUDIT = (
    "INSERT INTO credential_audit_logs (credential_id, action, success, metadata, created_at) "
    "VALUES (:credential_id, :action, true, CAST(:metadata AS json), NOW() AT TIME ZONE 'UTC')"
)

MOVED = "moved to the install key store"
EMPTY_REMOVED = "held no key and was removed"
NO_ROW = "no row"


class _Destination(NamedTuple):
    """Where the key goes: the install's workspace and the credential type to save it as."""
    workspace_id: str
    type_id: int


# --------------------------------------------------------------------------- the switch


def _carried_choice(bind) -> Optional[str]:
    """``true`` or ``false`` from the first ``rag.rerank_enabled`` row that holds a value, read as the release
    before this one read it; None when none does. The ``rag`` rows are deleted."""
    params = {"category": OLD_SWITCH_CATEGORY, "key": SWITCH_KEY}
    rows = bind.execute(sa.text(SELECT_ROWS), params).fetchall()
    chosen = next((str(value) for _row_id, value in rows if value), None)
    if rows:
        bind.execute(sa.text(DELETE_ROWS), params)
    if chosen is None:
        return None
    return ON if chosen.lower() == ON else OFF


def _settle_the_switch(bind) -> str:
    """Bring ``embeddings.rerank_enabled`` to the switch reranking ran on; what was done, in words."""
    params = {"category": SWITCH_CATEGORY, "key": SWITCH_KEY, "on": ON}
    chosen = _carried_choice(bind)
    if chosen is None:
        settled = bind.execute(sa.text(SETTLE_SWITCH), params).rowcount or 0
        return f"{settled} switch row(s) put to on"
    updated = bind.execute(sa.text(CARRY_SWITCH), {**params, "value": chosen, "set_here": chosen != ON}).rowcount
    if not updated and chosen != ON:
        bind.execute(sa.text(INSERT_SWITCH), {**params, "value": chosen})
    return f"the {OLD_SWITCH_CATEGORY} switch carried over ({chosen})"


# --------------------------------------------------------------------------- the key


def _the_cipher() -> Tuple[Optional[Any], str]:
    """The credential store's encryption service, or None and why: never one that would make a key."""
    from config import config
    from core.credentials import encryption

    if not (config.CREDENTIAL_ENCRYPTION_KEY or "").strip():
        default_file = Path(encryption.__file__).resolve().parent.parent / KEY_FILE_NAME
        key_file = Path(config.CREDENTIAL_KEY_FILE) if config.CREDENTIAL_KEY_FILE else default_file
        if not key_file.exists():
            return None, "the credential store has no key yet"
    return encryption.get_encryption_service(), ""


def _destination(bind) -> Tuple[Optional[_Destination], str]:
    """The install's workspace and the credential type, or None and why the key cannot go there."""
    from core.llm import install_credentials

    workspace_id = install_credentials.install_workspace_id()
    if workspace_id is None:
        return None, "the install has no workspace of its own (PLATFORM_KEY_WORKSPACE_ID)"
    workspace = str(workspace_id)
    if bind.execute(sa.text(WORKSPACE_EXISTS), {"workspace_id": workspace}).first() is None:
        return None, "the install's workspace does not exist yet"
    names = sa.text(STORE_HOLDS_A_KEY).bindparams(sa.bindparam("names", expanding=True))
    held = {"names": list(install_credentials.install_key_names(PROVIDER)), "workspace_id": workspace}
    if bind.execute(names, held).first() is not None:
        return None, "the install key store already holds a Cohere key"
    for type_name in (install_credentials.saved_credential_name(PROVIDER), GENERIC_CREDENTIAL_TYPE):
        found = bind.execute(sa.text(CREDENTIAL_TYPE), {"name": type_name}).first()
        if found is not None:
            return _Destination(workspace_id=workspace, type_id=int(found[0])), ""
    return None, "no credential type to save it as"


def _write(bind, destination: _Destination, encrypted_data: str, row_ids: List[int]) -> None:
    """The credential, its audit row and the old rows' deletion, in one savepoint."""
    from core.llm import install_credentials

    with bind.begin_nested():
        credential_id = bind.execute(sa.text(INSERT_CREDENTIAL), {
            "name": install_credentials.saved_credential_name(PROVIDER), "type_id": destination.type_id,
            "workspace_id": destination.workspace_id, "encrypted_data": encrypted_data,
            "environment": CREDENTIAL_ENVIRONMENT, "description": CREDENTIAL_DESCRIPTION,
            "test_status": NOT_TESTED,
        }).scalar_one()
        bind.execute(sa.text(INSERT_AUDIT), {
            "credential_id": credential_id, "action": AUDIT_ACTION,
            "metadata": json.dumps({"provider": PROVIDER, "source": AUDIT_SOURCE}),
        })
        for row_id in row_ids:
            bind.execute(sa.text(DELETE_ROW), {"id": row_id})


def _prepare_the_move(bind) -> Tuple[Optional[Any], Optional[_Destination], str]:
    """The cipher and the destination for a move, or the reason the row stays. The reads run in a savepoint,
    so one that fails leaves the migration's transaction usable."""
    inspector = sa.inspect(bind)
    if not all(inspector.has_table(name) for name in STORE_TABLES):
        return None, None, "the install key store's tables are not there"
    try:
        cipher, reason = _the_cipher()
        if cipher is None:
            return None, None, reason
        with bind.begin_nested():
            destination, reason = _destination(bind)
    except Exception as exc:  # noqa: BLE001 — the row stays and the reader reads it; the type alone is logged
        logger.warning("[prd293_w2_rerank_key] the move could not be prepared (%s)", type(exc).__name__)
        return None, None, "the move could not be prepared"
    return cipher, destination, reason


def _move_the_key(bind) -> str:
    """Move the stored reranking key to the install key store when that is safe; what was done, in words."""
    rows = bind.execute(sa.text(SELECT_ROWS), {"category": KEY_CATEGORY, "key": KEY_NAME}).fetchall()
    if not rows:
        return NO_ROW
    value = next((str(raw).strip() for _row_id, raw in rows if raw and str(raw).strip()), None)
    if value is None:
        bind.execute(sa.text(DELETE_ROWS), {"category": KEY_CATEGORY, "key": KEY_NAME})
        return EMPTY_REMOVED
    cipher, destination, reason = _prepare_the_move(bind)
    if destination is None:
        return f"stays: {reason}"
    try:
        encrypted_data = cipher.encrypt_dict({"api_key": value})
        _write(bind, destination, encrypted_data, [int(row_id) for row_id, _raw in rows])
    except Exception as exc:  # noqa: BLE001 — the savepoint undid the move; the type alone is logged, never the value
        logger.warning("[prd293_w2_rerank_key] the key could not be moved (%s)", type(exc).__name__)
        return "stays: the move failed and was undone"
    return MOVED


def upgrade() -> None:
    bind = op.get_bind()
    if not sa.inspect(bind).has_table(TABLE):
        logger.info("[prd293_w2_rerank_key] no %s table: nothing to change", TABLE)
        return
    switch = _settle_the_switch(bind)
    key = _move_the_key(bind)
    modes = bind.execute(sa.text(MARK_MODE_SET), {"category": MODE_CATEGORY, "key": MODE_KEY}).rowcount or 0
    logger.info("[prd293_w2_rerank_key] reranking: %s; the stored key: %s; %d proactive mode(s) kept as set here",
                switch, key, modes)


def downgrade() -> None:
    """No-op: see the module docstring."""
