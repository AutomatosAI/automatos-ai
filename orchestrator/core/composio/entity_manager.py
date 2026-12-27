"""
Composio Entity Manager.

Persists Composio entities + multi-account/scope-separated connections in the database so the UI
and tool executor can manage multiple bindings per (workspace, app) keyed by ``alias``
(default ``"default"``) with explicit ``scope_tier`` (``read_only`` | ``write_approved`` | ``standard``),
``inheritable``, ``is_default``, and ``granted_scopes``.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional
from uuid import UUID

from sqlalchemy import func
from sqlalchemy.orm import Session

from core.composio.pending_connections import CONNECTED, EXPIRED, PENDING
from core.composio.scope_tiers import (
    DEFAULT_ALIAS,
    SCOPE_TIER_READ_ONLY,
    SCOPE_TIER_STANDARD,
    SCOPE_TIER_WRITE_APPROVED,
    default_inheritable_for,
    is_write_action,
    normalize_alias,
    normalize_scope_tier,
    validate_default_for_tier,
)
from core.models.composio import ComposioConnection, ComposioEntity


def _merged_metadata(current: Optional[Dict[str, Any]], metadata: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """The row's connection metadata with the given keys merged in (prior keys kept, None skipped)."""
    return {**(current or {}), **{k: v for k, v in (metadata or {}).items() if v is not None}}


def _row_to_dict(r: ComposioConnection) -> Dict[str, Any]:
    tier = getattr(r, "scope_tier", None) or SCOPE_TIER_STANDARD
    return {
        "id": r.id,
        "entity_id": r.entity_id,
        "app_name": (r.app_name or "").upper(),
        "alias": getattr(r, "alias", None) or DEFAULT_ALIAS,
        "scope_tier": tier,
        "inheritable": bool(getattr(r, "inheritable", tier != SCOPE_TIER_WRITE_APPROVED)),
        "is_default": bool(getattr(r, "is_default", True)),
        "granted_scopes": list(getattr(r, "granted_scopes", None) or []),
        "status": r.status,
        "connected_at": r.connected_at,
        "connection_id": r.connection_id,
        "last_synced_at": r.last_synced_at,
    }


class EntityManager:
    def __init__(self, db: Session):
        self.db = db

    # ---------------------------------------------------------------------
    # Workspace-scoped entity helpers
    # ---------------------------------------------------------------------
    def get_entity_by_workspace(self, workspace_id: UUID) -> Optional[Dict[str, Any]]:
        row = (
            self.db.query(ComposioEntity)
            .filter(ComposioEntity.workspace_id == workspace_id)
            .first()
        )
        if not row:
            return None
        return {
            "id": row.id,
            "workspace_id": row.workspace_id,
            "composio_entity_id": row.composio_entity_id,
            "created_at": row.created_at,
        }

    def get_or_create_entity(self, workspace_id: UUID, *, commit: bool = True) -> Dict[str, Any]:
        """The workspace's Composio entity, created when it has none."""
        existing = (
            self.db.query(ComposioEntity)
            .filter(ComposioEntity.workspace_id == workspace_id)
            .first()
        )
        if existing:
            return {
                "id": existing.id,
                "workspace_id": existing.workspace_id,
                "composio_entity_id": existing.composio_entity_id,
                "created_at": existing.created_at,
            }
        row = ComposioEntity(
            workspace_id=workspace_id,
            composio_entity_id=str(workspace_id),
        )
        self.db.add(row)
        if commit:
            self.db.commit()
            self.db.refresh(row)
        else:
            self.db.flush()
        return {
            "id": row.id,
            "workspace_id": row.workspace_id,
            "composio_entity_id": row.composio_entity_id,
            "created_at": row.created_at,
        }

    # ---------------------------------------------------------------------
    # Connection helpers (multi-account + alias-aware, 100% legacy compatible)
    # ---------------------------------------------------------------------
    def _find_row(
        self, entity_pk: int, app: str, alias: Optional[str] = None,
    ) -> Optional[ComposioConnection]:
        q = self.db.query(ComposioConnection).filter(
            ComposioConnection.entity_id == entity_pk,
            ComposioConnection.app_name == app,
        )
        if alias is not None:
            return q.filter(func.lower(ComposioConnection.alias) == alias.strip().lower()).first()
        default_row = q.filter(ComposioConnection.alias == DEFAULT_ALIAS).first()
        if default_row is not None:
            return default_row
        # When alias is omitted and no 'default' row exists, NEVER fall back to a scoped
        # non-default binding (e.g. write_approved / read_only) — only allow legacy single-row standard bindings.
        rows = q.all()
        if len(rows) == 1 and (getattr(rows[0], "scope_tier", None) or SCOPE_TIER_STANDARD) == SCOPE_TIER_STANDARD:
            return rows[0]
        return None

    def get_entity_connections(self, entity_id: str) -> List[Dict[str, Any]]:
        try:
            entity_pk = int(entity_id)
        except (TypeError, ValueError):
            return []
        rows = (
            self.db.query(ComposioConnection)
            .filter(ComposioConnection.entity_id == entity_pk)
            .order_by(ComposioConnection.is_default.desc(), ComposioConnection.updated_at.desc())
            .all()
        )
        return [_row_to_dict(r) for r in rows]

    def list_app_connections(self, entity_id: Any, app_name: str) -> List[Dict[str, Any]]:
        """All connection bindings for ``(entity, app_name)``, default first."""
        try:
            entity_pk = int(entity_id)
        except (TypeError, ValueError):
            return []
        app = (app_name or "").upper()
        if not app:
            return []
        rows = (
            self.db.query(ComposioConnection)
            .filter(ComposioConnection.entity_id == entity_pk, ComposioConnection.app_name == app)
            .order_by(ComposioConnection.is_default.desc(), ComposioConnection.updated_at.desc())
            .all()
        )
        return [_row_to_dict(r) for r in rows]

    def get_connection_by_alias(
        self, entity_id: Any, app_name: str, alias: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        try:
            entity_pk = int(entity_id)
        except (TypeError, ValueError):
            return None
        app = (app_name or "").upper()
        if not app:
            return None
        row = self._find_row(entity_pk, app, alias=alias)
        return _row_to_dict(row) if row is not None else None

    def get_connected_apps(self, workspace_id: UUID) -> List[str]:
        """Distinct upper-cased app names with at least one ``active`` connection."""
        entity = self.get_entity_by_workspace(workspace_id)
        if not entity:
            return []
        seen: List[str] = []
        for c in self.get_entity_connections(str(entity["id"])):
            app = (c.get("app_name") or "").upper()
            if app and (c.get("status") or "").lower() == CONNECTED and app not in seen:
                seen.append(app)
        return seen

    def resolve_execution_connection(
        self,
        entity_id: Any,
        app_name: str,
        *,
        alias: Optional[str] = None,
        action_name: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Select the best active connection row for executing ``action_name``.

        - Explicit ``alias``: return ONLY that exact active alias (None if missing/inactive).
        - Implicit (no ``alias``):
          1. For read actions, prefer an active ``read_only`` or inheritable default/standard binding
             and NEVER silently escalate to a non-inheritable ``write_approved`` binding when a safer
             binding exists.
          2. For write actions, prefer an active inheritable default/standard binding; if only
             ``read_only`` or ``write_approved`` rows exist, return the most specific row so the
             policy gate can enforce read-only refusal or approval requirements cleanly.
        """
        active = [
            c for c in self.list_app_connections(entity_id, app_name)
            if (c.get("status") or "").lower() == CONNECTED
        ]
        if not active:
            return None
        if alias:
            clean = alias.strip().lower()
            return next((c for c in active if c.get("alias") == clean), None)
        write_op = bool(action_name and is_write_action(app_name, action_name))
        if not write_op:
            for pred in (
                lambda c: c["scope_tier"] == SCOPE_TIER_READ_ONLY,
                lambda c: c["inheritable"] and c["is_default"],
                lambda c: c["inheritable"],
            ):
                match = next((c for c in active if pred(c)), None)
                if match is not None:
                    return match
            return active[0]
        for pred in (
            lambda c: c["scope_tier"] == SCOPE_TIER_STANDARD and c["is_default"] and c["inheritable"],
            lambda c: c["scope_tier"] == SCOPE_TIER_STANDARD and c["inheritable"],
            lambda c: c["scope_tier"] == SCOPE_TIER_WRITE_APPROVED and c["is_default"],
            lambda c: c["scope_tier"] == SCOPE_TIER_WRITE_APPROVED,
        ):
            match = next((c for c in active if pred(c)), None)
            if match is not None:
                return match
        return active[0]

    def get_active_connection_id(
        self, entity_id: Any, app_name: str, *, alias: Optional[str] = None, action_name: Optional[str] = None,
    ) -> Optional[str]:
        """Return the stored Composio ``connection_id`` for the resolved active binding, if any."""
        chosen = self.resolve_execution_connection(entity_id, app_name, alias=alias, action_name=action_name)
        conn_id = str(chosen.get("connection_id") or "").strip() if chosen else ""
        return conn_id or None

    def get_connection_metadata(
        self, entity_id: int, app_name: str, *, alias: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        try:
            entity_pk = int(entity_id)
        except (TypeError, ValueError):
            return None
        app = (app_name or "").upper()
        row = self._find_row(entity_pk, app, alias=alias)
        if not row:
            return None
        return dict(row.connection_metadata or {})

    def _clear_other_defaults(self, entity_pk: int, app: str, keep_alias: str) -> None:
        (
            self.db.query(ComposioConnection)
            .filter(
                ComposioConnection.entity_id == entity_pk,
                ComposioConnection.app_name == app,
                ComposioConnection.alias != keep_alias,
                ComposioConnection.is_default.is_(True),
            )
            .update({ComposioConnection.is_default: False}, synchronize_session=False)
        )

    def _upsert_binding_row(
        self,
        entity_pk: int,
        app: str,
        *,
        alias: Optional[str],
        scope_tier: Optional[str],
        inheritable: Optional[bool],
        is_default: Optional[bool],
        granted_scopes: Optional[List[str]],
        default_status: str,
        never_auto_default_write: bool = False,
        forbid_tier_downgrade: bool = False,
    ) -> ComposioConnection:
        tier = normalize_scope_tier(scope_tier) if scope_tier is not None else SCOPE_TIER_STANDARD
        clean_alias = normalize_alias(alias, scope_tier=tier if alias is None and scope_tier is not None else None)
        row = self._find_row(entity_pk, app, alias=clean_alias)
        if row is None:
            validate_default_for_tier(tier, is_default)
            has_existing = bool(self.list_app_connections(entity_pk, app))
            auto_default = not has_existing and (not never_auto_default_write or tier != SCOPE_TIER_WRITE_APPROVED)
            row_default = auto_default if is_default is None else bool(is_default)
            row = ComposioConnection(
                entity_id=entity_pk, app_name=app, alias=clean_alias, scope_tier=tier,
                inheritable=default_inheritable_for(tier, inheritable),
                is_default=row_default, granted_scopes=list(granted_scopes or []), status=default_status,
            )
            self.db.add(row)
            if row_default:
                self._clear_other_defaults(entity_pk, app, clean_alias)
            return row
        current_tier = row.scope_tier or SCOPE_TIER_STANDARD
        effective_tier = tier if scope_tier is not None else current_tier
        if forbid_tier_downgrade and current_tier == SCOPE_TIER_WRITE_APPROVED and effective_tier != SCOPE_TIER_WRITE_APPROVED:
            raise ValueError("Cannot downgrade an existing write_approved alias in-place; disconnect it first or use a new alias.")
        validate_default_for_tier(effective_tier, is_default)
        row.scope_tier = effective_tier
        if effective_tier == SCOPE_TIER_WRITE_APPROVED or inheritable is not None:
            row.inheritable = default_inheritable_for(effective_tier, inheritable)
        if granted_scopes is not None:
            row.granted_scopes = list(granted_scopes)
        if is_default is True:
            self._clear_other_defaults(entity_pk, app, clean_alias)
            row.is_default = True
        elif is_default is False or effective_tier == SCOPE_TIER_WRITE_APPROVED:
            row.is_default = False
        return row

    def add_connection(
        self,
        entity_id: str,
        app_name: str,
        status: str = "pending",
        connection_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        commit: bool = True,
        *,
        alias: Optional[str] = None,
        scope_tier: Optional[str] = None,
        inheritable: Optional[bool] = None,
        is_default: Optional[bool] = None,
        granted_scopes: Optional[List[str]] = None,
        **_: Any,
    ) -> None:
        """Create or update a connection binding keyed by ``(entity_id, app_name, alias)``."""
        try:
            entity_pk = int(entity_id)
        except (TypeError, ValueError):
            return None
        row = self._upsert_binding_row(
            entity_pk, (app_name or "").upper(),
            alias=alias, scope_tier=scope_tier, inheritable=inheritable,
            is_default=is_default, granted_scopes=granted_scopes, default_status=status,
        )
        row.status = status or row.status
        if connection_id is not None:
            row.connection_id = connection_id
        if metadata:
            row.connection_metadata = _merged_metadata(row.connection_metadata, metadata)
        if status == CONNECTED:
            row.connected_at = row.connected_at or datetime.utcnow()
        row.last_synced_at = datetime.utcnow()
        (self.db.commit if commit else self.db.flush)()
        return None

    def start_sign_in(
        self,
        entity_id: Any,
        app_name: str,
        metadata: Optional[Dict[str, Any]] = None,
        *,
        alias: Optional[str] = None,
        scope_tier: Optional[str] = None,
        inheritable: Optional[bool] = None,
        is_default: Optional[bool] = None,
        granted_scopes: Optional[List[str]] = None,
    ) -> None:
        """Start a sign-in on ``(entity, app, alias)``: pending with no account id and pinned auth config."""
        row = self._upsert_binding_row(
            int(entity_id), (app_name or "").upper(),
            alias=alias, scope_tier=scope_tier or SCOPE_TIER_STANDARD, inheritable=inheritable,
            is_default=is_default, granted_scopes=granted_scopes,
            default_status=PENDING, never_auto_default_write=True, forbid_tier_downgrade=True,
        )
        row.status = PENDING
        row.connection_id = None
        row.connection_metadata = _merged_metadata(row.connection_metadata, metadata)
        row.last_synced_at = datetime.utcnow()
        self.db.commit()

    def update_connection_policy(
        self,
        entity_id: Any,
        app_name: str,
        alias: str,
        *,
        scope_tier: Optional[str] = None,
        inheritable: Optional[bool] = None,
        is_default: Optional[bool] = None,
    ) -> Optional[Dict[str, Any]]:
        """Update policy flags (``inheritable``, ``is_default``) on one alias.

        ``scope_tier`` is immutable in-place so an already-authenticated write-scoped OAuth
        token can never be downgraded to ``standard``/``read_only`` without re-authenticating.
        """
        entity_pk = int(entity_id)
        app = (app_name or "").upper()
        clean_alias = normalize_alias(alias)
        row = self._find_row(entity_pk, app, alias=clean_alias)
        if row is None:
            return None
        current_tier = row.scope_tier or SCOPE_TIER_STANDARD
        if scope_tier is not None and normalize_scope_tier(scope_tier) != current_tier:
            raise ValueError("scope_tier cannot be changed in-place; reconnect with force_reauth=true.")
        validate_default_for_tier(current_tier, is_default)
        if current_tier == SCOPE_TIER_WRITE_APPROVED or inheritable is not None:
            row.inheritable = default_inheritable_for(current_tier, inheritable)
        if is_default is True:
            self._clear_other_defaults(entity_pk, app, clean_alias)
            row.is_default = True
        elif is_default is False:
            row.is_default = False
        row.last_synced_at = datetime.utcnow()
        self.db.commit()
        self.db.refresh(row)
        return _row_to_dict(row)

    def _apply_status_update(self, row: ComposioConnection, status: str, extra: Dict[str, Any]) -> None:
        row.status = status
        if status == CONNECTED:
            row.connected_at = row.connected_at or datetime.utcnow()
        if "connection_id" in extra:
            row.connection_id = extra["connection_id"]
        row.last_synced_at = datetime.utcnow()

    def update_connection_status(
        self,
        entity_id: str,
        app_name: str,
        status: str,
        *,
        alias: Optional[str] = None,
        all_aliases: bool = False,
        **extra: Any,
    ) -> bool:
        try:
            entity_pk = int(entity_id)
        except (TypeError, ValueError):
            return False
        app = (app_name or "").upper()
        if all_aliases and alias is None:
            rows = (
                self.db.query(ComposioConnection)
                .filter(ComposioConnection.entity_id == entity_pk, ComposioConnection.app_name == app)
                .all()
            )
            if not rows:
                return False
            for row in rows:
                self._apply_status_update(row, status, extra)
            self.db.commit()
            return True
        target_alias = alias.strip().lower() if isinstance(alias, str) and alias.strip() else DEFAULT_ALIAS
        row = self._find_row(entity_pk, app, alias=target_alias)
        if row is None and alias is None:
            rows = (
                self.db.query(ComposioConnection)
                .filter(ComposioConnection.entity_id == entity_pk, ComposioConnection.app_name == app)
                .all()
            )
            row = rows[0] if len(rows) == 1 else None
        if not row:
            return False
        self._apply_status_update(row, status, extra)
        self.db.commit()
        return True

    def mark_connected(
        self, entity_id: Any, app_name: str, connection_id: Optional[str], *, alias: Optional[str] = None,
    ) -> bool:
        """Conditionally mark a single connection row ``active`` (returns True iff this call flipped it)."""
        try:
            entity_pk = int(entity_id)
        except (TypeError, ValueError):
            return False
        app = (app_name or "").upper()
        target_alias = alias.strip().lower() if isinstance(alias, str) and alias.strip() else DEFAULT_ALIAS
        now = datetime.utcnow()
        q = self.db.query(ComposioConnection).filter(
            ComposioConnection.entity_id == entity_pk,
            ComposioConnection.app_name == app,
            func.lower(ComposioConnection.alias) == target_alias,
            ComposioConnection.status != CONNECTED,
        )
        changed = q.update(
            {
                ComposioConnection.status: CONNECTED,
                ComposioConnection.connection_id: connection_id,
                ComposioConnection.connected_at: func.coalesce(ComposioConnection.connected_at, now),
                ComposioConnection.last_synced_at: now,
            },
            synchronize_session=False,
        )
        self.db.commit()
        return changed >= 1

    def mark_expired(
        self, entity_id: Any, app_name: str, *, alias: Optional[str] = None, connection_id: Optional[str] = None,
    ) -> bool:
        """Conditionally mark an active connection row ``expired`` (scoped to alias/connection_id when given)."""
        try:
            entity_pk = int(entity_id)
        except (TypeError, ValueError):
            return False
        app = (app_name or "").upper()
        q = self.db.query(ComposioConnection).filter(
            ComposioConnection.entity_id == entity_pk,
            ComposioConnection.app_name == app,
            ComposioConnection.status == CONNECTED,
        )
        if alias is not None:
            q = q.filter(func.lower(ComposioConnection.alias) == alias.strip().lower())
        if connection_id is not None:
            q = q.filter(ComposioConnection.connection_id == connection_id)
        elif alias is None:
            # Never bulk-expire unrelated sibling aliases when neither alias nor connection_id was specified.
            active_rows = q.all()
            if len(active_rows) > 1:
                default_row = next((r for r in active_rows if (r.alias or DEFAULT_ALIAS).lower() == DEFAULT_ALIAS), None)
                if default_row is None:
                    return False
                q = q.filter(ComposioConnection.id == default_row.id)
        changed = q.update(
            {ComposioConnection.status: EXPIRED, ComposioConnection.last_synced_at: datetime.utcnow()},
            synchronize_session=False,
        )
        self.db.commit()
        return changed >= 1
