"""
Composio Entity Manager.

Persists Composio entities + connections in the database so the UI can show
"connected tools" and drive OAuth connect/disconnect flows.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional
from uuid import UUID

from sqlalchemy import func
from sqlalchemy.orm import Session

from core.composio.pending_connections import CONNECTED, EXPIRED, PENDING
from core.models.composio import ComposioConnection, ComposioEntity


def _merged_metadata(current: Optional[Dict[str, Any]], metadata: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """The row's connection metadata with the given keys merged in (prior keys kept, None skipped)."""
    return {**(current or {}), **{k: v for k, v in (metadata or {}).items() if v is not None}}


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
        """The workspace's Composio entity, created when it has none. A new one is committed, unless ``commit``
        is False: then it is only flushed, for a caller inside a transaction of its own (an install, whose
        savepoint a commit here would end), which commits it with the rest of its work."""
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

        # In the current Composio SDK shape, "entity_id" can just be a stable string.
        # Use the workspace UUID string for deterministic mapping.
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
    # Connection helpers
    # ---------------------------------------------------------------------
    def get_entity_connections(self, entity_id: str) -> List[Dict[str, Any]]:
        try:
            entity_pk = int(entity_id)
        except Exception:
            return []

        rows = (
            self.db.query(ComposioConnection)
            .filter(ComposioConnection.entity_id == entity_pk)
            .order_by(ComposioConnection.updated_at.desc())
            .all()
        )
        out: List[Dict[str, Any]] = []
        for r in rows:
            out.append(
                {
                    "id": r.id,
                    "entity_id": r.entity_id,
                    "app_name": (r.app_name or "").upper(),
                    "status": r.status,
                    "connected_at": r.connected_at,
                    "connection_id": r.connection_id,
                    "last_synced_at": r.last_synced_at,
                }
            )
        return out

    def get_connected_apps(self, workspace_id: UUID) -> List[str]:
        """The workspace's connected apps: its ``active`` rows, upper-cased. A read that never
        writes (PRD-286 R1): a ``pending`` row is not connected until a listing settles it
        from Composio's record, whatever account id it holds."""
        entity = self.get_entity_by_workspace(workspace_id)
        if not entity:
            return []
        return [
            (c.get("app_name") or "").upper()
            for c in self.get_entity_connections(str(entity["id"]))
            if c.get("app_name") and (c.get("status") or "").lower() == CONNECTED
        ]

    def get_active_connection_id(self, entity_id: Any, app_name: str) -> Optional[str]:
        """Return the stored Composio ``connection_id`` for an active ``(entity, app)`` row, if any."""
        try:
            entity_pk = int(entity_id)
        except (TypeError, ValueError):
            return None
        app = (app_name or "").upper()
        if not app:
            return None
        row = (
            self.db.query(ComposioConnection.connection_id)
            .filter(
                ComposioConnection.entity_id == entity_pk,
                ComposioConnection.app_name == app,
                ComposioConnection.status == CONNECTED,
            )
            .first()
        )
        conn_id = (row[0] or "").strip() if row else ""
        return conn_id or None

    def get_connection_metadata(
        self, entity_id: int, app_name: str
    ) -> Optional[Dict[str, Any]]:
        """Read connection_metadata for (entity, app). Returns {} when row exists with empty meta, None when no row."""
        try:
            entity_pk = int(entity_id)
        except Exception:
            return None
        app = (app_name or "").upper()
        row = (
            self.db.query(ComposioConnection)
            .filter(ComposioConnection.entity_id == entity_pk, ComposioConnection.app_name == app)
            .first()
        )
        if not row:
            return None
        return dict(row.connection_metadata or {})

    def add_connection(
        self,
        entity_id: str,
        app_name: str,
        status: str = "pending",
        connection_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        commit: bool = True,
        **_: Any,
    ) -> None:
        """Write the row's status (creating the row), with the account id and metadata when
        given. ``commit=False`` only flushes, for a caller inside a transaction of its own."""
        try:
            entity_pk = int(entity_id)
        except Exception:
            return None

        app = (app_name or "").upper()
        row = (
            self.db.query(ComposioConnection)
            .filter(ComposioConnection.entity_id == entity_pk, ComposioConnection.app_name == app)
            .first()
        )
        if not row:
            row = ComposioConnection(entity_id=entity_pk, app_name=app, status=status)
            self.db.add(row)
        else:
            row.status = status or row.status

        # Store connection_id when provided
        if connection_id is not None:
            row.connection_id = connection_id

        # Merge connection_metadata when provided (preserves prior keys).
        # Used to pin per-workspace auth_config_id / auth_scheme so reconnects
        # reuse the same scheme that worked the first time.
        if metadata:
            row.connection_metadata = _merged_metadata(row.connection_metadata, metadata)

        # Set connected_at for active connections
        if status == "active":
            row.connected_at = row.connected_at or datetime.utcnow()

        row.last_synced_at = datetime.utcnow()
        if commit:
            self.db.commit()
        else:
            self.db.flush()
        return None

    def start_sign_in(self, entity_id: Any, app_name: str, metadata: Optional[Dict[str, Any]] = None) -> None:
        """A sign-in starts (PRD-286 R1): in one write the row is ``pending`` with no account
        id, the chosen auth config merged into its metadata, so no write leaves a pending row
        holding an old account id."""
        entity_pk = int(entity_id)
        app = (app_name or "").upper()
        row = (
            self.db.query(ComposioConnection)
            .filter(ComposioConnection.entity_id == entity_pk, ComposioConnection.app_name == app)
            .first()
        )
        if row is None:
            row = ComposioConnection(entity_id=entity_pk, app_name=app)
            self.db.add(row)
        row.status = PENDING
        row.connection_id = None
        row.connection_metadata = _merged_metadata(row.connection_metadata, metadata)
        row.last_synced_at = datetime.utcnow()
        self.db.commit()

    def update_connection_status(self, entity_id: str, app_name: str, status: str, **_: Any) -> bool:
        try:
            entity_pk = int(entity_id)
        except Exception:
            return False

        app = (app_name or "").upper()
        row = (
            self.db.query(ComposioConnection)
            .filter(ComposioConnection.entity_id == entity_pk, ComposioConnection.app_name == app)
            .first()
        )
        if not row:
            return False

        row.status = status
        if status == "active":
            row.connected_at = row.connected_at or datetime.utcnow()
        if "connection_id" in _:
            row.connection_id = _["connection_id"]
        row.last_synced_at = datetime.utcnow()
        self.db.commit()
        return True

    def mark_connected(self, entity_id: Any, app_name: str, connection_id: Optional[str]) -> bool:
        """Set the row ``active`` with its Composio account id, only when it is not active
        already, and say whether this call changed it (PRD-286 R8). One conditional UPDATE:
        when two callers settle the same row at once, Postgres makes the second wait for the
        first and then match nothing, so exactly one of them runs what becoming connected runs."""
        try:
            entity_pk = int(entity_id)
        except (TypeError, ValueError):
            return False
        now = datetime.utcnow()
        changed = (
            self.db.query(ComposioConnection)
            .filter(
                ComposioConnection.entity_id == entity_pk,
                ComposioConnection.app_name == (app_name or "").upper(),
                ComposioConnection.status != CONNECTED,
            )
            .update(
                {
                    ComposioConnection.status: CONNECTED,
                    ComposioConnection.connection_id: connection_id,
                    ComposioConnection.connected_at: func.coalesce(ComposioConnection.connected_at, now),
                    ComposioConnection.last_synced_at: now,
                },
                synchronize_session=False,
            )
        )
        self.db.commit()
        return changed == 1

    def mark_expired(self, entity_id: Any, app_name: str) -> bool:
        """Set the row ``expired`` only when it is ``active``, and say whether this call changed it
        (PRD-286 Wave 5). One conditional UPDATE, as ``mark_connected``: when two detectors notice
        the same expiry at once, the second matches nothing, so exactly one of them tells the owner.
        The account id is kept: Composio's expiry event names the row by it."""
        try:
            entity_pk = int(entity_id)
        except (TypeError, ValueError):
            return False
        changed = (
            self.db.query(ComposioConnection)
            .filter(
                ComposioConnection.entity_id == entity_pk,
                ComposioConnection.app_name == (app_name or "").upper(),
                ComposioConnection.status == CONNECTED,
            )
            .update(
                {ComposioConnection.status: EXPIRED, ComposioConnection.last_synced_at: datetime.utcnow()},
                synchronize_session=False,
            )
        )
        self.db.commit()
        return changed == 1
