"""Dashboards, a workspace's own pages fed by its numbers and its connected apps (PRD-300 §5.4, §5.7).

* ``Dashboard``: one row for each dashboard of a workspace: its title, the sentence it was made from, who may
  open it (``audience``: managers only, or everyone in the workspace), whether Auto made it, and who made and
  last changed it, and when. Its versions are rows of ``page_documents`` (``owner_kind`` ``dashboard``,
  ``owner_id`` the dashboard's id, ``page_id`` ``main``), through ``services.page_documents.store``; that table
  has no column that points here, so deleting a dashboard deletes its versions by workspace, owner kind and id.
* ``DashboardFeedValue``: one row for each tool feed of a dashboard's shown version: the shaped data of its last
  run (never the answer itself), the digest of the definition it was run for, its state, when it last ran whether
  or not the run worked (``tried_at``, PRD-300 Wave 2), and when it runs next.

* ``TelemetryCredentialServer``: one row for each server (``scheme://host:port``) a Credential Store credential
  bound to a telemetry datasource is sent to, written when a bind to that server is checked (since 23 Dec 2026,
  ``services.dashboards.telemetry.credential_origin``); ``prd300_credential_servers_20261223.py`` makes the table and
  writes the servers of the datasources already bound.

Both go with the workspace (ON DELETE CASCADE), and a feed value goes with its dashboard.
``alembic/versions/prd300_w1_dashboards_20261210.py`` makes both and ``prd300_w2_feed_tried_at_20261211.py`` adds
``tried_at``; ``tests/test_prd300_w1_dashboards_migration.py`` and ``tests/test_prd300_w2_feed_tried_at_migration.py``
hold the models and the migrations together.
"""
from __future__ import annotations

import uuid

from sqlalchemy import Boolean, Column, DateTime, ForeignKey, Index, Integer, String, Text, UniqueConstraint
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.dialects.postgresql import UUID as PGUUID
from sqlalchemy.sql import func

from core.database.base import Base

DASHBOARD_TITLE_MAX = 120
DASHBOARD_AUDIENCE_MAX = 16
FEED_KEY_MAX = 32
FEED_KIND_MAX = 16
FEED_DIGEST_LENGTH = 64
FEED_STATUS_MAX = 16
FEED_ERROR_MAX = 500
DATASOURCE_NAME_MAX = 120
DATASOURCE_ENGINE_MAX = 32
DATASOURCE_AUTH_MODE_MAX = 32
DATASOURCE_TENANT_LABEL_MAX = 64
CREDENTIAL_ORIGIN_MAX = 300

# Who may open a dashboard: workspace managers only, or everyone in the workspace (PRD-300 §5.4, D5).
AUDIENCE_MANAGERS, AUDIENCE_WORKSPACE = "managers", "workspace"
AUDIENCES = (AUDIENCE_MANAGERS, AUDIENCE_WORKSPACE)


class Dashboard(Base):
    """A workspace's dashboard: its record. What it shows is its versions, rows of ``page_documents``."""

    __tablename__ = "dashboards"

    id = Column(PGUUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    workspace_id = Column(PGUUID(as_uuid=True), ForeignKey("workspaces.id", ondelete="CASCADE"), nullable=False)
    title = Column(String(DASHBOARD_TITLE_MAX), nullable=False)
    described_as = Column(Text, nullable=True)
    audience = Column(String(DASHBOARD_AUDIENCE_MAX), nullable=False, default=AUDIENCE_MANAGERS)
    made_by_auto = Column(Boolean, nullable=False, default=False)
    created_by = Column(Integer, ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    updated_by = Column(Integer, ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
    updated_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())

    __table_args__ = (
        Index("ix_dashboards_workspace_updated", "workspace_id", "updated_at"),
    )


class DashboardFeedValue(Base):
    """The stored state of one tool or datasource feed of a dashboard's shown version: shaped data only."""

    __tablename__ = "dashboard_feed_values"

    dashboard_id = Column(PGUUID(as_uuid=True), ForeignKey("dashboards.id", ondelete="CASCADE"), primary_key=True)
    feed_key = Column(String(FEED_KEY_MAX), primary_key=True)
    workspace_id = Column(PGUUID(as_uuid=True), ForeignKey("workspaces.id", ondelete="CASCADE"), nullable=False)
    feed_kind = Column(String(FEED_KIND_MAX), nullable=False, default="tool", server_default="tool")
    has_alert_rule = Column(Boolean, nullable=False, default=False, server_default="false")
    definition_digest = Column(String(FEED_DIGEST_LENGTH), nullable=False)
    status = Column(String(FEED_STATUS_MAX), nullable=False)
    data = Column(JSONB, nullable=True)
    error = Column(String(FEED_ERROR_MAX), nullable=True)
    fetched_at = Column(DateTime(timezone=True), nullable=True)
    duration_ms = Column(Integer, nullable=True)
    tried_at = Column(DateTime(timezone=True), nullable=True)
    failures = Column(Integer, nullable=False, default=0)
    next_run_at = Column(DateTime(timezone=True), nullable=True)
    alert_status = Column(String(16), nullable=True)
    alert_pending_since = Column(DateTime(timezone=True), nullable=True)
    alert_active_fired_at = Column(DateTime(timezone=True), nullable=True)
    alert_cooldown_until = Column(DateTime(timezone=True), nullable=True)
    alert_clean_ticks = Column(Integer, nullable=False, default=0, server_default="0")
    alert_active_task_id = Column(Integer, ForeignKey("board_tasks.id", ondelete="SET NULL"), nullable=True)
    alert_active_room_id = Column(PGUUID(as_uuid=True), ForeignKey("chats.id", ondelete="SET NULL"), nullable=True)

    __table_args__ = (
        Index("ix_dashboard_feed_values_next_run", "next_run_at"),
        Index("ix_dashboard_feed_values_workspace", "workspace_id"),
        Index("ix_dashboard_feed_values_kind_next_run", "feed_kind", "next_run_at"),
    )


class TelemetryDatasource(Base):
    """A workspace-scoped read-only TSDB or log datasource connection (PRD-308 §5.1)."""

    __tablename__ = "telemetry_datasources"

    id = Column(PGUUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    workspace_id = Column(PGUUID(as_uuid=True), ForeignKey("workspaces.id", ondelete="CASCADE"), nullable=False)
    name = Column(String(DATASOURCE_NAME_MAX), nullable=False)
    engine = Column(String(DATASOURCE_ENGINE_MAX), nullable=False)
    base_url = Column(Text, nullable=False)
    auth_mode = Column(String(DATASOURCE_AUTH_MODE_MAX), nullable=False, default="none", server_default="none")
    credential_encrypted = Column(Text, nullable=True)
    credential_id = Column(Integer, ForeignKey("credentials.id", ondelete="SET NULL"), nullable=True)
    tenant_label = Column(String(DATASOURCE_TENANT_LABEL_MAX), nullable=False)
    tenant_values = Column(JSONB, nullable=False)
    min_interval_seconds = Column(Integer, nullable=True)
    is_enabled = Column(Boolean, nullable=False, default=True, server_default="true")
    allow_agent_read = Column(Boolean, nullable=False, default=False, server_default="false")
    created_by = Column(Integer, ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
    updated_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now())

    __table_args__ = (
        UniqueConstraint("workspace_id", "name", name="uq_telemetry_datasources_workspace_name"),
        Index("ix_telemetry_datasources_workspace", "workspace_id"),
        Index("ix_telemetry_datasources_credential", "credential_id"),
    )


class TelemetryCredentialServer(Base):
    """A server a credential bound to a workspace's telemetry datasources is sent to (module docstring). It goes with
    the workspace and with the credential; the person who bound it is kept while they exist."""

    __tablename__ = "telemetry_credential_servers"

    workspace_id = Column(PGUUID(as_uuid=True), ForeignKey("workspaces.id", ondelete="CASCADE"), primary_key=True)
    credential_id = Column(Integer, ForeignKey("credentials.id", ondelete="CASCADE"), primary_key=True)
    origin = Column(String(CREDENTIAL_ORIGIN_MAX), primary_key=True)
    created_by = Column(Integer, ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())

    __table_args__ = (
        Index("ix_telemetry_credential_servers_credential", "credential_id"),
    )


__all__ = [
    "AUDIENCES", "AUDIENCE_MANAGERS", "AUDIENCE_WORKSPACE", "CREDENTIAL_ORIGIN_MAX", "DASHBOARD_TITLE_MAX",
    "DATASOURCE_AUTH_MODE_MAX", "DATASOURCE_ENGINE_MAX", "DATASOURCE_NAME_MAX", "DATASOURCE_TENANT_LABEL_MAX",
    "Dashboard", "DashboardFeedValue", "FEED_KIND_MAX", "TelemetryCredentialServer", "TelemetryDatasource",
]
