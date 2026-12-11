"""Dashboards, a workspace's own pages fed by its numbers and its connected apps (PRD-300 §5.4, §5.7).

* ``Dashboard``: one row for each dashboard of a workspace: its title, the sentence it was made from, who may
  open it (``audience``: managers only, or everyone in the workspace), whether Auto made it, and who made and
  last changed it, and when. Its versions are rows of ``page_documents`` (``owner_kind`` ``dashboard``,
  ``owner_id`` the dashboard's id, ``page_id`` ``main``), through ``services.described_pages.store``; that table
  has no column that points here, so deleting a dashboard deletes its versions by workspace, owner kind and id.
* ``DashboardFeedValue``: one row for each tool feed of a dashboard's shown version: the shaped data of its last
  run (never the answer itself), the digest of the definition it was run for, its state, when it last ran whether
  or not the run worked (``tried_at``, PRD-300 Wave 2), and when it runs next.

Both go with the workspace (ON DELETE CASCADE), and a feed value goes with its dashboard.
``alembic/versions/prd300_w1_dashboards_20261210.py`` makes both and ``prd300_w2_feed_tried_at_20261211.py`` adds
``tried_at``; ``tests/test_prd300_w1_dashboards_migration.py`` and ``tests/test_prd300_w2_feed_tried_at_migration.py``
hold the models and the migrations together.
"""
from __future__ import annotations

import uuid

from sqlalchemy import Boolean, Column, DateTime, ForeignKey, Index, Integer, String, Text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.dialects.postgresql import UUID as PGUUID
from sqlalchemy.sql import func

from core.database.base import Base

DASHBOARD_TITLE_MAX = 120
DASHBOARD_AUDIENCE_MAX = 16
FEED_KEY_MAX = 32
FEED_DIGEST_LENGTH = 64
FEED_STATUS_MAX = 16
FEED_ERROR_MAX = 500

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
    """The stored state of one tool feed of a dashboard's shown version: shaped data only, never the answer."""

    __tablename__ = "dashboard_feed_values"

    dashboard_id = Column(PGUUID(as_uuid=True), ForeignKey("dashboards.id", ondelete="CASCADE"), primary_key=True)
    feed_key = Column(String(FEED_KEY_MAX), primary_key=True)
    workspace_id = Column(PGUUID(as_uuid=True), ForeignKey("workspaces.id", ondelete="CASCADE"), nullable=False)
    definition_digest = Column(String(FEED_DIGEST_LENGTH), nullable=False)
    status = Column(String(FEED_STATUS_MAX), nullable=False)
    data = Column(JSONB, nullable=True)
    error = Column(String(FEED_ERROR_MAX), nullable=True)
    fetched_at = Column(DateTime(timezone=True), nullable=True)
    duration_ms = Column(Integer, nullable=True)
    tried_at = Column(DateTime(timezone=True), nullable=True)
    failures = Column(Integer, nullable=False, default=0)
    next_run_at = Column(DateTime(timezone=True), nullable=True)

    __table_args__ = (
        Index("ix_dashboard_feed_values_next_run", "next_run_at"),
        Index("ix_dashboard_feed_values_workspace", "workspace_id"),
    )


__all__ = [
    "AUDIENCES", "AUDIENCE_MANAGERS", "AUDIENCE_WORKSPACE", "DASHBOARD_TITLE_MAX", "Dashboard", "DashboardFeedValue",
]
