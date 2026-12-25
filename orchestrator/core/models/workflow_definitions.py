"""PRD-320: a workflow, its versions, and the record of each run.

* ``workflow_definitions``: one named workflow of a workspace. Archived, never deleted, because runs point at it.
* ``workflow_versions``: the file, word for word. A row is written once and never changed.
* ``workflow_runs``: one use of a version. A run is a Mission while it moves, and a finished Mission is deleted after a
  while (``COORDINATOR_ARCHIVE_AFTER_DAYS``). This row stays. ``record`` holds each step as it goes: what it waits for, who
  or what did it, what it gave and what approved it.

The old ``workflows`` table (``core.models.core.Workflow``) is something else.

Pure data: ``services/workflow_engine`` moves it. The Alembic revision ``prd320_w1_workflows_20261225`` declares the same
names.
"""
from __future__ import annotations

from uuid import uuid4

from sqlalchemy import CheckConstraint, Column, DateTime, ForeignKey, Index, Integer, String, Text, UniqueConstraint, text
from sqlalchemy.dialects.postgresql import JSONB, UUID as PGUUID
from sqlalchemy.sql import func

from core.database.base import Base

NAME_MAX = 63
TITLE_MAX = 255
DIGEST_MAX = 64
STATE_MAX = 16

RUNNING, PAUSED = "running", "paused"
FINISHED, FAILED, STOPPED = "finished", "failed", "stopped"
OPEN_STATES = (RUNNING, PAUSED)
ENDED_STATES = (FINISHED, FAILED, STOPPED)
_STATES = ", ".join(f"'{state}'" for state in (*OPEN_STATES, *ENDED_STATES))
_OPEN = f"state IN ({', '.join(repr(state) for state in OPEN_STATES)})"


class WorkflowDefinition(Base):
    """One workflow of one workspace, by name."""

    __tablename__ = "workflow_definitions"

    id = Column(PGUUID(as_uuid=True), primary_key=True, default=uuid4)
    workspace_id = Column(PGUUID(as_uuid=True), ForeignKey("workspaces.id", ondelete="CASCADE"), nullable=False)
    name = Column(String(NAME_MAX), nullable=False)
    title = Column(Text, nullable=False)
    latest_version = Column(Integer, nullable=False)
    created_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
    updated_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now())
    archived_at = Column(DateTime(timezone=True), nullable=True)

    __table_args__ = (UniqueConstraint("workspace_id", "name", name="uq_workflow_definitions_workspace_name"),)


class WorkflowVersion(Base):
    """One saved file. Never changed."""

    __tablename__ = "workflow_versions"

    definition_id = Column(PGUUID(as_uuid=True), ForeignKey("workflow_definitions.id", ondelete="CASCADE"), primary_key=True)
    version = Column(Integer, primary_key=True)
    source = Column(Text, nullable=False)
    digest = Column(String(DIGEST_MAX), nullable=False)
    note = Column(Text, nullable=True)
    saved_by = Column(Integer, ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    saved_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())


class WorkflowRun(Base):
    """One use of a version, from its start to long after its end."""

    __tablename__ = "workflow_runs"

    id = Column(PGUUID(as_uuid=True), primary_key=True, default=uuid4)
    workspace_id = Column(PGUUID(as_uuid=True), ForeignKey("workspaces.id", ondelete="CASCADE"), nullable=False)
    definition_id = Column(PGUUID(as_uuid=True), ForeignKey("workflow_definitions.id", ondelete="CASCADE"), nullable=False)
    version = Column(Integer, nullable=False)
    # The Mission that carries it. Empty once that Mission is archived.
    mission_id = Column(PGUUID(as_uuid=True), ForeignKey("orchestration_runs.id", ondelete="SET NULL"), nullable=True)
    title = Column(Text, nullable=False)
    about = Column(Text, nullable=False)
    facts = Column(JSONB, nullable=False)
    # The agent each agent step was given when the run started, by step.
    agents = Column(JSONB, nullable=False, server_default=text("'{}'::jsonb"))
    state = Column(String(STATE_MAX), nullable=False, default=RUNNING, server_default=RUNNING)
    started_by = Column(Integer, ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    started_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
    ended_at = Column(DateTime(timezone=True), nullable=True)
    # What each waiting step waits for, since when, and its last error, so that a list needs no other read.
    waits = Column(JSONB, nullable=False, server_default=text("'[]'::jsonb"))
    waiting_since = Column(DateTime(timezone=True), nullable=True)
    # When the engine next has something to look at. Empty: now.
    look_again_at = Column(DateTime(timezone=True), nullable=True)
    outcome = Column(Text, nullable=True)
    record = Column(JSONB, nullable=False, server_default=text("'{}'::jsonb"))

    __table_args__ = (
        CheckConstraint(f"state IN ({_STATES})", name="ck_workflow_runs_state"),
        Index("ix_workflow_runs_latest", "workspace_id", "definition_id", started_at.desc()),
        Index("ix_workflow_runs_due", "look_again_at", postgresql_where=text("look_again_at IS NOT NULL")),
        Index("ix_workflow_runs_open", "workspace_id", "waiting_since", postgresql_where=text(_OPEN)),
        Index("uq_workflow_runs_mission", "mission_id", unique=True),
    )
