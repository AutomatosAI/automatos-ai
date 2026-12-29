"""PRD-320: a workflow, its versions, and the record of each run.

* ``workflow_definitions``: one named workflow of a workspace. Archived, never deleted, because runs point at it.
* ``workflow_versions``: the file, word for word. A row is written once and never changed.
* ``workflow_drafts``: a file that somebody proposes. Nothing runs from it. A person saves it as a version, or throws it away.
* ``workflow_runs``: one use of a version. A run is a Mission while it moves, and a finished Mission is deleted after a
  while (``COORDINATOR_ARCHIVE_AFTER_DAYS``). This row stays. ``record`` holds each step as it goes: what it waits for, who
  or what did it, what it gave and what approved it.
* ``workflow_starts``: a person turned on what the file says starts it: a time, a ticket or a signed call. Turned off, the row stays.

The old ``workflows`` table (``core.models.core.Workflow``) is something else.

Pure data: ``services/workflow_engine`` moves it. The Alembic revision ``prd320_w1_workflows_20261225`` declares the same
names, and ``prd320_w2_workflow_drafts_20261225`` those of the drafts.
"""
from __future__ import annotations

from uuid import uuid4

from sqlalchemy import Boolean, CheckConstraint, Column, DateTime, ForeignKey, Index, Integer, String, Text, UniqueConstraint, text
from sqlalchemy.dialects.postgresql import JSONB, UUID as PGUUID
from sqlalchemy.sql import func

from core.database.base import Base

NAME_MAX = 63
MODULE_MAX = 100
TITLE_MAX = 255
DIGEST_MAX = 64
STATE_MAX = 16

RUNNING, PAUSED = "running", "paused"
FINISHED, FAILED, STOPPED = "finished", "failed", "stopped"
OPEN_STATES = (RUNNING, PAUSED)
ENDED_STATES = (FINISHED, FAILED, STOPPED)
_STATES = ", ".join(f"'{state}'" for state in (*OPEN_STATES, *ENDED_STATES))
DRAFT_OPEN, DRAFT_SAVED, DRAFT_THROWN_AWAY, DRAFT_REPLACED = "open", "saved", "thrown_away", "replaced"
_DRAFT_STATES = ", ".join(f"'{state}'" for state in (DRAFT_OPEN, DRAFT_SAVED, DRAFT_THROWN_AWAY, DRAFT_REPLACED))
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
    # The module that brought it. Only that module changes its file.
    module_id = Column(String(MODULE_MAX), nullable=True)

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
    # Everyone who wrote part of the draft that it came from, each yes to it with its time, and when they were enough for it to run.
    # Only a version that changes something outside, or that follows one that does, needs them.
    writers = Column(JSONB, nullable=False, default=list, server_default=text("'[]'::jsonb"))
    follows_changes = Column(Boolean, nullable=False, default=False, server_default=text("false"))
    yeses = Column(JSONB, nullable=False, default=list, server_default=text("'[]'::jsonb"))
    confirmed_by = Column(Integer, ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    confirmed_at = Column(DateTime(timezone=True), nullable=True)
    # Where the file was read, when nobody wrote it here: a repository, its path and commit, or a module and its version.
    came_from = Column(JSONB(none_as_null=True), nullable=True)


class WorkflowStart(Base):
    """What starts a workflow by itself, while it is on. Its runs start in the name of whoever turned it on."""

    __tablename__ = "workflow_starts"

    id = Column(PGUUID(as_uuid=True), primary_key=True, default=uuid4)
    workspace_id = Column(PGUUID(as_uuid=True), ForeignKey("workspaces.id", ondelete="CASCADE"), nullable=False)
    definition_id = Column(PGUUID(as_uuid=True), ForeignKey("workflow_definitions.id", ondelete="CASCADE"), nullable=False)
    sort = Column(String(STATE_MAX), nullable=False)
    # The version that ran when it was turned on. That is what the person put their name to.
    version = Column(Integer, nullable=False)
    turned_on_by = Column(Integer, ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    turned_on_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
    turned_off_by = Column(Integer, ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    turned_off_at = Column(DateTime(timezone=True), nullable=True)
    # Every time up to here was dealt with, and when to look again. A signed call is not looked for.
    looked_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
    look_again_at = Column(DateTime(timezone=True), nullable=True)
    # The column, and the tickets that were in it at the last look. One that is not among them has just come in.
    seen = Column(JSONB, nullable=False, default=dict, server_default=text("'{}'::jsonb"))
    # What a call from outside is signed with, encrypted, and its signature profile (PRD-324).
    signature_profile = Column(String(32), nullable=False, default="standard_webhooks", server_default="standard_webhooks")
    secret_encrypted = Column(Text, nullable=True)
    # Previous signing secret held during a zero-downtime grace window (cleared when grace_minutes == 0 or turned off).
    previous_secret_encrypted = Column(Text, nullable=True)
    previous_secret_expires_at = Column(DateTime(timezone=True), nullable=True)
    event_filter = Column(JSONB(none_as_null=True), nullable=True)
    # Why it started nothing the last time, in words.
    problem = Column(Text, nullable=True)
    problem_at = Column(DateTime(timezone=True), nullable=True)
    # The problem is one that starts nothing at all until somebody does something about it.
    stopped = Column(Boolean, nullable=False, default=False, server_default=text("false"))

    __table_args__ = (
        Index("uq_workflow_starts_on", "definition_id", unique=True, postgresql_where=text("turned_off_at IS NULL")),
        Index("ix_workflow_starts_due", "look_again_at", postgresql_where=text("turned_off_at IS NULL AND look_again_at IS NOT NULL")),
    )


class WorkflowStandingRule(Base):
    """An admin's yes, given ahead, to one check with the inputs it lists, until a day. Turned off, it stays as the record of it."""

    __tablename__ = "workflow_standing_rules"

    id = Column(PGUUID(as_uuid=True), primary_key=True, default=uuid4)
    workspace_id = Column(PGUUID(as_uuid=True), ForeignKey("workspaces.id", ondelete="CASCADE"), nullable=False)
    name = Column(String(NAME_MAX), nullable=False)
    check_name = Column(Text, nullable=False)
    only_for = Column(JSONB, nullable=False)
    reason = Column(Text, nullable=False)
    ends_at = Column(DateTime(timezone=True), nullable=False)
    turned_on_by = Column(Integer, ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    turned_on_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
    turned_off_by = Column(Integer, ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    turned_off_at = Column(DateTime(timezone=True), nullable=True)

    __table_args__ = (
        Index("uq_workflow_standing_rules_on", "workspace_id", "name", unique=True, postgresql_where=text("turned_off_at IS NULL")),
    )


class WorkflowDraft(Base):
    """One proposed file. The file is never changed: another try is another draft, and the first one says so."""

    __tablename__ = "workflow_drafts"

    id = Column(PGUUID(as_uuid=True), primary_key=True, default=uuid4)
    workspace_id = Column(PGUUID(as_uuid=True), ForeignKey("workspaces.id", ondelete="CASCADE"), nullable=False)
    # The workflow and the version that it changes. Both are empty for a workflow that is new.
    definition_id = Column(PGUUID(as_uuid=True), ForeignKey("workflow_definitions.id", ondelete="CASCADE"), nullable=True)
    based_on = Column(Integer, nullable=True)
    title = Column(Text, nullable=False)
    source = Column(Text, nullable=False)
    note = Column(Text, nullable=True)
    by_auto = Column(Boolean, nullable=False)
    made_for = Column(Integer, ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    # Whom it and every draft that it replaced were made for.
    writers = Column(JSONB, nullable=False, default=list, server_default=text("'[]'::jsonb"))
    state = Column(String(STATE_MAX), nullable=False, default=DRAFT_OPEN, server_default=DRAFT_OPEN)
    replaced_by = Column(PGUUID(as_uuid=True), ForeignKey("workflow_drafts.id", ondelete="SET NULL"), nullable=True)
    saved_version = Column(Integer, nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
    closed_at = Column(DateTime(timezone=True), nullable=True)

    __table_args__ = (
        CheckConstraint(f"state IN ({_DRAFT_STATES})", name="ck_workflow_drafts_state"),
        CheckConstraint("(definition_id IS NULL) = (based_on IS NULL)", name="ck_workflow_drafts_based_on"),
        Index("ix_workflow_drafts_latest", "workspace_id", created_at.desc()),
        Index("ix_workflow_drafts_replaced_by", "replaced_by", postgresql_where=text("replaced_by IS NOT NULL")),
    )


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
    # When no person started it: what did, the time it was for or the ticket, and what tells one start from another.
    start_id = Column(PGUUID(as_uuid=True), ForeignKey("workflow_starts.id", ondelete="SET NULL"), nullable=True)
    start_key = Column(Text, nullable=True)
    because = Column(JSONB(none_as_null=True), nullable=True)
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
        Index("uq_workflow_runs_start_key", "definition_id", "start_key", unique=True, postgresql_where=text("start_key IS NOT NULL")),
        Index("ix_workflow_runs_start", "start_id", started_at.desc(), postgresql_where=text("start_id IS NOT NULL")),
    )


class WorkflowWebhookDelivery(Base):
    """PRD-324 Wave 2: audit receipt (and optional short-lived encrypted replay payload) for an inbound webhook call.

    Unauthenticated rejections (``outcome == 'rejected_auth'``) NEVER persist request bodies, signature headers,
    ``delivery_key``, or ``payload_sha256``. Authenticated receipts scrub ``payload_preview`` with both
    ``secret_scrubber`` and per-workflow ``redact_fields``; ``replay_payload_encrypted`` stores only
    ``secret_scrubber``-scrubbed bodies for ``rejected_payload`` / ``failed_start`` when retention > 0 days.
    """

    __tablename__ = "workflow_webhook_deliveries"

    id = Column(PGUUID(as_uuid=True), primary_key=True, default=uuid4)
    workspace_id = Column(PGUUID(as_uuid=True), ForeignKey("workspaces.id", ondelete="CASCADE"), nullable=False)
    definition_id = Column(PGUUID(as_uuid=True), ForeignKey("workflow_definitions.id", ondelete="CASCADE"), nullable=False)
    start_id = Column(PGUUID(as_uuid=True), ForeignKey("workflow_starts.id", ondelete="SET NULL"), nullable=True)
    received_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
    signature_profile = Column(String(32), nullable=False, default="standard_webhooks", server_default="standard_webhooks")
    delivery_key = Column(Text, nullable=True)
    payload_sha256 = Column(String(64), nullable=True)
    outcome = Column(String(32), nullable=False)
    http_status = Column(Integer, nullable=False)
    run_id = Column(PGUUID(as_uuid=True), ForeignKey("workflow_runs.id", ondelete="SET NULL"), nullable=True)
    error = Column(Text, nullable=True)
    payload_preview = Column(JSONB(none_as_null=True), nullable=True)
    replay_payload_encrypted = Column(Text, nullable=True)
    replayed_at = Column(DateTime(timezone=True), nullable=True)
    expires_at = Column(DateTime(timezone=True), nullable=False)

    __table_args__ = (
        Index("ix_workflow_webhook_deliveries_ws_def_received", "workspace_id", "definition_id", received_at.desc()),
        Index(
            "ix_workflow_webhook_deliveries_dedup",
            "workspace_id",
            "start_id",
            "payload_sha256",
            received_at.desc(),
            postgresql_where=text("payload_sha256 IS NOT NULL"),
        ),
        Index("ix_workflow_webhook_deliveries_expires", "expires_at"),
    )
