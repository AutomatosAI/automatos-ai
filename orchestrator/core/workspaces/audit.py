"""The workspace's audit log: its table and its one writer (PRD-181 S1, PRD-313 §4.1)."""
import logging
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Iterator, Mapping, Optional

from sqlalchemy import Boolean, CheckConstraint, Column, DateTime, Index, Integer, String, event, false, text
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session
from sqlalchemy.sql import func

from core.database.base import Base
from core.workspaces import audit_failures
from core.workspaces.audit_actor import ACTOR_PERSON, ACTOR_SYSTEM, Actor, acting, request_actor
from core.workspaces.audit_clean import clean_details, fit
from core.workspaces.audit_signing import sign
from core.workspaces.audit_guard import ERASABLE, guard

logger = logging.getLogger(__name__)

# How long a row written after the fact waits for a lock before it is counted as lost.
LOCK_TIMEOUT_MS = 3000
_TEXT_COLUMNS = ("actor_type", "action", "resource_type", "resource_id", "resource_name", "ip_address", "user_agent")


# Whether the workspace exists, and when the transaction started. In UTC, as the column is read: its own default is in
# the session's time zone, which is another one where the database's server is set to its own.
_WHERE_AND_WHEN = "SELECT EXISTS (SELECT 1 FROM workspaces WHERE id = CAST({} AS uuid)), now() AT TIME ZONE 'UTC'"


class AuditLog(Base):
    """Track all important actions within a workspace.

    PRD-181 S1 (EU-AI-Act Art.12): this table is the per-tenant record-keeping
    substrate for *every* policy verdict, not just human-initiated member
    actions. Because agent / heartbeat / scheduled tool calls have **no human
    principal**, ``user_id`` is nullable — a NULL user is a non-human actor,
    and ``actor_type`` + ``details.actor_type`` carry the true actor (agent id,
    system). Recording those calls is the whole point of Art.12; the old
    pattern of skipping the audit when no user was present would leave the
    autonomous surfaces unlogged.
    """
    __tablename__ = "audit_logs"

    id = Column(Integer, primary_key=True)
    # Neither id is a foreign key (PRD-313 §4.5): deleting a workspace or a person may not change this table
    # behind its back. ``services.audit_erasure`` does what the erasure asks for, and daily for one it missed.
    # NULL workspace: what is said about a workspace that is gone, and a retention sweep of such rows.
    workspace_id = Column(UUID(as_uuid=True), nullable=True)
    # NULL user (PRD-181 S1): an agent, a schedule or the system acted, or the person was erased.
    user_id = Column(Integer, nullable=True)

    # Who acted — 'user' | 'agent' | 'system' (PRD-181 S1). The fine-grained
    # identity (agent id, tool trace) lives in `details`.
    actor_type = Column(String(20), nullable=False, default="user", server_default="user")

    # What happened
    action = Column(String(100), nullable=False)  # 'agent:created', 'policy:deny', etc.
    resource_type = Column(String(50), nullable=True)  # 'agent', 'tool', etc.
    resource_id = Column(String(255), nullable=True)  # ID of affected resource
    resource_name = Column(String(255), nullable=True)  # Human-readable name

    # Additional context
    details = Column(JSONB, default={})  # Any extra info
    ip_address = Column(String(45), nullable=True)  # IPv6 compatible
    user_agent = Column(String(500), nullable=True)

    created_at = Column(DateTime, server_default=func.now())

    # A person's right to erasure emptied who acted, or what the row says (PRD-313 §4.7).
    actor_erased = Column(Boolean, nullable=False, default=False, server_default=false())
    content_erased = Column(Boolean, nullable=False, default=False, server_default=false())

    # What shows that the row is as it was written (PRD-313 §4.6, ``audit_signing``). Empty in a row from before that.
    event_id = Column(UUID(as_uuid=True), nullable=True)
    actor_salt = Column(String(64), nullable=True)
    actor_digest = Column(String(64), nullable=True)
    content_salt = Column(String(64), nullable=True)
    content_digest = Column(String(64), nullable=True)
    key_id = Column(String(16), nullable=True)
    signature = Column(String(64), nullable=True)
    actor_mark = Column(String(100), nullable=True)  # signed by the erasure that emptied the part
    content_mark = Column(String(100), nullable=True)

    __table_args__ = (
        # PRD-196 S3: the audit-log read view (workspace-scoped, newest-first)
        # and the S5 retention sweep (created_at < cutoff) both scan by these two
        # columns. Migration prd196_audit_logs_ws_created_idx creates the same
        # index in prod; declared here so create_all-based test DBs match.
        Index("ix_audit_logs_workspace_created", "workspace_id", "created_at"),
        # One thing's history: who changed this agent (PRD-313 US-301).
        Index("ix_audit_logs_resource", "workspace_id", "resource_type", "resource_id", "created_at",
              postgresql_where=text("resource_id IS NOT NULL")),
        # The rows one person made (PRD-313 §4.7): the erasure of their account, and the daily check.
        Index("ix_audit_logs_user", "user_id", postgresql_where=text("user_id IS NOT NULL")),
        # A copy of a signed row would have a good signature (PRD-313 §4.6).
        Index("ux_audit_logs_event", "event_id", unique=True, postgresql_where=text("event_id IS NOT NULL")),
        # Only post-erasure governance receipts and NULL-workspace retention sweep
        # summaries may omit workspace_id; all other audit writers stay fail-closed.
        CheckConstraint(
            "workspace_id IS NOT NULL OR action IN ('gdpr:erasure', 'audit:retention_sweep')",
            name="ck_audit_logs_workspace_or_governance",
        ),
    )


guard(AuditLog.__table__, ERASABLE)


@event.listens_for(AuditLog, "before_insert")
def _storable(_mapper: Any, connection: Any, row: AuditLog) -> None:
    """Every row, whoever built it, is cut and cleaned to what its columns hold (PRD-313 US-101), refused for a
    workspace that does not exist, and signed."""
    found, now = True, datetime.now(timezone.utc).replace(tzinfo=None)
    if connection.dialect.name == "postgresql":
        found, now = connection.execute(text(_WHERE_AND_WHEN.format("(:ws)")), {"ws": _said(row.workspace_id)}).one()
    _finish(row, found, now)


def _said(workspace_id: Any) -> Optional[str]:
    return str(workspace_id) if workspace_id is not None else None


def _finish(row: AuditLog, found: bool, now: datetime) -> None:
    """The row as the database will keep it, and its signature. The refusal is what the foreign key did, for a
    new row only."""
    if row.workspace_id is not None and not found:
        raise IntegrityError("INSERT INTO audit_logs", {"workspace_id": str(row.workspace_id)},
                             LookupError("an audit row names a workspace that does not exist"))
    for name in _TEXT_COLUMNS:
        setattr(row, name, fit(getattr(row, name), AuditLog.__table__.columns[name].type.length))
    row.details = clean_details(row.details)
    row.actor_type = row.actor_type or ACTOR_PERSON
    row.workspace_id = uuid.UUID(str(row.workspace_id)) if row.workspace_id is not None else None
    row.user_id = int(row.user_id) if row.user_id is not None else None
    row.created_at = row.created_at or now
    if row.created_at.tzinfo is not None:  # the column has none, and the database would use its session's
        row.created_at = row.created_at.astimezone(timezone.utc).replace(tzinfo=None)
    sign(row)


def write_with_cursor(cursor: Any, row: AuditLog) -> None:
    """``row`` in the transaction of a psycopg2 cursor, for the few writers that hold one instead of a session."""
    from psycopg2.extras import Json

    cursor.execute(_WHERE_AND_WHEN.format("(%s)"), (_said(row.workspace_id),))
    _finish(row, *cursor.fetchone())
    given = {c.name: getattr(row, c.name) for c in AuditLog.__table__.columns if getattr(row, c.name) is not None}
    as_text = {name: str(given[name]) for name in ("workspace_id", "event_id") if name in given}
    values = {**given, **as_text, "details": Json(row.details)}
    columns, named = ", ".join(values), ", ".join(f"%({name})s" for name in values)
    cursor.execute(f"INSERT INTO audit_logs ({columns}) VALUES ({named})", values)  # noqa: S608 — the model's column names


class AuditService:
    """The one writer of ``audit_logs`` rows (PRD-313 §4.1).

    * ``add``: the row joins the caller's transaction, and the caller commits.
    * ``save``: the row and the caller's change are committed here, or neither is.
    * ``log``: for something that already happened. Its own session: the caller's is left alone.
    """

    def __init__(self, db: Any) -> None:
        self.db = db

    @staticmethod
    def _entry(
        db: Any,
        workspace_id: Any,
        user_id: Optional[int],
        action: str,
        *,
        resource_type: Optional[str] = None,
        resource_id: Any = None,
        resource_name: Optional[str] = None,
        details: Optional[Mapping[str, Any]] = None,
        ip_address: Optional[str] = None,
        user_agent: Optional[str] = None,
        actor_type: Optional[str] = None,
    ) -> AuditLog:
        """The audit row all three methods write. What a person's row leaves out about who they are, the
        request being served fills in (``audit_actor``); ``db`` looks the person up. With neither a person
        nor an ``actor_type``, it is whoever is acting: an agent's tool call, the request, or the system."""
        asked: Optional[Actor] = None
        if user_id is None and actor_type is None:
            asked = acting(db)
        elif actor_type in (None, ACTOR_PERSON):
            asked = request_actor(db)
        if asked is not None and user_id is None:
            user_id, actor_type, details = asked.user_id, asked.actor_type, {**asked.details, **(details or {})}
        if asked is not None and user_id == asked.user_id:
            ip_address, user_agent = ip_address or asked.ip_address, user_agent or asked.user_agent
        return AuditLog(
            workspace_id=workspace_id,
            user_id=user_id,
            actor_type=actor_type or (ACTOR_PERSON if user_id is not None else ACTOR_SYSTEM),
            action=action,
            resource_type=resource_type,
            resource_id=str(resource_id) if resource_id is not None else None,
            resource_name=resource_name,
            details=details or {},
            ip_address=ip_address,
            user_agent=user_agent,
        )

    def add(self, workspace_id: Any, user_id: Optional[int], action: str, **fields: Any) -> AuditLog:
        """Add an audit row to the caller's transaction, without committing: the caller's commit writes
        it together with the change it records, and a failure to write it is the caller's to handle.
        ``fields`` are ``_entry``'s keyword arguments."""
        entry = self._entry(self.db, workspace_id, user_id, action, **fields)
        self.db.add(entry)
        return entry

    def save(self, workspace_id: Any, user_id: Optional[int], action: str, **fields: Any) -> Optional[AuditLog]:
        """Commit the caller's change and its audit row together, or neither.

        None when it could not be done: the whole transaction has been rolled back and the reason
        logged, and the caller must say the change was not made."""
        try:
            entry = self.add(workspace_id, user_id, action, **fields)
            self.db.commit()
            return entry
        except Exception:
            self.db.rollback()
            logger.exception("Audit %s: the change was rolled back, its row could not be written", action)
            return None

    def log(self, workspace_id: Any, user_id: Optional[int], action: str, **fields: Any) -> Optional[AuditLog]:
        """Record something that already happened, in a session of its own.

        The caller's transaction is neither committed nor rolled back, so call this only after the
        change is committed: what the caller still holds stays the caller's. A failure is logged and
        counted (``audit_failures``) and answers None. ``user_id`` is None for an agent or the system;
        ``actor_type`` says which, and the row is written all the same (PRD-181 S1 / Art.12)."""
        scope = str(workspace_id) if workspace_id is not None else None
        lost = audit_failures.take(scope) if scope is not None else None
        try:
            with own_session(self.db) as session:
                entry = self._entry(session, workspace_id, user_id, action, **fields)
                session.add(entry)
                if lost is not None:
                    session.add(self._entry(session, workspace_id, None, audit_failures.WRITE_FAILED,
                                            actor_type=ACTOR_SYSTEM, details=lost.details()))
                session.commit()
            return entry
        except Exception:
            logger.exception("Audit %s could not be written", action)
            if lost is not None:
                audit_failures.restore(scope, lost)
            audit_failures.note(scope, action)
            return None


@contextmanager
def own_session(db: Any) -> Iterator[Session]:
    """A new session on ``db``'s database. It gives up on a lock the caller may be holding, rather than
    wait for it for ever."""
    # On a session bound to one connection there is no second transaction to have: a savepoint inside the
    # caller's keeps a failure here from undoing the caller's work.
    session = Session(bind=db.get_bind(), expire_on_commit=False, join_transaction_mode="create_savepoint")
    try:
        if session.get_bind().dialect.name == "postgresql":
            session.execute(text(f"SET LOCAL lock_timeout = '{LOCK_TIMEOUT_MS}ms'"))
        yield session
    except BaseException:
        session.rollback()
        raise
    finally:
        session.close()
