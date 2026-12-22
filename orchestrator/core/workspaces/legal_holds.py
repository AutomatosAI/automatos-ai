"""PRD-313 US-303: legal holds, what waits for them, and a workspace's own retention window (§4.8).

* ``legal_holds``: a workspace, or one person in it, whose audit rows must stay for a legal claim, and why. While one
  is in force, retention leaves those rows, and an erasure or a purge that meets it waits (GDPR Art. 17(3)(e)).
* ``waiting_erasures``: each erasure or purge that waits. It keeps who is to be erased for as long as it waits, because
  nothing else would know, and goes once the erasure is done.
* ``audit_windows``: how long a workspace keeps its log, when that is longer than the install does, and why.

None has a foreign key to the workspace: a hold keeps the rows also of one that was deleted some other way.
"""
from __future__ import annotations

import uuid

from sqlalchemy import Boolean, CheckConstraint, Column, DateTime, Index, Integer, String, Text, false, text
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.sql import func

from core.database.base import Base

WORKSPACE, PERSON = "workspace", "person"
# What waits: a workspace's purge; an account; somebody a workspace holds data about; a product's end user; and what is
# left of one of these in audit rows that a hold on somebody else keeps.
A_WORKSPACE, AN_ACCOUNT, A_SUBJECT, AN_END_USER, AUDIT_ROWS = "workspace", "account", "subject", "end_user", "audit_rows"


class LegalHold(Base):
    __tablename__ = "legal_holds"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    workspace_id = Column(UUID(as_uuid=True), nullable=False)
    covers = Column(String(20), nullable=False)
    # An email address, or the workspace's own id for somebody. Emptied when they are erased after the hold.
    person = Column(String(255), nullable=True)
    account_id = Column(Integer, nullable=True)  # when they had an account as it was placed: an address can change
    reason = Column(Text, nullable=False)
    placed_by = Column(Integer, nullable=True)
    by_operator = Column(Boolean, nullable=False, default=False, server_default=false())  # only they can lift it then
    placed_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
    lifted_by = Column(Integer, nullable=True)
    lifted_at = Column(DateTime(timezone=True), nullable=True)

    __table_args__ = (
        Index("ix_legal_holds_workspace", "workspace_id"),
        Index("ix_legal_holds_in_force", "workspace_id", postgresql_where=text("lifted_at IS NULL")),
        CheckConstraint(f"covers IN ('{WORKSPACE}', '{PERSON}')", name="ck_legal_holds_covers"),
        CheckConstraint(f"covers = '{WORKSPACE}' OR person IS NOT NULL OR lifted_at IS NOT NULL", name="ck_legal_holds_person"),
    )


class WaitingErasure(Base):
    __tablename__ = "waiting_erasures"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    kind = Column(String(20), nullable=False)
    workspace_id = Column(UUID(as_uuid=True), nullable=True)  # none for an account: it is erased everywhere
    subjects = Column(JSONB, nullable=False)
    reference = Column(String(32), nullable=False)  # the one that the answer to the request has
    requested_by = Column(String(255), nullable=False)
    asked_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
    tried_at = Column(DateTime(timezone=True), nullable=True)

    __table_args__ = (
        # Asking again does not make a second one. What is left of two erasures can be in the same rows, and each has
        # its own reference to put in the receipt.
        Index("ux_waiting_erasures_what", "kind", text("coalesce(workspace_id, '00000000-0000-0000-0000-000000000000'::uuid)"),
              text("md5(subjects::text)"), text(f"(CASE WHEN kind = '{AUDIT_ROWS}' THEN reference ELSE '' END)"), unique=True),
    )


class AuditWindow(Base):
    __tablename__ = "audit_windows"

    workspace_id = Column(UUID(as_uuid=True), primary_key=True)
    days = Column(Integer, nullable=False)
    reason = Column(Text, nullable=False)
    set_by = Column(Integer, nullable=True)
    set_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())


__all__ = ["A_SUBJECT", "A_WORKSPACE", "AN_ACCOUNT", "AN_END_USER", "AUDIT_ROWS", "PERSON", "WORKSPACE", "AuditWindow",
           "LegalHold", "WaitingErasure"]
