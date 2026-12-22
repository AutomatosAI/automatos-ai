"""PRD-313 §4.6: seals, which show that a row is missing.

A signature shows that a row was changed, and says nothing when a whole row goes. So about once a minute a job
(``services.audit_sealing``) seals the new rows of each workspace. A seal lists its rows by number and hash, holds
the hash of the seal before it, and is signed. The rows with no workspace have a chain of their own.

Nothing in a seal points to a person: a row's hash does not change when an erasure empties the row, and by then
nothing can be found from it (``audit_canonical``).
"""
from __future__ import annotations

from typing import Any, Optional

from sqlalchemy import BigInteger, Boolean, Column, DateTime, ForeignKey, Index, Integer, String, cast, literal_column, text
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.sql import func

from core.database.base import Base
from core.workspaces.audit_guard import guard

NO_WORKSPACE = "00000000-0000-0000-0000-000000000000"


class AuditSeal(Base):
    __tablename__ = "audit_seals"

    id = Column(BigInteger, primary_key=True, autoincrement=True)
    workspace_id = Column(UUID(as_uuid=True), nullable=True)
    number = Column(Integer, nullable=False)  # its place in the workspace's chain, from 1
    created_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
    rows = Column(Integer, nullable=False)  # none in the seal that began signing
    last_row_id = Column(Integer, nullable=False)
    # Made while signing was new here, so a row in it may be from before that and have no signature.
    before_signing = Column(Boolean, nullable=False)
    rows_hash = Column(String(64), nullable=False)
    previous_hash = Column(String(64), nullable=True)
    hash = Column(String(64), nullable=False)
    key_id = Column(String(16), nullable=True)
    signature = Column(String(64), nullable=True)

    __table_args__ = (
        # One chain for each workspace, and it cannot fork.
        Index("ux_audit_seals_place", text(f"coalesce(workspace_id, '{NO_WORKSPACE}'::uuid)"), "number", unique=True),
        Index("ix_audit_seals_created", "created_at"),
        # To find the chains that were never signed, once there is a key.
        Index("ix_audit_seals_not_signed", "workspace_id", postgresql_where=text("signature IS NULL")),
    )


class AuditSealRow(Base):
    __tablename__ = "audit_seal_rows"

    seal_id = Column(BigInteger, ForeignKey("audit_seals.id"), primary_key=True)
    row_id = Column(Integer, primary_key=True)
    row_hash = Column(String(64), nullable=False)
    signed = Column(Boolean, nullable=False)

    __table_args__ = (Index("ux_audit_seal_rows_row", "row_id", unique=True),)  # a row is sealed once


def in_chain(workspace_id: Optional[Any]) -> Any:
    """The seals of this workspace or, with None, of the rows with no workspace. As the unique index says it, so that
    it is used."""
    none = cast(literal_column(f"'{NO_WORKSPACE}'"), UUID(as_uuid=True))
    return func.coalesce(AuditSeal.workspace_id, none) == cast(str(workspace_id or NO_WORKSPACE), UUID(as_uuid=True))


guard(AuditSeal.__table__)
guard(AuditSealRow.__table__)

__all__ = ["NO_WORKSPACE", "AuditSeal", "AuditSealRow", "in_chain"]
