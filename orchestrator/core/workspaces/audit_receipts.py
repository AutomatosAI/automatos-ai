"""PRD-313 US-201: what is kept when audit rows go.

* ``workspace_closed``: a workspace was deleted, and its rows with it. Which one, from when to when, how many.
* ``person_erased``: rows of a workspace no longer say who, or no longer name somebody. How many, and the
  reference the answer to the request carries. Never who, and never which rows: a list would link them again.
* ``rows_expired``: rows older than the retention window. How many, and which numbers they had.

A receipt has no foreign key to the workspace, because it outlives it. It holds nothing about a person.
"""
from __future__ import annotations

import uuid
from typing import Any, Optional

from sqlalchemy import Column, DateTime, String
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Session
from sqlalchemy.sql import func

from core.database.base import Base
from core.workspaces.audit_guard import guard

WORKSPACE_CLOSED, PERSON_ERASED, ROWS_EXPIRED = "workspace_closed", "person_erased", "rows_expired"


class AuditReceipt(Base):
    __tablename__ = "audit_receipts"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    kind = Column(String(30), nullable=False)
    workspace_id = Column(UUID(as_uuid=True), nullable=True, index=True)
    body = Column(JSONB, nullable=False)
    created_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())


guard(AuditReceipt.__table__)


def give_receipt(db: Session, kind: str, workspace_id: Optional[Any], **body: Any) -> AuditReceipt:
    """Add it to ``db``'s transaction, so it is there exactly when the rows are gone."""
    receipt = AuditReceipt(kind=kind, workspace_id=workspace_id, body=body)
    db.add(receipt)
    return receipt


__all__ = ["PERSON_ERASED", "ROWS_EXPIRED", "WORKSPACE_CLOSED", "AuditReceipt", "give_receipt"]
