"""PRD-313 US-201: what is kept when audit rows go.

* ``workspace_closed``: a workspace was deleted, and its rows with it. Which one, from when to when, how many.
* ``person_erased``: rows of a workspace no longer say who, or no longer name somebody. How many, and the
  reference the answer to the request carries. Never who, and never which rows: a list would link them again.
* ``rows_expired``: rows older than the retention window. How many, and which numbers they had.
* ``seals_expired``: the oldest seals of a chain, all of whose rows are gone. The number and hash of the last one.

A receipt has no foreign key to the workspace, because it outlives it. It holds nothing about a person. It is
signed with the audit key, as a row is (``audit_signing``), so that one cannot be made up to explain a missing row.
"""
from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any, Mapping, Optional

from sqlalchemy import Column, DateTime, String
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Session
from sqlalchemy.sql import func

from core.database.base import Base
from core.workspaces.audit_canonical import canonical
from core.workspaces.audit_guard import guard
from core.workspaces.audit_signing import Key, is_signed_by, signature, signing_key

WORKSPACE_CLOSED, PERSON_ERASED = "workspace_closed", "person_erased"
ROWS_EXPIRED, SEALS_EXPIRED = "rows_expired", "seals_expired"
RECEIPT_VERSION = "automatos-audit-receipt-1"


class AuditReceipt(Base):
    __tablename__ = "audit_receipts"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    kind = Column(String(30), nullable=False)
    workspace_id = Column(UUID(as_uuid=True), nullable=True, index=True)
    body = Column(JSONB, nullable=False)
    created_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
    key_id = Column(String(16), nullable=True)
    signature = Column(String(64), nullable=True)


guard(AuditReceipt.__table__)


def give_receipt(db: Session, kind: str, workspace_id: Optional[Any], **body: Any) -> AuditReceipt:
    """Add it to ``db``'s transaction, so it is there exactly when the rows are gone."""
    receipt = AuditReceipt(id=uuid.uuid4(), kind=kind, workspace_id=workspace_id, body=body,
                           created_at=datetime.now(timezone.utc))
    if key := signing_key():
        receipt.key_id, receipt.signature = key.name, signature(key, _said(receipt))
    db.add(receipt)
    return receipt


def _said(receipt: AuditReceipt) -> str:
    return canonical([RECEIPT_VERSION, receipt.id, receipt.kind, receipt.workspace_id, receipt.body, receipt.created_at])


def is_genuine(receipt: AuditReceipt, keys: Mapping[str, Key]) -> bool:
    """Whether the app wrote it, and nobody has changed it."""
    return is_signed_by(keys, receipt.key_id, _said(receipt), receipt.signature)


__all__ = ["PERSON_ERASED", "ROWS_EXPIRED", "SEALS_EXPIRED", "WORKSPACE_CLOSED", "AuditReceipt", "give_receipt", "is_genuine"]
