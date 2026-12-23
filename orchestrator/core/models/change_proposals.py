"""PRD-316 — changes a person signs, the keys they sign with, and the Executors that apply them.

* ``change_proposals``: one change asked for on a ticket. It holds what was asked, the exact change the Executor
  wrote (``document``, its canonical text), the approval a person signed, and where the change stands. The approval
  card itself stays in ``approval_grants`` (subject ``change_proposal``), the one list of approvals. The document has
  its own column because it can be a megabyte, and every inbox read returns an approval's ``details``.
* ``approver_keys``: the public half of a person's passkey for approving. The private half never leaves their
  device. A removed key keeps its row, so an old approval can still say which key signed it.
* ``change_executors``: each Executor of a workspace, when it was last in touch, and what it said it allows
  (``hello``). Without it an agent could not know which templates exist, and a card could not say that a key is not
  registered yet. It holds no patch, no query and no credential.

Pure data: the services in ``services/changes`` move it. The Alembic revision ``prd316_w1_signed_changes_20261222``
declares the same names.
"""
from __future__ import annotations

from uuid import uuid4

from sqlalchemy import BigInteger, Boolean, Column, DateTime, ForeignKey, Index, Integer, String, Text, UniqueConstraint, false, text
from sqlalchemy.dialects.postgresql import JSONB, UUID as PGUUID
from sqlalchemy.sql import func

from core.database.base import Base

EXECUTOR_ID_MAX = 256
STATE_MAX = 24
HASH_MAX = 71  # 'sha256:' and 64 hex digits
RISK_MAX = 8
CODE_MAX = 64
KEYID_MAX = 64
KEY_NAME_MAX = 80
EMPTY_LIST = text("'[]'::jsonb")
EMPTY_OBJECT = text("'{}'::jsonb")


class ChangeProposal(Base):
    """One change, from the ask to the Executor's last report."""

    __tablename__ = "change_proposals"

    id = Column(PGUUID(as_uuid=True), primary_key=True, default=uuid4)
    workspace_id = Column(PGUUID(as_uuid=True), ForeignKey("workspaces.id", ondelete="CASCADE"), nullable=False)
    # A deleted ticket leaves the record of what was changed.
    task_id = Column(Integer, ForeignKey("board_tasks.id", ondelete="SET NULL"), nullable=True)
    executor_id = Column(String(EXECUTOR_ID_MAX), nullable=False)
    state = Column(String(STATE_MAX), nullable=False)
    asked = Column(JSONB, nullable=False)
    asked_by_user = Column(Integer, ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    asked_by_agent = Column(Integer, nullable=True)
    document = Column(Text, nullable=True)
    document_hash = Column(String(HASH_MAX), nullable=True)
    risk = Column(String(RISK_MAX), nullable=True)
    approval_grant_id = Column(Integer, ForeignKey("approval_grants.id", ondelete="SET NULL"), nullable=True)
    # The approval that was signed: its exact text, who signed it, and until when it counts (Unix seconds).
    payload = Column(Text, nullable=True)
    signatures = Column(JSONB, nullable=False, default=list, server_default=EMPTY_LIST)
    approval_ends_at = Column(BigInteger, nullable=True)
    # When the Executor was first given the signed approval. From then on core cannot say that nothing was applied.
    collected_at = Column(DateTime(timezone=True), nullable=True)
    outcome_code = Column(String(CODE_MAX), nullable=True)
    outcome_detail = Column(Text, nullable=True)
    history = Column(JSONB, nullable=False, default=list, server_default=EMPTY_LIST)
    created_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
    updated_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now())

    __table_args__ = (
        Index("ix_change_proposals_task", "workspace_id", "task_id"),
        Index("ix_change_proposals_work", "workspace_id", "executor_id", "state"),
        Index("ix_change_proposals_grant", "approval_grant_id"),
    )


class ApproverKey(Base):
    """The public half of a passkey a person approves changes with, in one workspace."""

    __tablename__ = "approver_keys"

    id = Column(PGUUID(as_uuid=True), primary_key=True, default=uuid4)
    workspace_id = Column(PGUUID(as_uuid=True), ForeignKey("workspaces.id", ondelete="CASCADE"), nullable=False)
    user_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False)
    keyid = Column(String(KEYID_MAX), nullable=False)
    credential_id = Column(Text, nullable=False)
    public_key = Column(Text, nullable=False)
    name = Column(String(KEY_NAME_MAX), nullable=False)
    synced = Column(Boolean, nullable=False, default=False, server_default=false())
    created_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
    last_used_at = Column(DateTime(timezone=True), nullable=True)
    removed_at = Column(DateTime(timezone=True), nullable=True)

    __table_args__ = (
        UniqueConstraint("workspace_id", "keyid", name="uq_approver_keys_workspace_keyid"),
        Index("ix_approver_keys_person", "workspace_id", "user_id"),
    )


class ChangeExecutor(Base):
    """An Executor this workspace has, and what it last said about itself."""

    __tablename__ = "change_executors"

    workspace_id = Column(PGUUID(as_uuid=True), ForeignKey("workspaces.id", ondelete="CASCADE"), primary_key=True)
    executor_id = Column(String(EXECUTOR_ID_MAX), primary_key=True)
    # The key it last called with: an Executor whose key was revoked, or whose module is off, takes no work.
    api_key_id = Column(PGUUID(as_uuid=True), ForeignKey("sdk_api_keys.id", ondelete="SET NULL"), nullable=True)
    hello = Column(JSONB, nullable=False, default=dict, server_default=EMPTY_OBJECT)
    hello_digest = Column(String(HASH_MAX), nullable=True)
    last_seen_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
    created_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
