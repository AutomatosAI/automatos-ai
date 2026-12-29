"""PRD-325 Wave 3: Governed Compound Learning persistence model.

Stores typed learning proposals extracted from merged PR reviews, resolved incidents,
and PRD-317 harness prompt notes, together with Stage B1/B2 gate decisions, optional
supersession ``ApprovalGrant`` links, patch metadata, and opt-in ``academy_drill@1``
sidecar payloads.
"""

from __future__ import annotations

from uuid import uuid4

from sqlalchemy import (
    CheckConstraint,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    Uuid,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.sql import func

from core.database.base import Base

COMPOUND_KIND_INVARIANT = "invariant"
COMPOUND_KIND_PITFALL = "pitfall"
COMPOUND_KIND_TEST_CASE = "test_case"
COMPOUND_KIND_SPEC_DELTA = "spec_delta"
PDLC_COMPOUND_KINDS = (
    COMPOUND_KIND_INVARIANT,
    COMPOUND_KIND_PITFALL,
    COMPOUND_KIND_TEST_CASE,
    COMPOUND_KIND_SPEC_DELTA,
)

COMPOUND_STATUS_PENDING = "pending"
COMPOUND_STATUS_PATCH_PROPOSED = "patch_proposed"
COMPOUND_STATUS_MERGED = "merged"
COMPOUND_STATUS_APPLIED_TO_MEMORY = "applied_to_memory"
COMPOUND_STATUS_REJECTED = "rejected"
COMPOUND_STATUS_SUPERSEDED = "superseded"
PDLC_COMPOUND_STATUSES = (
    COMPOUND_STATUS_PENDING,
    COMPOUND_STATUS_PATCH_PROPOSED,
    COMPOUND_STATUS_MERGED,
    COMPOUND_STATUS_APPLIED_TO_MEMORY,
    COMPOUND_STATUS_REJECTED,
    COMPOUND_STATUS_SUPERSEDED,
)
ACTIVE_INJECTION_STATUSES = (COMPOUND_STATUS_MERGED, COMPOUND_STATUS_APPLIED_TO_MEMORY)

_KINDS_SQL = ", ".join(f"'{k}'" for k in PDLC_COMPOUND_KINDS)
_STATUSES_SQL = ", ".join(f"'{s}'" for s in PDLC_COMPOUND_STATUSES)


class PdlcCompoundLearning(Base):
    """One workspace-scoped Compound Learning proposal and its governance lifecycle."""

    __tablename__ = "pdlc_compound_learnings"
    __table_args__ = (
        CheckConstraint(f"kind IN ({_KINDS_SQL})", name="ck_pdlc_compound_learnings_kind"),
        CheckConstraint(f"status IN ({_STATUSES_SQL})", name="ck_pdlc_compound_learnings_status"),
        Index(
            "uq_pdlc_compound_workspace_fp",
            "workspace_id",
            "fingerprint",
            unique=True,
            postgresql_where=text("status NOT IN ('rejected', 'superseded')"),
            sqlite_where=text("status NOT IN ('rejected', 'superseded')"),
        ),
        Index("ix_pdlc_compound_ws_status", "workspace_id", "status"),
        {"extend_existing": True},
    )

    id = Column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    workspace_id = Column(
        Uuid(as_uuid=True),
        ForeignKey("workspaces.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    app_id = Column(
        Uuid(as_uuid=True),
        ForeignKey("pdlc_apps.id", ondelete="SET NULL"),
        nullable=True,
    )
    source_run_id = Column(Uuid(as_uuid=True), nullable=True)
    fingerprint = Column(String(64), nullable=False, index=True)
    kind = Column(String(32), nullable=False)
    title = Column(String(240), nullable=False)
    statement = Column(Text, nullable=False)
    target_artifact = Column(String(255), nullable=False)
    provenance = Column(JSONB, nullable=False, default=dict, server_default=text("'{}'::jsonb"))
    evidence_summary = Column(Text, nullable=False)
    test_evidence_path = Column(String(512), nullable=True)
    confidence = Column(Float, nullable=False)
    severity = Column(String(16), nullable=False)
    stage_b1_decision = Column(String(32), nullable=False)
    stage_b2_nli = Column(JSONB, nullable=True)
    decision = Column(String(32), nullable=False)
    reason_code = Column(String(64), nullable=False)
    explanation = Column(Text, nullable=False)
    conflicting_rule_ids = Column(JSONB, nullable=False, default=list, server_default=text("'[]'::jsonb"))
    duplicate_of_rule_id = Column(String(128), nullable=True)
    stale_paths = Column(JSONB, nullable=False, default=list, server_default=text("'[]'::jsonb"))
    supersede_approval_grant_id = Column(
        Integer,
        ForeignKey("approval_grants.id", ondelete="SET NULL"),
        nullable=True,
    )
    status = Column(
        String(32),
        nullable=False,
        default=COMPOUND_STATUS_PENDING,
        server_default=COMPOUND_STATUS_PENDING,
    )
    proposed_pr_url = Column(String(512), nullable=True)
    patch_diff_sha256 = Column(String(64), nullable=True)
    academy_drill = Column(JSONB, nullable=True)
    created_by_user_id = Column(Integer, nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
    updated_at = Column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
        onupdate=func.now(),
    )

    def to_dict(self) -> dict:
        return {
            "id": str(self.id),
            "workspace_id": str(self.workspace_id) if self.workspace_id else None,
            "app_id": str(self.app_id) if self.app_id else None,
            "source_run_id": str(self.source_run_id) if self.source_run_id else None,
            "fingerprint": self.fingerprint,
            "kind": self.kind,
            "title": self.title,
            "statement": self.statement,
            "target_artifact": self.target_artifact,
            "provenance": dict(self.provenance or {}),
            "evidence_summary": self.evidence_summary,
            "test_evidence_path": self.test_evidence_path,
            "confidence": float(self.confidence) if self.confidence is not None else 0.0,
            "severity": self.severity,
            "stage_b1_decision": self.stage_b1_decision,
            "stage_b2_nli": dict(self.stage_b2_nli) if isinstance(self.stage_b2_nli, dict) else None,
            "decision": self.decision,
            "reason_code": self.reason_code,
            "explanation": self.explanation,
            "conflicting_rule_ids": list(self.conflicting_rule_ids or []),
            "duplicate_of_rule_id": self.duplicate_of_rule_id,
            "stale_paths": list(self.stale_paths or []),
            "supersede_approval_grant_id": self.supersede_approval_grant_id,
            "status": self.status,
            "proposed_pr_url": self.proposed_pr_url,
            "patch_diff_sha256": self.patch_diff_sha256,
            "academy_drill": dict(self.academy_drill) if isinstance(self.academy_drill, dict) else None,
            "has_academy_drill": self.academy_drill is not None,
            "created_by_user_id": self.created_by_user_id,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
        }


__all__ = [
    "ACTIVE_INJECTION_STATUSES",
    "COMPOUND_KIND_INVARIANT",
    "COMPOUND_KIND_PITFALL",
    "COMPOUND_KIND_SPEC_DELTA",
    "COMPOUND_KIND_TEST_CASE",
    "COMPOUND_STATUS_APPLIED_TO_MEMORY",
    "COMPOUND_STATUS_MERGED",
    "COMPOUND_STATUS_PATCH_PROPOSED",
    "COMPOUND_STATUS_PENDING",
    "COMPOUND_STATUS_REJECTED",
    "COMPOUND_STATUS_SUPERSEDED",
    "PDLC_COMPOUND_KINDS",
    "PDLC_COMPOUND_STATUSES",
    "PdlcCompoundLearning",
]
