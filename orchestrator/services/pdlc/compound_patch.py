"""PRD-325 Wave 3 — Stage C: Governed Patch Proposals & Tier 5 Context Injection.

Never writes silently to disk or pushes to protected branches. Emits deterministic,
in-memory unified diffs (``<= 64 KiB``) targeting strictly allowlisted paths, enforces
``ApprovalGrant(subject_type=SUBJECT_COMPOUND_LEARNING)`` + ``independent_approval_lock``
for ``SUPERSEDE_REQUIRED`` rows, and exposes ``load_approved_compound_learnings`` for
Context Packet Tier 5 injection (strictly ``merged`` / ``applied_to_memory`` only).
"""

from __future__ import annotations

import difflib
import hashlib
import re
from datetime import datetime
from typing import List, Optional, Tuple
from uuid import UUID

from sqlalchemy import or_
from sqlalchemy.orm import Session

from core import editions
from core.models.approval_grants import ApprovalGrant, SUBJECT_COMPOUND_LEARNING
from core.models.pdlc_compound import (
    ACTIVE_INJECTION_STATUSES,
    COMPOUND_STATUS_MERGED,
    COMPOUND_STATUS_PATCH_PROPOSED,
    COMPOUND_STATUS_SUPERSEDED,
    PdlcCompoundLearning,
)
from core.services.approval_grants import DEFAULT_TTL_SECONDS, create_grant, grant_grant, is_authorising
from services.pdlc.compound_nli import DECISION_SUPERSEDE_REQUIRED
from services.pdlc.context_packet import CompoundLearningRef

MAX_PATCH_DIFF_BYTES = 64 * 1024
_REPO_STD_TARGETS = frozenset({"AGENTS.md", "CLAUDE.md"})
_WORKSPACE_MEM_RE = re.compile(r"^workspace_memory/[a-z0-9][a-z0-9._-]{0,80}\.md$")
_CAP_SPEC_RE = re.compile(r"^docs/specs/capabilities/[a-z0-9][a-z0-9._-]{0,80}\.md$")


class CompoundPatchError(ValueError):
    """Raised when a patch proposal violates allowlist, diff size, or target rules."""


class SupersedeAuthorizationError(ValueError):
    """Raised when a ``SUPERSEDE_REQUIRED`` learning lacks a valid authorizing ``ApprovalGrant``."""


class SupersedeForbiddenError(PermissionError):
    """Raised when ``independent_approval_lock`` blocks self-approval of a supersession."""


def is_workspace_memory_target(target_artifact: str) -> bool:
    return bool(_WORKSPACE_MEM_RE.fullmatch(str(target_artifact or "").strip()))


def validate_target_artifact(
    target_artifact: str,
    *,
    allow_capability_specs: bool = False,
    source_type: Optional[str] = None,
) -> str:
    """Validate that ``target_artifact`` is strictly allowlisted for Compound Learning patches."""
    cleaned = str(target_artifact or "").strip().replace("\\", "/")
    if not cleaned or cleaned.startswith("/") or ".." in cleaned.split("/"):
        raise CompoundPatchError(f"Unsafe target artifact path '{target_artifact}'.")
    if source_type == "prompt_version" and not _WORKSPACE_MEM_RE.fullmatch(cleaned):
        raise CompoundPatchError("PRD-317 prompt_version notes may only target workspace_memory/<slug>.md.")
    if cleaned in _REPO_STD_TARGETS or _WORKSPACE_MEM_RE.fullmatch(cleaned):
        return cleaned
    if _CAP_SPEC_RE.fullmatch(cleaned):
        if allow_capability_specs:
            return cleaned
        raise CompoundPatchError("Capability spec target requires allow_capability_specs=True.")
    raise CompoundPatchError(f"Target artifact '{cleaned}' is not allowlisted.")


def _format_rule_entry(learning: PdlcCompoundLearning, dco_signoff: Optional[str] = None) -> str:
    prov = learning.provenance if isinstance(learning.provenance, dict) else {}
    commit = str(prov.get("commit_sha") or "")[:12]
    src = str(prov.get("source_ref") or "unknown")
    bullet = f"- [{learning.kind}/{learning.severity}] {learning.title}: {learning.statement} (ref: {src}@{commit}, id: {learning.id})"
    if dco_signoff and dco_signoff.strip():
        return f"{bullet}\n  Signed-off-by: {dco_signoff.strip()}\n"
    return f"{bullet}\n"


def _format_unified_diff(target: str, before: str, after: str) -> str:
    raw_lines = list(
        difflib.unified_diff(
            before.splitlines(keepends=True),
            after.splitlines(keepends=True),
            fromfile=f"a/{target}",
            tofile=f"b/{target}",
        )
    )
    fixed: List[str] = []
    for line in raw_lines:
        fixed.append(line if line.endswith("\n") else line + "\n\\ No newline at end of file\n")
    return "".join(fixed)


def build_compound_patch_diff(
    learning: PdlcCompoundLearning,
    *,
    existing_content: str = "",
    allow_capability_specs: bool = False,
    dco_signoff: Optional[str] = None,
) -> Tuple[str, str]:
    """Build an in-memory unified diff (``<= 64 KiB``) and its SHA-256 digest. Zero disk writes."""
    prov = learning.provenance if isinstance(learning.provenance, dict) else {}
    target = validate_target_artifact(
        str(learning.target_artifact or ""),
        allow_capability_specs=allow_capability_specs,
        source_type=str(prov.get("source_type") or ""),
    )
    before = existing_content or ""
    sep = "" if (not before or before.endswith("\n")) else "\n"
    entry = _format_rule_entry(learning, dco_signoff=dco_signoff)
    after = f"{before}{sep}{entry}"
    diff_text = _format_unified_diff(target, before, after)
    if len(diff_text.encode("utf-8")) > MAX_PATCH_DIFF_BYTES:
        raise CompoundPatchError(f"Generated patch diff exceeds {MAX_PATCH_DIFF_BYTES} bytes cap.")
    digest = hashlib.sha256(diff_text.encode("utf-8")).hexdigest()
    return diff_text, digest


def build_compound_target_content(
    learning: PdlcCompoundLearning,
    *,
    existing_content: str = "",
    dco_signoff: Optional[str] = None,
) -> str:
    """Return the updated file content obtained by appending ``learning`` to ``existing_content``."""
    before = existing_content or ""
    sep = "" if (not before or before.endswith("\n")) else "\n"
    return f"{before}{sep}{_format_rule_entry(learning, dco_signoff=dco_signoff)}"


def _parse_actor_user_id(actor_ref: Optional[str]) -> Optional[int]:
    raw = str(actor_ref or "").strip()
    if raw.startswith("user:"):
        raw = raw[5:]
    return int(raw) if raw.isdigit() else None


def _independent_lock_active() -> bool:
    return editions.current().independent_approval_lock != editions.LOCK_OFF


def approve_supersede_grant(
    db: Session,
    workspace_id: UUID,
    learning: PdlcCompoundLearning,
    *,
    approver_user_id: int,
    reason: str = "",
    ttl_seconds: int = DEFAULT_TTL_SECONDS,
    now: Optional[datetime] = None,
) -> ApprovalGrant:
    """Create and grant a workspace-scoped ``SUBJECT_COMPOUND_LEARNING`` ``ApprovalGrant``."""
    if learning.decision != DECISION_SUPERSEDE_REQUIRED:
        raise SupersedeAuthorizationError("Only SUPERSEDE_REQUIRED learnings need supersede approval.")
    if _independent_lock_active() and learning.created_by_user_id is not None and int(approver_user_id) == int(learning.created_by_user_id):
        raise SupersedeForbiddenError(
            "Independent approval lock forbids the learning creator from approving their own supersession."
        )
    conflict_ids = [str(cid) for cid in (learning.conflicting_rule_ids or []) if str(cid).strip()]
    grant = create_grant(
        db,
        workspace_id,
        subject_type=SUBJECT_COMPOUND_LEARNING,
        subject_id=str(learning.id),
        risk_tier="sensitive",
        reason=reason.strip() or f"Approve superseding rule(s): {', '.join(conflict_ids)}",
        ttl_seconds=ttl_seconds,
        now=now,
        details={
            "learning_id": str(learning.id),
            "fingerprint": learning.fingerprint,
            "conflicting_rule_ids": conflict_ids,
            "target_artifact": learning.target_artifact,
        },
    )
    grant_grant(grant, granted_by=f"user:{approver_user_id}", now=now)
    learning.supersede_approval_grant_id = grant.id
    return grant


def check_supersede_authorization(
    db: Session,
    workspace_id: UUID,
    learning: PdlcCompoundLearning,
    *,
    now: Optional[datetime] = None,
) -> Optional[ApprovalGrant]:
    """Verify a live, non-expired, workspace-scoped ``ApprovalGrant`` covers ``SUPERSEDE_REQUIRED``."""
    if learning.decision != DECISION_SUPERSEDE_REQUIRED:
        return None
    if not learning.supersede_approval_grant_id:
        raise SupersedeAuthorizationError("SUPERSEDE_REQUIRED learning lacks an authorizing ApprovalGrant.")
    grant = (
        db.query(ApprovalGrant)
        .filter(
            ApprovalGrant.id == learning.supersede_approval_grant_id,
            ApprovalGrant.workspace_id == workspace_id,
            ApprovalGrant.subject_type == SUBJECT_COMPOUND_LEARNING,
            ApprovalGrant.subject_id == str(learning.id),
        )
        .first()
    )
    if grant is None or not is_authorising(grant, now=now):
        raise SupersedeAuthorizationError("Supersede ApprovalGrant is missing, revoked, denied, or expired.")
    details = grant.details if isinstance(grant.details, dict) else {}
    approved_ids = {str(x) for x in (details.get("conflicting_rule_ids") or [])}
    required_ids = {str(x) for x in (learning.conflicting_rule_ids or []) if str(x).strip()}
    if not required_ids.issubset(approved_ids):
        missing = sorted(required_ids - approved_ids)
        raise SupersedeAuthorizationError(f"Supersede ApprovalGrant does not cover conflicting rule(s): {', '.join(missing)}.")
    if str(details.get("target_artifact") or "").strip() != str(learning.target_artifact or "").strip():
        raise SupersedeAuthorizationError("Supersede ApprovalGrant target_artifact does not match learning target_artifact.")
    approver_id = _parse_actor_user_id(grant.granted_by)
    if _independent_lock_active():
        if approver_id is None:
            raise SupersedeForbiddenError("Missing or unparseable approver identity on supersede grant.")
        if learning.created_by_user_id is not None and approver_id == int(learning.created_by_user_id):
            raise SupersedeForbiddenError("Independent approval lock forbids self-approved supersession.")
    return grant


def mark_superseded_learnings(db: Session, workspace_id: UUID, learning: PdlcCompoundLearning) -> List[str]:
    """Mark conflicting ``learning:<uuid>`` rows in ``workspace_id`` as ``superseded``."""
    old_ids: List[UUID] = []
    for raw in learning.conflicting_rule_ids or []:
        text = str(raw or "").strip()
        if not text.startswith("learning:"):
            continue
        try:
            old_ids.append(UUID(text.split(":", 1)[1]))
        except (ValueError, TypeError):
            continue
    if not old_ids:
        return []
    rows = (
        db.query(PdlcCompoundLearning)
        .filter(
            PdlcCompoundLearning.workspace_id == workspace_id,
            PdlcCompoundLearning.id.in_(old_ids),
            PdlcCompoundLearning.id != learning.id,
        )
        .all()
    )
    superseded: List[str] = []
    for old in rows:
        old.status = COMPOUND_STATUS_SUPERSEDED
        superseded.append(str(old.id))
    return superseded


def reconcile_learning_pr_merge(
    db: Session,
    workspace_id: UUID,
    learning: PdlcCompoundLearning,
    *,
    is_merged: bool,
) -> List[str]:
    """Transition ``patch_proposed -> merged`` once GitHub confirms merge, superseding old rules."""
    if not is_merged or learning.status != COMPOUND_STATUS_PATCH_PROPOSED:
        return []
    learning.status = COMPOUND_STATUS_MERGED
    if learning.decision == DECISION_SUPERSEDE_REQUIRED:
        return mark_superseded_learnings(db, workspace_id, learning)
    return []


def proposed_branch_name(learning: PdlcCompoundLearning) -> str:
    return f"chore/compound-learning-{str(learning.id).replace('-', '')[:8]}"


def load_approved_compound_learnings(
    db: Session,
    workspace_id: UUID,
    app_id: Optional[UUID] = None,
) -> List[CompoundLearningRef]:
    """Load strictly human-approved Compound Learnings for Context Packet Tier 5 injection.

    ONLY returns rows with ``status IN ('merged', 'applied_to_memory')`` scoped to
    ``workspace_id``. Never injects ``pending``, ``patch_proposed``, ``rejected``, or ``superseded``.
    """
    query = db.query(PdlcCompoundLearning).filter(
        PdlcCompoundLearning.workspace_id == workspace_id,
        PdlcCompoundLearning.status.in_(ACTIVE_INJECTION_STATUSES),
    )
    if app_id is not None:
        query = query.filter(
            or_(PdlcCompoundLearning.app_id == app_id, PdlcCompoundLearning.app_id.is_(None))
        )
    rows = query.order_by(PdlcCompoundLearning.confidence.desc(), PdlcCompoundLearning.created_at.desc()).all()
    refs: List[CompoundLearningRef] = []
    for row in rows:
        prov = row.provenance if isinstance(row.provenance, dict) else {}
        paths = tuple(str(p) for p in (prov.get("touched_paths") or ()) if str(p).strip())
        globs = paths or (str(row.target_artifact),)
        refs.append(
            CompoundLearningRef(
                learning_id=str(row.id),
                path_globs=globs,
                tags=(str(row.kind), str(row.severity)),
                text=str(row.statement or ""),
                score=float(row.confidence or 0.5),
            )
        )
    return refs


__all__ = [
    "MAX_PATCH_DIFF_BYTES",
    "CompoundPatchError",
    "SupersedeAuthorizationError",
    "SupersedeForbiddenError",
    "approve_supersede_grant",
    "build_compound_patch_diff",
    "build_compound_target_content",
    "check_supersede_authorization",
    "is_workspace_memory_target",
    "load_approved_compound_learnings",
    "mark_superseded_learnings",
    "proposed_branch_name",
    "reconcile_learning_pr_merge",
    "validate_target_artifact",
]
