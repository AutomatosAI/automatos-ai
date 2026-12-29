"""PRD-325 Wave 2: Governed ``pdlc.run-pr-review`` check, SEC-08 persistence, and audit emitter.

Links or triggers a ``PRD-323`` review run against ``final-head.commit`` before
``merge-policy`` evaluates ``auto_eligible``. Polls via ``NotYet`` while a started
or existing review run finishes, and gracefully skips ONLY when review automation
is not configured/runnable in the workspace.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Dict, Mapping, Optional
from uuid import UUID

from sqlalchemy import or_
from sqlalchemy.orm import Session

from core.database.database import SessionLocal
from core.models.workflow_definitions import OPEN_STATES, WorkflowDefinition, WorkflowRun
from core.workspaces.audit import AuditLog, AuditService
from core.workspaces.audit_actor import ACTOR_SYSTEM
from services.pdlc.review_attestation import ATTESTATION_ACTION, ATTESTATION_RESOURCE_TYPE
from services.workflow_engine.checks.base import Answer, Call, NotYet

logger = logging.getLogger(__name__)

SCORECARD_EVALUATED_ACTION = "pdlc.scorecard.evaluated"


def _escape_like(value: str) -> str:
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _find_existing_attestation(
    db: Session, workspace_id: UUID, repo: str, pull: int, head_sha: str,
) -> Optional[Dict[str, Any]]:
    esc_repo = _escape_like(repo)
    sha_prefix = head_sha.lower()[:12]
    gh_id = f"github:{esc_repo}#{pull}@{sha_prefix}"
    gl_id = f"gitlab:{esc_repo}#{pull}@{sha_prefix}"
    row = (
        db.query(AuditLog)
        .filter(
            AuditLog.workspace_id == workspace_id,
            AuditLog.action == ATTESTATION_ACTION,
            AuditLog.resource_type == ATTESTATION_RESOURCE_TYPE,
            or_(
                AuditLog.resource_id == f"github:{repo}#{pull}@{sha_prefix}",
                AuditLog.resource_id == f"gitlab:{repo}#{pull}@{sha_prefix}",
                AuditLog.resource_id.like(f"{gh_id}%", escape="\\"),
                AuditLog.resource_id.like(f"{gl_id}%", escape="\\"),
            ),
        )
        .order_by(AuditLog.created_at.desc(), AuditLog.id.desc())
        .first()
    )
    if row is None:
        return None
    details = row.details if isinstance(row.details, Mapping) else {}
    verdict = details.get("verdict") if isinstance(details.get("verdict"), Mapping) else {}
    return {
        "review_run_id": str(details.get("run_id") or ""),
        "attestation_event_id": str(row.event_id) if row.event_id else "",
        "head_sha": head_sha.lower(),
        "blocking": bool(verdict.get("blocking")),
        "skipped": False,
    }


def _find_matching_review_run(
    db: Session, workspace_id: UUID, repo: str, pull: int, head_sha: str,
) -> Optional[WorkflowRun]:
    from services.pdlc.pr_review_runner import REVIEW_PR_WORKFLOW_NAME

    rows = (
        db.query(WorkflowRun)
        .join(WorkflowDefinition, WorkflowRun.definition_id == WorkflowDefinition.id)
        .filter(
            WorkflowRun.workspace_id == workspace_id,
            WorkflowDefinition.name == REVIEW_PR_WORKFLOW_NAME,
        )
        .order_by(WorkflowRun.started_at.desc(), WorkflowRun.id.desc())
        .limit(20)
        .all()
    )
    for row in rows:
        facts = row.facts if isinstance(row.facts, Mapping) else {}
        if (
            str(facts.get("repo") or "").lower() == repo.lower()
            and str(facts.get("pull") or "") == str(pull)
            and str(facts.get("commit") or "").lower() == head_sha.lower()
        ):
            return row
    return None


def _skipped_answer(clean_sha: str) -> Answer:
    return {
        "review_run_id": "",
        "attestation_event_id": "",
        "head_sha": clean_sha,
        "blocking": False,
        "skipped": True,
    }


def _try_start_review(
    db: Session, workspace_id: UUID, parent_run_id: UUID, repo: str, pull: int, head_sha: str,
) -> Optional[WorkflowRun]:
    from services.pdlc.pr_review_runner import start_pr_review
    from services.pdlc.prove_pr import ProvePrError
    from services.workflow_engine.origin import KeptElsewhere
    from services.workflow_engine.start import CannotStart

    parent = (
        db.query(WorkflowRun)
        .filter(WorkflowRun.id == parent_run_id, WorkflowRun.workspace_id == workspace_id)
        .first()
    )
    if parent is None or parent.started_by is None:
        return None
    facts = parent.facts if isinstance(parent.facts, Mapping) else {}
    branch = str(facts.get("base") or "main").strip() or "main"
    try:
        review_run = start_pr_review(
            db,
            workspace_id,
            repo=repo,
            pull=pull,
            commit=head_sha,
            branch=branch,
            started_by=int(parent.started_by),
            created_by=f"workflow_run:{parent_run_id}",
        )
        db.commit()
        return review_run
    except (CannotStart, KeptElsewhere, ProvePrError, LookupError, ValueError) as exc:
        db.rollback()
        logger.info("Final-head PR review skipped for %s#%s: %s", repo, pull, type(exc).__name__)
        return None


def _run_pr_review_sync(
    workspace_id: UUID, run_id: UUID, repo: str, pull: int, head_sha: str,
) -> Answer:
    clean_sha = str(head_sha or "").strip().lower()
    if not repo or pull <= 0 or not clean_sha:
        return _skipped_answer(clean_sha)
    with SessionLocal() as db:
        attested = _find_existing_attestation(db, workspace_id, repo, pull, clean_sha)
        if attested is not None:
            return attested
        existing = _find_matching_review_run(db, workspace_id, repo, pull, clean_sha)
        if existing is not None:
            if existing.state in OPEN_STATES:
                raise NotYet(f"Final-head PR review run {existing.id} is still running.")
            return {
                "review_run_id": str(existing.id),
                "attestation_event_id": "",
                "head_sha": clean_sha,
                "blocking": False,
                "skipped": False,
            }
        started = _try_start_review(db, workspace_id, run_id, repo, pull, clean_sha)
        if started is not None:
            raise NotYet(f"Started final-head PR review run {started.id}.")
        return _skipped_answer(clean_sha)


async def do_run_pr_review(call: Call) -> Answer:
    """Link, start, or poll a ``PRD-323`` review attestation for ``final-head.commit``."""
    repo = str(call.inputs.get("repo") or "").strip()
    raw_pull = call.inputs.get("pull")
    try:
        pull = int(raw_pull) if raw_pull is not None and str(raw_pull).strip() else 0
    except (TypeError, ValueError):
        pull = 0
    head_sha = str(call.inputs.get("head_sha") or "").strip()
    return await asyncio.to_thread(_run_pr_review_sync, call.workspace_id, call.run_id, repo, pull, head_sha)


def persist_run_sec08(
    workspace_id: UUID,
    run_id: UUID,
    base_sha: Optional[str],
    test_integrity: Optional[Mapping[str, Any]],
) -> None:
    """Persist live ``SEC-08`` verdict and ``base_sha`` onto ``WorkflowRun.record``."""
    if not base_sha and not isinstance(test_integrity, Mapping):
        return
    try:
        with SessionLocal() as db:
            run = (
                db.query(WorkflowRun)
                .filter(WorkflowRun.id == run_id, WorkflowRun.workspace_id == workspace_id)
                .with_for_update()
                .first()
            )
            if run is None:
                return
            record = dict(run.record) if isinstance(run.record, Mapping) else {}
            if base_sha:
                record["base_sha"] = str(base_sha)
            if isinstance(test_integrity, Mapping):
                record["test_integrity"] = dict(test_integrity)
            run.record = record
            db.commit()
    except Exception as exc:  # noqa: BLE001 — preserve risk check result while surfacing warning
        logger.warning("Failed to persist SEC-08 verdict for run %s: %s", run_id, type(exc).__name__)


def emit_scorecard_evaluated_audit(
    db: Session,
    workspace_id: UUID,
    run: WorkflowRun,
    *,
    scorecard: Optional[Mapping[str, Any]] = None,
) -> Optional[str]:
    """Emit a signed ``PRD-313`` audit event when the scorecard is evaluated at merge-policy gate."""
    if scorecard is not None:
        payload = dict(scorecard)
    else:
        from services.pdlc.scorecard import build_verification_scorecard

        payload = build_verification_scorecard(db, workspace_id, run)
    row = AuditService(db).log(
        workspace_id=workspace_id,
        user_id=None,
        action=SCORECARD_EVALUATED_ACTION,
        resource_type="pdlc_change",
        resource_id=str(run.id),
        resource_name=str(payload.get("repo") or ""),
        details={
            "run_id": str(run.id),
            "head_sha": payload.get("head_sha"),
            "base_risk_tier": payload.get("base_risk_tier"),
            "final_risk_tier": payload.get("final_risk_tier"),
            "routing_decision": payload.get("routing_decision"),
            "is_verified_good": payload.get("is_verified_good"),
            "merge_blocked": payload.get("merge_blocked"),
            "test_integrity_verdict": (payload.get("test_integrity") or {}).get("verdict"),
            "telemetry_gaps": list(payload.get("telemetry_gaps") or ()),
        },
        actor_type=ACTOR_SYSTEM,
    )
    return str(row.event_id) if (row is not None and row.event_id is not None) else None


def emit_scorecard_for_run_best_effort(workspace_id: UUID, run_id: UUID) -> None:
    """Evaluate and audit-log scorecard for ``run_id`` inside ``do_merge_policy`` (never on GET)."""
    try:
        with SessionLocal() as db:
            run = (
                db.query(WorkflowRun)
                .filter(WorkflowRun.id == run_id, WorkflowRun.workspace_id == workspace_id)
                .first()
            )
            if run is None:
                return
            emit_scorecard_evaluated_audit(db, workspace_id, run)
            db.commit()
    except Exception as exc:  # noqa: BLE001 — never fail merge policy lookup if audit emit errors
        logger.warning("Scorecard audit emit skipped for run %s: %s", run_id, type(exc).__name__)


__all__ = [
    "SCORECARD_EVALUATED_ACTION",
    "do_run_pr_review",
    "emit_scorecard_evaluated_audit",
    "emit_scorecard_for_run_best_effort",
    "persist_run_sec08",
]
