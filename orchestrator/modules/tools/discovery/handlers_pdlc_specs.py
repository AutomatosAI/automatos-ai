"""PRD-325 Wave 1: Read-only Auto handlers for ``platform_get_living_spec`` and ``platform_preview_context_packet``."""
from __future__ import annotations

from typing import Any, Dict
from uuid import UUID

from sqlalchemy.orm import Session

from services.pdlc.base_ref_files import BaseRefError, InMemoryBaseRefProvider
from services.pdlc.context_packet import build_packet_from_provider, default_packet_budget
from services.pdlc.living_spec import (
    SpecParseError,
    load_living_spec_deliverable,
    project_change_proof_block,
    project_coding_agent_brief,
    project_pr_review_rubric,
    project_verifier_checklist,
    validate_traceability,
)

Params = Dict[str, Any]
Answer = Dict[str, Any]


async def get_living_spec(db: Session, workspace_id: UUID, params: Params) -> Answer:
    """Fetch and verify a workspace-scoped ``living_spec`` Deliverable (GDPR-safe, read-only)."""
    raw_id = str(params.get("deliverable_id") or "").strip()
    try:
        deliv_uuid = UUID(raw_id)
    except (ValueError, TypeError):
        return {"success": False, "error": "Provide a valid UUID for 'deliverable_id'."}
    try:
        loaded = await load_living_spec_deliverable(db, workspace_id, str(deliv_uuid), verify_digest=True)
    except SpecParseError as exc:
        return {"success": False, "error": str(exc)}
    if loaded is None:
        return {"success": False, "error": "Living spec not found in this workspace."}
    spec, row = loaded
    return {
        "success": True,
        "deliverable_id": str(deliv_uuid),
        "file_path": str(row.get("file_path") or ""),
        "spec": spec.to_dict(),
        "traceability": validate_traceability(spec).to_dict(),
        "projections": {
            "coding_agent_brief": project_coding_agent_brief(spec, include_own_words=False),
            "verifier_checklist": project_verifier_checklist(spec),
            "pr_review_rubric": project_pr_review_rubric(spec),
            "change_proof_block": project_change_proof_block(spec),
        },
    }


async def preview_context_packet(db: Session, workspace_id: UUID, params: Params) -> Answer:
    """Compile a read-only Progressive-Disclosure Context Packet preview from supplied base files."""
    _ = db, workspace_id
    base_ref = str(params.get("base_ref") or "main").strip() or "main"
    raw_files = params.get("files") or {}
    if not isinstance(raw_files, dict):
        return {"success": False, "error": "'files' must be an object mapping paths to text."}
    touched = params.get("touched_files") or []
    if not isinstance(touched, list):
        return {"success": False, "error": "'touched_files' must be a list of paths."}
    try:
        provider = InMemoryBaseRefProvider(
            {str(k): str(v) for k, v in raw_files.items()}, base_ref=base_ref,
        )
    except BaseRefError as exc:
        return {"success": False, "error": str(exc)}
    raw_budget = params.get("token_budget")
    if isinstance(raw_budget, bool) or raw_budget is None:
        budget = default_packet_budget()
    else:
        try:
            budget = max(100, min(int(raw_budget), 64_000))
        except (TypeError, ValueError):
            budget = default_packet_budget()
    pkt = build_packet_from_provider(
        task_id=str(params.get("task_id") or "preview"),
        base_ref_provider=provider,
        spec_text=str(params.get("spec_text") or ""),
        touched_files=[str(p) for p in touched],
        token_budget=budget,
    )
    return {
        "success": True,
        "manifest": pkt.manifest.to_dict(),
        "fenced_rendered": pkt.fenced_rendered,
        "external_untrusted_source": True,
    }


def _get_verification_scorecard_sync(db: Session, workspace_id: UUID, run_uuid: UUID) -> Answer:
    from core.models.workflow_definitions import WorkflowDefinition, WorkflowRun
    from services.pdlc.change_proof import PDLC_WORKFLOW_NAMES
    from services.pdlc.scorecard import build_verification_scorecard

    run = (
        db.query(WorkflowRun)
        .join(WorkflowDefinition, WorkflowRun.definition_id == WorkflowDefinition.id)
        .filter(
            WorkflowRun.id == run_uuid,
            WorkflowRun.workspace_id == workspace_id,
            WorkflowDefinition.name.in_(PDLC_WORKFLOW_NAMES),
        )
        .first()
    )
    if run is None:
        return {"success": False, "error": "Change proof run not found in this workspace."}
    return {"success": True, "scorecard": build_verification_scorecard(db, workspace_id, run)}


async def get_verification_scorecard(db: Session, workspace_id: UUID, params: Params) -> Answer:
    """Fetch the strictly read-only ``VerificationScorecard`` for a workspace PDLC run."""
    from starlette.concurrency import run_in_threadpool

    raw_id = str(params.get("run_id") or "").strip()
    try:
        run_uuid = UUID(raw_id)
    except (ValueError, TypeError):
        return {"success": False, "error": "Provide a valid UUID for 'run_id'."}
    return await run_in_threadpool(_get_verification_scorecard_sync, db, workspace_id, run_uuid)


PDLC_SPEC_HANDLERS = {
    "platform_get_living_spec": get_living_spec,
    "platform_preview_context_packet": preview_context_packet,
    "platform_get_verification_scorecard": get_verification_scorecard,
}

__all__ = [
    "PDLC_SPEC_HANDLERS",
    "get_living_spec",
    "get_verification_scorecard",
    "preview_context_packet",
]
