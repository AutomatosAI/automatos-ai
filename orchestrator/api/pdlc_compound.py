"""PRD-325 Wave 3: REST API routes for Governed Compound Learning.

All routes are strictly workspace-scoped via ``ctx.workspace_id``:
  - ``GET  /api/v1/pdlc/compound``                                (VIEWER, read-only)
  - ``GET  /api/v1/pdlc/compound/{learning_id}``                  (VIEWER, read-only)
  - ``GET  /api/v1/pdlc/compound/{learning_id}/drill``            (VIEWER, read-only, 404 if absent)
  - ``POST /api/v1/pdlc/compound/extract``                        (EDITOR_CREATE, HUMAN)
  - ``POST /api/v1/pdlc/compound/{learning_id}/approve-supersede`` (EDITOR_CREATE, HUMAN)
  - ``POST /api/v1/pdlc/compound/{learning_id}/propose-pr``       (EDITOR_CREATE, HUMAN)
  - ``POST /api/v1/pdlc/compound/{learning_id}/reject``           (EDITOR_CREATE, HUMAN)
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Union
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.orm import Session

from core.auth.a_person import require_a_person, the_person
from core.auth.dependencies import RequestContext
from core.auth.hybrid import get_request_context_hybrid
from core.auth.workspace_permission import require_workspace_permission
from core.database.database import get_db
from core.models.pdlc_apps import PdlcApp
from core.models.pdlc_compound import (
    COMPOUND_STATUS_APPLIED_TO_MEMORY,
    COMPOUND_STATUS_MERGED,
    COMPOUND_STATUS_PATCH_PROPOSED,
    COMPOUND_STATUS_PENDING,
    COMPOUND_STATUS_REJECTED,
    COMPOUND_STATUS_SUPERSEDED,
    PDLC_COMPOUND_KINDS,
    PdlcCompoundLearning,
)
from core.workspaces.audit import AuditService
from services.git_proxy.grants import GitGrantError, validate_repo_slug
from services.pdlc.app_yaml import AppYamlError, parse_app_yaml
from services.pdlc.base_ref_files import BaseRefError, InMemoryBaseRefProvider, fetch_github_base_files
from services.pdlc.compound_extract import LearningProposal, Provenance, build_academy_drill, sanitize_statement
from services.pdlc.compound_gate import (
    DECISION_HOLD_FOR_HUMAN,
    DECISION_REJECT,
    CorpusRuleRef,
    evaluate_learning_proposal,
    load_corpus_rules,
)
from services.pdlc.compound_nli import WorkspaceLlmNliEvaluator
from services.pdlc.compound_patch import (
    CompoundPatchError,
    SupersedeAuthorizationError,
    SupersedeForbiddenError,
    approve_supersede_grant,
    build_compound_patch_diff,
    check_supersede_authorization,
    is_workspace_memory_target,
    proposed_branch_name,
    validate_target_artifact,
)
from services.pdlc.compound_server_extract import run_server_side_extraction

router = APIRouter(prefix="/api/v1/pdlc/compound", tags=["pdlc-compound"])

VIEWER = Depends(require_workspace_permission("playbooks:read"))
EDITOR_CREATE = Depends(require_workspace_permission("playbooks:create"))
HUMAN = Depends(require_a_person)
_BLOCKED_PATCH_STATUSES = frozenset({
    COMPOUND_STATUS_REJECTED,
    COMPOUND_STATUS_SUPERSEDED,
    COMPOUND_STATUS_MERGED,
})


class ExtractProposalInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: str = Field(..., max_length=32)
    title: str = Field(..., min_length=1, max_length=240)
    statement: str = Field(..., min_length=1, max_length=4000)
    target_artifact: str = Field(default="AGENTS.md", max_length=255)
    source_type: str = Field(default="manual", max_length=40)
    source_ref: str = Field(default="", max_length=255)
    commit_sha: str = Field(default="", max_length=64)
    touched_paths: List[str] = Field(default_factory=list, max_length=50)
    actor: str = Field(default="human", max_length=120)
    evidence_summary: str = Field(default="", max_length=2000)
    test_evidence_path: Optional[str] = Field(default=None, max_length=512)
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)
    severity: str = Field(default="major", max_length=16)
    source_run_id: Optional[UUID] = None


class ExtractLearningsRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    app_id: Optional[UUID] = None
    run_id: Optional[UUID] = None
    source_type: Optional[str] = Field(default=None, max_length=40)
    base_ref: str = Field(default="main", max_length=120)
    files: Dict[str, str] = Field(default_factory=dict)
    proposals: List[ExtractProposalInput] = Field(default_factory=list, max_length=50)
    allow_capability_specs: bool = False
    require_nli: bool = False
    emit_academy_drills: bool = False


class ApproveSupersedeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reason: str = Field(default="", max_length=500)
    ttl_seconds: Optional[int] = Field(default=None, ge=60, le=7 * 24 * 3600)


class ProposePrRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    target_artifact: Optional[str] = Field(default=None, max_length=255)
    base_branch: Optional[str] = Field(default=None, max_length=120)
    open_draft_pr: bool = False
    apply_to_memory: bool = False
    existing_content: str = Field(default="", max_length=256_000)
    allow_capability_specs: bool = False
    dco_signoff: Union[bool, str, None] = True
    repository: Optional[str] = Field(default=None, max_length=200)


class RejectLearningRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reason: str = Field(default="", max_length=500)


def _get_learning_or_404(db: Session, workspace_id: UUID, learning_id: UUID) -> PdlcCompoundLearning:
    row = (
        db.query(PdlcCompoundLearning)
        .filter(PdlcCompoundLearning.id == learning_id, PdlcCompoundLearning.workspace_id == workspace_id)
        .first()
    )
    if row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Compound learning not found in this workspace.")
    return row


def _resolve_app(db: Session, workspace_id: UUID, app_id: Optional[UUID]) -> Optional[PdlcApp]:
    if app_id is None:
        return None
    app = db.query(PdlcApp).filter(PdlcApp.id == app_id, PdlcApp.workspace_id == workspace_id).first()
    if app is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="PDLC app not found in this workspace.")
    return app


def _effective_extract_policy(body: ExtractLearningsRequest, provider: InMemoryBaseRefProvider) -> tuple[bool, bool, bool]:
    allow_caps = bool(body.allow_capability_specs)
    require_nli = bool(body.require_nli)
    emit_drills = bool(body.emit_academy_drills)
    raw_yaml = provider.read_text(".automatos/app.yaml")
    if raw_yaml is None:
        return allow_caps, require_nli, emit_drills
    try:
        cfg = parse_app_yaml(raw_yaml)
    except AppYamlError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from None
    return (
        allow_caps and bool(cfg.compound_learning_allow_capability_specs),
        require_nli or bool(cfg.compound_learning_require_nli),
        emit_drills and bool(cfg.compound_learning_emit_academy_drills),
    )


def _to_proposal(item: ExtractProposalInput) -> LearningProposal:
    kind = item.kind.strip().lower()
    if kind not in PDLC_COMPOUND_KINDS:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Invalid learning kind '{item.kind}'. Expected one of: {', '.join(PDLC_COMPOUND_KINDS)}.",
        )
    source_type = item.source_type.strip().lower()
    if source_type != "manual":
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Inline proposals may only use source_type='manual'; omit 'proposals' for server-side extraction.",
        )
    stmt, stmt_sec = sanitize_statement(item.statement)
    title, title_sec = sanitize_statement(item.title, max_chars=240)
    ev, ev_sec = sanitize_statement(item.evidence_summary)
    return LearningProposal(
        kind=kind, title=title, statement=stmt, target_artifact=item.target_artifact.strip(),
        provenance=Provenance(
            source_type=source_type, source_ref=item.source_ref.strip(),
            commit_sha=item.commit_sha.strip().lower(),
            touched_paths=tuple(p.strip() for p in item.touched_paths if p.strip()),
            actor=item.actor.strip() or "human",
        ),
        evidence_summary=ev, confidence=float(item.confidence), severity=item.severity.strip().lower(),
        test_evidence_path=item.test_evidence_path.strip() if item.test_evidence_path else None,
        source_run_id=item.source_run_id, had_secret=stmt_sec or title_sec or ev_sec,
    )


def _active_db_corpus_rules(db: Session, workspace_id: UUID) -> List[CorpusRuleRef]:
    rows = (
        db.query(PdlcCompoundLearning)
        .filter(
            PdlcCompoundLearning.workspace_id == workspace_id,
            PdlcCompoundLearning.status.notin_((COMPOUND_STATUS_REJECTED, COMPOUND_STATUS_SUPERSEDED)),
        )
        .all()
    )
    return [CorpusRuleRef(rule_id=f"learning:{r.id}", source_path=str(r.target_artifact), text=str(r.statement)) for r in rows]


def _audit_compound(
    db: Session, workspace_id: UUID, actor_id: Optional[int], action: str,
    learning: PdlcCompoundLearning, extra: Optional[Dict[str, Any]] = None,
) -> None:
    details: Dict[str, Any] = {
        "learning_id": str(learning.id), "decision": learning.decision, "reason_code": learning.reason_code,
        "status": learning.status, "target_artifact": learning.target_artifact,
        "conflicting_rule_ids": list(learning.conflicting_rule_ids or []),
    }
    if extra:
        details.update(extra)
    AuditService(db).add(workspace_id, actor_id, action, resource_type="compound_learning", resource_id=str(learning.id), details=details)


def _build_learning_row(
    workspace_id: UUID, app_id: Optional[UUID], actor_id: int, proposal: LearningProposal, gate: Any,
) -> PdlcCompoundLearning:
    return PdlcCompoundLearning(
        workspace_id=workspace_id, app_id=app_id, source_run_id=proposal.source_run_id,
        fingerprint=proposal.fingerprint, kind=proposal.kind, title=proposal.title,
        statement=proposal.statement, target_artifact=proposal.target_artifact,
        provenance=proposal.provenance.to_dict(), evidence_summary=proposal.evidence_summary,
        test_evidence_path=proposal.test_evidence_path, confidence=proposal.confidence,
        severity=proposal.severity, stage_b1_decision=gate.stage_b1_decision,
        stage_b2_nli=gate.stage_b2_nli, decision=gate.decision, reason_code=gate.reason_code,
        explanation=gate.explanation, conflicting_rule_ids=gate.conflicting_rule_ids,
        duplicate_of_rule_id=gate.duplicate_of_rule_id, stale_paths=gate.stale_paths,
        status=COMPOUND_STATUS_REJECTED if gate.decision == DECISION_REJECT else COMPOUND_STATUS_PENDING,
        created_by_user_id=actor_id,
    )


def _persist_evaluated_proposal(
    db: Session, workspace_id: UUID, app_id: Optional[UUID], actor_id: int,
    proposal: LearningProposal, provider: InMemoryBaseRefProvider, corpus_rules: List[CorpusRuleRef],
    *, allow_caps: bool, require_nli: bool, emit_drills: bool,
) -> tuple[PdlcCompoundLearning, bool]:
    existing = (
        db.query(PdlcCompoundLearning)
        .filter(
            PdlcCompoundLearning.workspace_id == workspace_id,
            PdlcCompoundLearning.fingerprint == proposal.fingerprint,
            PdlcCompoundLearning.status.notin_((COMPOUND_STATUS_REJECTED, COMPOUND_STATUS_SUPERSEDED)),
        )
        .first()
    )
    if existing is not None:
        return existing, False
    gate = evaluate_learning_proposal(
        proposal, provider, corpus_rules, allow_capability_specs=allow_caps,
        nli_evaluator=WorkspaceLlmNliEvaluator(), require_nli=require_nli,
    )
    row = _build_learning_row(workspace_id, app_id, actor_id, proposal, gate)
    db.add(row)
    db.flush()
    drill = build_academy_drill(proposal, learning_id=str(row.id), decision=gate.decision, emit_academy_drills=emit_drills)
    if drill is not None:
        row.academy_drill = drill
    _audit_compound(db, workspace_id, actor_id, "compound_learning:evaluated", row)
    return row, True


def _resolve_dco_signoff(raw: Union[bool, str, None], actor_id: int) -> Optional[str]:
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    if raw is True:
        return f"Automatos User {actor_id} <user-{actor_id}@local>"
    return None


def _build_and_record_patch(
    row: PdlcCompoundLearning, body: ProposePrRequest, actor_id: int,
) -> tuple[str, str, str, Optional[str]]:
    prov = row.provenance if isinstance(row.provenance, dict) else {}
    if body.target_artifact is not None and body.target_artifact.strip() != str(row.target_artifact or "").strip():
        raise CompoundPatchError("target_artifact cannot be changed after editorial gate evaluation.")
    allow_caps = str(row.target_artifact or "").startswith("docs/specs/capabilities/")
    repo_slug = ""
    if body.repository is not None and body.repository.strip():
        try:
            repo_slug = validate_repo_slug(body.repository)
        except GitGrantError as exc:
            raise CompoundPatchError(str(exc)) from None
    validate_target_artifact(
        str(row.target_artifact or ""), allow_capability_specs=allow_caps,
        source_type=str(prov.get("source_type") or ""),
    )
    diff_text, diff_sha = build_compound_patch_diff(
        row, existing_content=body.existing_content, allow_capability_specs=allow_caps,
        dco_signoff=_resolve_dco_signoff(body.dco_signoff, actor_id),
    )
    branch = proposed_branch_name(row)
    row.patch_diff_sha256 = diff_sha
    if (body.apply_to_memory or not body.open_draft_pr) and is_workspace_memory_target(row.target_artifact):
        row.status = COMPOUND_STATUS_APPLIED_TO_MEMORY
        return diff_text, diff_sha, branch, None
    row.status = COMPOUND_STATUS_PATCH_PROPOSED
    pr_url = f"https://github.com/{repo_slug}/compare/{branch}?expand=1" if repo_slug else f"draft://{branch}"
    row.proposed_pr_url = pr_url
    return diff_text, diff_sha, branch, pr_url


@router.get("", dependencies=[VIEWER])
def list_compound_learnings_route(
    status_filter: Optional[str] = Query(default=None, alias="status"),
    decision: Optional[str] = Query(default=None),
    kind: Optional[str] = Query(default=None),
    app_id: Optional[UUID] = Query(default=None),
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=50, ge=1, le=200),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """List workspace-scoped Compound Learning proposals (strictly read-only)."""
    query = db.query(PdlcCompoundLearning).filter(PdlcCompoundLearning.workspace_id == ctx.workspace_id)
    if status_filter:
        query = query.filter(PdlcCompoundLearning.status == status_filter.strip())
    if decision:
        query = query.filter(PdlcCompoundLearning.decision == decision.strip())
    if kind:
        query = query.filter(PdlcCompoundLearning.kind == kind.strip())
    if app_id is not None:
        query = query.filter(PdlcCompoundLearning.app_id == app_id)
    total = query.count()
    rows = query.order_by(PdlcCompoundLearning.created_at.desc()).offset(offset).limit(limit).all()
    items = [r.to_dict() for r in rows]
    return {"items": items, "total": total, "count": len(items)}


@router.get("/{learning_id}", dependencies=[VIEWER])
def get_compound_learning_route(
    learning_id: UUID, ctx: RequestContext = Depends(get_request_context_hybrid), db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Fetch a single workspace-scoped Compound Learning proposal (strictly read-only)."""
    return _get_learning_or_404(db, ctx.workspace_id, learning_id).to_dict()


@router.get("/{learning_id}/drill", dependencies=[VIEWER])
def get_compound_learning_drill_route(
    learning_id: UUID, ctx: RequestContext = Depends(get_request_context_hybrid), db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Fetch the opt-in ``academy_drill@1`` JSON sidecar for a learning (404 if absent)."""
    row = _get_learning_or_404(db, ctx.workspace_id, learning_id)
    if not isinstance(row.academy_drill, dict) or not row.academy_drill:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="No academy drill attached to this learning.")
    return dict(row.academy_drill)


async def _load_extract_provider(
    workspace_id: UUID,
    app: Optional[PdlcApp],
    body: ExtractLearningsRequest,
    touched_paths: List[str],
) -> InMemoryBaseRefProvider:
    if app is None:
        return InMemoryBaseRefProvider(body.files, base_ref=body.base_ref)
    if body.files:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Caller-supplied 'files' are forbidden when 'app_id' is set; base files load from the protected base ref.",
        )
    repo = str(app.repository or "").strip()
    if repo.count("/") != 1:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="App repository must be 'owner/name'.")
    owner, name = repo.split("/", 1)
    paths = list(dict.fromkeys([".automatos/app.yaml", "AGENTS.md", "CLAUDE.md", *touched_paths]))
    base_ref = str(app.default_branch or body.base_ref or "main")
    return await fetch_github_base_files(workspace_id, owner, name, base_ref, paths)


@router.post("/extract", dependencies=[EDITOR_CREATE, HUMAN])
async def extract_compound_learnings_route(
    body: ExtractLearningsRequest, ctx: RequestContext = Depends(get_request_context_hybrid), db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Evaluate and persist typed Compound Learning proposals (human-triggered)."""
    actor_id = the_person(db, ctx)
    app = _resolve_app(db, ctx.workspace_id, body.app_id)
    if app is not None and body.files:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Caller-supplied 'files' are forbidden when 'app_id' is set; base files load from the protected base ref.",
        )
    proposals = (
        [_to_proposal(item) for item in body.proposals]
        if body.proposals
        else run_server_side_extraction(db, ctx.workspace_id, run_id=body.run_id, source_type=body.source_type)
    )
    touched = [p for prop in proposals for p in prop.provenance.touched_paths]
    if app is not None:
        db.rollback()  # release DB transaction before external GitHub base-ref fetch
    try:
        provider = await _load_extract_provider(ctx.workspace_id, app, body, touched)
    except BaseRefError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from None
    allow_caps, require_nli, emit_drills = _effective_extract_policy(body, provider)
    corpus_rules = load_corpus_rules(provider, extra_rules=_active_db_corpus_rules(db, ctx.workspace_id))
    results, created_count, skipped = [], 0, 0
    for proposal in proposals:
        row, created = _persist_evaluated_proposal(
            db, ctx.workspace_id, app.id if app is not None else None, actor_id, proposal,
            provider, corpus_rules, allow_caps=allow_caps, require_nli=require_nli, emit_drills=emit_drills,
        )
        created_count += 1 if created else 0
        skipped += 0 if created else 1
        results.append({**row.to_dict(), "created": created})
    db.commit()
    return {"items": results, "created_count": created_count, "skipped_duplicates": skipped, "total": len(results)}


@router.post("/{learning_id}/approve-supersede", dependencies=[EDITOR_CREATE, HUMAN])
def approve_supersede_route(
    learning_id: UUID, body: ApproveSupersedeRequest,
    ctx: RequestContext = Depends(get_request_context_hybrid), db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Issue a workspace-scoped ``ApprovalGrant`` authorizing supersession of conflicting rules."""
    actor_id = the_person(db, ctx)
    row = _get_learning_or_404(db, ctx.workspace_id, learning_id)
    kwargs: Dict[str, Any] = {"approver_user_id": actor_id, "reason": body.reason}
    if body.ttl_seconds is not None:
        kwargs["ttl_seconds"] = body.ttl_seconds
    try:
        grant = approve_supersede_grant(db, ctx.workspace_id, row, **kwargs)
    except SupersedeForbiddenError as exc:
        db.rollback()
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from None
    except SupersedeAuthorizationError as exc:
        db.rollback()
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from None
    _audit_compound(db, ctx.workspace_id, actor_id, "compound_learning:supersede_approved", row, extra={"grant_id": grant.id})
    db.commit()
    serialized = row.to_dict()
    return {**serialized, "learning": serialized, "approval_grant": grant.to_dict()}


@router.post("/{learning_id}/propose-pr", dependencies=[EDITOR_CREATE, HUMAN])
def propose_pr_route(
    learning_id: UUID, body: ProposePrRequest,
    ctx: RequestContext = Depends(get_request_context_hybrid), db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Generate an in-memory unified diff (``<= 64 KiB``) and mark proposal state (zero disk writes)."""
    actor_id = the_person(db, ctx)
    row = _get_learning_or_404(db, ctx.workspace_id, learning_id)
    if row.decision in (DECISION_REJECT, DECISION_HOLD_FOR_HUMAN) or row.status in _BLOCKED_PATCH_STATUSES:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Cannot propose patch for learning with decision='{row.decision}', status='{row.status}'.",
        )
    try:
        check_supersede_authorization(db, ctx.workspace_id, row)
    except SupersedeForbiddenError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from None
    except SupersedeAuthorizationError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from None
    try:
        diff_text, diff_sha, branch, pr_url = _build_and_record_patch(row, body, actor_id)
    except CompoundPatchError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from None
    _audit_compound(
        db, ctx.workspace_id, actor_id, "compound_learning:patch_proposed", row,
        extra={"patch_diff_sha256": diff_sha, "branch": branch},
    )
    db.commit()
    serialized = row.to_dict()
    return {
        **serialized, "learning": serialized, "branch": branch, "branch_name": branch,
        "proposed_pr_url": pr_url, "patch_diff_sha256": diff_sha, "patch_diff": diff_text, "diff": diff_text,
    }


@router.post("/{learning_id}/reject", dependencies=[EDITOR_CREATE, HUMAN])
def reject_learning_route(
    learning_id: UUID, body: RejectLearningRequest,
    ctx: RequestContext = Depends(get_request_context_hybrid), db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Reject a Compound Learning proposal so it can never be injected or patched."""
    actor_id = the_person(db, ctx)
    row = _get_learning_or_404(db, ctx.workspace_id, learning_id)
    row.status = COMPOUND_STATUS_REJECTED
    if body.reason.strip():
        row.explanation = body.reason.strip()[:600]
    _audit_compound(db, ctx.workspace_id, actor_id, "compound_learning:rejected", row, extra={"reject_reason": body.reason.strip()[:300]})
    db.commit()
    return row.to_dict()
