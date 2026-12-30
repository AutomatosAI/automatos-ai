"""PRD-325 Wave 3: REST API routes for Governed Compound Learning.

All routes are strictly workspace-scoped via ``ctx.workspace_id``:
  - ``GET  /api/v1/pdlc/compound``                                (VIEWER, read-only)
  - ``GET  /api/v1/pdlc/compound/{learning_id}``                  (VIEWER, read-only)
  - ``GET  /api/v1/pdlc/compound/{learning_id}/drill``            (VIEWER, read-only, 404 if absent)
  - ``POST /api/v1/pdlc/compound/extract``                        (EDITOR_CREATE, HUMAN)
  - ``POST /api/v1/pdlc/compound/{learning_id}/approve-supersede`` (WORKSPACE_MANAGE, HUMAN)
  - ``POST /api/v1/pdlc/compound/{learning_id}/propose-pr``       (EDITOR_CREATE, HUMAN)
  - ``POST /api/v1/pdlc/compound/{learning_id}/reconcile``        (EDITOR_CREATE, HUMAN)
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
from services.pdlc.base_ref_files import BaseRefError, InMemoryBaseRefProvider
from services.pdlc.compound_extract import LearningProposal, Provenance, build_academy_drill, sanitize_statement
from services.pdlc.compound_gate import (
    DECISION_HOLD_FOR_HUMAN,
    DECISION_REJECT,
    DECISION_SUPERSEDE_REQUIRED,
    CorpusRuleRef,
    evaluate_learning_proposal,
    load_corpus_rules,
)
from services.pdlc.compound_github import (
    CompoundGitHubError,
    check_pr_merged,
    fetch_protected_base_snapshot,
    fetch_single_base_file,
    open_compound_draft_pr,
)
from services.pdlc.compound_nli import WorkspaceLlmNliEvaluator, build_workspace_nli_callable
from services.pdlc.compound_patch import (
    CompoundPatchError,
    SupersedeAuthorizationError,
    SupersedeForbiddenError,
    approve_supersede_grant,
    build_compound_patch_diff,
    build_compound_target_content,
    check_supersede_authorization,
    is_workspace_memory_target,
    mark_superseded_learnings,
    proposed_branch_name,
    reconcile_learning_pr_merge,
    validate_target_artifact,
)
from services.pdlc.compound_server_extract import run_server_side_extraction

router = APIRouter(prefix="/api/v1/pdlc/compound", tags=["pdlc-compound"])

VIEWER = Depends(require_workspace_permission("playbooks:read"))
EDITOR_CREATE = Depends(require_workspace_permission("playbooks:create"))
WORKSPACE_MANAGE = Depends(require_workspace_permission("workspace:manage"))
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
    dry_run: bool = False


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
    if cfg.compound_learning_enabled is False and body.app_id is not None:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Compound learning extraction is disabled in .automatos/app.yaml.")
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


async def _evaluate_and_maybe_persist(
    db: Session, workspace_id: UUID, app_id: Optional[UUID], actor_id: int,
    proposal: LearningProposal, provider: InMemoryBaseRefProvider, corpus_rules: List[CorpusRuleRef],
    *, allow_caps: bool, require_nli: bool, emit_drills: bool, persist: bool,
) -> tuple[Dict[str, Any], bool]:
    import asyncio

    if persist:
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
            return {**existing.to_dict(), "created": False, "persisted": True}, False
    nli_eval = WorkspaceLlmNliEvaluator(build_workspace_nli_callable(workspace_id))
    # Offload pure Stage B1+B2 evaluation off the request event loop; keep DB session writes here.
    gate = await asyncio.to_thread(
        evaluate_learning_proposal,
        proposal, provider, list(corpus_rules), allow_capability_specs=allow_caps,
        nli_evaluator=nli_eval, require_nli=require_nli,
    )
    row = _build_learning_row(workspace_id, app_id, actor_id, proposal, gate)
    if not persist:
        drill = build_academy_drill(proposal, learning_id="preview", decision=gate.decision, emit_academy_drills=emit_drills)
        row.academy_drill = drill
        return {**row.to_dict(), "created": False, "persisted": False}, False
    db.add(row)
    db.flush()
    drill = build_academy_drill(proposal, learning_id=str(row.id), decision=gate.decision, emit_academy_drills=emit_drills)
    if drill is not None:
        row.academy_drill = drill
    if row.status != COMPOUND_STATUS_REJECTED:
        corpus_rules.append(CorpusRuleRef(rule_id=f"learning:{row.id}", source_path=str(row.target_artifact), text=str(row.statement)))
    _audit_compound(db, workspace_id, actor_id, "compound_learning:evaluated", row)
    return {**row.to_dict(), "created": True, "persisted": True}, True


def _resolve_dco_signoff(raw: Union[bool, str, None], actor_id: int) -> Optional[str]:
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    if raw is True:
        return f"Automatos User {actor_id} <user-{actor_id}@local>"
    return None


async def _load_extract_provider(
    workspace_id: UUID, app: Optional[PdlcApp], body: ExtractLearningsRequest, touched_paths: List[str],
) -> InMemoryBaseRefProvider:
    if app is None:
        if body.files and not body.dry_run:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Caller-supplied 'files' without 'app_id' are only allowed when dry_run=True.",
            )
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
    base_ref = str(app.default_branch or body.base_ref or "main")
    try:
        return await fetch_protected_base_snapshot(workspace_id, owner, name, base_ref, extra_paths=touched_paths)
    except BaseRefError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from None


def _validate_repo_and_target(row: PdlcCompoundLearning, body: ProposePrRequest, app: Optional[PdlcApp]) -> tuple[str, bool]:
    prov = row.provenance if isinstance(row.provenance, dict) else {}
    if body.target_artifact is not None and body.target_artifact.strip() != str(row.target_artifact or "").strip():
        raise CompoundPatchError("target_artifact cannot be changed after editorial gate evaluation.")
    allow_caps = str(row.target_artifact or "").startswith("docs/specs/capabilities/")
    validate_target_artifact(str(row.target_artifact or ""), allow_capability_specs=allow_caps, source_type=str(prov.get("source_type") or ""))
    raw_repo = (body.repository or (str(app.repository) if app is not None else "")).strip()
    if not raw_repo:
        return "", allow_caps
    try:
        return validate_repo_slug(raw_repo), allow_caps
    except GitGrantError as exc:
        raise CompoundPatchError(str(exc)) from None


async def _maybe_load_base_content_and_open_pr(
    workspace_id: UUID, row: PdlcCompoundLearning, body: ProposePrRequest, app: Optional[PdlcApp],
    repo_slug: str, branch: str, actor_id: int,
) -> tuple[str, Optional[str]]:
    existing = body.existing_content
    blob_sha: Optional[str] = None
    is_mem = is_workspace_memory_target(row.target_artifact)
    base_branch = str(body.base_branch or (app.default_branch if app is not None else "main") or "main")
    if not existing and not is_mem and repo_slug:
        owner, name = repo_slug.split("/", 1)
        existing, blob_sha = await fetch_single_base_file(workspace_id, owner, name, base_branch, row.target_artifact)
    if not body.open_draft_pr or is_mem:
        return existing, None
    if not repo_slug:
        raise CompoundPatchError("A connected repository is required when open_draft_pr=True.")
    owner, name = repo_slug.split("/", 1)
    updated_content = build_compound_target_content(row, existing_content=existing, dco_signoff=_resolve_dco_signoff(body.dco_signoff, actor_id))
    pr_url = await open_compound_draft_pr(
        workspace_id, owner, name, base_branch=base_branch, branch_name=branch,
        target_path=row.target_artifact, content=updated_content, existing_sha=blob_sha,
        commit_message=f"docs(compound): {row.title[:72]}",
        pr_title=f"Compound learning: {row.title[:100]}",
        pr_body=f"Proposed by Compound Learning `{row.id}` (decision: `{row.decision}`).\n\n{row.statement}",
    )
    return existing, pr_url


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


@router.post("/extract", dependencies=[EDITOR_CREATE, HUMAN])
async def extract_compound_learnings_route(
    body: ExtractLearningsRequest, ctx: RequestContext = Depends(get_request_context_hybrid), db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Evaluate and persist typed Compound Learning proposals (human-triggered)."""
    actor_id = the_person(db, ctx)
    app = _resolve_app(db, ctx.workspace_id, body.app_id)
    if app is not None and body.files:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="Caller-supplied 'files' are forbidden when 'app_id' is set.")
    proposals = (
        [_to_proposal(item) for item in body.proposals]
        if body.proposals
        else run_server_side_extraction(db, ctx.workspace_id, run_id=body.run_id, source_type=body.source_type)
    )
    touched = [p for prop in proposals for p in prop.provenance.touched_paths]
    if app is not None:
        db.rollback()
    provider = await _load_extract_provider(ctx.workspace_id, app, body, touched)
    allow_caps, require_nli, emit_drills = _effective_extract_policy(body, provider)
    corpus_rules = load_corpus_rules(provider, extra_rules=_active_db_corpus_rules(db, ctx.workspace_id))
    persist = not body.dry_run
    results, created_count, skipped = [], 0, 0
    for proposal in proposals:
        item_dict, created = await _evaluate_and_maybe_persist(
            db, ctx.workspace_id, app.id if app is not None else None, actor_id, proposal,
            provider, corpus_rules, allow_caps=allow_caps, require_nli=require_nli, emit_drills=emit_drills, persist=persist,
        )
        created_count += 1 if created else 0
        skipped += 1 if (persist and not created) else 0
        results.append(item_dict)
    if persist:
        db.commit()
    return {"items": results, "created_count": created_count, "skipped_duplicates": skipped, "total": len(results), "dry_run": body.dry_run}


@router.post("/{learning_id}/approve-supersede", dependencies=[WORKSPACE_MANAGE, HUMAN])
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
async def propose_pr_route(
    learning_id: UUID, body: ProposePrRequest,
    ctx: RequestContext = Depends(get_request_context_hybrid), db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Generate an in-memory unified diff (``<= 64 KiB``) and optionally open a real GitHub draft PR."""
    actor_id = the_person(db, ctx)
    row = _get_learning_or_404(db, ctx.workspace_id, learning_id)
    if row.decision in (DECISION_REJECT, DECISION_HOLD_FOR_HUMAN) or row.status in _BLOCKED_PATCH_STATUSES:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=f"Cannot propose patch for decision='{row.decision}', status='{row.status}'.")
    try:
        check_supersede_authorization(db, ctx.workspace_id, row)
    except SupersedeForbiddenError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from None
    except SupersedeAuthorizationError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from None
    app = _resolve_app(db, ctx.workspace_id, row.app_id)
    try:
        repo_slug, allow_caps = _validate_repo_and_target(row, body, app)
    except CompoundPatchError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from None
    branch = proposed_branch_name(row)
    db.rollback()
    try:
        existing, pr_url = await _maybe_load_base_content_and_open_pr(ctx.workspace_id, row, body, app, repo_slug, branch, actor_id)
        diff_text, diff_sha = build_compound_patch_diff(row, existing_content=existing, allow_capability_specs=allow_caps, dco_signoff=_resolve_dco_signoff(body.dco_signoff, actor_id))
    except CompoundPatchError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from None
    except CompoundGitHubError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from None
    row = _get_learning_or_404(db, ctx.workspace_id, learning_id)
    row.patch_diff_sha256 = diff_sha
    superseded_ids: List[str] = []
    if is_workspace_memory_target(row.target_artifact) and (body.apply_to_memory or not body.open_draft_pr):
        row.status = COMPOUND_STATUS_APPLIED_TO_MEMORY
        if row.decision == DECISION_SUPERSEDE_REQUIRED:
            superseded_ids = mark_superseded_learnings(db, ctx.workspace_id, row)
    else:
        row.status = COMPOUND_STATUS_PATCH_PROPOSED
        row.proposed_pr_url = pr_url
    _audit_compound(db, ctx.workspace_id, actor_id, "compound_learning:patch_proposed", row, extra={"patch_diff_sha256": diff_sha, "branch": branch, "superseded_ids": superseded_ids})
    db.commit()
    serialized = row.to_dict()
    return {**serialized, "learning": serialized, "branch": branch, "branch_name": branch, "proposed_pr_url": row.proposed_pr_url, "patch_diff_sha256": diff_sha, "patch_diff": diff_text, "diff": diff_text, "superseded_ids": superseded_ids}


@router.post("/{learning_id}/reconcile", dependencies=[EDITOR_CREATE, HUMAN])
async def reconcile_learning_route(
    learning_id: UUID, ctx: RequestContext = Depends(get_request_context_hybrid), db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Reconcile a ``patch_proposed`` learning against its GitHub PR merged state."""
    actor_id = the_person(db, ctx)
    row = _get_learning_or_404(db, ctx.workspace_id, learning_id)
    if row.status != COMPOUND_STATUS_PATCH_PROPOSED or not row.proposed_pr_url:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Learning is not awaiting reconciliation of an open PR.")
    pr_url = str(row.proposed_pr_url)
    db.rollback()
    try:
        is_merged, merge_sha = await check_pr_merged(ctx.workspace_id, pr_url)
    except CompoundGitHubError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from None
    row = _get_learning_or_404(db, ctx.workspace_id, learning_id)
    superseded_ids = reconcile_learning_pr_merge(db, ctx.workspace_id, row, is_merged=is_merged)
    if is_merged:
        _audit_compound(db, ctx.workspace_id, actor_id, "compound_learning:merged", row, extra={"merge_commit_sha": merge_sha, "superseded_ids": superseded_ids})
    db.commit()
    return {**row.to_dict(), "merged": is_merged, "merge_commit_sha": merge_sha, "superseded_ids": superseded_ids}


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
