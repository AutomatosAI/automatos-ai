"""PRD-325 Wave 1: REST API routes for Living Specs and Progressive-Disclosure Context Packets.

Routes (strictly workspace-scoped via ``ctx.workspace_id``):
  - ``POST /api/v1/pdlc/specs/compile``                 (compile PRD-306 interview card -> living_spec@1)
  - ``POST /api/v1/pdlc/specs/l0-bypass``               (fail-closed L0 micro-fix bypass)
  - ``GET  /api/v1/pdlc/specs/{deliverable_id}``        (read-only spec + 4 projections + traceability)
  - ``POST /api/v1/pdlc/specs/{deliverable_id}/amend``  (monotonic immutable versioned amendment)
  - ``POST /api/v1/pdlc/context-packets/preview``       (read-only Context Packet + manifest preview)
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from typing import Any, Dict, List, Mapping, Optional, Union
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
from core.workspaces.audit import AuditService
from services.chat_interviews import InterviewNotFound, card_on, reply_in_workspace
from services.pdlc.base_ref_files import BaseRefError, InMemoryBaseRefProvider
from services.pdlc.context_packet import (
    DEFAULT_MAX_NEIGHBORS,
    DEFAULT_MAX_NEIGHBORS_SHARE,
    DEFAULT_MAX_NEIGHBOR_TOKENS,
    CompoundLearningRef,
    build_packet_from_provider,
    default_packet_budget,
)
from services.pdlc.living_spec import (
    MAX_INLINE_LIVING_SPEC_BYTES,
    LivingSpec,
    SpecCompileError,
    SpecParseError,
    SpecVersionConflictError,
    TicketContext,
    WorkspaceWorkerUnavailableError,
    amend_spec,
    assert_spec_version_available,
    caller_can_read_message,
    compile_l0_bypass,
    compile_living_spec,
    find_living_spec_deliverable,
    living_spec_file_path,
    load_ephemeral_own_words,
    load_living_spec_deliverable,
    project_change_proof_block,
    project_coding_agent_brief,
    project_pr_review_rubric,
    project_verifier_checklist,
    register_living_spec_deliverable,
    render_living_spec,
    validate_traceability,
    write_living_spec_file,
)

router = APIRouter(prefix="/api/v1/pdlc", tags=["pdlc-specs"])

VIEWER = Depends(require_workspace_permission("playbooks:read"))
EDITOR_CREATE = Depends(require_workspace_permission("playbooks:create"))
HUMAN = Depends(require_a_person)


class _TicketMeta(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ticket_id: Optional[Union[int, str]] = None
    title: Optional[str] = Field(default=None, max_length=240)
    repo: Optional[str] = Field(default=None, max_length=200)
    app_id: Optional[UUID] = None
    base_branch: Optional[str] = Field(default=None, max_length=120)
    task_branch: Optional[str] = Field(default=None, max_length=120)
    risk_tier: str = Field(default="standard", max_length=32)
    risk_reasons: List[str] = Field(default_factory=list, max_length=20)
    out_of_scope_hints: List[str] = Field(default_factory=list, max_length=20)
    extra_guardrails: List[str] = Field(default_factory=list, max_length=20)
    has_runbook_or_alerts: bool = False
    changed_files_estimate: Optional[int] = Field(default=None, ge=0)
    lines_changed_estimate: Optional[int] = Field(default=None, ge=0)
    files_count: Optional[int] = Field(default=None, ge=0)
    lines_count: Optional[int] = Field(default=None, ge=0)
    ticket_number: Optional[str] = Field(default=None, max_length=32)


class CompileSpecRequest(_TicketMeta):
    card: Optional[Dict[str, Any]] = None
    source_message_id: Optional[UUID] = None
    source_card_id: Optional[str] = Field(default=None, max_length=64)
    message_id: Optional[UUID] = None
    card_id: Optional[str] = Field(default=None, max_length=64)
    ceremony_tier: Optional[str] = Field(default=None, max_length=8)
    allow_partial: bool = False
    commit_to_repo: bool = False


class L0BypassRequest(_TicketMeta):
    reason: Optional[str] = Field(default=None, max_length=500)
    summary: Optional[str] = Field(default=None, max_length=500)
    acceptance_statement: Optional[str] = Field(default=None, max_length=500)


class AmendSpecRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reason: str = Field(..., min_length=1, max_length=500)
    add_requirements: List[Union[str, Dict[str, Any]]] = Field(default_factory=list, max_length=20)
    update_requirements: Dict[str, str] = Field(default_factory=dict)
    remove_req_ids: List[str] = Field(default_factory=list, max_length=20)
    add_acceptance_criteria: List[Union[str, Dict[str, Any]]] = Field(default_factory=list, max_length=20)
    update_acceptance_criteria: Dict[str, str] = Field(default_factory=dict)
    remove_ac_ids: List[str] = Field(default_factory=list, max_length=20)
    add_guardrails: List[str] = Field(default_factory=list, max_length=20)
    add_out_of_scope: List[str] = Field(default_factory=list, max_length=20)
    new_risk_tier: Optional[str] = Field(default=None, max_length=32)
    risk_tier: Optional[str] = Field(default=None, max_length=32)


class ContextPacketPreviewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    app_id: Optional[UUID] = None
    task_id: str = Field(default="preview", max_length=120)
    base_ref: Optional[str] = Field(default=None, max_length=120)
    spec_id: Optional[str] = Field(default=None, max_length=120)
    spec_text: str = Field(default="", max_length=64_000)
    touched_files: List[str] = Field(default_factory=list, max_length=100)
    focus_terms: List[str] = Field(default_factory=list, max_length=50)
    files: Dict[str, str] = Field(default_factory=dict)
    token_budget: Optional[int] = Field(default=None, ge=100, le=64_000)
    budget_tokens: Optional[int] = Field(default=None, ge=100, le=64_000)
    max_neighbors: int = Field(default=DEFAULT_MAX_NEIGHBORS, ge=0, le=50)
    max_neighbors_share: float = Field(default=DEFAULT_MAX_NEIGHBORS_SHARE, ge=0.05, le=0.50)
    max_neighbor_tokens: int = Field(default=DEFAULT_MAX_NEIGHBOR_TOKENS, ge=50, le=1000)
    compound_learnings: List[Dict[str, Any]] = Field(default_factory=list, max_length=50)


def _coerce_ticket_id(raw: Optional[Union[int, str]], ticket_number: Optional[str]) -> tuple[int, Optional[str]]:
    if raw is None:
        return 1, ticket_number
    if isinstance(raw, int) and not isinstance(raw, bool):
        return (raw if raw > 0 else 1), ticket_number
    text = str(raw).strip()
    if text.isdigit() and int(text) > 0:
        return int(text), ticket_number
    return 1, ticket_number or (text or None)


def _resolve_workspace_app(db: Session, workspace_id: UUID, app_id: Optional[UUID]) -> Optional[PdlcApp]:
    if app_id is None:
        return None
    app = db.query(PdlcApp).filter(PdlcApp.id == app_id, PdlcApp.workspace_id == workspace_id).first()
    if app is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="PDLC app not found in this workspace.")
    return app


def _to_ticket_context(
    body: _TicketMeta, *, app: Optional[PdlcApp] = None, fallback_title: Optional[str] = None,
) -> TicketContext:
    tid, label = _coerce_ticket_id(body.ticket_id, body.ticket_number)
    files_est = body.changed_files_estimate if body.changed_files_estimate is not None else body.files_count
    lines_est = body.lines_changed_estimate if body.lines_changed_estimate is not None else body.lines_count
    title = (body.title or fallback_title or f"Ticket {label or tid}").strip()
    app_repo = (getattr(app, "repository", None) or getattr(app, "repo", None)) if app is not None else None
    app_branch = getattr(app, "default_branch", None) if app is not None else None
    repo = (body.repo or app_repo or "workspace/local").strip()
    return TicketContext(
        ticket_id=tid, title=title, repo=repo,
        base_branch=body.base_branch or app_branch or "main", task_branch=body.task_branch,
        risk_tier=body.risk_tier, risk_reasons=tuple(body.risk_reasons),
        out_of_scope_hints=tuple(body.out_of_scope_hints), extra_guardrails=tuple(body.extra_guardrails),
        has_runbook_or_alerts=body.has_runbook_or_alerts,
        changed_files_estimate=files_est, lines_changed_estimate=lines_est, ticket_number=label,
    )


def _serialize_spec_response(
    spec: LivingSpec,
    *,
    deliverable_id: Optional[str] = None,
    file_path: Optional[str] = None,
    own_words: Optional[Mapping[str, str]] = None,
    include_own_words: bool = False,
    commit_to_repo: bool = False,
) -> Dict[str, Any]:
    spec_dict = spec.to_dict()
    trace_dict = validate_traceability(spec).to_dict()
    return {
        "deliverable_id": deliverable_id,
        "file_path": file_path,
        "commit_to_repo": commit_to_repo,
        "spec_id": spec.spec_id,
        "version": spec.version,
        "title": spec.title,
        "ceremony_tier": spec.ceremony_tier,
        "risk_tier": spec.risk_tier,
        "l0_bypass": spec.l0_bypass,
        "digest_sha256": spec.digest_sha256,
        "requirements": spec_dict["requirements"],
        "acceptance_criteria": spec_dict["acceptance_criteria"],
        "spec": spec_dict,
        "markdown": render_living_spec(spec),
        "traceability": trace_dict,
        "projections": {
            "coding_agent_brief": project_coding_agent_brief(
                spec, include_own_words=include_own_words, own_words_override=own_words,
            ),
            "verifier_checklist": project_verifier_checklist(spec),
            "pr_review_rubric": project_pr_review_rubric(spec),
            "change_proof_block": project_change_proof_block(spec),
        },
    }


def _emit_spec_audit(
    db: Session, workspace_id: UUID, actor_id: Optional[int], action: str, spec: LivingSpec, deliverable_id: str,
) -> None:
    AuditService(db).add(
        workspace_id,
        actor_id,
        action,
        resource_type="living_spec",
        resource_id=str(deliverable_id),
        details={
            "spec_id": spec.spec_id, "version": spec.version, "ceremony_tier": spec.ceremony_tier,
            "risk_tier": spec.risk_tier, "digest_sha256": spec.digest_sha256, "l0_bypass": spec.l0_bypass,
        },
    )


async def _persist_spec(
    db: Session,
    workspace_id: UUID,
    spec: LivingSpec,
    *,
    user_id: Optional[int],
    source_type: str,
    audit_action: str,
) -> tuple[str, str]:
    try:
        assert_spec_version_available(db, workspace_id, spec.spec_id, spec.version)
    except SpecVersionConflictError as exc:
        db.rollback()
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from None
    db.rollback()  # never hold a DB transaction across workspace file I/O
    storage_type = "workspace"
    inline_markdown: Optional[str] = None
    try:
        path = await write_living_spec_file(workspace_id, spec, raise_on_unavailable=True)
    except TypeError:
        # Preserve compatibility with test doubles matching the legacy 2-arg signature.
        path = await write_living_spec_file(workspace_id, spec)
    except WorkspaceWorkerUnavailableError:
        # Core / API-only installs without workspace-worker fall back to GDPR-safe
        # inline persistence inside the Deliverable record (same canonical digest).
        rendered = render_living_spec(spec)
        if len(rendered.encode("utf-8")) > MAX_INLINE_LIVING_SPEC_BYTES:
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail="Living Spec exceeds maximum inline storage size.",
            ) from None
        path = living_spec_file_path(spec.spec_id, spec.version)
        storage_type = "inline"
        inline_markdown = rendered
    if path is None:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail="Failed to write Living Spec file.")
    deliv_id = register_living_spec_deliverable(
        db,
        workspace_id,
        spec,
        path,
        user_id=user_id,
        source_type=source_type,
        target_task_id=spec.ticket_id,
        storage_type=storage_type,
        inline_markdown=inline_markdown,
    )
    if not deliv_id:
        db.rollback()
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Failed to register Deliverable.")
    _emit_spec_audit(db, workspace_id, user_id, audit_action, spec, deliv_id)
    db.commit()
    return deliv_id, path


def _resolve_card(
    db: Session, ctx: RequestContext, actor_id: int, body: CompileSpecRequest,
) -> tuple[Mapping[str, Any], Optional[str]]:
    msg_uuid = body.source_message_id or body.message_id
    card_id = body.source_card_id or body.card_id
    if body.card is not None and msg_uuid is not None:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Provide either inline 'card' or 'message_id'+'card_id', not both.",
        )
    if body.card is not None:
        return body.card, None
    if msg_uuid is None or not card_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Provide either 'card' or both 'message_id' and 'card_id'.",
        )
    try:
        msg = reply_in_workspace(db, ctx.workspace_id, msg_uuid)
        if not caller_can_read_message(db, ctx, msg, actor_id):
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Interview card not found in this workspace.")
        return card_on(msg, card_id), str(msg_uuid)
    except InterviewNotFound:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Interview card not found in this workspace.") from None


@router.post("/specs/compile", dependencies=[EDITOR_CREATE, HUMAN])
async def compile_spec_route(
    body: CompileSpecRequest,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Compile a locked PRD-306 interview card into an immutable GDPR-safe Living Spec Deliverable."""
    actor_id = the_person(db, ctx)
    app = _resolve_workspace_app(db, ctx.workspace_id, body.app_id)
    card, msg_id = _resolve_card(db, ctx, actor_id, body)
    try:
        spec = compile_living_spec(
            card, _to_ticket_context(body, app=app, fallback_title=str(card.get("title") or "")),
            source_message_id=msg_id, ceremony_tier=body.ceremony_tier, allow_partial=body.allow_partial,
        )
    except SpecCompileError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from None
    deliv_id, path = await _persist_spec(
        db, ctx.workspace_id, spec, user_id=actor_id, source_type="pdlc", audit_action="living_spec:compiled",
    )
    return _serialize_spec_response(spec, deliverable_id=deliv_id, file_path=path, commit_to_repo=body.commit_to_repo)


@router.post("/specs/l0-bypass", dependencies=[EDITOR_CREATE, HUMAN])
async def l0_bypass_route(
    body: L0BypassRequest,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Compile a fail-closed L0 micro-fix Living Spec without an interview card."""
    app = _resolve_workspace_app(db, ctx.workspace_id, body.app_id)
    effective_reason = (body.reason or body.summary or "").strip()
    try:
        spec = compile_l0_bypass(
            _to_ticket_context(body, app=app, fallback_title=body.summary),
            reason=effective_reason,
            acceptance_statement=body.acceptance_statement,
        )
    except SpecCompileError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from None
    actor_id = the_person(db, ctx)
    deliv_id, path = await _persist_spec(
        db, ctx.workspace_id, spec, user_id=actor_id, source_type="pdlc", audit_action="living_spec:compiled",
    )
    return _serialize_spec_response(spec, deliverable_id=deliv_id, file_path=path)


@router.get("/specs/{deliverable_id}", dependencies=[VIEWER])
async def get_spec_route(
    deliverable_id: UUID,
    include_own_words: bool = Query(default=False),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Read a workspace-scoped Living Spec Deliverable and all four projections (strictly read-only)."""
    own_actor_id: Optional[int] = None
    if include_own_words:
        own_actor_id = the_person(db, ctx)
        if own_actor_id is None:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Only a signed-in person may request interview own words.",
            )
    try:
        loaded = await load_living_spec_deliverable(db, ctx.workspace_id, str(deliverable_id), verify_digest=True)
    except SpecParseError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from None
    if loaded is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Living spec not found in this workspace.")
    spec, row = loaded
    own_words = (
        load_ephemeral_own_words(db, ctx.workspace_id, spec, ctx=ctx, actor_id=own_actor_id)
        if include_own_words else None
    )
    return _serialize_spec_response(
        spec, deliverable_id=str(deliverable_id), file_path=str(row.get("file_path") or ""),
        own_words=own_words, include_own_words=include_own_words,
    )


@router.post("/specs/{deliverable_id}/amend", dependencies=[EDITOR_CREATE, HUMAN])
async def amend_spec_route(
    deliverable_id: UUID,
    body: AmendSpecRequest,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Create a new monotonic immutable Living Spec Deliverable version."""
    try:
        loaded = await load_living_spec_deliverable(db, ctx.workspace_id, str(deliverable_id), verify_digest=True)
    except SpecParseError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from None
    if loaded is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Living spec not found in this workspace.")
    spec, _row = loaded
    actor_id = the_person(db, ctx)
    add_reqs = [{"statement": item} if isinstance(item, str) else item for item in body.add_requirements]
    add_acs = [{"statement": item} if isinstance(item, str) else item for item in body.add_acceptance_criteria]
    try:
        amended = amend_spec(
            spec, amended_by=f"user:{actor_id}", amended_at=datetime.now(timezone.utc).isoformat(),
            reason=body.reason, add_requirements=add_reqs,
            update_requirements=body.update_requirements or None, remove_req_ids=body.remove_req_ids,
            add_acceptance_criteria=add_acs,
            update_acceptance_criteria=body.update_acceptance_criteria or None, remove_ac_ids=body.remove_ac_ids,
            add_guardrails=body.add_guardrails, add_out_of_scope=body.add_out_of_scope,
            new_risk_tier=body.new_risk_tier or body.risk_tier,
        )
    except SpecCompileError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from None
    new_id, path = await _persist_spec(
        db, ctx.workspace_id, amended, user_id=actor_id, source_type="pdlc", audit_action="living_spec:amended",
    )
    return _serialize_spec_response(amended, deliverable_id=new_id, file_path=path)


def _coerce_learnings(raw_items: List[Dict[str, Any]]) -> List[CompoundLearningRef]:
    return [
        CompoundLearningRef(
            learning_id=str(item.get("learning_id") or f"l_{idx}"),
            path_globs=tuple(str(g) for g in (item.get("path_globs") or ())),
            tags=tuple(str(t) for t in (item.get("tags") or ())),
            text=str(item.get("text") or ""),
            score=float(item.get("score") or 0.5),
        )
        for idx, item in enumerate(raw_items)
    ]


async def _resolve_preview_spec_text(db: Session, workspace_id: UUID, body: ContextPacketPreviewRequest) -> str:
    if body.spec_text.strip() or not body.spec_id:
        return body.spec_text
    try:
        loaded = await find_living_spec_deliverable(db, workspace_id, body.spec_id, verify_digest=True)
    except SpecParseError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from None
    if loaded is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Living spec not found in this workspace.")
    return render_living_spec(loaded[0])


@router.post("/context-packets/preview", dependencies=[VIEWER])
async def preview_context_packet_route(
    body: ContextPacketPreviewRequest,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Compile a read-only Progressive-Disclosure Context Packet and manifest preview."""
    app = _resolve_workspace_app(db, ctx.workspace_id, body.app_id)
    app_branch = getattr(app, "default_branch", None) if app is not None else None
    spec_text = await _resolve_preview_spec_text(db, ctx.workspace_id, body)
    try:
        provider = InMemoryBaseRefProvider(body.files, base_ref=body.base_ref or app_branch or "main")
    except BaseRefError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from None
    raw_budget = body.token_budget if body.token_budget is not None else body.budget_tokens
    budget = raw_budget if raw_budget is not None else default_packet_budget()
    if body.compound_learnings:
        learnings = _coerce_learnings(body.compound_learnings)
    else:
        from services.pdlc.compound_patch import load_approved_compound_learnings
        learnings = load_approved_compound_learnings(db, ctx.workspace_id, app_id=app.id if app is not None else None)
    pkt = await asyncio.to_thread(
        build_packet_from_provider, task_id=body.task_id, base_ref_provider=provider, spec_text=spec_text,
        touched_files=body.touched_files, token_budget=budget, focus_terms=body.focus_terms,
        compound_learnings=learnings, max_neighbors=body.max_neighbors,
        max_neighbors_share=body.max_neighbors_share, max_neighbor_tokens=body.max_neighbor_tokens,
    )
    out = pkt.to_dict()
    manifest = out["manifest"]
    manifest["step_id"] = "preview"
    return {
        **out,
        "step_id": "preview",
        "tokenizer": manifest["tokenizer"],
        "packet_sha256": manifest["packet_sha256"],
        "token_budget": manifest["token_budget"],
        "total_tokens": manifest["total_tokens"],
        "budget_by_tier": manifest["budget_by_tier"],
        "included": manifest["included"],
        "truncated": manifest["truncated"],
        "excluded": manifest["excluded"],
        "included_count": len(manifest["included"]),
        "truncated_count": len(manifest["truncated"]),
        "excluded_count": len(manifest["excluded"]),
    }
