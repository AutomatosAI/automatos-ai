"""PRD-326 Wave 2B (US-204): Outbound-Pulling Cluster Agent REST API.

Routes:
  - ``POST /api/v1/pdlc/clusters/bootstrap-token``           (human + workspace:manage, audits)
  - ``POST /api/v1/pdlc/clusters/register``                  (machine-auth: single-use bootstrap_token)
  - ``GET  /api/v1/pdlc/clusters``                           (read-only, playbooks:read)
  - ``GET  /api/v1/pdlc/clusters/{cluster_id}/jobs``         (read-only, playbooks:read, zero ciphertext)
  - ``POST /api/v1/pdlc/clusters/{cluster_id}/poll``         (machine-auth: rotating poll_credential + Ed25519 PoP)
  - ``POST /api/v1/pdlc/clusters/{cluster_id}/jobs/{job_id}/report`` (machine-auth: poll_credential + Ed25519 PoP)
  - ``POST /api/v1/pdlc/clusters/{cluster_id}/rotate-keys``  (human workspace:manage OR agent PoP)
  - ``POST /api/v1/pdlc/clusters/{cluster_id}/revoke``       (human + workspace:manage, audits)
"""

from __future__ import annotations

import inspect
from typing import Any, Dict, List, Optional
from uuid import UUID

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request, status
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from core.auth.a_person import only_a_person, require_a_person, the_person
from core.auth.dependencies import RequestContext
from core.auth.hybrid import get_request_context_hybrid
from core.auth.workspace_permission import require_workspace_permission, workspace_permission_granted
from core.database.database import get_db
from services.pdlc.cluster_agent_service import (
    ClusterAgentError,
    POLL_CREDENTIAL_PREFIX,
    create_bootstrap_token,
    list_cluster_agents,
    list_cluster_jobs,
    poll_cluster_jobs,
    register_cluster_agent,
    report_cluster_job,
    revoke_cluster_agent,
    rotate_cluster_keys,
    verify_agent_pop_request,
)

router = APIRouter(prefix="/api/v1/pdlc/clusters", tags=["pdlc-clusters"])

VIEWER = Depends(require_workspace_permission("playbooks:read"))
MANAGER = Depends(require_workspace_permission("workspace:manage"))
HUMAN = Depends(require_a_person)


class BootstrapTokenRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., min_length=1, max_length=120)
    cluster_slug: str = Field(..., min_length=1, max_length=63)
    allowed_namespaces: List[str] = Field(..., min_length=1, max_length=50)
    sandbox_namespace: Optional[str] = Field(default=None, max_length=63)
    managed_secret_names: List[str] = Field(default_factory=list, max_length=100)
    capabilities: Optional[List[str]] = Field(default=None, max_length=10)


class RegisterClusterAgentRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    bootstrap_token: str = Field(..., min_length=16, max_length=256)
    agent_public_key_ed25519: str = Field(..., min_length=32, max_length=2048)
    secret_encryption_public_key_x25519: str = Field(..., min_length=32, max_length=2048)
    agent_version: Optional[str] = Field(default=None, max_length=32)
    capabilities: Optional[List[str]] = Field(default=None, max_length=10)


class PollClusterJobsRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_jobs: int = Field(default=5, ge=1, le=20)
    agent_version: Optional[str] = Field(default=None, max_length=32)


class ReportClusterJobRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: str = Field(..., min_length=3, max_length=32)
    result_summary: Optional[Dict[str, Any]] = None
    summary: Optional[Dict[str, Any]] = None


class RotateClusterKeysRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    agent_public_key_ed25519: Optional[str] = Field(default=None, min_length=32, max_length=2048)
    secret_encryption_public_key_x25519: Optional[str] = Field(default=None, min_length=32, max_length=2048)


def _raise_cluster_http(exc: ClusterAgentError) -> None:
    raise HTTPException(status_code=exc.status_code, detail=str(exc)) from None


def _parse_json_or_empty(model_cls: type[BaseModel], raw_body: bytes) -> Any:
    try:
        if not raw_body.strip():
            return model_cls()
        return model_cls.model_validate_json(raw_body)
    except (ValidationError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid request payload: {exc}") from None


@router.post("/bootstrap-token", status_code=201, dependencies=[HUMAN, MANAGER])
def post_cluster_bootstrap_token(
    body: BootstrapTokenRequest,
    person: int = Depends(require_a_person),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Mint a single-use 15-minute bootstrap token and Helm install snippet for a new Cluster Agent."""
    try:
        result = create_bootstrap_token(
            db, ctx.workspace_id, name=body.name, cluster_slug=body.cluster_slug,
            allowed_namespaces=body.allowed_namespaces, managed_secret_names=body.managed_secret_names,
            sandbox_namespace=body.sandbox_namespace, capabilities=body.capabilities, actor_id=person,
        )
    except ClusterAgentError as exc:
        _raise_cluster_http(exc)
    db.commit()
    return result


@router.post("/register")
def post_cluster_register(
    body: RegisterClusterAgentRequest,
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Exchange a single-use bootstrap token for a rotating poll credential and registered PoP keypair."""
    try:
        result = register_cluster_agent(
            db,
            bootstrap_token=body.bootstrap_token,
            agent_public_key_ed25519=body.agent_public_key_ed25519,
            secret_encryption_public_key_x25519=body.secret_encryption_public_key_x25519,
            agent_version=body.agent_version,
            capabilities=body.capabilities,
        )
    except ClusterAgentError as exc:
        _raise_cluster_http(exc)
    db.commit()
    return result


@router.get("", dependencies=[VIEWER])
def get_pdlc_clusters(
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """List workspace Cluster Agents and their status/allowlists (read-only)."""
    clusters = list_cluster_agents(db, ctx.workspace_id)
    return {"clusters": clusters, "total": len(clusters)}


@router.get("/{cluster_id}/jobs", dependencies=[VIEWER])
def get_pdlc_cluster_jobs(
    cluster_id: UUID,
    limit: int = Query(default=50, ge=1, le=100),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """List sanitized Cluster Agent job metadata (read-only; never returns ``signed_envelope`` ciphertext)."""
    try:
        jobs = list_cluster_jobs(db, ctx.workspace_id, cluster_id, limit=limit)
    except ClusterAgentError as exc:
        _raise_cluster_http(exc)
    return {"cluster_id": str(cluster_id), "jobs": jobs, "total": len(jobs)}


def _poll_sync(
    db: Session, cluster_id: UUID, auth: Optional[str], ts: Optional[str], sig: Optional[str],
    method: str, path: str, raw_body: bytes, payload: PollClusterJobsRequest,
) -> Dict[str, Any]:
    agent = verify_agent_pop_request(
        db, cluster_id=cluster_id, authorization_header=auth, timestamp_header=ts,
        signature_header=sig, method=method, path=path, raw_body=raw_body, lock=True,
    )
    result = poll_cluster_jobs(db, agent, max_jobs=payload.max_jobs, agent_version=payload.agent_version)
    db.commit()
    return result


@router.post("/{cluster_id}/poll")
async def post_cluster_poll(
    cluster_id: UUID,
    request: Request,
    authorization: Optional[str] = Header(default=None, alias="Authorization"),
    x_automatos_timestamp: Optional[str] = Header(default=None, alias="X-Automatos-Timestamp"),
    x_automatos_pop_signature: Optional[str] = Header(default=None, alias="X-Automatos-Pop-Signature"),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Poll & lease signed jobs for an outbound Cluster Agent (rotating poll credential + Ed25519 PoP)."""
    raw_body = await request.body()
    payload = _parse_json_or_empty(PollClusterJobsRequest, raw_body)
    try:
        return await run_in_threadpool(
            _poll_sync, db, cluster_id, authorization, x_automatos_timestamp,
            x_automatos_pop_signature, request.method, request.url.path, raw_body, payload,
        )
    except ClusterAgentError as exc:
        _raise_cluster_http(exc)


def _report_sync(
    db: Session, cluster_id: UUID, job_id: UUID, auth: Optional[str], ts: Optional[str], sig: Optional[str],
    method: str, path: str, raw_body: bytes, payload: ReportClusterJobRequest,
) -> Dict[str, Any]:
    agent = verify_agent_pop_request(
        db, cluster_id=cluster_id, authorization_header=auth, timestamp_header=ts,
        signature_header=sig, method=method, path=path, raw_body=raw_body, lock=False,
    )
    effective_summary = payload.result_summary if payload.result_summary is not None else (payload.summary or {})
    job_dict = report_cluster_job(db, agent, job_id=job_id, new_status=payload.status, result_summary=effective_summary)
    db.commit()
    return {"job": job_dict}


@router.post("/{cluster_id}/jobs/{job_id}/report")
async def post_cluster_job_report(
    cluster_id: UUID,
    job_id: UUID,
    request: Request,
    authorization: Optional[str] = Header(default=None, alias="Authorization"),
    x_automatos_timestamp: Optional[str] = Header(default=None, alias="X-Automatos-Timestamp"),
    x_automatos_pop_signature: Optional[str] = Header(default=None, alias="X-Automatos-Pop-Signature"),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Report Cluster Agent job execution progress/outcome (purges terminal envelope ciphertext)."""
    raw_body = await request.body()
    try:
        payload = ReportClusterJobRequest.model_validate_json(raw_body)
    except (ValidationError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid job report payload: {exc}") from None
    try:
        return await run_in_threadpool(
            _report_sync, db, cluster_id, job_id, authorization, x_automatos_timestamp,
            x_automatos_pop_signature, request.method, request.url.path, raw_body, payload,
        )
    except ClusterAgentError as exc:
        _raise_cluster_http(exc)


async def _resolve_human_ctx(request: Request) -> RequestContext:
    override = request.app.dependency_overrides.get(get_request_context_hybrid)
    resolver = override if override is not None else get_request_context_hybrid
    sig = inspect.signature(resolver)
    raw = resolver(request) if len(sig.parameters) >= 1 else resolver()
    return await raw if inspect.isawaitable(raw) else raw


def _rotate_as_agent_sync(
    db: Session, cluster_id: UUID, auth: Optional[str], ts: Optional[str], sig: Optional[str],
    method: str, path: str, raw_body: bytes, payload: RotateClusterKeysRequest,
) -> Dict[str, Any]:
    agent = verify_agent_pop_request(
        db, cluster_id=cluster_id, authorization_header=auth, timestamp_header=ts,
        signature_header=sig, method=method, path=path, raw_body=raw_body, lock=True,
    )
    res = rotate_cluster_keys(
        db, agent.workspace_id, cluster_id=agent.id,
        agent_public_key_ed25519=payload.agent_public_key_ed25519,
        secret_encryption_public_key_x25519=payload.secret_encryption_public_key_x25519,
        actor_id=None,
    )
    db.commit()
    return res


def _rotate_as_human_sync(
    db: Session, ctx: RequestContext, cluster_id: UUID, payload: RotateClusterKeysRequest,
) -> Dict[str, Any]:
    person = the_person(db, ctx)
    if person is None:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=only_a_person())
    if not workspace_permission_granted(db, ctx, "workspace:manage"):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="workspace:manage permission required.")
    res = rotate_cluster_keys(
        db, ctx.workspace_id, cluster_id=cluster_id,
        agent_public_key_ed25519=payload.agent_public_key_ed25519,
        secret_encryption_public_key_x25519=payload.secret_encryption_public_key_x25519,
        actor_id=int(person),
    )
    db.commit()
    return res


@router.post("/{cluster_id}/rotate-keys")
async def post_cluster_rotate_keys(
    cluster_id: UUID,
    request: Request,
    authorization: Optional[str] = Header(default=None, alias="Authorization"),
    x_automatos_timestamp: Optional[str] = Header(default=None, alias="X-Automatos-Timestamp"),
    x_automatos_pop_signature: Optional[str] = Header(default=None, alias="X-Automatos-Pop-Signature"),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Rotate Cluster Agent Ed25519/X25519 keys and poll credential (human workspace:manage OR agent PoP)."""
    raw_body = await request.body()
    payload = _parse_json_or_empty(RotateClusterKeysRequest, raw_body)
    is_agent_pop = bool(x_automatos_pop_signature) or (
        isinstance(authorization, str) and POLL_CREDENTIAL_PREFIX in authorization
    )
    try:
        if is_agent_pop:
            return await run_in_threadpool(
                _rotate_as_agent_sync, db, cluster_id, authorization, x_automatos_timestamp,
                x_automatos_pop_signature, request.method, request.url.path, raw_body, payload,
            )
        ctx = await _resolve_human_ctx(request)
        return await run_in_threadpool(_rotate_as_human_sync, db, ctx, cluster_id, payload)
    except ClusterAgentError as exc:
        _raise_cluster_http(exc)


@router.post("/{cluster_id}/revoke", dependencies=[HUMAN, MANAGER])
def post_cluster_revoke(
    cluster_id: UUID,
    person: int = Depends(require_a_person),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Revoke a Cluster Agent, clear all credentials, and expire + purge pending jobs."""
    try:
        cluster = revoke_cluster_agent(db, ctx.workspace_id, cluster_id=cluster_id, actor_id=person)
    except ClusterAgentError as exc:
        _raise_cluster_http(exc)
    db.commit()
    return {"cluster": cluster}
