"""PRD-327 Wave 1 & Wave 2: Unified PDLC Deploy Targets REST API.

Routes (NO_KEY refuses api_key/sdk_key while allowing local/open operators, matching api/credentials.py):
  - ``GET  /api/v1/pdlc/deploy-targets``                                     (NO_KEY + playbooks:read + is_pdlc_enabled)
  - ``GET  /api/v1/pdlc/deploy-targets/aws-amplify/setup-meta``              (NO_KEY + workspace:manage + is_pdlc_enabled)
  - ``GET  /api/v1/pdlc/deploy-targets/aws-amplify/cloudformation-template`` (NO_KEY + workspace:manage + is_pdlc_enabled)
  - ``GET  /api/v1/pdlc/deploy-targets/{target_id}/custom-domain``           (NO_KEY + playbooks:read + is_pdlc_enabled)
  - ``POST /api/v1/pdlc/deploy-targets/{target_id}/probe``                   (NO_KEY + workspace:manage + is_pdlc_enabled)
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import PlainTextResponse
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from api.credentials import NO_KEY
from core.auth.dependencies import RequestContext
from core.auth.hybrid import get_request_context_hybrid
from core.auth.workspace_permission import require_workspace_permission
from core.credentials.resolver import resolve_credential_row_sync
from core.database.database import get_db
from core.models.credentials import Credential, CredentialType
from services.deploy_targets.aws_amplify_auth import (
    DEFAULT_AWS_REGION,
    build_cfn_quick_create_url,
    derive_workspace_external_id,
    load_cfn_template_yaml,
)
from services.deploy_targets.aws_amplify_errors import AwsAmplifyHostingError
from services.deploy_targets.aws_amplify_hosting import AWS_AMPLIFY_PROVIDER_ID, AwsAmplifyHostingProvider
from services.deploy_targets.protocol import VALID_DEPLOY_TARGET_KINDS
from services.deploy_targets.registry import (
    get_hosting_provider,
    list_provider_descriptors,
    list_workspace_deploy_targets,
    probe_workspace_deploy_target,
)
from services.pdlc.prove_pr import is_pdlc_enabled

router = APIRouter(prefix="/api/v1/pdlc/deploy-targets", tags=["pdlc-deploy-targets"])

VIEWER = Depends(require_workspace_permission("playbooks:read"))
MANAGER = Depends(require_workspace_permission("workspace:manage"))

_CFN_TEMPLATE_DOWNLOAD_URL = "/api/v1/pdlc/deploy-targets/aws-amplify/cloudformation-template"


def _require_pdlc_enabled(db: Session, workspace_id: UUID) -> None:
    if not is_pdlc_enabled(db, workspace_id):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="PDLC is not enabled for this workspace. Enable the PDLC module or coding sandboxes first.",
        )


def _fetch_amplify_cred_sync(
    db: Session, workspace_id: UUID, raw_target_id: str
) -> Optional[Tuple[int, Dict[str, Any]]]:
    cleaned = str(raw_target_id or "").strip()
    if not cleaned.isdigit() or int(cleaned) <= 0:
        return None
    row = (
        db.query(Credential, CredentialType.name)
        .join(CredentialType, CredentialType.id == Credential.credential_type_id)
        .filter(
            Credential.id == int(cleaned),
            Credential.workspace_id == workspace_id,
            Credential.is_active.is_(True),
            CredentialType.name == AWS_AMPLIFY_PROVIDER_ID,
        )
        .first()
    )
    if row is None:
        return None
    cred = row[0]
    cred_data = resolve_credential_row_sync(db, cred, service_name="pdlc_custom_domain")
    return int(cred.id), dict(cred_data)


@router.get("", dependencies=[NO_KEY, VIEWER])
def get_pdlc_deploy_targets(
    provider: Optional[str] = Query(default=None, max_length=64),
    kind: Optional[str] = Query(default=None, max_length=32),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """List all connected workspace deploy targets (cloud hosting + cluster agents) and provider catalog."""
    _require_pdlc_enabled(db, ctx.workspace_id)
    clean_kind = str(kind or "").strip().lower() or None
    if clean_kind is not None and clean_kind not in VALID_DEPLOY_TARGET_KINDS:
        allowed = ", ".join(sorted(VALID_DEPLOY_TARGET_KINDS))
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid kind '{kind}'. Expected one of: {allowed}.",
        )
    targets = list_workspace_deploy_targets(
        db,
        ctx.workspace_id,
        provider=provider,
        kind=clean_kind,
    )
    providers = list_provider_descriptors()
    return {
        "targets": [t.to_dict() for t in targets],
        "providers": [p.to_dict() for p in providers],
    }


@router.get("/aws-amplify/setup-meta", dependencies=[NO_KEY, MANAGER])
def get_aws_amplify_setup_meta(
    region: Optional[str] = Query(default=None, max_length=32),
    app_name: str = Query(default="automatos-site", max_length=64),
    existing_app_id: Optional[str] = Query(default=None, max_length=32),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Return workspace-specific AWS Amplify CloudFormation Quick-Create & CLI setup metadata."""
    _require_pdlc_enabled(db, ctx.workspace_id)
    try:
        external_id = derive_workspace_external_id(ctx.workspace_id)
        meta = build_cfn_quick_create_url(
            region or DEFAULT_AWS_REGION,
            external_id,
            app_name=app_name,
            existing_app_id=existing_app_id,
        )
    except AwsAmplifyHostingError as exc:
        raise HTTPException(status_code=exc.status_code or 400, detail=exc.user_message) from exc
    return {
        "provider": AWS_AMPLIFY_PROVIDER_ID,
        "external_id": external_id,
        "quick_create_available": meta["quick_create_available"],
        "quick_create_url": meta["quick_create_url"],
        "default_region": meta["default_region"],
        "recommended_regions": meta["recommended_regions"],
        "template_download_url": _CFN_TEMPLATE_DOWNLOAD_URL,
        "cli_deploy_command": meta["cli_deploy_command"],
    }


@router.get("/aws-amplify/cloudformation-template", dependencies=[NO_KEY, MANAGER])
def get_aws_amplify_cfn_template(
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> PlainTextResponse:
    """Download the least-privilege Automatos AWS Amplify CloudFormation YAML template."""
    _require_pdlc_enabled(db, ctx.workspace_id)
    try:
        yaml_text = load_cfn_template_yaml()
    except AwsAmplifyHostingError as exc:
        raise HTTPException(status_code=exc.status_code or 500, detail=exc.user_message) from exc
    return PlainTextResponse(
        content=yaml_text,
        media_type="text/yaml",
        headers={"Content-Disposition": 'attachment; filename="automatos-amplify-deploy-target.yaml"'},
    )


@router.get("/{target_id}/custom-domain", dependencies=[NO_KEY, VIEWER])
async def get_pdlc_deploy_target_custom_domain(
    target_id: str,
    domain_name: Optional[str] = Query(default=None, max_length=255),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Fetch copyable ACM verification and subdomain CNAME records for an AWS Amplify target."""
    enabled = await run_in_threadpool(is_pdlc_enabled, db, ctx.workspace_id)
    if not enabled:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="PDLC is not enabled for this workspace. Enable the PDLC module or coding sandboxes first.",
        )
    try:
        fetched = await run_in_threadpool(_fetch_amplify_cred_sync, db, ctx.workspace_id, target_id)
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc)) from exc
    if fetched is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="AWS Amplify deploy target not found in this workspace.",
        )
    cred_id, cred_data = fetched
    provider = get_hosting_provider(AWS_AMPLIFY_PROVIDER_ID)
    if not isinstance(provider, AwsAmplifyHostingProvider):
        provider = AwsAmplifyHostingProvider()
    try:
        info = await provider.get_custom_domain_cnames(
            cred_data, domain_name=domain_name, workspace_id=ctx.workspace_id
        )
    except AwsAmplifyHostingError as exc:
        raise HTTPException(status_code=exc.status_code or 400, detail=exc.user_message) from exc
    return {
        "target_id": str(cred_id),
        "domain_name": info["domain_name"],
        "domain_status": info["domain_status"],
        "records": info["records"],
    }


@router.post("/{target_id}/probe", dependencies=[NO_KEY, MANAGER])
async def post_pdlc_deploy_target_probe(
    target_id: str,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Run a live connectivity probe for a cloud hosting target or return Cluster Agent heartbeat status."""
    enabled = await run_in_threadpool(is_pdlc_enabled, db, ctx.workspace_id)
    if not enabled:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="PDLC is not enabled for this workspace. Enable the PDLC module or coding sandboxes first.",
        )
    result = await probe_workspace_deploy_target(db, ctx.workspace_id, target_id)
    if result is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Deploy target not found in this workspace.",
        )
    return result.to_dict()
