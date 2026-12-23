"""
SDK API Key Management Endpoints (PRD-37)
==========================================

CRUD endpoints for workspace SDK API keys (public / server).
Keys are shown in full exactly once on creation, then only as masked prefixes.
"""

import logging
from datetime import datetime
from typing import Dict, List, Optional
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, ConfigDict, Field, field_validator
from sqlalchemy.orm import Session

from core.auth.dependencies import RequestContext
from core.auth.principal import resolve_user_pk
from core.auth.workspace_permission import require_workspace_permission
from core.auth.step_up import require_step_up
from core.auth.hybrid import get_request_context_hybrid
from core.auth.scopes import AUDIT_READ, VALID_PERMISSIONS
from core.database.database import get_db
from core.services.api_key_service import (
    ApiKeyService,
    KeyTakesNoModelList,
    ModuleKeyListRefused,
    ModuleKeyRevokeRefused,
)
from services.key_scope_choices import KeyScopeChoices, key_scope_choices
from config import config

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/api-keys", tags=["API Keys"])

# PRD-261 A-07f (Gerard D1-d, #1157): a new SDK key is a standing credential for this
# workspace, so in SaaS minting one needs a sign-in from the last STEP_UP_MAX_AGE_MINUTES
# minutes (core/auth/step_up.py; the local edition passes), after the permission gate.
# Theme code runs in the page as the signed-in user; this stops it minting a key silently.
# A key or anonymous caller cannot reverify, so in SaaS it is refused (step_up_unavailable).
STEP_UP = require_step_up(config.STEP_UP_MAX_AGE_MINUTES)

# The scopes a key can be given: core/auth/scopes.py VALID_PERMISSIONS, imported above (PRD-288: the
# module host reads the same list, and a service never imports an api module).


# ── Pydantic schemas ─────────────────────────────────────────────────


IP_ALLOWLIST_REFUSAL = (
    "allowed_ips is not supported yet: a key's IP allow-list is not enforced. "
    "Leave it out, and keep the key secret on your own server."
)


ModelAllowList = Optional[List[Dict[str, str]]]


def checked_model_allow_list(v: ModelAllowList) -> ModelAllowList:
    """A key's ``model_allow_list`` takes the shape an agent's ``configuration.model_allow_list`` takes: a list of
    ``{"provider": ..., "model_id": ...}``. The one check for the create body and the update body."""
    from consumers.chatbot.lean_request import MODEL_ALLOW_LIST_KEY, allow_list_errors

    errors = allow_list_errors({MODEL_ALLOW_LIST_KEY: v}) if v is not None else []
    if errors:
        raise ValueError("; ".join(errors))
    return v


class ApiKeyCreateRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=255, description="Human-readable key name")
    key_type: str = Field("server", description="'public' or 'server'")
    permissions: List[str] = Field(default_factory=list, description="Granted permission scopes")
    allowed_domains: Optional[List[str]] = Field(None, description="Origins allowed (required for public keys)")
    allowed_ips: Optional[List[str]] = Field(
        None, description="Not supported yet: a key's IP allow-list is not enforced, so a non-empty list is refused"
    )
    rate_limit_requests: Optional[int] = Field(None, ge=1, description="Max requests per minute")
    rate_limit_tokens: Optional[int] = Field(None, ge=1, description="Max tokens per minute")
    default_agent_id: Optional[int] = Field(None, description="Lock this key to a specific agent ID")
    team: Optional[str] = Field(None, max_length=100, description="Lock this key to a specific team for document scoping")
    expires_at: Optional[datetime] = Field(None, description="Expiration timestamp (UTC)")
    model_allow_list: Optional[List[Dict[str, str]]] = Field(None, description=(
        "PRD-274: models a request through this key may ask a lean agent for, as [{provider, model_id}]; "
        "each must be on the agent's own list too"))

    @field_validator("model_allow_list")
    @classmethod
    def validate_model_allow_list(cls, v: ModelAllowList) -> ModelAllowList:
        """The same shape an agent's ``configuration.model_allow_list`` takes."""
        return checked_model_allow_list(v)

    @field_validator("key_type")
    @classmethod
    def validate_key_type(cls, v: str) -> str:
        if v not in ("public", "server"):
            raise ValueError("key_type must be 'public' or 'server'")
        return v

    @field_validator("allowed_ips")
    @classmethod
    def refuse_allowed_ips(cls, v: Optional[List[str]]) -> Optional[List[str]]:
        """A key's IP allow-list is not enforced yet, so one is never accepted: a key that
        claimed to work only from listed addresses would work from anywhere."""
        if v:
            raise ValueError(IP_ALLOWLIST_REFUSAL)
        return v

    @field_validator("permissions")
    @classmethod
    def validate_permissions(cls, v: List[str]) -> List[str]:
        invalid = [p for p in v if p not in VALID_PERMISSIONS]
        if invalid:
            raise ValueError(f"Invalid permissions: {invalid}. Valid: {VALID_PERMISSIONS}")
        if AUDIT_READ in v and set(v) != {AUDIT_READ}:  # PRD-313 US-401
            raise ValueError(f"A key with {AUDIT_READ} can have no other scope. Make another key for the others")
        return v


class ApiKeyModelListUpdate(BaseModel):
    """PRD-287 US-408: a server key's model allow-list, and nothing else. A list replaces it; null (or an empty
    list) clears it. Any other field is refused, so this body can never change a key's scopes, name, type or
    expiry."""

    model_config = ConfigDict(extra="forbid")

    model_allow_list: ModelAllowList = Field(..., description=(
        "Models a request through this key may ask a lean agent for, as [{provider, model_id}]; null clears it"))

    @field_validator("model_allow_list")
    @classmethod
    def validate_model_allow_list(cls, v: ModelAllowList) -> ModelAllowList:
        """The create body's check (``checked_model_allow_list``)."""
        return checked_model_allow_list(v)


class ApiKeyCreateResponse(BaseModel):
    id: str
    name: str
    key: str = Field(..., description="Full API key — shown only on creation")
    key_type: str
    permissions: List[str]
    allowed_domains: Optional[List[str]] = None
    allowed_ips: Optional[List[str]] = None
    rate_limit_requests: Optional[int] = None
    rate_limit_tokens: Optional[int] = None
    default_agent_id: Optional[int] = None
    team: Optional[str] = None
    model_allow_list: Optional[List[Dict[str, str]]] = None
    expires_at: Optional[datetime] = None
    created_at: Optional[datetime] = None


class ApiKeyListItem(BaseModel):
    """One key as the list shows it: masked, with the module it belongs to (PRD-288), if any."""

    id: str
    name: str
    key_prefix: str = Field(..., description="Masked key prefix")
    key_type: str
    permissions: List[str]
    allowed_domains: Optional[List[str]] = None
    allowed_ips: Optional[List[str]] = None
    rate_limit_requests: Optional[int] = None
    rate_limit_tokens: Optional[int] = None
    default_agent_id: Optional[int] = None
    team: Optional[str] = None
    expires_at: Optional[datetime] = None
    created_at: Optional[datetime] = None
    last_used_at: Optional[datetime] = None
    is_active: Optional[bool] = None
    module_id: Optional[str] = Field(None, description="The module this key belongs to (PRD-288), or null")
    model_allow_list: Optional[List[Dict[str, str]]] = Field(None, description=(
        "PRD-287 US-408: the models a request through this key may name, as [{provider, model_id}]; null: none"))


class RevokeResponse(BaseModel):
    detail: str


# ── Endpoints ─────────────────────────────────────────────────────────


@router.post(
    "",
    response_model=ApiKeyCreateResponse,
    status_code=201,
    dependencies=[Depends(require_workspace_permission("workspace:manage")), Depends(STEP_UP)],
)
def create_api_key(
    body: ApiKeyCreateRequest,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """Create a new SDK API key for the workspace. The full key is returned only once."""
    if not ctx.workspace_id:
        raise HTTPException(400, "Workspace context required")

    # Public keys must declare allowed origins
    if body.key_type == "public":
        if not body.allowed_domains:
            raise HTTPException(
                422,
                "Public keys require a non-empty allowed_domains list",
            )

    # F149: a key is locked only to one of this workspace's agents.
    if body.default_agent_id is not None:
        from core.security.workspace_scope import agent_in_workspace

        if not agent_in_workspace(db, body.default_agent_id, ctx.workspace_id):
            raise HTTPException(400, "default_agent_id is not an agent of this workspace")

    result = ApiKeyService.create_api_key(
        db=db,
        workspace_id=ctx.workspace_id,
        name=body.name,
        key_type=body.key_type,
        permissions=body.permissions,
        allowed_domains=body.allowed_domains,
        rate_limit_requests=body.rate_limit_requests,
        rate_limit_tokens=body.rate_limit_tokens,
        default_agent_id=body.default_agent_id,
        team=body.team,
        expires_at=body.expires_at,
        model_allow_list=body.model_allow_list,
        minted_by_user_id=resolve_user_pk(db, ctx),  # PRD-300 §5.4: answerable for what the key saves
    )

    logger.info(
        "SDK API key created name=%s type=%s workspace=%s",
        body.name,
        body.key_type,
        ctx.workspace_id,
    )
    return ApiKeyCreateResponse(**result)


@router.get("", response_model=List[ApiKeyListItem])
def list_api_keys(
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """List all SDK API keys for the workspace (keys are masked)."""
    if not ctx.workspace_id:
        raise HTTPException(400, "Workspace context required")

    keys = ApiKeyService.list_api_keys(db=db, workspace_id=ctx.workspace_id)
    return [ApiKeyListItem(**k) for k in keys]


@router.get("/scopes", response_model=KeyScopeChoices)
def list_key_scope_choices(ctx: RequestContext = Depends(get_request_context_hybrid)) -> KeyScopeChoices:
    """PRD-299 US-204: what the key screen offers a server key: its scopes by category, the actions each opens
    over MCP, the "read everything" and "read and write" choices, and whether the MCP route is on. Called by
    whoever may list the keys; built from core's own lists on every call (services/key_scope_choices.py)."""
    if not ctx.workspace_id:
        raise HTTPException(400, "Workspace context required")
    return key_scope_choices()


@router.delete("/{key_id}", response_model=RevokeResponse, dependencies=[Depends(require_workspace_permission("workspace:manage"))])
def revoke_api_key(
    key_id: UUID,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> RevokeResponse:
    """Revoke (deactivate) an SDK API key. A module's key is 409: switching its module off revokes it."""
    if not ctx.workspace_id:
        raise HTTPException(400, "Workspace context required")

    try:
        revoked = ApiKeyService.revoke_api_key(db=db, key_id=key_id, workspace_id=ctx.workspace_id)
    except ModuleKeyRevokeRefused as refused:  # PRD-288 D17: switching the module off revokes it
        raise HTTPException(409, refused.message) from None
    if not revoked:
        raise HTTPException(404, "API key not found")

    logger.info("SDK API key revoked key_id=%s workspace=%s", key_id, ctx.workspace_id)
    return RevokeResponse(detail="API key revoked")


@router.patch(
    "/{key_id}",
    response_model=ApiKeyListItem,
    dependencies=[Depends(require_workspace_permission("workspace:manage")), Depends(STEP_UP)],
)
def update_api_key_model_list(
    key_id: UUID,
    body: ApiKeyModelListUpdate,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> ApiKeyListItem:
    """PRD-287 US-408: replace a server key's model allow-list (null clears it). Gated as creating a key is: the
    list widens what a standing credential may ask for. Another workspace's key, a revoked key and an unknown id
    are the same 404; a key that is not a server key is 422; a module's key is 409. Nothing else on the key changes."""
    if not ctx.workspace_id:
        raise HTTPException(400, "Workspace context required")

    try:
        updated = ApiKeyService.set_model_allow_list(
            db=db, key_id=key_id, workspace_id=ctx.workspace_id, model_allow_list=body.model_allow_list,
        )
    except KeyTakesNoModelList as refused:
        raise HTTPException(422, refused.message) from None
    except ModuleKeyListRefused as refused:  # PRD-288 D17: the module sets its key's list, as it revokes it
        raise HTTPException(409, refused.message) from None
    if updated is None:
        raise HTTPException(404, "API key not found")

    logger.info(
        "SDK API key model allow-list set key_id=%s workspace=%s by=%s models=%d",
        key_id,
        ctx.workspace_id,
        getattr(getattr(ctx, "user", None), "id", None),
        len(updated["model_allow_list"] or []),
    )
    return ApiKeyListItem(**updated)
