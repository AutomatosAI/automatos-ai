"""
Enhanced Credentials Management API
===================================

Comprehensive credential management endpoints
Supports credential types, CRUD operations, testing, and audit logging.
"""

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from sqlalchemy.orm import Session
from sqlalchemy import or_
from typing import List, Dict, Any, Optional
from datetime import datetime
import logging
import uuid

from config import config
from core.database.database import get_db
from core.models.credentials import (
    CredentialType,
    Credential,
    CredentialTypeResponse,
    CredentialCreate,
    CredentialUpdate,
    CredentialResponse,
    CredentialTestResponse,
    CredentialAuditLogResponse,
    CredentialUse,
)
from core.credentials.service import (
    CredentialStore,
    CredentialInUseError,
    CredentialNotFoundError,
    CredentialValidationError,
    tagged,
)
from core.credentials.encryption import EncryptionKeyError
from core.credentials.external_sources import (
    ExternalSourceValidationError,
    SOURCE_INTERNAL,
    secret_names_for_external_config,
    split_plain_and_secret_flags,
)
from core.credentials.usage import list_credential_usages
from core.utils.logging_adapter import set_request_id
from core.auth.hybrid import get_request_context_hybrid
from core.auth.dependencies import RequestContext
from core.auth.step_up import require_step_up
from core.auth.workspace_permission import require_workspace_permission

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/credentials", tags=["🔐 Credential Management"])

_SERVER_KEY_REFUSED = "A server key cannot access or mutate workspace credentials. Sign in as a workspace manager."


def _refuse_server_key(ctx: RequestContext = Depends(get_request_context_hybrid)) -> RequestContext:
    if getattr(ctx, "auth_type", None) in ("sdk_key", "api_key"):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=_SERVER_KEY_REFUSED)
    return ctx


NO_KEY = Depends(_refuse_server_key)
STEP_UP = require_step_up(config.STEP_UP_MAX_AGE_MINUTES)
MANAGERS = [NO_KEY, Depends(require_workspace_permission("workspace:manage"))]
MANAGERS_STEP_UP = [NO_KEY, Depends(require_workspace_permission("workspace:manage")), Depends(STEP_UP)]


# ============================================================================
# Dependency Injection
# ============================================================================

def get_credential_store(db: Session = Depends(get_db)) -> CredentialStore:
    """Get credential store instance"""
    return CredentialStore(db)


def get_client_ip(request: Request) -> str:
    """The caller's address (``core.security.client_ip``): ``CLIENT_IP_HEADER`` when the deployment
    names one, else the first X-Forwarded-For hop, else the socket peer."""
    from core.security.client_ip import client_ip

    return client_ip(request)


_FIREBASE_REDACTED_FIELDS = frozenset({
    "service_account_json",
    "access_token",
    "refresh_token",
    "client_secret",
    "private_key",
})
_AWS_AMPLIFY_REDACTED_FIELDS = frozenset({
    "secret_access_key",
    "session_token",
    "aws_secret_access_key",
    "aws_session_token",
})


def _redact_credential_data(cred_type_name: str, data: Dict[str, Any]) -> Dict[str, Any]:
    """Strip write-only private keys and OAuth tokens before returning API responses."""
    if cred_type_name == "oauth2_app_connection":
        from core.credentials.drivers.oauth2_pkce import OAUTH_REDACTED_FIELDS
        return {k: v for k, v in data.items() if k not in OAUTH_REDACTED_FIELDS}
    if cred_type_name == "mtls_client_cert":
        from core.credentials.drivers.mtls import MTLS_REDACTED_FIELDS
        return {k: v for k, v in data.items() if k not in MTLS_REDACTED_FIELDS}
    if cred_type_name == "github_app":
        return {k: v for k, v in data.items() if k != "private_key_pem"}
    if cred_type_name == "google_firebase_hosting":
        return {k: v for k, v in data.items() if k not in _FIREBASE_REDACTED_FIELDS}
    if cred_type_name == "aws_amplify_hosting":
        return {k: v for k, v in data.items() if k not in _AWS_AMPLIFY_REDACTED_FIELDS}
    return data


def _check_credential_workspace(cred, ctx: RequestContext) -> None:
    """Verify credential belongs to the caller's workspace (BOLA protection).

    PRD-195 S7 (P2-14 / auth-identity J4): a row with ``workspace_id IS NULL``
    is **denied for non-admin callers** — it used to pass for EVERY tenant
    (null-permissive hole). System admins and the env-API-key service lane may
    still read globally-seeded rows (G3). 404, not 403 — existence-hiding,
    matching the spine's posture.
    """
    cred_ws = getattr(cred, "workspace_id", None)
    if cred_ws is None:
        from core.auth.roles import caller_is_admin

        if ctx.auth_type == "api_key" or (ctx.user is not None and caller_is_admin(ctx.user)):
            return
        raise HTTPException(status_code=404, detail="Credential not found")
    if str(cred_ws) != str(ctx.workspace_id):
        raise HTTPException(status_code=404, detail="Credential not found")


# ============================================================================
# Credential Type Endpoints
# ============================================================================

@router.get("/types", response_model=List[CredentialTypeResponse])
async def list_credential_types(
    category: Optional[str] = Query(None, description="Filter by category"),
    active_only: bool = Query(True, description="Only active types"),
    addable_only: bool = Query(False, description="Only types offered in the Add list"),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    store: CredentialStore = Depends(get_credential_store)
):
    """
    List all available credential types.
    Returns credential type definitions annotated with their PRD-318 US-303 use group.
    """
    set_request_id(str(uuid.uuid4()))

    try:
        from core.credentials.type_uses import use_group_for_type, workspace_reads_model_keys

        include_models = workspace_reads_model_keys(ctx.workspace_id)
        types = store.list_credential_types(category=category, active_only=active_only)
        responses: List[CredentialTypeResponse] = []
        for cred_type in types:
            item = CredentialTypeResponse.model_validate(cred_type)
            group = use_group_for_type(
                cred_type.name,
                cred_type.schema_definition,
                include_model_keys=include_models,
            )
            if group is not None:
                item.use_group, item.use_group_label = group
                item.offer_in_add = True
            if addable_only and not item.offer_in_add:
                continue
            responses.append(item)
        return responses

    except Exception as e:
        logger.error(f"Failed to list credential types: {e}")
        raise HTTPException(status_code=500, detail="Internal server error") from e


@router.get("/types/categories", response_model=List[str])
async def list_credential_categories(
    ctx: RequestContext = Depends(get_request_context_hybrid),
    store: CredentialStore = Depends(get_credential_store)
):
    """Get list of all credential categories"""
    set_request_id(str(uuid.uuid4()))
    
    try:
        from core.credentials.types import get_all_categories
        return get_all_categories()
    
    except Exception as e:
        logger.error(f"Failed to list categories: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


@router.get("/types/{type_id}", response_model=CredentialTypeResponse)
async def get_credential_type(
    type_id: int,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    store: CredentialStore = Depends(get_credential_store)
):
    """Get a specific credential type with full schema definition"""
    set_request_id(str(uuid.uuid4()))
    
    try:
        cred_type = store.get_credential_type(type_id)
        if not cred_type:
            raise HTTPException(status_code=404, detail="Credential type not found")
        
        return CredentialTypeResponse.model_validate(cred_type)
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to get credential type {type_id}: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


@router.get("/types/by-name/{type_name}", response_model=CredentialTypeResponse)
async def get_credential_type_by_name(
    type_name: str,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    store: CredentialStore = Depends(get_credential_store)
):
    """Get credential type by name (e.g., 'openai_api', 'postgres_credentials')"""
    set_request_id(str(uuid.uuid4()))
    
    try:
        cred_type = store.get_credential_type_by_name(type_name)
        if not cred_type:
            raise HTTPException(status_code=404, detail=f"Credential type '{type_name}' not found")
        
        return CredentialTypeResponse.model_validate(cred_type)
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to get credential type '{type_name}': {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


# ============================================================================
# Credential CRUD Endpoints
# ============================================================================

def _extract_response_field_summary(
    store: CredentialStore,
    cred: Credential,
    cred_type: CredentialType,
    source_kind: str,
    ext_cfg: Optional[Dict[str, Any]],
    include_detail: bool,
) -> tuple[List[str], Dict[str, Any], List[str]]:
    if source_kind != SOURCE_INTERNAL:
        plain_fields = dict((ext_cfg or {}).get("plain_fields") or {})
        secrets_set = secret_names_for_external_config(ext_cfg, cred_type.schema_definition)
        return sorted(set(plain_fields.keys()) | set(secrets_set)), plain_fields, secrets_set
    if include_detail and cred.encrypted_data:
        try:
            decrypted = store.encryption_service.decrypt_dict(cred.encrypted_data)
            plain_fields, secrets_set = split_plain_and_secret_flags(cred_type.schema_definition, decrypted)
            return list(decrypted.keys()), plain_fields, secrets_set
        except Exception:  # noqa: BLE001
            return [], {}, []
    schema_fields = cred_type.schema_definition if isinstance(cred_type.schema_definition, list) else []
    field_names = [f.get("name", "") for f in schema_fields if isinstance(f, dict) and f.get("name")]
    return field_names, {}, []


def _build_credential_response(
    store: CredentialStore,
    cred: Credential,
    cred_type: CredentialType,
    *,
    include_detail: bool = False,
    bridge_result: Any = None,
) -> CredentialResponse:
    """Build CredentialResponse with zero plaintext secret values (PRD-309 D3)."""
    source_kind = getattr(cred, "source_kind", None) or SOURCE_INTERNAL
    ext_cfg = getattr(cred, "external_source_config", None) if source_kind != SOURCE_INTERNAL else None
    field_names, plain_fields, secrets_set = _extract_response_field_summary(
        store, cred, cred_type, source_kind, ext_cfg, include_detail
    )
    used_by = list_credential_usages(store.db, cred.id, cred.workspace_id) if include_detail else []
    from core.credentials.tester import effective_test_state

    eff_status, eff_message = effective_test_state(cred, cred_type.name)

    return CredentialResponse(
        id=cred.id,
        name=cred.name,
        credential_type_id=cred.credential_type_id,
        credential_type_name=cred_type.name,
        credential_type_display_name=cred_type.display_name,
        source_kind=source_kind,
        external_source_config=ext_cfg,
        environment=cred.environment,
        description=cred.description,
        tags=cred.tags or [],
        is_active=cred.is_active,
        expires_at=cred.expires_at,
        last_tested=cred.last_tested,
        test_status=eff_status,
        test_message=eff_message,
        created_by=cred.created_by,
        created_at=cred.created_at,
        updated_at=cred.updated_at,
        has_credentials=True,
        field_names=field_names,
        plain_fields=plain_fields,
        secrets_set=secrets_set,
        used_by=used_by,
        credential_data=None,
        connection_status=bridge_result.status if bridge_result else None,
        connection_id=bridge_result.connection_id if bridge_result else None,
        auth_config_id=bridge_result.auth_config_id if bridge_result else None,
        auth_scheme=bridge_result.auth_scheme if bridge_result else None,
        oauth_redirect_url=bridge_result.oauth_redirect_url if bridge_result else None,
        connection_error=bridge_result.error if bridge_result else None,
    )


@router.post("/", response_model=CredentialResponse, dependencies=MANAGERS_STEP_UP)
def handle_request(
    credential: CredentialCreate,
    request: Request,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    store: CredentialStore = Depends(get_credential_store),
    db: Session = Depends(get_db)
):
    """Create a new credential (internal encrypted or external cloud secret source)."""
    set_request_id(str(uuid.uuid4()))

    try:
        logger.info(f"Creating credential: credential_type_id={credential.credential_type_id}")

        ip_address = get_client_ip(request)
        user_id = getattr(ctx.user, "id", None)

        created_cred = store.create_credential(
            credential_data=credential,
            user_id=user_id,
            ip_address=ip_address,
            workspace_id=ctx.workspace_id,
        )

        cred_type = store.get_credential_type(created_cred.credential_type_id)

        bridge_result = None
        if getattr(created_cred, "source_kind", SOURCE_INTERNAL) == SOURCE_INTERNAL and created_cred.encrypted_data:
            decrypted = store.encryption_service.decrypt_dict(created_cred.encrypted_data)
            bridge_result = store.dispatch_integration_bridge(
                credential_id=created_cred.id,
                workspace_id=ctx.workspace_id,
                credential_type_name=cred_type.name,
                decrypted_data=decrypted,
            )

        return _build_credential_response(
            store, created_cred, cred_type, include_detail=True, bridge_result=bridge_result
        )
    
    except ExternalSourceValidationError as e:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(e)) from e
    except CredentialValidationError as e:
        logger.error(f"Credential validation error during creation: {e}", exc_info=True)
        raise HTTPException(status_code=400, detail=str(e)) from e
    except EncryptionKeyError as e:
        logger.error(f"Encryption error during credential creation: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Encryption error")
    except Exception as e:
        logger.error(f"Failed to create credential: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Failed to create credential")


def _get_item_query(db, ctx, credential_type_id, environment, active_only, search, tags):
    """Workspace-scoped credential query with the list filters applied."""
    # Build query
    query = db.query(Credential).filter(Credential.workspace_id == ctx.workspace_id)
    
    # Apply filters
    if credential_type_id:
        query = query.filter(Credential.credential_type_id == credential_type_id)
    if environment:
        query = query.filter(Credential.environment == environment)
    if active_only:
        query = query.filter(Credential.is_active == True)
    if search:
        search_pattern = f"%{search}%"
        query = query.filter(
            or_(
                Credential.name.ilike(search_pattern),
                Credential.description.ilike(search_pattern)
            )
        )
    if tags:
        tag_list = tags.split(',')
        for tag in tag_list:
            query = query.filter(tagged(tag))
    return query


def _get_item_response(store, cred):
    """Build one list entry from a credential row (values are never returned)."""
    cred_type = store.get_credential_type(cred.credential_type_id)
    return _build_credential_response(store, cred, cred_type, include_detail=False)


@router.get("/", dependencies=MANAGERS)
def get_item(
    ctx: RequestContext = Depends(get_request_context_hybrid), 
    credential_type_id: Optional[int] = Query(None, description="Filter by type"),
    environment: Optional[str] = Query(None, description="Filter by environment"),
    active_only: bool = Query(True, description="Only active credentials"),
    tags: Optional[str] = Query(None, description="Filter by tags (comma-separated)"),
    search: Optional[str] = Query(None, description="Search in name or description"),
    skip: int = Query(0, ge=0, description="Number of items to skip (for pagination)"),
    limit: int = Query(20, ge=1, le=100, description="Number of items per page"),
    store: CredentialStore = Depends(get_credential_store),
    db: Session = Depends(get_db)
):
    """
    List all credentials with pagination (values are NEVER returned for security).
    Returns metadata only - use resolve endpoint to get actual values.
    
    PRD-20: Now with pagination support for 400+ credentials!
    """
    set_request_id(str(uuid.uuid4()))
    
    try:
        query = _get_item_query(
            db, ctx, credential_type_id, environment, active_only, search, tags
        )

        # Get total count before pagination
        total = query.count()
        
        # Apply pagination
        credentials = query.order_by(Credential.name).offset(skip).limit(limit).all()
        
        # Calculate pagination metadata
        pages = (total + limit - 1) // limit
        
        responses = [_get_item_response(store, cred) for cred in credentials]

        # Return paginated response
        return {
            "items": responses,
            "total": total,
            "skip": skip,
            "limit": limit,
            "pages": pages,
            "current_page": (skip // limit) + 1 if limit > 0 else 1
        }
    
    except Exception as e:
        logger.error(f"Failed to list credentials: {e}")
        raise HTTPException(status_code=500, detail="Failed to list credentials")


# Static GET routes must be registered before "/{credential_id}", otherwise
# Starlette matches "health" / "stats" as a credential id and returns 422.

@router.get("/health")
async def credentials_health(ctx: RequestContext = Depends(get_request_context_hybrid)):
    """Health check for credentials service"""
    from core.credentials.encryption import get_encryption_service

    try:
        get_encryption_service()

        return {
            "status": "healthy",
            "service": "credentials",
            "encryption": {
                "status": "active",
            },
            "timestamp": datetime.utcnow().isoformat()
        }
    except Exception:
        logger.exception("Credentials health check failed")
        return {
            "status": "unhealthy",
            "timestamp": datetime.utcnow().isoformat()
        }


@router.get("/stats", dependencies=MANAGERS)
def get_credential_stats(
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db)
):
    """Get credential system statistics"""
    set_request_id(str(uuid.uuid4()))
    
    try:
        from sqlalchemy import func
        
        total_types = db.query(func.count(CredentialType.id)).scalar()
        active_types = db.query(func.count(CredentialType.id)).filter(
            CredentialType.is_active == True
        ).scalar()
        
        total_creds = db.query(func.count(Credential.id)).filter(
            Credential.workspace_id == ctx.workspace_id
        ).scalar()
        active_creds = db.query(func.count(Credential.id)).filter(
            Credential.is_active == True,
            Credential.workspace_id == ctx.workspace_id
        ).scalar()

        by_env = db.query(
            Credential.environment,
            func.count(Credential.id)
        ).filter(
            Credential.workspace_id == ctx.workspace_id
        ).group_by(Credential.environment).all()

        by_type = db.query(
            CredentialType.display_name,
            func.count(Credential.id)
        ).join(Credential).filter(
            Credential.workspace_id == ctx.workspace_id
        ).group_by(CredentialType.display_name).all()
        
        return {
            "credential_types": {
                "total": total_types,
                "active": active_types
            },
            "credentials": {
                "total": total_creds,
                "active": active_creds,
                "by_environment": {env: count for env, count in by_env},
                "by_type": {type_name: count for type_name, count in by_type}
            },
            "timestamp": datetime.utcnow().isoformat()
        }
    
    except Exception as e:
        logger.exception("Failed to get credential stats")
        raise HTTPException(status_code=500, detail="Internal server error") from e


@router.get("/{credential_id}", response_model=CredentialResponse, dependencies=MANAGERS)
async def get_credential(
    credential_id: int,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    store: CredentialStore = Depends(get_credential_store)
):
    """Get credential metadata, non-secret plain fields, secret-set flags, and used_by (zero secret readback)."""
    set_request_id(str(uuid.uuid4()))

    try:
        cred = store.get_credential(credential_id)
        if not cred:
            raise HTTPException(status_code=404, detail="Credential not found")

        _check_credential_workspace(cred, ctx)
        cred_type = store.get_credential_type(cred.credential_type_id)
        return _build_credential_response(store, cred, cred_type, include_detail=True)

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to get credential {credential_id}: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


@router.put("/{credential_id}", response_model=CredentialResponse, dependencies=MANAGERS_STEP_UP)
async def update_credential(
    credential_id: int,
    update_data: CredentialUpdate,
    request: Request,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    store: CredentialStore = Depends(get_credential_store)
):
    """Update an existing credential (server-side partial merge for internal_encrypted)."""
    set_request_id(str(uuid.uuid4()))

    try:
        existing = store.get_credential(credential_id)
        if not existing:
            raise HTTPException(status_code=404, detail="Credential not found")
        _check_credential_workspace(existing, ctx)

        ip_address = get_client_ip(request)
        user_id = getattr(ctx.user, "id", None)

        updated_cred = store.update_credential(
            credential_id=credential_id,
            update_data=update_data,
            user_id=user_id,
            ip_address=ip_address
        )
        
        cred_type = store.get_credential_type(updated_cred.credential_type_id)

        bridge_result = None
        if (
            update_data.credential_data is not None
            and getattr(updated_cred, "source_kind", SOURCE_INTERNAL) == SOURCE_INTERNAL
            and updated_cred.encrypted_data
        ):
            try:
                decrypted = store.encryption_service.decrypt_dict(updated_cred.encrypted_data)
            except Exception:  # noqa: BLE001
                decrypted = {}
            if decrypted:
                bridge_result = store.dispatch_integration_bridge(
                    credential_id=updated_cred.id,
                    workspace_id=ctx.workspace_id,
                    credential_type_name=cred_type.name,
                    decrypted_data=decrypted,
                )

        return _build_credential_response(
            store, updated_cred, cred_type, include_detail=True, bridge_result=bridge_result
        )
    
    except HTTPException:
        raise
    except CredentialNotFoundError as e:
        logger.error(f"Credential {credential_id} not found during update: {e}", exc_info=True)
        raise HTTPException(status_code=404, detail="Credential not found")
    except ExternalSourceValidationError as e:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(e)) from e
    except CredentialValidationError as e:
        logger.error(f"Credential validation error during update of {credential_id}: {e}", exc_info=True)
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        logger.error(f"Failed to update credential {credential_id}: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Internal server error")


def _delete_conflict_message(used_by: List[CredentialUse]) -> str:
    """User-facing 409 conflict explanation tailored to the referencing resource kinds."""
    if any(u.kind == "database_knowledge" for u in used_by):
        return (
            "This credential is used by a database source. Deleting it permanently deletes "
            "that database source and its metrics, dimensions, saved query templates, "
            "training examples, benchmark results and query history, and detaches any other connections."
        )
    if any(u.kind == "telemetry_datasource" for u in used_by):
        return (
            "This credential is used by a telemetry datasource. Deleting it detaches that "
            "datasource and blanks only the dashboard tiles that use it."
        )
    return "This credential is currently used by active connections. Confirm again to detach them and delete it."


@router.delete("/{credential_id}", dependencies=MANAGERS_STEP_UP)
def delete_credential(
    credential_id: int,
    request: Request,
    force: bool = Query(False, description="Detach referencing integrations/datasources before deleting"),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    store: CredentialStore = Depends(get_credential_store),
    db: Session = Depends(get_db)
):
    """Securely delete a credential; returns 409 Conflict listing used_by unless force=true."""
    set_request_id(str(uuid.uuid4()))

    try:
        existing = store.get_credential(credential_id)
        if not existing:
            raise HTTPException(status_code=404, detail="Credential not found")
        _check_credential_workspace(existing, ctx)

        ip_address = get_client_ip(request)
        user_id = getattr(ctx.user, "id", None)

        store.delete_credential(
            credential_id=credential_id,
            user_id=user_id,
            ip_address=ip_address,
            force=force,
        )
        
        return {"message": "Credential deleted successfully", "credential_id": credential_id}
    
    except HTTPException:
        raise
    except CredentialInUseError as e:
        msg = _delete_conflict_message(e.used_by)
        has_db_knowledge = any(u.kind == "database_knowledge" for u in e.used_by)
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "message": msg,
                "used_by": [u.model_dump() for u in e.used_by],
                "destructive_cascade": has_db_knowledge,
            },
        ) from e
    except CredentialNotFoundError as e:
        logger.error(f"Credential {credential_id} not found during deletion: {e}", exc_info=True)
        raise HTTPException(status_code=404, detail="Credential not found")
    except Exception as e:
        logger.error(f"Failed to delete credential {credential_id}: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Internal server error")


# ============================================================================
# Credential Testing
# ============================================================================

@router.post("/{credential_id}/test", response_model=CredentialTestResponse, dependencies=MANAGERS)
async def test_credential(
    credential_id: int,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    store: CredentialStore = Depends(get_credential_store)
):
    """Test a credential (internal or external secret source) without returning secret values."""
    set_request_id(str(uuid.uuid4()))

    try:
        existing = store.get_credential(credential_id)
        if not existing:
            raise HTTPException(status_code=404, detail="Credential not found")
        _check_credential_workspace(existing, ctx)

        user_id = getattr(ctx.user, "id", None)
        result = await store.test_credential(credential_id=credential_id, user_id=user_id)
        return result
    
    except HTTPException:
        raise
    except CredentialNotFoundError as e:
        logger.error(f"Credential {credential_id} not found during test: {e}", exc_info=True)
        raise HTTPException(status_code=404, detail="Credential not found")
    except Exception as e:
        logger.error(f"Failed to test credential {credential_id}: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Internal server error")


# ============================================================================
# Audit Logs (Workspace-Scoped — PRD-309 D3/D8)
# ============================================================================

@router.get("/audit/logs", response_model=List[CredentialAuditLogResponse], dependencies=MANAGERS)
async def get_audit_logs(
    credential_id: Optional[int] = Query(None),
    action: Optional[str] = Query(None),
    limit: int = Query(100, ge=1, le=1000),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    store: CredentialStore = Depends(get_credential_store)
):
    """Get workspace-scoped credential audit logs with filtering."""
    set_request_id(str(uuid.uuid4()))

    try:
        logs = store.get_audit_logs(
            credential_id=credential_id,
            action=action,
            workspace_id=ctx.workspace_id,
            limit=limit,
        )
        return [
            CredentialAuditLogResponse(
                id=log.id,
                credential_id=str(log.credential_id) if log.credential_id is not None else None,
                workspace_id=str(log.workspace_id) if log.workspace_id is not None else None,
                tool_id=None,
                action=log.action,
                user_id=log.user_id,
                actor_hash=getattr(log, "actor_hash", None),
                ip_address=log.ip_address,
                success=log.success,
                error_message=log.error_message,
                details=log.audit_metadata,
                created_at=log.created_at,
            )
            for log in logs
        ]
    
    except Exception as e:
        logger.error(f"Failed to get audit logs: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


# ============================================================================
# Utility Endpoints
# ============================================================================

@router.post("/cache/clear", dependencies=MANAGERS_STEP_UP)
async def clear_credential_cache(
    credential_name: Optional[str] = Query(None, description="Specific credential to clear"),
    ctx: RequestContext = Depends(get_request_context_hybrid)
):
    """Clear credential cache strictly for the caller's workspace."""
    set_request_id(str(uuid.uuid4()))
    
    try:
        from core.credentials.resolver import get_credential_resolver
        resolver = get_credential_resolver()
        resolver.clear_cache(credential_name, workspace_id=ctx.workspace_id)
        
        return {
            "message": f"Cache cleared for {credential_name if credential_name else 'workspace credentials'}",
            "timestamp": datetime.utcnow().isoformat()
        }
    except Exception as e:
        logger.error(f"Failed to clear cache: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")
