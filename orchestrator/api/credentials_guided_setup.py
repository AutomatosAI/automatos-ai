"""Track B (IDEA-068): Direct browser-to-vault guided setup routes (zero-secret chat).

The ``setup_connection@1`` inline A2UI card posts directly here — never through chat messages or
LLM prompts. Enforces ``MANAGERS_STEP_UP`` (no server key, ``workspace:manage``, step-up auth),
SSRF validation on URL fields (including Enterprise ``plain_fields``), Fernet encryption for
``source_kind="internal_encrypted"``, and Enterprise ``PRD-309`` Vault-Ref storage
(``encrypted_data=None``) for external secret sources.
"""
from __future__ import annotations

import logging
from datetime import datetime
from typing import Any, Dict, List, Literal, Optional
from urllib.parse import urlparse
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel, Field
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from api.credentials import MANAGERS_STEP_UP, NO_KEY, get_client_ip, get_credential_store
from core import editions
from core.auth.dependencies import RequestContext
from core.auth.hybrid import get_request_context_hybrid
from core.auth.workspace_permission import require_workspace_permission, workspace_permission_granted
from core.credentials.encryption import EncryptionKeyError
from core.credentials.external_sources import (
    SOURCE_INTERNAL,
    ExternalSourceValidationError,
    validate_external_source_config,
)
from core.credentials.resolver import get_credential_resolver
from core.credentials.service import CredentialStore, CredentialValidationError
from core.database.database import get_db
from core.models.credentials import Credential, CredentialCreate, CredentialType
from core.security.url_validator import blocked_network_for
from core.security.web_access import resolve_outbound
from core.workspaces.audit import AuditService
from modules.tools.execution.refusal_masking import masked_name
from modules.tools.execution.setup_card import (
    SETUP_MANIFESTS,
    SetupManifest,
    normalize_credential_type,
    sanitize_slot_name,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/credentials/guided-setup", tags=["credentials-guided-setup"])
VIEWERS = [NO_KEY, Depends(require_workspace_permission("playbooks:read"))]

_BLOCKED_HOSTS = frozenset({
    "localhost",
    "localhost.localdomain",
    "metadata.google.internal",
    "metadata",
    "169.254.169.254",
})


class GuidedSetupSubmit(BaseModel):
    """Direct browser-to-vault submission from a ``setup_connection@1`` card."""

    credential_type: str = Field(..., min_length=1, max_length=64)
    slot_name: Optional[str] = Field(default=None, max_length=64)
    source_kind: Literal["internal_encrypted", "local", "aws_secrets_manager", "azure_key_vault"] = SOURCE_INTERNAL
    fields: Dict[str, str] = Field(default_factory=dict)
    external_ref: Optional[Dict[str, Any]] = None
    external_source_config: Optional[Dict[str, Any]] = None


def validate_guided_url(raw_url: str, field_label: str) -> str:
    """Validate URL fields against SSRF (fail-closed DNS, CGNAT, IPv4-mapped IPv6, WEB_ACCESS_DENY)."""
    cleaned = str(raw_url or "").strip()
    if any(ord(c) < 0x20 or ord(c) == 0x7F for c in cleaned):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"{field_label} is not a valid URL.")
    try:
        parsed = urlparse(cleaned)
        port = parsed.port
    except ValueError:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"{field_label} is not a valid URL.") from None
    require_https = editions.current().guards_user_endpoints
    allowed_schemes = ("https",) if require_https else ("https", "http")
    if parsed.scheme not in allowed_schemes or not parsed.hostname:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"{field_label} must be a valid {'HTTPS' if require_https else 'HTTP(S)'} URL.",
        )
    if "@" in parsed.netloc or parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"{field_label} must not embed credentials, query parameters, or fragments.",
        )
    host = parsed.hostname.lower().rstrip(".")
    blocked_literal = blocked_network_for(host)
    if host in _BLOCKED_HOSTS or (blocked_literal is not None and blocked_literal != "invalid"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"{field_label} cannot target a local, private, or metadata address.",
        )
    if require_https:
        if port not in (None, 443):
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"{field_label} must use standard HTTPS port 443.")
        target = resolve_outbound(cleaned, purpose="partner", enforce_switch=False)
        if not target.ok:
            logger.warning("[guided-setup] outbound URL rejected for %s: %s", field_label, target.reason)
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"{field_label} is not an allowed public HTTPS endpoint.",
            )
    return cleaned


def _ensure_credential_type(db: Session, manifest: SetupManifest) -> CredentialType:
    """Return the workspace-usable ``CredentialType`` row, handling concurrent first-time creation safely."""
    existing = db.query(CredentialType).filter(CredentialType.name == manifest.credential_type).first()
    if existing is not None:
        return existing
    schema = [
        {
            "name": f.name,
            "displayName": f.label,
            "type": "password" if f.kind.startswith("secret") else ("url" if f.kind == "url" else "string"),
            "required": f.required,
            "encrypted": f.kind.startswith("secret"),
        }
        for f in manifest.fields
    ]
    created = CredentialType(
        name=manifest.credential_type,
        display_name=manifest.display_name,
        category=manifest.category,
        description=f"Guided setup credential for {manifest.display_name}.",
        schema_definition=schema,
        is_active=True,
    )
    try:
        with db.begin_nested():
            db.add(created)
            db.flush()
        return created
    except IntegrityError:
        return db.query(CredentialType).filter(CredentialType.name == manifest.credential_type).one()


def _validate_aws_amplify_fields(cleaned: Dict[str, str], *, require_auth_material: bool = True) -> Dict[str, str]:
    from services.deploy_targets.aws_amplify_errors import AwsAmplifyHostingError, validate_aws_amplify_setup_fields
    try:
        return validate_aws_amplify_setup_fields(cleaned, require_auth_material=require_auth_material)
    except AwsAmplifyHostingError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=exc.user_message) from exc


def _validate_local_fields(manifest: SetupManifest, raw_fields: Dict[str, str]) -> Dict[str, str]:
    allowed_names = {f.name for f in manifest.fields}
    unknown = sorted(set(raw_fields) - allowed_names)
    if unknown:
        safe_names = ", ".join(masked_name(k) for k in unknown)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unexpected fields for {manifest.display_name}: {safe_names}.",
        )
    cleaned: Dict[str, str] = {}
    for spec in manifest.fields:
        raw_val = raw_fields.get(spec.name)
        val = str(raw_val).strip() if raw_val is not None else ""
        if spec.required and not val:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Missing required field: {spec.label}.",
            )
        if not val:
            continue
        cleaned[spec.name] = validate_guided_url(val, spec.label) if spec.kind == "url" else val
    if manifest.credential_type == "google_firebase_hosting":
        from services.deploy_targets.firebase_auth import parse_and_validate_service_account
        from services.deploy_targets.firebase_errors import (
            FirebaseHostingError,
            validate_project_id,
            validate_site_id,
        )

        try:
            project_id = validate_project_id(cleaned.get("project_id", ""))
            site_id = validate_site_id(cleaned.get("site_id", ""), fallback_project_id=project_id)
            parse_and_validate_service_account(cleaned.get("service_account_json", ""), expected_project_id=project_id)
        except FirebaseHostingError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=exc.user_message) from exc
        cleaned["project_id"] = project_id
        cleaned["site_id"] = site_id
        cleaned["auth_mode"] = "service_account"
    elif manifest.credential_type == "aws_amplify_hosting":
        cleaned = _validate_aws_amplify_fields(cleaned, require_auth_material=True)
    return cleaned


def _validate_external_plain_urls(manifest: SetupManifest, validated_ext: Dict[str, Any]) -> Dict[str, Any]:
    """Enforce SSRF URL validation and Firebase project/site validation inside Enterprise ``plain_fields``."""
    plain = validated_ext.get("plain_fields")
    if not isinstance(plain, dict):
        plain = {}
    updated_plain = dict(plain)
    for spec in manifest.fields:
        if spec.kind == "url" and updated_plain.get(spec.name):
            updated_plain[spec.name] = validate_guided_url(str(updated_plain[spec.name]), spec.label)
    if manifest.credential_type == "google_firebase_hosting":
        from services.deploy_targets.firebase_errors import FirebaseHostingError, validate_project_id, validate_site_id

        try:
            pid = validate_project_id(str(updated_plain.get("project_id") or ""))
            sid = validate_site_id(str(updated_plain.get("site_id") or ""), fallback_project_id=pid)
        except FirebaseHostingError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=exc.user_message) from exc
        updated_plain["project_id"] = pid
        updated_plain["site_id"] = sid
        updated_plain.setdefault("auth_mode", "service_account")
    elif manifest.credential_type == "aws_amplify_hosting":
        str_plain = {k: str(v) for k, v in updated_plain.items() if v is not None}
        updated_plain = {**updated_plain, **_validate_aws_amplify_fields(str_plain, require_auth_material=False)}
    return {**validated_ext, "plain_fields": updated_plain} if updated_plain else validated_ext


def _build_guided_payload(
    body: GuidedSetupSubmit,
    manifest: SetupManifest,
    cred_type: CredentialType,
    slot: str,
    workspace_id: UUID,
) -> CredentialCreate:
    effective_kind = SOURCE_INTERNAL if body.source_kind in ("local", SOURCE_INTERNAL) else body.source_kind
    if effective_kind == SOURCE_INTERNAL:
        validated_fields = _validate_local_fields(manifest, body.fields)
        return CredentialCreate(
            name=slot,
            credential_type_id=cred_type.id,
            environment="production",
            description=f"Connected via guided setup ({manifest.display_name})",
            credential_data=validated_fields,
            source_kind=SOURCE_INTERNAL,
            external_source_config=None,
            tags=["guided-setup", manifest.credential_type],
        )
    if body.fields:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Do not send raw secret fields when using an external vault reference.",
        )
    raw_ext = body.external_source_config if body.external_source_config is not None else body.external_ref
    try:
        validated_ext = validate_external_source_config(
            effective_kind, raw_ext, cred_type.schema_definition, workspace_id=workspace_id,
        )
    except ExternalSourceValidationError as exc:
        logger.warning("Guided setup external vault validation failed: %s", type(exc).__name__)
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="External vault configuration is invalid. Check the secret reference and field mapping.",
        ) from exc
    validated_ext = _validate_external_plain_urls(manifest, validated_ext)
    return CredentialCreate(
        name=slot,
        credential_type_id=cred_type.id,
        environment="production",
        description=f"Connected via guided setup external vault ({manifest.display_name})",
        credential_data=None,
        source_kind=effective_kind,
        external_source_config=validated_ext,
        tags=["guided-setup", manifest.credential_type, effective_kind],
    )


def _update_existing_guided_credential(
    db: Session,
    store: CredentialStore,
    existing: Credential,
    *,
    user_id: Optional[int],
    ip_address: Optional[str],
    cred_type: CredentialType,
    payload: CredentialCreate,
    slot: str,
) -> Credential:
    if existing.credential_type_id != cred_type.id:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Credential slot '{slot}' already exists for a different integration type.",
        )
    if payload.source_kind == SOURCE_INTERNAL:
        merged: Dict[str, Any] = {}
        if existing.source_kind == SOURCE_INTERNAL and existing.encrypted_data:
            merged.update(store.encryption_service.decrypt_dict(existing.encrypted_data))
        if cred_type.name == "google_firebase_hosting":
            for stale_oauth_key in (
                "access_token", "refresh_token", "expires_at", "client_id",
                "client_secret", "authorize_url", "token_url", "scopes", "required_scope",
            ):
                merged.pop(stale_oauth_key, None)
        elif cred_type.name == "aws_amplify_hosting":
            from services.deploy_targets.aws_amplify_errors import prune_aws_amplify_credential_data
            prune_aws_amplify_credential_data(merged, payload.credential_data or {})
        merged.update(payload.credential_data or {})
        store._validate_credential_data(merged, cred_type.schema_definition)
        existing.encrypted_data = store.encryption_service.encrypt_dict(merged)
        existing.source_kind = SOURCE_INTERNAL
        existing.external_source_config = None
    else:
        existing.encrypted_data = None
        existing.source_kind = payload.source_kind
        existing.external_source_config = payload.external_source_config
    existing.test_status = "not_tested"
    existing.updated_at = datetime.utcnow()
    db.flush()
    store._create_audit_log(
        credential=existing,
        action="updated",
        user_id=str(user_id) if user_id is not None else None,
        ip_address=ip_address,
        success=True,
        metadata={"via": "guided_setup", "source_kind": existing.source_kind},
    )
    return existing


def _lock_guided_slot(db: Session, workspace_id: UUID, slot: str) -> None:
    """Serialize concurrent upserts for the same (workspace_id, slot) on Postgres."""
    bind = db.get_bind() if hasattr(db, "get_bind") else None
    if bind is None or getattr(getattr(bind, "dialect", None), "name", "") != "postgresql":
        return
    from sqlalchemy import text as sa_text

    db.execute(
        sa_text("SELECT pg_advisory_xact_lock(hashtext(:key))"),
        {"key": f"guided_setup:{workspace_id}:{slot}"},
    )


def _upsert_guided_credential(
    db: Session,
    store: CredentialStore,
    *,
    workspace_id: UUID,
    user_id: Optional[int],
    ip_address: Optional[str],
    cred_type: CredentialType,
    payload: CredentialCreate,
    slot: str,
) -> Credential:
    _lock_guided_slot(db, workspace_id, slot)
    existing = (
        db.query(Credential)
        .filter(
            Credential.workspace_id == workspace_id,
            Credential.name == slot,
            Credential.environment == "production",
            Credential.is_active.is_(True),
        )
        .first()
    )
    if existing is None:
        return store.create_credential(
            credential_data=payload, user_id=user_id, ip_address=ip_address, workspace_id=workspace_id, commit=False,
        )
    return _update_existing_guided_credential(
        db,
        store,
        existing,
        user_id=user_id,
        ip_address=ip_address,
        cred_type=cred_type,
        payload=payload,
        slot=slot,
    )


def _active_by_type(db: Session, workspace_id: UUID) -> tuple[Dict[str, Credential], Dict[str, List[str]]]:
    rows = (
        db.query(Credential, CredentialType.name)
        .join(CredentialType, Credential.credential_type_id == CredentialType.id)
        .filter(
            Credential.workspace_id == workspace_id,
            Credential.is_active.is_(True),
            CredentialType.name.in_(list(SETUP_MANIFESTS.keys())),
        )
        .order_by(Credential.updated_at.desc(), Credential.id.desc())
        .all()
    )
    found: Dict[str, Credential] = {}
    slots: Dict[str, List[str]] = {}
    for cred, type_name in rows:
        found.setdefault(type_name, cred)
        slot_list = slots.setdefault(type_name, [])
        if cred.name and cred.name not in slot_list:
            slot_list.append(cred.name)
    return found, slots


def _caller_can_manage(db: Session, ctx: RequestContext) -> bool:
    return workspace_permission_granted(db, ctx, "workspace:manage")


def _guided_response(saved: Credential, canonical: str, manifest: SetupManifest) -> Dict[str, Any]:
    return {
        "connected": True,
        "credential_id": saved.id,
        "credential_type": canonical,
        "display_name": manifest.display_name,
        "slot_name": saved.name,
        "source_kind": saved.source_kind,
        "resume_event": {
            "type": "setup_connection_completed",
            "credential_type": canonical,
            "display_name": manifest.display_name,
            "credential_id": saved.id,
            "source_kind": saved.source_kind,
        },
    }


@router.get("/manifests", dependencies=VIEWERS)
def list_guided_setup_manifests(
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Return server-pinned guided setup manifests and non-secret connection status for this workspace."""
    active, active_slots = _active_by_type(db, ctx.workspace_id)
    can_manage = _caller_can_manage(db, ctx)
    items: List[Dict[str, Any]] = []
    for key, manifest in SETUP_MANIFESTS.items():
        cred = active.get(key)
        items.append({
            **manifest.as_dict(),
            "connected": cred is not None,
            "connected_slots": active_slots.get(key, []),
            "credential_id": cred.id if (cred is not None and can_manage) else None,
            "credential_name": cred.name if (cred is not None and can_manage) else None,
            "source_kind": getattr(cred, "source_kind", SOURCE_INTERNAL) if (cred is not None and can_manage) else None,
        })
    return {"manifests": items}


@router.post("", status_code=status.HTTP_201_CREATED, dependencies=MANAGERS_STEP_UP)
def submit_guided_setup(
    body: GuidedSetupSubmit,
    request: Request,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    store: CredentialStore = Depends(get_credential_store),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Persist a guided-setup credential directly to the workspace vault (never via chat)."""
    canonical = normalize_credential_type(body.credential_type)
    if canonical is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported guided setup type '{masked_name(body.credential_type)}'.",
        )
    if body.slot_name is not None and body.slot_name.strip():
        slot = sanitize_slot_name(body.slot_name)
        if slot is None:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid slot_name.")
    else:
        slot = canonical
    manifest = SETUP_MANIFESTS[canonical]
    cred_type = _ensure_credential_type(db, manifest)
    payload = _build_guided_payload(body, manifest, cred_type, slot, ctx.workspace_id)
    user_id = getattr(ctx.user, "id", None)
    try:
        saved = _upsert_guided_credential(
            db, store, workspace_id=ctx.workspace_id, user_id=user_id,
            ip_address=get_client_ip(request), cred_type=cred_type, payload=payload, slot=slot,
        )
    except ExternalSourceValidationError as exc:
        logger.warning("Guided setup external vault validation failed: %s", type(exc).__name__)
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="External vault configuration is invalid. Check the secret reference and field mapping.",
        ) from exc
    except CredentialValidationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except EncryptionKeyError as exc:
        logger.error("Encryption error during guided setup", exc_info=True)
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Encryption error") from exc

    AuditService(db).add(
        ctx.workspace_id, user_id, "credential:guided_setup_connected",
        resource_type="credential", resource_id=str(saved.id),
        details={"credential_type": canonical, "slot_name": saved.name, "source_kind": saved.source_kind},
    )
    db.commit()
    get_credential_resolver().clear_cache(
        credential_name=saved.name, workspace_id=ctx.workspace_id, credential_id=saved.id,
    )
    return _guided_response(saved, canonical, manifest)
