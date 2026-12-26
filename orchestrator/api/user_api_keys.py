"""
BYOK API Keys Management (PRD-54)
==================================

CRUD endpoints for user-provided API keys (Bring Your Own Key).
Keys are encrypted at rest using the platform's EncryptionService.
"""

import asyncio
import logging
from dataclasses import dataclass
from typing import List, Mapping, Optional, Dict, Any
from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field, model_validator
from sqlalchemy.orm import Session

from config import config
from core.auth.dependencies import RequestContext
from core.auth.principal import resolve_user_pk
from core.auth.step_up import require_step_up
from core.models.secret_set import secret_set_values
from services.rooms.roster import names_of
from core.auth.super_admin import require_system_admin
from core.auth.workspace_permission import require_workspace_permission, workspace_permission_granted
from core.auth.hybrid import get_request_context_hybrid
from core.database.database import get_db
from core.models.core import UserApiKey
from core.models.model_catalog_columns import KEY_NOT_CHECKED, KEY_REFUSED
from core.credentials.encryption import get_encryption_service
from core.llm import providers as provider_registry
from core.llm.byok_endpoint import EndpointRefused, clean_endpoint, endpoint_required
from core.llm import install_credentials, key_state, model_notice
from core.services import catalog_refresh
from core.llm.key_check import ApiKeyValidation, validate_provider_key
from core.llm.model_policy_install import byok_override_refusal, check_install_provider, current_install_policy
from core.llm.own_server_lock import WORKSPACE_KEY_REFUSED as OWN_SERVER_KEY_UNDER_LOCK
from core.llm.own_server_limits import checks_for
from api.workspace_keys_gate import refuse_when_keys_kept_to_install
from api.model_moves_out import AgentsToMoveOut, AutoMoveOut, follow_up_fields
from services.key_follow_up import after_a_passing_key
from services.readiness import service as readiness
from core.llm.anthropic_workspace import (
    WORKSPACE_ID_MAX_LENGTH, WorkspaceIdRefused, clean_workspace_id, clear_cache, key_fingerprint,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/keys", tags=["API Keys"])
STEP_UP = require_step_up(config.STEP_UP_MAX_AGE_MINUTES)

# PRD-236: the registry is the one list of providers (core/llm/providers.py).
SUPPORTED_PROVIDERS = provider_registry.byok_slugs()
KEY_MIN_LENGTH = 8  # every provider whose key is not optional (PRD-285 §5.3)
# A key this short is masked whole: showing any of it would show most of it.
MASK_WHOLE_BELOW = KEY_MIN_LENGTH
MASK_WHOLE = "********"
KEYS_PERMISSION = "workspace:manage"  # what saving, testing or removing a key needs; reading a refusal's words too
# PRD-285 §5.3: the install's key for its own model server is OWN_MODEL_API_KEY and nothing else.
OWN_SERVER_PLATFORM_KEY_REFUSED = (
    "This install's key for its own model server is set with OWN_MODEL_API_KEY, not here."
)
# The install's stored keys (System Settings, a system admin's): the type a key is saved as when no type
# is named like it, and the sentences for a save or a status read that could not complete.
GENERIC_CREDENTIAL_TYPE = "generic_api"
INSTALL_KEY_NOT_SAVED = "The key could not be saved. Try again."
INSTALL_KEYS_UNREADABLE = "The install's keys could not be read just now. Try again."
NOT_AN_INSTALL_KEY_PROVIDER = "There is no provider of that name with an install key."
NO_INSTALL_KEY = "The install holds no stored key for that provider."
# The longest install key System Settings accepts: room for any provider's key, never an unbounded body.
KEY_MAX_LENGTH = 4096
# The credential audit record of a change to the install's key (CredentialAuditLog, as the credential store
# writes it): the action, and where the change was made. Never the key.
AUDIT_CREATED = "created"
AUDIT_UPDATED = "updated"
AUDIT_REMOVED = "deactivated"
AUDIT_SOURCE = "system_settings"


# ── Pydantic schemas ─────────────────────────────────────────────────

class ApiKeyCreate(BaseModel):
    provider: str = Field(..., description="LLM provider name")
    # At least KEY_MIN_LENGTH characters, except for a provider whose key is optional (PRD-285 §5.3):
    # the rule needs the provider, so it is the model validator below, not a field limit.
    api_key: str = Field(..., description="The raw API key (may be empty where the provider's key is optional)")
    display_name: Optional[str] = Field(None, description="Friendly label")
    base_url: Optional[str] = Field(
        None, max_length=2048, description="The key's own endpoint (Azure: https://<resource>.openai.azure.com)"
    )
    workspace_id: Optional[str] = Field(
        None, max_length=WORKSPACE_ID_MAX_LENGTH,
        description="Anthropic only: the workspace an organization-level key bills (wrkspc_…)",
    )

    @model_validator(mode="after")
    def _key_long_enough(self) -> "ApiKeyCreate":
        """A key of at least ``KEY_MIN_LENGTH`` characters, as the field required before PRD-285;
        any length, empty included, for a provider whose key is optional (your own model server)."""
        spec = provider_registry.get_spec(self.provider)
        if len(self.api_key) < KEY_MIN_LENGTH and not (spec and spec.key_optional):
            raise ValueError(f"The API key must be at least {KEY_MIN_LENGTH} characters.")
        return self


class ApiKeyOut(BaseModel):
    id: int
    provider: str
    display_name: Optional[str]
    masked_key: str  # e.g. sk-...abc1
    is_active: bool
    last_used_at: Optional[datetime]
    usage_count: int
    created_at: datetime
    # Populated only on the save response (US-006); None when listing keys.
    validation: Optional[ApiKeyValidation] = None
    # PRD-287 R4: works | refused | not_checked, when, and the provider's own words for a refused key.
    check_status: str = KEY_NOT_CHECKED
    checked_at: Optional[datetime] = None
    check_message: Optional[str] = None
    # PRD-287 §4.5: the endpoint or address saved with the key (Azure, your own model server), for the
    # people who manage keys only; None for everyone else and for a provider that takes none.
    base_url: Optional[str] = None
    # PRD-293 US-210: when a person saved the key and that person's name; both None when no person did.
    set_at: Optional[datetime] = None
    set_by_name: Optional[str] = None
    # PRD-287 R16: only on a Save or a Test that passed (services.key_follow_up): what the key did to Auto
    # (US-402), and the agents whose model still cannot be called, for "Move them too" (US-403).
    auto_move: Optional[AutoMoveOut] = None
    agents_to_move: Optional[AgentsToMoveOut] = None

    class Config:
        from_attributes = True


class ApiKeyTestResult(BaseModel):
    valid: bool
    message: str
    provider: str
    auto_move: Optional[AutoMoveOut] = None          # PRD-287 R16, as on the Save's answer
    agents_to_move: Optional[AgentsToMoveOut] = None


class PlatformKeyCreate(BaseModel):
    provider: str = Field(..., description="LLM provider name")
    api_key: str = Field(..., min_length=8, max_length=KEY_MAX_LENGTH, description="The raw API key")


# ── Helpers ───────────────────────────────────────────────────────────

def _mask_key(raw: str) -> str:
    """Return first 5 and last 4 chars with dots in between. The no-key placeholder is no key, so
    it shows as nothing (PRD-285 §5.3); a key shorter than ``MASK_WHOLE_BELOW`` is masked whole."""
    if raw == provider_registry.NO_KEY_PLACEHOLDER:
        return ""
    if len(raw) < MASK_WHOLE_BELOW:
        return MASK_WHOLE
    if len(raw) <= 12:
        return raw[:3] + "..." + raw[-2:]
    return raw[:5] + "..." + raw[-4:]


def _setter_names(db: Session, rows: List[Any]) -> Mapping[int, str]:
    """The names of the people who saved these keys (``set_by``), read at once (PRD-293 US-210)."""
    return names_of(db, [r.set_by for r in rows if getattr(r, "set_by", None) is not None], [])[0]


def _row_to_out(
    row: UserApiKey, encryption, validation: Optional[ApiKeyValidation] = None, with_words: bool = True,
    setters: Optional[Mapping[int, str]] = None,
) -> ApiKeyOut:
    """``row`` as the routes answer it: the key masked, never whole; when and by whom it was saved, the
    person named from ``setters`` (``_setter_names``)."""
    try:
        raw = encryption.decrypt(row.encrypted_key)
    except Exception:
        raw = "********"
    return ApiKeyOut(
        id=row.id,
        provider=row.provider,
        display_name=row.display_name,
        masked_key=_mask_key(raw),
        is_active=row.is_active,
        last_used_at=row.last_used_at,
        usage_count=row.usage_count or 0,
        created_at=row.created_at,
        validation=validation,
        base_url=getattr(row, "base_url", None) if with_words else None,
        set_at=getattr(row, "set_at", None),
        set_by_name=(setters or {}).get(getattr(row, "set_by", None)),
        **key_state.state_out(row, with_words=with_words),
    )


def _key_endpoint(provider: str, raw: Optional[str]) -> Optional[str]:
    """The endpoint to save with a key (#873), or a 400 the dialog can show. A missing one is asked for
    by the provider's own word ("address" for your own model server) and the example this edition
    takes (a public https:// one where the edition guards a workspace's endpoint, PRD-285 §5.12)."""
    try:
        endpoint = clean_endpoint(provider, raw)
    except EndpointRefused as exc:
        raise HTTPException(400, str(exc)) from exc
    if endpoint is None and endpoint_required(provider):
        spec = provider_registry.get_spec(provider)
        noun = provider_registry.endpoint_noun(provider)
        raise HTTPException(400, f"Enter the {noun} for this key, e.g. {provider_registry.endpoint_placeholder_for(spec)}")
    return endpoint


def _key_workspace(provider: str, raw: Optional[str]) -> Optional[str]:
    """The Anthropic workspace to save with a key, or a 400 the dialog can show."""
    try:
        return clean_workspace_id(provider, raw)
    except WorkspaceIdRefused as exc:
        raise HTTPException(400, str(exc)) from exc


def _enable_proven_key(db: Session, workspace_id: Any, provider: str) -> None:
    """A key that passed its check switches BYOK on for its provider.

    Only a proven key auto-enables BYOK. Since PRD-265 nothing else changes: the
    workspace's calls on that provider run on its own key, and whatever trial
    credits are left keep paying for the rest.
    """
    from core.models.workspaces import Workspace
    from sqlalchemy.orm.attributes import flag_modified

    workspace = db.query(Workspace).get(workspace_id)
    if workspace:
        settings = dict(workspace.settings or {})
        overrides = dict(settings.get("byok_overrides", {}))
        overrides[provider] = True
        settings["byok_overrides"] = overrides
        workspace.settings = settings
        flag_modified(workspace, "settings")


def _workspace_key_provider(body: ApiKeyCreate) -> str:
    """The lower-cased provider a workspace saves its own key for (``_key_provider``)."""
    return _key_provider(body.provider)


def _key_provider(typed: str) -> str:
    """The lower-cased provider a workspace saves its own key for: 400 when unsupported, 422 when
    an install lock refuses it (PRD-284, PRD-285 §5.9), before its endpoint is looked at."""
    provider = typed.lower()
    if provider not in SUPPORTED_PROVIDERS:
        raise HTTPException(400, f"Unsupported provider. Supported: {SUPPORTED_PROVIDERS}")
    _enforce_install_provider(provider)
    return provider


def key_save_refusal(provider: str) -> Optional[str]:
    """Why ``POST /api/keys`` would refuse a key for ``provider`` before reading one, or None: the install
    keeps keys to itself (D14), the provider takes no saved key, or an install lock refuses it. The route's
    own checks, in its order, so Auto's key card (PRD-287 US-501) is offered only where the save would run."""
    try:
        refuse_when_keys_kept_to_install()
        _key_provider(provider)
    except HTTPException as refused:
        return str(refused.detail)
    return None


# PRD-285 §5.3: with neither, the row would send the no-key placeholder to the install's server in
# place of the install's own key (OWN_MODEL_API_KEY).
NO_KEY_NO_ADDRESS = "Enter your model server's address, or a key for this install's model server."


def _key_to_store(provider: str, raw: str, endpoint: Optional[str] = None) -> str:
    """The key saved and checked: as given, or the no-key placeholder for an empty key where the
    provider's key is optional (PRD-285 §5.3), so the row always decrypts to a key to send. An empty
    key with no address of its own is a 400 (``NO_KEY_NO_ADDRESS``)."""
    spec = provider_registry.get_spec(provider)
    if spec is not None and spec.key_optional and not raw.strip():
        if not endpoint:
            raise HTTPException(400, NO_KEY_NO_ADDRESS)
        return provider_registry.NO_KEY_PLACEHOLDER
    return raw


def _default_key_name(provider: str, typed: str) -> str:
    """The name a key is saved under when none is given: "My <Provider> Key", or for your own model
    server (kind ``own``) the provider's label, "Your own model server" (PRD-285)."""
    spec = provider_registry.get_spec(provider)
    if spec is not None and spec.kind == provider_registry.KIND_OWN:
        return spec.label
    return f"My {typed.title()} Key"


# Why a key for the locked provider itself is refused, by the lock's provider: under a lock no model
# key is saved at all. Bedrock (PRD-284) runs on workload identity; your own model server (PRD-285
# §5.9) is the install's, and a workspace's own would move its calls off it.
_LOCKED_PROVIDER_KEY_REFUSALS = {
    "bedrock": (
        "Static Bedrock API keys are not allowed under an active Bedrock install lock: "
        "this install authenticates to AWS Bedrock exclusively via workload identity."
    ),
    "own_server": OWN_SERVER_KEY_UNDER_LOCK,
}


def _enforce_install_provider(provider: str) -> None:
    """PRD-284 US-103: refuse BYOK / platform key saves for non-locked providers with HTTP 422, and a
    key for the locked provider itself (``_LOCKED_PROVIDER_KEY_REFUSALS``): static Bedrock keys under a
    workload-identity Bedrock lock, a workspace's own server under a lock on the install's (PRD-285)."""
    policy = current_install_policy()
    if policy is None:
        return
    allowed, reason = check_install_provider(provider, policy=policy)
    if not allowed:
        raise HTTPException(status_code=422, detail=reason)
    refusal = _LOCKED_PROVIDER_KEY_REFUSALS.get(policy.provider)
    if refusal:
        raise HTTPException(status_code=422, detail=refusal)


def _store_checked_key(
    db: Session, fields: Dict[str, Any], raw_key: str, encryption: Any, validation: ApiKeyValidation, ctx: Any,
) -> UserApiKey:
    """Save's database work, after its check: the key stored encrypted with its state (PRD-287 R4), when and
    by whom it was saved (PRD-293 US-210: neither when no person is behind the request), "use my key"
    switched on when it passed, committed. A plain ``def``: the route runs it off the event loop."""
    row = UserApiKey(
        **fields,
        **secret_set_values(resolve_user_pk(db, ctx)),
        encrypted_key=encryption.encrypt(raw_key),
        is_active=validation.valid,
        usage_count=0,
        last_used_at=validation.tested_at if validation.valid else None,
        **key_state.on_save(validation, raw_key),
    )
    db.add(row)
    if validation.valid:
        _enable_proven_key(db, fields["workspace_id"], fields["provider"])
    db.commit()
    db.refresh(row)
    clear_cache()
    readiness.forget(fields["workspace_id"])
    return row


@dataclass(frozen=True)
class _KeyUnderTest:
    """A saved key Test checks, read before the check: its row, its key and what the check needs."""

    row: Any
    raw_key: str
    provider: str
    base_url: Optional[str]
    provider_workspace_id: Optional[str]
    was_active: bool


def _read_key_to_test(db: Session, key_id: int, workspace_id: Any) -> _KeyUnderTest:
    """Test's read before its check: this workspace's row (404 otherwise), refused under an install lock
    that refuses its provider (422), and its key decrypted. A plain ``def``: run off the event loop."""
    row = (
        db.query(UserApiKey)
        .filter(UserApiKey.id == key_id, UserApiKey.workspace_id == workspace_id)
        .first()
    )
    if not row:
        raise HTTPException(404, "API key not found")
    _enforce_install_provider(row.provider)
    raw_key = get_encryption_service().decrypt(row.encrypted_key)
    return _KeyUnderTest(row=row, raw_key=raw_key, provider=row.provider, base_url=getattr(row, "base_url", None),
                         provider_workspace_id=getattr(row, "provider_workspace_id", None),
                         was_active=bool(getattr(row, "is_active", False)))


def _record_test(db: Session, key: _KeyUnderTest, result: ApiKeyValidation, workspace_id: Any) -> None:
    """Test's writes after its check (PRD-287 R4). A key that passes is marked active. Only a key that was
    NOT active switches "use my key" on, as a passing Save does, and only where switching it on is allowed
    (``byok_override_refusal``); a key that was already active keeps the switch as the person set it.
    Committed unless the check could not tell whether the key is at fault. A plain ``def``: run off the loop.

    A refusal of a key that worked is claimed first (``model_notice.claim_refusal``, PRD-287 US-406): when
    this Test made that change, the owners and admins are told once the state is committed."""
    if result.valid:
        key.row.last_used_at = result.tested_at or datetime.utcnow()
        key.row.is_active = True
        if not key.was_active:
            _switch_on_unless_refused(db, workspace_id, key.provider)
    changed = _claim_a_refusal(db, key, result, workspace_id)
    if key_state.record_test(key.row, result, key.raw_key):  # False only when the key may not be at fault
        db.commit()
        clear_cache()
        readiness.forget(workspace_id)
        if changed:
            model_notice.tell_key_refused(db, key.row.id, workspace_id)


def _claim_a_refusal(db: Session, key: _KeyUnderTest, result: ApiKeyValidation, workspace_id: Any) -> bool:
    """True when Test refuses the key and its row held ``works`` until this statement wrote the refusal."""
    if key_state.state_after_a_persons_check(result) != KEY_REFUSED:
        return False
    values = key_state.state_values(KEY_REFUSED, result, key.raw_key)
    return model_notice.claim_refusal(db, {**values, "id": key.row.id, "workspace_id": workspace_id})


def _switch_on_unless_refused(db: Session, workspace_id: Any, provider: str) -> None:
    """Switch "use my key" on for ``provider`` (``_enable_proven_key``) unless the one rule for switching it
    on refuses (``model_policy_install.byok_override_refusal``: an install lock, or keys kept to the install)."""
    refused = byok_override_refusal(provider, True, current_install_policy())
    if refused:
        logger.info("A key that passed Test stays switched off for provider=%s: switching it on is refused here",
                    provider)
        return
    _enable_proven_key(db, workspace_id, provider)


# ── Endpoints ─────────────────────────────────────────────────────────

@router.post("", response_model=ApiKeyOut, status_code=201, dependencies=[
    Depends(require_workspace_permission("workspace:manage")), Depends(STEP_UP)])
async def add_api_key(
    body: ApiKeyCreate,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """Add a new BYOK API key for the current workspace."""
    refuse_when_keys_kept_to_install()  # PRD-287 D14
    if not ctx.workspace_id:
        raise HTTPException(400, "Workspace context required")

    provider = _workspace_key_provider(body)
    # The address check looks the name up (a blocking call): off the event loop, the request's context carried.
    endpoint = await asyncio.to_thread(_key_endpoint, provider, body.base_url)
    workspace_id = _key_workspace(provider, body.workspace_id)
    raw_key = _key_to_store(provider, body.api_key, endpoint)
    encryption = get_encryption_service()

    # PRD-222 US-006 — validate BEFORE the key is trusted (the badge must never
    # lie). The resolver-visible truth is persisted where _resolve_api_key filters
    # (is_active) and where the frontend BYOK badge reads (is_active); PRD-287 R4
    # adds the key's state (check_status, checked_at, check_message). A dead key is
    # stored is_active=False → it never resolves and never wears a "BYOK" badge.
    with checks_for(ctx.workspace_id):  # a check of a saved address counts against this workspace's calls
        validation = await validate_provider_key(provider, raw_key, endpoint, workspace_id=workspace_id)

    fields = {
        "workspace_id": ctx.workspace_id,
        "provider": provider,
        "base_url": endpoint,
        "provider_workspace_id": workspace_id,
        "key_fingerprint": key_fingerprint(raw_key) if workspace_id else None,
        "display_name": body.display_name or _default_key_name(provider, body.provider),
    }
    # The database work is synchronous: off the event loop (AGENTS.md), the request's context carried.
    row = await asyncio.to_thread(_store_checked_key, db, fields, raw_key, encryption, validation, ctx)
    setters = await asyncio.to_thread(_setter_names, db, [row])

    # Nothing from the request body is logged (CodeQL py/clear-text-logging-sensitive-data: the body
    # carries the key): the provider is the registry's own slug, the outcome the branch taken.
    spec = provider_registry.get_spec(provider)
    slug = spec.slug if spec else "unknown"
    if validation.valid:
        logger.info("API key saved for provider=%s workspace=%s (valid, BYOK enabled)", slug, ctx.workspace_id)
        catalog_refresh.refresh_after_save(provider, ctx.workspace_id)  # PRD-287 R3: its own thread, never waited for
    else:
        logger.info("API key saved for provider=%s workspace=%s (failed validation, BYOK NOT enabled)",
                    slug, ctx.workspace_id)
    out = _row_to_out(row, encryption, validation=validation, setters=setters)
    return await _with_follow_up(out, validation.valid, db, ctx.workspace_id, provider)


async def _with_follow_up(answer: Any, passed: bool, db: Session, workspace_id: Any, provider: str) -> Any:
    """A key's answer with what a passing key does next (PRD-287 R13 to R16, ``services.key_follow_up``),
    run off the event loop after the key is committed; unchanged when it did not pass."""
    if not passed:
        return answer
    follow_up = await asyncio.to_thread(after_a_passing_key, db, workspace_id, provider)
    return answer.model_copy(update=follow_up_fields(follow_up))


@router.get("", response_model=List[ApiKeyOut])
def list_api_keys(
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """List all API keys for the current workspace (masked), each with when and by whom it was saved."""
    if not ctx.workspace_id:
        raise HTTPException(400, "Workspace context required")

    rows = (
        db.query(UserApiKey)
        .filter(UserApiKey.workspace_id == ctx.workspace_id)
        .order_by(UserApiKey.created_at.desc())
        .all()
    )
    encryption = get_encryption_service()
    # PRD-287 R4: every member sees each key's state; only one who manages keys reads the provider's words.
    with_words = workspace_permission_granted(db, ctx, KEYS_PERMISSION)
    setters = _setter_names(db, rows)
    return [_row_to_out(r, encryption, with_words=with_words, setters=setters) for r in rows]


@router.delete("/{key_id}", status_code=204, dependencies=[
    Depends(require_workspace_permission("workspace:manage")), Depends(STEP_UP)])
def delete_api_key(
    key_id: int,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """Remove a BYOK API key."""
    row = (
        db.query(UserApiKey)
        .filter(UserApiKey.id == key_id, UserApiKey.workspace_id == ctx.workspace_id)
        .first()
    )
    if not row:
        raise HTTPException(404, "API key not found")

    db.delete(row)
    db.commit()
    clear_cache()
    readiness.forget(ctx.workspace_id)
    logger.info(f"API key {key_id} deleted for workspace={ctx.workspace_id}")


@router.post("/{key_id}/test", response_model=ApiKeyTestResult, dependencies=[Depends(require_workspace_permission("workspace:manage"))])
async def test_api_key(
    key_id: int,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """Test if a BYOK API key is valid by making a minimal API call."""
    refuse_when_keys_kept_to_install()  # PRD-287 D14
    # The database work is synchronous: off the event loop (AGENTS.md), before and after the check.
    key = await asyncio.to_thread(_read_key_to_test, db, key_id, ctx.workspace_id)

    # Reuse the single validate-on-save path (PRD-222 US-006) so the manual test
    # and the save-time check can never diverge.
    with checks_for(ctx.workspace_id):  # a check of a saved address counts against this workspace's calls
        result = await validate_provider_key(
            key.provider, key.raw_key, key.base_url, workspace_id=key.provider_workspace_id,
        )
    await asyncio.to_thread(_record_test, db, key, result, ctx.workspace_id)
    answer = ApiKeyTestResult(valid=result.valid, message=result.message, provider=key.provider)
    return await _with_follow_up(answer, result.valid, db, ctx.workspace_id, key.provider)


@router.get("/platform-status")
def get_platform_key_status(
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """Which providers the install holds a stored key for, as booleans: only the install's own
    credentials count, in the install's workspace or with no workspace
    (``install_credentials.providers_with_install_key``). Presence only: nothing is decrypted, and no key
    value is returned. Any signed-in member may read it. A plain ``def``: the read is synchronous."""
    slugs = provider_registry.platform_key_slugs()
    try:
        configured = set(install_credentials.providers_with_install_key(db, slugs))
    except Exception as exc:
        logger.exception("The install's stored keys could not be read for the status")
        raise HTTPException(503, INSTALL_KEYS_UNREADABLE) from exc
    return {"platform_keys": {slug: {"configured": slug in configured} for slug in slugs}}


@router.get("/providers")
async def list_providers(
    ctx: RequestContext = Depends(get_request_context_hybrid),
):
    """The provider registry as the UI renders it (PRD-236 S0.6).

    Labels, key placeholders, docs links, the NVIDIA trial and rate-limit
    notes, and per-edition flags (``platform_key`` is False for byok_only
    providers in saas). Never a key, never a config attribute name.
    """
    return provider_registry.public_registry()


def _set_platform_key_provider(body: "PlatformKeyCreate") -> str:
    """Lower-cased provider name; 400 when unsupported or BYOK-only, 422 when disallowed by install lock."""
    provider = body.provider.lower()
    if provider not in SUPPORTED_PROVIDERS:
        raise HTTPException(400, f"Unsupported provider. Supported: {SUPPORTED_PROVIDERS}")
    _enforce_install_provider(provider)
    spec = provider_registry.get_spec(provider)
    if spec is not None and spec.kind == provider_registry.KIND_OWN:
        raise HTTPException(400, OWN_SERVER_PLATFORM_KEY_REFUSED)
    if not provider_registry.platform_key_allowed(provider):
        # PRD-236 §Terms: NVIDIA's trial endpoint is BYO key only in saas.
        raise HTTPException(
            400,
            f"'{provider}' is a bring-your-own-key provider in this edition — "
            "add it under the workspace's own API keys instead of a platform key.",
        )
    return provider


def _install_key_provider(provider: str) -> str:
    """The registry's slug for ``provider``, whose install key the route removes; 404 when the registry
    holds no such provider, or holds it as your own model server (whose key is ``OWN_MODEL_API_KEY``)."""
    spec = provider_registry.get_spec(provider)
    if spec is None or spec.kind == provider_registry.KIND_OWN:
        raise HTTPException(404, NOT_AN_INSTALL_KEY_PROVIDER)
    return spec.slug


def _install_workspace() -> Any:
    """The install's own workspace, where its stored keys are kept (``install_credentials``), or a 409
    that names ``PLATFORM_KEY_WORKSPACE_ID`` when the install has none."""
    workspace_id = install_credentials.install_workspace_id()
    if workspace_id is None:
        raise HTTPException(409, install_credentials.NO_INSTALL_WORKSPACE)
    return workspace_id


def _install_credential_row(db: Session, cred_name: str, workspace_id: Any) -> Any:
    """The install's active credential ``cred_name`` in its own workspace, or None."""
    from core.models.credentials import Credential

    return (
        db.query(Credential)
        .filter(Credential.name == cred_name, Credential.is_active.is_(True), Credential.workspace_id == workspace_id)
        .first()
    )


def _install_key_type_id(db: Session, cred_name: str) -> int:
    """The credential type the install's key is saved as: the one named like it, else ``generic_api``."""
    from core.models.credentials import CredentialType

    for type_name in (cred_name, GENERIC_CREDENTIAL_TYPE):
        cred_type = db.query(CredentialType).filter(CredentialType.name == type_name).first()
        if cred_type:
            return cred_type.id
    raise HTTPException(500, "No suitable credential type found — run seed data")


@dataclass(frozen=True)
class _Actor:
    """Who changed the install's key, and from where, for its audit record."""

    user_id: Optional[str]
    ip_address: Optional[str]


def _actor(ctx: RequestContext, request: Request) -> _Actor:
    """The signed-in person's id and the request's address."""
    user_id = getattr(getattr(ctx, "user", None), "id", None)
    return _Actor(user_id=str(user_id) if user_id else None,
                  ip_address=request.client.host if request.client else None)


def _audit_install_key(
    db: Session,
    credential_id: int,
    action: str,
    actor: _Actor,
    slug: str,
    workspace_id: Any = None,
) -> None:
    """One ``CredentialAuditLog`` row, with the fields the credential store writes for its own changes: who
    did ``action`` to which of the install's credentials, for which provider. Never the key."""
    from core.credentials.external_sources import compute_actor_hash
    from core.models.credentials import CredentialAuditLog

    db.add(CredentialAuditLog(
        credential_id=credential_id, workspace_id=workspace_id, action=action, user_id=actor.user_id,
        actor_hash=compute_actor_hash(actor.user_id), ip_address=actor.ip_address,
        success=True, error_message=None, audit_metadata={"provider": slug, "source": AUDIT_SOURCE},
        created_at=datetime.utcnow(),
    ))


def _store_install_key(db: Session, actor: _Actor, slug: str, encrypted_data: str, workspace_id: Any) -> str:
    """Save the install's key for ``slug`` in the install's own workspace: the row there is updated (and no
    longer expires), or one is created; either way with its audit row. Committed; answers ``updated`` or
    ``created``."""
    from core.models.credentials import Credential

    cred_name = install_credentials.saved_credential_name(slug)
    now = datetime.utcnow()
    existing = _install_credential_row(db, cred_name, workspace_id)
    if existing is not None:
        existing.encrypted_data = encrypted_data
        existing.expires_at = None  # a key saved again is usable again
        existing.test_status = "not_tested"
        existing.updated_at = now
        _audit_install_key(db, existing.id, AUDIT_UPDATED, actor, slug, workspace_id=workspace_id)
        db.commit()
        return "updated"
    row = Credential(
        name=cred_name, credential_type_id=_install_key_type_id(db, cred_name), workspace_id=workspace_id,
        encrypted_data=encrypted_data, environment="development", description=f"The install's API key for {slug}",
        is_active=True, test_status="not_tested", created_at=now, updated_at=now, created_by=actor.user_id,
    )
    db.add(row)
    db.flush()  # the row's id, for its audit row
    _audit_install_key(db, row.id, AUDIT_CREATED, actor, slug, workspace_id=workspace_id)
    db.commit()
    return "created"


@router.put("/platform", dependencies=[Depends(require_workspace_permission("workspace:manage")),
                                       Depends(require_system_admin), Depends(STEP_UP)])
def set_platform_key(
    body: PlatformKeyCreate,
    request: Request,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """Create or update the install's stored key for a provider.

    The install's keys are set by a system admin (``require_system_admin``; the local edition's operator
    is one). The key is kept in the install's own workspace (``install_credentials.install_workspace_id``),
    whichever workspace the admin is working in, as the credential ``{provider}_api``; the install's lane
    reads only its own workspace's rows and rows with no workspace. An update clears the row's expiry. Each
    save writes an audit row (who, from where, which credential; never the key). 409 when the install has
    no workspace of its own.
    """
    provider = _set_platform_key_provider(body)
    spec = provider_registry.get_spec(provider)
    slug = spec.slug if spec else provider
    workspace_id = _install_workspace()
    try:
        encrypted_data = get_encryption_service().encrypt_dict({"api_key": body.api_key})
        status = _store_install_key(db, _actor(ctx, request), slug, encrypted_data, workspace_id)
    except HTTPException:
        raise
    except Exception as exc:
        db.rollback()
        logger.exception("The install's key could not be saved for provider=%s", slug)
        raise HTTPException(500, INSTALL_KEY_NOT_SAVED) from exc
    install_credentials.forget()
    readiness.forget()
    # Nothing from the request body is logged (the body carries the key): the registry's own slug.
    logger.info("The install's key %s for provider=%s", status, slug)
    return {"status": status, "provider": slug}


@router.delete("/platform/{provider}", status_code=200, dependencies=[
    Depends(require_workspace_permission("workspace:manage")), Depends(require_system_admin), Depends(STEP_UP)])
def remove_platform_key(
    provider: str,
    request: Request,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """Remove (deactivate) the install's stored key for a provider: every credential the install's lane
    could read for it (``install_credentials.install_key_rows``: each of its install-key names, in the
    install's own workspace or with no workspace), whichever workspace the admin is working in. A system
    admin's (``require_system_admin``). The provider is the registry's, by its slug; 404 for a provider the
    registry does not hold, or when the install holds no key for it; 409 when the install has no workspace
    of its own. Each credential removed gets an audit row. The answer says how many were removed."""
    slug = _install_key_provider(provider)
    workspace_id = _install_workspace()
    rows = install_credentials.install_key_rows(db, slug, workspace_id)
    if not rows:
        raise HTTPException(404, NO_INSTALL_KEY)
    now, actor = datetime.utcnow(), _actor(ctx, request)
    for row in rows:
        row.is_active = False
        row.updated_at = now
        _audit_install_key(db, row.id, AUDIT_REMOVED, actor, slug, workspace_id=row.workspace_id or workspace_id)
    db.commit()
    install_credentials.forget()
    readiness.forget()
    logger.info("The install's key removed for provider=%s (%d credential(s))", slug, len(rows))
    return {"status": "removed", "provider": slug, "removed": len(rows)}
