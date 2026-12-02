"""
PRD-37: Workspace context endpoints.

The frontend expects `GET /api/workspaces/current` to return the active workspace.
In this codebase, most resources are filtered by `workspace_id`, and the auth
dependency (`get_request_context_hybrid`) provides a request-scoped workspace UUID.
"""

import logging
from typing import Any, Dict, List, Optional
from uuid import UUID, uuid4

from fastapi import APIRouter, Body, Depends, HTTPException, Query
from pydantic import BaseModel
from sqlalchemy import func, desc
from sqlalchemy.orm import Session

from core import editions
from core.database.database import get_db
from core.models import Agent
from core.models.workspaces import Workspace
from services.onboarding_state import public_snapshot
from services.workspace_view import ai_providers_or_none, masked_settings
from services.harness_mode import harness_settings_view, merge_harness_update, validate_harness_update
from services.orchestrator_auto_agent import (
    AUTO_CONFIG_FIELDS,
    auto_llm_view,
    sync_auto_configuration,
    sync_auto_llm,
)

from core.auth.hybrid import get_request_context_hybrid
from core.auth.dependencies import RequestContext
from core.auth.workspace_permission import require_workspace_permission, workspace_permission_granted
from core.llm.defaults import get_default_model_config
from core.seeds.seed_auto_agent import (
    _PERSONALITY_BASE_VOICES,
    compose_persona_with_doctrine,
)
from modules.socials.settings import (
    WORKSPACE_SOCIALS_SETTINGS_KEY,
    socials_state,
    validate_socials_update,
)
from config import config

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/workspaces", tags=["workspaces"])

# Keys that are allowed in workspace.settings.integrations
_ALLOWED_INTEGRATION_KEYS = {
    "telegram_bot_token",
    "telegram_default_chat_id",
    "slack_bot_token",
    "slack_default_channel",
    "whatsapp_phone_number_id",
    "whatsapp_access_token",
    # PRD-225 US-006 / P225-RVW-12: the ingress trust_mode for a LEGACY bot
    # (one live via this bag, with no channel_connections row). The gate reads
    # {platform}_trigger_mode here, defaulting to strict; this is the operator's
    # opt-out to allow_all / communication_only for such a bot.
    "telegram_trigger_mode",
    "slack_trigger_mode",
}

# Integration keys whose value is a trust trigger_mode, validated on save.
_TRIGGER_MODE_INTEGRATION_KEYS = {"telegram_trigger_mode", "slack_trigger_mode"}


def _exposure_for_workspace(workspace: Workspace) -> Dict[str, Any]:
    """PRD-284 US-301: resolve workspace exposure from the edition's capability."""
    from services.plan_tiers import (
        exposure_for_enterprise_edition,
        exposure_for_local_edition,
        exposure_for_plan,
    )

    profile = editions.current().exposure_profile
    if profile == editions.EXPOSURE_PLAN:
        return exposure_for_plan(workspace.plan or "basic")
    if profile == editions.EXPOSURE_ENTERPRISE:
        return exposure_for_enterprise_edition()
    return exposure_for_local_edition()


@router.get("/current")
def get_current_workspace(
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """
    Return the currently active workspace.

    The auth dependency auto-provisions a personal workspace for new Clerk users,
    so ctx.workspace_id should always point to a valid workspace.

    The response carries the server-side onboarding snapshot (`onboarding`:
    {stage, trial}); the frontend drives the Auto-led flow off `onboarding.stage`.
    """
    workspace = db.query(Workspace).get(ctx.workspace_id)

    if not workspace:
        raise HTTPException(status_code=404, detail="Workspace not found")

    # Auto-generate webhook_key if missing (for workspaces created before migration)
    if not workspace.webhook_key:
        workspace.webhook_key = uuid4().hex
        db.commit()

    # Compute webhook URL
    backend_url = config.BACKEND_URL or "http://localhost:8000"
    webhook_url = f"{backend_url}/api/webhooks/ws/{workspace.webhook_key}" if workspace.webhook_key else None

    # Mask sensitive integration tokens for the GET response
    settings = masked_settings(workspace.settings)

    # PRD-195 S8 (C.1): this used to return the SYSTEM-role twin
    # (ctx.user.role) while the frontend typed it as a workspace role — the
    # exact twin confusion the dossier flagged. Return the real per-tenant
    # role: member row (owner fallback) via the S2 resolver; the trusted
    # single-user lanes (local/anonymous) and the super-admin operator render
    # owner affordances; every other non-member renders read-only — matching
    # what the write gates now enforce (G5 UI honesty).
    if ctx.auth_type == "anonymous" or getattr(ctx.user, "system_role", None) == "super_admin":
        member_role = "owner"
    else:
        from core.auth.workspace_permission import resolve_workspace_role

        member_role = resolve_workspace_role(db, ctx) or "viewer"

    from modules.voice.live_settings import voice_live_state

    return {
        "id": str(workspace.id),
        "name": workspace.name,
        "slug": workspace.slug,
        "plan": workspace.plan,
        "role": member_role,
        "plan_limits": workspace.plan_limits or {},
        # PRD-222 W2·S1b (US-024) & PRD-284 US-301: exposure profile resolved from
        # editions.current().exposure_profile — plan-derived in SaaS, unrestricted
        # local or enterprise edition otherwise (hidden ≠ deleted, D5).
        "exposure": _exposure_for_workspace(workspace),
        # PRD-222 W1S2: server-side onboarding stage + trial snapshot ({stage,
        # trial}). Field addition only — no new route (route-manifest unchanged).
        # PRD-222 W2·S6 (US-022) retired the legacy new-workspace boolean — its
        # only consumers (the first-login guard + tour) are gone; the frontend
        # detects a new workspace from onboarding.stage now.
        "onboarding": public_snapshot(workspace),
        # PRD-251 S0.1 (D1): the two Socials switches — `available` is the
        # platform master switch, `enabled` this workspace's. Field addition only.
        "socials": socials_state(workspace.settings),
        # Settings → Voice → Auto Live: `available` is the plan gate, `enabled`
        # the workspace's own switch. Field addition only.
        "voice_live": voice_live_state(workspace),
        # PRD-289 Wave 1: whether this install has rooms switched on (ROOMS_ENABLED). The web app shows
        # its Rooms menu item and page only then; every /api/rooms route answers 404 while it is off.
        "rooms": bool(config.ROOMS_ENABLED),
        "webhook_url": webhook_url,
        "webhook_key": workspace.webhook_key,
        "settings": settings,
        # PRD-266 US-017c (D23): the AI providers for the app's consent sheet; null
        # on a read failure. Last, so a failed read leaves no later read to break.
        "ai_providers": ai_providers_or_none(db, workspace.id),
    }


# ── Onboarding reset (PRD-222 W1·S10 / D9) — DEV/OPS ONLY, TEMPORARY ──────────


def _require_admin(ctx: RequestContext, db) -> None:
    """Workspace-admin gate for the dev reset.

    FIX (2026-08-28 test round 1, su-lock class 3rd sighting): the original check
    read the PLATFORM ``system_role`` only, so a normal user could never reset a
    workspace they own/administer — Gerard's alias got 403 on its own workspace.
    Correct contract: the caller holds ``workspace:manage`` on the CURRENT
    workspace (roles matrix), with platform admins passing through."""
    if ctx.user and getattr(ctx.user, "system_role", None) in ("admin", "super_admin"):
        return
    if ctx.user and workspace_permission_granted(db, ctx, "workspace:manage"):
        return
    raise HTTPException(status_code=403, detail="Admin access required")


class OnboardingResetRequest(BaseModel):
    reset_trial: bool = False
    wipe_built: bool = False
    wipe_credentials: bool = False


@router.post("/current/onboarding/reset")
def reset_current_onboarding(
    payload: OnboardingResetRequest = Body(default_factory=OnboardingResetRequest),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """Rewind the current workspace's onboarding so it can be re-run in place.

    DEV/OPS ONLY (PRD-222 W1·S10, decision D9). Gated on
    ``config.ONBOARDING_RESET_ENABLED``: when off the route 404s — it is not
    advertised (deliberately NOT 403, which would confirm it exists). When on,
    it is workspace-admin only (403 otherwise). Returns counts of everything
    reset/wiped. The reset itself lives in ``services.onboarding_state`` — the
    one sanctioned backward writer of the onboarding document.
    """
    if not config.ONBOARDING_RESET_ENABLED:
        raise HTTPException(status_code=404, detail="Not Found")
    _require_admin(ctx, db)

    workspace = db.query(Workspace).get(ctx.workspace_id)
    if not workspace:
        raise HTTPException(status_code=404, detail="Workspace not found")

    from services.onboarding_state import reset_onboarding

    report = reset_onboarding(
        db,
        workspace,
        reset_trial=payload.reset_trial,
        wipe_built=payload.wipe_built,
        wipe_credentials=payload.wipe_credentials,
    )
    logger.warning(
        "Onboarding reset: workspace=%s admin=%s flags=reset_trial:%s/wipe_built:%s/wipe_credentials:%s resets=%s",
        ctx.workspace_id, getattr(ctx.user, "id", None),
        payload.reset_trial, payload.wipe_built, payload.wipe_credentials,
        report.get("resets"),
    )
    return report


# ── Post-setup checklist (PRD-222 W2·S4 / US-020) ────────────────────────────


def _workspace_checklist_counts(db: Session, workspace: Workspace) -> dict[str, int]:
    """Gather the LIVE counts the checklist derives completion from.

    All workspace-scoped, from the stores the platform already keeps:
    active Composio connections, missions (``orchestration_runs``), and active
    team members. No new bookkeeping.
    """
    from core.composio.entity_manager import EntityManager
    from core.models.orchestration import OrchestrationRun
    from core.workspaces.models import WorkspaceMember

    connections_count = len(EntityManager(db).get_connected_apps(workspace.id))
    missions_count = (
        db.query(OrchestrationRun)
        .filter(OrchestrationRun.workspace_id == workspace.id)
        .count()
    )
    members_count = (
        db.query(WorkspaceMember)
        .filter(
            WorkspaceMember.workspace_id == workspace.id,
            WorkspaceMember.is_active == True,  # noqa: E712 — SQLAlchemy column compare
        )
        .count()
    )
    return {
        "connections_count": connections_count,
        "missions_count": missions_count,
        "members_count": members_count,
    }


@router.get("/current/onboarding/checklist")
def get_current_onboarding_checklist(
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """The post-setup checklist for the current workspace (PRD-222 US-020).

    Item completion is DERIVED from live workspace counts on every read (never a
    stored tick); only the dismissal flags live in ``onboarding.checklist``. The
    invite item is omitted on single-seat plans.
    """
    from services.onboarding_state import build_checklist, get_onboarding

    workspace = db.query(Workspace).get(ctx.workspace_id)
    if not workspace:
        raise HTTPException(status_code=404, detail="Workspace not found")

    counts = _workspace_checklist_counts(db, workspace)
    onboarding = get_onboarding(workspace)
    plan_limits = workspace.plan_limits or {}
    plan_seats = int(plan_limits.get("max_members") or 1)
    return build_checklist(
        connections_count=counts["connections_count"],
        missions_count=counts["missions_count"],
        members_count=counts["members_count"],
        plan_seats=plan_seats,
        comfort=(onboarding.get("segment") or {}).get("comfort"),
        stored=onboarding.get("checklist"),
    )


class ChecklistUpdateRequest(BaseModel):
    dismissed: Optional[bool] = None
    academy_done: Optional[bool] = None


@router.patch(
    "/current/onboarding/checklist",
    dependencies=[Depends(require_workspace_permission("workspace:manage"))],
)
def update_current_onboarding_checklist(
    payload: ChecklistUpdateRequest = Body(default_factory=ChecklistUpdateRequest),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """Persist a checklist dismissal (the card, or the manual Academy item).

    Server-side record (D8 — never localStorage). Writes only the two dismissal
    flags via ``update_checklist`` (full-JSONB reassignment); item completion
    stays derived. Returns the fresh checklist so the caller reflects the change.
    """
    from services.onboarding_state import build_checklist, get_onboarding, update_checklist

    workspace = db.query(Workspace).get(ctx.workspace_id)
    if not workspace:
        raise HTTPException(status_code=404, detail="Workspace not found")

    update_checklist(
        db, workspace, dismissed=payload.dismissed, academy_done=payload.academy_done
    )

    counts = _workspace_checklist_counts(db, workspace)
    onboarding = get_onboarding(workspace)
    plan_limits = workspace.plan_limits or {}
    plan_seats = int(plan_limits.get("max_members") or 1)
    return build_checklist(
        connections_count=counts["connections_count"],
        missions_count=counts["missions_count"],
        members_count=counts["members_count"],
        plan_seats=plan_seats,
        comfort=(onboarding.get("segment") or {}).get("comfort"),
        stored=onboarding.get("checklist"),
    )


@router.get("/current/integrations")
def get_integrations(
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """Return which integrations are configured (without exposing full tokens)."""
    workspace = db.query(Workspace).get(ctx.workspace_id)
    if not workspace:
        raise HTTPException(status_code=404, detail="Workspace not found")

    integrations = (workspace.settings or {}).get("integrations", {})
    result = {}
    for key in _ALLOWED_INTEGRATION_KEYS:
        val = integrations.get(key, "")
        if isinstance(val, str) and val:
            result[key] = {"configured": True, "masked": val[:4] + "..." + val[-4:] if len(val) > 8 else "****"}
        else:
            result[key] = {"configured": False}

    return result


@router.put("/current/integrations", dependencies=[Depends(require_workspace_permission("workspace:manage"))])
def save_integrations(
    payload: Dict[str, Any] = Body(...),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """
    Save platform integration credentials.

    Body: { "telegram_bot_token": "123:ABC...", "slack_bot_token": "xoxb-..." }

    Only keys in _ALLOWED_INTEGRATION_KEYS are accepted.
    Values set to empty string or null will remove the integration.
    """
    workspace = db.query(Workspace).get(ctx.workspace_id)
    if not workspace:
        raise HTTPException(status_code=404, detail="Workspace not found")

    settings = dict(workspace.settings or {})
    integrations = dict(settings.get("integrations", {}))

    from services.ingress_gate import normalize_trigger_mode

    for key, value in payload.items():
        if key not in _ALLOWED_INTEGRATION_KEYS:
            continue
        if key in _TRIGGER_MODE_INTEGRATION_KEYS:
            # A valid trigger_mode is stored; anything else (empty/garbage) is
            # removed so the gate falls back to the strict default — never a
            # silently-stored bad mode.
            mode = normalize_trigger_mode(value)
            if mode:
                integrations[key] = mode
            else:
                integrations.pop(key, None)
            continue
        if value and isinstance(value, str) and value.strip():
            integrations[key] = value.strip()
        else:
            integrations.pop(key, None)

    settings["integrations"] = integrations
    workspace.settings = settings
    # Force SQLAlchemy to detect JSONB mutation
    from sqlalchemy.orm.attributes import flag_modified
    flag_modified(workspace, "settings")
    db.commit()

    logger.info("Updated integrations for workspace %s: keys=%s", workspace.id, list(integrations.keys()))

    return {"status": "saved", "configured": list(integrations.keys())}


# ── BYOK Preferences ──────────────────────────────────────────────────

# PRD-236: the registry is the one list of providers (core/llm/providers.py).
from core.llm.providers import byok_slugs as _byok_slugs
_ALLOWED_PROVIDERS = frozenset(_byok_slugs())


@router.get("/current/byok-preferences")
def get_byok_preferences(
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """Return per-provider BYOK override preferences for the workspace."""
    workspace = db.query(Workspace).get(ctx.workspace_id)
    if not workspace:
        raise HTTPException(status_code=404, detail="Workspace not found")

    byok_overrides = (workspace.settings or {}).get("byok_overrides", {})
    return {"byok_overrides": byok_overrides}


def _active_install_model_policy():
    """The install-wide model lock (Bedrock, or the install's own model server), or None when the
    install is not locked: ``current_install_policy`` returns a policy only under a lock."""
    from core.llm.model_policy_install import current_install_policy

    return current_install_policy()


def _enforce_byok_install_lock(provider: str, enabled: bool) -> None:
    """Refuse enabling BYOK overrides while an install-wide model lock is active (HTTP 422), whichever
    provider the lock holds (Bedrock, or the install's own model server).

    Disabling a stale override (``enabled=False``) is always permitted so workspaces
    upgrading into a locked enterprise install can clean up pre-existing BYOK flags. The Model keys
    page sends only the override it switches, so another stale override left on never blocks it.
    The rule is ``model_policy_install.byok_override_refusal``, which Auto's tool asks too.
    """
    from core.llm.model_policy_install import byok_override_refusal

    if not enabled:
        return
    refused = byok_override_refusal(provider, enabled, _active_install_model_policy())
    if refused:
        raise HTTPException(status_code=422, detail=refused)


@router.put("/current/byok-preferences", dependencies=[Depends(require_workspace_permission("workspace:manage"))])
def save_byok_preferences(
    payload: Dict[str, Any] = Body(...),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """
    Save per-provider BYOK override preferences.

    Body: { "byok_overrides": { "openrouter": true, "openai": false } }
    """
    workspace = db.query(Workspace).get(ctx.workspace_id)
    if not workspace:
        raise HTTPException(status_code=404, detail="Workspace not found")

    incoming = payload.get("byok_overrides", {})
    if not isinstance(incoming, dict):
        raise HTTPException(400, "byok_overrides must be an object")

    settings = dict(workspace.settings or {})
    overrides = dict(settings.get("byok_overrides", {}))

    for provider, enabled in incoming.items():
        if provider not in _ALLOWED_PROVIDERS:
            continue
        flag = bool(enabled)
        _enforce_byok_install_lock(provider, flag)
        overrides[provider] = flag

    settings["byok_overrides"] = overrides
    workspace.settings = settings

    from sqlalchemy.orm.attributes import flag_modified
    flag_modified(workspace, "settings")
    db.commit()

    logger.info("Updated BYOK preferences for workspace %s: %s", workspace.id, overrides)
    return {"status": "saved", "byok_overrides": overrides}


@router.put("/current/voice-live", dependencies=[Depends(require_workspace_permission("workspace:manage"))])
def save_voice_live_settings(
    payload: Dict[str, Any] = Body(...),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """PRD-207 S4/S7: the workspace's own Auto Live gate.

    Body: ``{"voice_live": {"enabled": bool, "monthly_cap_minutes"?: int,
    "retell_voice_id"?: str}}`` — validated by the SAME fail-closed rules as
    the platform tool (one whitelist, two doors), merged never replace-blind.

    Turning it ON is refused (403, the mint's own coded reason, D34) on SaaS
    when the workspace's plan has no voice family: the mint would refuse every
    call anyway, so storing ``enabled: true`` here would be a switch that lies
    about what it does, not just one that is inert. Turning it OFF always
    succeeds — a workspace downgraded off the plan must still be able to
    switch itself off.
    """
    from modules.voice.live_settings import validate_voice_live_update, voice_live_plan_allows
    from modules.voice.mint import VOICE_LIVE_PLAN_REQUIRED, VOICE_LIVE_PLAN_REQUIRED_MESSAGE

    workspace = db.query(Workspace).get(ctx.workspace_id)
    if not workspace:
        raise HTTPException(status_code=404, detail="Workspace not found")

    try:
        normalized = validate_voice_live_update(payload.get("voice_live"))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    if normalized.get("enabled") is True and not voice_live_plan_allows(getattr(workspace, "plan", None)):
        raise HTTPException(
            status_code=403,
            detail={"code": VOICE_LIVE_PLAN_REQUIRED, "message": VOICE_LIVE_PLAN_REQUIRED_MESSAGE},
        )

    settings = dict(workspace.settings or {})
    merged = dict(settings.get("voice_live", {}))
    merged.update(normalized)
    settings["voice_live"] = merged
    workspace.settings = settings

    from sqlalchemy.orm.attributes import flag_modified
    flag_modified(workspace, "settings")
    db.commit()

    logger.info("Updated voice_live settings for workspace %s: %s", workspace.id, merged)
    return {"status": "saved", "voice_live": merged}


@router.put("/current/socials", dependencies=[Depends(require_workspace_permission("workspace:manage"))])
def save_socials_settings(
    payload: Dict[str, Any] = Body(...),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """PRD-251 S0.1 (D1): the workspace's own Socials switch.

    Body: ``{"socials": {"enabled", "series_approval", "media_monthly_cap_usd"}}``,
    any of them — validated fail-closed (unknown keys, a non-boolean switch and
    a cap that is not a number of dollars, 0 or more, are 400), merged never
    replace-blind. The cap (PRD-251 D13, S1.8) bounds what the workspace's media
    tools may spend for Socials in a month; series_approval is D6's (S2.4).
    The platform master switch is a system setting, not this route.

    PRD-251 S1.2: turning Socials on also seeds the social video starters into
    the workspace (``seed_social_starters``, idempotent), in the same commit as
    the switch: a workspace never has Socials on without its templates.
    """
    workspace = db.query(Workspace).get(ctx.workspace_id)
    if not workspace:
        raise HTTPException(status_code=404, detail="Workspace not found")

    try:
        normalized = validate_socials_update(payload.get(WORKSPACE_SOCIALS_SETTINGS_KEY))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    settings = dict(workspace.settings or {})
    existing = settings.get(WORKSPACE_SOCIALS_SETTINGS_KEY)
    merged = dict(existing) if isinstance(existing, dict) else {}
    merged.update(normalized)
    settings[WORKSPACE_SOCIALS_SETTINGS_KEY] = merged
    workspace.settings = settings

    from sqlalchemy.orm.attributes import flag_modified
    flag_modified(workspace, "settings")
    if merged.get("enabled") is True:
        from modules.documents.seed_templates import seed_social_starters

        seed_social_starters(db, workspace.id, commit=False)
    db.commit()

    logger.info("Updated socials settings for workspace %s: %s", workspace.id, merged)
    return {"status": "saved", "socials": socials_state(settings)}


# ── Orchestrator Soul & Personality ──────────────────────────────────

_VALID_PERSONALITY_MODES = {"friendly", "professional", "technical", "custom"}
_VALID_COMMUNICATION_STYLES = {"concise", "balanced", "detailed"}
_VALID_PROACTIVE_LEVELS = {"silent", "notify", "act_notify", "autonomous"}
_VALID_THINKING_LEVELS = {"off", "minimal", "low", "medium", "high"}
_VALID_HEARTBEAT_INTERVALS = {15, 30, 60, 120, 240, 480, 1440, 10080}
_VALID_NOTIFICATION_CHANNELS = {"in_app", "webhook", "telegram", "slack"}

_ORCHESTRATOR_DEFAULTS = {
    "personality_mode": "friendly",
    "custom_soul": "",  # the Auto row's soul (_resolve_persona_view), never a stored setting
    "communication_style": "balanced",
    "proactive_level": "notify",
    "thinking_level": "medium",
    "preferred_channel": "in_app",
    "heartbeat": {
        "enabled": False,
        "interval_minutes": 30,
        "active_hours_start": "08:00",
        "active_hours_end": "20:00",
        "timezone": "UTC",
        "checklist": "- Check agent health status\n- Review pending webhook failures\n- Summarize today's activity",
        "notification_channel": "in_app",
    },
    # PRD-263 US-016: the one schedule and the mode a workspace with nothing stored reads.
    "harness": harness_settings_view(None),
}

# Each top-level orchestrator field a save validates, and its vocabulary.
_ORCHESTRATOR_VOCABULARIES = {
    "personality_mode": _VALID_PERSONALITY_MODES,
    "communication_style": _VALID_COMMUNICATION_STYLES,
    "proactive_level": _VALID_PROACTIVE_LEVELS,
    "thinking_level": _VALID_THINKING_LEVELS,
}
# The top-level fields a save writes to workspace.settings.orchestrator. Never custom_soul: the
# soul is the Auto row's custom_persona_prompt only (7 Nov 2026, alembic auto_soul_one_source_20261107).
_ORCHESTRATOR_FIELDS = (
    "personality_mode", "communication_style", "proactive_level", "thinking_level", "preferred_channel",
)

# Personality preset base voices — the doctrine-FREE tone strings; legacy GET
# detection matches against them. Defined ONCE in core.seeds.seed_auto_agent (so
# the persona backfill there can reach the professional/technical voices without
# importing this module — the import only goes api/workspaces → seed_auto_agent)
# and imported above. Mirrors personality.py _PERSONALITY_MAP.

# What a personality-mode save actually writes to Auto's custom_persona_prompt:
# the base voice PLUS the always-on Manager's Doctrine (PRD-226 P226-RVW-4),
# composed through the SAME builder as the seed default. Two guarantees fall out:
# (1) switching personality mode never strips the doctrine; (2) the written text
# always carries the doctrine, so it can never hash-match the doctrine-free
# entries in _KNOWN_SEED_PERSONA_HASHES — the collision (friendly preset ==
# _ALEMBIC_BACKFILL_PERSONA) that made the doctrine flip-flop out on every save
# and back in on the next deploy's backfill.
_PERSONALITY_PRESETS = {
    mode: compose_persona_with_doctrine(voice)
    for mode, voice in _PERSONALITY_BASE_VOICES.items()
}


def _resolve_persona_for_mode(personality_mode: str, custom_soul: Optional[str]) -> Optional[str]:
    """Resolve the custom_persona_prompt text to write for a personality mode.

    PRD-226 (P226-RVW-4): non-custom modes write the doctrine-carrying preset so a
    settings save never strips the Manager's Doctrine. 'custom' with a non-empty
    soul writes that soul; 'custom' with an empty/absent soul returns ``None`` =
    leave the existing persona untouched (the partial-payload guard that once
    "cost us a 4k-char Irish CTO every night"). Pure and side-effect-free so the
    save behaviour is unit-testable without a DB.
    """
    if personality_mode == "custom":
        return custom_soul if custom_soul else None
    return _PERSONALITY_PRESETS.get(personality_mode, _PERSONALITY_PRESETS["friendly"])


def _resolve_persona_view(stored_mode: Optional[str], custom_persona_prompt: Optional[str]) -> dict:
    """Resolve the ``personality_mode`` + ``custom_soul`` the GET endpoint reports
    for an Auto row. Pure and DB-free so the read-side detection is unit-testable
    (mirrors the write-side ``_resolve_persona_for_mode``).

    An explicit stored ``personality_mode`` wins — the invariant P226-RVW-5
    restored: the doctrine backfill now stamps ``personality_mode='friendly'`` on
    the rows it lifts, so this branch (not the fragile legacy text-match) resolves
    them and the ~2670-char doctrine soul is never leaked into the editable
    custom-soul field. Only rows with NO stored mode fall through to legacy
    preset-by-text detection against the doctrine-FREE base voices. Returns the
    override keys to merge onto the result; an empty dict means 'keep the
    orchestrator defaults' (no persona to report) — byte-identical to the inline
    branch it replaced.
    """
    if stored_mode:
        return {
            "personality_mode": stored_mode,
            "custom_soul": (custom_persona_prompt or "") if stored_mode == "custom" else "",
        }
    if custom_persona_prompt:
        for mode, text in _PERSONALITY_BASE_VOICES.items():
            if custom_persona_prompt.strip() == text.strip():
                return {"personality_mode": mode, "custom_soul": ""}
        return {"personality_mode": "custom", "custom_soul": custom_persona_prompt}
    return {}


def _get_or_seed_auto_agent(db: Session, workspace_id) -> Agent:
    """Return the Auto agent for a workspace, lazy-seeding if needed."""
    slug = f"auto-{workspace_id}"
    agent = (
        db.query(Agent)
        .filter(Agent.slug == slug, Agent.is_system_agent.is_(True), Agent.workspace_id == workspace_id)
        .first()
    )
    if agent:
        return agent
    from core.seeds.seed_auto_agent import seed_auto_agent
    agent = seed_auto_agent(db, workspace_id)
    db.commit()
    return agent


@router.get("/current/orchestrator")
def get_orchestrator_settings(
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """Return orchestrator soul, personality, heartbeat and HARNESS configuration."""
    workspace = db.query(Workspace).get(ctx.workspace_id)
    if not workspace:
        raise HTTPException(status_code=404, detail="Workspace not found")

    # Merge with defaults so frontend always gets a complete object
    result = _orchestrator_view(workspace.settings)

    # Pull LLM + persona from the Auto agent (single source of truth)
    try:
        auto_agent = _get_or_seed_auto_agent(db, ctx.workspace_id)
        if auto_agent:
            result["llm"] = auto_llm_view(auto_agent.model_config or {})
            # Persona / Soul — the Auto row's, the chat's one source (P226-RVW-5: a stored
            # personality_mode wins; empty dict = keep defaults).
            agent_cfg = auto_agent.configuration or {}
            result.update(_resolve_persona_view(agent_cfg.get("personality_mode"), auto_agent.custom_persona_prompt))

            # Configuration (thinking, proactive, communication style)
            result.update({key: agent_cfg[key] for key in AUTO_CONFIG_FIELDS if agent_cfg.get(key)})

            logger.info(
                "Orchestrator GET for ws=%s: personality_mode=%s, llm_model=%s, auto_agent_id=%s, "
                "stored_config_keys=%s, persona_len=%s",
                ctx.workspace_id, result.get("personality_mode"), result.get("llm", {}).get("model_id"), auto_agent.id,
                list((auto_agent.configuration or {}).keys()),
                len(auto_agent.custom_persona_prompt or ""),
            )
        else:
            mc = get_default_model_config()
            mc["max_tokens"] = 4000
            result["llm"] = mc
    except Exception:
        logger.exception("Failed to read Auto agent config for workspace %s", ctx.workspace_id)
        result["llm"] = None

    return result


@router.put("/current/orchestrator", dependencies=[Depends(require_workspace_permission("workspace:manage"))])
def save_orchestrator_settings(
    payload: Dict[str, Any] = Body(...),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """
    Save orchestrator soul, personality, heartbeat and HARNESS configuration.

    Body: {
        "personality_mode": "friendly",
        "custom_soul": "You are a warm assistant...",
        "communication_style": "balanced",
        "proactive_level": "notify",
        "thinking_level": "medium",
        "heartbeat": {
            "enabled": true,
            "interval_minutes": 30,
            "active_hours_start": "08:00",
            "active_hours_end": "20:00",
            "timezone": "America/New_York",
            "checklist": "- Check agent health...",
            "notification_channel": "in_app"
        },
        "harness": {"mode": "report_only"}
    }
    """
    workspace = db.query(Workspace).get(ctx.workspace_id)
    if not workspace:
        raise HTTPException(status_code=404, detail="Workspace not found")
    _validate_orchestrator_payload(payload)
    _validate_orchestrator_model(db, ctx.workspace_id, payload.get("llm"))

    # Merge into workspace settings
    settings = dict(workspace.settings or {})
    settings["orchestrator"] = _merge_orchestrator(settings.get("orchestrator", {}), payload)
    workspace.settings = settings

    from sqlalchemy.orm.attributes import flag_modified
    flag_modified(workspace, "settings")

    # ── Sync to Auto agent row (single source of truth for LLM + Soul) ──
    try:
        auto_agent = _get_or_seed_auto_agent(db, ctx.workspace_id)
        sync_auto_llm(db, auto_agent, payload.get("llm"))

        # Soul / Personality → Auto agent custom_persona_prompt
        # Defensive: only overwrite custom_persona_prompt when the caller
        # explicitly sends a non-empty value. Partial payloads (API smoke
        # tests, scripts that PATCH only the mode) must NOT wipe an existing
        # persona — that bug cost us a 4k-char Irish CTO every night at 02:00 UTC.
        personality_mode = payload.get("personality_mode")
        if personality_mode:
            resolved_persona = _resolve_persona_for_mode(
                personality_mode, payload.get("custom_soul")
            )
            if resolved_persona is not None:
                auto_agent.custom_persona_prompt = resolved_persona
            auto_agent.use_custom_persona = True

        sync_auto_configuration(auto_agent, payload)
    except Exception:
        logger.exception("Failed to sync orchestrator settings to Auto agent for workspace %s", ctx.workspace_id)

    db.commit()

    logger.info("Updated orchestrator settings for workspace %s", workspace.id)

    # Return merged result with defaults, and the soul and LLM from the Auto agent
    return {"status": "saved", "orchestrator": {**_orchestrator_view(settings), **_saved_auto(db, ctx.workspace_id)}}


def _orchestrator_view(settings: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """The orchestrator block GET and PUT return: the stored fields over the defaults,
    heartbeat merged key by key, and HARNESS as services.harness_mode returns it (PRD-263 US-016)."""
    orchestrator = (settings or {}).get("orchestrator", {})
    return {
        **_ORCHESTRATOR_DEFAULTS,
        **orchestrator,
        "heartbeat": {**_ORCHESTRATOR_DEFAULTS["heartbeat"], **orchestrator.get("heartbeat", {})},
        "harness": harness_settings_view(settings),
    }


def _saved_auto(db: Session, workspace_id) -> Dict[str, Any]:
    """The Auto agent's side of the PUT response: its soul and mode, and ``llm`` from its
    model_config when it has one; {} when it cannot be read (the save has already committed)."""
    try:
        auto_agent = _get_or_seed_auto_agent(db, workspace_id)
        mode = (auto_agent.configuration or {}).get("personality_mode")
        llm = {"llm": auto_llm_view(auto_agent.model_config)} if auto_agent.model_config else {}
        return {**_resolve_persona_view(mode, auto_agent.custom_persona_prompt), **llm}
    except Exception:
        logger.exception("Failed to read the Auto agent's soul and LLM config for workspace %s", workspace_id)
    return {}


def _validate_orchestrator_payload(payload: Dict[str, Any]) -> None:
    """400 on any value outside its field's vocabulary, in the order the save checked them.
    Only the payload is validated: a stored legacy value never blocks a save (PRD-263 US-016)."""
    for key, valid in _ORCHESTRATOR_VOCABULARIES.items():
        if key in payload and payload[key] not in valid:
            raise HTTPException(400, f"{key} must be one of {valid}")
    # Allow stored channel keys (e.g. "channel:<uuid>") in addition to platform names.
    if payload.get("preferred_channel") is not None and not isinstance(payload["preferred_channel"], str):
        raise HTTPException(400, "preferred_channel must be a string")
    hb = payload.get("heartbeat")
    if hb and isinstance(hb, dict):
        _validate_heartbeat(hb)
    try:
        validate_harness_update(payload.get("harness"))
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from None


def _validate_heartbeat(hb: Dict[str, Any]) -> None:
    """400 on a heartbeat interval or channel outside its vocabulary, or an active hour not HH:MM."""
    if "interval_minutes" in hb and hb["interval_minutes"] not in _VALID_HEARTBEAT_INTERVALS:
        raise HTTPException(400, f"heartbeat.interval_minutes must be one of {_VALID_HEARTBEAT_INTERVALS}")
    if "notification_channel" in hb and hb["notification_channel"] not in _VALID_NOTIFICATION_CHANNELS:
        raise HTTPException(400, f"heartbeat.notification_channel must be one of {_VALID_NOTIFICATION_CHANNELS}")
    # Validate time format (HH:MM)
    for field in ("active_hours_start", "active_hours_end"):
        val = hb.get(field)
        if val:
            try:
                parts = val.split(":")
                assert len(parts) == 2
                assert 0 <= int(parts[0]) <= 23
                assert 0 <= int(parts[1]) <= 59
            except (ValueError, AssertionError):
                raise HTTPException(400, f"heartbeat.{field} must be HH:MM format") from None


def _validate_orchestrator_model(db: Session, workspace_id, llm_payload: Any) -> None:
    """PRD-223 S0.1: validate the orchestrator model. This route was the
    platform's only model-write path with no validation at all — the door
    the 2026-07-31 quarantine incident walked through. Unknown model → 422;
    model quarantined for the orchestrator seat → 422 with the policy reason."""
    if not (llm_payload and isinstance(llm_payload, dict) and llm_payload.get("model_id")):
        return
    requested_model = str(llm_payload["model_id"]).strip()
    from api.llm_marketplace import route_for_workspace
    from core.llm.model_policy import check_model_for_agent

    requested_provider = llm_payload.get("provider")
    # PRD-285: a model on your own model server only through the row for the server serving this workspace
    if not requested_model or route_for_workspace(db, requested_model, requested_provider, workspace_id) is None:
        raise HTTPException(
            422,
            f"Unknown model '{requested_model}' — not found in the model catalog. "
            "Sync the OpenRouter catalog or pick a listed model.",
        )
    allowed, reason = check_model_for_agent(
        db, workspace_id, requested_model, orchestrator_seat=True,
        provider=requested_provider,
    )
    if not allowed:
        raise HTTPException(
            422,
            f"Model rejected for the orchestrator (Auto) role: {reason}. "
            "See Settings → System → model_policy.",
        )


def _merge_orchestrator(existing: Dict[str, Any], payload: Dict[str, Any]) -> Dict[str, Any]:
    """The stored orchestrator block with the payload's fields over it. Heartbeat and HARNESS
    merge key by key rather than replace (HARNESS through services.harness_mode, PRD-263 US-016)."""
    merged = {**existing, **{key: payload[key] for key in _ORCHESTRATOR_FIELDS if key in payload}}
    hb = payload.get("heartbeat")
    if hb and isinstance(hb, dict):
        merged["heartbeat"] = {**existing.get("heartbeat", {}), **hb}
    harness = payload.get("harness")
    if harness and isinstance(harness, dict):
        merged["harness"] = merge_harness_update(existing.get("harness", {}), harness)
    return merged


# ── What Automatos Knows (Memory Stats) ─────────────────────────────

def _get_memory_stats_breakdown(db: Session, MemoryShortTerm, workspace_id, total: int):
    """Returns (by_type, by_level, agents_with_memories) for the workspace's short-term memories."""
    by_type = dict(
        db.query(MemoryShortTerm.content_type, func.count(MemoryShortTerm.id))
        .filter(MemoryShortTerm.workspace_id == workspace_id)
        .group_by(MemoryShortTerm.content_type)
        .all()
    )

    promoted = (
        db.query(func.count(MemoryShortTerm.id))
        .filter(
            MemoryShortTerm.workspace_id == workspace_id,
            MemoryShortTerm.promoted_to_l3.is_(True),
        )
        .scalar() or 0
    )
    by_level = {"short_term": total - promoted, "promoted_to_durable": promoted}

    agents_with_memories = (
        db.query(func.count(func.distinct(MemoryShortTerm.agent_id)))
        .filter(
            MemoryShortTerm.workspace_id == workspace_id,
            MemoryShortTerm.agent_id.isnot(None),
        )
        .scalar() or 0
    )
    return by_type, by_level, agents_with_memories


def _get_memory_stats_recent(MemoryShortTerm, base) -> list:
    """The 5 most recent memories (content preview only)."""
    recent_rows = (
        base.order_by(desc(MemoryShortTerm.created_at))
        .limit(5)
        .all()
    )
    recent = []
    for m in recent_rows:
        content_preview = str(m.content)[:120] if m.content else ""
        recent.append({
            "id": str(m.id),
            "type": m.content_type,
            "level": "promoted_to_durable" if m.promoted_to_l3 else "short_term",
            "preview": content_preview,
            "created_at": m.created_at.isoformat() if m.created_at else None,
        })
    return recent


@router.get("/current/memory-stats")
def get_memory_stats(
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """
    Return memory statistics for the current workspace.

    Used by the "What Automatos Knows" section in the Orchestrator tab.
    Queries the memory_short_term table scoped to this workspace.
    """
    from datetime import datetime, timedelta

    workspace_id = ctx.workspace_id

    try:
        from modules.memory.models import MemoryShortTerm
    except ImportError:
        # Graceful fallback if the model isn't available
        return {"total_memories": 0, "by_type": {}, "by_level": {}, "recent": []}

    try:
        # PRD-187 S5: reads the REAL L2 store (the relic memory_items table
        # this used to read held 0 rows, lifetime — the section always showed
        # zeros by construction).
        base = db.query(MemoryShortTerm).filter(MemoryShortTerm.workspace_id == workspace_id)

        total = base.count()

        by_type, by_level, agents_with_memories = _get_memory_stats_breakdown(
            db, MemoryShortTerm, workspace_id, total
        )

        yesterday = datetime.utcnow() - timedelta(hours=24)
        recent_24h = (
            base.filter(MemoryShortTerm.created_at >= yesterday).count()
        )

        # 5 most recent memories (content preview only)
        recent = _get_memory_stats_recent(MemoryShortTerm, base)

        return {
            "total_memories": total,
            "by_type": by_type,
            "by_level": by_level,
            "agents_with_memories": agents_with_memories,
            "recent_24h": recent_24h,
            "recent": recent,
        }
    except Exception as e:
        # CodeQL py/stack-trace-exposure: the exception's text stays in the server log.
        logger.error("Failed to get memory stats for workspace %s: %s", workspace_id, e, exc_info=True)
        return {"total_memories": 0, "by_type": {}, "by_level": {}, "recent": [],
                "error": "Could not read memory stats"}

