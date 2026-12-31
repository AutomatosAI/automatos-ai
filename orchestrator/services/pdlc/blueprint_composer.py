"""PRD-326 Wave 2A (US-201): Cross-island Automation Blueprint composer.

Enforces strict trusted-input-only binding:
- ``spec_deliverable_id`` MUST reference an existing workspace-scoped ``living_spec@1``
  Deliverable derived from a human-locked ``PRD-306`` ``grill_me_card@1``.
- NEVER derives ``connector_action``, ``redact_fields``, ``env_name``, or ``allowlist``
  from PR heads, issue bodies, commit messages, or repository files.
- NEVER auto-elevates a ``read_only`` Composio connection; instead returns an inline
  ``connect_app@1`` card (``scope_tier="write_approved"``, ``forceReauth=True``).
- Persists sanitized ``automation_blueprint@1`` YAML with ZERO plaintext secrets and
  ZERO raw email allowlists.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
from uuid import UUID

import yaml
from sqlalchemy import func, inspect as sa_inspect, text
from sqlalchemy.orm import Session

from core.composio.scope_tiers import SCOPE_TIER_READ_ONLY, SCOPE_TIER_STANDARD, SCOPE_TIER_WRITE_APPROVED
from core.models.composio import ComposioConnection, ComposioEntity
from core.models.composio_cache import ComposioActionCache
from core.models.pdlc_apps import PdlcApp
from core.models.pdlc_blueprints import (
    BLUEPRINT_STATUS_ACTIVE,
    BLUEPRINT_STATUS_DRAFT,
    PdlcAutomationBlueprint,
    SECRET_DELIVERY_EXTERNAL_SECRETS,
)
from core.models.pdlc_environments import ENV_STATUS_ARCHIVED, PdlcAppEnvironment
from core.models.workflow_definitions import WorkflowRun
from services.pdlc.ha_guardrails import evaluate_app_multi_replica_advisories
from services.pdlc.k8s_manifest_renderer import derive_server_egress_hosts
from services.pdlc.living_spec import ARTIFACT_TYPE_LIVING_SPEC
from services.pdlc.secret_bridge import assert_no_plaintext_secrets, validate_delivery_mode
from services.workflow_engine import webhook_profiles
from services.workflow_engine.checks.composio_actions import parse_composio_check_name

BLUEPRINT_SCHEMA_VERSION = "automation_blueprint@1"
BLUEPRINT_APPROVAL_SCHEMA_VERSION = "blueprint_approval@1"
DEFAULT_REDACT_FIELDS: Tuple[str, ...] = ("recipient_email", "customer_email", "shipping_address")
ALLOWED_BLUEPRINT_PROFILES: Tuple[str, ...] = (
    webhook_profiles.DDEF_HMAC,
    webhook_profiles.SHOPIFY_HMAC,
    webhook_profiles.STANDARD_WEBHOOKS,
)
SECRET_ENV_KEY_DEFAULT = "NOTIFICATION_WEBHOOK_SECRET"
URL_ENV_KEY_DEFAULT = "NOTIFICATION_WEBHOOK_URL"

_EVENT_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{1,118}$")
_REDACT_PATH_RE = re.compile(r"^[A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]+)*$")
_SLUG_RE = re.compile(r"[^a-z0-9-]+")
_UNTRUSTED_KEYS = frozenset({
    "pr_head", "pr_body", "pr_title", "issue_body", "issue_text",
    "commit_message", "repo_file", "untrusted_source",
})
_WRITE_TIERS = frozenset({SCOPE_TIER_WRITE_APPROVED, SCOPE_TIER_STANDARD, "full_write"})


class BlueprintError(ValueError):
    """Raised when blueprint inputs, spec binding, or security invariants fail."""

    def __init__(self, message: str, *, status_code: int = 400, extra: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.extra = extra or {}


@dataclass(frozen=True)
class ComposioConnectionCheck:
    app_upper: str
    connected: bool
    has_write_tier: bool
    tier: str
    account_alias: Optional[str]
    connect_app_card: Optional[Dict[str, Any]]


@dataclass(frozen=True)
class ComposeBlueprintResult:
    blueprint: PdlcAutomationBlueprint
    connect_app_card: Optional[Dict[str, Any]]
    stg_preview: Dict[str, Any]
    approval_card: Dict[str, Any]


def slugify(raw: str, fallback: str = "app", limit: int = 36) -> str:
    cleaned = _SLUG_RE.sub("-", str(raw or "").strip().lower()).strip("-")
    if not cleaned or not cleaned[0].isalpha():
        cleaned = f"{fallback}-{cleaned}" if cleaned else fallback
    return cleaned[:limit].rstrip("-")


def normalize_allowlist(raw_list: Sequence[str]) -> List[str]:
    """Normalize and validate staging allowlist entries (rejecting secret-shaped strings)."""
    out: List[str] = []
    seen: set[str] = set()
    for item in raw_list:
        val = str(item or "").strip().lower()
        if not val or len(val) > 254:
            continue
        assert_no_plaintext_secrets(val)
        if val not in seen:
            seen.add(val)
            out.append(val)
    return sorted(out)


def allowlist_sha256(normalized_allowlist: Sequence[str]) -> str:
    canonical = json.dumps(list(normalized_allowlist), separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def normalize_redact_fields(extra_fields: Optional[Sequence[str]]) -> List[str]:
    """Merge mandatory GDPR PII ``redact_fields`` with any validated caller-supplied paths."""
    merged: List[str] = list(DEFAULT_REDACT_FIELDS)
    for raw in extra_fields or ():
        path = str(raw or "").strip()
        if not path:
            continue
        if not _REDACT_PATH_RE.fullmatch(path):
            raise BlueprintError(f"Invalid redact_fields path: {path!r}.", status_code=422)
        if path not in merged:
            merged.append(path)
    return merged


def _reject_untrusted_inputs(extra_inputs: Optional[Mapping[str, Any]]) -> None:
    if not isinstance(extra_inputs, Mapping):
        return
    found = sorted(set(extra_inputs.keys()) & _UNTRUSTED_KEYS)
    if found:
        raise BlueprintError(
            f"Untrusted input source(s) forbidden for blueprint composition: {', '.join(found)}.",
            status_code=400,
        )


def validate_locked_living_spec(db: Session, workspace_id: UUID, spec_deliverable_id: UUID) -> Dict[str, Any]:
    """Verify ``spec_deliverable_id`` is a workspace-scoped ``living_spec@1`` derived from a locked interview."""
    if db.bind is None or not sa_inspect(db.bind).has_table("deliverables"):
        raise BlueprintError("Deliverables table is unavailable; cannot verify living_spec@1.", status_code=503)
    row = db.execute(
        text(
            "SELECT id, title, artifact_type, extra FROM deliverables "
            "WHERE id = :did AND workspace_id = :ws_id AND deleted_at IS NULL"
        ),
        {"did": str(spec_deliverable_id), "ws_id": str(workspace_id)},
    ).fetchone()
    if row is None or str(row[2] or "") != ARTIFACT_TYPE_LIVING_SPEC:
        raise BlueprintError(
            "spec_deliverable_id must reference an existing workspace-scoped living_spec@1 Deliverable.",
            status_code=404,
        )
    extra = row[3] if isinstance(row[3], Mapping) else {}
    if str(extra.get("schema_version") or "") != "living_spec@1":
        raise BlueprintError("Deliverable is not a canonical living_spec@1 artifact.", status_code=422)
    if extra.get("l0_bypass") is True or not str(extra.get("source_interview_id") or "").strip():
        raise BlueprintError(
            "Automation blueprints require a living_spec@1 compiled from a human-locked PRD-306 grill_me_card@1.",
            status_code=422,
        )
    return {"id": str(row[0]), "title": str(row[1] or ""), "extra": dict(extra)}


def inspect_write_connection(
    db: Session, workspace_id: UUID, connector_action: str,
) -> ComposioConnectionCheck:
    """Check whether workspace has an active ``write_approved`` (or ``standard``) Composio connection."""
    parsed = parse_composio_check_name(connector_action)
    if parsed is None:
        raise BlueprintError(
            f"Invalid connector_action {connector_action!r}; expected 'composio.<app>.<action>'.",
            status_code=422,
        )
    app_upper, _ = parsed
    rows = (
        db.query(ComposioConnection)
        .join(ComposioEntity, ComposioEntity.id == ComposioConnection.entity_id)
        .filter(
            ComposioEntity.workspace_id == workspace_id,
            func.upper(ComposioConnection.app_name) == app_upper,
            func.lower(ComposioConnection.status) == "active",
        )
        .order_by(ComposioConnection.id.asc())
        .all()
    )
    write_row = next((r for r in rows if str(r.scope_tier or "").lower() == SCOPE_TIER_WRITE_APPROVED), None)
    std_row = next((r for r in rows if str(r.scope_tier or "").lower() in _WRITE_TIERS), None)
    chosen = write_row or std_row
    if chosen is not None:
        tier = str(chosen.scope_tier or SCOPE_TIER_STANDARD).lower()
        return ComposioConnectionCheck(app_upper, True, True, tier, str(chosen.alias or "default"), None)
    has_ro = bool(rows)
    reason = (
        f"Upgrade {app_upper.title()} from read_only to write_approved to run '{connector_action}'."
        if has_ro
        else f"Connect {app_upper.title()} with write_approved access to run '{connector_action}'."
    )
    card = {
        "type": "connect_app@1",
        "app_name": app_upper,
        "display_name": app_upper.title(),
        "scope_tier": SCOPE_TIER_WRITE_APPROVED,
        "forceReauth": True,
        "reason": reason,
    }
    return ComposioConnectionCheck(app_upper, has_ro, False, SCOPE_TIER_READ_ONLY if has_ro else "missing", None, card)


def _validate_compose_fields(
    trigger_event: str, webhook_profile: str, connector_action: str, secret_delivery_mode: str,
) -> Tuple[str, str, str, str]:
    ev = str(trigger_event or "").strip().lower()
    if not _EVENT_RE.fullmatch(ev):
        raise BlueprintError("trigger_event must match ^[a-z0-9][a-z0-9._-]{1,118}$.", status_code=422)
    prof = str(webhook_profile or webhook_profiles.DDEF_HMAC).strip().lower()
    if prof not in ALLOWED_BLUEPRINT_PROFILES:
        raise BlueprintError(
            f"Unsupported webhook_profile {webhook_profile!r}; expected {', '.join(ALLOWED_BLUEPRINT_PROFILES)}.",
            status_code=422,
        )
    action = str(connector_action or "").strip().lower()
    if parse_composio_check_name(action) is None:
        raise BlueprintError(
            f"Invalid connector_action {connector_action!r}; expected 'composio.<app>.<action>'.",
            status_code=422,
        )
    try:
        delivery_mode = validate_delivery_mode(secret_delivery_mode)
    except ValueError as exc:
        raise BlueprintError(str(exc), status_code=422) from None
    return ev, prof, action, delivery_mode


def _companion_spec_entry(
    env_name: str,
    app_slug: str,
    short_id: str,
    connector_action: str,
    redact_fields: Sequence[str],
    status: str,
) -> Dict[str, Any]:
    return {
        "env_name": env_name,
        "workflow_slug": f"{app_slug}-{env_name}-{short_id[-6:]}",
        "connector_action": connector_action,
        "required_scope_tier": SCOPE_TIER_WRITE_APPROVED,
        "llm_tokens_at_runtime": 0,
        "subject_prefix": "[STG] " if env_name == "stg" else "",
        "redact_fields": list(redact_fields),
        "secret_env_key": SECRET_ENV_KEY_DEFAULT,
        "url_env_key": URL_ENV_KEY_DEFAULT,
        "status": status,
    }


def _blueprint_guardrails(
    *,
    multi_replica_advisories: Sequence[Mapping[str, Any]] = (),
) -> Dict[str, Any]:
    hosts = derive_server_egress_hosts("live")
    guardrails: Dict[str, Any] = {
        "ssrf_no_redirect": True,
        "allowed_webhook_host": hosts[0] if hosts else None,
        "allowed_webhook_hosts": list(hosts),
    }
    if multi_replica_advisories:
        first = dict(multi_replica_advisories[0])
        guardrails["multi_replica_shared_state"] = {
            "replicas": first.get("replicas"),
            "recommended_backends": list(first.get("recommended_backends") or ("redis", "postgres")),
            "recommended_dedup_headers": list(
                first.get("recommended_dedup_headers") or ("X-Ddef-Delivery-Id", "X-Shopify-Webhook-Id")
            ),
            "advisory": first.get("message"),
        }
    return guardrails


def render_blueprint_yaml(
    *,
    blueprint_short_id: str,
    app_id: UUID,
    app_slug: str,
    spec_deliverable_id: UUID,
    trigger_event: str,
    webhook_profile: str,
    connector_action: str,
    redact_fields: Sequence[str],
    secret_delivery_mode: str,
    stg_status: str = "draft",
    prod_status: str = "staged_pending_approval",
    prod_approval_grant_id: Optional[int] = None,
    multi_replica_advisories: Sequence[Mapping[str, Any]] = (),
) -> Tuple[str, str]:
    """Render sanitized ``automation_blueprint@1`` YAML (zero secrets, zero raw allowlists)."""
    doc: Dict[str, Any] = {
        "schema_version": BLUEPRINT_SCHEMA_VERSION,
        "blueprint_id": blueprint_short_id,
        "app_id": str(app_id),
        "spec_deliverable_id": str(spec_deliverable_id),
        "trigger_event": trigger_event,
        "webhook_profile": webhook_profile,
        "guardrails": _blueprint_guardrails(multi_replica_advisories=multi_replica_advisories),
        "companion_workflows": [
            _companion_spec_entry("stg", app_slug, blueprint_short_id, connector_action, redact_fields, stg_status),
            _companion_spec_entry("prod", app_slug, blueprint_short_id, connector_action, redact_fields, prod_status),
        ],
        "secret_delivery": {
            "mode": secret_delivery_mode,
            "per_env_isolated": True,
            "plaintext_in_git": False,
        },
        "prod_approval_grant_id": prod_approval_grant_id,
    }
    raw_yaml = yaml.safe_dump(doc, sort_keys=False)
    digest = hashlib.sha256(raw_yaml.encode("utf-8")).hexdigest()
    full_yaml = f"{raw_yaml}digest_sha256: {digest}\n"
    assert_no_plaintext_secrets(full_yaml)
    return full_yaml, digest


_RECIPIENT_KEYS = frozenset({"recipient_email", "to", "recipient"})
_SUBJECT_KEYS = frozenset({"subject", "title"})
_BODY_KEYS = frozenset({"body", "message", "text", "content"})
_SEMANTIC_STRING_KEYS = _RECIPIENT_KEYS | _SUBJECT_KEYS | _BODY_KEYS


def _bind_string_action_field(field_name: str) -> str:
    low = field_name.strip().lower()
    if low in _RECIPIENT_KEYS or low.endswith("_email"):
        return "${format-event.recipient_email}"
    if low in _SUBJECT_KEYS or "subject" in low:
        return "${format-event.subject}"
    if low in _BODY_KEYS:
        return "${format-event.body}"
    return "${format-event.summary}"


def _bind_schema_field(key: str, prop_spec: Any) -> str:
    ptype = str(prop_spec.get("type") or "string") if isinstance(prop_spec, Mapping) else "string"
    if ptype == "string":
        return _bind_string_action_field(key)
    if ptype in ("integer", "number"):
        return "${format-event.event_count}"
    if ptype == "boolean":
        return "${format-event.is_live}"
    return "${payload}"


def _composio_check_inputs(db: Session, connector_action: str) -> Optional[Dict[str, str]]:
    parsed = parse_composio_check_name(connector_action)
    if parsed is None:
        return None
    app_upper, slug_lower = parsed
    cached = (
        db.query(ComposioActionCache)
        .filter(
            ComposioActionCache.app_name == app_upper,
            func.lower(ComposioActionCache.action_slug).in_(
                (slug_lower, slug_lower.replace("_", "-"), slug_lower.replace("-", "_"))
            ),
        )
        .first()
    )
    if cached is None:
        return None
    schema = cached.input_schema if isinstance(cached.input_schema, Mapping) else {}
    required = [k for k in (schema.get("required") or []) if isinstance(k, str)]
    props = schema.get("properties") if isinstance(schema.get("properties"), Mapping) else {}
    out: Dict[str, str] = {key: _bind_schema_field(key, props.get(key)) for key in required}
    for key, prop_spec in props.items():
        if isinstance(key, str) and key not in out and key.strip().lower() in _SEMANTIC_STRING_KEYS:
            out[key] = _bind_schema_field(key, prop_spec)
    return out


def _build_prod_composio_step(
    db: Session, connector_action: str, account_alias: Optional[str],
) -> Dict[str, Any]:
    if not account_alias or parse_composio_check_name(connector_action) is None:
        raise BlueprintError(
            f"Prod companion workflow requires a valid connector_action and write account alias for '{connector_action}'.",
            status_code=422,
        )
    check_inputs = _composio_check_inputs(db, connector_action)
    if check_inputs is None:
        raise BlueprintError(
            f"Composio action '{connector_action}' metadata is not cached; refusing audit-only downgrade for prod.",
            status_code=409,
        )
    return {
        "id": "dispatch-action",
        "title": f"Execute {connector_action}",
        "after": ["format-event"],
        "check": connector_action,
        "account": account_alias,
        "without_approval": True,
        "with": check_inputs,
    }


def _build_companion_steps(
    db: Session,
    *,
    env_name: str,
    trigger_event: str,
    webhook_profile: str,
    connector_action: str,
    account_alias: Optional[str],
    use_composio_step: bool,
) -> List[Dict[str, Any]]:
    prefix = "[STG] " if env_name == "stg" else ""
    is_shopify = webhook_profile == webhook_profiles.SHOPIFY_HMAC
    id_expr = "to_text(coalesce(get(payload, 'id'), get(payload, 'order_number'), 'unknown'))" if is_shopify else "event_id"
    format_step: Dict[str, Any] = {
        "id": "format-event",
        "title": f"Format {env_name.upper()} event",
        "transform": {
            "sets": {
                "event_id": id_expr,
                "recipient_email": "to_text(coalesce(get(payload, 'recipient_email'), get(payload, 'email'), ''))",
                "subject": f"concat('{prefix}{trigger_event}: ', {id_expr})",
                "body": f"concat('{prefix}', {id_expr}, ' (', '{trigger_event}', ')')",
                "summary": f"concat('{prefix}', {id_expr}, ' (', '{trigger_event}', ')')",
                "event_count": "1",
                "is_live": "true" if env_name == "prod" else "false",
            }
        },
        "gives": {
            "event_id": "text", "recipient_email": "text", "subject": "text",
            "body": "text", "summary": "text", "event_count": "number", "is_live": "yes/no",
        },
    }
    second = (
        _build_prod_composio_step(db, connector_action, account_alias)
        if use_composio_step
        else {
            "id": "notify-audit",
            "title": f"Record {env_name.upper()} deterministic audit",
            "after": ["format-event"],
            "tell": ["role:admin"],
            "says": "${format-event.summary}",
        }
    )
    return [format_step, second]


def render_companion_workflow_yaml(
    db: Session,
    *,
    workflow_slug: str,
    title: str,
    trigger_event: str,
    webhook_profile: str,
    redact_fields: Sequence[str],
    env_name: str,
    connector_action: str,
    account_alias: Optional[str],
    use_composio_step: bool,
) -> str:
    """Render a deterministic ``PRD-324`` companion workflow (0 LLM tokens, mandatory PII redaction)."""
    steps = _build_companion_steps(
        db, env_name=env_name, trigger_event=trigger_event, webhook_profile=webhook_profile,
        connector_action=connector_action, account_alias=account_alias, use_composio_step=use_composio_step,
    )
    is_shopify = webhook_profile == webhook_profiles.SHOPIFY_HMAC
    facts = {"payload": "json"} if is_shopify else {"event_id": "text", "payload": "json"}
    starts_with = {"payload": "${body}"} if is_shopify else {"event_id": "${body.event_id}", "payload": "${body}"}
    about = f"{trigger_event} (Shopify webhook)" if is_shopify else f"{trigger_event} (${{event_id}})"
    doc = {
        "name": slugify(workflow_slug, fallback="bp", limit=60),
        "title": title[:120],
        "about": about,
        "facts": facts,
        "starts": {
            "by": "webhook",
            "profile": webhook_profile,
            "redact_fields": list(redact_fields),
            "with": starts_with,
        },
        "steps": steps,
    }
    return yaml.safe_dump(doc, sort_keys=False)


def _prod_env_summary(db: Session, workspace_id: UUID, app: PdlcApp) -> Tuple[str, int]:
    prod_env = (
        db.query(PdlcAppEnvironment)
        .filter(
            PdlcAppEnvironment.workspace_id == workspace_id,
            PdlcAppEnvironment.app_id == app.id,
            PdlcAppEnvironment.env_name == "prod",
            PdlcAppEnvironment.status != ENV_STATUS_ARCHIVED,
        )
        .first()
    )
    return (prod_env.namespace if prod_env else f"{slugify(app.name)}-prod"), (int(prod_env.replicas) if prod_env else 2)


def _build_to_approve(
    db: Session, workspace_id: UUID, app: PdlcApp, bp: PdlcAutomationBlueprint, approved_digest: Optional[str],
) -> Dict[str, Any]:
    """The card's build. Once approved (``approved_digest``) the card shows that one and asks for nothing more."""
    if approved_digest is not None:
        return {"build": None, "image_digest": approved_digest}
    # Imported here: the rules it reads live in ``blueprint_lifecycle``, which imports this module.
    from services.pdlc.build_to_approve import approval_card_fields

    fields = approval_card_fields(db, workspace_id, app, bp)
    waiting = bp.status != BLUEPRINT_STATUS_ACTIVE  # on already: a build that could renew it is not the one that was approved
    return {**fields, "image_digest": fields["build"]["image_digest"] if waiting else None}


def build_approval_card(
    db: Session,
    workspace_id: UUID,
    app: PdlcApp,
    bp: PdlcAutomationBlueprint,
    *,
    conn_check: Optional[ComposioConnectionCheck] = None,
    scorecard_verified_good: bool = False,
    image_digest: Optional[str] = None,
) -> Dict[str, Any]:
    """Build a sanitized ``blueprint_approval@1`` card (zero secrets, zero raw allowlists)."""
    meta = bp.secret_metadata if isinstance(bp.secret_metadata, Mapping) else {}
    stg_meta = meta.get("stg_preview") if isinstance(meta.get("stg_preview"), Mapping) else {}
    connector_action = str(stg_meta.get("connector_action") or "composio.gmail.gmail_send_email")
    redact_fields = list(stg_meta.get("redact_fields") or DEFAULT_REDACT_FIELDS)
    delivery_mode = str(meta.get("secret_delivery_mode") or SECRET_DELIVERY_EXTERNAL_SECRETS)
    check = conn_check or inspect_write_connection(db, workspace_id, connector_action)
    prod_ns, prod_replicas = _prod_env_summary(db, workspace_id, app)
    wf_ids = bp.companion_workflow_ids if isinstance(bp.companion_workflow_ids, Mapping) else {}
    staging_verified = bool(wf_ids.get("stg")) or bp.status in ("staged", "awaiting_prod_approval", "active")
    advisories = evaluate_app_multi_replica_advisories(db, workspace_id, app)
    guardrails = _blueprint_guardrails(multi_replica_advisories=advisories)
    build_fields = _build_to_approve(db, workspace_id, app, bp, image_digest)
    scorecard_ok = scorecard_verified_good or bool((build_fields["build"] or {}).get("available"))
    return {
        "type": BLUEPRINT_APPROVAL_SCHEMA_VERSION, "schema_version": BLUEPRINT_APPROVAL_SCHEMA_VERSION,
        "blueprint_id": str(bp.id), "app_id": str(app.id), "app_name": app.name, "status": bp.status,
        "trigger_event": bp.trigger_event, "webhook_profile": bp.webhook_profile,
        "connector_action": connector_action, "required_scope_tier": SCOPE_TIER_WRITE_APPROVED,
        "connection_ready": bool(check.has_write_tier), "connect_app_needed": not bool(check.has_write_tier),
        "connection_tier": check.tier, "llm_tokens_at_runtime": 0, "redact_fields": redact_fields,
        "secret_delivery_mode": delivery_mode, "per_env_isolated": True, "plaintext_in_git": False,
        "stg_verified": staging_verified, "scorecard_verified": scorecard_ok,
        "prod_namespace": prod_ns, "prod_replicas": prod_replicas, **build_fields,
        "guardrails": guardrails, "advisories": advisories,
        "source_run_id": str(bp.source_run_id) if bp.source_run_id else None,
        "approval_grant_id": bp.prod_approval_grant_id, "digest_sha256": bp.digest_sha256,
        "plain_english_summary": (
            f"Deterministic {bp.webhook_profile} workflow for '{bp.trigger_event}' -> {connector_action} "
            f"($0.00 LLM cost, {len(redact_fields)} PII fields redacted)."
        ),
    }


def serialize_blueprint(bp: PdlcAutomationBlueprint) -> Dict[str, Any]:
    meta = bp.secret_metadata if isinstance(bp.secret_metadata, Mapping) else {}
    stg = meta.get("stg_preview") if isinstance(meta.get("stg_preview"), Mapping) else {}
    return {
        "id": str(bp.id),
        "workspace_id": str(bp.workspace_id),
        "app_id": str(bp.app_id),
        "spec_deliverable_id": str(bp.spec_deliverable_id) if bp.spec_deliverable_id else None,
        "source_run_id": str(bp.source_run_id) if bp.source_run_id else None,
        "trigger_event": bp.trigger_event,
        "webhook_profile": bp.webhook_profile,
        "connector_action": stg.get("connector_action"),
        "redact_fields": list(stg.get("redact_fields") or DEFAULT_REDACT_FIELDS),
        "allowlist_count": int(stg.get("allowlist_count") or 0),
        "allowlist_sha256": stg.get("allowlist_sha256"),
        "secret_delivery_mode": meta.get("secret_delivery_mode") or SECRET_DELIVERY_EXTERNAL_SECRETS,
        "blueprint_yaml": bp.blueprint_yaml,
        "companion_workflow_ids": dict(bp.companion_workflow_ids or {}),
        "secret_metadata": dict(bp.secret_metadata or {}),
        "prod_approval_grant_id": bp.prod_approval_grant_id,
        "digest_sha256": bp.digest_sha256,
        "status": bp.status,
        "created_by": bp.created_by,
        "staged_by": bp.staged_by,
        "created_at": bp.created_at.isoformat() if bp.created_at else None,
        "updated_at": bp.updated_at.isoformat() if bp.updated_at else None,
    }


def _build_initial_blueprint_row(
    db: Session,
    workspace_id: UUID,
    app: PdlcApp,
    *,
    spec_deliverable_id: UUID,
    source_run_id: Optional[UUID],
    trigger_event: str,
    webhook_profile: str,
    actor_id: Optional[int],
) -> PdlcAutomationBlueprint:
    bp = PdlcAutomationBlueprint(
        workspace_id=workspace_id,
        app_id=app.id,
        spec_deliverable_id=spec_deliverable_id,
        source_run_id=source_run_id,
        trigger_event=trigger_event,
        webhook_profile=webhook_profile,
        blueprint_yaml="",
        companion_workflow_ids={},
        secret_metadata={},
        digest_sha256="",
        status=BLUEPRINT_STATUS_DRAFT,
        created_by=actor_id,
    )
    db.add(bp)
    db.flush()
    return bp


def _build_initial_metadata(
    delivery_mode: str,
    action: str,
    prof: str,
    clean_redact: List[str],
    allow_hash: str,
    allow_count: int,
    *,
    guardrails: Optional[Mapping[str, Any]] = None,
    advisories: Sequence[Mapping[str, Any]] = (),
) -> Dict[str, Any]:
    meta = {
        "secret_delivery_mode": delivery_mode,
        "plaintext_in_git": False,
        "guardrails": dict(guardrails or _blueprint_guardrails()),
        "advisories": [dict(a) for a in advisories],
        "stg_preview": {
            "env_name": "stg", "connector_action": action, "webhook_profile": prof,
            "redact_fields": clean_redact, "allowlist_sha256": allow_hash,
            "allowlist_count": allow_count, "subject_prefix": "[STG] ",
        },
        "envs": {},
    }
    assert_no_plaintext_secrets(meta)
    return meta


def _validate_optional_source_run(db: Session, workspace_id: UUID, source_run_id: Optional[UUID]) -> None:
    if source_run_id is None:
        return
    found = (
        db.query(WorkflowRun.id)
        .filter(WorkflowRun.id == source_run_id, WorkflowRun.workspace_id == workspace_id)
        .first()
    )
    if found is None:
        raise BlueprintError("source_run_id not found in this workspace.", status_code=404)


def _build_stg_preview(
    action: str, prof: str, clean_redact: List[str], clean_allowlist: List[str], allow_hash: str,
) -> Dict[str, Any]:
    return {
        "env_name": "stg", "connector_action": action, "webhook_profile": prof, "redact_fields": clean_redact,
        "allowlist": clean_allowlist, "allowlist_sha256": allow_hash, "subject_prefix": "[STG] ",
    }


def compose_blueprint(
    db: Session, workspace_id: UUID, *, app: PdlcApp, spec_deliverable_id: UUID, source_run_id: Optional[UUID],
    trigger_event: str, webhook_profile: str, connector_action: str, redact_fields: Optional[Sequence[str]] = None,
    stg_allowlist: Sequence[str] = (), secret_delivery_mode: str = SECRET_DELIVERY_EXTERNAL_SECRETS,
    actor_id: Optional[int] = None, extra_inputs: Optional[Mapping[str, Any]] = None,
) -> ComposeBlueprintResult:
    """Compose and persist a sanitized ``automation_blueprint@1`` draft from trusted inputs only."""
    _reject_untrusted_inputs(extra_inputs)
    spec_info = validate_locked_living_spec(db, workspace_id, spec_deliverable_id)
    _validate_optional_source_run(db, workspace_id, source_run_id)
    ev, prof, action, delivery_mode = _validate_compose_fields(
        trigger_event, webhook_profile, connector_action, secret_delivery_mode,
    )
    clean_redact, clean_allowlist = normalize_redact_fields(redact_fields), normalize_allowlist(stg_allowlist)
    allow_hash, conn_check = allowlist_sha256(clean_allowlist), inspect_write_connection(db, workspace_id, action)
    advisories = evaluate_app_multi_replica_advisories(db, workspace_id, app, spec_extra=spec_info.get("extra"))
    bp = _build_initial_blueprint_row(
        db, workspace_id, app, spec_deliverable_id=spec_deliverable_id,
        source_run_id=source_run_id, trigger_event=ev, webhook_profile=prof, actor_id=actor_id,
    )
    bp.blueprint_yaml, bp.digest_sha256 = render_blueprint_yaml(
        blueprint_short_id=f"bp_{bp.id.hex[:8]}", app_id=app.id, app_slug=slugify(app.name),
        spec_deliverable_id=spec_deliverable_id, trigger_event=ev, webhook_profile=prof,
        connector_action=action, redact_fields=clean_redact, secret_delivery_mode=delivery_mode,
        multi_replica_advisories=advisories,
    )
    bp.secret_metadata = _build_initial_metadata(
        delivery_mode, action, prof, clean_redact, allow_hash, len(clean_allowlist),
        guardrails=_blueprint_guardrails(multi_replica_advisories=advisories), advisories=advisories,
    )
    db.flush()
    stg_preview = _build_stg_preview(action, prof, clean_redact, clean_allowlist, allow_hash)
    return ComposeBlueprintResult(
        bp, conn_check.connect_app_card, stg_preview, build_approval_card(db, workspace_id, app, bp, conn_check=conn_check),
    )
