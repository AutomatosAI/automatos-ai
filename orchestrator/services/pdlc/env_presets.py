"""PRD-326 Wave 1 (US-102): Built-in 3-stage environment preset & workspace management.

Auto-seeds ``dev`` (sandbox) -> ``stg`` (allowlist) -> ``prod`` (live + human approval)
when a new ``PdlcApp`` is registered, respecting ``workspace.settings.pdlc_default_env_preset``.
Non-destructive on preset switching: stages with existing promotion history are archived
instead of cascade-deleted.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Mapping, Optional, Sequence
from uuid import UUID

from sqlalchemy.orm import Session

from core.models.pdlc_apps import PdlcApp
from core.models.pdlc_environments import (
    BRIDGE_MODE_GITOPS_PR,
    DEPLOY_BRIDGE_MODES,
    ENV_PRESET_CUSTOM,
    ENV_PRESET_SINGLE_STAGE,
    ENV_PRESET_THREE_STAGE_K8S,
    ENV_PRESETS,
    ENV_STATUS_ARCHIVED,
    ENV_STATUS_CONFIGURED,
    GUARDRAIL_ALLOWLIST,
    GUARDRAIL_LIVE,
    GUARDRAIL_MODES,
    GUARDRAIL_SANDBOX,
    PdlcAppEnvironment,
    PdlcEnvironmentPromotion,
)
from core.models.workspaces import Workspace
from core.workspaces.audit import AuditService
from services.pdlc.ha_guardrails import (
    ADVISORY_CODE_MULTI_REPLICA as ADVISORY_CODE_MULTI_REPLICA,
    evaluate_app_multi_replica_advisories as evaluate_app_multi_replica_advisories,
    evaluate_multi_replica_advisories as evaluate_multi_replica_advisories,
)
from services.pdlc.k8s_manifest_renderer import (
    ALLOWED_SECRET_SYNC_MODES,
    SECRET_SYNC_EXTERNAL_SECRETS,
    derive_server_egress_hosts,
    sanitize_dns_slug,
)

DEFAULT_WORKSPACE_ENV_PRESET = ENV_PRESET_THREE_STAGE_K8S

_SMALL_QUOTA: Dict[str, str] = {
    "requests.cpu": "500m",
    "requests.memory": "512Mi",
    "limits.cpu": "1",
    "limits.memory": "1Gi",
    "pods": "4",
}
_PROD_QUOTA: Dict[str, str] = {
    "requests.cpu": "1",
    "requests.memory": "1Gi",
    "limits.cpu": "2",
    "limits.memory": "2Gi",
    "pods": "8",
}
_FORBIDDEN_BRIDGE_KEYS = frozenset({
    "secret", "secrets", "password", "token", "api_key", "private_key",
    "stringdata", "string_data", "data", "egress_hosts", "allowed_hosts",
})
_SECRET_VALUE_RE = re.compile(
    r"(?:"
    r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b|"
    r"\bgithub_pat_[A-Za-z0-9_]{20,}\b|"
    r"\bgtok_[A-Za-z0-9._-]{8,}\b|"
    r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b|"
    r"\bBearer\s+[A-Za-z0-9._-]{16,}\b|"
    r"\bsk-[A-Za-z0-9_-]{16,}\b|"
    r"\bAKIA[0-9A-Z]{16}\b|"
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----"
    r")"
)
_SAFE_SLUG_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$")


class EnvironmentConfigError(ValueError):
    """Raised when environment preset or stage configuration fails validation."""


def needs_approval(env: PdlcAppEnvironment) -> bool:
    """Whether nothing goes to ``env`` without a yes. Production always needs one, whatever its row says."""
    return bool(env.require_human_approval) or env.env_name == "prod"


def app_slug_for(app: PdlcApp) -> str:
    """Derive a safe Kubernetes DNS-1123 slug for a PDLC app."""
    return sanitize_dns_slug(app.name or app.repository.split("/")[-1], fallback="app", max_len=40)


def resolve_workspace_default_env_preset(db: Session, workspace_id: UUID) -> str:
    """Read ``workspace.settings.pdlc_default_env_preset`` (defaults to ``three_stage_k8s``)."""
    ws = db.query(Workspace).filter(Workspace.id == workspace_id).first()
    settings = ws.settings if ws is not None and isinstance(ws.settings, Mapping) else {}
    raw = str(settings.get("pdlc_default_env_preset") or DEFAULT_WORKSPACE_ENV_PRESET).strip().lower()
    return raw if raw in ENV_PRESETS else DEFAULT_WORKSPACE_ENV_PRESET


def _stage_spec(
    slug: str,
    env_name: str,
    order: int,
    guardrail: str,
    *,
    require_approval: bool,
    replicas: int,
    bridge: str,
    quota: Mapping[str, str],
) -> Dict[str, Any]:
    return {
        "env_name": env_name,
        "stage_order": order,
        "namespace": f"{slug}-{env_name}",
        "guardrail_mode": guardrail,
        "require_human_approval": require_approval,
        "replicas": replicas,
        "deploy_bridge_mode": bridge,
        "bridge_config": {"secret_sync": SECRET_SYNC_EXTERNAL_SECRETS},
        "network_policy_egress_hosts": derive_server_egress_hosts(guardrail),
        "resource_quota": dict(quota),
    }


def build_preset_stage_specs(
    slug: str,
    preset: str = ENV_PRESET_THREE_STAGE_K8S,
    *,
    deploy_bridge_mode: str = BRIDGE_MODE_GITOPS_PR,
) -> List[Dict[str, Any]]:
    """Build ordered environment stage specifications for a named preset."""
    clean_preset = str(preset or ENV_PRESET_THREE_STAGE_K8S).strip().lower()
    if clean_preset not in (ENV_PRESET_THREE_STAGE_K8S, ENV_PRESET_SINGLE_STAGE):
        raise EnvironmentConfigError(
            f"Unsupported env preset '{preset}'. Expected '{ENV_PRESET_THREE_STAGE_K8S}' or '{ENV_PRESET_SINGLE_STAGE}'."
        )
    bridge = deploy_bridge_mode if deploy_bridge_mode in DEPLOY_BRIDGE_MODES else BRIDGE_MODE_GITOPS_PR
    if clean_preset == ENV_PRESET_SINGLE_STAGE:
        return [
            _stage_spec(
                slug, "prod", 1, GUARDRAIL_LIVE,
                require_approval=True, replicas=2, bridge=bridge, quota=_PROD_QUOTA,
            ),
        ]
    return [
        _stage_spec(slug, "dev", 1, GUARDRAIL_SANDBOX, require_approval=False, replicas=1, bridge=bridge, quota=_SMALL_QUOTA),
        _stage_spec(slug, "stg", 2, GUARDRAIL_ALLOWLIST, require_approval=False, replicas=1, bridge=bridge, quota=_SMALL_QUOTA),
        _stage_spec(slug, "prod", 3, GUARDRAIL_LIVE, require_approval=True, replicas=2, bridge=bridge, quota=_PROD_QUOTA),
    ]


def _scan_bridge_value(val: Any, path: str, *, depth: int = 0) -> None:
    if depth > 8:
        raise EnvironmentConfigError(f"{path} exceeds maximum bridge_config nesting depth.")
    if isinstance(val, str):
        if _SECRET_VALUE_RE.search(val):
            raise EnvironmentConfigError(f"{path} must not contain plaintext secrets or private keys.")
        return
    if isinstance(val, Mapping):
        for k, v in val.items():
            key_str = str(k).strip()
            if key_str.lower() in _FORBIDDEN_BRIDGE_KEYS:
                raise EnvironmentConfigError(f"{path}.{key_str} is forbidden.")
            _scan_bridge_value(v, f"{path}.{key_str}", depth=depth + 1)
        return
    if isinstance(val, (list, tuple)):
        for idx, item in enumerate(val):
            _scan_bridge_value(item, f"{path}[{idx}]", depth=depth + 1)


def validate_bridge_config(raw: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """Recursively validate non-secret bridge configuration (rejects secret keys/tokens and plaintext sync)."""
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise EnvironmentConfigError("bridge_config must be a JSON object.")
    _scan_bridge_value(raw, "bridge_config")
    cleaned = {str(k).strip(): v for k, v in raw.items()}
    secret_sync = cleaned.get("secret_sync")
    if secret_sync is not None and str(secret_sync) not in ALLOWED_SECRET_SYNC_MODES:
        raise EnvironmentConfigError(
            f"bridge_config.secret_sync must be one of: {', '.join(sorted(ALLOWED_SECRET_SYNC_MODES))}."
        )
    cluster_slug = cleaned.get("cluster_slug")
    if cluster_slug is not None and str(cluster_slug).strip():
        _validate_strict_slug(str(cluster_slug), field="bridge_config.cluster_slug")
    return cleaned


def _validate_strict_slug(raw: str, *, field: str, max_len: int = 63) -> str:
    cleaned = str(raw or "").strip().lower()
    if not cleaned or len(cleaned) > max_len or ".." in cleaned or "/" in cleaned or "\\" in cleaned:
        raise EnvironmentConfigError(f"{field} contains forbidden path characters or is empty.")
    if not _SAFE_SLUG_RE.match(cleaned):
        raise EnvironmentConfigError(f"{field} must be a lowercase DNS-1123 slug (a-z, 0-9, '-').")
    return cleaned


def validate_stage_input(stage: Mapping[str, Any], default_order: int, app_slug: str) -> Dict[str, Any]:
    """Validate one stage payload from REST or app.yaml and derive server egress hosts."""
    env_name = _validate_strict_slug(str(stage.get("env_name") or stage.get("name") or ""), field="env_name", max_len=32)
    guardrail = str(stage.get("guardrail_mode") or GUARDRAIL_SANDBOX).strip().lower()
    if guardrail not in GUARDRAIL_MODES:
        raise EnvironmentConfigError(f"Invalid guardrail_mode '{guardrail}'.")
    bridge = str(stage.get("deploy_bridge_mode") or BRIDGE_MODE_GITOPS_PR).strip().lower()
    if bridge not in DEPLOY_BRIDGE_MODES:
        raise EnvironmentConfigError(f"Invalid deploy_bridge_mode '{bridge}'.")
    replicas = int(stage.get("replicas", 2 if env_name == "prod" else 1))
    if replicas < 1 or replicas > 50:
        raise EnvironmentConfigError("replicas must be between 1 and 50.")
    raw_ns = stage.get("namespace")
    namespace = (
        _validate_strict_slug(str(raw_ns), field="namespace", max_len=63)
        if raw_ns is not None and str(raw_ns).strip()
        else f"{app_slug}-{env_name}"
    )
    require_approval = True if env_name == "prod" else bool(stage.get("require_human_approval", False))
    quota = stage.get("resource_quota") if isinstance(stage.get("resource_quota"), Mapping) else (
        dict(_PROD_QUOTA) if env_name == "prod" else dict(_SMALL_QUOTA)
    )
    return {
        "env_name": env_name,
        "stage_order": int(stage.get("stage_order") or default_order),
        "namespace": namespace,
        "guardrail_mode": guardrail,
        "require_human_approval": require_approval,
        "replicas": replicas,
        "deploy_bridge_mode": bridge,
        "bridge_config": validate_bridge_config(stage.get("bridge_config")),
        "network_policy_egress_hosts": derive_server_egress_hosts(guardrail),
        "resource_quota": {str(k): str(v) for k, v in quota.items()},
    }


def list_app_environments(
    db: Session, workspace_id: UUID, app_id: UUID, *, include_archived: bool = False,
) -> List[PdlcAppEnvironment]:
    """Return ordered environment stages for an app (read-only, excluding archived by default)."""
    query = db.query(PdlcAppEnvironment).filter(
        PdlcAppEnvironment.workspace_id == workspace_id,
        PdlcAppEnvironment.app_id == app_id,
    )
    if not include_archived:
        query = query.filter(PdlcAppEnvironment.status != ENV_STATUS_ARCHIVED)
    return query.order_by(PdlcAppEnvironment.stage_order.asc(), PdlcAppEnvironment.env_name.asc()).all()


def _retire_removed_stages(
    db: Session, workspace_id: UUID, existing_by_name: Mapping[str, PdlcAppEnvironment], keep_names: set[str],
) -> None:
    """Archive removed stages that have promotion history; delete only unused stages."""
    for name, old_env in existing_by_name.items():
        if name in keep_names:
            continue
        has_promos = (
            db.query(PdlcEnvironmentPromotion.id)
            .filter(
                PdlcEnvironmentPromotion.workspace_id == workspace_id,
                PdlcEnvironmentPromotion.environment_id == old_env.id,
            )
            .first()
            is not None
        )
        if has_promos:
            old_env.status = ENV_STATUS_ARCHIVED
        else:
            db.delete(old_env)
    db.flush()


def seed_default_environments_for_app(
    db: Session,
    workspace_id: UUID,
    app: PdlcApp,
    *,
    preset: Optional[str] = None,
    deploy_bridge_mode: Optional[str] = None,
) -> List[PdlcAppEnvironment]:
    """Auto-seed ordered environment rows when a new ``PdlcApp`` is created (idempotent)."""
    existing = list_app_environments(db, workspace_id, app.id)
    if existing:
        return existing
    ws_default = resolve_workspace_default_env_preset(db, workspace_id)
    explicit = preset or (app.env_preset if app.env_preset and app.env_preset != DEFAULT_WORKSPACE_ENV_PRESET else None)
    resolved_preset = (explicit or ws_default).strip().lower()
    if resolved_preset == ENV_PRESET_CUSTOM:
        return []
    bridge = (deploy_bridge_mode or app.deploy_bridge_mode or BRIDGE_MODE_GITOPS_PR).strip().lower()
    if bridge not in DEPLOY_BRIDGE_MODES:
        bridge = BRIDGE_MODE_GITOPS_PR
    app.env_preset = resolved_preset
    app.deploy_bridge_mode = bridge
    specs = build_preset_stage_specs(app_slug_for(app), resolved_preset, deploy_bridge_mode=bridge)
    rows: List[PdlcAppEnvironment] = []
    for spec in specs:
        row = PdlcAppEnvironment(workspace_id=workspace_id, app_id=app.id, status=ENV_STATUS_CONFIGURED, **spec)
        db.add(row)
        rows.append(row)
    db.flush()
    return rows


def _upsert_stage_specs(
    db: Session,
    workspace_id: UUID,
    app: PdlcApp,
    specs: Sequence[Mapping[str, Any]],
    *,
    extra_bridge: Optional[Mapping[str, Any]] = None,
    bridge_override: Optional[str] = None,
    preserve_existing_bridge: bool = False,
) -> List[PdlcAppEnvironment]:
    all_existing = list_app_environments(db, workspace_id, app.id, include_archived=True)
    existing_by_name = {e.env_name: e for e in all_existing}
    keep_names = {str(s["env_name"]) for s in specs}
    _retire_removed_stages(db, workspace_id, existing_by_name, keep_names)

    rows: List[PdlcAppEnvironment] = []
    for spec in specs:
        merged = dict(spec)
        row = existing_by_name.get(merged["env_name"])
        base_bridge = dict(merged.get("bridge_config") or {})
        if preserve_existing_bridge and row is not None and isinstance(row.bridge_config, Mapping):
            base_bridge = {**base_bridge, **dict(row.bridge_config)}
        if extra_bridge:
            base_bridge = {**base_bridge, **dict(extra_bridge)}
        merged["bridge_config"] = base_bridge
        if bridge_override:
            merged["deploy_bridge_mode"] = bridge_override
        if row is None:
            row = PdlcAppEnvironment(workspace_id=workspace_id, app_id=app.id, status=ENV_STATUS_CONFIGURED, **merged)
            db.add(row)
        else:
            for field_name, val in merged.items():
                setattr(row, field_name, val)
            if row.status == ENV_STATUS_ARCHIVED:
                row.status = ENV_STATUS_CONFIGURED
        rows.append(row)
    return rows


def apply_env_preset(
    db: Session,
    workspace_id: UUID,
    app: PdlcApp,
    *,
    preset: str,
    deploy_bridge_mode: Optional[str] = None,
    bridge_config: Optional[Mapping[str, Any]] = None,
    actor_id: Optional[int] = None,
) -> List[PdlcAppEnvironment]:
    """Apply a built-in environment preset to an existing app (non-destructively) and audit."""
    clean_preset = str(preset or "").strip().lower()
    bridge = (deploy_bridge_mode or app.deploy_bridge_mode or BRIDGE_MODE_GITOPS_PR).strip().lower()
    if bridge not in DEPLOY_BRIDGE_MODES:
        raise EnvironmentConfigError(f"Unsupported deploy_bridge_mode '{bridge}'.")
    extra_bridge = validate_bridge_config(bridge_config)
    specs = build_preset_stage_specs(app_slug_for(app), clean_preset, deploy_bridge_mode=bridge)
    rows = _upsert_stage_specs(
        db, workspace_id, app, specs, extra_bridge=extra_bridge, preserve_existing_bridge=True,
    )
    app.env_preset = clean_preset
    app.deploy_bridge_mode = bridge
    db.flush()
    AuditService(db).add(
        workspace_id, actor_id, "pdlc.environments.preset_applied",
        resource_type="pdlc_app", resource_id=str(app.id), resource_name=app.name,
        details={"preset": clean_preset, "deploy_bridge_mode": bridge, "stages": [s["env_name"] for s in specs]},
    )
    db.flush()
    return rows


def _validate_unique_stages(stages: Sequence[Mapping[str, Any]], slug: str) -> List[Dict[str, Any]]:
    if not stages:
        raise EnvironmentConfigError("At least one environment stage is required.")
    validated = [validate_stage_input(stage, idx, slug) for idx, stage in enumerate(stages, start=1)]
    seen: set[str] = set()
    for spec in validated:
        if spec["env_name"] in seen:
            raise EnvironmentConfigError(f"Duplicate environment stage '{spec['env_name']}'.")
        seen.add(spec["env_name"])
    return validated


def upsert_app_environments(
    db: Session,
    workspace_id: UUID,
    app: PdlcApp,
    stages: Sequence[Mapping[str, Any]],
    *,
    deploy_bridge_mode: Optional[str] = None,
    actor_id: Optional[int] = None,
) -> List[PdlcAppEnvironment]:
    """Replace/upsert custom environment stages for an app, deriving egress strictly server-side."""
    validated = _validate_unique_stages(stages, app_slug_for(app))
    bridge_override = deploy_bridge_mode if deploy_bridge_mode in DEPLOY_BRIDGE_MODES else None
    rows = _upsert_stage_specs(db, workspace_id, app, validated, bridge_override=bridge_override)
    app.env_preset = ENV_PRESET_CUSTOM
    if bridge_override:
        app.deploy_bridge_mode = bridge_override
    db.flush()
    AuditService(db).add(
        workspace_id, actor_id, "pdlc.environments.updated",
        resource_type="pdlc_app", resource_id=str(app.id), resource_name=app.name,
        details={"stages": [s["env_name"] for s in validated]},
    )
    db.flush()
    return rows


def serialize_environment(env: PdlcAppEnvironment) -> Dict[str, Any]:
    """Serialize one ``PdlcAppEnvironment`` row without secrets."""
    return {
        "id": str(env.id),
        "workspace_id": str(env.workspace_id),
        "app_id": str(env.app_id),
        "env_name": env.env_name,
        "stage_order": int(env.stage_order),
        "namespace": env.namespace,
        "guardrail_mode": env.guardrail_mode,
        "require_human_approval": bool(env.require_human_approval),
        "replicas": int(env.replicas),
        "deploy_bridge_mode": env.deploy_bridge_mode,
        "bridge_config": dict(env.bridge_config or {}),
        "network_policy_egress_hosts": list(env.network_policy_egress_hosts or []),
        "resource_quota": dict(env.resource_quota or {}),
        "last_deployed_digest": env.last_deployed_digest,
        "last_release_id": str(env.last_release_id) if env.last_release_id else None,
        "status": env.status,
        "created_at": env.created_at.isoformat() if env.created_at else None,
        "updated_at": env.updated_at.isoformat() if env.updated_at else None,
    }


def serialize_promotion(promo: PdlcEnvironmentPromotion, *, env_name: Optional[str] = None) -> Dict[str, Any]:
    """Serialize one ``PdlcEnvironmentPromotion`` row."""
    return {
        "id": str(promo.id),
        "workspace_id": str(promo.workspace_id),
        "app_id": str(promo.app_id),
        "environment_id": str(promo.environment_id),
        "env_name": env_name,
        "source_run_id": str(promo.source_run_id) if promo.source_run_id else None,
        "release_id": str(promo.release_id) if promo.release_id else None,
        "blueprint_id": str(promo.blueprint_id) if promo.blueprint_id else None,
        "image_digest": promo.image_digest,
        "commit_sha": promo.commit_sha,
        "approval_grant_id": promo.approval_grant_id,
        "gitops_pr_url": promo.gitops_pr_url,
        "gitops_pr_number": promo.gitops_pr_number,
        "cluster_job_id": str(promo.cluster_job_id) if promo.cluster_job_id else None,
        "status": promo.status,
        "health_summary": dict(promo.health_summary or {}),
        "promoted_by": promo.promoted_by,
        "created_at": promo.created_at.isoformat() if promo.created_at else None,
        "updated_at": promo.updated_at.isoformat() if promo.updated_at else None,
    }
