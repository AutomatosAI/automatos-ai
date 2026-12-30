"""PRD-321 Wave 3B: PDLC release state sync, Executor readiness gate, rollback linking, and serialization."""

from __future__ import annotations

import fnmatch
import logging
import re
from datetime import datetime
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
from uuid import UUID

from sqlalchemy import or_
from sqlalchemy.orm import Session

logger = logging.getLogger(__name__)

from core.models.change_proposals import ChangeExecutor, ChangeProposal
from core.models.pdlc_apps import (
    PDLC_LEVEL_CHECKABLE,
    PDLC_LEVEL_RELEASABLE,
    PDLC_LEVEL_TRACEABLE,
    PROVENANCE_MODE_BOTH,
    PROVENANCE_MODE_COSIGN_KEY,
    PROVENANCE_MODES,
    PdlcApp,
)
from core.models.pdlc_releases import (
    RELEASE_STATUS_AWAITING_APPROVAL,
    RELEASE_STATUS_FAILED,
    RELEASE_STATUS_PENDING,
    RELEASE_STATUS_RELEASED,
    RELEASE_STATUS_RELEASING,
    RELEASE_STATUS_ROLLED_BACK,
    RELEASE_STATUS_WATCHING,
    PdlcRelease,
)
from core.workspaces.audit import AuditService
from services.changes import states
from services.changes.executors import active_executors, is_quiet
from services.changes.hello import template_named
from services.changes.records import ChangeProblem, change_in, utc_now
from services.pdlc.alert_rules import DEFAULT_ALERT_RULES_PATH, DEFAULT_RUNBOOK_PATH
from services.pdlc.build_provenance import ProvenanceVerificationError, validate_cosign_public_key_pem
from services.workflow_engine.checks.base import CheckFailed

PROMOTABLE_LEVELS = (PDLC_LEVEL_CHECKABLE, PDLC_LEVEL_TRACEABLE)
_IMAGE_REF_PARAM_NAMES = frozenset({"image", "image_ref", "image_uri"})
_PROPOSAL_TO_RELEASE_STATUS: Dict[str, str] = {
    states.REQUESTED: RELEASE_STATUS_PENDING,
    states.DRAFTED: RELEASE_STATUS_AWAITING_APPROVAL,
    states.SIGNED: RELEASE_STATUS_RELEASING,
    states.APPLYING: RELEASE_STATUS_RELEASING,
    states.APPLIED: RELEASE_STATUS_WATCHING,
    states.HELD: RELEASE_STATUS_WATCHING,
    states.VERIFIED: RELEASE_STATUS_RELEASED,
    states.ROLLING_BACK: RELEASE_STATUS_RELEASING,
    states.ROLLED_BACK: RELEASE_STATUS_ROLLED_BACK,
    states.ROLLBACK_BLOCKED: RELEASE_STATUS_FAILED,
    states.REFUSED: RELEASE_STATUS_FAILED,
    states.DECLINED: RELEASE_STATUS_FAILED,
    states.EXPIRED: RELEASE_STATUS_FAILED,
}


class ReleaseBuildError(ValueError):
    """Raised when a release run, rollback link, or readiness check fails validation."""


class ReleaseNotFoundError(ReleaseBuildError):
    """Raised when a release or referenced workspace resource does not exist."""


def map_proposal_state_to_release_status(proposal_state: str) -> str:
    """Map a PRD-316 ``ChangeProposal.state`` to a valid ``PdlcRelease.status`` value."""
    return _PROPOSAL_TO_RELEASE_STATUS.get(proposal_state, RELEASE_STATUS_FAILED)


def signed_by_names(proposal: Optional[ChangeProposal]) -> List[str]:
    """Return ordered human signer names recorded on a PRD-316 ``ChangeProposal``."""
    if proposal is None or not proposal.signatures:
        return []
    return [str(sig.get("name") or "someone with no name") for sig in proposal.signatures if isinstance(sig, Mapping)]


def effective_image_ref(app: PdlcApp, digest: str, raw_image_ref: str) -> str:
    """Resolve an image reference pinned to ``@digest`` from step output or app ``image_repository``."""
    cleaned = raw_image_ref.strip()
    if cleaned and cleaned.lower().endswith(f"@{digest.lower()}"):
        return cleaned
    repo = (app.image_repository or "").strip()
    return f"{repo}@{digest}" if repo else ""


def _resolve_digest_param_value(
    digest_field: str, spec: Mapping[str, Any], *, digest: str, image_ref: str,
) -> str:
    pattern = str(spec.get("pattern") or "")
    if digest_field in _IMAGE_REF_PARAM_NAMES and image_ref and not pattern.startswith("^sha256:"):
        return image_ref
    return digest


def build_release_params(
    app: PdlcApp, template: Mapping[str, Any], *, commit: str, digest: str, image_ref: str,
) -> Dict[str, Any]:
    """Build deterministic Executor template parameters pinned to the exact verified digest."""
    specs = {spec["name"]: spec for spec in template.get("params", [])}
    digest_field = (app.release_digest_field or "").strip()
    if not digest_field or digest_field not in specs:
        raise CheckFailed(
            f"Release template '{template['name']}' does not declare configured digest field '{digest_field}'."
        )
    params: Dict[str, Any] = {
        digest_field: _resolve_digest_param_value(digest_field, specs[digest_field], digest=digest, image_ref=image_ref),
    }
    known_values = {
        "commit": commit,
        "commit_sha": commit,
        "digest": digest,
        "image_digest": digest,
        "image": image_ref or digest,
        "image_ref": image_ref or digest,
        "image_uri": image_ref or digest,
        "app": app.name,
        "service": app.name,
        "repo": app.repository,
        "repository": app.repository,
    }
    for name in sorted(specs):
        if name in params:
            continue
        if name not in known_values:
            raise CheckFailed(
                f"Release template '{template['name']}' requires unsupported parameter '{name}'."
            )
        params[name] = known_values[name]
    return params


def _validate_one_param(name: str, val: Any, spec: Mapping[str, Any]) -> None:
    kind = spec.get("type")
    if kind == "int":
        if type(val) is not int or val < spec["min"] or val > spec["max"]:
            raise CheckFailed(f"Release parameter '{name}' must be an int in [{spec['min']}, {spec['max']}].")
        return
    if kind == "enum":
        if val not in (spec.get("values") or ()):
            raise CheckFailed(f"Release parameter '{name}' is not an allowed enum value.")
        return
    if not isinstance(val, str):
        raise CheckFailed(f"Release parameter '{name}' must be a string.")
    max_len = spec.get("max_length")
    if max_len is not None and len(val) > int(max_len):
        raise CheckFailed(f"Release parameter '{name}' exceeds max_length {max_len}.")
    pattern = spec.get("pattern")
    if pattern:
        try:
            matched = re.search(str(pattern), val) is not None
        except re.error as exc:
            raise CheckFailed(f"Release parameter '{name}' has invalid template pattern: {exc}") from None
        if not matched:
            raise CheckFailed(f"Release parameter '{name}' does not match template pattern '{pattern}'.")


def _validate_paths_against_globs(paths: Sequence[str], globs: Sequence[str]) -> None:
    if not paths:
        raise CheckFailed("Release paths must contain at least one path.")
    if not globs:
        raise CheckFailed("Release template declares no path_globs.")
    for path in paths:
        if not any(fnmatch.fnmatchcase(path, str(glob)) for glob in globs):
            raise CheckFailed(f"Configured release path '{path}' does not match any template path_globs.")


def _validate_pass_if(pass_if: str, pass_spec: Mapping[str, Any]) -> None:
    parts = pass_if.strip().split()
    ops = [str(op) for op in (pass_spec.get("ops") or ())]
    if len(parts) < 2 or (ops and parts[0] not in ops):
        raise CheckFailed(
            f"Configured release_pass_if '{pass_if}' must use an allowed template operator: {', '.join(ops) or 'none'}."
        )


def resolve_release_paths_pass_window(
    app: PdlcApp, template: Mapping[str, Any],
) -> Tuple[List[str], str, int]:
    """Resolve effective ``(paths, pass_if, window_seconds)`` from app config and Executor template defaults."""
    paths = [str(p).strip() for p in (app.release_paths or []) if str(p).strip()]
    if not paths:
        paths = [str(p) for p in (template.get("path_globs") or [])[:1] if str(p).strip()]
    pass_if = (app.release_pass_if or "").strip()
    if not pass_if:
        p_spec = template.get("pass_if") or {}
        ops = p_spec.get("ops") or ["eq"]
        pass_if = f"{ops[0]} {p_spec.get('threshold_min', '0')}"
    w_spec = template.get("window_seconds") or {}
    w_min = int(w_spec.get("min", 60))
    window_seconds = int(app.release_window_seconds) if app.release_window_seconds is not None else w_min
    return paths, pass_if, window_seconds


def validate_release_template_inputs(
    template: Mapping[str, Any],
    *,
    params: Mapping[str, Any],
    paths: Sequence[str],
    pass_if: str,
    window_seconds: int,
) -> None:
    """Validate release params, paths, pass_if, and window_seconds against the Executor template contract."""
    _validate_paths_against_globs(paths, template.get("path_globs") or ())
    _validate_pass_if(pass_if, template.get("pass_if") or {})
    w_spec = template.get("window_seconds") or {}
    w_min, w_max = int(w_spec.get("min", 1)), int(w_spec.get("max", 86400))
    if window_seconds < w_min or window_seconds > w_max:
        raise CheckFailed(f"release_window_seconds ({window_seconds}) must be between {w_min} and {w_max}.")
    for spec in template.get("params") or ():
        name = spec["name"]
        if name not in params:
            raise CheckFailed(f"Missing required release parameter '{name}'.")
        _validate_one_param(name, params[name], spec)


def resolve_executor_and_template(
    db: Session, workspace_id: UUID, app: PdlcApp, *, now: datetime,
) -> Tuple[ChangeExecutor, Dict[str, Any]]:
    """Validate app release configuration against an active workspace PRD-316 Executor."""
    exec_name = (app.release_executor_name or "").strip()
    tmpl_name = (app.release_template_name or "").strip()
    digest_field = (app.release_digest_field or "").strip()
    resource_name = (app.release_resource or "").strip()
    missing = [
        lbl for lbl, val in (
            ("release_executor_name", exec_name),
            ("release_template_name", tmpl_name),
            ("release_digest_field", digest_field),
            ("release_resource", resource_name),
        )
        if not val
    ]
    if missing:
        raise CheckFailed(f"App '{app.name}' is missing release configuration: {', '.join(missing)}.")
    executor = next((e for e in active_executors(db, workspace_id, now=now) if e.executor_id == exec_name), None)
    if executor is None:
        raise CheckFailed(f"Configured release Executor '{exec_name}' is not connected or active in this workspace.")
    template = template_named(executor.hello, tmpl_name)
    if template is None:
        raise CheckFailed(f"Executor '{exec_name}' does not expose configured template '{tmpl_name}'.")
    if resource_name not in (template.get("resources") or ()):
        raise CheckFailed(f"Template '{tmpl_name}' does not allow configured resource '{resource_name}'.")
    return executor, template


def promote_app_to_releasable(db: Session, workspace_id: UUID, app_id: UUID) -> bool:
    """Lock ``PdlcApp`` and promote ``checkable``/``traceable`` -> ``releasable``."""
    app = (
        db.query(PdlcApp)
        .filter(PdlcApp.id == app_id, PdlcApp.workspace_id == workspace_id)
        .with_for_update()
        .first()
    )
    if app is not None and app.level in PROMOTABLE_LEVELS:
        app.level = PDLC_LEVEL_RELEASABLE
        return True
    return False


def _load_settled_proposal(
    db: Session, workspace_id: UUID, proposal_id: Optional[UUID], *, now: datetime,
) -> Optional[ChangeProposal]:
    if proposal_id is None:
        return None
    try:
        return change_in(db, workspace_id, proposal_id, now=now)
    except ChangeProblem:
        return None


def read_release_live_state(
    db: Session, release: PdlcRelease, *, now: Optional[datetime] = None,
) -> Tuple[Optional[ChangeProposal], Optional[ChangeProposal], str, Optional[datetime], Optional[datetime]]:
    """Read-only live view of a release's linked proposals without mutating ORM rows or writing to Postgres."""
    proposal = (
        db.query(ChangeProposal)
        .filter(ChangeProposal.id == release.change_proposal_id, ChangeProposal.workspace_id == release.workspace_id)
        .first()
        if release.change_proposal_id is not None
        else None
    )
    rollback = (
        db.query(ChangeProposal)
        .filter(ChangeProposal.id == release.rollback_proposal_id, ChangeProposal.workspace_id == release.workspace_id)
        .first()
        if release.rollback_proposal_id is not None
        else None
    )
    eff_status = release.status
    eff_released_at = release.released_at
    eff_rolled_back_at = release.rolled_back_at
    if rollback is not None and rollback.state == states.VERIFIED:
        eff_status = RELEASE_STATUS_ROLLED_BACK
        eff_rolled_back_at = eff_rolled_back_at or rollback.updated_at or now
        return proposal, rollback, eff_status, eff_released_at, eff_rolled_back_at
    if proposal is None:
        return None, rollback, eff_status, eff_released_at, eff_rolled_back_at
    eff_status = map_proposal_state_to_release_status(proposal.state)
    if proposal.state == states.VERIFIED and eff_released_at is None:
        eff_released_at = proposal.updated_at or now
    elif proposal.state == states.ROLLED_BACK and eff_rolled_back_at is None:
        eff_rolled_back_at = proposal.updated_at or now
    return proposal, rollback, eff_status, eff_released_at, eff_rolled_back_at


def sync_releases_for_proposal(
    db: Session, workspace_id: UUID, proposal_id: UUID, *, now: Optional[datetime] = None,
) -> int:
    """Persist ``PdlcRelease`` status updates for any release linked to ``proposal_id`` (write-path hook)."""
    rows = (
        db.query(PdlcRelease)
        .filter(
            PdlcRelease.workspace_id == workspace_id,
            or_(
                PdlcRelease.change_proposal_id == proposal_id,
                PdlcRelease.rollback_proposal_id == proposal_id,
            ),
        )
        .all()
    )
    if not rows:
        return 0
    ts = now or utc_now()
    for rel in rows:
        sync_release_status(db, rel, now=ts, promote_app=True)
    return len(rows)


def try_sync_releases_for_proposal(
    db: Session, workspace_id: UUID, proposal_id: UUID, *, now: Optional[datetime] = None,
) -> int:
    """Savepoint-isolated best-effort sync so PRD-316 write paths stay resilient."""
    try:
        with db.begin_nested():
            return sync_releases_for_proposal(db, workspace_id, proposal_id, now=now)
    except Exception:  # noqa: BLE001 — fail-safe sync on PRD-316 write path
        logger.warning(
            "Best-effort PDLC release sync failed for workspace=%s proposal=%s",
            workspace_id, proposal_id, exc_info=True,
        )
        return 0


def sync_release_status(
    db: Session, release: PdlcRelease, *, now: Optional[datetime] = None, promote_app: bool = False,
) -> Tuple[Optional[ChangeProposal], Optional[ChangeProposal]]:
    """Settle linked forward & rollback ``ChangeProposal`` rows and sync ``PdlcRelease`` status & timestamps."""
    now = now or utc_now()
    proposal = _load_settled_proposal(db, release.workspace_id, release.change_proposal_id, now=now)
    rollback = _load_settled_proposal(db, release.workspace_id, release.rollback_proposal_id, now=now)
    if rollback is not None and rollback.state == states.VERIFIED:
        release.status = RELEASE_STATUS_ROLLED_BACK
        if release.rolled_back_at is None:
            release.rolled_back_at = now
        return proposal, rollback
    if proposal is None:
        return None, rollback
    release.status = map_proposal_state_to_release_status(proposal.state)
    if proposal.state == states.VERIFIED:
        if release.released_at is None:
            release.released_at = now
        if promote_app:
            promote_app_to_releasable(db, release.workspace_id, release.app_id)
    elif proposal.state == states.ROLLED_BACK and release.rolled_back_at is None:
        release.rolled_back_at = now
    return proposal, rollback


def _check_provenance_config(app: PdlcApp) -> Tuple[bool, List[str]]:
    if app.provenance_mode not in PROVENANCE_MODES:
        return False, [f"Unsupported provenance_mode '{app.provenance_mode}'."]
    if app.provenance_mode in (PROVENANCE_MODE_COSIGN_KEY, PROVENANCE_MODE_BOTH):
        try:
            validate_cosign_public_key_pem(app.cosign_public_key_pem)
        except ProvenanceVerificationError as exc:
            return False, [f"Invalid cosign_public_key_pem: {exc}"]
    return True, []


def _check_executor_readiness(db: Session, workspace_id: UUID, app: PdlcApp, *, now: datetime) -> Tuple[bool, List[str]]:
    try:
        executor, template = resolve_executor_and_template(db, workspace_id, app, now=now)
        if is_quiet(executor, now):
            raise CheckFailed(f"Configured release Executor '{executor.executor_id}' has not checked in recently.")
        if bool((executor.hello or {}).get("paused")):
            raise CheckFailed(f"Configured release Executor '{executor.executor_id}' is currently paused.")
        dummy_digest = "sha256:" + ("0" * 64)
        params = build_release_params(
            app, template, commit="0" * 40, digest=dummy_digest,
            image_ref=effective_image_ref(app, dummy_digest, ""),
        )
        paths, pass_if, window_seconds = resolve_release_paths_pass_window(app, template)
        validate_release_template_inputs(
            template, params=params, paths=paths, pass_if=pass_if, window_seconds=window_seconds,
        )
    except CheckFailed as exc:
        return False, [str(exc)]
    return True, []


def _record_releasable_audit(
    db: Session,
    workspace_id: UUID,
    actor_id: Optional[int],
    row: PdlcApp,
    *,
    verified: bool,
    level_before: str,
    reasons: List[str],
) -> None:
    AuditService(db).add(
        workspace_id,
        actor_id,
        "pdlc_app:releasable_verified",
        resource_type="pdlc_app",
        resource_id=str(row.id),
        resource_name=row.name,
        details={
            "verified": verified,
            "level_before": level_before,
            "level_after": row.level,
            "provenance_mode": row.provenance_mode,
            "release_executor_name": row.release_executor_name,
            "release_template_name": row.release_template_name,
            "release_resource": row.release_resource,
            "release_digest_field": row.release_digest_field,
            "reasons": reasons,
        },
    )


def _check_gitops_bridge_readiness(db: Session, workspace_id: UUID, app: PdlcApp) -> Tuple[bool, List[str]]:
    from core.models.pdlc_environments import PdlcAppEnvironment
    from services.pdlc.k8s_manifest_renderer import ALLOWED_SECRET_SYNC_MODES

    reasons: List[str] = []
    if not (app.image_repository or "").strip():
        reasons.append("Missing image_repository for signed GHCR builds (for example ghcr.io/org/app).")
    envs = (
        db.query(PdlcAppEnvironment)
        .filter(PdlcAppEnvironment.workspace_id == workspace_id, PdlcAppEnvironment.app_id == app.id)
        .all()
    )
    if not envs:
        reasons.append("No deployment environments configured; apply the 3-stage dev/stg/prod preset.")
        return False, reasons
    configured = [
        e for e in envs
        if isinstance(e.bridge_config, Mapping) and str(e.bridge_config.get("gitops_repository") or "").strip()
    ]
    if not configured:
        reasons.append("Missing gitops_repository in environment bridge_config for gitops_pr deploy bridge.")
    bad_sync = [
        e.env_name for e in envs
        if isinstance(e.bridge_config, Mapping)
        and e.bridge_config.get("secret_sync") is not None
        and str(e.bridge_config.get("secret_sync")) not in ALLOWED_SECRET_SYNC_MODES
    ]
    if bad_sync:
        reasons.append(f"Unsupported secret_sync mode on environments: {', '.join(bad_sync)}.")
    return not reasons, reasons


def _check_cluster_agent_readiness(db: Session, workspace_id: UUID, app: PdlcApp) -> Tuple[bool, List[str]]:
    from core.models.pdlc_environments import PdlcAppEnvironment

    reasons: List[str] = []
    if not (app.image_repository or "").strip():
        reasons.append("Missing image_repository for attested container builds.")
    envs = (
        db.query(PdlcAppEnvironment)
        .filter(PdlcAppEnvironment.workspace_id == workspace_id, PdlcAppEnvironment.app_id == app.id)
        .all()
    )
    has_cluster = any(
        isinstance(e.bridge_config, Mapping) and str(e.bridge_config.get("cluster_slug") or "").strip()
        for e in envs
    )
    if not has_cluster:
        reasons.append("Missing cluster_slug / online cluster_agent configuration for cluster_agent deploy bridge.")
    return not reasons, reasons


def _resolve_bridge_readiness(
    db: Session, workspace_id: UUID, row: PdlcApp, *, now: datetime,
) -> Tuple[str, bool, List[str]]:
    from core.models.pdlc_environments import (
        BRIDGE_MODE_CLUSTER_AGENT,
        BRIDGE_MODE_CUSTOM_EXECUTOR,
        BRIDGE_MODE_GITOPS_PR,
        PdlcAppEnvironment,
    )

    mode = str(getattr(row, "deploy_bridge_mode", None) or BRIDGE_MODE_GITOPS_PR).strip().lower()
    has_executor_cfg = bool((row.release_executor_name or "").strip())
    envs = (
        db.query(PdlcAppEnvironment)
        .filter(PdlcAppEnvironment.workspace_id == workspace_id, PdlcAppEnvironment.app_id == row.id)
        .all()
    )
    has_gitops_cfg = any(
        isinstance(e.bridge_config, Mapping) and str(e.bridge_config.get("gitops_repository") or "").strip()
        for e in envs
    )
    if mode == BRIDGE_MODE_CUSTOM_EXECUTOR or (has_executor_cfg and not has_gitops_cfg):
        ok, reasons = _check_executor_readiness(db, workspace_id, row, now=now)
        return BRIDGE_MODE_CUSTOM_EXECUTOR, ok, reasons
    if mode == BRIDGE_MODE_CLUSTER_AGENT:
        ok, reasons = _check_cluster_agent_readiness(db, workspace_id, row)
        return BRIDGE_MODE_CLUSTER_AGENT, ok, reasons
    ok, reasons = _check_gitops_bridge_readiness(db, workspace_id, row)
    return BRIDGE_MODE_GITOPS_PR, ok, reasons


def build_traceability_artifact_checks(
    app: PdlcApp,
    result: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Build non-breaking Day-2 traceability check summary for ``docs/runbook.md`` & ``ops/alerts.yml``."""
    rb_configured = (app.runbook_path or "").strip()
    ar_configured = (app.alert_rules_path or "").strip()
    rb_path = rb_configured or DEFAULT_RUNBOOK_PATH
    ar_path = ar_configured or DEFAULT_ALERT_RULES_PATH
    res = result if isinstance(result, Mapping) else {}
    rules_checked = int(res.get("rules_checked") or 0)
    runbook_present = bool(res.get("runbook_found"))
    alerts_valid = bool(res.get("passed")) and not bool(res.get("skipped")) and rules_checked > 0
    return {
        "runbook_path": rb_path,
        "runbook_configured": bool(rb_configured),
        "runbook_present": runbook_present,
        "alert_rules_path": ar_path,
        "alert_rules_configured": bool(ar_configured),
        "alert_rules_valid": alerts_valid,
        "rules_checked": rules_checked,
        "default_runbook_path": DEFAULT_RUNBOOK_PATH,
        "default_alert_rules_path": DEFAULT_ALERT_RULES_PATH,
        "verified": bool(rb_configured and ar_configured and runbook_present and alerts_valid),
    }


def verify_releasable_readiness(
    db: Session, workspace_id: UUID, *, app_id: UUID, actor_id: Optional[int],
) -> Dict[str, Any]:
    """Verify signed-build + deploy bridge readiness, audit, and promote ``checkable``/``traceable`` -> ``releasable``."""
    from services.pdlc.readiness_translator import translate_readiness_reasons

    row = (
        db.query(PdlcApp)
        .filter(PdlcApp.id == app_id, PdlcApp.workspace_id == workspace_id)
        .with_for_update()
        .first()
    )
    if row is None:
        raise ReleaseNotFoundError("PDLC app not found.")
    level_ok = row.level in (PDLC_LEVEL_CHECKABLE, PDLC_LEVEL_TRACEABLE, PDLC_LEVEL_RELEASABLE)
    reasons = [] if level_ok else ["App must reach at least 'checkable' level before verifying releasable status."]
    prov_ok, prov_reasons = _check_provenance_config(row)
    bridge_mode, bridge_ok, bridge_reasons = _resolve_bridge_readiness(db, workspace_id, row, now=utc_now())
    reasons.extend(prov_reasons + bridge_reasons)
    verified, level_before = (level_ok and prov_ok and bridge_ok), row.level
    if verified and row.level in PROMOTABLE_LEVELS:
        row.level = PDLC_LEVEL_RELEASABLE
    _record_releasable_audit(
        db, workspace_id, actor_id, row, verified=verified, level_before=level_before, reasons=reasons,
    )
    db.flush()
    trace_ok = bool((row.runbook_path or "").strip() and (row.alert_rules_path or "").strip())
    return {
        "app_row": row, "verified": verified, "promoted": row.level != level_before,
        "deploy_bridge_mode": bridge_mode, "reasons": reasons, "missing": reasons,
        "human_checks": translate_readiness_reasons(reasons),
        "checks": {
            "level_eligible": level_ok, "provenance_configured": prov_ok,
            "executor_ready": bridge_ok, "bridge_ready": bridge_ok,
            "rollback_enforced_by_contract": True, "traceability_configured": trace_ok,
            "default_runbook_path": DEFAULT_RUNBOOK_PATH, "default_alert_rules_path": DEFAULT_ALERT_RULES_PATH,
        },
    }


def link_rollback_proposal(
    db: Session,
    workspace_id: UUID,
    *,
    release_id: UUID,
    rollback_proposal_id: UUID,
    actor_id: Optional[int],
) -> PdlcRelease:
    """Link a workspace-scoped rollback ``ChangeProposal`` to a ``PdlcRelease`` and sync rollback status."""
    rel = (
        db.query(PdlcRelease)
        .filter(PdlcRelease.id == release_id, PdlcRelease.workspace_id == workspace_id)
        .with_for_update()
        .first()
    )
    if rel is None:
        raise ReleaseNotFoundError("PDLC release not found in this workspace.")
    if rel.change_proposal_id is not None and rel.change_proposal_id == rollback_proposal_id:
        raise ReleaseBuildError("Cannot link a release's own forward change proposal as its rollback proposal.")
    now = utc_now()
    try:
        rollback = change_in(db, workspace_id, rollback_proposal_id, now=now)
    except ChangeProblem as exc:
        raise ReleaseNotFoundError(exc.message) from None
    rel.rollback_proposal_id = rollback.id
    sync_release_status(db, rel, now=now)
    AuditService(db).add(
        workspace_id,
        actor_id,
        "pdlc_release:rollback_linked",
        resource_type="pdlc_release",
        resource_id=str(rel.id),
        resource_name=rel.image_digest[:32],
        details={
            "release_id": str(rel.id),
            "rollback_proposal_id": str(rollback.id),
            "rollback_state": rollback.state,
            "release_status": rel.status,
            "rolled_back_at": rel.rolled_back_at.isoformat() if rel.rolled_back_at else None,
        },
    )
    db.flush()
    return rel


def _serialize_proposal_summary(proposal: Optional[ChangeProposal]) -> Optional[Dict[str, Any]]:
    if proposal is None:
        return None
    return {
        "id": str(proposal.id),
        "state": proposal.state,
        "executor_id": proposal.executor_id,
        "risk": proposal.risk,
        "signed_by": signed_by_names(proposal),
        "outcome_code": proposal.outcome_code,
        "outcome_detail": proposal.outcome_detail,
        "updated_at": proposal.updated_at.isoformat() if proposal.updated_at else None,
    }


def _opt_str(value: Any) -> Optional[str]:
    return str(value) if value else None


def _opt_iso(value: Optional[datetime]) -> Optional[str]:
    return value.isoformat() if value else None


def serialize_release(
    release: PdlcRelease,
    *,
    app: Optional[PdlcApp] = None,
    proposal: Optional[ChangeProposal] = None,
    rollback: Optional[ChangeProposal] = None,
    incidents: Sequence[Mapping[str, Any]] = (),
    names: Mapping[int, str] = {},
    status_override: Optional[str] = None,
    released_at_override: Optional[datetime] = None,
    rolled_back_at_override: Optional[datetime] = None,
) -> Dict[str, Any]:
    """Serialize a ``PdlcRelease`` row alongside live PRD-316 proposal/rollback state and linked incidents."""
    eff_status = status_override if status_override is not None else release.status
    eff_released_at = released_at_override if released_at_override is not None else release.released_at
    eff_rolled_back_at = rolled_back_at_override if rolled_back_at_override is not None else release.rolled_back_at
    return {
        "id": str(release.id),
        "workspace_id": str(release.workspace_id),
        "app_id": str(release.app_id),
        "app_name": getattr(app, "name", None),
        "repository": getattr(app, "repository", None),
        "source_run_id": _opt_str(release.source_run_id),
        "release_run_id": _opt_str(release.release_run_id),
        "change_proposal_id": _opt_str(release.change_proposal_id),
        "rollback_proposal_id": _opt_str(release.rollback_proposal_id),
        "commit_sha": release.commit_sha,
        "image_digest": release.image_digest,
        "image_ref": release.image_ref,
        "provenance_verified": bool(release.provenance_verified),
        "provenance_summary": dict(release.provenance_summary or {}),
        "status": eff_status,
        "signed_by": signed_by_names(proposal),
        "released_by": release.released_by,
        "released_by_name": names.get(release.released_by) if release.released_by is not None else None,
        "released_at": _opt_iso(eff_released_at),
        "rolled_back_at": _opt_iso(eff_rolled_back_at),
        "created_at": _opt_iso(release.created_at),
        "updated_at": _opt_iso(release.updated_at),
        "proposal": _serialize_proposal_summary(proposal),
        "rollback": _serialize_proposal_summary(rollback),
        "incidents": list(incidents),
    }


def load_run_releases(db: Session, workspace_id: UUID, run_id: UUID) -> List[PdlcRelease]:
    """Load all workspace releases linked to ``run_id`` as either source change run or release run."""
    return (
        db.query(PdlcRelease)
        .filter(
            PdlcRelease.workspace_id == workspace_id,
            or_(PdlcRelease.source_run_id == run_id, PdlcRelease.release_run_id == run_id),
        )
        .order_by(PdlcRelease.created_at.desc(), PdlcRelease.id.desc())
        .all()
    )
