"""PRD-324 Wave 3 (US-303): deterministic ``composio.<app>.<action>`` workflow checks.

Invariants (grounded in EXP-065 and locked §9 Q4):
- Resolved lazily on ``__getitem__`` only inside ``checks/here.py``; never enumerated into ``CATALOGUE`` or ``guide.py``.
- Strictly gated on ``editions.current().calls_composio``.
- Disconnected apps return ``None`` (or ``gone(name)`` when ``to_read=True``).
- Fail-closed mutability classifier: read-verb prefix allowlist + mutating keyword denylist (explicitly
  including ``OPERATION`` and ``GENERATE``) + ``destructiveHint`` / ``readOnlyHint`` cross-check.
- Always exposes ``result: json`` (256 KiB cap, secret-scrubbed) plus optional declared ``gives:``.
- Mutating actions attach ``already`` raising ``CannotTell`` on crash recovery so admins confirm.
- Enforces Track D ``scope_tier`` at save/start time and at dispatch time, reading verified upstream
  ``ApprovalGrant`` rows from ``WorkflowRun.record["steps"][call.step]["rests_on"]`` and excluding
  non-inheritable ``write_approved`` accounts from implicit default fallback.
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
from typing import Any, Callable, Dict, Mapping, Optional, Tuple
from uuid import UUID

from sqlalchemy import func
from sqlalchemy.orm import Session

from core import editions
from core.composio import scope_tiers
from core.composio.deny_list import composio_action_denial_async
from core.composio.post_gate import post_action_refusal
from core.models.approval_grants import ApprovalGrant, GrantStatus
from core.models.composio import ComposioConnection, ComposioEntity
from core.models.composio_cache import ComposioActionCache
from core.models.workflow_definitions import WorkflowRun
from core.monitoring.secret_scrubber import redact_log_secrets
from core.workspaces.audit import AuditService
from services.workflow_engine import repeat
from services.workflow_engine.checks.base import Answer, Call, CannotTell, Check, CheckFailed
from services.workflow_engine.format import kinds
from services.workflow_engine.format.errors import WrongType
from services.workflow_engine.format.spec import CheckSpec, is_composio_check_name
from services.workflow_engine.webhook_profiles import scrub_secrets_only

logger = logging.getLogger(__name__)

COMPOSIO_PREFIX = "composio."
MAX_RESPONSE_BYTES = 256 * 1024
MUTATING_PERMISSION = "workspace:manage"
_SEGMENT_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,99}$")

MUTATING_TOKEN_DENYLIST = scope_tiers._WRITE_TOKEN_GUARD | frozenset({"OPERATION", "GENERATE"})
READ_VERB_PREFIXES = scope_tiers._READ_VERB_PREFIXES

_SCHEMA_KIND_MAP = {
    "string": kinds.TEXT,
    "integer": kinds.NUMBER,
    "number": kinds.NUMBER,
    "boolean": kinds.YES_NO,
    "array": kinds.JSON,
    "object": kinds.JSON,
}


class ScopeTierViolation(CheckFailed):
    """Raised before any outbound Composio call when Track D ``scope_tier`` forbids execution."""


def parse_composio_check_name(name: str) -> Optional[Tuple[str, str]]:
    """Parse ``composio.<app>.<action_slug>`` into ``(app_upper, slug_lower)`` or ``None``."""
    if not is_composio_check_name(name):
        return None
    parts = name.split(".")
    if len(parts) != 3:
        return None
    _, app_raw, slug_raw = parts
    if not _SEGMENT_RE.fullmatch(app_raw.lower()) or not _SEGMENT_RE.fullmatch(slug_raw.lower()):
        return None
    return app_raw.upper(), slug_raw.lower()


def _extract_annotations(metadata: Optional[Mapping[str, Any]]) -> Tuple[Optional[bool], Optional[bool]]:
    if not isinstance(metadata, Mapping):
        return None, None
    ann = metadata.get("annotations") if isinstance(metadata.get("annotations"), Mapping) else metadata
    raw_destr = ann.get("destructiveHint", metadata.get("destructiveHint"))
    raw_ro = ann.get("readOnlyHint", metadata.get("readOnlyHint"))
    destr = raw_destr if isinstance(raw_destr, bool) else None
    ro = raw_ro if isinstance(raw_ro, bool) else None
    return destr, ro


def classify_action_mutability(
    app_name: str,
    action_slug: str,
    metadata: Optional[Mapping[str, Any]] = None,
) -> Tuple[bool, Optional[str]]:
    """Fail-closed mutability classifier. Returns ``(changes, permission)``."""
    slug_up = (action_slug or "").strip().upper()
    if not slug_up:
        return True, MUTATING_PERMISSION
    destructive_hint, read_only_hint = _extract_annotations(metadata)
    if destructive_hint is True or read_only_hint is False:
        return True, MUTATING_PERMISSION
    app_up = (app_name or "").strip().upper()
    remainder = slug_up[len(app_up) + 1:] if app_up and slug_up.startswith(f"{app_up}_") else slug_up
    if not any(remainder.startswith(prefix) for prefix in READ_VERB_PREFIXES):
        return True, MUTATING_PERMISSION
    tokens = {tok for tok in re.split(r"[^A-Z0-9]+", remainder) if tok}
    if tokens & MUTATING_TOKEN_DENYLIST:
        return True, MUTATING_PERMISSION
    return False, None


def _schema_to_kind(prop: Any) -> Any:
    if not isinstance(prop, Mapping):
        return kinds.JSON
    if isinstance(prop.get("enum"), list) and prop["enum"]:
        return {kinds.ONE_OF: list(prop["enum"])}
    raw_type = prop.get("type")
    if isinstance(raw_type, list):
        non_null = [t for t in raw_type if t != "null"]
        raw_type = non_null[0] if len(non_null) == 1 else None
    return _SCHEMA_KIND_MAP.get(str(raw_type or ""), kinds.JSON)


def _split_inputs(schema: Mapping[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    props = schema.get("properties") if isinstance(schema.get("properties"), Mapping) else {}
    required_set = set(schema.get("required") or ()) if isinstance(schema.get("required"), list) else set()
    takes: Dict[str, Any] = {}
    optional_takes: Dict[str, Any] = {}
    for key, prop_schema in props.items():
        if not isinstance(key, str):
            continue
        kind = _schema_to_kind(prop_schema)
        (takes if key in required_set else optional_takes)[key] = kind
    return takes, optional_takes


def _find_active_connection(
    db: Session,
    workspace_id: UUID,
    app_upper: str,
    alias: Optional[str] = None,
    *,
    include_non_inheritable: bool = False,
) -> Optional[ComposioConnection]:
    entity = db.query(ComposioEntity).filter(ComposioEntity.workspace_id == workspace_id).first()
    if entity is None:
        return None
    query = db.query(ComposioConnection).filter(
        ComposioConnection.entity_id == entity.id,
        ComposioConnection.app_name == app_upper,
        func.lower(ComposioConnection.status) == "active",
    )
    if alias is not None:
        return query.filter(func.lower(ComposioConnection.alias) == alias.lower()).first()
    if not include_non_inheritable:
        # Implicit default fallback excludes non-inheritable write_approved connections (Track D invariant).
        query = query.filter(
            ComposioConnection.inheritable.is_(True),
            func.lower(ComposioConnection.scope_tier) != scope_tiers.SCOPE_TIER_WRITE_APPROVED,
        )
    return query.order_by(ComposioConnection.is_default.desc(), ComposioConnection.id.asc()).first()


def card_scope_tier(catalogue: Mapping[str, Any], check_name: str, account: Optional[str] = None) -> Optional[str]:
    """Resolve ``scope_tier`` for ``PictureCard`` badges on ``composio.*`` check cards."""
    parsed = parse_composio_check_name(check_name)
    if parsed is None:
        return None
    app_upper, _ = parsed
    db = getattr(catalogue, "_db", None)
    ws_id = getattr(catalogue, "_workspace_id", None)
    if db is not None and ws_id is not None:
        conn = _find_active_connection(db, ws_id, app_upper, alias=account)
        if conn is not None and conn.scope_tier:
            return str(conn.scope_tier).lower()
    chk = catalogue.get(check_name)
    if chk is not None and getattr(chk, "changes", False):
        return scope_tiers.SCOPE_TIER_WRITE_APPROVED
    return scope_tiers.SCOPE_TIER_READ_ONLY


def connected_app_names(db: Session, workspace_id: UUID) -> list[str]:
    """Return sorted active Composio app names for ``guide.py`` without expanding action catalogues."""
    if not editions.current().calls_composio:
        return []
    entity = db.query(ComposioEntity).filter(ComposioEntity.workspace_id == workspace_id).first()
    if entity is None:
        return []
    rows = (
        db.query(ComposioConnection.app_name)
        .filter(ComposioConnection.entity_id == entity.id, func.lower(ComposioConnection.status) == "active")
        .distinct()
        .all()
    )
    return sorted({str(r[0]).lower() for r in rows if r[0]})


def _has_blueprint_grant_for_definition(
    db: Session,
    workspace_id: UUID,
    definition_id: UUID,
    app_upper: str,
    alias: str,
    action_slug: str,
    *,
    run_id: Optional[UUID] = None,
) -> bool:
    """Verify an active ``SUBJECT_PDLC_BLUEPRINT`` grant bound to ``(workspace_id, definition_id)``."""
    from core.models.pdlc_blueprints import BLUEPRINT_STATUS_ACTIVE, PdlcAutomationBlueprint

    def_id_str = str(definition_id)
    blueprints = (
        db.query(PdlcAutomationBlueprint)
        .filter(
            PdlcAutomationBlueprint.workspace_id == workspace_id,
            PdlcAutomationBlueprint.status == BLUEPRINT_STATUS_ACTIVE,
            PdlcAutomationBlueprint.prod_approval_grant_id.isnot(None),
        )
        .all()
    )
    for bp in blueprints:
        wf_map = bp.companion_workflow_ids if isinstance(bp.companion_workflow_ids, Mapping) else {}
        if str(wf_map.get("prod") or "") != def_id_str:
            continue
        ctx: Dict[str, Any] = {
            "approved_via_grant_id": bp.prod_approval_grant_id,
            "blueprint_id": str(bp.id),
            "workflow_definition_id": def_id_str,
        }
        if run_id is not None:
            ctx["workflow_run_id"] = str(run_id)
        if scope_tiers._has_verified_approval(
            db, workspace_id, ctx, None, app_name=app_upper, alias=alias, action_name=action_slug,
        ):
            return True
    return False


def validate_step_account_policy(
    db: Session,
    workspace_id: UUID,
    step: Mapping[str, Any],
    *,
    allow_blueprint_grant: bool = False,
    definition_id: Optional[UUID] = None,
) -> Optional[str]:
    """Return an error string if a ``composio.*`` step violates Track D alias or ``without_approval`` rules."""
    check_name = step.get("check")
    if not isinstance(check_name, str) or not is_composio_check_name(check_name):
        return None
    parsed = parse_composio_check_name(check_name)
    if parsed is None:
        return f"step {step.get('id')}: invalid Composio check name {check_name!r}"
    app_upper, slug_lower = parsed
    raw_alias = step.get("account")
    if raw_alias is None:
        return None
    try:
        alias = scope_tiers.normalize_alias(str(raw_alias))
    except ValueError as problem:
        return f"step {step.get('id')}: {problem}"
    conn = _find_active_connection(db, workspace_id, app_upper, alias=alias)
    if conn is None:
        return f"step {step.get('id')}: no active {app_upper} connection for account alias {alias!r}"
    if (conn.scope_tier or "").lower() == scope_tiers.SCOPE_TIER_WRITE_APPROVED and step.get("without_approval"):
        if allow_blueprint_grant:
            return None
        if definition_id is not None and _has_blueprint_grant_for_definition(
            db, workspace_id, definition_id, app_upper, alias, slug_lower,
        ):
            return None
        return f"step {step.get('id')}: without_approval is forbidden for write_approved account {alias!r}"
    return None


def _open_session() -> Session:
    from core.database.database import SessionLocal

    return SessionLocal()


def _has_blueprint_approval_grant(
    db: Session,
    run: WorkflowRun,
    app_upper: str,
    alias: str,
    action_slug: str,
) -> bool:
    """Verify an active ``SUBJECT_PDLC_BLUEPRINT`` grant bound to this workspace's companion workflow."""
    return _has_blueprint_grant_for_definition(
        db, run.workspace_id, run.definition_id, app_upper, alias, action_slug, run_id=run.id,
    )


def _has_rests_on_grant(
    db: Session,
    call: Call,
    run: WorkflowRun,
    app_upper: str,
    alias: str,
    action_slug: str,
) -> bool:
    if not isinstance(run.record, Mapping):
        return False
    steps_map = run.record.get("steps")
    entry = steps_map.get(call.step) if isinstance(steps_map, Mapping) else None
    rests_on = entry.get("rests_on") if isinstance(entry, Mapping) else None
    if not isinstance(rests_on, list):
        return False
    target_step = repeat.outer_id(call.step)
    for item in rests_on:
        if not isinstance(item, Mapping) or "card" not in item or "approval" not in item:
            continue
        card = (
            db.query(ApprovalGrant)
            .filter(ApprovalGrant.id == item["card"], ApprovalGrant.workspace_id == call.workspace_id)
            .first()
        )
        if card is None or card.status != GrantStatus.GRANTED.value:
            continue
        details = card.details if isinstance(card.details, Mapping) else {}
        if details.get("sort") != "approval":
            continue
        covers = details.get("covers") or ()
        if not any(isinstance(c, Mapping) and c.get("step") == target_step for c in covers):
            continue
        ctx = {
            "workflow_run_id": str(call.run_id),
            "workflow_step_id": str(item["approval"]),
            "approved_via_grant_id": card.id,
        }
        if scope_tiers._has_verified_approval(
            db, call.workspace_id, ctx, None,
            app_name=app_upper, alias=alias, action_name=action_slug,
        ):
            return True
    return False


def _has_run_approval_grant(
    db: Session,
    call: Call,
    app_upper: str,
    alias: str,
    action_slug: str,
) -> bool:
    """Verify an active upstream ``ApprovalGrant`` (``rests_on`` step grant or bound ``SUBJECT_PDLC_BLUEPRINT``)."""
    run = db.query(WorkflowRun).filter(WorkflowRun.id == call.run_id, WorkflowRun.workspace_id == call.workspace_id).first()
    if run is None:
        return False
    if _has_rests_on_grant(db, call, run, app_upper, alias, action_slug):
        return True
    return _has_blueprint_approval_grant(db, run, app_upper, alias, action_slug)


def _resolve_execution_connection(
    db: Session,
    call: Call,
    app_upper: str,
    action_slug: str,
    is_mutating: bool,
) -> Tuple[ComposioEntity, ComposioConnection]:
    entity = db.query(ComposioEntity).filter(ComposioEntity.workspace_id == call.workspace_id).first()
    if entity is None:
        raise ScopeTierViolation(f"Workspace has no connected Composio entity for {app_upper}.")
    alias: Optional[str] = None
    if call.account is not None:
        try:
            alias = scope_tiers.normalize_alias(call.account)
        except ValueError as problem:
            raise ScopeTierViolation(str(problem)) from problem
    conn = _find_active_connection(db, call.workspace_id, app_upper, alias=alias)
    if conn is None:
        target = f"{app_upper}:{alias}" if alias else app_upper
        raise ScopeTierViolation(f"No active Composio connection found for {target} (cross-app, non-inheritable, or disconnected alias rejected).")
    tier = str(conn.scope_tier or scope_tiers.SCOPE_TIER_STANDARD).lower()
    if tier == scope_tiers.SCOPE_TIER_READ_ONLY and is_mutating:
        raise ScopeTierViolation(
            f"Account '{app_upper}:{conn.alias}' has scope_tier='read_only' and cannot execute mutating action '{action_slug}'."
        )
    if tier == scope_tiers.SCOPE_TIER_WRITE_APPROVED and not _has_run_approval_grant(
        db, call, app_upper, str(conn.alias), action_slug,
    ):
        raise ScopeTierViolation(
            f"Account '{app_upper}:{conn.alias}' has scope_tier='write_approved' and requires an active ApprovalGrant at dispatch."
        )
    return entity, conn


def _sanitize_and_cap_result(raw_data: Any, declared_gives: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    scrubbed = scrub_secrets_only(raw_data)
    try:
        encoded = json.dumps(scrubbed, separators=(",", ":"), allow_nan=False, default=str).encode("utf-8")
    except (TypeError, ValueError) as problem:
        raise CheckFailed(f"Composio action returned non-JSON data: {problem}") from problem
    if len(encoded) > MAX_RESPONSE_BYTES:
        raise CheckFailed(f"Composio response exceeds the {MAX_RESPONSE_BYTES} byte cap.")
    safe_json = json.loads(encoded)
    answer: Dict[str, Any] = {"result": safe_json}
    if not declared_gives:
        return answer
    if not isinstance(safe_json, Mapping):
        raise CheckFailed("Composio response is not an object; cannot extract declared gives fields.")
    for field_name, field_kind in declared_gives.items():
        if field_name == "result":
            continue
        if field_name not in safe_json:
            raise CheckFailed(f"Composio response is missing declared gives field '{field_name}'.")
        try:
            answer[field_name] = kinds.fit(safe_json[field_name], field_kind, field_name)
        except WrongType as problem:
            raise CheckFailed(f"Composio response field '{field_name}' failed validation: {problem}") from problem
    return answer


async def _invoke_client_gated(
    action_slug: str,
    workspace_id: UUID,
    entity_id: str,
    params: Mapping[str, Any],
    connected_account_id: Optional[str],
) -> Dict[str, Any]:
    """Enforce Wave 0 deny list and PRD-251 Socials post gate before executing via ``ComposioClient``."""
    denial = await composio_action_denial_async(action_slug)
    if denial:
        raise CheckFailed(str(redact_log_secrets(denial))[:500])
    refusal = await post_action_refusal(action_slug, workspace_id)
    if refusal:
        raise CheckFailed(str(redact_log_secrets(refusal))[:500])
    from core.composio.client import ComposioClient

    return await asyncio.to_thread(
        ComposioClient().execute_action,
        action=action_slug,
        params=dict(params),
        entity_id=entity_id,
        connected_account_id=connected_account_id,
    )


def _audit_mutating_call(workspace_id: UUID, call: Call, app_upper: str, action_slug: str, alias: str) -> None:
    db = _open_session()
    try:
        AuditService(db).add(
            workspace_id, call.acts_for, "workflow_check:composio_mutated",
            resource_type="workflow_run", resource_id=call.run_id,
            details={"step": call.step, "app": app_upper, "action": action_slug, "account": alias},
        )
        db.commit()
    except Exception:  # noqa: BLE001 — audit failure logged without leaking secrets
        db.rollback()
        logger.warning("[composio-check] failed to audit mutating call %s.%s", app_upper, action_slug)
    finally:
        db.close()


def _build_do(
    app_upper: str,
    action_name: str,
    is_mutating: bool,
    open_db: Callable[[], Session],
    invoke: Optional[Callable[..., Dict[str, Any]]],
):
    async def _do(call: Call) -> Answer:
        if not editions.current().calls_composio:
            raise CheckFailed("Composio calls are disabled on this edition.")
        sdb = open_db()
        try:
            entity, conn = _resolve_execution_connection(sdb, call, app_upper, action_name, is_mutating)
            entity_id, account_id, alias_used = str(entity.composio_entity_id), str(conn.connection_id or "") or None, str(conn.alias)
        finally:
            sdb.close()
        if invoke is not None:
            raw = await asyncio.to_thread(invoke, entity_id, action_name, call.inputs, account_id)
        else:
            raw = await _invoke_client_gated(action_name, call.workspace_id, entity_id, call.inputs, account_id)
        if not isinstance(raw, Mapping) or not raw.get("success"):
            raw_err = str((raw.get("error") if isinstance(raw, Mapping) else None) or "Composio action failed.")
            raise CheckFailed(str(redact_log_secrets(raw_err))[:500])
        if is_mutating:
            await asyncio.to_thread(_audit_mutating_call, call.workspace_id, call, app_upper, action_name, alias_used)
        try:
            return _sanitize_and_cap_result(raw.get("data"), call.declared_gives)
        except CheckFailed as problem:
            # Mutation already succeeded externally; reconcile instead of marking not_made.
            if is_mutating:
                raise CannotTell(f"Action succeeded externally but output validation failed: {problem}") from problem
            raise

    return _do


def resolve_composio_check(
    db: Session,
    workspace_id: UUID,
    name: str,
    *,
    session_factory=None,
    client_invoker=None,
) -> Optional[Check]:
    """Lazily resolve one ``composio.<app>.<action>`` check for ``workspace_id`` or return ``None``."""
    if not editions.current().calls_composio:
        return None
    parsed = parse_composio_check_name(name)
    if parsed is None:
        return None
    app_upper, slug_lower = parsed
    slug_hyphen = slug_lower.replace("_", "-")
    slug_underscore = slug_lower.replace("-", "_")
    cached = (
        db.query(ComposioActionCache)
        .filter(
            ComposioActionCache.app_name == app_upper,
            func.lower(ComposioActionCache.action_slug).in_((slug_lower, slug_hyphen, slug_underscore)),
        )
        .first()
    )
    if cached is None or _find_active_connection(db, workspace_id, app_upper, include_non_inheritable=True) is None:
        return None
    action_name = str(cached.action_name or cached.action_slug)
    is_mutating, permission = classify_action_mutability(app_upper, action_name, cached.action_metadata)
    takes, optional_takes = _split_inputs(cached.input_schema)
    spec = CheckSpec(takes=takes, optional_takes=optional_takes, gives={"result": kinds.JSON}, changes=is_mutating)

    async def _already(call: Call) -> Optional[Answer]:
        # First dispatch must run ``do``; only crash recovery (is_recovery=True) reconciles with admins.
        if not call.is_recovery:
            return None
        raise CannotTell(f"Cannot automatically verify whether Composio action {action_name} already executed.")

    return Check(
        spec=spec,
        title=str(cached.display_name or action_name),
        says=f"Run Composio action {app_upper}.{action_name}",
        do=_build_do(app_upper, action_name, is_mutating, session_factory or _open_session, client_invoker),
        already=_already if is_mutating else None,
        permission=permission,
    )
