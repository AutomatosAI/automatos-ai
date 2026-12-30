"""Track D (IDEA-069): Multi-account & scope-separated Composio connector policy and presets.

Provides:
- Canonical scope tiers (``read_only``, ``write_approved``, ``standard``) and alias validation.
- 5 curated dual-scope OAuth presets (``GMAIL``, ``JIRA``, ``GITHUB``, ``SLACK``, ``SHOPIFY``).
- Fail-closed programmatic Composio v3 dual Auth Config provisioning keyed by ``(app_slug, scope_tier)``.
- Fail-closed read-vs-write action classification.
- Enforcement gate for ``write_approved`` accounts (safe non-inheritance everywhere;
  hard-blocked outside DB-verified approved workflow steps / approval grants on Enterprise, opt-in on Local/SaaS).
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import logging
import re
from typing import Any, Dict, List, Mapping, Optional, Tuple

from core import editions

logger = logging.getLogger(__name__)

DEFAULT_ALIAS = "default"
SCOPE_TIER_STANDARD = "standard"
SCOPE_TIER_READ_ONLY = "read_only"
SCOPE_TIER_WRITE_APPROVED = "write_approved"
VALID_SCOPE_TIERS = frozenset({
    SCOPE_TIER_STANDARD,
    SCOPE_TIER_READ_ONLY,
    SCOPE_TIER_WRITE_APPROVED,
})

_ALIAS_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")

_READ_VERB_PREFIXES = (
    "GET_",
    "LIST_",
    "FETCH_",
    "SEARCH_",
    "READ_",
    "FIND_",
    "DESCRIBE_",
    "VIEW_",
    "LOOKUP_",
    "COUNT_",
    "SHOW_",
    "RETRIEVE_",
    "INSPECT_",
)

_WRITE_TOKEN_GUARD = frozenset({
    "CREATE", "DELETE", "REMOVE", "UPDATE", "SEND", "PATCH", "PUT",
    "WRITE", "MODIFY", "TRANSITION", "PUBLISH", "ARCHIVE", "TRASH", "MOVE",
    "MERGE", "APPROVE", "CANCEL", "REFUND", "CHARGE", "EXECUTE", "TRIGGER",
    "INVITE", "GRANT", "REVOKE", "SET", "ADD", "ASSIGN", "EDIT", "DRAFT",
    "REPLY", "FORWARD", "MARK", "CLOSE", "REOPEN", "DISCONNECT", "DESTROY",
    "DROP", "PURGE", "CLEAR", "RESET", "REPLACE", "UPSERT", "UPLOAD",
    "SUBSCRIBE", "UNSUBSCRIBE", "ROTATE", "MINT", "SYNC", "LOCK",
    "UNLOCK", "FULFILL", "DISPATCH", "ENABLE", "DISABLE", "START", "STOP",
    "RUN", "SUBMIT", "COPY", "CLONE", "FORK", "RENAME", "PUSH", "SHARE",
    "JOIN", "LEAVE", "SIGN", "PAY", "VOID", "CAPTURE", "COMMIT", "ROLLBACK",
    "CLAIM", "CONSUME", "ACK",
})

ERROR_WRITE_APPROVAL_REQUIRED = "write_account_requires_approval"
ERROR_WRITE_NOT_INHERITABLE = "write_account_not_inheritable"
ERROR_READ_ONLY_WRITE_BLOCKED = "read_only_account_cannot_write"


class ScopedAuthConfigError(RuntimeError):
    """Raised when a scoped Composio Auth Config cannot be validated or provisioned (fail closed)."""

    def __init__(self, message: str, *, status_code: int = 503) -> None:
        super().__init__(message)
        self.status_code = status_code


@dataclass(frozen=True)
class ScopeTierPreset:
    app_name: str
    scope_tier: str
    default_alias: str
    inheritable: bool
    scopes: Tuple[str, ...]
    label: str
    description: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "app_name": self.app_name,
            "scope_tier": self.scope_tier,
            "default_alias": self.default_alias,
            "inheritable": self.inheritable,
            "scopes": list(self.scopes),
            "label": self.label,
            "description": self.description,
            "requires_approval_gate": self.scope_tier == SCOPE_TIER_WRITE_APPROVED,
        }


DUAL_SCOPE_PRESETS: Mapping[str, Mapping[str, ScopeTierPreset]] = {
    "GMAIL": {
        SCOPE_TIER_READ_ONLY: ScopeTierPreset(
            app_name="GMAIL",
            scope_tier=SCOPE_TIER_READ_ONLY,
            default_alias="read_only",
            inheritable=True,
            scopes=("https://www.googleapis.com/auth/gmail.readonly",),
            label="Gmail (Read-Only)",
            description="Search and read inbox messages/threads; cannot send, delete, or modify labels.",
        ),
        SCOPE_TIER_WRITE_APPROVED: ScopeTierPreset(
            app_name="GMAIL",
            scope_tier=SCOPE_TIER_WRITE_APPROVED,
            default_alias="write_approved",
            inheritable=False,
            scopes=(
                "https://www.googleapis.com/auth/gmail.send",
                "https://www.googleapis.com/auth/gmail.compose",
            ),
            label="Gmail (Send / Approved Writes)",
            description="Send and draft emails behind approval gates; never auto-inherited by sub-agents.",
        ),
    },
    "JIRA": {
        SCOPE_TIER_READ_ONLY: ScopeTierPreset(
            app_name="JIRA",
            scope_tier=SCOPE_TIER_READ_ONLY,
            default_alias="read_only",
            inheritable=True,
            scopes=("read:jira-work", "read:jira-user"),
            label="Jira (Read-Only)",
            description="Read projects, boards, sprints, and issues without write permissions.",
        ),
        SCOPE_TIER_WRITE_APPROVED: ScopeTierPreset(
            app_name="JIRA",
            scope_tier=SCOPE_TIER_WRITE_APPROVED,
            default_alias="write_approved",
            inheritable=False,
            scopes=("read:jira-work", "write:jira-work"),
            label="Jira (Write / Approved Transitions)",
            description="Create, comment, and transition Jira issues behind approval gates.",
        ),
    },
    "GITHUB": {
        SCOPE_TIER_READ_ONLY: ScopeTierPreset(
            app_name="GITHUB",
            scope_tier=SCOPE_TIER_READ_ONLY,
            default_alias="read_only",
            inheritable=True,
            scopes=("read:user",),
            label="GitHub (Read-Only)",
            description="Read public repositories, pull requests, and user metadata without write scopes (GitHub offers no read-only private-repo OAuth scope).",
        ),
        SCOPE_TIER_WRITE_APPROVED: ScopeTierPreset(
            app_name="GITHUB",
            scope_tier=SCOPE_TIER_WRITE_APPROVED,
            default_alias="write_approved",
            inheritable=False,
            scopes=("repo", "workflow"),
            label="GitHub (Write / Approved Releases)",
            description="Create PRs, comment, push branches, and trigger workflows behind approval gates.",
        ),
    },
    "SLACK": {
        SCOPE_TIER_READ_ONLY: ScopeTierPreset(
            app_name="SLACK",
            scope_tier=SCOPE_TIER_READ_ONLY,
            default_alias="read_only",
            inheritable=True,
            scopes=("channels:read", "channels:history", "users:read"),
            label="Slack (Read-Only)",
            description="Read public channels and message history without posting permissions.",
        ),
        SCOPE_TIER_WRITE_APPROVED: ScopeTierPreset(
            app_name="SLACK",
            scope_tier=SCOPE_TIER_WRITE_APPROVED,
            default_alias="write_approved",
            inheritable=False,
            scopes=("channels:read", "chat:write"),
            label="Slack (Post / Approved Messaging)",
            description="Post channel messages and incident updates behind approval gates.",
        ),
    },
    "SHOPIFY": {
        SCOPE_TIER_READ_ONLY: ScopeTierPreset(
            app_name="SHOPIFY",
            scope_tier=SCOPE_TIER_READ_ONLY,
            default_alias="read_only",
            inheritable=True,
            scopes=("read_products", "read_orders", "read_inventory"),
            label="Shopify (Read-Only)",
            description="Read catalogue, orders, and inventory without modifying store state.",
        ),
        SCOPE_TIER_WRITE_APPROVED: ScopeTierPreset(
            app_name="SHOPIFY",
            scope_tier=SCOPE_TIER_WRITE_APPROVED,
            default_alias="write_approved",
            inheritable=False,
            scopes=("read_products", "write_products", "read_orders", "write_orders"),
            label="Shopify (Write / Approved Store Ops)",
            description="Update products, fulfillments, and orders behind approval gates.",
        ),
    },
}


def normalize_alias(alias: Optional[str], *, scope_tier: Optional[str] = None) -> str:
    """Validate and normalize a connection alias; defaults by scope_tier when omitted."""
    raw = (alias or "").strip().lower()
    if not raw:
        if scope_tier in (SCOPE_TIER_READ_ONLY, SCOPE_TIER_WRITE_APPROVED):
            return scope_tier
        return DEFAULT_ALIAS
    if not _ALIAS_RE.fullmatch(raw):
        raise ValueError("Connection alias must match ^[a-z0-9][a-z0-9_-]{0,63}$.")
    return raw


def normalize_scope_tier(scope_tier: Optional[str]) -> str:
    raw = (scope_tier or SCOPE_TIER_STANDARD).strip().lower()
    if raw not in VALID_SCOPE_TIERS:
        raise ValueError(f"Unsupported scope_tier '{raw}' (expected one of {sorted(VALID_SCOPE_TIERS)}).")
    return raw


def default_inheritable_for(scope_tier: str, explicit: Optional[bool] = None) -> bool:
    if scope_tier == SCOPE_TIER_WRITE_APPROVED:
        if explicit is True:
            raise ValueError("write_approved connections cannot be marked inheritable.")
        return False
    return True if explicit is None else bool(explicit)


def validate_default_for_tier(scope_tier: str, is_default: Optional[bool]) -> None:
    if scope_tier == SCOPE_TIER_WRITE_APPROVED and is_default is True:
        raise ValueError("write_approved connections cannot be set as the workspace default.")


def get_scope_preset(app_name: str, scope_tier: str) -> Optional[ScopeTierPreset]:
    return DUAL_SCOPE_PRESETS.get((app_name or "").strip().upper(), {}).get(scope_tier)


def list_scope_presets() -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for app_name in sorted(DUAL_SCOPE_PRESETS):
        tiers = DUAL_SCOPE_PRESETS[app_name]
        out.append({
            "app_name": app_name,
            "tiers": {tier: preset.to_dict() for tier, preset in tiers.items()},
        })
    return out


def is_write_action(app_name: str, action_name: str) -> bool:
    """Fail-closed write classifier: must start with a known read verb and contain no mutating verb tokens."""
    action = (action_name or "").strip().upper()
    if not action:
        return True
    app = (app_name or "").strip().upper()
    remainder = action[len(app) + 1:] if app and action.startswith(f"{app}_") else action
    if not any(remainder.startswith(prefix) for prefix in _READ_VERB_PREFIXES):
        return True
    tokens = {tok for tok in re.split(r"[^A-Z0-9]+", remainder) if tok}
    return bool(tokens & _WRITE_TOKEN_GUARD)


def scoped_auth_config_name(
    app_name: str, scope_tier: str, *, custom_scopes: Optional[List[str]] = None,
) -> str:
    """Deterministic Composio Auth Config name; custom scopes include a SHA-256 digest so
    one tenant's custom_scopes can never collide with or poison curated presets or other tenants."""
    base = f"automatos-{(app_name or '').strip().lower()}-{scope_tier}"
    if not custom_scopes:
        return base
    canonical = sorted({str(s).strip() for s in custom_scopes if str(s).strip()})
    preset = get_scope_preset(app_name, scope_tier)
    if preset is not None and canonical == sorted(set(preset.scopes)):
        return base
    digest = hashlib.sha256(",".join(canonical).encode("utf-8")).hexdigest()[:12]
    return f"{base}-c{digest}"


def _find_existing_scoped_config(composio_sdk: Any, app_slug: str, target_name: str) -> Optional[str]:
    from core.composio.auth_config_lookup import toolkit_auth_configs

    for cfg in toolkit_auth_configs(composio_sdk, app_slug):
        if str(getattr(cfg, "name", "") or "").strip().lower() == target_name:
            status = str(getattr(cfg, "status", "") or "").upper()
            if status in ("", "ENABLED", "ACTIVE"):
                cfg_id = str(getattr(cfg, "id", "") or "").strip()
                if cfg_id:
                    return cfg_id
    return None


def _create_scoped_auth_config(
    composio_sdk: Any, app_name: str, app_slug: str, scope_tier: str, target_name: str, scopes: List[str],
) -> str:
    try:
        created = composio_sdk.auth_configs.create(
            toolkit=app_slug,
            options={
                "type": "use_composio_managed_auth",
                "name": target_name,
                "credentials": {"scopes": ",".join(scopes)},
            },
        )
        cfg_id = str(getattr(created, "id", "") or "").strip()
    except Exception as exc:  # noqa: BLE001 — fail closed instead of falling back to broad OAuth scopes
        logger.warning("[scope-tiers] failed to create scoped auth_config %s: %s", target_name, type(exc).__name__)
        raise ScopedAuthConfigError(
            f"Could not provision scoped Auth Config for {app_name.upper()} ({scope_tier}); refusing broad fallback.",
            status_code=503,
        ) from exc
    if not cfg_id:
        raise ScopedAuthConfigError(
            f"Composio returned no Auth Config id for {app_name.upper()} ({scope_tier}); refusing broad fallback.",
            status_code=503,
        )
    return cfg_id


def ensure_scoped_auth_config(
    client: Any,
    app_name: str,
    scope_tier: str,
    *,
    custom_scopes: Optional[List[str]] = None,
) -> Tuple[Optional[str], List[str]]:
    """Provision or reuse a Composio v3 Auth Config scoped to ``(app_name, scope_tier, scopes)`` (fail closed)."""
    preset = get_scope_preset(app_name, scope_tier)
    cleaned_custom = [str(s).strip() for s in (custom_scopes or []) if str(s).strip()]
    scopes = cleaned_custom if cleaned_custom else (list(preset.scopes) if preset is not None else [])
    if scope_tier == SCOPE_TIER_STANDARD and not scopes:
        return None, []
    if not scopes:
        raise ScopedAuthConfigError(
            f"No OAuth scope preset is defined for {app_name.upper()} ({scope_tier}); supply custom_scopes.",
            status_code=422,
        )
    composio_sdk = getattr(client, "composio", None)
    if composio_sdk is None:
        raise ScopedAuthConfigError(
            f"Composio SDK is unavailable; cannot provision scoped Auth Config for {app_name.upper()} ({scope_tier}).",
            status_code=503,
        )
    app_slug = (app_name or "").strip().lower()
    target_name = scoped_auth_config_name(app_name, scope_tier, custom_scopes=cleaned_custom or None)
    try:
        existing_id = _find_existing_scoped_config(composio_sdk, app_slug, target_name)
        if existing_id:
            return existing_id, scopes
    except Exception:  # noqa: BLE001 — fall through to create if listing fails
        logger.debug("[scope-tiers] auth_config list lookup failed for %s/%s", app_slug, scope_tier, exc_info=True)
    return _create_scoped_auth_config(composio_sdk, app_name, app_slug, scope_tier, target_name, scopes), scopes


def _workspace_enforces_write_approval(db: Any, workspace_id: Any) -> bool:
    if editions.current().enforces_write_account_approval:
        return True
    if db is None or workspace_id is None:
        return False
    from core.models.workspaces import Workspace

    ws = db.query(Workspace).filter(Workspace.id == workspace_id).first()
    settings = getattr(ws, "settings", None) if ws is not None else None
    if not isinstance(settings, Mapping):
        return False
    policy = settings.get("connector_policy")
    return isinstance(policy, Mapping) and bool(policy.get("enforce_write_account_approval", False))


def _blueprint_grant_matches(
    row: Any,
    *,
    app_name: str,
    alias: str,
    action_name: str,
    blueprint_id: Optional[str],
    workflow_definition_id: Optional[str],
) -> bool:
    if not blueprint_id or not workflow_definition_id or not action_name:
        return False
    if str(row.subject_id or "") != str(blueprint_id):
        return False
    details = row.details if isinstance(row.details, Mapping) else {}
    bound_prod_wf = str(details.get("prod_workflow_id") or "").strip()
    if not bound_prod_wf or str(workflow_definition_id) != bound_prod_wf:
        return False
    bound_action = str(details.get("connector_action") or "").strip().lower().replace("-", "_")
    if not bound_action:
        return False
    bound_app = str(details.get("app_name") or "").strip().upper()
    if bound_app and app_name and bound_app != app_name.upper():
        return False
    act_norm = action_name.strip().lower().replace("-", "_")
    expected = {act_norm, f"composio.{app_name.lower()}.{act_norm}"} if app_name else {act_norm}
    if bound_action not in expected:
        return False
    bound_alias = str(details.get("account_alias") or "").strip().lower()
    if bound_alias and alias and bound_alias != alias.lower():
        return False
    return True


def _workflow_or_tool_grant_matches(
    row: Any,
    *,
    app_name: str,
    alias: str,
    action_name: str,
    workflow_run_id: Optional[str],
    workflow_step_id: Optional[str],
) -> bool:
    from core.models.approval_grants import SUBJECT_TOOL_CALL, SUBJECT_WORKFLOW_STEP

    if row.tool_name and (not action_name or row.tool_name.upper() != action_name.upper()):
        return False
    if row.subject_type == SUBJECT_WORKFLOW_STEP:
        if not workflow_run_id:
            return False
        subj = str(row.subject_id or "")
        return subj == f"{workflow_run_id}:{workflow_step_id}" if workflow_step_id else (
            subj == str(workflow_run_id) or subj.startswith(f"{workflow_run_id}:")
        )
    if not row.tool_name:
        return False
    if row.subject_type == SUBJECT_TOOL_CALL and row.subject_id and ":" in str(row.subject_id):
        subj_up = str(row.subject_id).upper()
        return subj_up == f"{app_name.upper()}:{alias.upper()}" or subj_up.startswith(f"{action_name.upper()}:")
    return True


def _grant_matches_call(
    row: Any,
    *,
    app_name: str,
    alias: str,
    action_name: str,
    agent_id: Optional[int],
    workflow_run_id: Optional[str],
    workflow_step_id: Optional[str] = None,
    blueprint_id: Optional[str] = None,
    workflow_definition_id: Optional[str] = None,
) -> bool:
    from core.models.approval_grants import KIND_APPROVAL, SUBJECT_PDLC_BLUEPRINT, answered_as_a_question

    if getattr(row, "kind", KIND_APPROVAL) != KIND_APPROVAL or answered_as_a_question(row):
        return False
    if row.agent_id is not None and agent_id is not None and int(row.agent_id) != int(agent_id):
        return False
    if row.subject_type == SUBJECT_PDLC_BLUEPRINT:
        return _blueprint_grant_matches(
            row, app_name=app_name, alias=alias, action_name=action_name,
            blueprint_id=blueprint_id, workflow_definition_id=workflow_definition_id,
        )
    return _workflow_or_tool_grant_matches(
        row, app_name=app_name, alias=alias, action_name=action_name,
        workflow_run_id=workflow_run_id, workflow_step_id=workflow_step_id,
    )


def _query_active_grants(db: Any, workspace_id: Any) -> Any:
    from sqlalchemy import or_
    from core.models.approval_grants import ApprovalGrant, GrantStatus, KIND_APPROVAL

    now = datetime.now(timezone.utc)
    return db.query(ApprovalGrant).filter(
        ApprovalGrant.workspace_id == workspace_id,
        ApprovalGrant.kind == KIND_APPROVAL,
        ApprovalGrant.status == GrantStatus.GRANTED.value,
        ApprovalGrant.revoked_at.is_(None),
        or_(ApprovalGrant.expires_at.is_(None), ApprovalGrant.expires_at > now),
    )


def _verify_grant_by_id(
    db: Any,
    workspace_id: Any,
    grant_id: Any,
    *,
    app_name: str,
    alias: str,
    action_name: str,
    agent_id: Optional[int],
    wf_run_id: Optional[str],
    wf_step_id: Optional[str],
    blueprint_id: Optional[str],
    wf_def_id: Optional[str],
) -> bool:
    from core.models.approval_grants import ApprovalGrant

    try:
        grant_pk = int(grant_id)
    except (TypeError, ValueError):
        return False
    row = _query_active_grants(db, workspace_id).filter(ApprovalGrant.id == grant_pk).first()
    if row is None:
        return False
    return _grant_matches_call(
        row, app_name=app_name, alias=alias, action_name=action_name, agent_id=agent_id,
        workflow_run_id=wf_run_id, workflow_step_id=wf_step_id,
        blueprint_id=blueprint_id, workflow_definition_id=wf_def_id,
    )


def _verify_workflow_step_grant(
    db: Any,
    workspace_id: Any,
    *,
    app_name: str,
    alias: str,
    action_name: str,
    agent_id: Optional[int],
    wf_run_id: str,
    wf_step_id: Optional[str],
) -> bool:
    from sqlalchemy import or_
    from core.models.approval_grants import ApprovalGrant, SUBJECT_WORKFLOW_STEP

    expected = (
        ApprovalGrant.subject_id == f"{wf_run_id}:{wf_step_id}"
        if wf_step_id
        else or_(ApprovalGrant.subject_id == wf_run_id, ApprovalGrant.subject_id.like(f"{wf_run_id}:%"))
    )
    row = (
        _query_active_grants(db, workspace_id)
        .filter(ApprovalGrant.subject_type == SUBJECT_WORKFLOW_STEP, expected)
        .first()
    )
    return row is not None and _grant_matches_call(
        row, app_name=app_name, alias=alias, action_name=action_name,
        agent_id=agent_id, workflow_run_id=wf_run_id, workflow_step_id=wf_step_id,
    )


def _has_verified_approval(
    db: Any,
    workspace_id: Any,
    approval_context: Optional[Mapping[str, Any]],
    way_through: Optional[object],
    *,
    app_name: str = "",
    alias: str = DEFAULT_ALIAS,
    action_name: str = "",
    agent_id: Optional[int] = None,
) -> bool:
    from core.composio.post_gate import is_platform_publisher

    if is_platform_publisher(way_through):
        return True
    if not isinstance(approval_context, Mapping) or db is None or workspace_id is None:
        return False
    wf_run_id = str(approval_context.get("workflow_run_id") or "").strip() or None
    wf_step_id = str(approval_context.get("workflow_step_id") or "").strip() or None
    blueprint_id = str(approval_context.get("blueprint_id") or "").strip() or None
    wf_def_id = str(approval_context.get("workflow_definition_id") or "").strip() or None
    grant_id = approval_context.get("approved_via_grant_id")
    if grant_id is not None:
        return _verify_grant_by_id(
            db, workspace_id, grant_id, app_name=app_name, alias=alias, action_name=action_name,
            agent_id=agent_id, wf_run_id=wf_run_id, wf_step_id=wf_step_id,
            blueprint_id=blueprint_id, wf_def_id=wf_def_id,
        )
    if approval_context.get("approved_workflow_step") is True and wf_run_id:
        return _verify_workflow_step_grant(
            db, workspace_id, app_name=app_name, alias=alias, action_name=action_name,
            agent_id=agent_id, wf_run_id=wf_run_id, wf_step_id=wf_step_id,
        )
    return False


def _policy_refusal(error_type: str, error: str) -> Dict[str, Any]:
    return {"success": False, "error_type": error_type, "error": error}


def check_connection_execution_policy(
    db: Any,
    workspace_id: Any,
    conn: Mapping[str, Any],
    *,
    app_name: str,
    action_name: str,
    explicit_alias: Optional[str] = None,
    alias_from_llm: bool = False,
    agent_id: Optional[int] = None,
    approval_context: Optional[Mapping[str, Any]] = None,
    agent_context: Optional[Mapping[str, Any]] = None,
    way_through: Optional[object] = None,
) -> Optional[Dict[str, Any]]:
    """Enforce read-only, non-inheritance, and write_approved approval gates. Returns None if allowed."""
    tier = str(conn.get("scope_tier") or SCOPE_TIER_STANDARD).lower()
    alias = str(conn.get("alias") or DEFAULT_ALIAS).lower()
    inheritable = bool(conn.get("inheritable", tier != SCOPE_TIER_WRITE_APPROVED))

    if tier == SCOPE_TIER_READ_ONLY and is_write_action(app_name, action_name):
        return _policy_refusal(
            ERROR_READ_ONLY_WRITE_BLOCKED,
            f"Connection '{app_name}:{alias}' is scoped as read_only and cannot execute write action "
            f"'{action_name}'. Bind or request an approved write_approved connection alias.",
        )
    is_delegated = isinstance(agent_context, Mapping) and bool(
        agent_context.get("is_subagent") or agent_context.get("inherited")
    )
    if not inheritable and (is_delegated or not explicit_alias or alias_from_llm):
        return _policy_refusal(
            ERROR_WRITE_NOT_INHERITABLE,
            f"Connection '{app_name}:{alias}' is marked non-inheritable (scope_tier={tier}) and "
            "cannot be used implicitly, selected from untrusted params, or inherited by sub-agents.",
        )
    if tier == SCOPE_TIER_WRITE_APPROVED and _workspace_enforces_write_approval(db, workspace_id):
        if not _has_verified_approval(
            db, workspace_id, approval_context, way_through,
            app_name=app_name, alias=alias, action_name=action_name, agent_id=agent_id,
        ):
            return _policy_refusal(
                ERROR_WRITE_APPROVAL_REQUIRED,
                f"Connection '{app_name}:{alias}' (write_approved) requires a DB-verified approved "
                "workflow step or approval grant before executing.",
            )
    return None
