"""PRD-284 US-102: seed-time install-policy helpers and audit-logged reconciliation.

Provides:
- ``active_seed_policy()``: reads the five ``ENTERPRISE_*`` model-lock attributes
  from ``config`` directly (so ``core/seeds/fingerprint.py`` tracks every one of
  them automatically).
- ``locked_default_for(category, key, fallback, policy)``: computes the seeded
  ``default_value`` under an active install lock so ``POST /reset-to-defaults``
  always resets to the locked route (Bedrock, or the install's own model server, PRD-285 §5.9).
- ``reconciled_value_if_disallowed(category, key, current_value, target_default, policy)``:
  returns ``target_default`` only when an existing stored value violates the
  active install lock; rows already satisfying the lock stay untouched.
- ``record_reconciliation_audit(db, policy, reconciled)``: writes an admin
  ``audit_logs`` row (plus a structured log line) recording previous and new
  values whenever boot seeding reconciles disallowed settings.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional
from uuid import UUID

from config import config
from core.llm.model_policy_install import (
    OWN_SERVER,
    InstallModelPolicy,
    check_system_setting_write,
    policy_from_values,
)

logger = logging.getLogger(__name__)

AUDIT_ACTION = "system_settings:install_policy_reconciled"
RECONCILED_CATEGORIES = frozenset({
    "orchestrator_llm",
    "system_llm",
    "decision_engine",
    "embeddings",
    "recipe",
    "memory",
    "content_creation",
})
# PRD-285 US-202: the provider and model settings of two callers, refused when written under a lock.
# ``seed_system_settings``'s loop seeds them empty and leaves the lock out of them; a stored value the
# lock refuses is reconciled after the loop (``reconcile_caller_settings``).
RECONCILED_CALLER_SETTINGS = (
    ("memory", "distill_provider"),
    ("memory", "distill_model"),
    ("content_creation", "blog_cover_provider"),
    ("content_creation", "blog_cover_model"),
)


def active_seed_policy() -> Optional[InstallModelPolicy]:
    """Read the active install model lock from ``config`` for boot seeders."""
    return policy_from_values(
        config.ENTERPRISE_LLM_PROVIDER,
        config.ENTERPRISE_ALLOWED_MODELS,
        config.ENTERPRISE_DEFAULT_MODEL,
        config.ENTERPRISE_SYSTEM_MODEL,
        config.ENTERPRISE_EMBEDDING_MODEL,
    )


def _lock_embedding_dimension(policy: InstallModelPolicy) -> Optional[int]:
    """The size of the lock's embeddings: a Bedrock model's own; under a lock on the install's own model
    server the size declared for it, ``OWN_MODEL_EMBEDDING_DIMENSION`` (PRD-285 §5.10), None while it is
    not. Read from ``config`` here so the seed fingerprint tracks it (``CONFIG_NAMES``): a new size runs
    the seeds again and the stored ``embeddings.dimensions`` follows it."""
    if policy.provider == OWN_SERVER and not config.OWN_MODEL_EMBEDDING_DIMENSION:
        return None
    return policy.expected_embedding_dimension()


def locked_default_for(
    category: str,
    key: str,
    fallback: Optional[str],
    policy: Optional[InstallModelPolicy],
) -> Optional[str]:
    """Return the locked ``default_value`` for ``(category, key)`` when locked: the lock's provider and
    models, whichever provider it holds (Bedrock, PRD-284; the install's own model server, PRD-285)."""
    if policy is None:
        return fallback
    dim = _lock_embedding_dimension(policy)
    overrides: Dict[tuple[str, str], Optional[str]] = {
        ("orchestrator_llm", "provider"): policy.provider,
        ("orchestrator_llm", "model"): policy.default_model,
        ("system_llm", "provider"): policy.provider,
        ("system_llm", "model"): policy.system_model,
        ("decision_engine", "provider"): policy.provider,
        ("decision_engine", "model"): policy.system_model,
        ("embeddings", "provider"): policy.provider,
        ("embeddings", "model"): policy.embedding_model,
        ("embeddings", "dimensions"): str(dim) if dim is not None else fallback,
        ("recipe", "empty_completion_fallback_model"): "",
        ("memory", "distill_provider"): policy.provider,
        ("memory", "distill_model"): policy.system_model or policy.default_model,
        **_cover_targets(policy),
    }
    return overrides.get((category, key), fallback)


def _cover_targets(policy: InstallModelPolicy) -> Dict[tuple[str, str], Optional[str]]:
    """The blog cover's settings under a lock: a Bedrock lock's provider, and no model (the caller's
    default); your own model server makes no images, so under its lock both are empty and the call stays
    refused."""
    provider = "" if policy.provider == OWN_SERVER else policy.provider
    return {("content_creation", "blog_cover_provider"): provider, ("content_creation", "blog_cover_model"): ""}


def reconcile_caller_settings(db: Any, policy: Optional[InstallModelPolicy]) -> List[Dict[str, Optional[str]]]:
    """Under any lock, reconcile the stored ``RECONCILED_CALLER_SETTINGS`` rows the lock refuses to the
    lock's targets (``locked_default_for``), as the seed's loop does for the rows it seeds. Returns the
    changes for the audit row; a missing row is left missing. Unlocked, nothing is read. No commit."""
    if policy is None:
        return []
    from core.models.system_settings import SystemSetting

    reconciled: List[Dict[str, Optional[str]]] = []
    for category, key in RECONCILED_CALLER_SETTINGS:
        row = db.query(SystemSetting).filter(SystemSetting.category == category, SystemSetting.key == key).first()
        if row is None:
            continue
        target = locked_default_for(category, key, "", policy)
        replacement = reconciled_value_if_disallowed(category, key, row.value, target, policy)
        if replacement is None:
            continue
        reconciled.append({"category": category, "key": key, "previous": row.value, "new": replacement})
        row.value = replacement
    return reconciled


def reconciled_value_if_disallowed(
    category: str,
    key: str,
    current_value: Optional[str],
    target_default: Optional[str],
    policy: Optional[InstallModelPolicy],
) -> Optional[str]:
    """Return ``target_default`` when ``current_value`` violates ``policy``, else None."""
    if policy is None or category not in RECONCILED_CATEGORIES:
        return None
    allowed, _reason = check_system_setting_write(category, key, current_value, policy=policy)
    if allowed:
        return None
    return target_default


def _resolve_audit_workspace_id(db: Any) -> Optional[UUID]:
    from core.models.workspaces import Workspace

    raw = (config.DEFAULT_WORKSPACE_ID or "").strip()
    if raw:
        try:
            ws_uuid = UUID(raw)
        except ValueError:
            ws_uuid = None
        if ws_uuid is not None and db.query(Workspace).filter(Workspace.id == ws_uuid).first() is not None:
            return ws_uuid
    first = db.query(Workspace.id).order_by(Workspace.created_at.asc()).first()
    return first[0] if first else None


def record_reconciliation_audit(
    db: Any,
    policy: InstallModelPolicy,
    reconciled: List[Dict[str, Optional[str]]],
) -> bool:
    """Write a structured log line and an ``audit_logs`` entry for reconciled settings."""
    if not reconciled:
        return False
    logger.warning(
        "Install model policy (%s) reconciled %d disallowed system settings: %s",
        policy.provider,
        len(reconciled),
        reconciled,
    )
    from core.workspaces.audit import AuditLog

    workspace_id = _resolve_audit_workspace_id(db)
    if workspace_id is None:
        logger.warning(
            "Install model policy reconciliation audit row skipped: no workspace row exists yet"
        )
        return False
    entry = AuditLog(
        workspace_id=workspace_id,
        user_id=None,
        actor_type="system",
        action=AUDIT_ACTION,
        resource_type="system_settings",
        resource_id=policy.provider,
        resource_name="install_model_policy",
        details={
            "provider": policy.provider,
            "default_model": policy.default_model,
            "system_model": policy.system_model,
            "embedding_model": policy.embedding_model,
            "reconciled": reconciled,
        },
    )
    db.add(entry)
    db.flush()
    return True


def finalize_install_policy_reconciliation(
    db: Any,
    policy: Optional[InstallModelPolicy],
    reconciled: List[Dict[str, Optional[str]]],
) -> None:
    """Within ``seed_system_settings``'s transaction: add audit log and restamp inheriting Auto rows.

    Flushes changes without committing so ``seed_system_settings`` commits the
    reconciled settings, audit log entry, and restamped inheriting Auto rows in
    one atomic transaction (and rolls back all three on any failure). Pinned
    ``workspace_choice`` Auto rows and non-Auto agents are left untouched.
    """
    if policy is None or not reconciled:
        return
    record_reconciliation_audit(db, policy, reconciled)
    if any(item["category"] == "orchestrator_llm" for item in reconciled):
        from core.llm.auto_model_sync import restamp_inheriting_auto_agents

        restamp_inheriting_auto_agents(db, target=(policy.provider, policy.default_model))


__all__ = [
    "AUDIT_ACTION",
    "RECONCILED_CATEGORIES",
    "active_seed_policy",
    "finalize_install_policy_reconciliation",
    "RECONCILED_CALLER_SETTINGS",
    "locked_default_for",
    "reconcile_caller_settings",
    "reconciled_value_if_disallowed",
    "record_reconciliation_audit",
]
